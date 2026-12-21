"""Contratto spartito → controllo → basso, senza scaricare il motore esterno."""

from io import BytesIO
from zipfile import ZipFile

import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ghepensai.notation.sheet import read_musicxml
from ghepensai.server.jobs import PipelineJobManager
from ghepensai.server.scores import register_scores
from ghepensai.server.store import ProjectStore

XML = b"""<score-partwise xmlns="http://www.musicxml.org/ns/musicxml">
<part id="b"><measure><attributes><divisions>2</divisions>
<time><beats>3</beats><beat-type>4</beat-type></time>
<transpose><chromatic>0</chromatic><octave-change>-1</octave-change></transpose>
</attributes><direction><sound tempo="120"/></direction>
<note><rest/><duration>2</duration></note>
<note><pitch><step>F</step><alter>1</alter><octave>2</octave></pitch><duration>2</duration></note>
<note><pitch><step>F</step><octave>2</octave></pitch><duration>2</duration><tie type="start"/></note>
</measure><measure>
<note><pitch><step>F</step><octave>2</octave></pitch><duration>2</duration><tie type="stop"/></note>
<note><rest/><duration>4</duration></note></measure></part></score-partwise>"""


@pytest.fixture
def client(tmp_path):
    jobs = PipelineJobManager(store=ProjectStore(tmp_path))
    app = FastAPI()
    register_scores(app, jobs)
    with TestClient(app) as c:
        yield c
    jobs.shutdown()


def compressed():
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr(
            "META-INF/container.xml",
            '<container><rootfiles><rootfile full-path="part.xml"/></rootfiles></container>',
        )
        archive.writestr("part.xml", XML)
    return data.getvalue()


def upload(client, name, data):
    r = client.post("/api/scores/read", files={"file": (name, data)})
    assert r.status_code == 200, r.text
    assert not client.get("/api/scores").json()["scores"]
    return dict(title="Studio", part=r.json()["parts"][0], tuning="standard", octave=0)


@pytest.mark.parametrize("ext", ["musicxml", "mxl", "png", "jpg", "pdf"])
def test_sheet(client, ext, monkeypatch):
    from ghepensai.server import sheet_import

    def recognize(data, suffix, stop):
        assert suffix == "." + ext
        return compressed()

    monkeypatch.setattr(sheet_import, "recognize", recognize)
    data = compressed() if ext == "mxl" else XML
    if ext == "pdf":
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        with fitz.open() as doc:
            doc.new_page()
            data = doc.tobytes()
    payload = upload(client, "a." + ext, data)
    r = client.post("/api/scores/import", json=payload)
    assert r.status_code == 200, r.text
    url = "/api/scores/" + r.json()["score_id"]
    score = client.get(url).json()
    assert score["duration"] == 3
    assert [n["pitch"] for n in score["notes"]] == [30, 29]
    assert score["notes"][1]["end"] == 2
    for note, (string, fret) in zip(
        score["notes"], score["tabs"]["standard"]["positions"], strict=True
    ):
        assert [43, 38, 33, 28][string - 1] + fret == note["pitch"]
    wave, rate = sf.read(BytesIO(client.get(url + "/audio").content))
    assert len(wave) == 3 * rate and not wave[: rate // 2].any() and not wave[2 * rate :].any()
    assert wave[rate : 2 * rate].any()
    assert client.get(url + "/midi").content.startswith(b"MThd")
    assert client.get(url + "/gp5").status_code == 200
    xml = client.get(url + "/musicxml").content
    assert b"<accidental>sharp" in xml and b"<accidental>natural" in xml
    assert read_musicxml(xml)["parts"][0].model_dump()["bars"] == payload["part"]["bars"]


@pytest.mark.parametrize("edit", [{"pitch": 20}, {"tied": True}, {"ticks": 2}])
def test_bad_notes_are_not_published(client, edit):
    payload = upload(client, "bass.xml", XML)
    payload["part"]["bars"][0][1].update(edit)
    r = client.post("/api/scores/import", json=payload)
    assert r.status_code == 400 and "battuta" in r.text.lower()
    assert client.get("/api/scores").json() == {"scores": []}


@pytest.mark.parametrize(
    "name,data",
    [
        ("bad.mxl", b"bad"),
        ("bad.xml", b"<!ENTITY example>"),
        ("chord.xml", XML.replace(b"<pitch>", b"<chord/><pitch>")),
        ("bad.xml", b"<score/>"),
    ],
)
def test_refuse_invalid_scores(client, name, data):
    assert client.post("/api/scores/read", files={"file": (name, data)}).status_code == 400


def test_saved_edits_preserve_original_and_exports(client):
    payload = upload(client, "line.xml", XML)
    base = "/api/scores/"
    first = client.post(base + "import", json=payload).json()["score_id"]
    payload["parent_id"] = first
    payload["part"]["bars"][0][1]["pitch"] = 33
    second = client.post(base + "import", json=payload).json()["score_id"]
    assert second != first
    assert client.get(base + first).json()["notes"][0]["pitch"] == 30
    assert client.get(base + second).json()["notes"][0]["pitch"] == 33
    for fmt in ("audio", "midi", "musicxml", "tab", "gp5"):
        a, b = [client.get(base + key + "/" + fmt) for key in (first, second)]
        assert a.status_code == b.status_code == 200 and a.content != b.content
    payload["parent_id"] = "../invalid"
    assert client.post(base + "import", json=payload).status_code == 422


def test_recorded_correction(client, tmp_path):
    import json

    payload = upload(client, "line.xml", XML)
    base = "/api/scores/"
    first = client.post(base + "import", json=payload).json()["score_id"]
    path = tmp_path / "_scores" / first / "score.json"
    score = json.loads(path.read_text())
    score.update(source="bass", separation_engine="isolated")
    score["notes"][0]["start"] = 0.53
    score["rhythm"]["bars"][0]["beats"][1] = 0.55
    path.write_text(json.dumps(score))
    payload["parent_id"] = first
    payload["part"]["bars"][0][1]["pitch"] = 33
    second = client.post(base + "import", json=payload).json()["score_id"]
    assert client.get(base + second).json()["notes"][0]["start"] == 0.53
    assert client.get(base + first + "/audio").content == client.get(base + second + "/audio").content
    payload["part"]["bars"][0][1]["ticks"] = 6
    payload["part"]["bars"][0].insert(2, dict(pitch=None, ticks=6))
    third = client.post(base + "import", json=payload).json()["score_id"]
    note = client.get(base + third).json()["notes"][0]
    assert (note["start"], note["end"]) == (0.55, 0.775)
    score["rhythm"] = None
    path.write_text(json.dumps(score))
    edits = dict(parent_id=first, title="Copia", tuning="standard", notes=score["notes"])
    edits["notes"][0]["pitch"] = 35
    fourth = client.post(base + "import", json=edits).json()["score_id"]
    assert client.get(base + fourth).json()["notes"][0]["pitch"] == 35
    edits["notes"][0]["end"] = 1.9
    assert client.post(base + "import", json=edits).status_code == 400


def test_optical_meter_and_manual_fallback(client, monkeypatch):
    from ghepensai.server import sheet_import

    def scan(xml):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(
                "META-INF/container.xml",
                '<container><rootfiles><rootfile full-path="part.xml"/></rootfiles></container>',
            )
            archive.writestr("part.xml", xml)
        monkeypatch.setattr(sheet_import, "recognize", lambda *_: data.getvalue())
        return client.post("/api/scores/read?meter=3", files={"file": ("a.pdf", b"pdf")})

    monkeypatch.setattr(sheet_import, "pdf_preview", lambda *_: ["page"])
    missing = XML.replace(b"<time><beats>3</beats><beat-type>4</beat-type></time>", b"")
    with pytest.raises(ValueError, match="Metro"):
        read_musicxml(missing)
    preview = scan(missing).json()
    assert preview["parts"][0]["meter"] == 3
    assert "Metro non rilevato" in preview["warnings"][0]
    unreadable = scan(missing.replace(b"<note>", b"<backup/><note>", 1))
    assert unreadable.status_code == 200
    assert unreadable.json()["pages"] == ["page"]
    assert unreadable.json()["parts"] == []
    assert "più voci" in unreadable.json()["warnings"][0]
    assert not client.get("/api/scores").json()["scores"]


def test_handwritten_bass(client, monkeypatch):
    from PIL import Image, ImageDraw
    from ghepensai.server import sheet_import

    image = Image.new("L", (800, 200), 255)
    pen = ImageDraw.Draw(image)
    for y in range(60, 125, 16):
        pen.line((25, y, 765, y), 0, 2)
    for x in [30, 390, 760]:
        pen.line((x, 60, x, 124), 0, 3)
    for i, y in enumerate([116, 108, 100, 92, 116, 100, 92, 116]):
        x = 70 + i * 90
        pen.ellipse((x - 7, y - 7, x + 7, y + 7), 0)
        pen.line((x + 6, y, x + 6, y - 55), 0, 3)
    buffer = BytesIO()
    image.save(buffer, "PNG")
    files = {"file": ("basso.png", buffer.getvalue())}

    def unavailable(*args):
        raise ValueError("Lettura fallita")

    monkeypatch.setattr(sheet_import, "recognize", lambda *_: pytest.fail("Avviato Audiveris"))
    data = client.post("/api/scores/read?handwritten=true", files=files).json()
    assert data["handwritten"]
    part = data["parts"][0]
    assert len(part["bars"]) == 2
    assert [n["pitch"] for bar in part["bars"] for n in bar] == [45, 47, 48, 50, 45, 48, 50, 45]
    assert all(n["ticks"] == 12 for bar in part["bars"] for n in bar)
    monkeypatch.setattr(sheet_import, "recognize", unavailable)
    assert client.post("/api/scores/read", files=files).json()["parts"] == [part]
    assert not client.get("/api/scores").json()["scores"]


def test_handwritten_blank_and_cancel():
    from threading import Event
    from PIL import Image
    from ghepensai.notation.handwritten import read_handwritten

    buf = BytesIO()
    Image.new("L", (800, 200), 255).save(buf, "PNG")
    stop = Event()
    assert read_handwritten([buf.getvalue()], 4, stop) is None
    stop.set()
    with pytest.raises(ValueError, match="annullata"):
        read_handwritten([buf.getvalue()], 4, stop)
