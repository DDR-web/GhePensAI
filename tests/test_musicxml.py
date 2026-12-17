from xml.etree import ElementTree as ET

from ghepensai.notation.bass import Note, RawPerformance
from ghepensai.notation.musicxml import figures, musicxml
from ghepensai.notation.rhythm import quantize
from ghepensai.notation.tablature import TUNINGS


def test_musicxml_bass():
    notes = [Note(26, i / 6, (i + 1) / 6, 90, .8) for i in range(3)]
    notes.append(Note(34, 1.5, 2.75, 90, .8))
    rhythm = quantize(RawPerformance(4, notes), [i/2 for i in range(9)], [0,2,4], "Beat This!")
    data = dict(title="Prova & <basso>", rhythm=rhythm, notes=[vars(n) for n in notes])
    root = ET.fromstring(musicxml(data, TUNINGS["drop_d"]))
    assert root.findtext("movement-title") == data["title"]
    assert root.findtext(".//clef/sign") == "F"
    assert root.findtext(".//clef/line") == "4"
    assert root.findtext(".//transpose/octave-change") == "-1"
    assert root.findtext(".//pitch/step") == "D"
    assert root.findtext(".//pitch/octave") == "2"
    assert root.findtext(".//technical/string") == "4"
    assert root.findtext(".//technical/fret") == "0"
    assert len(root.findall(".//time-modification")) == 3
    assert root.find(".//rest") is not None
    assert root.find(".//dot") is not None
    assert [t.get("type") for t in root.findall(".//tie")] == ["start","stop"]
    assert [t.get("type") for t in root.findall(".//tied")] == ["start","stop"]
    assert root.findtext(".//pitch/alter") == "1"
    for measure in root.findall(".//measure"):
        assert sum(int(d.text) for d in measure.findall("note/duration")) == 48


def test_all_durations():
    for length in range(1,49):
        assert sum(figures(length)) == length
