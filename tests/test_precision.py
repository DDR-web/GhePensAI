import numpy as np
from fastapi.testclient import TestClient

from ghepensai.aggregator.aligner import ChordTextAligner
from ghepensai.chord_detector.neural_btc import NeuralBTCChordRecognizer
from ghepensai.models import ChordEvent, ChordTimeline, Transcript, WordEvent
from ghepensai.notation.bass import Note, clean_tails
from ghepensai.notation.rhythm import _grid
from ghepensai.server.app import create_app
from ghepensai.server.store import ProjectStore
from tests.test_v3_studio import _build_sample_project


def test_joint_boundaries():
    events = [ChordEvent(start_time=a,end_time=b,chord_label=c)
              for a,b,c in [(0,1.08,"C"),(1.08,1.95,"G"),(1.95,2.1,"D"),(2.1,3,"F"),(3.1,4,"C")]]
    out = NeuralBTCChordRecognizer._snap_to_beats(events,np.arange(5),None,.14)
    assert out[0].end_time == out[1].start_time == 1
    assert all(a.end_time == b.start_time for a,b in zip(out[:3],out[1:]))
    assert out[-1].start_time == 3.1
    assert all(e.start_time < e.end_time for e in out)
    assert events[0].end_time == 1.08


def test_syllables_and_spacing():
    tr = Transcript(language="it",language_probability=1,raw_text="cantare",
                    words=[WordEvent(text="cantare",start_time=0,end_time=3,probability=1)])
    tl = ChordTimeline(bpm=120,events=[
        ChordEvent(start_time=0,end_time=1.1,chord_label="Fmaj7"),
        ChordEvent(start_time=1.1,end_time=3,chord_label="C")])
    line = ChordTextAligner().align(tl,tr)[0]
    assert line.chord_positions == [0,3]
    assert "Fmaj7" in line.render_chord_line()


def test_preserve_edits(tmp_path):
    p = _build_sample_project(tmp_path)
    store = ProjectStore(tmp_path/"projects")
    store.save(p)
    path = "/api/projects/" + p.project_id
    a,b = p.song_sheet.sections[0].lines[0].chords_detail
    with TestClient(create_app(store=store,auto_shutdown=False)) as client:
        for patch in [dict(chord_id=a.id,delete=True),dict(chord_id=b.id,new_label="G7"),
                      dict(chord_id=b.id,new_char_position=22)]:
            assert client.patch(path+"/chord",json=patch).status_code==200
        for _ in range(2):
            r=client.post(path+"/realign-lyrics",json={"custom_lyrics":p.transcript.raw_text})
            assert r.status_code==200, r.text
            saved=store.get(p.project_id)
            assert [(c.chord_label,c.char_position) for sec in saved.song_sheet.sections
                    for line in sec.lines for c in line.chords_detail]==[("G7",22)]


def test_spurious_beat():
    for false in (.95,1.0,1.05):
        beats=sorted([0,.5,1,1.5,2,2.5,3,3.5,false])
        grid,meter=_grid(beats,[0,2],4)
        assert meter==4
        np.testing.assert_allclose(grid,np.arange(0,4.1,.5))


def test_legato_vs_decay():
    notes=[Note(33,0,.3,80,.9),Note(34,.3,.38,60,.85)]
    assert clean_tails(notes,np.array([0]))==notes
    pitches=np.r_[np.full(30,33),np.full(8,34)]
    energy=np.ones(38)
    assert clean_tails(notes,np.array([0]),pitches,energy)==notes
    energy[-3:]=.25
    assert len(clean_tails(notes,np.array([0]),pitches,energy))==1


def test_transpose_keeps_positions(tmp_path):
    from ghepensai.chord_detector.theory import transform_song_sheet
    p = _build_sample_project(tmp_path)
    line = p.song_sheet.sections[0].lines[0]
    line.chords_detail[1].char_position = 2
    line.sync_from_details()
    out = transform_song_sheet(p.song_sheet, semitones=2, notation="it")
    result = out.sections[0].lines[0]
    assert result.chord_positions == [0,2]
    assert result.render_chord_line().splitlines()[1].startswith("  ")


def test_ambiguous_edit_is_not_applied(tmp_path):
    import pytest
    from ghepensai.aggregator.corrections import remember, restore
    p = _build_sample_project(tmp_path)
    line = p.song_sheet.sections[0].lines[0]
    chord = line.chords_detail[0]
    remember(p,chord.id,"G",None,False)
    line.chords_detail.append(chord.model_copy())
    with pytest.raises(ValueError,match="ambigua"):
        restore(p)
    assert chord.chord_label == "Am"
