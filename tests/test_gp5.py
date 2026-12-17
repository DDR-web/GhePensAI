from io import BytesIO

import guitarpro
import pytest
from guitarpro import models as gp

from ghepensai.notation.gp5 import gp5
from ghepensai.notation.tablature import TUNINGS


@pytest.mark.parametrize("tuning", TUNINGS.values(), ids=TUNINGS.keys())
@pytest.mark.parametrize("meter", [3, 4])
def test_gp5_roundtrip(tuning, meter):
    def event(note, length, tied=False):
        return dict(note=note, length=length, tied=tied)

    notes = [
        dict(pitch=p, start=i, end=i + .5, velocity=95)
        for i, p in enumerate([tuning.pitches[-1], 40, 23])
    ]
    bars = [
        dict(events=[event(0, 4), event(None, 4), event(0, 4),
                     event(None, 12 * (meter - 2)), event(1, 12)]),
        dict(events=[event(1, 9, True), event(2, 3), event(0, 15),
                     event(None, 12 * meter - 27)]),
    ]
    score = dict(title="Città 🎶", notes=notes, rhythm=dict(meter=meter, bpm=119.8, ppq=12, bars=bars))
    song = guitarpro.parse(BytesIO(gp5(score, tuning)))
    assert song.versionTuple == (5, 1, 0)
    assert song.tempo == 120
    assert song.title == "Città ?"
    track, = song.tracks
    assert track.channel.instrument == 33 and track.fretCount == 20
    assert tuple(s.value for s in track.strings) == tuning.pitches
    for measure in track.measures:
        assert measure.header.timeSignature.numerator == meter
        assert sum(b.duration.time for b in measure.voices[0].beats) == meter * 960
    first, second = [m.voices[0].beats for m in track.measures]
    assert all(b.duration.tuplet == gp.Tuplet(3, 2) for b in first[:3])
    assert first[1].status == gp.BeatStatus.rest
    assert (first[0].notes[0].string, first[0].notes[0].value) == (4, 0)
    assert second[0].duration.isDotted
    assert second[0].notes[0].type == gp.NoteType.tie
    assert second[0].notes[0].realValue == first[-1].notes[0].realValue == 40
    assert second[1].status == gp.BeatStatus.rest and "MIDI 23" in second[1].text
    assert second[3].notes[0].type == gp.NoteType.tie
