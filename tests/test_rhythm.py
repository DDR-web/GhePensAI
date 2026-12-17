import numpy as np
import pytest

from ghepensai.notation.bass import Note, RawPerformance, clean_tails
from ghepensai.notation.rhythm import quantize
from ghepensai.notation.tablature import TUNINGS, text_tab


def note(start, end, pitch=36, velocity=80, confidence=0.8):
    return Note(pitch, start, end, velocity, confidence)


def test_tail_is_not_a_new_note():
    notes = [note(2.98, 3.21, 41), note(3.21, 3.27, 40, 50), note(3.4, 3.71, 34),
             note(3.71, 3.75, 35, 49), note(3.81, 4.1, 34)]
    assert clean_tails(notes, np.array([298, 340, 381])) == [
        note(2.98, 3.27, 41), note(3.4, 3.75, 34), notes[-1]]
    assert clean_tails(notes, np.array([298, 321, 340, 371, 381])) == notes


def test_attack_recovered():
    notes = [note(0, .06, 37, 80, .1), note(.06, .33)]
    assert clean_tails(notes, np.array([0])) == [note(0, .33)]
    assert clean_tails(notes, np.array([0, 6])) == notes


def test_sixteenths_triplets_and_rests():
    notes = [note(i/8, (i+1)/8) for i in range(4)]
    notes.extend(note(.5+i/6, .5+(i+1)/6) for i in range(3))
    r = quantize(RawPerformance(2, notes), [0, .5, 1, 1.5, 2], [0, 2], "Beat This!")
    events = r["bars"][0]["events"]
    assert [e["label"] for e in events] == ["1/16"]*4 + ["1/8T"]*3 + ["1/2"]
    assert [e["note"] for e in events] == [*range(7), None]
    assert sum(e["length"] for e in events) == 48


def test_tempo_change_and_ties():
    beats = [0, .5, 1, 1.5, 2, 2.4, 2.8, 3.2, 3.6]
    notes = [note(1.51, 2.39), note(2.41, 2.79)]
    r = quantize(RawPerformance(3.6, notes), beats, [0, 2], "Beat This!")
    a, b = r["bars"]
    assert a["events"][-1]["label"] == b["events"][0]["label"] == '1/4'
    assert b["events"][0]["tied"] and b["events"][0]["note"] == 0
    assert b["events"][1]["offset"] == 12
    data = dict(title="test", rhythm=r, notes=[vars(n) for n in notes])
    txt = text_tab(data, TUNINGS["standard"])
    assert "Battuta 2" in txt and "~" in txt and "P1/2" in txt


def test_pickup_three_beats_and_missing_pulse():
    beats = [0, .5, 1, 1.5, 2.5, 3, 3.5, 4]
    r = quantize(RawPerformance(4, [note(.15, .41)]), beats, [.5, 2, 3.5], "Beat This!")
    assert r["meter"] == 3
    assert r["bars"][1]["start"] == .5
    assert all(sum(e["length"] for e in b["events"]) == 36 for b in r["bars"])


@pytest.mark.parametrize("beats", [[], [0], [0,.5,.5], [0,.4,np.nan]])
def test_no_grid(beats):
    assert quantize(RawPerformance(2, [note(0, .25)]), beats, [], "librosa") is None
