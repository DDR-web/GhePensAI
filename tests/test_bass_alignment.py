"""Regressioni su ottave, portamenti e stacchi fra pizzicati."""

import numpy as np

from ghepensai.notation.bass import Note, RawPerformance, correct_octave, recover_gaps, refine_attacks
from ghepensai.notation.pitch import RATE
from ghepensai.notation.rhythm import quantize


def test_nearby_energy_is_not_a_subharmonic():
    t = np.arange(round(RATE * .18)) / RATE
    # Si1 con residui della separazione ai bordi delle vecchie bande.
    f = 440 * 2 ** ((35 - 69) / 12)
    audio = np.sin(2 * np.pi * f * t)
    for partial in (f / 2 + 5, 1.5 * f - 5):
        audio += .19 * np.sin(2 * np.pi * partial * t)
    assert correct_octave(35, audio) == 35


def test_slide_or_two_plucks():
    energy = np.r_[np.zeros(10), np.ones(50)]
    pitches = np.r_[np.zeros(10), np.full(10, 36), np.linspace(36, 38, 5), np.full(35, 38)]
    head = Note(36, .1, .21, 70, .15)
    target = Note(38, .25, .6, 62, .8)
    for detected in ([target], [head, target]):
        notes = refine_attacks(detected, np.array([10]), energy, pitches, lambda: None)
        assert len(notes) == 1
        assert notes[0].pitch == 38 and notes[0].start == .1
    assert refine_attacks([head, target], np.array([10, 25]), energy, pitches,
                          lambda: None) == [head, target]


def test_short_gap_requires_new_attack_and_matching_period():
    notes = [Note(28, 0, .3, 70, .7), Note(28, .6, .9, 70, .7)]
    audio = np.sin(2 * np.pi * 55 * np.arange(RATE) / RATE)
    energy = np.ones(100)
    pitches = np.full(100, 33)
    assert recover_gaps(notes, energy, pitches, audio, lambda: None) == notes
    energy[30:32] = 0
    recovered = recover_gaps(notes, energy, pitches, audio, lambda: None)
    assert [n.pitch for n in recovered] == [28, 33, 28]
    assert recovered[1].start == .32 and recovered[1].end == .6
    assert recover_gaps(notes, energy, pitches + 1, audio, lambda: None) == notes


def test_detached_eighths_no_phantom_edge_bars():
    notes = [Note(key, base + a, base + b, 70, .8)
             for base in (1, 3)
             for key, a, b in [(31, 0, .53), (31, .75, .91), (38, 1, 1.36), (38, 1.5, 1.91)]]
    r = quantize(RawPerformance(5.18, notes), np.arange(.5, 5.1, .5), [1, 3, 5], "test")
    assert [bar["start"] for bar in r["bars"]] == [1, 3]
    for bar in r["bars"]:
        assert [e["length"] for e in bar["events"]] == [12, 6, 6, 12, 12]
        assert bar["events"][1]["note"] is None


def test_repeated_sixteenth_rests_stay_short():
    notes = [Note(36, i / 4, i / 4 + .125, 70, .9) for i in range(8)]
    r = quantize(RawPerformance(2, notes), np.arange(0, 2.1, .5), [0, 2], "test")
    events = r["bars"][0]["events"]
    assert len(events) == 16 and all(e["length"] == 3 for e in events)


def test_quiet_note_in_fade_after_silence_is_not_a_tail():
    from ghepensai.notation.bass import clean_tails

    notes = [Note(31, .05, .61, 22, .7), Note(31, .90, 1.03, 11, .43)]
    assert clean_tails(notes, np.array([5]), energy=np.ones(105)) == notes


def test_tuning_requires_consensus_across_notes_and_time():
    from ghepensai.notation.bass import _tuning_offset

    pitches = np.repeat([28, 33, 38, 43], 120)
    prob = np.ones_like(pitches)
    for shift in (-.41, .32):
        assert np.isclose(_tuning_offset(pitches + shift, prob), shift)
    assert _tuning_offset(np.full(480, 38.3), prob) == 0
    assert _tuning_offset(pitches + np.repeat([.3, -.3], 240), prob) == 0
    assert _tuning_offset(pitches + .3, prob * .1) == 0


def test_articulations_without_percussive_transients():
    from ghepensai.notation.bass import transcribe
    from ghepensai.notation.benchmark import articulation_corpus, metrics

    for name, audio, sr, truth in articulation_corpus(10):
        if name.startswith("soft"):
            notes = transcribe(audio, sr).notes
            result = metrics(truth, notes)
            assert result["correct"] >= 16
            assert len(notes) <= len(truth)


def test_tremolo_preserves_one_attack():
    from ghepensai.notation.bass import transcribe

    t = np.arange(2 * RATE) / RATE
    phase = 2 * np.pi * 110 * t
    tone = np.sin(phase) + .5 * np.sin(2 * phase) + .25 * np.sin(3 * phase)
    modulated = tone * (.6 + .34 * np.sin(2 * np.pi * 4 * t))
    assert [n.pitch for n in transcribe(modulated, RATE).notes] == [45]


def test_continuous_slide_and_rearticulated_semitone():
    notes = [Note(40, 0, .3, 80, .8), Note(39, .3, .40, 75, .6), Note(38, .4, .8, 80, .8)]
    contour = np.r_[np.full(25, 40), np.linspace(40, 38, 20), np.full(35, 38)]
    energy = np.ones_like(contour)
    slide = refine_attacks(notes, np.array([0]), energy, contour, lambda: None)
    assert [(n.pitch, n.end) for n in slide] == [(40, .4), (38, .8)]
    assert refine_attacks(notes, np.array([0, 30]), energy, contour, lambda: None) == notes
    distinct = np.repeat([40, 39, 38], [30, 10, 40])
    assert refine_attacks(notes, np.array([0]), energy, distinct, lambda: None) == notes


def test_repeated_rhythm_supports_ambiguous_release_only():
    notes = []
    for i, duration in enumerate([1.05, 1.08, 1.3, .5]):
        for key, start, end in [(36, 0, duration), (39, 1.5, 2), (43, 2, 4)]:
            notes.append(Note(key + i, 2*i + start/2, 2*i + end/2, 70, .9))
    result = quantize(RawPerformance(8, notes), np.arange(0, 8.1, .5), [0, 2, 4, 6], "test")
    assert [bar["events"][0]["length"] for bar in result["bars"]] == [12, 12, 12, 6]
    assert notes[6].end == 4.65
