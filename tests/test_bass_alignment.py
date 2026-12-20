"""Regressioni su ottave, portamenti e stacchi fra pizzicati."""

import xml.etree.ElementTree as ET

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


def test_benchmark_distinguishes_splits_repetitions_and_octaves():
    from ghepensai.notation.benchmark import metrics

    def note(start, end, pitch=33):
        return Note(pitch, start, end, 80, 1)

    truth = [note(0, 1), note(1, 2), note(2, 3)]
    predicted = [note(0, .4), note(.4, 1), note(1.05, 2), note(2, 3, 45)]
    assert metrics(truth, predicted) == dict(
        reference=3, predicted=4, onset=3, correct=2, offset=1, octave=1, false_reattacks=1
    )
    assert metrics(truth, [])["false_reattacks"] == 0
    assert metrics(truth, [note(0, .96), note(.96, 1), note(1, 2)])["false_reattacks"] == 0


def test_idmt_reads_full_recording_and_performed_pitch(tmp_path):
    import soundfile as sf

    from ghepensai.notation.benchmark import idmt_corpus

    (tmp_path / "annotation").mkdir()
    (tmp_path / "audio").mkdir()
    (tmp_path / "annotation/001.xml").write_text("""
    <instrumentRecording>
      <globalParameter><audioFileName>001.wav</audioFileName></globalParameter>
      <transcription><event><pitch>28</pitch><onsetSec>0.1</onsetSec>
        <offsetSec>0.75</offsetSec></event></transcription>
    </instrumentRecording>""")
    sf.write(tmp_path / "audio/001.wav", np.zeros(44100), 44100)
    name, audio, sr, truth = next(idmt_corpus(tmp_path))
    assert (name, len(audio), sr) == ("001", 44100, 44100)
    assert truth == [Note(28, .1, .75, 100, 1)]


def test_periodic_tail_extends_note_but_preserves_new_pluck():
    from ghepensai.notation.bass import _articulations, attacks

    t = np.arange(round(.3 * RATE)) / RATE
    tone = np.sin(2 * np.pi * 55 * t) * np.exp(-3 * t)
    first = Note(33, 0, .2, 90, .7)
    tail = Note(33, .2, .3, 60, .4)

    def detect(audio, second):
        energy, _ = attacks(audio, lambda: None)
        return _articulations([first, second], audio, energy, [20],
                              np.full(len(energy), 33), 0, lambda: None)

    assert detect(tone, tail) == [Note(33, 0, .3, 90, .7)]
    assert detect(np.where(t < .2, tone, -tone), tail) == [first, tail]
    for second in (Note(33, .2, .3, 60, .95), Note(33, .2, .3, 100, .4),
                   Note(33, .21, .3, 60, .4), Note(34, .2, .3, 60, .4)):
        assert detect(tone, second) == [first, second]


def test_release_requires_a_sustained_drop_and_respects_the_next_attack():
    from ghepensai.notation.bass import refine_releases

    notes = [Note(33, 0, .3, 90, .7), Note(36, .4, .6, 90, .7)]
    energy = np.r_[np.ones(20), np.full(20, .1), np.ones(21)]
    result = refine_releases(notes, energy, lambda: None)
    assert result == [Note(33, 0, .2, 90, .7), notes[1]]
    energy[32] = .8
    assert refine_releases(notes, energy, lambda: None) == notes


def test_slap_recovery_needs_multiple_partials_and_leaves_silence():
    from ghepensai.notation.bass import attacks, refine_transients

    t = np.arange(RATE) / RATE
    phase = 2 * np.pi * 110 * t
    gate = (t >= .2) & (t < .35)

    def detect(x):
        energy, _ = attacks(x, lambda: None)
        return refine_transients([], x, energy, [20], 0, lambda: None)

    assert not detect(np.zeros_like(t))
    assert not detect(gate * np.random.default_rng(42).normal(size=len(t)))
    assert not detect(gate * np.sin(phase))
    notes = detect(gate * sum(np.sin(h * phase) for h in (2, 3, 4, 5)))
    assert len(notes) == 1 and notes[0].pitch == 45
    assert notes[0].start == .2 and .34 <= notes[0].end <= .38


def test_harmonic_over_ringing_string_and_weak_fundamental():
    from ghepensai.notation.bass import attacks, refine_transients

    t = np.arange(RATE) / RATE
    phase = 2 * np.pi * 110 * t
    note = Note(45, .4, .8, 90, .7)

    def detect(x):
        energy, _ = attacks(x, lambda: None)
        return refine_transients([note], x, energy, [40], 0, lambda: None)

    high = (t >= .4) * (np.sin(2 * phase) + .25 * np.sin(4 * phase))
    ringing = .5 * np.sin(2 * np.pi * 294 * t)
    # Il segnale precedente è già presente all'inizio del file.
    assert detect(high + ringing)[-1].pitch == 57
    assert detect(high + (t >= .4) * .32 * np.sin(3 * phase)) == [note]
    assert detect(high + (t >= .4) * .25 * np.sin(phase)) == [note]


def test_rest_metrics_exclude_edges_and_microgaps():
    from ghepensai.notation.benchmark import idmt_metrics

    notes = [Note(33, .1, .2, 80, 1), Note(35, .28, .4, 80, 1), Note(33, .45, .6, 80, 1)]

    events = [ET.fromstring("<event><excitationStyle>ST</excitationStyle></event>")] * 3
    counts = idmt_metrics(notes, notes, events)
    assert counts["rest_correct"] == counts["rest_reference"] == counts["rest_predicted"] == 1
    assert counts["ST_correct"] == 3 and counts["HA_correct"] == 0
    assert idmt_metrics(notes, [], events)["rest_correct"] == 0


def test_damping_can_expose_a_rest_even_when_pitch_continues():
    from ghepensai.notation.bass import refine_releases

    notes = [Note(36, 0, .45, 80, .8), Note(36, .45, .70, 90, .9)]
    energy = np.r_[np.ones(25), np.full(20, .12), np.ones(26)]
    # La finestra RMS centrata vede il nuovo attacco due frame prima.
    energy[43:45] = .8
    refined = refine_releases(notes, energy, lambda: None)
    assert refined == [Note(36, 0, .25, 80, .8), notes[1]]
    energy[34:43] = .7
    assert refine_releases(notes, energy, lambda: None) == notes
    energy[:43] = np.linspace(1, .1, 43)
    assert refine_releases(notes, energy, lambda: None) == notes


def test_voiced_gap_uses_the_attack_and_leaves_silence_noise_and_other_pitches():
    from ghepensai.notation.bass import _close_voiced_gap, attacks

    left = Note(33, 0, .25, 70, .8)
    right = Note(45, .35, .6, 90, .9)
    t = np.arange(RATE) / RATE

    def close(x, peaks):
        energy, _ = attacks(x, lambda: None)
        return _close_voiced_gap(left, right, energy, x, peaks, 0)

    low = np.sin(2 * np.pi * 55 * t)
    high = np.sin(2 * np.pi * 110 * t)
    assert close(low, [35]) == (Note(33, 0, .35, 70, .8), right)
    assert close(high, [25]) == (left, Note(45, .25, .6, 90, .9))
    assert close(np.where((t >= .25) & (t < .35), 0, low), [35]) == (left, right)
    assert close(np.random.default_rng(42).normal(size=len(t)), [35]) == (left, right)
    assert close(np.sin(2 * np.pi * 82.4 * t), [35]) == (left, right)


def test_quiet_resonance_between_attacks_and_new_quiet_note():
    from ghepensai.notation.bass import attacks, refine_transients

    t = np.arange(RATE) / RATE
    left = Note(33, 0, .2, 80, .9)
    right = Note(36, .45, .8, 80, .9)
    middle = Note(45, .25, .4, 30, .6)
    loud = (t < .18) | (t >= .45)

    def detect(before):
        x = np.where(loud, 1, .1) * np.sin(2 * np.pi * np.where(t < .25, before, 110) * t)
        energy, _ = attacks(x, lambda: None)
        return refine_transients([left, middle, right], x, energy, [], 0, lambda: None)

    assert detect(110) == [left, right]
    assert detect(55) == [left, middle, right]


def test_performance_midi_preserves_overlapping_notes_and_elapsed_time():
    from types import SimpleNamespace

    from ghepensai.notation.benchmark import _performance_midi, _rests

    def msg(dt, velocity, key=33):
        return SimpleNamespace(time=dt, type="note_on", channel=0, note=key, velocity=velocity)

    assert _performance_midi([msg(0, 0), msg(.5, 65), msg(.25, 70), msg(.25, 0)]) == [
        Note(33, .75, 1, 70, 1)
    ]
    notes = _performance_midi([
        msg(0, 60), msg(.125, 70), msg(.125, 0), msg(.125, 80, 36), msg(.125, 0, 36),
        msg(.25, 0), SimpleNamespace(time=.125, type="set_tempo"), msg(.125, 60), msg(.25, 0)
    ])
    assert [(n.start, n.end) for n in notes] == [(0, .25), (.125, .75), (.375, .5), (1, 1.25)]
    assert [(n.start, n.end) for n in _rests(notes)] == [(.75, 1)]


def test_filobass_checks_long_and_quiet_rests_separately():
    from ghepensai.notation.benchmark import filobass_metrics

    notes = [Note(33, 0, .2, 80, 1), Note(35, .3, .5, 80, 1), Note(33, .7, .9, 80, 1)]
    audio = np.ones((1000, 2))
    audio[200:300] = 0
    counts = filobass_metrics(notes, notes[:2], audio, 1000)
    assert counts == dict(rest_reference=2, rest_predicted=1, rest_correct=1,
                          long_rest_reference=1, long_rest_predicted=0, long_rest_correct=0,
                          quiet_reference=1, quiet_correct=1)


def test_audio_annotations_count_only_reviewed_windows_and_distinguish_coverage():
    from ghepensai.notation.benchmark import audio_rest_metrics

    notes = [Note(33, 0, .20, 80, 1), Note(34, .28, .50, 80, 1),
             Note(33, .85, 1, 80, 1), Note(36, 1.1, 1.4, 80, 1)]
    windows = [(20, 28, "rest"), (60, 85, "rest"), (90, 120, "continuous"),
               (150, 170, "uncertain")]
    assert audio_rest_metrics(windows, notes) == dict(
        short_reference=1, short_matched=1, short_covered=1,
        long_reference=1, long_matched=0, long_covered=1,
        controls=1, controls_with_rest=1, uncertain=1
    )
    assert audio_rest_metrics(windows, [])["short_matched"] == 0


def test_audio_reference_is_complete_and_disjoint():
    from pathlib import Path

    from ghepensai.notation.benchmark import audio_reference

    refs = audio_reference(Path(__file__).resolve().parents[1] / "docs/filobass-pause.csv")
    assert len(refs) == 48
    labels = [tag for intervals in refs.values() for _, _, tag in intervals]
    assert (labels.count("rest"), labels.count("continuous"), labels.count("uncertain")) == (78, 48, 17)


def test_short_damping_survives_pitch_bleed_and_keeps_attacks():
    from ghepensai.notation.bass import _short_rest, refine_releases

    for length in (8, 10, 14):
        following = Note(36, .40, .80, 90, .85)
        energy = np.ones(81)
        end = 40 - length
        energy[end:38] = .08
        # Anche con un residuo ai bordi e una fine tardiva di pYIN.
        energy[end:end + 2] = [.4, .25]
        for late in (.34, .40):
            notes = [Note(36, 0, late, 70, .8), following]
            assert _short_rest(*notes, energy) == Note(36, 0, end / 100, 70, .8)
            # A 140 ms il filtro precedente ha già aperto una pausa a 130 ms
            # sul secondo frame del decadimento. Quel confine rimane invariato.
            expected = .27 if length == 14 else end / 100
            assert refine_releases(notes, energy, lambda: None) == [
                Note(36, 0, expected, 70, .8), following
            ]


def test_short_rest_requires_a_quiet_core_and_two_clear_notes():
    from ghepensai.notation.bass import _short_rest

    left = Note(36, 0, .4, 70, .8)
    right = Note(38, .4, .7, 85, .9)
    energy = np.ones(71)
    energy[30:38] = .10
    energy[34] = .55
    assert _short_rest(left, right, energy) == left
    energy[34] = .10
    energy[40:] = .2
    assert _short_rest(left, right, energy) == left
    energy[40:] = 1
    for end in (.32, .25, .20):
        existing = Note(36, 0, end, 70, .8)
        assert _short_rest(existing, right, energy) == existing
