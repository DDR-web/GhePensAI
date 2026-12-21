import pytest

from ghepensai.notation.tablature import DEFAULT_FRETS, TUNINGS, detect_tuning, fingering, text_tab


def notes(*pitches):
    return [dict(pitch=p, start=i / 4, end=(i+1) / 4) for i, p in enumerate(pitches)]


@pytest.mark.parametrize("tuning", TUNINGS.values())
def test_playable_range(tuning):
    pitches = range(20, 74)
    positions = fingering(notes(*pitches), tuning)
    assert len(positions) == len(pitches)
    for pitch, pos in zip(pitches, positions):
        if tuning.pitches[-1] <= pitch <= tuning.pitches[0] + DEFAULT_FRETS:
            assert 0 <= pos.fret <= DEFAULT_FRETS
            assert tuning.pitches[pos.string - 1] + pos.fret == pitch
        else:
            assert pos is None


def test_phrase_and_breaks():
    t = TUNINGS["standard"]
    assert fingering([], t) == []
    assert fingering(notes(28, 33, 38, 43), t) == [(4, 0), (3, 0), (2, 0), (1, 0)]
    assert fingering(notes(28, 33, 28), t) == [(4, 0), (4, 5), (4, 0)]
    phrase = notes(28, 33)
    phrase[1].update(start=2, end=3)
    assert fingering(phrase, t) == [(4, 0), (3, 0)]
    assert fingering(notes(28, 25, 33), t) == [(4, 0), None, (3, 0)]


def test_text():
    result = text_tab(dict(title="Prova", notes=notes(*([26] * 16), 69)), TUNINGS["drop_d"])
    assert "24 tasti" in result
    assert "0:04.000" in result
    assert " D|" + "-0--" * 16 + "|" in result
    assert "?" in result


def test_detect_tuning_recognizes_drop_d_and_eb():
    assert detect_tuning([]) == "standard"
    assert detect_tuning(notes(28, 33, 38, 43, 67)) == "standard"
    assert detect_tuning(notes(26, 33, 38, 43)) == "drop_d"
    assert detect_tuning(notes(27, 32, 37, 42)) == "eb"
    assert detect_tuning(notes(27, 67)) == "drop_d"
