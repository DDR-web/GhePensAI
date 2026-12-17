import pytest

from ghepensai.notation.tablature import TUNINGS, fingering, text_tab


def notes(*pitches):
    return [dict(pitch=p, start=i / 4, end=(i+1) / 4) for i, p in enumerate(pitches)]


@pytest.mark.parametrize("tuning", TUNINGS.values())
def test_playable_range(tuning):
    pitches = range(20, 72)
    positions = fingering(notes(*pitches), tuning)
    assert len(positions) == len(pitches)
    for pitch, pos in zip(pitches, positions):
        if tuning.pitches[-1] <= pitch <= tuning.pitches[0] + 20:
            assert 0 <= pos.fret <= 20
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
    result = text_tab(dict(title="Prova", notes=notes(*([26] * 16), 65)), TUNINGS["drop_d"])
    assert "0:04.000" in result
    assert " D|" + "-0--" * 16 + "|" in result
    assert "?" in result
