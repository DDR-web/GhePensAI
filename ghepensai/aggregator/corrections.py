"""Correzioni indicizzate dai tempi originali, indipendenti dai numeri di riga."""
from difflib import SequenceMatcher

from ghepensai.models import ChordCorrection, SongProject


def _items(sheet):
    for section in sheet.sections:
        for line in section.lines:
            for chord in line.chords_detail:
                yield line, chord


def remember(project: SongProject, chord_id, label, position, deleted):
    for line, chord in _items(project.song_sheet):
        if chord.id != chord_id:
            continue
        edits = project.chord_corrections
        edit = next((e for e in edits if e.start_time == chord.start_time
                     and e.end_time == chord.end_time), None)
        if edit is None:
            edit = ChordCorrection(start_time=chord.start_time, end_time=chord.end_time)
            edits.append(edit)
        if label and label.strip():
            edit.label = label.strip()
        if position is not None:
            edit.position = max(0, position)
            edit.line_text = line.clean_line_text
        edit.deleted = deleted
        return


def restore(project: SongProject):
    by_time = {}
    for line, chord in _items(project.song_sheet):
        by_time.setdefault((chord.start_time, chord.end_time), []).append((line, chord))
    for edit in project.chord_corrections:
        matches = by_time.get((edit.start_time, edit.end_time), [])
        if not matches and edit.deleted:
            continue
        if len(matches) != 1:
            raise ValueError(f"Correzione a {edit.start_time:g} s ambigua. Il foglio originale è intatto.")
        line, chord = matches[0]
        if edit.deleted:
            line.chords_detail.remove(chord)
        else:
            if edit.label:
                chord.chord_label = edit.label
            if edit.position is not None:
                pos = edit.position
                if line.clean_line_text != edit.line_text:
                    blocks = SequenceMatcher(None, edit.line_text, line.clean_line_text, autojunk=False)
                    for old, new, size in blocks.get_matching_blocks():
                        if old <= pos < old + size:
                            pos += new - old
                            break
                    else:
                        pos = min(pos, len(line.clean_line_text))
                chord.char_position = pos
        line.sync_from_details()
