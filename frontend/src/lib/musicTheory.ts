/**
 * GhePensAI Studio v3.0 — Client-Side Music Theory Engine
 * Specchio 0ms di `ghepensai/chord_detector/theory.py` per:
 *  - Conversione istantanea C-D-E <-> Do-Re-Mi
 *  - Trasposizione [-12..+12] semitoni
 *  - Semplificazione Completi <-> Semplificati
 *  - Voicing SVG per Diagrammi Chitarra (6 corde) e Pianoforte (ottava)
 */
import type { NotationMode, VocabMode } from '../types';

const EN_SHARPS = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
const EN_FLATS  = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
const IT_SHARPS = ['Do', 'Do#', 'Re', 'Re#', 'Mi', 'Fa', 'Fa#', 'Sol', 'Sol#', 'La', 'La#', 'Si'];
const IT_FLATS  = ['Do', 'Reb', 'Re', 'Mib', 'Mi', 'Fa', 'Solb', 'Sol', 'Lab', 'La', 'Sib', 'Si'];

const EN_TO_PC: Record<string, number> = {
  C: 0, 'B#': 0, 'C#': 1, Db: 1, D: 2, 'D#': 3, Eb: 3, E: 4, Fb: 4,
  F: 5, 'E#': 5, 'F#': 6, Gb: 6, G: 7, 'G#': 8, Ab: 8, A: 9, 'A#': 10, Bb: 10, B: 11, Cb: 11,
};

const IT_TO_PC: Record<string, number> = {
  Do: 0, 'Si#': 0, 'Do#': 1, Reb: 1, Re: 2, 'Re#': 3, Mib: 3, Mi: 4, Fab: 4,
  Fa: 5, 'Mi#': 5, 'Fa#': 6, Solb: 6, Sol: 7, 'Sol#': 8, Lab: 8, La: 9, 'La#': 10, Sib: 10, Si: 11, Dob: 11,
};

const IT_RE = /^(Sol|Do|Re|Mi|Fa|La|Si)([#b]?)(.*)$/i;
const EN_RE = /^([A-G])([#b]?)(.*)$/;

function parseNotePrefix(token: string): { pc: number; isFlat: boolean; rest: string } | null {
  const t = token.trim();
  if (!t) return null;
  const mIt = IT_RE.exec(t);
  if (mIt) {
    const root = mIt[1].charAt(0).toUpperCase() + mIt[1].slice(1).toLowerCase();
    const acc = mIt[2];
    const pc = IT_TO_PC[`${root}${acc}`];
    if (pc !== undefined) return { pc, isFlat: acc === 'b', rest: mIt[3] };
  }
  const mEn = EN_RE.exec(t);
  if (mEn) {
    const root = mEn[1].toUpperCase();
    const acc = mEn[2];
    const pc = EN_TO_PC[`${root}${acc}`];
    if (pc !== undefined) return { pc, isFlat: acc === 'b', rest: mEn[3] };
  }
  return null;
}

function formatPc(pc: number, notation: NotationMode, preferFlat: boolean): string {
  const idx = ((pc % 12) + 12) % 12;
  if (notation === 'it') return preferFlat ? IT_FLATS[idx] : IT_SHARPS[idx];
  return preferFlat ? EN_FLATS[idx] : EN_SHARPS[idx];
}

export function simplifyChordLabel(label: string, mode: VocabMode): string {
  if (!label || label === 'N' || mode === 'full') return label;
  const base = label.split('/')[0].trim();
  const parsed = parseNotePrefix(base);
  if (!parsed) return base;
  const root = EN_SHARPS[parsed.pc];
  const q = parsed.rest;
  if (['m', 'min', 'm7', 'm9', 'm6', 'dim', 'dim7', 'm7b5', 'm(maj7)'].includes(q)) {
    return `${root}m`;
  }
  return root;
}

export function formatChordForDisplay(
  rawLabel: string,
  opts: { notation: NotationMode; semitones: number; vocabMode: VocabMode }
): string {
  if (!rawLabel || ['N', 'X', '?', '-'].includes(rawLabel.trim())) return rawLabel;

  let working = rawLabel.trim();
  if (opts.vocabMode === 'simplified') {
    working = simplifyChordLabel(working, 'simplified');
  }

  const parts = working.split('/');
  const main = parseNotePrefix(parts[0]);
  if (!main) return working;

  const newPc = ((main.pc + opts.semitones) % 12 + 12) % 12;
  const rootStr = formatPc(newPc, opts.notation, main.isFlat && opts.semitones === 0);
  let qual = main.rest;
  if (opts.notation === 'it' && qual === 'maj7') qual = '7+';
  if (opts.notation === 'en' && qual === '7+') qual = 'maj7';

  let out = `${rootStr}${qual}`;
  if (parts.length > 1 && parts[1].trim()) {
    const bass = parseNotePrefix(parts[1]);
    if (bass) {
      const bPc = ((bass.pc + opts.semitones) % 12 + 12) % 12;
      out += `/${formatPc(bPc, opts.notation, bass.isFlat && opts.semitones === 0)}${bass.rest}`;
    } else {
      out += `/${parts[1].trim()}`;
    }
  }
  return out;
}

export function toCanonicalEnChord(label: string, semitones = 0, vocabMode: VocabMode = 'full'): string {
  return formatChordForDisplay(label, { notation: 'en', semitones, vocabMode });
}

// ---------------------------------------------------------------------------
// Diagrammi Chitarra (6 corde: E A D G B e; -1 = X muta, 0 = vuota) & Piano
// ---------------------------------------------------------------------------

export interface GuitarVoicing {
  frets: [number, number, number, number, number, number];
  baseFret: number;
}

// Forme base CAGED / aperte più comuni; per accordi trasposti calcoliamo barré automatico
const OPEN_GUITAR_SHAPES: Record<string, [number, number, number, number, number, number]> = {
  C:     [-1, 3, 2, 0, 1, 0],
  Cmaj7: [-1, 3, 2, 0, 0, 0],
  C7:    [-1, 3, 2, 3, 1, 0],
  Cadd9: [-1, 3, 2, 0, 3, 0],
  Csus2: [-1, 3, 0, 0, 1, 3],
  Csus4: [-1, 3, 3, 0, 1, 1],
  D:     [-1, -1, 0, 2, 3, 2],
  Dm:    [-1, -1, 0, 2, 3, 1],
  D7:    [-1, -1, 0, 2, 1, 2],
  Dm7:   [-1, -1, 0, 2, 1, 1],
  Dmaj7: [-1, -1, 0, 2, 2, 2],
  Dsus2: [-1, -1, 0, 2, 3, 0],
  Dsus4: [-1, -1, 0, 2, 3, 3],
  E:     [0, 2, 2, 1, 0, 0],
  Em:    [0, 2, 2, 0, 0, 0],
  E7:    [0, 2, 0, 1, 0, 0],
  Em7:   [0, 2, 2, 0, 3, 0],
  Esus4: [0, 2, 2, 2, 0, 0],
  F:     [1, 3, 3, 2, 1, 1],
  Fm:    [1, 3, 3, 1, 1, 1],
  Fmaj7: [-1, -1, 3, 2, 1, 0],
  F7:    [1, 3, 1, 2, 1, 1],
  G:     [3, 2, 0, 0, 0, 3],
  G7:    [3, 2, 0, 0, 0, 1],
  Gmaj7: [3, 2, 0, 0, 0, 2],
  Gsus4: [3, 3, 0, 0, 1, 3],
  A:     [-1, 0, 2, 2, 2, 0],
  Am:    [-1, 0, 2, 2, 1, 0],
  A7:    [-1, 0, 2, 0, 2, 0],
  Am7:   [-1, 0, 2, 0, 1, 0],
  Amaj7: [-1, 0, 2, 1, 2, 0],
  Asus2: [-1, 0, 2, 2, 0, 0],
  Asus4: [-1, 0, 2, 2, 3, 0],
  B:     [-1, 2, 4, 4, 4, 2],
  Bm:    [-1, 2, 4, 4, 3, 2],
  B7:    [-1, 2, 1, 2, 0, 2],
  Bm7:   [-1, 2, 4, 2, 3, 2],
};

// Forme mobili E-shape (root sulla 6a corda, E=4) e A-shape (root sulla 5a corda, A=9)
const E_BARRE: Record<string, [number, number, number, number, number, number]> = {
  '':     [0, 2, 2, 1, 0, 0],
  m:      [0, 2, 2, 0, 0, 0],
  '7':    [0, 2, 0, 1, 0, 0],
  m7:     [0, 2, 0, 0, 0, 0],
  maj7:   [0, 2, 1, 1, 0, 0],
  sus4:   [0, 2, 2, 2, 0, 0],
  dim:    [0, 1, 2, 0, -1, -1],
  aug:    [0, 3, 2, 1, 1, 0],
};

const A_BARRE: Record<string, [number, number, number, number, number, number]> = {
  '':     [-1, 0, 2, 2, 2, 0],
  m:      [-1, 0, 2, 2, 1, 0],
  '7':    [-1, 0, 2, 0, 2, 0],
  m7:     [-1, 0, 2, 0, 1, 0],
  maj7:   [-1, 0, 2, 1, 2, 0],
  sus2:   [-1, 0, 2, 2, 0, 0],
  sus4:   [-1, 0, 2, 2, 3, 0],
  m7b5:   [-1, 0, 1, 0, 1, -1],
  dim:    [-1, 0, 1, 2, 1, -1],
};

export function getGuitarVoicing(enChord: string): GuitarVoicing {
  const base = enChord.split('/')[0].trim();
  if (OPEN_GUITAR_SHAPES[base]) {
    const f = OPEN_GUITAR_SHAPES[base];
    return { frets: f, baseFret: 1 };
  }
  const parsed = parseNotePrefix(base);
  if (!parsed) return { frets: [-1, -1, -1, -1, -1, -1], baseFret: 1 };

  const pc = parsed.pc;
  const qual = parsed.rest === '7+' ? 'maj7' : parsed.rest;

  // Scegli barré con posizione più bassa tra E-shape (E=4) e A-shape (A=9)
  const eFret = ((pc - 4) + 12) % 12;
  const aFret = ((pc - 9) + 12) % 12;
  const useA = (A_BARRE[qual] !== undefined) && (aFret > 0 && (aFret <= eFret || E_BARRE[qual] === undefined));
  const template = useA
    ? (A_BARRE[qual] || A_BARRE[''])
    : (E_BARRE[qual] || E_BARRE['']);
  const shift = useA ? aFret : eFret;

  const shifted = template.map((v) => (v < 0 ? -1 : v + shift)) as [number, number, number, number, number, number];
  const positive = shifted.filter((v) => v > 0);
  const minFret = positive.length ? Math.min(...positive) : 1;
  const maxFret = positive.length ? Math.max(...positive) : 1;
  const baseFret = maxFret > 4 ? minFret : 1;

  return { frets: shifted, baseFret };
}

const QUALITY_INTERVALS: Record<string, number[]> = {
  '':        [0, 4, 7],
  m:         [0, 3, 7],
  '7':       [0, 4, 7, 10],
  maj7:      [0, 4, 7, 11],
  '7+':      [0, 4, 7, 11],
  m7:        [0, 3, 7, 10],
  sus4:      [0, 5, 7],
  sus2:      [0, 2, 7],
  dim:       [0, 3, 6],
  dim7:      [0, 3, 6, 9],
  m7b5:      [0, 3, 6, 10],
  aug:       [0, 4, 8],
  '6':       [0, 4, 7, 9],
  m6:        [0, 3, 7, 9],
  add9:      [0, 2, 4, 7],
  'm(maj7)': [0, 3, 7, 11],
};

export function getPianoPitchClasses(enChord: string): number[] {
  const base = enChord.split('/')[0].trim();
  const parsed = parseNotePrefix(base);
  if (!parsed) return [];
  const intervals = QUALITY_INTERVALS[parsed.rest] || QUALITY_INTERVALS[''];
  return intervals.map((iv) => (parsed.pc + iv) % 12);
}

export function formatTimeMMSS(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}
