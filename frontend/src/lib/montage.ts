export const rate = 44100;
export type Clip = {
  source: string;
  start: number;
  length: number;
  reverse: boolean;
  gain: number;
  endGain: number;
};
export type Edit = { clips: Clip[]; pitch: number; cuts: number[] };
export type Recording = {
  id: string;
  title: string;
  rev: string;
  edit: Edit;
  original?: Edit;
  peaks: number[];
  levels: number[];
  hop: number;
};
export const length = (clips: Clip[]) => clips.reduce((n, c) => n + c.length, 0);
export function time(frame: number, precise = false) {
  const ms = Math.round((frame * 1000) / rate);
  return (
    Math.floor(ms / 60000) +
    ':' +
    String(Math.floor(ms / 1000) % 60).padStart(2, '0') +
    (precise ? '.' + String(ms % 1000).padStart(3, '0') : '')
  );
}

// Gli effetti sono riferiti ai campioni originali, anche quando si ritaglia una dissolvenza.
export function slice(clips: Clip[], from: number, to: number) {
  let offset = 0;
  const result: Clip[] = [];
  for (const c of clips) {
    const a = Math.max(0, from - offset),
      b = Math.min(c.length, to - offset);
    offset += c.length;
    if (a >= b) continue;
    const gain = (i: number) => c.gain + (c.endGain - c.gain) * (i / Math.max(1, c.length - 1));
    result.push({
      ...c,
      start: c.start + (c.reverse ? c.length - b : a),
      length: b - a,
      gain: gain(a),
      endGain: gain(b - 1),
    });
  }
  return result;
}
export function replace(e: Edit, a: number, b: number, part: Clip[], preserve = false): Edit {
  const total = length(e.clips),
    delta = length(part) - (b - a);
  const cuts = preserve
    ? e.cuts
    : e.cuts.filter((x) => x <= a || x >= b).map((x) => (x <= a ? x : x + delta));
  return {
    ...e,
    clips: [...slice(e.clips, 0, a), ...part, ...slice(e.clips, b, total)],
    cuts: [...new Set(cuts)].filter((x) => x > 0 && x < total + delta),
  };
}
export function effect(clips: Clip[], kind: string, db: number) {
  if (kind === 'reverse')
    return clips
      .slice()
      .reverse()
      .map((c) => ({ ...c, reverse: !c.reverse, gain: c.endGain, endGain: c.gain }));
  const total = length(clips);
  let pos = 0;
  function amount(i: number) {
    const t = i / Math.max(1, total - 1);
    return kind === 'mute' ? 0 : kind === 'in' ? t : kind === 'out' ? 1 - t : 10 ** (db / 20);
  }
  return clips.map((c) => {
    const gain = c.gain * amount(pos);
    pos += c.length;
    return { ...c, gain: Math.min(16, gain), endGain: Math.min(16, c.endGain * amount(pos - 1)) };
  });
}
export function silences(r: Recording, db: number, seconds: number) {
  const result: number[][] = [];
  let start = -1;
  for (let i = 0; i <= r.levels.length; i++) {
    if (i < r.levels.length && r.levels[i] <= db) {
      if (start < 0) start = i * r.hop;
    } else if (start >= 0) {
      const end = Math.min(i * r.hop, length(r.edit.clips));
      if (end - start >= seconds * rate) result.push([start, end]);
      start = -1;
    }
  }
  return result;
}

// Store beat locations in source samples so cuts, copies and undo move the markers with the audio.
export function beatSources(clips: Clip[], frames: number[]) {
  const sources = new Map<string, Set<number>>();
  let offset = 0,
    i = 0;
  for (const clip of clips) {
    const points = sources.get(clip.source) ?? new Set<number>();
    while (i < frames.length && frames[i] < offset + clip.length) {
      const local = frames[i++] - offset;
      points.add(clip.start + (clip.reverse ? clip.length - 1 - local : local));
    }
    sources.set(clip.source, points);
    offset += clip.length;
  }
  return sources;
}

export function beatFrames(clips: Clip[], sources: Map<string, Set<number>>) {
  const frames: number[] = [];
  let offset = 0;
  for (const clip of clips) {
    for (const point of sources.get(clip.source) ?? []) {
      const local = point - clip.start;
      if (local >= 0 && local < clip.length)
        frames.push(offset + (clip.reverse ? clip.length - 1 - local : local));
    }
    offset += clip.length;
  }
  return frames.sort((a, b) => a - b);
}
