import { ExportButton } from './ExportButton';
import { ScoreImport, SequenceEditor } from './ScoreImport';
import {Heading} from './WorkspaceIntro';
import {useContext} from 'react';
import {analysisSettings,LibraryToggle,StudioContext} from './Studio';
import {AudioDrop} from './AudioDrop';
import type {PerformanceTier} from '../types';
import { BassClef, StaffSymbol, staffLayout } from './BassStaff';
import { Info } from './Info';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioLines,
  Check,
  Drum,
  Guitar,
  Headphones,
  LockKeyhole,
  Play,
  Trash2,
} from 'lucide-react';
import { api } from '../lib/api';
import { usePlayerShortcuts } from '../lib/usePlayerShortcuts';
import type { BassScore, JobStatus, MixerSessionSummary, ScoreSummary, SystemInfo } from '../types';
import { CancelJobButton, JobProgressCard } from './JobProgress';
import { ModelNotice } from './ModelNotice';

const instruments = [
  ['Basso', Guitar],
  ['Batteria', Drum],
  ['Chitarra', Guitar],
] as const;
const sources = [
  ['mix', 'Brano intero'],
  ['bass', 'Basso isolato'],
  ['mixer', 'Dal Mixer'],
  ['sheet', 'Spartito → TAB'],
] as const;
const scoreSteps = [
  { key: 'download', label: 'Modelli' },
  { key: 'load', label: 'Audio' },
  { key: 'separation', label: 'Separa' },
  { key: 'beats', label: 'Ritmo' },
  { key: 'pitch', label: 'Note' },
  { key: 'export', label: 'Salva' },
];
const field = 'w-full rounded-lg border border-zinc-700 bg-canvas p-2.5 text-sm text-zinc-100';
const card = 'min-w-0 rounded-2xl border border-zinc-800 bg-surface p-3.5';
const pitchName = (pitch: number) =>
  ['Do', 'Do♯', 'Re', 'Re♯', 'Mi', 'Fa', 'Fa♯', 'Sol', 'Sol♯', 'La', 'La♯', 'Si'][pitch % 12] +
  (Math.floor(pitch / 12) - 1);
const time = (seconds: number) => {
  const cs = Math.round(seconds * 100);
  return (
    Math.floor(cs / 6000) +
    ':' +
    String(Math.floor(cs / 100) % 60).padStart(2, '0') +
    '.' +
    String(cs % 100).padStart(2, '0')
  );
};
const message = (err: unknown) => (err instanceof Error ? err.message : 'Operazione non riuscita');

type ScoreBar = NonNullable<BassScore['rhythm']>['bars'][number];

// Tratti a velocità costante. Ignora il jitter della griglia finché la barra
// resta entro 35 ms dai battiti rilevati, anche a cavallo di due battute.
function playbackGrid(bars: ScoreBar[]) {
  const beats = bars.flatMap((bar) => bar.beats.slice(0, -1));
  beats.push(bars[bars.length - 1].end);
  const grid = beats.slice();
  const segments = [[0, beats.length - 1]];
  while (segments.length) {
    const [start, end] = segments.pop()!;
    const step = (beats[end] - beats[start]) / (end - start);
    let split = -1;
    let tolerance = 0.035;
    for (let i = start + 1; i < end; i++) {
      const error = Math.abs(beats[i] - (beats[start] + (i - start) * step));
      if (error > tolerance) {
        split = i;
        tolerance = error;
      }
    }
    if (split !== -1) {
      segments.push([start, split], [split, end]);
    } else {
      for (let i = start + 1; i < end; i++) grid[i] = beats[start] + (i - start) * step;
    }
  }
  return grid;
}

const symbolWidth = 34;

// Le figure brevissime prendono spazio dalle vicine, mai dalle altre battute.
function eventWidths(bar: ScoreBar, ticks: number, pixels: number) {
  const widths: number[] = [];
  let right = pixels;
  for (let i = bar.events.length - 1; i >= 0; i--) {
    const ideal = (bar.events[i].offset / ticks) * pixels;
    const left = Math.max(i * symbolWidth, Math.min(ideal, right - symbolWidth));
    widths[i] = right - left;
    right = left;
  }
  return widths;
}

function Measure({
  score,
  rhythm,
  tuning,
  index,
  now,
  jump,
}: {
  score: BassScore;
  rhythm: NonNullable<BassScore['rhythm']>;
  tuning: string;
  index: number;
  now: number;
  jump: (seconds: number, play?: boolean) => void;
}) {
  const { bars, meter, ppq } = rhythm;
  const grid = useMemo(() => playbackGrid(bars), [bars]);
  const nextBeat = grid.findIndex((time) => time > now);
  const beat = nextBeat < 0 ? grid.length - 2 : Math.max(0, nextBeat - 1);
  const page = Math.floor(beat / meter);
  const fraction = (now - grid[beat]) / (grid[beat + 1] - grid[beat]);
  const cursor = Math.min(1, Math.max(0, ((beat % meter) + fraction) / meter));
  // La nota reale può iniziare prima o dopo la stanghetta quantizzata.
  const cellsByNote = useMemo(() => {
    const cells = score.notes.map(() => [] as { page: number; offset: number; time: number }[]);
    bars.forEach((bar, page) => {
      for (const e of bar.events) {
        if (e.note === null) continue;
        const beat = Math.floor(e.offset / ppq);
        const t = bar.beats[beat];
        cells[e.note].push({
          page,
          offset: e.offset,
          time: t + ((e.offset % ppq) / ppq) * (bar.beats[beat + 1] - t),
        });
      }
    });
    return cells;
  }, [score, bars, ppq]);
  const cells = cellsByNote[index];
  const playingCell = cells?.reduce((active, cell) => (cell.time <= now ? cell : active), cells[0]);
  const tab = score.tabs[tuning];
  const nav = 'rounded bg-zinc-800 px-3 py-1 text-white hover:bg-zinc-700 disabled:opacity-30';
  const width = meter * ppq;
  const container = useRef<HTMLDivElement>(null);
  const [available, setAvailable] = useState(0);
  const [lines, setLines] = useState(() => (window.innerHeight >= 1050 ? 2 : 1));
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) =>
      setAvailable(Math.floor(entry.contentRect.width) - 50),
    );
    observer.observe(container.current!);
    return () => observer.disconnect();
  }, []);
  // Una sola scala orizzontale per l'intero spartito, ultima riga compresa.
  const { rows, perRow, barWidth } = useMemo(() => {
    const slots = bars.reduce((max, bar) => Math.max(max, bar.events.length), meter * 4);
    const minimum = slots * symbolWidth + 1;
    const perRow = Math.max(1, Math.floor(available / minimum));
    const barWidth = Math.max(minimum, available / perRow);
    const rows = [];
    for (let first = 0; first < bars.length; first += perRow) {
      const cells = bars.slice(first, first + perRow).map((bar, i) => ({
        bar,
        number: first + i,
        widths: eventWidths(bar, width, barWidth - 1),
      }));
      const bottom = Math.max(...cells.map(({ bar }) => staffLayout(bar, score).bottom));
      rows.push({ first, cells, bottom });
    }
    return { rows, perRow, barWidth };
  }, [bars, meter, score, available, width]);
  const activeRow = Math.floor(page / perRow);
  const firstRow = Math.floor(activeRow / lines) * lines;
  const visibleRows = rows.slice(firstRow, firstRow + lines);
  const activeScroll = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = activeScroll.current;
    if (!el || el.scrollWidth <= el.clientWidth) return;
    const x = cursor * el.scrollWidth;
    if (x < el.scrollLeft || x > el.scrollLeft + el.clientWidth - 12)
      el.scrollLeft = x - el.clientWidth / 3;
  }, [cursor, page, available]);
  return (
    <>
      <div className="my-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <span className="text-zinc-400">
          {rhythm.engine} · {rhythm.bpm} BPM · {meter}/4{rhythm.engine === "Spartito" ? "" : " stimato"} <Info topic="duration" />
        </span>
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Righe di spartito"
            className="rounded bg-zinc-800 p-1.5"
            value={lines}
            onChange={(e) => setLines(Number(e.target.value))}
          >
            <option value="1">1 riga</option>
            <option value="2">2 righe</option>
            <option value="3">3 righe</option>
          </select>
          <button
            className={nav}
            aria-label="Battuta precedente"
            disabled={!page}
            onClick={() => jump(grid[(page - 1) * meter])}
          >
            ←
          </button>
          <span className="font-bold tabular-nums">
            Battuta {page + 1} / {bars.length}
          </span>
          <button
            className={nav}
            aria-label="Battuta successiva"
            disabled={page + 1 === bars.length}
            onClick={() => jump(grid[(page + 1) * meter])}
          >
            →
          </button>
        </div>
      </div>
      <p className="mb-3 text-xs leading-relaxed text-zinc-400">
        Chiave di basso <Info topic="staff" /> · 0 corda a vuoto · P pausa · ~ legatura
        <br />
        Durate sotto la TAB · 1/4 un battito · 1/8 mezzo battito · 1/16 un quarto di battito · T terzina ·
        punto = +50%
      </p>
      <div ref={container}>
        {visibleRows.map((row) => {
          const layout = { bottom: row.bottom, height: row.bottom + 44 };
          return (
            <div
              key={row.first}
              className="flex font-mono text-sm not-first:mt-5 not-first:border-t not-first:border-zinc-600 not-first:pt-5"
            >
              <div className="w-[50px] shrink-0 pt-6 font-bold text-zinc-400">
                <BassClef {...layout} meter={meter} />
                {tab.labels.map((label, i) => (
                  <div key={i} className="h-7 leading-7">
                    {label}
                  </div>
                ))}
              </div>
              <div
                className="flex min-w-0 flex-1 overflow-x-auto"
                ref={row === rows[activeRow] ? activeScroll : null}
              >
                {row.cells.map(({ bar, number, widths }) => (
                  <div
                    key={number}
                    data-bar={number + 1}
                    className="relative shrink-0 border-r border-zinc-500"
                    style={{ width: barWidth }}
                  >
                    <div
                      className={
                        'flex h-6 text-[11px] ' +
                        (page === number ? 'bg-brand/10 text-brand' : 'text-zinc-400')
                      }
                    >
                      {bar.beats.slice(0, -1).map((_, i) => (
                        <button
                          key={i}
                          style={{ height: 136 + layout.height }}
                          className="flex-1 border-l border-zinc-700 pl-1 text-left align-top hover:text-white"
                          onClick={() => jump(grid[number * meter + i])}
                          aria-label={'Battuta ' + (number + 1) + ', movimento ' + (i + 1)}
                        >
                          <span className="block h-full">
                            {i === 0 ? (
                              <strong className="rounded bg-zinc-800 px-1.5 py-0.5">
                                #{number + 1}
                              </strong>
                            ) : (
                              i + 1
                            )}
                          </span>
                        </button>
                      ))}
                    </div>
                    <div
                      style={{ backgroundPositionY: layout.height }}
                      className="relative flex bg-[linear-gradient(transparent_13px,#52525b_13px,#52525b_14px,transparent_14px)] bg-[size:100%_28px]"
                    >
                      <div
                        className="absolute inset-x-0 top-0 bg-canvas"
                        style={{ height: layout.height }}
                      />
                      {bar.events.map((e, eventIndex) => {
                        const i = e.note;
                        const localBeat = Math.floor(e.offset / ppq);
                        const eventTime =
                          bar.beats[localBeat] +
                          ((e.offset % ppq) / ppq) * (bar.beats[localBeat + 1] - bar.beats[localBeat]);
                        const pos = i === null ? null : tab.positions[i];
                        const note = i === null ? null : score.notes[i];
                        const title =
                          (note
                            ? pitchName(note.pitch) +
                              ' · ' +
                              time(note.start) +
                              (pos ? ' · Corda ' + pos[0] + ', tasto ' + pos[1] : ' · Fuori estensione')
                            : 'Pausa') +
                          ' · ' +
                          e.label;
                        return (
                          <button
                            key={e.offset}
                            title={title}
                            aria-label={title}
                            aria-current={
                              playingCell?.page === number && index === i && playingCell.offset === e.offset
                            }
                            disabled={!note}
                            onClick={() => note && jump(e.tied ? eventTime : note.start, true)}
                            style={{
                              width: widths[eventIndex],
                              height: layout.height + 112,
                            }}
                            className="group relative block shrink-0 text-left hover:enabled:bg-white/5 aria-current:bg-yellow-400/10"
                          >
                            <StaffSymbol {...layout} event={e} bar={bar} score={score} />
                            <span className="grid h-28 grid-rows-4 items-center pl-2.5">
                              {note ? (
                                <span
                                  style={{ gridRow: pos ? pos[0] : '1 / -1' }}
                                  className="w-fit rounded bg-canvas px-1 font-bold group-aria-current:bg-brand group-aria-current:text-black"
                                >
                                  {e.tied ? '~' : ''}
                                  {pos ? pos[1] : '?'}
                                </span>
                              ) : (
                                <span className="row-span-4 px-1 text-xs text-zinc-400">P</span>
                              )}
                            </span>
                            <span
                              className={
                                'absolute inset-x-0.5 top-full mt-1 border-t-2 pt-1 text-[10px] ' +
                                (note
                                  ? 'border-yellow-500/60 text-zinc-200'
                                  : 'border-zinc-700 text-zinc-500')
                              }
                            >
                              {e.label}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                    <div className="h-9" />
                    {number === page && (
                      <div
                        className="pointer-events-none absolute inset-y-0 w-px bg-yellow-300"
                        style={{ left: 100 * cursor + '%' }}
                      />
                    )}
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </>
  );
}

function BassTab({
  now,
  score,
  last,
  index,
  jump,
}: {
  score: BassScore;
  now: number;
  last: number;
  index: number;
  jump: (seconds: number, play?: boolean) => void;
}) {
  const [tuning, setTuning] = useState(score.tuning ?? 'standard');
  useEffect(() => {
    setTuning(score.tuning ?? 'standard');
  }, [score.score_id, score.tuning]);
  const tab = score.tabs[tuning];
  const missing = useMemo(() => tab.positions.filter((p) => !p).length, [tab]);
  const size = 12;
  const start = Math.floor(Math.max(0, last) / size) * size;
  const end = Math.min(start + size, score.notes.length);
  const nav = 'rounded bg-zinc-800 px-2 py-1 hover:text-white disabled:opacity-30';
  return (
    <section
      aria-label="Tablatura basso"
      className="mb-4 rounded-xl border border-zinc-800 bg-canvas p-3"
    >
      <div className="flex flex-wrap items-center gap-3 text-xs">
        <h4 className="font-bold">
          TAB · 4 corde · 24 tasti <Info topic="tab" />
        </h4>
        <select
          aria-label="Accordatura basso"
          className="rounded-lg bg-zinc-800 p-2"
          value={tuning}
          onChange={(e) => setTuning(e.target.value)}
        >
          {Object.entries(score.tabs).map(([id, t]) => (
            <option key={id} value={id} disabled={score.separation_engine === "sheet" && t.positions.some(p => !p)}>
              {t.name} · {[...t.labels].reverse().join(' ')}
            </option>
          ))}
        </select>
        <div className="ml-auto">
          <ExportButton targets={[{
            name: score.title, label: 'Spartito',
            formats: score.rhythm ? ['txt','mid','musicxml','gp5'] : ['txt','mid'],
            create: f => fetch(`/api/scores/${score.score_id}/${f==='txt'?'tab':f==='mid'?'midi':f}?tuning=${encodeURIComponent(tuning)}`)
          }]}/>
        </div>
      </div>
      {score.rhythm ? (
        <Measure
          rhythm={score.rhythm}
          score={score}
          now={now}
          index={index}
          tuning={tuning}
          jump={jump}
        />
      ) : (
        <>
          <p className="mt-3 text-xs text-amber-300">
            {score.rhythm === null
              ? 'Battiti incerti. La TAB mostra le note in sequenza. Per esportare in GP5 servono le battute. Per ottenere lo spartito, prova il brano intero o cambia il metodo di analisi del ritmo.'
              : 'Per aggiungere le battute a questa versione, premi «Ricalcola note e battute».'}
          </p>
          <div className="my-3 flex overflow-x-auto font-mono text-sm">
            <div className="w-7 shrink-0 font-bold text-zinc-400">
              {tab.labels.map((label, i) => (
                <div key={i} className="h-7 leading-7">
                  {label}
                </div>
              ))}
            </div>
            <div className="grid min-w-84 flex-1 grid-cols-12 bg-[linear-gradient(transparent_13px,#52525b_13px,#52525b_14px,transparent_14px)] bg-[size:100%_28px]">
              {tab.positions.slice(start, end).map((pos, offset) => {
                const i = start + offset;
                const note = score.notes[i];
                const label =
                  pitchName(note.pitch) +
                  ' · ' +
                  time(note.start) +
                  ' · ' +
                  (pos ? 'Corda ' + pos[0] + ', tasto ' + pos[1] : 'Fuori estensione');
                return (
                  <button
                    key={i}
                    title={label}
                    aria-label={label}
                    aria-current={i === index}
                    onClick={() => jump(note.start, true)}
                    className="group grid h-28 grid-rows-4 place-items-center rounded hover:bg-white/10 aria-current:bg-yellow-400/15"
                  >
                    <span
                      style={{ gridRow: pos ? pos[0] : '1 / -1' }}
                      className={
                        'rounded bg-canvas px-1 font-bold group-aria-current:bg-brand group-aria-current:text-black ' +
                        (pos ? 'text-white' : 'text-amber-400')
                      }
                    >
                      {pos ? pos[1] : '?'}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-400">
            <span className="mr-auto">Una colonna per nota · 0 = corda a vuoto</span>
            <button
              className={nav}
              disabled={!start}
              aria-label="Note precedenti"
              onClick={() => jump(score.notes[start - size].start)}
            >
              ←
            </button>
            {start + 1}–{end} / {score.notes.length}
            <button
              className={nav}
              disabled={end === score.notes.length}
              aria-label="Note successive"
              onClick={() => jump(score.notes[end].start)}
            >
              →
            </button>
          </div>
        </>
      )}
      {missing > 0 && (
        <p className="mt-2 text-xs text-amber-300">
          ? · Note fuori estensione con questa accordatura: {missing}.
          {score.rhythm && ' Nel file GP5 diventano pause con il numero MIDI della nota originale.'}
        </p>
      )}
    </section>
  );
}

function BassPlayer({
  score,
  active,
  shortcuts,
}: {
  score: BassScore;
  active: boolean;
  shortcuts: boolean;
}) {
  const audio = useRef<HTMLAudioElement>(null);
  const [now, setNow] = useState(0);
  const [loop, setLoop] = useState(false);
  const [a, setA] = useState(0);
  const [b, setB] = useState(score.duration);
  const [playing, setPlaying] = useState(false);
  const [fullSong, setFullSong] = useState(false);
  const [focus, setFocus] = useState(6);
  const [focusFailed, setFocusFailed] = useState(false);
  const [localSong, setLocalSong] = useState('');
  useEffect(
    () => () => {
      if (localSong) URL.revokeObjectURL(localSong);
    },
    [localSong],
  );
  const [rate, setRate] = useState(1);
  const [failed, setFailed] = useState(false);
  const list = useRef<HTMLDivElement>(null);
  // Trova l’ultima nota iniziata, anche durante una pausa.
  let low = 0,
    high = score.notes.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (score.notes[mid].start <= now) low = mid + 1;
    else high = mid;
  }
  const last = low - 1;
  const index = last >= 0 && now < score.notes[last].end ? last : -1;
  useEffect(() => {
    if (!active) audio.current?.pause();
  }, [active]);
  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    const tick = () => {
      const el = audio.current;
      if (el) {
        if (loop && (el.currentTime >= b || el.currentTime < a - 0.001)) el.currentTime = a;
        setNow(el.currentTime);
      }
      frame = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(frame);
  }, [playing, loop, a, b]);
  useEffect(() => {
    const parent = list.current;
    if (!playing || !parent || index < 0) return;
    const top = index * 40;
    if (top < parent.scrollTop || top + 40 > parent.scrollTop + parent.clientHeight)
      parent.scrollTop = Math.max(0, top - parent.clientHeight / 3);
  }, [index, playing]);

  const jump = useCallback(
    (seconds: number, play = false) => {
      const el = audio.current;
      if (!el) return;
      el.currentTime = Math.max(0, Math.min(score.duration, seconds));
      setNow(el.currentTime);
      if (play) el.play().catch(() => setFailed(true));
    },
    [score.duration],
  );
  usePlayerShortcuts({
    enabled: active && shortcuts,
    isReady: !failed,
    onTogglePlay: () => (audio.current?.paused ? jump(now, true) : audio.current?.pause()),
    onToggleMute: () => {
      const el = audio.current;
      if (el) el.muted = !el.muted;
    },
    onSeekBy: (delta) => jump(now + delta),
    onVolumeBy: (delta) => {
      const el = audio.current;
      if (el) el.volume = Math.max(0, Math.min(1, el.volume + delta));
    },
  });
  const rows = useMemo(
    () =>
      score.notes.map((note, i) => (
        <button
          key={i}
          onClick={() => jump(note.start, true)}
          className={
            'grid h-10 w-full grid-cols-4 items-center border-t border-zinc-800 px-3 text-left font-mono text-xs tabular-nums hover:bg-white/5 ' +
            (i === index ? 'bg-brand/10 text-brand' : 'text-zinc-300')
          }
        >
          <span className="flex items-center gap-2 font-bold">
            <Play size={11} />
            {pitchName(note.pitch)}
          </span>
          <span>{time(note.start)}</span>
          <span>{(note.end - note.start).toFixed(2)} s</span>
          <span>{score.separation_engine === 'sheet' ? 'Spartito' : Math.round(note.confidence * 100) + '%'}</span>
        </button>
      )),
    [score, index, jump],
  );
  const base = '/api/scores/' + score.score_id;
  const mixUrl = (db: number) => base + '/mix' + (db ? '?focus=true&db='+db : '');
  const song = score.has_mix ? mixUrl(focus) : localSong;
  function switchTrack(url: string, full: boolean) {
    const el = audio.current;
    if (!el) return;
    const position = failed ? now : el.currentTime;
    const resume = !el.paused;
    setFailed(false);
    setFullSong(full);
    el.defaultPlaybackRate = rate;
    el.src = url;
    el.currentTime = position;
    if (resume)
      el.play().catch((error) => {
        if (error.name !== 'AbortError' && el.getAttribute('src') === url) setFailed(true);
      });
  }
  const engine = score.separation_engine;
  const start = Math.floor(now / 10) * 10;
  const visible = score.notes.filter((n) => n.end > start && n.start < start + 10);
  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0 flex-1">
          <h3 className="truncate text-lg font-bold" title={score.title}>
            {score.title}
          </h3>
          <p className="mt-1 text-xs text-zinc-400">
            {score.note_count} note · {time(score.duration)} ·{' '}
            {engine === 'sheet' ? 'Spartito importato · ascolto sintetico' : engine === 'mixer'
              ? 'Dal Mixer'
              : engine === 'isolated'
                ? 'Basso isolato'
                : engine === 'htdemucs_6s'
                  ? 'HTDemucs 6s'
                  : 'BS-RoFormer SW'}
          </p>
        </div>
        <Info topic="midi" />
      </div>
      <div className="my-4 rounded-xl border border-zinc-800 bg-canvas p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
          <div className="flex flex-wrap items-center gap-2">
            <Headphones size={14} />
            {song ? (
              <select
                aria-label="Traccia da ascoltare"
                className="rounded-lg bg-zinc-800 p-2 text-white"
                value={fullSong ? 'mix' : 'bass'}
                onChange={(e) => {
                  const full = e.target.value === 'mix';
                  switchTrack(full ? song : base + '/audio', full);
                }}
              >
                <option value="bass">Traccia di basso</option>
                <option value="mix">Brano intero</option>
              </select>
            ) : (
              'Traccia di basso'
            )}
            <Info topic="player" />
            {score.has_mix && fullSong && (
              <InstrumentFocus instrument="basso" value={focus} onChange={db=>{
                setFocusFailed(false);
                setFocus(db);
                switchTrack(mixUrl(db),true);
              }}/>
            )}
            {!score.has_mix && (
              <label
                className="cursor-pointer text-brand hover:underline focus-within:underline"
                title="Scegli la stessa versione del brano. Rimane disponibile finché questa trascrizione è aperta."
              >
                {localSong ? 'Cambia brano' : 'Apri brano intero'}
                <input
                  type="file"
                  accept="audio/*"
                  className="sr-only"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const url = URL.createObjectURL(file);
                    setLocalSong(url);
                    switchTrack(url, true);
                    e.target.value = '';
                  }}
                />
              </label>
            )}
          </div>
          <span className="font-mono text-brand">
            {time(now)} · {index < 0 ? '—' : pitchName(score.notes[index].pitch)}
          </span>
        </div>
        <div className="mt-2 flex items-center gap-2">
          <audio
            ref={audio}
            controls
            preload="metadata"
            className="h-10 min-w-0 flex-1 [color-scheme:dark]"
            src={base + '/audio'}
            onError={() => {
              if (fullSong && score.has_mix && focus) {
                setFocus(0);
                setFocusFailed(true);
                switchTrack(mixUrl(0), true);
              } else setFailed(true);
            }}
            onEnded={() => { if (loop) jump(a, true); }}
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onTimeUpdate={(e) => setNow(e.currentTarget.currentTime)}
            onRateChange={(e) => setRate(e.currentTarget.playbackRate)}
          />
          <select
            aria-label="Velocità"
            className="rounded-lg bg-zinc-800 p-2 text-xs"
            value={rate}
            onChange={(e) => {
              if (audio.current) {
                audio.current.preservesPitch = true;
                audio.current.playbackRate = Number(e.target.value);
              }
            }}
          >
            {[0.5, 0.75, 0.9, 1, 1.25, 1.5, 2].map((r) => (
              <option value={r} key={r}>
                ×{r.toLocaleString('it-IT')}
              </option>
            ))}
          </select>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
          <button className="rounded-lg bg-zinc-800 px-3 py-2 disabled:opacity-40"
            disabled={now >= b - 0.05} onClick={() => setA(now)}>Imposta A · {time(a)}</button>
          <button className="rounded-lg bg-zinc-800 px-3 py-2 disabled:opacity-40"
            disabled={now <= a + 0.05} onClick={() => setB(now)}>Imposta B · {time(b)}</button>
          <button className="rounded-lg bg-zinc-800 px-3 py-2 aria-pressed:bg-brand aria-pressed:text-black"
            aria-pressed={loop} onClick={() => { setLoop(!loop); if (!loop) jump(a, true); }}>
            Loop A–B
          </button>
          <button className="px-2 text-zinc-400 hover:text-white"
            onClick={() => {setLoop(false); setA(0); setB(score.duration);}}>Azzera</button>
        </div>
        {focusFailed && fullSong && !failed && (
          <p role="status" className="mt-2 text-xs text-amber-300">
            Focus basso non disponibile. Ascolto del mix originale.
          </p>
        )}
        {failed && (
          <p role="alert" className="text-sm text-red-300">
            Audio non disponibile.
          </p>
        )}
      </div>
      {score.notes.length ? (
        <>
          <BassTab now={now} score={score} last={last} index={index} jump={jump} />
          <details className="mb-4 text-xs text-zinc-400">
            <summary className="cursor-pointer py-2 hover:text-white">Grafico delle note</summary>
            <div className="relative h-28 overflow-hidden rounded-lg bg-[linear-gradient(90deg,#ffffff10_1px,transparent_1px),linear-gradient(#ffffff08_1px,transparent_1px)] bg-[size:10%_100%,100%_12.5%]">
              {visible.map((n) => (
                <button
                  key={n.start}
                  title={pitchName(n.pitch) + ' · ' + time(n.start)}
                  onClick={() => jump(n.start, true)}
                  className={
                    'absolute h-1.5 min-w-1 rounded-sm ' +
                    (now >= n.start && now < n.end ? 'bg-white' : 'bg-brand/80 hover:bg-yellow-100')
                  }
                  style={{
                    left: (n.start - start) * 10 + '%',
                    width: (n.end - n.start) * 10 + '%',
                    bottom: (n.pitch - 21) * 2 + '%',
                  }}
                />
              ))}
              <div
                className="pointer-events-none absolute inset-y-0 w-px bg-white"
                style={{ left: (now - start) * 10 + '%' }}
              />
            </div>
          </details>
          <p className="mb-3 text-xs text-zinc-400">
            {engine === 'sheet'
              ? 'Seleziona una nota per ascoltarla. I tempi seguono i BPM impostati.'
              : 'Seleziona una nota per ascoltarla nella traccia. I tempi seguono l’esecuzione originale.'}
          </p>
          <div className="grid grid-cols-4 px-3 py-2 text-xs font-semibold text-zinc-400">
            <span>Nota</span>
            <span>Inizio</span>
            <span>Durata</span>
            <span>
              {engine === 'sheet' ? 'Origine' : <>Affidabilità <Info topic="confidence" /></>}
            </span>
          </div>
          <div ref={list} className="max-h-[36vh] overflow-y-auto">
            {rows}
          </div>
        </>
      ) : (
        <p className="text-sm text-amber-300">
          Nessuna nota rilevata. Prova una traccia con il basso più presente.
        </p>
      )}
    </>
  );
}

type Props = {
  active: boolean;
  shortcuts: boolean;
  handoff: { id: string } | null;
  montageFile?:File|null;
  sysInfo: SystemInfo | null;
};
export function ScoreWorkspace({ active, shortcuts, handoff, sysInfo, montageFile }: Props) {
  const [editing, setEditing] = useState<string>();
  const [source, setSource] = useState<(typeof sources)[number][0]>('mix');
  const {prefs,update}=useContext(StudioContext);
  const {scoreTier:tier,neural}=analysisSettings(prefs);
  const [upload,setUpload]=useState<number|null>(null);
  const [inputs, setInputs] = useState<{ mix?: File; bass?: File }>({});
  const importing = source === 'sheet';
  const file = source === 'mixer' || importing ? null : inputs[source];
  const [session, setSession] = useState('');
  const [sessions, setSessions] = useState<MixerSessionSummary[]>([]);
  const [history, setHistory] = useState<ScoreSummary[]>([]);
  const [score, setScore] = useState<BassScore | null>(null);
  const [jobId, setJobId] = useState('');
  const [job, setJob] = useState<JobStatus | null>(null);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const busy = sending || !!jobId;
  useEffect(()=>{
    if(!montageFile)return;
    setInputs(old=>({...old,mix:montageFile}));
    setSource('mix');
    setScore(null);
    setError('');
  },[montageFile]);
  useEffect(() => {
    if (handoff) {
      setSource('mixer');
      setSession(handoff.id);
      setError('');
      setScore(null);
    }
  }, [handoff]);
  useEffect(() => {
    if (!active) return;
    let live = true;
    Promise.all([api.listMixerSessions(), api.listScores()])
      .then(([mix, saved]) => {
        if (!live) return;
        const available = mix.sessions.filter((s) => s.has_bass);
        setSessions(available);
        setSession((id) => (available.some((s) => s.session_id === id) ? id : ''));
        setHistory(saved.scores);
      })
      .catch((e) => setError(message(e)));
    return () => {
      live = false;
    };
  }, [active]);
  useEffect(() => {
    if (!jobId) return;
    let live = true;
    let timer: number;
    async function poll() {
      try {
        const status = await api.getJobStatus(jobId);
        if (!live) return;
        setJob(status);
        if (status.status === 'completed') {
          window.dispatchEvent(new Event('models-changed'));
          const [result, saved] = await Promise.all([api.getScore(jobId), api.listScores()]);
          if (!live) return;
          setScore(result);
          setHistory(saved.scores);
        } else if (status.status === 'running' || status.status === 'queued') {
          timer = window.setTimeout(poll, 500);
          return;
        }
        setJobId('');
      } catch (e) {
        if (live) {
          setError(message(e));
          setJobId('');
        }
      }
    }
    poll();
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [jobId]);
  function cancel() {
    if (jobId)
      api
        .cancelJob(jobId)
        .then(setJob)
        .catch((e) => setError(message(e)));
  }
  async function submit(saved?: string) {
    const body = new FormData();
    body.append('source', saved ? 'saved' : source);
    body.append('neural_beats', String(neural));
    body.append('tier', tier);
    if (saved) body.append('session_id', saved);
    else if (source === 'mixer') body.append('session_id', session);
    else if (file) body.append('file', file);
    else return;
    setError('');
    setSending(true);
    setJob(null);
    setScore(null);
    try {
      const uploading = body.has('file');
      if (uploading) setUpload(0);
      const result = await api.transcribeBass(body, uploading ? setUpload : () => {});
      setJobId(result.job_id);
    } catch (e) {
      setError(message(e));
    } finally {
      setSending(false);
      setUpload(null);
    }
  }
  async function remove(item: ScoreSummary) {
    if (!window.confirm('Eliminare la trascrizione e la sua copia del basso?')) return;
    try {
      await api.deleteScore(item.score_id);
      setHistory((prev) => prev.filter((s) => s.score_id !== item.score_id));
      if (score?.score_id === item.score_id) setScore(null);
    } catch (e) {
      setError(message(e));
    }
  }
  const Editor = score?.rhythm ? ScoreImport : SequenceEditor;
  if (!active) return null;
  return (
    <section className={score ? "editor" : importing ? "landing sheet-review" : "landing"}>
        {score&&<LibraryToggle module="scores" title={score.title} busy={busy}/>}
      <aside className="workspace-body space-y-4 overflow-y-auto p-4">
          <Heading id="scores"/>
          <div className="score-tools">
          <div className="grid grid-cols-3 gap-1.5">
            {instruments.map(([name, Icon], i) => (
              <button
                key={name}
                disabled={i !== 0}
                aria-pressed={i === 0}
                onClick={() => document.querySelector<HTMLElement>('.score-tools :is(.drop-target,#score-input)')?.focus()}
                className={
                  'flex flex-col items-center gap-1 rounded-xl border py-2 text-xs font-semibold ' +
                  (i === 0
                    ? 'border-brand bg-brand/10 text-brand'
                    : 'cursor-not-allowed border-zinc-800 bg-surface text-zinc-500')
                }
              >
                <span className="flex items-center gap-1.5">
                  <Icon size={18} />
                  {i === 0 ? <Check size={14} /> : <LockKeyhole size={12} aria-label="Prossimamente" />}
                </span>
                {name}
              </button>
            ))}
          </div>
          <div className={card}>
            <h3 className="mb-3 text-base font-bold">
              Sorgente <Info topic="source" />
            </h3>
              <div className="source-tabs mb-4 flex rounded-lg bg-black/40 p-1" style={{'--slot':sources.findIndex(([id])=>id===source)} as React.CSSProperties}>
                {sources.map(([id, label]) => (
                  <button
                    key={id}
                    disabled={busy}
                    onClick={() => {
                      setSource(id);
                      setError('');
                    }}
                    aria-pressed={source === id}
                    className={
                      'min-w-0 flex-1 rounded-md py-2 text-xs font-semibold ' +
                      (source === id ? 'bg-zinc-700 text-white' : 'text-zinc-400 hover:text-white')
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            {importing ? <ScoreImport ready={async id => {
              const result = await api.getScore(id);
              setHistory(prev => [result, ...prev.filter(s => s.score_id !== id)]);
              setScore(result);
              setError('');
            }}/> : <>
            <fieldset disabled={busy} className="min-w-0 space-y-4">
              {source === 'mixer' ? (
                <>
                  <select
                    id="score-input"
                    aria-label="Sessione Mixer"
                    value={session}
                    onChange={(e) => setSession(e.target.value)}
                    className={field}
                  >
                    <option value="">Seleziona una sessione…</option>
                    {sessions.map((s) => (
                      <option key={s.session_id} value={s.session_id}>
                        {s.title} · {time(s.duration_seconds)}
                      </option>
                    ))}
                  </select>
                  {!sessions.length && (
                    <p className="text-sm text-zinc-400">
                      Nessuna sessione con basso disponibile. Separa un brano nel Mixer oppure scegli
                      «Brano intero».
                    </p>
                  )}
                </>
              ) : (
                <AudioDrop key={source} file={file} disabled={busy} progress={upload}
                  change={f=>{setError('');setInputs(old=>({...old,[source]:f??undefined}))}}/>
              )}
              {source === 'mix' ? (
                <div>
                  <label className="mb-2 inline-block text-sm font-semibold" htmlFor="score-tier">
                    Separazione del basso
                  </label>{' '}
                  <Info topic="tier" />
                  <select
                    id="score-tier" title={!prefs.advanced?"Attiva le impostazioni avanzate per scegliere il modello":undefined} disabled={!prefs.advanced}
                    value={tier}
                    onChange={(e) => update({scoreTier:e.target.value as PerformanceTier|"auto"})}
                    className={field}
                  >
                    <option value="auto">Auto · {sysInfo?.tier.toUpperCase() || 'Consigliato'}</option>
                    <option value="studio">STUDIO · BS-RoFormer SW</option>
                    <option value="portable">PORTABLE · HTDemucs 6s</option>
                  </select>
                  {tier === 'studio' && sysInfo?.tier === 'portable' && (
                    <p className="mt-2 text-xs text-amber-300">
                      STUDIO può richiedere più tempo e memoria su questo computer.
                    </p>
                  )}
                  <ModelNotice operation="mix" tier={tier} />
                </div>
              ) : (
                <p className="text-xs leading-relaxed text-zinc-400">
                  {source === 'mixer'
                    ? 'Uso la traccia di basso prima degli effetti del Mixer. '
                    : 'Carica una traccia con il solo basso. '}
                  Salto la separazione.
                </p>
              )}
              <div>
                <label className="text-sm">
                  <input
                    type="checkbox"
                    className="accent-brand"
                    disabled={!prefs.advanced} checked={neural}
                    onChange={(e) => update({neural:e.target.checked})}
                  />{' '}
                  Beat This! · Ritmo e battute
                </label>{' '}
                <Info topic="beat" />
                {neural ? (
                  <ModelNotice operation="rhythm" tier={tier} />
                ) : (
                  <p className="mt-1 text-xs text-zinc-400">
                    librosa stima il ritmo in 4/4 senza scaricare modelli ritmici.
                  </p>
                )}
              </div>
            </fieldset>
            <div className="mt-4">
              {busy ? (
                <CancelJobButton
                  disabled={sending}
                  cancelRequested={job?.cancel_requested}
                  onCancel={cancel}
                />
              ) : (
                <button
                  onClick={() => submit()}
                  disabled={source === 'mixer' ? !session : !file}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-brand py-3 text-sm font-black text-black shadow-lg transition hover:bg-highlight disabled:cursor-not-allowed disabled:opacity-45"
                >
                  <AudioLines size={17} /> Trascrivi basso
                </button>
              )}
            </div>
            <p className="mt-3 text-center text-xs text-zinc-500">
              Note rilevate sul computer con pYIN <Info topic="pitch" />
            </p>
            {job && (
              <div className="mt-4">
                <JobProgressCard job={job} steps={scoreSteps} onCancel={cancel} />
              </div>
            )}
            {error && (
              <p role="alert" className="mt-3 break-words text-sm text-red-300">
                {error}
              </p>
            )}
            </>}
          </div>
          </div><div className={card}>
            <h3 className="mb-3 text-sm font-bold">
              Trascrizioni salvate <Info topic="saved" />
            </h3>
            {score && score.separation_engine !== "sheet" && (
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400">
                Nuova analisi della traccia salvata · {neural ? 'Beat This!' : 'librosa'}
                <button
                  className="rounded-lg border border-zinc-700 px-3 py-2 font-semibold text-zinc-200 hover:text-yellow-300"
                  disabled={busy}
                  onClick={() => submit(score.score_id)}
                >
                  Ricalcola note e battute
                </button>
              </div>
            )}{' '}
            {!history.length && (
              <p className="text-xs text-zinc-500">I risultati resteranno disponibili su questo PC.</p>
            )}
            {history.map((item) => (
              <div key={item.score_id} className="flex items-center gap-2 border-t border-zinc-800 py-2">
                <button
                  disabled={busy}
                  onClick={() => {
                    setError('');
                    api
                      .getScore(item.score_id)
                      .then(setScore)
                      .catch((e) => setError(message(e)));
                  }}
                  className="min-w-0 flex-1 text-left text-sm hover:text-brand"
                >
                  <span className="block truncate">{item.title}</span>
                  <span className="text-xs text-zinc-500">
                    {item.note_count} note · {time(item.duration)} ·{' '}
                    {new Date(item.created_at).toLocaleDateString('it')}
                  </span>
                </button>
                <button
                  aria-label={'Elimina ' + item.title}
                  onClick={() => remove(item)}
                  className="p-2 text-zinc-500 hover:text-red-300"
                >
                  <Trash2 size={15} />
                </button>
              </div>
            ))}
          </div>
        </aside>
        <main className="min-w-0 flex-1 md:overflow-y-auto">
          {score ? (
            <div className="p-4">
              {score.notes.length > 0 && <div className="mb-4">
                <button className="rounded-lg bg-zinc-800 px-4 py-2 text-sm text-brand"
                  disabled={busy} onClick={() => setEditing(editing === score.score_id ? undefined : score.score_id)}>
                  {editing === score.score_id ? 'Chiudi correzioni' : 'Correggi spartito'}
                </button>
                {editing === score.score_id && <div className="score-correction mt-3 rounded-xl border border-zinc-700 p-4">
                  <Editor key={score.score_id} score={score} ready={async id => {
                    const result = await api.getScore(id);
                    setHistory(prev => [result, ...prev.filter(s => s.score_id !== id)]);
                    setEditing(undefined);
                    setScore(result);
                  }}/>
                </div>}
              </div>}
              <BassPlayer key={score.score_id} score={score} active={active} shortcuts={shortcuts && editing !== score.score_id} />
            </div>
          ) : (
            null
          )}
        </main>
    </section>
  );
}

function InstrumentFocus({instrument,value,onChange}:{instrument:string;value:number;onChange:(db:number)=>void}){
  return <label className="flex items-center gap-2"><AudioLines size={15}/> Focus {instrument}
    <select value={value} onChange={e=>onChange(Number(e.target.value))}>
      {[0,3,6,9,12].map(db=><option key={db} value={db}>{db?'+'+db+' dB':'Disattivato'}</option>)}
    </select>
  </label>
}
