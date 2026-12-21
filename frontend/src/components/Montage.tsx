import { ExportButton, type ExportTarget } from './ExportButton';
import { StudioContext } from './Studio';
import { useContext, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  ArrowRight,
  ChevronLeft,
  ClipboardPaste,
  Copy,
  FileMusic,
  FolderOpen,
  GripVertical,
  Pause,
  Play,
  Plus,
  Redo2,
  Repeat2,
  RotateCcw,
  Scissors,
  SkipBack,
  Trash2,
  Undo2,
  VolumeX,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { AudioDrop } from './AudioDrop';
import { Heading } from './WorkspaceIntro';
import {
  beatSources,
  beatFrames,
  type Clip,
  type Edit,
  type Recording,
  effect,
  length,
  rate,
  replace,
  silences,
  slice,
  time,
} from '../lib/montage';
import './montage.css';

const base = '/api/edits';
type Saved = { id: string; title: string; frames: number; pitch: number };
type Props = { active: boolean; send: (file: File, target: 'mixer' | 'scores') => void };
const signed = (n: number) => (n > 0 ? '+' + n : String(n));
async function request(url: string, options?: RequestInit) {
  const r = await fetch(url, options);
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw Error(
      typeof detail.detail === 'string'
        ? detail.detail
        : 'Operazione non riuscita. Controlla il file e lo spazio disponibile.',
    );
  }
  return r;
}

export function Montage({ active, send }: Props) {
  const [rec, setRec] = useState<Recording | null>(null);
  const [library, setLibrary] = useState<Saved[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const abort = useRef<AbortController | null>(null);
  const [undo, setUndo] = useState<Edit[]>([]),
    [redo, setRedo] = useState<Edit[]>([]);
  const [clipboard, setClipboard] = useState<Clip[]>([]);
  const [grid, setGrid] = useState<{ url: string; sources: ReturnType<typeof beatSources>; bpm: number }>();
  const {
    prefs: { beatSnap: snap },
    update,
  } = useContext(StudioContext);
  const [showBeats, setShowBeats] = useState(true);
  const [beatError, setBeatError] = useState('');
  const [region, setRegion] = useState([0, 0]);
  const [now, setNow] = useState(0),
    [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false),
    [speed, setSpeed] = useState(1);
  const [zoom, setZoom] = useState(1),
    [offset, setOffset] = useState(0);
  const [db, setDb] = useState(3);
  const [detect, setDetect] = useState(false),
    [threshold, setThreshold] = useState(-42),
    [minimum, setMinimum] = useState(2);
  const audio = useRef<HTMLAudioElement>(null),
    extra = useRef<HTMLInputElement>(null);
  const anchor = useRef<number | null>(null),
    drag = useRef<number | null>(null);
  const seekTo = useRef(0);
  const [a, b] = region;
  const selected = b > a;
  const [onlySelection, setOnlySelection] = useState(true);
  const excerpt = selected && onlySelection;
  const edit = rec?.edit ?? { clips: [], cuts: [], pitch: 0 };
  const total = length(edit.clips);
  const points = [0, ...edit.cuts, total];
  const span = Math.ceil(total / zoom);
  const left = Math.max(0, Math.min(Math.round(offset), total - span));
  const pos = (n: number) => ((n - left) / span) * 100 + '%';
  const url = rec ? base + '/' + rec.id : '';
  const query = '?rev=' + rec?.rev;
  const src = url + '/audio' + query;
  const mapped = useMemo(
    () =>
      grid?.url === url
        ? {
            bpm: grid.bpm,
            frames: beatFrames(edit.clips, grid.sources),
          }
        : undefined,
    [grid, url, edit.clips],
  );
  const beats = showBeats ? mapped : undefined;
  useEffect(() => {
    if (!active || !rec || !showBeats || mapped || busy || beatError) return;
    const controller = new AbortController();
    const { signal } = controller;
    request(url + '/beats' + query, { signal })
      .then((r) => r.json())
      .then(({ frames, bpm }) => {
        if (!signal.aborted) setGrid({ sources: beatSources(rec.edit.clips, frames), bpm, url });
      })
      .catch((e) => {
        if (!signal.aborted) setBeatError(e.message);
      });
    return () => controller.abort();
  }, [active, rec, showBeats, mapped, busy, beatError, url, query]);
  const output = excerpt ? url + '/selection' + query + '&start=' + a + '&end=' + b : src;
  const name =
    (rec?.title || 'Prova') +
    (edit.pitch ? ' (' + signed(edit.pitch) + ' st)' : '') +
    (excerpt ? ' - selezione.wav' : ' - montaggio.wav');
  const exportTargets: ExportTarget[] = [];
  function track(part: boolean) {
    const from = part ? a : 0,
      to = part ? b : total;
    exportTargets.push({
      label: part ? 'Solo selezione' : 'Tutto il montaggio',
      name: name.replace(/ - (selezione|montaggio)\.wav$/, part ? ' - selezione' : ' - montaggio'),
      formats: ['wav', 'mp3', 'flac'],
      create: (fmt, bitrate) =>
        fetch(
          fmt === 'wav' && !part
            ? src
            : url + '/selection' + query + `&start=${from}&end=${to}&fmt=${fmt}&bitrate=${bitrate}`,
        ),
    });
  }
  track(excerpt);
  if (selected) track(!excerpt);
  if (edit.cuts.length)
    exportTargets.push({
      label: 'Brani separati · ZIP',
      name: (rec?.title ?? 'Prova') + ' - brani',
      zip: true,
      formats: ['wav', 'mp3', 'flac'],
      create: (fmt, bitrate) => fetch(url + '/zip' + query + `&fmt=${fmt}&bitrate=${bitrate}`),
    });
  const gaps = useMemo(
    () => (rec && detect ? silences(rec, threshold, minimum) : []),
    [rec, detect, threshold, minimum],
  );
  const stepMs = span <= rate * 3 ? 1 : span <= rate * 30 ? 10 : 100;
  const step = Math.round((rate * stepMs) / 1000);
  const maxZoom = Math.max(1, total / Math.ceil(rate * 0.025));
  const wave = useRef<HTMLDivElement>(null);
  const hoverTime = useRef<HTMLSpanElement>(null);
  function magnify(target: number, anchor = now, fraction = 0.5) {
    const z = Math.max(1, Math.min(target, maxZoom));
    setZoom(z);
    const width = Math.ceil(total / z);
    const origin = anchor - width * fraction;
    const frame = audio.current ? Math.round(audio.current.currentTime * rate) : now;
    setOffset(playing ? Math.max(frame - width * 0.95, Math.min(frame - width * 0.05, origin)) : origin);
  }
  useEffect(() => {
    const el = wave.current;
    if (!el) return;
    function wheel(e: WheelEvent) {
      if (e.ctrlKey || !e.deltaY) return;
      e.preventDefault();
      const bounds = (e.currentTarget as HTMLElement).getBoundingClientRect();
      const x = (e.clientX - bounds.left) / bounds.width;
      magnify(zoom * (e.deltaY < 0 ? 1.5 : 1 / 1.5), left + x * span, x);
    }
    el.addEventListener('wheel', wheel, { passive: false });
    return () => el.removeEventListener('wheel', wheel);
  }, [zoom, left, span, total, playing]);
  // Overlap windows so the previous data covers playback while the next block loads.
  const hop = Math.max(1, Math.ceil(span / 4800));
  const stride = Math.max(rate, span);
  const start = span <= 1_333_333 ? Math.floor(left / stride) * stride : left;
  const end = Math.min(total, start + Math.min(4_000_000, stride * 3));
  const detailUrl =
    rec && zoom > 1 && span <= 4_000_000 && hop < rec.hop
      ? url + '/peaks' + query + '&start=' + start + '&end=' + end + '&hop=' + hop
      : '';
  const [detail, setDetail] = useState<{
    src: string;
    start: number;
    end: number;
    hop: number;
    peaks: Float32Array;
  }>();
  useEffect(() => {
    if (!detailUrl || !active) return;
    const controller = new AbortController();
    const { signal } = controller;
    fetch(detailUrl, { signal })
      .then(async (res) => {
        if (!res.ok) return;
        const peaks = new Float32Array(await res.arrayBuffer());
        if (!signal.aborted) setDetail({ src, start, end, hop, peaks });
      })
      .catch(() => {
        /* Keep the overview if the recording is unavailable. */
      });
    return () => controller.abort();
  }, [detailUrl, active, src, start, end, hop]);
  const bars = useMemo(() => {
    if (!rec) return [];
    const block =
      detail?.src === src && detail.start <= left && detail.end >= left + span && detail.hop < rec.hop
        ? detail
        : null;
    const values = block?.peaks ?? rec.peaks;
    const step = block?.hop ?? rec.hop;
    const first = left - (block?.start ?? 0);
    const count = Math.min(2400, Math.ceil(span / step));
    return Array.from({ length: count }, (_, i) => {
      const l = Math.floor((first + (span * i) / count) / step);
      const r = Math.ceil((first + (span * (i + 1)) / count) / step);
      let peak = 0;
      for (let j = l; j < r; j++) peak = Math.max(peak, values[j] ?? 0);
      return block ? peak : peak / 1000;
    });
  }, [rec, left, span, detail, src]);
  const waveform = useMemo(() => {
    const max = Math.max(0.02, ...bars);
    return bars
      .map((v, i) => {
        const y = Math.max(0.65, 74 * Math.sqrt(v / max));
        return 'M' + ((i + 0.5) * 1100) / bars.length + ' ' + (80 - y) + 'v' + 2 * y;
      })
      .join(' ');
  }, [bars]);
  const markers = useMemo(() => {
    if (!beats) return null;
    const visible = beats.frames.filter((x) => x >= left && x <= left + span);
    const dense = visible.length > 300;
    return visible.map((x) => (
      <i className={dense ? 'beat dense' : 'beat'} key={x} style={{ left: pos(x) }} />
    ));
  }, [beats, left, span]);
  function refresh() {
    request(base)
      .then((r) => r.json())
      .then(setLibrary)
      .catch((e) => setError(e.message));
  }
  useEffect(() => {
    if (active && !rec) refresh();
    if (!active) setLibrary([]);
    if (!active) audio.current?.pause();
  }, [active, rec]);
  useEffect(() => {
    if (!active) return;
    const reveal = (e: Event) => {
      if ((e as CustomEvent).detail === 'montage' && !busy) close();
    };
    window.addEventListener('studio-library', reveal);
    return () => window.removeEventListener('studio-library', reveal);
  }, [active, busy]);
  function close() {
    audio.current?.pause();
    setLibrary([]);
    setRec(null);
    setUndo([]);
    setRedo([]);
    setClipboard([]);
    setZoom(1);
    setOffset(0);
    setNow(0);
    setPlaying(false);
    setSpeed(1);
    setOnlySelection(true);
    seekTo.current = 0;
    setRegion([0, 0]);
    setLoop(false);
    setError('');
    setDetect(false);
    setGrid(undefined);
    setShowBeats(true);
    setBeatError('');
  }
  async function run(label: string, fn: (signal: AbortSignal) => Promise<void>) {
    if (abort.current) return;
    const controller = new AbortController();
    abort.current = controller;
    audio.current?.pause();
    setBusy(label);
    setError('');
    try {
      await fn(controller.signal);
    } catch (e) {
      if (!controller.signal.aborted) setError((e as Error).message);
      else if (rec) {
        const current = await fetch(url).catch(() => null);
        if (current?.ok) setRec(await current.json());
      }
    } finally {
      abort.current = null;
      setBusy('');
    }
  }
  function accept(data: Recording, frame = 0) {
    const size = length(data.edit.clips);
    const t = Math.min(frame, size);
    const nextZoom = Math.min(zoom, Math.max(1, size / Math.ceil(rate * 0.025)));
    setZoom(nextZoom);
    seekTo.current = t;
    setRec(data);
    setBeatError('');
    setNow(t);
    setRegion([t, t]);
    setLoop(false);
    setOffset(Math.max(0, t - size / nextZoom / 2));
  }
  function remember() {
    setUndo((old) => [...old.slice(-49), edit]);
    setRedo([]);
  }
  function load(file: File, append = false) {
    run(append ? 'Aggiunta in coda…' : 'Preparazione della forma d’onda…', async (signal) => {
      const body = new FormData();
      body.append('file', file);
      const result = await request(append ? url + '/append' + query : base, { method: 'POST', body, signal });
      const data = await result.json();
      if (append) {
        remember();
        setGrid(undefined);
      }
      accept(data, append ? total : 0);
    });
  }
  function save(next: Edit, frame = now, history = '') {
    if (!next.clips.length) {
      setError('Mantieni almeno una parte della registrazione.');
      return;
    }
    run(next.pitch !== edit.pitch ? 'Cambio di tonalità…' : 'Salvataggio del montaggio…', async (signal) => {
      const r = await request(url + query, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(next),
        signal,
      });
      const data = await r.json();
      if (history === 'undo') {
        setUndo(undo.slice(0, -1));
        setRedo([...redo, edit]);
      } else if (history === 'redo') {
        setRedo(redo.slice(0, -1));
        setUndo([...undo, edit]);
      } else remember();
      accept(data, frame);
      if (selected && next.pitch !== edit.pitch && !history) {
        setRegion([a, b]);
        setLoop(loop);
      }
    });
  }
  function go(frame: number) {
    const t = Math.max(0, Math.min(frame, total));
    seekTo.current = t;
    if (audio.current) audio.current.currentTime = t / rate;
    setNow(t);
  }
  function select(x: number, y: number) {
    setOnlySelection(true);
    audio.current?.pause();
    setRegion([x, y]);
    go(x);
    if (x < left || x >= left + span) setOffset(Math.max(0, x - span * 0.1));
  }
  function toggle() {
    const el = audio.current;
    if (!el || busy) return;
    if (!el.paused) {
      el.pause();
      return;
    }
    if (selected && (now < a || now >= b)) go(a);
    else if (now >= total) go(0);
    else go(now);
    el.playbackRate = speed;
    el.play().catch(() => setError('Riproduzione non disponibile. Riapri il montaggio.'));
  }
  useEffect(() => {
    if (!playing) return;
    let id = 0;
    function tick() {
      const el = audio.current;
      if (!el || el.paused) return;
      if (el.seeking) {
        id = requestAnimationFrame(tick);
        return;
      }
      let frame = Math.round(el.currentTime * rate);
      if (selected && frame >= b) {
        if (loop) {
          frame = a;
          go(a);
        } else {
          el.pause();
          go(b);
          return;
        }
      } else setNow(frame);
      if (frame > left + span || frame < left) setOffset(Math.max(0, frame - span * 0.1));
      id = requestAnimationFrame(tick);
    }
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, a, b, loop, span, left]);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (
        !active ||
        !rec ||
        busy ||
        document.querySelector('dialog[open],[aria-modal=true]') ||
        (e.target as HTMLElement)?.closest('input,select,textarea,[contenteditable=true]')
      )
        return;
      if (e.altKey || e.defaultPrevented || e.isComposing) return;
      const cmd = e.ctrlKey || e.metaKey;
      const action = cmd ? e.key.toLowerCase() : e.key === 'Backspace' ? 'Delete' : e.key;
      if ((cmd && ['z', 'x', 'c', 'v'].includes(action)) || action === 'Delete') {
        if (window.getSelection()?.toString()) return;
        e.preventDefault();
        if (e.repeat) return;
        if (action === 'z') {
          const stack = e.shiftKey ? redo : undo;
          if (stack.length) save(stack[stack.length - 1], now, e.shiftKey ? 'redo' : 'undo');
        } else if (action === 'v' && clipboard.length) save(replace(edit, now, now, clipboard), now);
        else if (action === 'c' && selected) apply('copy');
        else if (selected && b - a < total) {
          if (action === 'x') apply('cut');
          if (action === 'Delete') save(replace(edit, a, b, []), a);
        }
        return;
      }
      if (e.code === 'Space' && !(e.target as HTMLElement)?.closest('button')) {
        e.preventDefault();
        toggle();
      }
      if (e.key === 'Escape') {
        setRegion([now, now]);
        setLoop(false);
      }
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  });
  function at(e: React.PointerEvent<SVGSVGElement | HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const frame = Math.round(left + span * Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)));
    if (!snap || !beats || e.altKey) return frame;
    let distance = (10 * span) / rect.width,
      target = frame;
    for (const beat of beats.frames) {
      if (beat < left || beat > left + span || Math.abs(frame - beat) > distance) continue;
      distance = Math.abs(frame - beat);
      target = beat;
    }
    return target;
  }
  function apply(kind: string) {
    const fade = Math.min(3 * rate, Math.floor(total / 2));
    const start = selected ? a : kind === 'out' ? total - fade : 0,
      end = selected ? b : kind === 'in' ? fade : total;
    const clips = slice(edit.clips, start, end);
    if (kind === 'copy') {
      setClipboard(clips);
      return;
    }
    if (kind === 'cut') {
      setClipboard(clips);
      save(replace(edit, a, b, []), a);
      return;
    }
    if (kind === 'keep') {
      save({ ...edit, clips, cuts: edit.cuts.filter((x) => x > a && x < b).map((x) => x - a) }, 0);
      return;
    }
    save(replace(edit, start, end, effect(clips, kind, db), true), start);
  }
  function move(i: number, j: number) {
    if (i === j || j < 0 || j >= points.length - 1) return;
    const parts = points.slice(1).map((end, k) => slice(edit.clips, points[k], end));
    parts.splice(j, 0, ...parts.splice(i, 1));
    let t = 0;
    const cuts = parts.slice(0, -1).map((part) => (t += length(part)));
    save({ ...edit, clips: parts.flat(), cuts }, j ? cuts[j - 1] : 0);
  }
  function handoff(target: 'mixer' | 'scores') {
    run('Preparazione del WAV…', async (signal) => {
      const blob = await (await request(output, { signal })).blob();
      send(new File([blob], name, { type: 'audio/wav' }), target);
    });
  }
  const status = (
    <>
      {busy && (
        <div className="mt-status" role="status">
          <span>{busy}</span>
          <button onClick={() => abort.current?.abort()}>Annulla</button>
        </div>
      )}
      {error && (
        <p role="alert" className="text-sm text-red-300">
          {error}
        </p>
      )}
    </>
  );
  if (!rec)
    return (
      <div hidden={!active} className="landing montage">
        <aside className="workspace-body space-y-4">
          <Heading id="montage" />
          <AudioDrop change={(f) => f && load(f)} disabled={!!busy} progress={null} />
          {status}
          <div className="mt-intro">
            <span>
              <Scissors />
              Taglia e riordina
            </span>
            <span>
              <Repeat2 />
              Ripeti un passaggio
            </span>
            <span>
              <FileMusic />
              Cambia tonalità
            </span>
          </div>
          <div className="mt-library">
            <h2>Montaggi salvati</h2>
            {!library.length && <p>Qui ritroverai le tue prove. L’originale resta intatto.</p>}
            {library.map((item) => (
              <div key={item.id} className="mt-row">
                <button
                  className="mt-open"
                  disabled={!!busy}
                  onClick={() =>
                    run('Apertura…', async (signal) =>
                      accept(await (await request(base + '/' + item.id, { signal })).json()),
                    )
                  }
                >
                  <FolderOpen />
                  {item.title}
                  <small>
                    {time(item.frames)} · {signed(item.pitch)} st
                  </small>
                </button>
                <button
                  aria-label={'Elimina ' + item.title}
                  disabled={!!busy}
                  onClick={() => {
                    if (confirm('Eliminare il montaggio e le copie locali di ' + item.title + '?'))
                      run('Eliminazione…', async (signal) => {
                        await request(base + '/' + item.id, { method: 'DELETE', signal });
                        refresh();
                      });
                  }}
                >
                  <Trash2 />
                </button>
              </div>
            ))}
          </div>
        </aside>
      </div>
    );
  return (
    <div hidden={!active} className="landing montage">
      <aside className="mt-editor">
        <audio
          ref={audio}
          src={src}
          onLoadedMetadata={(e) => {
            e.currentTarget.currentTime = seekTo.current / rate;
            e.currentTarget.playbackRate = speed;
          }}
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => {
            if (loop && selected) {
              go(a);
              void audio.current?.play();
            } else setNow(total);
          }}
        />
        <div className="mt-row mt-head">
          <button onClick={close} disabled={!!busy}>
            <ChevronLeft />
            Montaggi
          </button>
          <h1 title={rec.title}>{rec.title}</h1>
          <small>{busy ? '' : 'Salvato in locale'}</small>
          <button
            disabled={!!busy || !undo.length}
            aria-label="Annulla modifica"
            title="Annulla modifica (Ctrl+Z)"
            onClick={() => save(undo[undo.length - 1], now, 'undo')}
          >
            <Undo2 />
          </button>
          <button
            disabled={!!busy || !redo.length}
            aria-label="Ripristina modifica"
            title="Ripristina modifica (Ctrl+Maiusc+Z)"
            onClick={() => save(redo[redo.length - 1], now, 'redo')}
          >
            <Redo2 />
          </button>
          <button
            aria-label="Riparti dalla prima registrazione"
            title="Riparti dalla prima registrazione"
            disabled={!!busy || !rec.original}
            onClick={() => {
              if (
                rec.original &&
                confirm(
                  'Ripartire dalla prima registrazione senza tagli, aggiunte o trasposizioni? Puoi annullare questa modifica.',
                )
              )
                save(rec.original, 0);
            }}
          >
            <RotateCcw />
          </button>
          <button disabled={!!busy} onClick={() => extra.current?.click()}>
            <Plus />
            Aggiungi audio
          </button>
          <input
            ref={extra}
            hidden
            type="file"
            accept="audio/*,.mp4,.wma"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) load(f, true);
              e.target.value = '';
            }}
          />
        </div>
        {status}
        {beatError && <small role="status">{beatError}</small>}
        <fieldset disabled={!!busy}>
          <div className="mt-panel">
            <div className="mt-row">
              <strong className="mt-clock">
                {time(now, true)} <small>/ {time(total)}</small>
              </strong>
              <div className="mt-grow">
                {selected ? (
                  <div className="mt-row mt-bounds">
                    <small>±{stepMs} ms</small>
                    <button
                      aria-label={`Anticipa A di ${stepMs} ms`}
                      disabled={a === 0}
                      onClick={() => select(Math.max(0, a - step), b)}
                    >
                      −
                    </button>
                    <span>A {time(a, true)}</span>
                    <button
                      aria-label={`Posticipa A di ${stepMs} ms`}
                      disabled={a + step >= b}
                      onClick={() => select(a + step, b)}
                    >
                      +
                    </button>
                    <button
                      aria-label={`Anticipa B di ${stepMs} ms`}
                      disabled={b - step <= a}
                      onClick={() => select(a, b - step)}
                    >
                      −
                    </button>
                    <span>B {time(b, true)}</span>
                    <button
                      aria-label={`Posticipa B di ${stepMs} ms`}
                      disabled={b >= total}
                      onClick={() => select(a, Math.min(total, b + step))}
                    >
                      +
                    </button>
                    <button
                      aria-label="Deseleziona"
                      onClick={() => {
                        setRegion([now, now]);
                        setLoop(false);
                      }}
                    >
                      ×
                    </button>
                  </div>
                ) : (
                  'Trascina per selezionare · Clic per posizionarti · Rotella per zoomare'
                )}
              </div>
              {selected && (
                <button onClick={() => magnify(total / ((b - a) * 1.1), (a + b) / 2)}>Zoom selezione</button>
              )}
              <button disabled={zoom === 1} onClick={() => magnify(1)}>
                Tutto
              </button>
              <button
                aria-label="Riduci zoom"
                disabled={zoom === 1}
                onClick={() => magnify(zoom / 2, left + span / 2)}
              >
                <ZoomOut />
              </button>
              <small>{Number(zoom.toFixed(1))}×</small>
              <button
                aria-label="Aumenta zoom"
                disabled={zoom >= maxZoom}
                onClick={() => magnify(zoom * 2, now >= left && now < left + span ? now : left + span / 2)}
              >
                <ZoomIn />
              </button>
            </div>
            <div
              className="mt-scale"
              title="Clic per posizionarti"
              onPointerDown={(e) => {
                if (busy || e.button !== 0) return;
                (document.activeElement as HTMLElement)?.blur?.();
                const f = at(e);
                setLoop(false);
                select(f, f);
              }}
            >
              {Array.from({ length: 7 }, (_, i) => (
                <span key={i}>{time(left + (span * i) / 6, span < rate * 8)}</span>
              ))}
            </div>
            <div className="mt-wave" ref={wave} title="Rotella per zoomare nel punto indicato">
              <svg
                viewBox="0 0 1100 160"
                preserveAspectRatio="none"
                aria-label="Forma d’onda"
                onPointerDown={(e) => {
                  if (busy || e.button !== 0) return;
                  (document.activeElement as HTMLElement)?.blur?.();
                  e.currentTarget.setPointerCapture(e.pointerId);
                  const f = at(e);
                  anchor.current = f;
                  audio.current?.pause();
                  setRegion([f, f]);
                  setNow(f);
                  setLoop(false);
                }}
                onPointerMove={(e) => {
                  if (anchor.current === null) return;
                  const f = at(e);
                  setRegion([Math.min(f, anchor.current), Math.max(f, anchor.current)]);
                }}
                onPointerUp={(e) => {
                  if (anchor.current === null) return;
                  const f = at(e),
                    x = anchor.current;
                  anchor.current = null;
                  if (Math.abs(f - x) < span / 1000) select(x, x);
                  else select(Math.min(x, f), Math.max(x, f));
                }}
                onPointerCancel={() => {
                  if (anchor.current !== null) select(anchor.current, anchor.current);
                  anchor.current = null;
                }}
              >
                <path d={waveform} stroke="currentColor" strokeWidth={Math.max(0.38, 860 / bars.length)} />
              </svg>
              {markers}
              {gaps.map(([x, y]) => (
                <i className="gap" key={x} style={{ left: pos(x), width: ((y - x) / span) * 100 + '%' }} />
              ))}
              {selected && (
                <i className="region" style={{ left: pos(a), width: ((b - a) / span) * 100 + '%' }} />
              )}
              {edit.cuts.map((x) => (
                <i key={x} className="split" style={{ left: pos(x) }} />
              ))}
              <i className="cursor" style={{ left: pos(now) }} />
            </div>
            <div className="mt-progress">
              <output>{time(now, true)}</output>
              <div className="relative flex items-center">
                <span ref={hoverTime} aria-hidden="true" className="mt-hover-time" hidden />
                <input
                  aria-label="Avanzamento brano"
                  onPointerMove={(e) => {
                    const label = hoverTime.current;
                    if (!label) return;
                    const rect = e.currentTarget.getBoundingClientRect();
                    const fraction = Math.max(
                      0,
                      Math.min(1, (e.clientX - rect.left - 8) / Math.max(1, rect.width - 16)),
                    );
                    label.style.left = fraction * 100 + '%';
                    label.textContent = time(fraction * total, true);
                    label.hidden = false;
                  }}
                  onPointerLeave={() => {
                    if (hoverTime.current) hoverTime.current.hidden = true;
                  }}
                  aria-valuetext={time(now, true)}
                  type="range"
                  min={0}
                  max={total}
                  value={now}
                  onChange={(e) => {
                    const t = +e.target.value;
                    if (selected && (t < a || t >= b)) {
                      setRegion([t, t]);
                      setLoop(false);
                    }
                    go(t);
                    setOffset(Math.max(0, t - span / 2));
                  }}
                />
              </div>
              <span>{time(total, true)}</span>
            </div>
            <div className="mt-row mt-player">
              <button
                aria-label="Torna all’inizio"
                onClick={() => {
                  select(0, 0);
                  setLoop(false);
                  setOffset(0);
                }}
              >
                <SkipBack />
              </button>
              <button className="mt-primary" onClick={toggle}>
                {playing ? <Pause /> : <Play />}
                {playing ? 'Pausa' : 'Ascolta'}
              </button>
              <button disabled={!selected} aria-pressed={loop} onClick={() => setLoop(!loop)}>
                <Repeat2 />
                Loop A–B
              </button>
              <button
                aria-pressed={showBeats && !beatError}
                title={beatError || 'Mostra o nascondi le barre grigie dei battiti'}
                onClick={() => {
                  if (beatError) setBeatError('');
                  else setShowBeats(!showBeats);
                }}
              >
                {beatError
                  ? 'Riprova battiti'
                  : beats
                    ? `Battiti · ${beats.bpm} BPM`
                    : showBeats
                      ? 'Analisi battiti…'
                      : 'Mostra battiti'}
              </button>
              {beats && (
                <button
                  aria-pressed={snap}
                  onClick={() => {
                    update({ beatSnap: !snap });
                  }}
                  title="Aggancio entro 10 pixel. Tieni premuto Alt per ignorarlo."
                >
                  Aggancia ai battiti
                </button>
              )}
              <label>
                Velocità{' '}
                <select
                  value={speed}
                  onChange={(e) => {
                    setSpeed(+e.target.value);
                    if (audio.current) audio.current.playbackRate = +e.target.value;
                  }}
                >
                  {[0.5, 0.65, 0.75, 0.9, 1, 1.1, 1.25, 1.5, 2].map((n) => (
                    <option key={n} value={n}>
                      {n}×
                    </option>
                  ))}
                </select>
              </label>
              <label className="mt-tone">
                Tonalità{' '}
                <select
                  aria-label="Tonalità in semitoni"
                  value={edit.pitch}
                  onChange={(e) => save({ ...edit, pitch: +e.target.value })}
                >
                  {Array.from({ length: 25 }, (_, i) => (
                    <option key={i} value={i - 12}>
                      {i === 12
                        ? 'Originale'
                        : signed(i - 12) + (Math.abs(i - 12) === 1 ? ' semitono' : ' semitoni')}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>
          <div className="mt-panel">
            <div className="mt-row">
              <button disabled={!selected || b - a === total} title="Ctrl+X" onClick={() => apply('cut')}>
                <Scissors />
                Taglia
              </button>
              <button
                disabled={!selected || b - a === total}
                title="Canc o Backspace"
                onClick={() => save(replace(edit, a, b, []), a)}
              >
                Elimina selezione
              </button>
              <button disabled={!selected} onClick={() => apply('keep')}>
                Mantieni selezione
              </button>
              <button disabled={!selected} title="Ctrl+C" onClick={() => apply('copy')}>
                <Copy />
                Copia
              </button>
              <button
                title="Ctrl+V"
                disabled={!clipboard.length}
                onClick={() => save(replace(edit, now, now, clipboard), now)}
              >
                <ClipboardPaste />
                Incolla{clipboard.length ? ' · ' + time(length(clipboard)) : ''}
              </button>
              <button disabled={!selected} onClick={() => apply('mute')}>
                <VolumeX />
                Silenzia
              </button>
              <button disabled={!selected} onClick={() => apply('reverse')} title="Riproduci al contrario">
                Inverti
              </button>
              <button aria-pressed={detect} onClick={() => setDetect(!detect)}>
                Rileva silenzi
              </button>
            </div>
            <div className="mt-row mt-secondary">
              <small>{selected ? 'Selezione' : 'Intero brano'}</small>
              <button onClick={() => apply('in')}>
                Fade in{!selected && ' · ' + Math.min(3, total / (2 * rate)).toFixed(1) + ' s'}
              </button>
              <button onClick={() => apply('out')}>
                Fade out{!selected && ' · ' + Math.min(3, total / (2 * rate)).toFixed(1) + ' s'}
              </button>
              <label>
                Volume{' '}
                <input type="range" min="-24" max="12" value={db} onChange={(e) => setDb(+e.target.value)} />{' '}
                {signed(db)} dB
              </label>
              <button onClick={() => apply('volume')}>Applica volume</button>
            </div>
            {detect && (
              <>
                <div className="mt-row mt-secondary">
                  <label>
                    Soglia{' '}
                    <input
                      type="range"
                      min="-75"
                      max="-15"
                      value={threshold}
                      onChange={(e) => setThreshold(+e.target.value)}
                    />{' '}
                    {threshold} dB
                  </label>
                  <label>
                    Durata minima{' '}
                    <select value={minimum} onChange={(e) => setMinimum(+e.target.value)}>
                      {[0.5, 1, 2, 3, 5, 10].map((n) => (
                        <option key={n} value={n}>
                          {n} s
                        </option>
                      ))}
                    </select>
                  </label>
                  <small>{gaps.length} pause · Seleziona, ascolta e decidi se tagliare.</small>
                </div>
                <div className="mt-row mt-gaps">
                  {gaps.map(([x, y]) => (
                    <button key={x} onClick={() => select(x, y)}>
                      {time(x, true)} – {time(y, true)}
                    </button>
                  ))}
                </div>
              </>
            )}
          </div>
          <div className="mt-panel">
            <div className="mt-row">
              <h2>Brani · {points.length - 1}</h2>
              <button
                disabled={now <= 0 || now >= total || edit.cuts.includes(now)}
                onClick={() => save({ ...edit, cuts: [...edit.cuts, now].sort((a, b) => a - b) })}
              >
                Dividi al cursore
              </button>
              <small>Trascina i brani per riordinarli.</small>
            </div>
            {edit.cuts.length > 0 && (
              <div className="mt-parts">
                {points.slice(1).map((end, i) => (
                  <div
                    className="mt-row"
                    draggable
                    key={i}
                    onDragStart={() => (drag.current = i)}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      if (drag.current !== null) move(drag.current, i);
                      drag.current = null;
                    }}
                    onDragEnd={() => (drag.current = null)}
                  >
                    <button className="mt-open" onClick={() => select(points[i], end)}>
                      <GripVertical />
                      Brano {i + 1}
                      <small>
                        {time(points[i], true)} – {time(end, true)}
                      </small>
                    </button>
                    <button aria-label="Sposta su" disabled={!i} onClick={() => move(i, i - 1)}>
                      <ArrowUp />
                    </button>
                    <button
                      aria-label="Sposta giù"
                      disabled={i === points.length - 2}
                      onClick={() => move(i, i + 1)}
                    >
                      <ArrowDown />
                    </button>
                    {i > 0 && (
                      <button
                        onClick={() => save({ ...edit, cuts: edit.cuts.filter((x) => x !== points[i]) })}
                      >
                        Unisci al precedente
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
          <div className="mt-row mt-end">
            {selected ? (
              <label className="mt-grow">
                Invia a Mixer o Spartiti{' '}
                <select
                  value={excerpt ? 'part' : 'all'}
                  onChange={(e) => setOnlySelection(e.target.value === 'part')}
                >
                  <option value="part">Solo selezione</option>
                  <option value="all">Tutto il montaggio</option>
                </select>
              </label>
            ) : (
              <small className="mt-grow">La tonalità segue il file. Velocità e loop solo in ascolto.</small>
            )}
            <ExportButton targets={exportTargets} />
            <button onClick={() => handoff('scores')}>
              <FileMusic />
              Spartiti & Tab
            </button>
            <button className="mt-primary" onClick={() => handoff('mixer')}>
              Vai al Mixer <ArrowRight />
            </button>
          </div>
        </fieldset>
      </aside>
    </div>
  );
}
