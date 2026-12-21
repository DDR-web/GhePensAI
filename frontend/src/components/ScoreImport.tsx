import { useEffect, useRef, useState } from 'react';
import type { BassScore } from '../types';
import { apiJson } from '../lib/api';
import { FileMusic, Plus, Trash2 } from 'lucide-react';

type Note = { pitch: number | null; ticks: number; tied: boolean };
type Revision = { bar: number; notes: Note[] };
type Part = { name: string; meter: number; bpm: number; bars: Note[][] };
type Draft = { part: Part; bar: number; octave: number; past: Revision[]; future: Revision[] };
type Preview = { handwritten?: boolean; pages: string[]; parts: Part[]; warnings: string[] };
const keys = ['Do', 'Do♯', 'Re', 'Re♯', 'Mi', 'Fa', 'Fa♯', 'Sol', 'Sol♯', 'La', 'La♯', 'Si'];
const pitchName = (n: number) => keys[n % 12] + (Math.floor(n / 12) - 1);
const lengths: Record<number, string> = {
  48: 'Intero',
  36: '1/2 ·',
  24: '1/2',
  18: '1/4 ·',
  12: '1/4',
  9: '1/8 ·',
  8: '1/4 terzina',
  6: '1/8',
  4: '1/8 terzina',
  3: '1/16',
};
const tunings = { standard: ['Standard', 28, 67], drop_d: ['Drop D', 26, 67], eb: ['Mi♭', 27, 66] } as const;
const btn = 'rounded-lg bg-zinc-800 px-3 py-2 hover:text-brand disabled:opacity-40';
const main =
  'flex items-center justify-center gap-2 rounded-lg bg-brand px-4 py-3 font-bold text-black disabled:opacity-40';
function fromScore(score?: BassScore): Preview | undefined {
  const rhythm = score?.rhythm;
  if (!score || !rhythm) return;
  return {
    pages: [],
    warnings: [],
    parts: [
      {
        name: score.title.slice(0, 180),
        meter: rhythm.meter,
        bpm: Math.min(300, Math.max(30, Math.round(rhythm.bpm))),
        bars: rhythm.bars.map((b) =>
          b.events.map((e) => ({
            pitch: e.note === null ? null : score.notes[e.note].pitch,
            ticks: e.length,
            tied: e.tied,
          })),
        ),
      },
    ],
  };
}

export function ScoreImport({ ready, score }: { ready: (id: string) => Promise<void>; score?: BassScore }) {
  const recording = score && score.separation_engine !== 'sheet';
  const [manual, setManual] = useState(false);
  const [meter, setMeter] = useState(4);
  const [large, setLarge] = useState(false);
  const [file, setFile] = useState<File>();
  const [url, setUrl] = useState('');
  const [result, setResult] = useState<Preview | undefined>(() => fromScore(score));
  const [past, setPast] = useState<Revision[]>([]);
  const [future, setFuture] = useState<Revision[]>([]);
  const [drafts, setDrafts] = useState<Record<number, Draft>>({});
  const [part, setPart] = useState<Part | undefined>(result?.parts[0]);
  const [index, setIndex] = useState(0);
  const [octave, setOctave] = useState(0);
  const [bar, setBar] = useState(0);
  const [tuning, setTuning] = useState<keyof typeof tunings>(
    score?.tuning === 'eb' || score?.tuning === 'drop_d' ? score.tuning : 'standard',
  );
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const optical = /\.(pdf|jpg|jpeg|png)$/i.test(file?.name || '');
  const pdf = /\.pdf$/i.test(file?.name || '');
  useEffect(() => {
    if (!file || !optical) {
      setUrl('');
      return;
    }
    const src = URL.createObjectURL(
      new Blob([file], {
        type: pdf ? 'application/pdf' : /\.png$/i.test(file.name) ? 'image/png' : 'image/jpeg',
      }),
    );
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [file]);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(() => {
    setConfirmed(false);
    setError('');
  }, [part, tuning, octave]);
  function choose(data: Preview, i: number, byHand = false) {
    const draft = result === data ? drafts[i] : undefined;
    if (part && result === data) setDrafts({ ...drafts, [index]: { part, bar, octave, past, future } });
    else setDrafts({});
    setPast(draft?.past ?? []);
    setFuture(draft?.future ?? []);
    setIndex(i);
    setBar(draft?.bar ?? 0);
    setPart(draft?.part ?? data.parts[i]);
    setOctave(draft?.octave ?? (optical && !byHand ? -1 : 0));
  }
  async function run(save: boolean, byHand = false, handwritten = false) {
    setError('');
    const c = new AbortController();
    controller.current = c;
    try {
      if (!save) {
        if (!file) return;
        setBusy(handwritten ? 'Lettura del manoscritto…' : optical && !byHand ? 'Lettura ottica locale in corso…' : 'Lettura in corso…');
        const body = new FormData();
        body.append('file', file);
        const params = optical ? `?manual=${byHand}&meter=${meter}&handwritten=${handwritten}` : '';
        const data = await apiJson<Preview>('/api/scores/read' + params, {
          method: 'POST',
          body,
          signal: c.signal,
        });
        const useManual = byHand || (optical && data.parts.length === 0);
        setManual(useManual);
        if (useManual)
          data.parts = [
            {
              name: 'Basso',
              meter,
              bpm: 100,
              bars: [Array.from({ length: meter }, () => ({ pitch: null, ticks: 12, tied: false }))],
            },
          ];
        setResult(data);
        choose(data, 0, useManual);
      } else {
        setBusy('Verifica della TAB e creazione audio…');
        const title = score
          ? score.title.slice(0, 167) + ' · correzione'
          : (file!.name.replace(/\.[^.]+$/, '') || 'Spartito').slice(0, 180);
        const { score_id } = await apiJson<{ score_id: string }>('/api/scores/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title, part, tuning, octave, parent_id: score?.score_id }),
          signal: c.signal,
        });
        await ready(score_id);
        setPart(undefined);
        setResult(undefined);
        setFile(undefined);
      }
    } catch (e) {
      if (!c.signal.aborted) setError(e instanceof Error ? e.message : 'Importazione fallita.');
    } finally {
      setBusy('');
    }
  }
  function change(notes: Note[]) {
    if (!part) return;
    setPast([...past.slice(-99), { bar, notes: part.bars[bar] }]);
    setFuture([]);
    setPart({ ...part, bars: part.bars.map((b, i) => (i === bar ? notes : b)) });
  }
  function restore(redo: boolean) {
    const from = redo ? future : past;
    const target = from[from.length - 1];
    if (!part || !target) return;
    const current = { bar: target.bar, notes: part.bars[target.bar] };
    setPast(redo ? [...past, current] : past.slice(0, -1));
    setFuture(redo ? future.slice(0, -1) : [...future, current]);
    setBar(target.bar);
    setPart({ ...part, bars: part.bars.map((b, i) => (i === target.bar ? target.notes : b)) });
  }
  const notes = part?.bars[bar] || [];
  const [, low, high] = tunings[tuning];
  const outside = (n: Note) =>
    n.pitch != null && (n.pitch + 12 * octave < low || n.pitch + 12 * octave > high);
  function firstProblem(part: Part) {
    let previous: number | null = null;
    let hasNotes = false;
    for (const [bar, notes] of part.bars.entries()) {
      let ticks = 0;
      for (const [i, note] of notes.entries()) {
        if (outside(note)) {
          return { bar, message: `Nota fuori estensione (n. ${i + 1}), controlla ottava o accordatura` };
        }
        if (note.tied && (note.pitch === null || previous !== note.pitch)) {
          return {
            bar,
            message: `Nota ${i + 1} · la legatura richiede una nota precedente della stessa altezza`,
          };
        }
        previous = note.pitch;
        hasNotes ||= note.pitch !== null;
        ticks += note.ticks;
      }
      const delta = ticks - part.meter * 12;
      if (delta)
        return {
          bar,
          message: `Durata da correggere · ${Math.abs(delta)}/48 in ${delta > 0 ? 'eccesso' : 'meno'}`,
        };
    }
    if (!hasNotes) return { bar: 0, message: 'La parte contiene solo pause' };
  }
  const problem = part && firstProblem(part);
  return (
    <div className="space-y-3 text-sm">
      <p>Linea singola di basso · 4 corde · 24 tasti · 2/4, 3/4 o 4/4</p>
      {score ? (
        <p className="text-amber-300">
          L’originale resta in libreria.{' '}
          {recording
            ? 'La copia mantiene la registrazione e i suoi battiti. MIDI e TAB seguono la griglia corretta.'
            : 'L’ascolto sintetico verrà aggiornato.'}
        </p>
      ) : (
        <label className="flex cursor-pointer items-center gap-3 rounded-xl border border-dashed border-zinc-600 p-4 hover:border-brand focus-within:border-brand">
          <FileMusic className="shrink-0 text-brand" />
          <span className="break-all">
            {file?.name || 'Scegli PDF, foto JPG o PNG, MusicXML o MXL · 32 MB · PDF fino a 20 pagine'}
          </span>
          <input
            className="sr-only"
            type="file"
            disabled={!!busy}
            accept=".pdf,.jpg,.jpeg,.png,.xml,.musicxml,.mxl"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              setFile(f);
              setManual(false);
              setError('');
              setPart(undefined);
              setResult(undefined);
              e.target.value = '';
            }}
          />
        </label>
      )}
      {optical && !part && (
        <p className="text-xs leading-relaxed text-zinc-400">
          Per un basso scritto a mano in chiave di Fa scegli “Leggi manoscritto”. Funziona in locale senza
          download. Per la lettura standard su Linux x86_64 con dpkg-deb, al primo
          uso scarichiamo{' '}
          <a
            className="text-brand underline"
            href="https://github.com/Audiveris/audiveris/releases"
            target="_blank"
            rel="noreferrer"
          >
            Audiveris
          </a>{' '}
          (78 MB) se assente. Sugli altri sistemi installalo prima.
        </p>
      )}
      {file && !part && !busy && (
        <button className={main} onClick={() => run(false)}>
          Leggi spartito
        </button>
      )}
      {file && optical && !part && !busy && (
        <div className="flex flex-wrap items-center gap-2">
          <label>
            Metro del manoscritto o se non rilevato{' '}
            <select disabled={!!busy} value={meter} onChange={(e) => setMeter(+e.target.value)}>
              {[2, 3, 4].map((n) => (
                <option key={n} value={n}>
                  {n}/4
                </option>
              ))}
            </select>
          </label>
          <button className={btn} onClick={() => run(false, false, true)}>
            Leggi manoscritto
          </button>
          <button className={btn} onClick={() => run(false, true)}>
            Trascrivi a mano
          </button>
        </div>
      )}
      {busy && (
        <div role="status">
          {busy}{' '}
          <button className={btn} onClick={() => controller.current?.abort()}>
            Annulla
          </button>
        </div>
      )}
      {part && result && (
        <div
          className={
            url ? 'grid gap-4 [grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr))]' : ''
          }
        >
          {url && (
            <div className="min-w-0">
              <a href={url} target="_blank" rel="noreferrer" className="text-brand underline">
                Apri originale
              </a>
              <button className={btn + ' ml-3'} onClick={() => setLarge(!large)}>
                {large ? 'Adatta pagina' : 'Ingrandisci'}
              </button>
              <div className="mt-2 max-h-[60vh] overflow-auto">
                <div style={{ width: large ? '200%' : '100%' }}>
                  {(pdf ? result.pages.map((data) => 'data:image/jpeg;base64,' + data) : [url]).map(
                    (src, i) => (
                      <img
                        key={i}
                        src={src}
                        alt={'Spartito originale · pagina ' + (i + 1)}
                        className="mb-2 w-full bg-white"
                      />
                    ),
                  )}
                </div>
              </div>
            </div>
          )}
          <div className="min-w-0 space-y-3" inert={!!busy}>
            <h3 className="font-bold">
              Verifica le note · {part.meter}/4{result.handwritten && ' · Bozza da manoscritto'}
            </h3>
            {manual && (
              <p>
                Trascrizione manuale · Inserisci le note all’altezza suonata. Usa “Duplica battuta” per i ritornelli.
              </p>
            )}
            {optical && !manual && (
              <p className="text-amber-300">
                Il riconoscimento può omettere note, alterazioni o intere battute. Per il basso proponiamo il
                suono un’ottava sotto lo scritto.
              </p>
            )}
            {result.warnings.length > 0 && (
              <div className="max-h-24 overflow-auto text-xs text-amber-300">
                {result.warnings.map((w, i) => (
                  <p key={i}>{w}</p>
                ))}
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2">
              {result.parts.length > 1 && (
                <select aria-label="Parte" value={index} onChange={(e) => choose(result, +e.target.value)}>
                  {result.parts.map((p, i) => (
                    <option value={i} key={i}>
                      {p.name}
                    </option>
                  ))}
                </select>
              )}
              <select
                aria-label="Accordatura"
                value={tuning}
                onChange={(e) => setTuning(e.target.value as keyof typeof tunings)}
              >
                {Object.entries(tunings).map(([k, [name]]) => (
                  <option key={k} value={k}>
                    {name}
                  </option>
                ))}
              </select>
              <label>
                Ottava{' '}
                <select value={octave} onChange={(e) => setOctave(+e.target.value)}>
                  {[-3, -2, -1, 0, 1, 2, 3].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
              <label>
                BPM{' '}
                <input
                  type="number"
                  disabled={!!recording}
                  min={30}
                  max={300}
                  value={part.bpm || ''}
                  className="w-16 rounded bg-zinc-800 p-2"
                  onChange={(e) => setPart({ ...part, bpm: +e.target.value })}
                />
              </label>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                className={btn}
                aria-label="Battuta precedente"
                disabled={!bar}
                onClick={() => setBar(bar - 1)}
              >
                ‹
              </button>
              <label>
                Battuta{' '}
                <select value={bar} onChange={(e) => setBar(+e.target.value)}>
                  {part.bars.map((_, i) => (
                    <option key={i} value={i}>
                      {i + 1}
                    </option>
                  ))}
                </select>{' '}
                / {part.bars.length}
              </label>
              <button
                className={btn}
                aria-label="Battuta successiva"
                disabled={bar === part.bars.length - 1}
                onClick={() => setBar(bar + 1)}
              >
                ›
              </button>
              <button className={btn} disabled={!past.length} onClick={() => restore(false)}>
                Annulla modifica
              </button>
              <button className={btn} disabled={!future.length} onClick={() => restore(true)}>
                Ripeti modifica
              </button>
              {manual && (
                <button
                  className={btn}
                  disabled={part.bars.length >= 1500}
                  onClick={() => {
                    const next = part.bars.length;
                    setResult({
                      ...result,
                      parts: [{ ...result.parts[0], bars: [...result.parts[0].bars, notes] }],
                    });
                    setPart({ ...part, bars: [...part.bars, notes] });
                    setBar(next);
                    setFuture([]);
                  }}
                >
                  Duplica battuta
                </button>
              )}
              <button className={btn} onClick={() => change(result.parts[index].bars[bar])}>
                Ripristina battuta
              </button>
            </div>
            <div className="max-h-72 space-y-1 overflow-auto">
              {notes.map((n, i) => {
                const patch = (p: Partial<Note>) =>
                  change(notes.map((x, j) => (i === j ? { ...x, ...p } : x)));
                return (
                  <div
                    key={i}
                    className={
                      'flex flex-wrap items-center gap-2 text-xs ' + (outside(n) ? 'text-red-300' : '')
                    }
                  >
                    {i + 1}
                    <select
                      aria-label={'Nota ' + (i + 1)}
                      value={n.pitch ?? ''}
                      onChange={(e) =>
                        patch({ pitch: e.target.value === '' ? null : +e.target.value, tied: false })
                      }
                    >
                      <option value="">Pausa</option>
                      {Array.from({ length: 128 }, (_, p) => (
                        <option key={p} value={p}>
                          {p + 12 * octave < 0 ? '—' : pitchName(p + 12 * octave)}
                        </option>
                      ))}
                    </select>
                    <select
                      aria-label={'Durata ' + (i + 1)}
                      value={n.ticks}
                      onChange={(e) => patch({ ticks: +e.target.value })}
                    >
                      {!lengths[n.ticks] && <option value={n.ticks}>{n.ticks}/48</option>}
                      {Object.entries(lengths)
                        .reverse()
                        .map(([t, l]) => (
                          <option value={t} key={t}>
                            {l}
                          </option>
                        ))}
                    </select>
                    <label>
                      <input
                        type="checkbox"
                        checked={n.tied}
                        disabled={n.pitch === null}
                        onChange={(e) => patch({ tied: e.target.checked })}
                      />{' '}
                      Lega alla precedente
                    </label>
                    <button
                      aria-label={'Elimina nota ' + (i + 1)}
                      className={btn}
                      onClick={() => change(notes.filter((_, j) => i !== j))}
                    >
                      <Trash2 size={14} />
                    </button>
                    <button
                      aria-label={'Inserisci dopo ' + (i + 1)}
                      className={btn}
                      onClick={() =>
                        change([...notes.slice(0, i + 1), { ...n, tied: false }, ...notes.slice(i + 1)])
                      }
                    >
                      <Plus size={14} />
                    </button>
                  </div>
                );
              })}
            </div>
            <button
              className={btn}
              onClick={() => change([{ pitch: null, ticks: 12, tied: false }, ...notes])}
            >
              + Nota o pausa iniziale
            </button>
            {problem && (
              <button
                className="block text-left text-amber-300 underline"
                onClick={() => setBar(problem.bar)}
              >
                Battuta {problem.bar + 1} · {problem.message}
              </button>
            )}
            <label className="block">
              <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />{' '}
              {score ? 'Ho verificato le correzioni' : 'Ho confrontato note, ottava e durate con l’originale'}
            </label>
            <button
              className={main}
              disabled={
                !confirmed ||
                !!busy ||
                !!problem ||
                !Number.isInteger(part.bpm) ||
                part.bpm < 30 ||
                part.bpm > 300
              }
              onClick={() => run(true)}
            >
              {score ? 'Salva copia corretta' : 'Crea e salva TAB'}
            </button>
          </div>
        </div>
      )}
      {error && (
        <p role="alert" className="text-red-300">
          {error}
        </p>
      )}
    </div>
  );
}

export function SequenceEditor({ score, ready }: { score: BassScore; ready: (id: string) => Promise<void> }) {
  const [notes, setNotes] = useState(score.notes);
  const [index, setIndex] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [tuning, setTuning] = useState<keyof typeof tunings>(
    score.tuning === 'eb' || score.tuning === 'drop_d' ? score.tuning : 'standard',
  );
  const note = notes[index];
  const [, low, high] = tunings[tuning];
  const invalid = notes.findIndex(
    (n, i) =>
      n.pitch < low ||
      n.pitch > high ||
      n.start < (notes[i - 1]?.end ?? 0) ||
      n.end <= n.start ||
      n.end > score.duration,
  );
  function patch(changes: Partial<typeof note>) {
    setNotes(notes.map((n, i) => (i === index ? { ...n, ...changes } : n)));
  }
  async function save() {
    setBusy(true);
    try {
      const result = await apiJson<{ score_id: string }>('/api/scores/import', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          parent_id: score.score_id,
          title: score.title.slice(0, 167) + ' · correzione',
          tuning,
          notes,
        }),
      });
      await ready(result.score_id);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Salvataggio fallito.');
    } finally {
      setBusy(false);
    }
  }
  return (
    <fieldset disabled={busy} className="flex flex-wrap items-center gap-3 text-sm">
      <p className="w-full">
        TAB senza griglia · correggi le altezze e i tempi in secondi. La registrazione resta invariata.
      </p>
      <select
        aria-label="Accordatura"
        value={tuning}
        onChange={(e) => setTuning(e.target.value as keyof typeof tunings)}
      >
        {Object.entries(tunings).map(([k, [name]]) => (
          <option key={k} value={k}>
            {name}
          </option>
        ))}
      </select>
      <label>
        Nota{' '}
        <select value={index} onChange={(e) => setIndex(+e.target.value)}>
          {notes.map((n, i) => (
            <option key={i} value={i}>
              {i + 1} · {pitchName(n.pitch)}
            </option>
          ))}
        </select>
      </label>
      <select aria-label="Altezza" value={note.pitch} onChange={(e) => patch({ pitch: +e.target.value })}>
        {Array.from({ length: 128 }, (_, p) => (
          <option key={p} value={p} disabled={p < low || p > high}>
            {pitchName(p)}
          </option>
        ))}
      </select>
      {(['start', 'end'] as const).map((field) => (
        <label key={field}>
          {field === 'start' ? 'Inizio' : 'Fine'}{' '}
          <input
            className="w-28 rounded bg-zinc-800 p-2"
            type="number"
            step="0.001"
            min="0"
            max={score.duration}
            value={note[field]}
            onChange={(e) => patch({ [field]: +e.target.value })}
          />
        </label>
      ))}
      <button className={btn} onClick={() => patch(score.notes[index])}>
        Ripristina nota
      </button>
      {invalid >= 0 && (
        <button className="text-amber-300 underline" onClick={() => setIndex(invalid)}>
          Verifica altezza e tempi della nota {invalid + 1}
        </button>
      )}
      <button className={main} disabled={invalid >= 0} onClick={save}>
        Salva copia corretta
      </button>
      {error && <p role="alert">{error}</p>}
    </fieldset>
  );
}
