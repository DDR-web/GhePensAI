import { Storage } from './Storage';
import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  Scissors,
  PanelLeft,
  AudioLines,
  BookOpen,
  CircleHelp,
  Cpu,
  DownloadCloud,
  FileMusic,
  HardDrive,
  FolderOpen,
  ListMusic,
  Power,
  Settings,
  SlidersVertical,
  X,
} from 'lucide-react';
import type { StudioTab, SystemInfo, PerformanceTier, AsrEngine, NotationMode } from '../types';
import { tips } from './Info';

const colors = { accent: '#ffd300', base: '#101011', panel: '#19191b' };
const defaults = {
  ...colors,
  reduce: false,
  beatSnap: true,
  songLight: false,
  vocabMode: 'full' as 'full' | 'simplified',
  large: false,
  start: 'montage' as StudioTab,
  advanced: false,
  mixerTier: 'auto' as PerformanceTier | 'auto',
  scoreTier: 'auto' as PerformanceTier | 'auto',
  songTier: 'auto' as PerformanceTier | 'auto',
  neural: true,
  songNeural: true,
  snapMs: 140,
  asr: 'whisper' as AsrEngine,
  notation: 'en' as NotationMode,
  language: 'auto',
};
type Preferences = typeof defaults;
const key = 'ghepensai.preferences.v2';
export function analysisSettings(p: Preferences) {
  return p.advanced ? p : defaults;
}

export const StudioContext = createContext({
  prefs: defaults,
  update: (_patch: Partial<Preferences>) => {},
});
let initial = defaults;
let unavailable = false;

async function writePreferences(patch: Partial<Preferences>, initialize = false): Promise<Preferences> {
  const response = await fetch('/api/preferences' + (initialize ? '?initialize=true' : ''), {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
    keepalive: true,
  });
  if (!response.ok) throw new Error('Preferenze non salvate');
  return response.json();
}

function legacyPreferences() {
  try {
    const current = localStorage.getItem(key);
    const data = JSON.parse(current ?? localStorage.getItem('ghepensai.preferences.v1') ?? '{}');
    const saved = { ...defaults };
    for (const field of Object.keys(defaults) as (keyof Preferences)[]) {
      if (typeof data?.[field] === typeof defaults[field]) Object.assign(saved, { [field]: data[field] });
    }
    if ((!current && saved.start === 'mixer') || !modules.some((m) => m.id === saved.start))
      saved.start = defaults.start;
    for (const k of ['accent', 'base', 'panel'] as const) {
      if (!/^#[a-f0-9]{6}$/i.test(saved[k])) saved[k] = defaults[k];
    }
    saved.beatSnap = localStorage.getItem('montage.snap') !== 'off';
    return saved;
  } catch {
    return defaults;
  }
}

// Resolve the startup tab before mounting App, so no other workspace flashes or starts work.
export async function loadPreferences() {
  try {
    const response = await fetch('/api/preferences', { cache: 'no-store' });
    if (!response.ok) throw new Error();
    initial = (await response.json()) ?? (await writePreferences(legacyPreferences(), true));
  } catch {
    initial = legacyPreferences();
    unavailable = true;
  }
}

export function usePreferences() {
  const [prefs, setPrefs] = useState(initial);
  const [unsaved, setUnsaved] = useState(unavailable);
  const pending = useRef<Partial<Preferences>>({});
  const saving = useRef(false);
  async function flush() {
    if (saving.current) return;
    saving.current = true;
    try {
      while (Object.keys(pending.current).length) {
        const patch = pending.current;
        pending.current = {};
        try {
          const saved = await writePreferences(patch);
          setPrefs({ ...saved, ...pending.current });
          setUnsaved(false);
        } catch {
          pending.current = { ...patch, ...pending.current };
          setUnsaved(true);
          break;
        }
      }
    } finally {
      saving.current = false;
    }
  }
  function update(patch: Partial<Preferences>) {
    setPrefs((p) => ({ ...p, ...patch }));
    Object.assign(pending.current, patch);
    void flush();
  }
  useLayoutEffect(() => {
    const root = document.documentElement;
    root.style.setProperty('--accent', prefs.accent);
    for (const k of ['base', 'panel'] as const) {
      const color = prefs[k];
      const factor = Math.min(1, Math.sqrt(0.095 / brightness(color)));
      root.style.setProperty(
        '--' + k,
        factor === 1 ? color : 'color-mix(in srgb,' + color + ' ' + factor * 100 + '%,black)',
      );
    }
    root.style.setProperty(
      '--bright',
      brightness(prefs.accent) < 0.34 ? 'color-mix(in srgb,var(--accent),white 65%)' : 'var(--accent)',
    );
    root.style.setProperty('--ink', brightness(prefs.accent) > 0.18 ? '#090909' : '#fff');
    root.classList.toggle('reduce', prefs.reduce);
    root.style.fontSize = prefs.large ? '18px' : '16px';
  }, [prefs.accent, prefs.panel, prefs.base, prefs.reduce, prefs.large]);
  return { prefs, unsaved, update };
}
function brightness(hex: string) {
  const [r, g, b] = [1, 3, 5]
    .map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
    .map((n) => (n < 0.04045 ? n / 12.92 : ((n + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
export const modules = [
  {
    id: 'montage',
    label: 'Taglia & Monta',
    icon: Scissors,
    description: 'Scegli cosa tenere della prova, cambia tonalità e prepara il brano per il Mixer.',
  },
  {
    id: 'mixer',
    label: 'Mixer',
    icon: SlidersVertical,
    description: 'Separa il brano in 6 tracce e crea la tua base per esercitarti.',
  },
  {
    id: 'songbook',
    label: 'Canzoniere AI',
    icon: BookOpen,
    description: 'Trasforma una registrazione in testo e accordi sincronizzati.',
  },
  {
    id: 'scores',
    label: 'Spartiti & Tab',
    icon: FileMusic,
    description: 'Trascrivi il basso da audio o converti uno spartito in tablatura.',
  },
] as const;
type Actions = { models: () => void; setlist: () => void; power: () => void; version: () => void };
export function Navigation({
  active,
  select,
  sys,
  actions,
  available,
  unsaved,
}: {
  active: StudioTab;
  select: (id: StudioTab) => void;
  sys: SystemInfo | null;
  actions: Actions;
  available: boolean;
  unsaved: boolean;
}) {
  const [page, setPage] = useState<'settings' | 'help' | 'storage' | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const { prefs, update } = useContext(StudioContext);
  useEffect(() => {
    if (page) dialog.current?.showModal();
  }, [page]);
  const currentTier =
    active === 'montage'
      ? 'auto'
      : analysisSettings(prefs)[
          active === 'mixer' ? 'mixerTier' : active === 'songbook' ? 'songTier' : 'scoreTier'
        ];
  const tools = [
    [ListMusic, 'Scaletta PDF', actions.setlist],
    [HardDrive, 'Modelli AI', actions.models],
    [FolderOpen, 'Cache e progetti', () => setPage('storage')],
    [CircleHelp, 'Guida', () => setPage('help')],
    [Settings, 'Impostazioni', () => setPage('settings')],
  ] as const;
  const tool = ([Icon, label, action]: (typeof tools)[number]) => (
    <button key={label} aria-label={label} title={label} onClick={action}>
      <Icon />
      <span>{label}</span>
    </button>
  );
  return (
    <>
      <header className="rail">
        <div className="brand">
          <AudioLines />
          <span>
            GhePensAI <em>Studio</em>
          </span>
        </div>
        <nav aria-label="Moduli">
          <small>Studio</small>
          {modules.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              title={label}
              aria-current={active === id ? 'page' : undefined}
              onClick={() => {
                if (active === id) window.dispatchEvent(new CustomEvent('studio-library', { detail: id }));
                else select(id);
              }}
            >
              <Icon />
              <span>{label}</span>
              {id === 'scores' && <b>Beta</b>}
            </button>
          ))}
        </nav>
        <div className="tools">
          <small>Strumenti</small>
          {tools.slice(0, 3).map(tool)}
        </div>
        <div className="utilities">{tools.slice(3).map(tool)}</div>
        <div className="system">
          {sys && (
            <div title={sys.short_badge}>
              <Cpu size={16} />
              <span>{sys.short_badge}</span>
              <b>{currentTier === 'auto' ? sys.tier : currentTier}</b>
            </div>
          )}
          <button
            onClick={actions.version}
            aria-label="Controlla aggiornamenti"
            title="Controlla aggiornamenti"
          >
            <DownloadCloud />
            <span>{available ? 'Aggiorna Studio' : sys?.version || 'v0.8.01-beta'}</span>
          </button>
          <button
            aria-label="Spegni Studio"
            title="Arresta Studio e libera tutta la RAM e la VRAM usate dal programma"
            onClick={actions.power}
          >
            <Power />
          </button>
        </div>
      </header>
      {page && (
        <dialog
          className="preferences"
          ref={dialog}
          onClose={() => setPage(null)}
          onClick={(e) => {
            if (e.target === dialog.current) dialog.current.close();
          }}
        >
          <article>
            <header>
              <h2>{page === 'storage' ? 'Cache e progetti' : page === 'help' ? 'Guida a GhePensAI' : 'Impostazioni'}</h2>
              <button aria-label="Chiudi" onClick={() => dialog.current?.close()}>
                <X />
              </button>
            </header>
            {page === 'storage' ? <Storage /> : page === 'help' ? (
              <>
                <p>
                  {tips.studio[1]} {tips.studio[2]}
                </p>
                <h3>Moduli</h3>
                {modules.map((m) => (
                  <details key={m.id}>
                    <summary>{tips[m.id][0]}</summary>
                    <p>{tips[m.id].slice(1).join(' ')}</p>
                  </details>
                ))}
                <h3>Modelli e strumenti di analisi</h3>
                {(['separation', 'stems', 'asr', 'beat', 'chords', 'pitch', 'player'] as const).map((t) => (
                  <details key={t}>
                    <summary>{tips[t][0]}</summary>
                    <p>{tips[t][1]}</p>
                    <p>{tips[t][2]}</p>
                  </details>
                ))}
              </>
            ) : (
              <>
                <p role="status">
                  {unsaved
                    ? 'Salvataggio locale non disponibile. Controlla settings/preferences.json e i permessi della cartella.'
                    : 'Le modifiche si salvano in settings/preferences.json e valgono per tutti i browser di questa installazione.'}
                </p>
                <h3>Aspetto</h3>
                <div className="swatches">
                  {(
                    [
                      ['Studio', colors],
                      ['Laguna', { accent: '#59e2c6', base: '#091415', panel: '#112325' }],
                      ['Viola', { accent: '#bca5ff', base: '#120f1b', panel: '#211c30' }],
                    ] as const
                  ).map(([name, c]) => (
                    <button
                      key={name}
                      aria-pressed={Object.entries(c).every(([k, v]) => prefs[k as keyof Preferences] === v)}
                      onClick={() => update(c)}
                    >
                      <i style={{ background: c.accent }} />
                      {name}
                    </button>
                  ))}
                </div>
                <h3>Colori personalizzati</h3>
                {(
                  [
                    ['accent', 'Accento'],
                    ['base', 'Sfondo'],
                    ['panel', 'Pannelli'],
                  ] as const
                ).map(([k, label]) => (
                  <ColorField key={k} label={label} value={prefs[k]} change={(v) => update({ [k]: v })} />
                ))}
                {Math.max(brightness(prefs.base), brightness(prefs.panel)) > 0.095 && (
                  <p>Studio scurisce le superfici chiare per mantenere leggibile il testo.</p>
                )}
                <label>
                  Testo più grande
                  <input
                    type="checkbox"
                    checked={prefs.large}
                    onChange={(e) => update({ large: e.target.checked })}
                  />
                </label>
                <label>
                  Riduci animazioni
                  <input
                    type="checkbox"
                    checked={prefs.reduce}
                    onChange={(e) => update({ reduce: e.target.checked })}
                  />
                </label>
                <h3>Preferenze di lavoro</h3>
                {(
                  [
                    ['start', 'All’avvio', modules.map((m) => [m.id, m.label])],
                    ['language', 'Lingua del cantato', languages],
                    [
                      'notation',
                      'Accordi',
                      [
                        ['en', 'C D E'],
                        ['it', 'Do Re Mi'],
                      ],
                    ],
                  ] as const
                ).map(([k, label, options]) => (
                  <label key={k}>
                    {label}
                    <select value={prefs[k]} onChange={(e) => update({ [k]: e.target.value })}>
                      {options.map(([id, text]) => (
                        <option key={id} value={id}>
                          {text}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
                <label className="advanced-switch">
                  <strong>Impostazioni avanzate</strong>
                  <input
                    type="checkbox"
                    role="switch"
                    checked={prefs.advanced}
                    onChange={(e) => update({ advanced: e.target.checked })}
                  />
                </label>
                <p>
                  {prefs.advanced
                    ? 'Scegli i modelli per ogni modulo. Le modifiche valgono dalla prossima analisi.'
                    : 'Profilo automatico, Whisper e Beat This!. Le preferenze manuali restano salvate ma inattive.'}
                </p>
                {prefs.advanced && (
                  <section className="advanced-options">
                    {(
                      [
                        ['mixerTier', 'Mixer · 6 tracce'],
                        ['songTier', 'Canzoniere · voce'],
                        ['scoreTier', 'Spartiti · basso'],
                      ] as const
                    ).map(([k, label]) => (
                      <label key={k}>
                        {label}
                        <select value={prefs[k]} onChange={(e) => update({ [k]: e.target.value })}>
                          <option value="auto">Automatico</option>
                          <option value="studio">
                            {k === 'songTier' ? 'Mel-Band RoFormer' : 'BS-RoFormer SW'}
                          </option>
                          <option value="portable">{k === 'songTier' ? 'Kim Vocal 2' : 'HTDemucs 6s'}</option>
                        </select>
                      </label>
                    ))}
                    <label>
                      Trascrizione
                      <select
                        value={prefs.asr}
                        onChange={(e) => update({ asr: e.target.value as AsrEngine })}
                      >
                        <option value="whisper">Whisper large-v3-turbo</option>
                        <option value="qwen3">Qwen3-ASR · dal profilo</option>
                        <option value="qwen3-0.6b">Qwen3-ASR 0.6B</option>
                        <option value="qwen3-1.7b">Qwen3-ASR 1.7B</option>
                      </select>
                    </label>
                    <label>
                      Ritmo del Canzoniere
                      <select
                        value={prefs.songNeural ? 'beat' : 'librosa'}
                        onChange={(e) => update({ songNeural: e.target.value === 'beat' })}
                      >
                        <option value="beat">Beat This!</option>
                        <option value="librosa">librosa</option>
                      </select>
                    </label>
                    <label>
                      Ritmo del basso
                      <select
                        value={prefs.neural ? 'beat' : 'librosa'}
                        onChange={(e) => update({ neural: e.target.value === 'beat' })}
                      >
                        <option value="beat">Beat This!</option>
                        <option value="librosa">librosa</option>
                      </select>
                    </label>
                    <label>
                      Aggancio accordi · {prefs.snapMs} ms
                      <input
                        type="range"
                        min="50"
                        max="250"
                        step="10"
                        value={prefs.snapMs}
                        onChange={(e) => update({ snapMs: Number(e.target.value) })}
                      />
                    </label>
                    <p>
                      Whisper è predefinito per entrambi i profili. Qwen usa il suo allineatore. La riduzione
                      del riverbero segue il profilo del Mixer.
                    </p>
                  </section>
                )}
                {sys && (
                  <>
                    <h3>Questo computer</h3>
                    <p>
                      {sys.device_name || sys.short_badge} · {sys.physical_cores} core · {sys.logical_cores}{' '}
                      thread
                    </p>
                    <p>
                      Profilo automatico {sys.tier.toUpperCase()}
                      {sys.vram_gb > 0 ? ' · ' + sys.vram_gb.toFixed(1) + ' GB di memoria video' : ''}
                    </p>
                  </>
                )}
                <button className="reset" onClick={() => update(defaults)}>
                  Ripristina impostazioni iniziali
                </button>
              </>
            )}
          </article>
        </dialog>
      )}
    </>
  );
}
function ColorField({ value, label, change }: { value: string; label: string; change: (v: string) => void }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const valid = /^#[a-f\d]{6}$/i.test(draft);
  return (
    <div className="color-row">
      {label}
      <input
        type="text"
        aria-label={label + ' esadecimale'}
        maxLength={7}
        value={draft}
        aria-invalid={!valid}
        onBlur={() => setDraft(value)}
        onChange={(e) => {
          const v = e.target.value;
          setDraft(v);
          if (/^#[a-f\d]{6}$/i.test(v)) change(v);
        }}
      />
      <input aria-label={label} type="color" value={value} onChange={(e) => change(e.target.value)} />
    </div>
  );
}
export const LANGUAGES = [
  { code: 'auto', label: 'Rileva automaticamente' },
  { code: 'it', label: 'Italiano' },
  { code: 'it-lmo', label: 'Italiano / Milanese (Lombardo)' },
  { code: 'en', label: 'English' },
  { code: 'es', label: 'Español' },
  { code: 'fr', label: 'Français' },
  { code: 'de', label: 'Deutsch' },
  { code: 'pt', label: 'Português' },
  { code: 'ja', label: '日本語 (Japanese)' },
  { code: 'ko', label: '한국어 (Korean)' },
  { code: 'zh', label: '中文 (Chinese)' },
  { code: 'ru', label: 'Русский (Russian)' },
];

const languages = LANGUAGES.map((l) => [l.code, l.label]);

export function LibraryToggle({ title, busy, module }: { title: string; busy: boolean; module: StudioTab }) {
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [title]);
  useEffect(() => {
    const reveal = (event: Event) => {
      if ((event as CustomEvent).detail === module) setOpen(true);
    };
    window.addEventListener('studio-library', reveal);
    return () => window.removeEventListener('studio-library', reveal);
  }, [module]);
  return (
    <div className="library-bar">
      <button aria-expanded={open || busy} disabled={busy} onClick={() => setOpen(!open)}>
        <PanelLeft size={17} />
        {busy ? 'Elaborazione' : open ? 'Nascondi pannello' : 'File e progetti'}
      </button>
      <span>{title}</span>
    </div>
  );
}
