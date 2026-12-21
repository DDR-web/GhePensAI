import { useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Download, Loader2 } from 'lucide-react';

const labels = {
  wav: 'WAV · PCM 16 bit',
  flac: 'FLAC · senza perdita',
  mp3: 'MP3',
  pdf: 'PDF',
  md: 'Markdown',
  cho: 'ChordPro',
  txt: 'TAB testuale',
  mid: 'MIDI',
  musicxml: 'MusicXML · MuseScore',
  gp5: 'Guitar Pro 5.1',
};
type Format = keyof typeof labels;
export type ExportTarget = {
  label: string;
  name: string;
  formats: readonly Format[];
  zip?: boolean;
  effects?: boolean;
  create: (format: Format, bitrate: number, raw: boolean) => Promise<Response | Blob>;
};
type Picker = { showSaveFilePicker?: (options: { suggestedName: string }) => Promise<FileSystemFileHandle> };
const clean = (s: string) =>
  s
    .replace(/[\\/:*?"<>|\u0000-\u001f]/g, '_')
    .trim()
    .replace(/[. ]+$/, '');
export function ExportButton({
  targets,
  disabled,
  done,
}: {
  targets: ExportTarget[];
  disabled?: boolean;
  done?: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [index, setIndex] = useState(0);
  const [format, setFormat] = useState<Format>(targets[0]?.formats[0] ?? 'wav');
  const [bitrate, setBitrate] = useState(320);
  const [raw, setRaw] = useState(false);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const picker = window as Window & Picker;
  const [choose, setChoose] = useState(!!picker.showSaveFilePicker);
  const target = targets[index] ?? targets[0];
  const ext = target?.zip ? 'zip' : format;
  function select(i: number, initial = false) {
    setIndex(i);
    setName(clean(targets[i].name) || 'GhePensAI');
    if (initial || !targets[i].formats.includes(format)) setFormat(targets[i].formats[0]);
    setError('');
  }
  async function save() {
    if (busy || !target || !clean(name)) return;
    const filename =
      clean(name).replace(/\.(wav|mp3|flac|zip|pdf|md|cho|mid|txt|musicxml|gp5)$/i, '') + '.' + ext;
    setBusy(true);
    setError('');
    try {
      const file =
        choose && picker.showSaveFilePicker
          ? await picker.showSaveFilePicker({ suggestedName: filename })
          : null;
      const data = await target.create(format, bitrate, raw);
      if (data instanceof Response && !data.ok) {
        const detail = await data.json().catch(() => ({}));
        throw new Error(
          typeof detail.detail === 'string'
            ? detail.detail
            : 'Esportazione non riuscita (HTTP ' + data.status + ').',
        );
      }
      if (file) {
        const stream = data instanceof Blob ? data.stream() : data.body;
        if (!stream) throw new Error('File vuoto.');
        await stream.pipeTo(await file.createWritable());
      } else {
        const a = document.createElement('a');
        const url = URL.createObjectURL(data instanceof Blob ? data : await data.blob());
        a.href = url;
        a.download = filename;
        document.body.append(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
      }
      dialog.current?.close();
      done?.();
    } catch (e) {
      if (!(e instanceof DOMException && e.name === 'AbortError'))
        setError(e instanceof Error ? e.message : 'Salvataggio non riuscito.');
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <button
        type="button"
        className="export-open"
        disabled={disabled || !targets.length}
        onClick={() => {
          select(0, true);
          dialog.current?.showModal();
        }}
      >
        <Download size={16} />
        Esporta
      </button>
      {target &&
        createPortal(
          <dialog
            ref={dialog}
            className="export-dialog"
            aria-label="Esporta"
            onCancel={(e) => {
              if (busy) e.preventDefault();
            }}
            onKeyDown={(e) => e.stopPropagation()}
            onClick={(e) => e.stopPropagation()}
          >
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void save();
              }}
            >
              <h2 className="text-xl font-bold">Esporta</h2>
              <fieldset disabled={busy} className="mt-4 grid min-w-0 gap-4">
                {targets.length > 1 && (
                  <label>
                    Contenuto
                    <select value={index} onChange={(e) => select(+e.target.value)}>
                      {targets.map((t, i) => (
                        <option value={i} key={i}>
                          {t.label}
                        </option>
                      ))}
                    </select>
                  </label>
                )}
                <div className="flex flex-wrap gap-3">
                  <label className="min-w-0 flex-1">
                    {target.zip ? 'Formato dei file nello ZIP' : 'Formato'}
                    <select value={format} onChange={(e) => setFormat(e.target.value as Format)}>
                      {target.formats.map((f) => (
                        <option key={f} value={f}>
                          {labels[f]}
                        </option>
                      ))}
                    </select>
                  </label>
                  {format === 'mp3' && (
                    <label>
                      Bitrate
                      <select value={bitrate} onChange={(e) => setBitrate(+e.target.value)}>
                        {[128, 192, 256, 320].map((n) => (
                          <option value={n} key={n}>
                            {n} kbps
                          </option>
                        ))}
                      </select>
                    </label>
                  )}
                </div>
                {target.effects && (
                  <label>
                    <input type="checkbox" checked={raw} onChange={(e) => setRaw(e.target.checked)} /> Tracce
                    originali senza effetti
                  </label>
                )}
                <label>
                  Nome file
                  <div className="flex items-center gap-2">
                    <input
                      aria-label="Nome file"
                      type="text"
                      maxLength={180}
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                    />
                    <span>.{ext}</span>
                  </div>
                </label>
                {picker.showSaveFilePicker ? (
                  <label>
                    Destinazione
                    <select
                      value={choose ? 'pick' : 'auto'}
                      onChange={(e) => setChoose(e.target.value === 'pick')}
                    >
                      <option value="pick">Scegli cartella al salvataggio</option>
                      <option value="auto">Download del browser</option>
                    </select>
                  </label>
                ) : (
                  <p className="text-xs text-zinc-400">
                    Il browser gestisce la destinazione. Per scegliere la cartella, attiva la richiesta del
                    percorso nelle impostazioni dei download.
                  </p>
                )}
                {error && (
                  <p role="alert" className="text-red-300">
                    {error}
                  </p>
                )}
                <div className="flex justify-end gap-3">
                  <button type="button" onClick={() => dialog.current?.close()}>
                    Annulla
                  </button>
                  <button className="export-open" type="submit" disabled={!clean(name)}>
                    {busy ? (
                      <>
                        <Loader2 size={16} className="animate-spin" />
                        Esportazione…
                      </>
                    ) : (
                      'Salva'
                    )}
                  </button>
                </div>
              </fieldset>
            </form>
          </dialog>,
          document.body,
        )}
    </>
  );
}
