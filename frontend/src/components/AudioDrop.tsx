import { memo, useEffect, useRef, useState } from 'react';
import { FolderOpen, Upload, FileWarning, X } from 'lucide-react';

const extensions = '.mp3,.wav,.flac,.m4a,.mp4,.ogg,.aac,.wma,.aiff';
const Signal = memo(function Signal() {
  return (
    <svg className="signal" viewBox="0 -22 400 284" preserveAspectRatio="none" aria-hidden>
      {Array.from({ length: 36 }, (_, i) => (
        <path
          key={i}
          stroke="currentColor"
          fill="none"
          strokeWidth=".95"
          opacity={0.22 + i * 0.015}
          d={`M -5 ${70 + i * 2.7} C 65 ${-100 + i * 9}, 90 ${360 - i * 8}, 157 ${110 + i * 0.9} S 244 ${75 + i * 5}, 290 ${125 - i * 0.5} S 360 120,400 120`}
        />
      ))}
    </svg>
  );
});
export function AudioDrop({
  file,
  change,
  disabled,
  progress,
}: {
  file?: File | null;
  change: (f: File | null) => void;
  disabled: boolean;
  progress: number | null;
}) {
  const [drag, setDrag] = useState(false);
  const [error, setError] = useState('');
  const [reading, setReading] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const box = useRef<HTMLDivElement>(null);
  const run = useRef(0);
  useEffect(
    () => () => {
      run.current++;
    },
    [],
  );
  useEffect(() => {
    const target = box.current;
    if (!target) return;
    const motion = matchMedia('(hover:hover) and (prefers-reduced-motion:no-preference)');
    let frame = 0,
      x = 0,
      y = 0;
    function paint() {
      frame = 0;
      target!.style.setProperty('--shift-x', x + 'px');
      target!.style.setProperty('--shift-y', y + 'px');
    }
    function follow(e: PointerEvent) {
      if (
        document.querySelector('dialog[open], [aria-modal=true]') ||
        !motion.matches ||
        document.documentElement.classList.contains('reduce') ||
        !target!.getClientRects().length
      )
        return;
      const rect = target!.getBoundingClientRect();
      x = Math.max(-1, Math.min(1, ((e.clientX - rect.left) / rect.width) * 2 - 1)) * 10;
      y = Math.max(-1, Math.min(1, ((e.clientY - rect.top) / rect.height) * 2 - 1)) * 17;
      if (!frame) frame = requestAnimationFrame(paint);
    }
    window.addEventListener('pointermove', follow, { passive: true });
    return () => {
      window.removeEventListener('pointermove', follow);
      cancelAnimationFrame(frame);
    };
  }, []);
  const percent = progress ?? reading;
  async function pick(files: FileList) {
    if (disabled || !files.length) return;
    const token = ++run.current;
    const f = files[0];
    change(null);
    setError('');
    setReading(null);
    try {
      if (files.length !== 1) throw Error('Scegli un solo file alla volta');
      if (!extensions.split(',').includes(f.name.slice(f.name.lastIndexOf('.')).toLowerCase()))
        throw Error('Formato non supportato');
      if (!f.size) throw Error('Il file è vuoto');
      if (f.type.startsWith('text/') || f.type.startsWith('image/')) throw Error('Formato non supportato');
      setReading(0);
      // Read in bounded chunks so a long rehearsal never has to fit in memory.
      const chunk = 4 * 1024 * 1024;
      for (let offset = 0; offset < f.size; offset += chunk) {
        await f.slice(offset, offset + chunk).arrayBuffer();
        if (token !== run.current) return;
        setReading(Math.min(100, Math.round(((offset + chunk) * 100) / f.size)));
      }
      await new Promise((resolve) => setTimeout(resolve, 480));
      if (token === run.current) change(f);
    } catch (e) {
      if (token !== run.current) return;
      setError(
        e instanceof Error && !(e instanceof DOMException) ? e.message : 'Impossibile leggere il file',
      );
      if (
        !matchMedia('(prefers-reduced-motion: reduce)').matches &&
        !document.documentElement.classList.contains('reduce')
      )
        box.current?.animate(
          [0, -7, 7, -5, 5, -2, 2, 0].map((x) => ({ transform: 'translateX(' + x + 'px)' })),
          { duration: 380 },
        );
    } finally {
      if (token === run.current) setReading(null);
    }
  }
  return (
    <div
      ref={box}
      className={
        'drop ' + (drag ? 'over' : error ? 'bad' : percent !== null ? 'loading' : file ? 'good' : '')
      }
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDrag(false);
        void pick(e.dataTransfer.files);
      }}
    >
      <input
        ref={input}
        type="file"
        hidden
        disabled={disabled}
        accept={extensions}
        onChange={(e) => {
          if (e.target.files) void pick(e.target.files);
          e.target.value = '';
        }}
      />
      <button
        className="drop-target"
        aria-busy={percent !== null}
        disabled={disabled}
        onClick={() => input.current?.click()}
        type="button"
      >
        <Signal />
        <Signal />
        <span className="drop-icon">
          {error ? (
            <FileWarning />
          ) : percent !== null || file ? (
            <svg
              width="44"
              height="44"
              viewBox="0 0 48 48"
              fill="none"
              stroke="currentColor"
              strokeWidth="3"
              strokeLinecap="round"
            >
              <circle cx="24" cy="24" r="20" opacity=".18" />
              <circle
                className="ring-fill"
                cx="24"
                cy="24"
                r="20"
                transform="rotate(-90 24 24)"
                pathLength="100"
                strokeDasharray="100"
                strokeDashoffset={100 - (percent ?? 100)}
              />
              {percent === null && <path className="tick" pathLength="1" d="M14 24l7 7 13-14" />}
            </svg>
          ) : (
            <Upload />
          )}
        </span>
        <strong aria-live="polite">
          {drag
            ? 'Rilascia qui il brano'
            : error ||
              (percent !== null
                ? (progress !== null ? 'Caricamento' : 'Lettura') + ' · ' + percent + '%'
                : file?.name || 'Trascina qui il tuo audio')}
        </strong>
        <span>
          {file
            ? (file.size / 1048576).toFixed(1) + ' MB · ' + (disabled ? 'In elaborazione' : 'File pronto')
            : 'MP3, WAV, FLAC, M4A, MP4, OGG, AAC, WMA, AIFF'}
        </span>
        <span className="browse">
          <FolderOpen size={16} />
          {file ? 'Cambia file' : 'Scegli file'}
        </span>
      </button>
      {(file || reading !== null) && !disabled && (
        <button
          className="clear"
          title="Rimuovi file"
          onClick={() => {
            run.current++;
            change(null);
            setReading(null);
          }}
        >
          <X size={18} />
        </button>
      )}
    </div>
  );
}
