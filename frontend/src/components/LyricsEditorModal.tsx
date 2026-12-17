import { Info } from './Info';
import React, { useState } from 'react';
import { Globe, Loader2, Sparkles, X } from 'lucide-react';

interface LyricsEditorModalProps {
  initialText: string;
  songTitle: string;
  onRealign: (text: string) => Promise<void>;
  onFetchLrclib: (query: string) => Promise<void>;
  onClose: () => void;
}

export const LyricsEditorModal: React.FC<LyricsEditorModalProps> = ({
  initialText,
  songTitle,
  onRealign,
  onFetchLrclib,
  onClose,
}) => {
  const [text, setText] = useState(initialText);
  const [query, setQuery] = useState(songTitle);
  const [busy, setBusy] = useState<'realign' | 'lrclib' | null>(null);
  const [err, setErr] = useState('');

  const handleApply = async () => {
    if (!text.trim()) return;
    setBusy('realign');
    setErr('');
    try {
      await onRealign(text);
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Errore ri-allineamento');
    } finally {
      setBusy(null);
    }
  };

  const handleLrclib = async () => {
    setBusy('lrclib');
    setErr('');
    try {
      await onFetchLrclib(query);
      onClose();
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Testo non trovato su LRCLIB');
    } finally {
      setBusy(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl border border-zinc-700 bg-[#1A1A1A] text-zinc-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
          <div>
            <h2 className="text-lg font-bold text-[#FFD300]">
              Correggi il testo <Info topic="lyrics" />
            </h2>
            <p className="text-xs text-zinc-400">
              Puoi incollare anche un testo LRC con i tempi. Il programma ricostruirà il foglio usando gli accordi rilevati. Le nuove correzioni agli accordi vengono conservate. Se il riferimento è ambiguo il foglio resta invariato.
            </p>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800">
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Opt-in LRCLIB Online Search */}
        <div className="flex flex-wrap items-center gap-2 border-b border-zinc-800 bg-[#141414] px-6 py-3">
          <Globe className="h-4 w-4 text-sky-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Artista Titolo (es. Red Hot Chili Peppers Californication)"
            className="flex-1 rounded-lg border border-zinc-700 bg-[#101010] px-3 py-1.5 text-xs text-white focus:border-sky-400 focus:outline-none"
          />
          <button
            disabled={busy !== null}
            onClick={handleLrclib}
            className="flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-bold text-sky-300 hover:bg-sky-500/25 disabled:opacity-50"
          >
            {busy === 'lrclib' ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Globe className="h-3.5 w-3.5" />}
            Importa Testo Cover (LRCLIB Online)
          </button>
        </div>

        {err && (
          <div className="bg-red-950/60 px-6 py-2 text-xs text-red-300">{err}</div>
        )}

        <div className="flex-1 p-5">
          <textarea
            value={text}
            onChange={(e) => setText(e.target.value)}
            rows={14}
            className="h-full w-full resize-none rounded-xl border border-zinc-700 bg-[#101010] p-4 font-sheet text-sm text-zinc-100 focus:border-[#FFD300] focus:outline-none"
            placeholder="Incolla qui il testo della canzone (una frase per riga o formato [mm:ss.xx] LRC)..."
          />
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-zinc-800 px-6 py-3.5">
          <button
            onClick={onClose}
            className="rounded-lg bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-200 hover:bg-zinc-700"
          >
            Annulla
          </button>
          <button
            disabled={busy !== null || !text.trim()}
            onClick={handleApply}
            className="flex items-center gap-1.5 rounded-lg bg-[#FFD300] px-5 py-2 text-xs font-bold text-black hover:bg-[#FFE344] disabled:opacity-50"
          >
            {busy === 'realign' ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Sparkles className="h-4 w-4" />
            )}
            Riallinea gli accordi
          </button>
        </div>
      </div>
    </div>
  );
};
