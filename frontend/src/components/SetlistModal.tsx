import { Info } from './Info';
import React, { useState } from 'react';
import { ArrowDown, ArrowUp, BookOpen, Download, Loader2, X } from 'lucide-react';
import { api } from '../lib/api';
import type { NotationMode, ProjectSummary, VocabMode } from '../types';

interface SetlistModalProps {
  projects: ProjectSummary[];
  notation: NotationMode;
  vocabMode: VocabMode;
  onClose: () => void;
}

export const SetlistModal: React.FC<SetlistModalProps> = ({
  projects,
  notation,
  vocabMode,
  onClose,
}) => {
  const [selectedIds, setSelectedIds] = useState<string[]>(projects.map((p) => p.project_id));
  const [title, setTitle] = useState('Setlist Live');
  const [artist, setArtist] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  const byId = new Map(projects.map((p) => [p.project_id, p]));

  const toggle = (pid: string) => {
    setSelectedIds((prev) =>
      prev.includes(pid) ? prev.filter((id) => id !== pid) : [...prev, pid]
    );
  };

  const move = (idx: number, dir: -1 | 1) => {
    const next = idx + dir;
    if (next < 0 || next >= selectedIds.length) return;
    const copy = [...selectedIds];
    [copy[idx], copy[next]] = [copy[next], copy[idx]];
    setSelectedIds(copy);
  };

  const handleCompile = async () => {
    if (selectedIds.length === 0) return;
    setBusy(true);
    setError('');
    try {
      const blob = await api.compileSetlist({
        project_ids: selectedIds,
        title: title.trim() || 'Setlist',
        artist_name: artist.trim() || undefined,
        notation,
        vocab_mode: vocabMode,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${(title.trim() || 'setlist').replace(/\s+/g, '_')}.pdf`;
      a.click();
      URL.revokeObjectURL(url);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Errore compilazione Setlist');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex max-h-[85vh] w-full max-w-xl flex-col rounded-2xl border border-zinc-700 bg-[#1A1A1A] text-zinc-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
          <div className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-[#FFD300]" />
            <div>
              <h2 className="text-lg font-bold">Compilatore Setlist PDF <Info topic="setlist" /></h2>
              <p className="text-xs text-zinc-400">
                Unisce più canzonieri in un unico libro A4 con indice automatico (Notazione: {notation === 'it' ? 'Do-Re-Mi' : 'C-D-E'}).
              </p>
            </div>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 border-b border-zinc-800 p-5">
          <div>
            <label className="mb-1 block text-xs font-semibold text-zinc-400">Titolo Setlist</label>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full rounded-lg border border-zinc-700 bg-[#111] px-3 py-1.5 text-sm text-white focus:border-[#FFD300] focus:outline-none"
            />
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-zinc-400">Band / Artista (opz.)</label>
            <input
              value={artist}
              onChange={(e) => setArtist(e.target.value)}
              placeholder="Es. La Nostra Band"
              className="w-full rounded-lg border border-zinc-700 bg-[#111] px-3 py-1.5 text-sm text-white focus:border-[#FFD300] focus:outline-none"
            />
          </div>
        </div>

        {error && <div className="bg-red-950/60 px-6 py-2 text-xs text-red-300">{error}</div>}

        <div className="flex-1 overflow-y-auto p-5">
          {projects.length === 0 ? (
            <p className="py-8 text-center text-sm text-zinc-400">
              Analizza prima almeno un brano per poter creare una Setlist PDF.
            </p>
          ) : (
            <div className="space-y-2">
              {selectedIds.map((pid, idx) => {
                const p = byId.get(pid);
                if (!p) return null;
                return (
                  <div
                    key={pid}
                    className="flex items-center justify-between rounded-xl border border-[#FFD300]/30 bg-[#141414] px-3 py-2"
                  >
                    <label className="flex flex-1 cursor-pointer items-center gap-2.5">
                      <input
                        type="checkbox"
                        checked
                        onChange={() => toggle(pid)}
                        className="h-4 w-4 accent-[#FFD300]"
                      />
                      <span className="font-mono text-xs text-[#FFD300]">{String(idx + 1).padStart(2, '0')}.</span>
                      <span className="text-sm font-semibold text-white">{p.title}</span>
                      <span className="text-xs text-zinc-500">({p.estimated_key} · {Math.round(p.bpm)} BPM)</span>
                    </label>
                    <div className="flex items-center gap-1">
                      <button
                        onClick={() => move(idx, -1)}
                        disabled={idx === 0}
                        className="rounded p-1 text-zinc-400 hover:bg-zinc-800 disabled:opacity-30"
                      >
                        <ArrowUp className="h-3.5 w-3.5" />
                      </button>
                      <button
                        onClick={() => move(idx, 1)}
                        disabled={idx === selectedIds.length - 1}
                        className="rounded p-1 text-zinc-400 hover:bg-zinc-800 disabled:opacity-30"
                      >
                        <ArrowDown className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}

              {projects
                .filter((p) => !selectedIds.includes(p.project_id))
                .map((p) => (
                  <div
                    key={p.project_id}
                    className="flex items-center rounded-xl border border-zinc-800 bg-[#121212] px-3 py-2 opacity-60"
                  >
                    <label className="flex flex-1 cursor-pointer items-center gap-2.5">
                      <input
                        type="checkbox"
                        checked={false}
                        onChange={() => toggle(p.project_id)}
                        className="h-4 w-4 accent-[#FFD300]"
                      />
                      <span className="text-sm text-zinc-300">{p.title}</span>
                    </label>
                  </div>
                ))}
            </div>
          )}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-zinc-800 px-6 py-3.5">
          <button
            onClick={onClose}
            className="rounded-lg bg-zinc-800 px-4 py-2 text-xs font-semibold text-zinc-200 hover:bg-zinc-700"
          >
            Chiudi
          </button>
          <button
            disabled={busy || selectedIds.length === 0}
            onClick={handleCompile}
            className="flex items-center gap-1.5 rounded-lg bg-[#FFD300] px-5 py-2 text-xs font-bold text-black hover:bg-[#FFE344] disabled:opacity-50"
          >
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
            Genera Setlist PDF ({selectedIds.length})
          </button>
        </div>
      </div>
    </div>
  );
};
