import { Info } from './Info';
import React, { useEffect, useState } from 'react';
import { CheckCircle2, Cpu, Download, HardDrive, Loader2, Trash2, X } from 'lucide-react';
import { api } from '../lib/api';
import { DownloadProgress } from './JobProgress';
import type { ModelItem, JobStatus } from '../types';

interface ModelManagerModalProps {
  open: boolean;
  onClose: () => void;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({ onClose, open }) => {
  const [models, setModels] = useState<ModelItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [transfer, setTransfer] = useState<JobStatus['download']>();
  const [statusMsg, setStatusMsg] = useState<string>('');

  const refresh = async () => {
    try {
      const res = await api.listModels();
      setModels(res.models);
      window.dispatchEvent(new Event("models-changed"));
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Errore verifica cache");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (open) refresh();
  }, [open]);

  const handleDownload = async (modelId: string) => {
    try {
      setDownloadingId(modelId);
      setTransfer(null);
      setStatusMsg('Avvio download in background...');
      const { job_id } = await api.downloadModel(modelId);

      const poll = async () => {
        const st = await api.getJobStatus(job_id).catch(err => {
          setDownloadingId(null);
          setStatusMsg(err.message);
          return null;
        });
        if (!st) return;
        setStatusMsg(st.message);
        setTransfer(st.download);
        if (st.status === 'completed') {
          setDownloadingId(null);
          await refresh();
        } else if (st.status === 'failed' || st.status === 'cancelled') {
          setDownloadingId(null);
          setStatusMsg(`Errore: ${st.error || st.message}`);
        } else {
          setTimeout(poll, 1200);
        }
      };
      setTimeout(poll, 800);
    } catch (err) {
      setDownloadingId(null);
      setStatusMsg(err instanceof Error ? err.message : 'Errore download');
    }
  };

  const handleDelete = async (modelId: string) => {
    if (!window.confirm('Rimuovere il modello dalla cache? Può essere condiviso tra più funzioni o applicazioni.')) return;
    await api.deleteModel(modelId);
    await refresh();
  };

  const totalDiskMb = models.reduce((acc, m) => acc + (m.disk_mb || 0), 0);

  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-manager-heading"
        className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl border border-zinc-700 bg-[#1A1A1A] text-zinc-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <HardDrive className="h-5 w-5 text-[#FFD300]" />
            <div>
              <h2 id="model-manager-heading" className="text-lg font-bold">Gestore Modelli AI Locali <Info topic="models" /></h2>
              <p className="text-xs text-zinc-400">
                Spazio occupato in cache: <strong className="text-zinc-200">{totalDiskMb.toFixed(0)} MB</strong> · I modelli già presenti sul computer funzionano anche senza Internet.
              </p>
            </div>
          </div>
          <button onClick={onClose} className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        {statusMsg && (
          <div className="border-b border-zinc-800 bg-[#141414] px-6 py-2 text-xs text-[#FFD300]">
            {statusMsg}
            {downloadingId && <div className="mt-2"><DownloadProgress transfer={transfer} /></div>}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-zinc-400">
              <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Verifica cache modelli...
            </div>
          ) : (
            <div className="space-y-3">
              <p className="px-1 text-xs text-zinc-400">Per trascrivere un basso isolato senza scaricare modelli, disattiva Beat This! nello Step 3. pYIN rileva le note e librosa stima il ritmo.</p>
              {models.map((m) => {
                const isBusy = downloadingId === m.id;
                return (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-[#141414] p-3.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-bold text-white">{m.display_name}</span>
                        <Info topic={m.id === 'beat_this' ? 'beat'
                          : m.id === 'dereverb_roformer' ? 'dry'
                          : m.id === 'qwen3_forced_aligner' ? 'alignment'
                          : m.id.includes('6stem') || m.id === 'htdemucs_6s' ? 'mixer'
                          : m.id.includes('2stem') ? 'stems'
                          : m.id.startsWith('btc') ? 'chords' : 'asr'} />
                        <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-bold uppercase text-zinc-300">
                          {m.tier === 'both' ? 'Studio + Portatile' : m.tier}
                        </span>
                        <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-[10px] font-bold uppercase text-amber-300">
                            {m.id === 'beat_this' ? 'Canzoniere · Spartiti' : m.id === 'dereverb_roformer' ? 'Mixer' : m.phase_tag === 'phase1' ? 'Canzoniere' : 'Mixer · Spartiti'}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-zinc-400">{m.role}</p>
                      <p className="mt-0.5 font-mono text-[10px] text-zinc-500">
                        {m.source} · ~{m.size_mb_approx} MB
                      </p>
                    </div>

                    <div className="flex items-center gap-2">
                      {m.downloaded ? (
                        <>
                          <span className="flex items-center gap-1 rounded-lg bg-emerald-950/60 px-2.5 py-1 text-xs font-semibold text-emerald-400">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Pronto ({m.disk_mb.toFixed(0)} MB)
                          </span>
                          <button
                            onClick={() => handleDelete(m.id)}
                            className="rounded-lg border border-red-500/30 bg-red-950/40 p-1.5 text-red-400 hover:bg-red-900/50"
                            title="Rimuovi dalla cache"
                          >
                            <Trash2 className="h-4 w-4" />
                          </button>
                        </>
                      ) : (
                        <button
                          disabled={downloadingId !== null}
                          onClick={() => handleDownload(m.id)}
                          className="flex items-center gap-1.5 rounded-lg bg-[#FFD300] px-3 py-1.5 text-xs font-bold text-black hover:bg-[#FFE344] disabled:opacity-50"
                        >
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Download className="h-3.5 w-3.5" />
                          )}
                          {isBusy ? 'Download...' : 'Scarica'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-zinc-800 px-6 py-3 text-xs text-zinc-400">
          <span className="flex items-center gap-1.5">
            <Cpu className="h-3.5 w-3.5 text-[#FFD300]" />
            I modelli vengono scaricati automaticamente anche alla prima analisi se mancanti.
          </span>
          <button
            onClick={onClose}
            className="rounded-lg bg-zinc-800 px-4 py-1.5 font-semibold text-white hover:bg-zinc-700"
          >
            Chiudi
          </button>
        </div>
      </div>
    </div>
  );
};
