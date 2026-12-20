import { Info } from './Info';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, Cpu, Download, HardDrive, Loader2, Trash2, X } from 'lucide-react';
import { api } from '../lib/api';
import { DownloadProgress } from './JobProgress';
import type { ModelItem, JobStatus } from '../types';

interface ModelManagerModalProps {
  advanced: boolean;
  open: boolean;
  onClose: () => void;
}

export const ModelManagerModal: React.FC<ModelManagerModalProps> = ({ onClose, open, advanced }) => {
  const [models, setModels] = useState<ModelItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [queue, setQueue] = useState<{ job_id: string; model_id: string }[]>([]);
  const [pending, setPending] = useState<string[]>([]);
  const [statusMsg, setStatusMsg] = useState('');
  const [errors, setErrors] = useState<Record<string, string>>({});
  const revision = useRef(0);
  const refresh = useCallback(async () => {
    const version = ++revision.current;
    try {
      const data = await api.listModels();
      if (version !== revision.current) return;
      setModels(data.models);
      if (data.downloads)
        setQueue(
          data.downloads.flatMap((j) => (j.model_id ? [{ model_id: j.model_id, job_id: j.job_id }] : [])),
        );
      setStatusMsg('');
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : 'Errore verifica cache');
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    if (open) void refresh();
  }, [open, refresh]);
  const finish = useCallback(
    (job: JobStatus) => {
      setQueue((q) => q.filter((x) => x.job_id !== job.job_id));
      if (job.model_id && job.status === 'failed')
        setErrors((prev) => ({ ...prev, [job.model_id!]: job.error || job.message }));
      window.dispatchEvent(new Event('models-changed'));
      void refresh();
    },
    [refresh],
  );
  const handleDownload = async (id: string) => {
    setPending((list) => [...list, id]);
    setErrors((prev) => ({ ...prev, [id]: '' }));
    try {
      const item = await api.downloadModel(id);
      revision.current++;
      setQueue((q) => (q.some((x) => x.job_id === item.job_id) ? q : [...q, item]));
    } catch (err) {
      setStatusMsg(String(err));
    } finally {
      setPending((list) => list.filter((x) => x !== id));
    }
  };
  const cancel = async (jobId: string) => {
    try {
      await api.cancelJob(jobId);
      await refresh();
    } catch (err) {
      setStatusMsg(String(err));
    }
  };
  const handleDelete = async (id: string) => {
    if (
      !window.confirm(
        'Rimuovere il modello dalla cache? Può essere condiviso tra più funzioni o applicazioni.',
      )
    )
      return;
    try {
      await api.deleteModel(id);
      await refresh();
      window.dispatchEvent(new Event('models-changed'));
    } catch (err) {
      setStatusMsg(String(err));
    }
  };

  const totalDiskMb = models.reduce((acc, m) => acc + (m.disk_mb || 0), 0);

  const current = queue[0];
  const monitor = current && (
    <Transfer
      key={current.job_id}
      id={current.job_id}
      label={models.find((m) => m.id === current.model_id)?.display_name || current.model_id}
      count={queue.length}
      finish={finish}
    />
  );
  if (!open) return <div hidden>{monitor}</div>;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 " onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-manager-heading"
        className="flex max-h-[85vh] w-full max-w-2xl flex-col rounded-2xl border border-zinc-700 bg-surface text-zinc-100 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <HardDrive className="h-5 w-5 text-brand" />
            <div>
              <h2 id="model-manager-heading" className="text-lg font-bold">
                Gestore Modelli AI Locali <Info topic="models" />
              </h2>
              <p className="text-xs text-zinc-400">
                Spazio occupato in cache:{' '}
                <strong className="text-zinc-200">{totalDiskMb.toFixed(0)} MB</strong> · I modelli già
                presenti sul computer funzionano anche senza Internet.
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {monitor}
        {statusMsg && (
          <div className="border-b border-zinc-800 bg-surface px-6 py-2 text-xs text-brand">
            {statusMsg}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-zinc-400">
              <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Verifica cache modelli...
            </div>
          ) : (
            <div className="space-y-3">
              <p className="px-1 text-xs text-zinc-400">
                I download proseguono in ordine anche se chiudi questa finestra. Premi la × per rimuovere un
                modello in attesa.
              </p>
              {models.map((m) => {
                const pos = queue.findIndex((j) => j.model_id === m.id);
                // Una coda già avviata resta annullabile anche se si esce dalla modalità avanzata.
                if (!advanced && m.id.startsWith('qwen3_') && pos < 0 && !pending.includes(m.id)) return null;
                const isBusy = pending.includes(m.id) || pos === 0;
                return (
                  <div
                    key={m.id}
                    className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-800 bg-surface p-3.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-bold text-white">{m.display_name}</span>
                        <Info
                          topic={
                            m.id === 'beat_this'
                              ? 'beat'
                              : m.id === 'dereverb_roformer'
                                ? 'dry'
                                : m.id === 'qwen3_forced_aligner'
                                  ? 'alignment'
                                  : m.id.includes('6stem') || m.id === 'htdemucs_6s'
                                    ? 'separation'
                                    : m.id.includes('2stem') || m.id.includes('kim')
                                      ? 'stems'
                                      : m.id.startsWith('btc')
                                        ? 'chords'
                                        : 'asr'
                          }
                        />
                        <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-[10px] font-bold uppercase text-zinc-300">
                          {m.tier === 'both' ? 'Studio + Portatile' : m.tier}
                        </span>
                        <span className="rounded-md bg-amber-500/15 px-2 py-0.5 text-[10px] font-bold uppercase text-amber-300">
                          {m.id === 'beat_this'
                            ? 'Canzoniere · Spartiti'
                            : m.id === 'dereverb_roformer'
                              ? 'Mixer'
                              : m.phase_tag === 'phase1'
                                ? 'Canzoniere'
                                : 'Mixer · Spartiti'}
                        </span>
                      </div>
                      <p className="mt-0.5 text-xs text-zinc-400">{m.role}</p>
                      {errors[m.id] && !m.downloaded && (
                        <p role="alert" className="text-xs text-red-300">
                          {errors[m.id]}
                        </p>
                      )}
                      <p className="mt-0.5 font-mono text-[10px] text-zinc-500">
                        {m.source} · ~{m.size_mb_approx} MB
                      </p>
                    </div>

                    <div className="flex items-center gap-2">
                      {pos > 0 ? (
                        <button
                          className="queued-model"
                          onClick={() => cancel(queue[pos].job_id)}
                          title="Rimuovi dalla coda"
                        >
                          In coda · {pos} <X size={14} />
                        </button>
                      ) : m.downloaded && !isBusy ? (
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
                          disabled={isBusy}
                          onClick={() => handleDownload(m.id)}
                          className="flex items-center gap-1.5 rounded-lg bg-brand px-3 py-1.5 text-xs font-bold text-black hover:bg-highlight disabled:opacity-50"
                        >
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Download className="h-3.5 w-3.5" />
                          )}
                          {isBusy ? 'In corso' : queue.length ? 'Accoda' : 'Scarica'}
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
            <Cpu className="h-3.5 w-3.5 text-brand" />I modelli vengono scaricati automaticamente anche alla
            prima analisi se mancanti.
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

// Solo questa sezione si aggiorna a ogni campione, senza ridisegnare l’inventario.
function Transfer({
  id,
  label,
  count,
  finish,
}: {
  id: string;
  label: string;
  count: number;
  finish: (job: JobStatus) => void;
}) {
  const [job, setJob] = useState<JobStatus>();
  const [retry, setRetry] = useState(false);
  useEffect(() => {
    let live = true,
      timer = 0;
    async function poll() {
      try {
        const next = await api.getJobStatus(id);
        if (!live) return;
        if (['completed', 'failed', 'cancelled'].includes(next.status)) {
          finish(next);
          return;
        }
        setRetry(false);
        setJob(next);
        timer = window.setTimeout(poll, 450);
      } catch {
        if (live) {
          setRetry(true);
          timer = window.setTimeout(poll, 1800);
        }
      }
    }
    void poll();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [id, finish]);
  return (
    <section className="transfer">
      <div className="flex items-center justify-between gap-2">
        <strong className="truncate">{retry ? 'Riconnessione…' : label}</strong>
        <span>{count - 1} in coda</span>
      </div>
      <DownloadProgress transfer={job?.download} />
    </section>
  );
}
