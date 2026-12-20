import { Info } from './Info';
import { useState } from 'react';
import { Loader2, XCircle } from 'lucide-react';
import type { JobStatus } from '../types';

export function DownloadProgress({ transfer }: { transfer?: JobStatus['download'] }) {
  const count = transfer?.received ?? 0;
  const total = transfer?.total;
  const percent = total ? Math.min(100, Math.floor((100 * count) / total)) : undefined;
  const format = (value: number) =>
    value < 1048576 ? `${(value / 1024).toFixed(0)} KiB` : `${(value / 1048576).toFixed(1)} MiB`;
  const detail =
    transfer?.unit === 'files'
      ? `${count}${total ? ' / ' + total : ''} file`
      : `${format(count)}${total ? ' / ' + format(total) : ''}`;

  return (
    <div className="mb-2.5 space-y-1.5 text-xs">
      <div className="flex items-start justify-between gap-2 text-brand">
        <span className="min-w-0 break-all">
          {transfer ? `Download · ${transfer.name}` : 'Preparazione download…'}
        </span>
        {transfer && (
          <span className="shrink-0 font-mono">
            {detail}
            {percent !== undefined && ` · ${percent}%`}
          </span>
        )}
      </div>
      <div
        className="h-2 overflow-hidden rounded-full bg-zinc-800"
        role="progressbar"
        aria-label="Download modello"
        aria-valuenow={percent}
      >
        {percent === undefined ? (
          <div className="h-full w-full animate-pulse bg-brand/60" />
        ) : (
          <div
            className="h-full bg-brand origin-left transition-transform duration-500 ease-linear"
            style={{ transform: `scaleX(${Math.min(1, count / total!)})` }}
          />
        )}
      </div>
    </div>
  );
}

export function CancelJobButton({
  cancelRequested,
  onCancel,
  disabled,
}: {
  cancelRequested?: boolean;
  disabled?: boolean;
  onCancel: () => void;
}) {
  return (
    <button
      disabled={disabled || Boolean(cancelRequested)}
      onClick={onCancel}
      title="Clicca per annullare la generazione in corso"
      aria-label={cancelRequested ? 'Annullamento in corso' : 'Annulla generazione'}
      className={`group flex w-full items-center justify-center gap-2 rounded-xl border py-3 text-sm font-black shadow-lg transition ${
        cancelRequested
          ? 'cursor-wait border-red-500/40 bg-red-950/60 text-red-300'
          : 'cursor-pointer border-brand/50 bg-brand/15 text-brand hover:border-red-500 hover:bg-red-600 hover:text-white'
      }`}
    >
      {cancelRequested ? (
        <>
          <Loader2 className="h-4 w-4 animate-spin" /> ANNULLAMENTO IN CORSO...
        </>
      ) : (
        <>
          <span className="inline-flex items-center gap-2 group-hover:hidden">
            <Loader2 className="h-4 w-4 animate-spin" /> ELABORAZIONE IN CORSO...
          </span>
          <span className="hidden items-center gap-2 group-hover:inline-flex">
            <XCircle className="h-4 w-4" /> ANNULLA GENERAZIONE
          </span>
        </>
      )}
    </button>
  );
}

export function JobProgressCard({
  job,
  steps,
  onCancel,
}: {
  job: JobStatus;
  steps: { key: string; label: string }[];
  onCancel: () => void;
}) {
  const [showLogs, setShowLogs] = useState(false);
  const currentStepIndex = steps.findIndex((step) => step.key === job.phase);
  const isJobRunning = job.status === 'queued' || job.status === 'running';
  return (
    <div className="rounded-2xl border border-zinc-800 bg-surface p-3.5 text-xs">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span
          className={`font-bold ${
            job.status === 'failed'
              ? 'text-red-400'
              : job.status === 'completed'
                ? 'text-emerald-400'
                : job.status === 'cancelled'
                  ? 'text-zinc-400'
                  : 'text-brand'
          }`}
        >
          {job.message}
        </span>{' '}
        <Info topic="progress" />
        <div className="flex shrink-0 items-center gap-2">
          {isJobRunning && !job.cancel_requested && (
            <button
              onClick={onCancel}
              title="Annulla elaborazione"
              className="inline-flex items-center gap-1 rounded-md border border-red-500/40 bg-red-950/40 px-2 py-0.5 text-[10px] font-bold text-red-300 transition hover:border-red-500 hover:bg-red-600 hover:text-white"
            >
              <XCircle className="h-3 w-3" /> Annulla
            </button>
          )}
          <span className="font-mono text-[11px] text-zinc-400">{job.elapsed_sec.toFixed(0)}s</span>
        </div>
      </div>

      <div className="mb-2.5 h-2 overflow-hidden rounded-full bg-zinc-800">
        <div
          className={`h-full transition-all duration-300 ${
            job.status === 'failed'
              ? 'bg-red-500'
              : job.status === 'completed'
                ? 'bg-emerald-500'
                : job.status === 'cancelled'
                  ? 'bg-zinc-600'
                  : 'bg-brand'
          }`}
          style={{ width: `${Math.round(job.progress * 100)}%` }}
        />
      </div>

      {isJobRunning && (job.download || job.phase === 'download') && (
        <DownloadProgress transfer={job.download} />
      )}
      <div
        className="grid gap-1 text-center text-[9px] font-bold"
        style={{ gridTemplateColumns: `repeat(${steps.length}, minmax(0, 1fr))` }}
      >
        {steps.map((st, idx) => {
          const done = job.status === 'completed' || idx < currentStepIndex;
          const active = job.status === 'running' && idx === currentStepIndex;
          return (
            <div
              key={st.key}
              className={`rounded py-1 ${
                done
                  ? 'bg-emerald-950/70 text-emerald-400'
                  : active
                    ? 'bg-brand text-black'
                    : 'bg-zinc-900 text-zinc-500'
              }`}
            >
              {st.label}
            </div>
          );
        })}
      </div>

      <button
        onClick={() => setShowLogs((v) => !v)}
        className="mt-2 text-[11px] text-zinc-400 underline hover:text-white"
      >
        {showLogs ? 'Nascondi log tecnico' : 'Mostra log tecnico'}
      </button>
      {showLogs && (
        <pre className="mt-2 max-h-36 overflow-y-auto rounded-lg bg-black/70 p-2 font-mono text-[10px] text-zinc-300">
          {job.logs.join('\n')}
        </pre>
      )}
    </div>
  );
}
