import { Info } from './Info';
import React from 'react';
import {
  AlertTriangle,
  ArrowUpCircle,
  CheckCircle2,
  ExternalLink,
  Loader2,
  RefreshCw,
  WifiOff,
  X,
} from 'lucide-react';
import type { UpdateCheckInfo } from '../types';

interface UpdateModalProps {
  updateInfo: UpdateCheckInfo | null;
  checking: boolean;
  isBusy: boolean;
  errorMsg: string | null;
  onRecheck: () => void;
  onApplyUpdate: () => void;
  onClose: () => void;
}

export const UpdateModal: React.FC<UpdateModalProps> = ({
  updateInfo,
  checking,
  isBusy,
  errorMsg,
  onRecheck,
  onApplyUpdate,
  onClose,
}) => {
  const hasUpdate = Boolean(updateInfo?.update_available);
  const canAuto = Boolean(updateInfo?.can_auto_update);
  const formattedDate = updateInfo?.published_at
    ? new Date(updateInfo.published_at).toLocaleDateString('it-IT', {
        day: '2-digit',
        month: 'short',
        year: 'numeric',
      })
    : '';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[85vh] w-full max-w-lg flex-col overflow-hidden rounded-2xl border border-zinc-700/80 bg-[#171717] shadow-2xl">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div
              className={`flex h-9 w-9 items-center justify-center rounded-xl ${
                hasUpdate
                  ? 'bg-[#FFD300]/20 text-[#FFD300]'
                  : 'bg-emerald-500/15 text-emerald-400'
              }`}
            >
              {checking ? (
                <Loader2 className="h-5 w-5 animate-spin text-[#FFD300]" />
              ) : hasUpdate ? (
                <ArrowUpCircle className="h-5 w-5" />
              ) : updateInfo?.offline ? (
                <WifiOff className="h-5 w-5 text-zinc-400" />
              ) : (
                <CheckCircle2 className="h-5 w-5" />
              )}
            </div>
            <div>
              <h2 className="text-sm font-black text-white">
                {checking
                  ? 'Controllo aggiornamenti su GitHub...'
                  : hasUpdate
                  ? 'Nuovo aggiornamento disponibile'
                  : updateInfo?.offline
                  ? 'Modalità offline'
                  : 'GhePensAI Studio è aggiornato'} <Info topic="update" />
              </h2>
              {updateInfo && (
                <p className="font-mono text-[11px] text-zinc-400">
                  Versione locale:{' '}
                  <span className="text-zinc-200">{updateInfo.current_version}</span>
                  {hasUpdate && (
                    <>
                      {' '}
                      → <span className="font-bold text-[#FFD300]">{updateInfo.latest_version}</span>
                    </>
                  )}
                </p>
              )}
            </div>
          </div>

          <button
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            title="Chiudi"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 space-y-3 overflow-y-auto px-5 py-4 text-xs">
          {checking && (
            <div className="flex items-center justify-center gap-2 py-8 text-zinc-400">
              <Loader2 className="h-4 w-4 animate-spin text-[#FFD300]" />
              Verifica dell&apos;ultima release su GitHub in corso...
            </div>
          )}

          {!checking && updateInfo && hasUpdate && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#FFD300]/30 bg-[#FFD300]/10 px-3.5 py-2.5">
                <div className="min-w-0">
                  <p className="truncate text-xs font-black text-[#FFD300]">
                    {updateInfo.release_name || updateInfo.latest_version}
                  </p>
                  {formattedDate && (
                    <p className="text-[11px] text-zinc-300">
                      Pubblicata il {formattedDate}
                      {updateInfo.is_prerelease ? ' · Pre-release Beta' : ''}
                    </p>
                  )}
                </div>
                <a
                  href={updateInfo.release_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] font-bold text-zinc-200 hover:border-[#FFD300] hover:text-[#FFD300]"
                >
                  GitHub <ExternalLink className="h-3 w-3" />
                </a>
              </div>

              {updateInfo.release_notes && (
                <div>
                  <p className="mb-1.5 text-[11px] font-bold uppercase tracking-wide text-zinc-400">
                    Novità della release
                  </p>
                  <div className="max-h-56 overflow-y-auto rounded-xl border border-zinc-800 bg-[#111] p-3 font-sans text-xs leading-relaxed whitespace-pre-wrap text-zinc-200">
                    {updateInfo.release_notes}
                  </div>
                </div>
              )}

              {isBusy && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <span>
                    C&apos;è un&apos;elaborazione in corso. Attendi il completamento o annullala
                    prima di installare l&apos;aggiornamento.
                  </span>
                </div>
              )}

              {!canAuto && updateInfo.cannot_update_reason && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <span>{updateInfo.cannot_update_reason}</span>
                </div>
              )}

              {canAuto && !isBusy && (
                <p className="text-[11px] text-zinc-400">
                  L&apos;aggiornamento scaricherà il codice da GitHub senza toccare i tuoi modelli
                  AI, i progetti salvati o la tua installazione PyTorch (ROCm/CUDA), poi riavvierà
                  automaticamente il server locale.
                </p>
              )}
            </>
          )}

          {!checking && updateInfo && !hasUpdate && (
            <div className="rounded-xl border border-zinc-800 bg-[#121212] p-4 text-center">
              {updateInfo.offline ? (
                <>
                  <WifiOff className="mx-auto mb-2 h-7 w-7 text-zinc-500" />
                  <p className="font-bold text-zinc-200">Nessuna connessione a GitHub</p>
                  <p className="mt-1 text-[11px] text-zinc-400">
                    GhePensAI Studio funziona al 100% offline. Riprova quando hai una connessione
                    attiva per verificare nuove versioni.
                  </p>
                </>
              ) : !updateInfo.enabled ? (
                <>
                  <p className="font-bold text-zinc-200">Controllo aggiornamenti disabilitato</p>
                  <p className="mt-1 text-[11px] text-zinc-400">
                    {updateInfo.cannot_update_reason}
                  </p>
                </>
              ) : (
                <>
                  <CheckCircle2 className="mx-auto mb-2 h-7 w-7 text-emerald-400" />
                  <p className="font-bold text-white">
                    Stai già usando l&apos;ultima versione ({updateInfo.current_version})
                  </p>
                  <p className="mt-1 text-[11px] text-zinc-400">
                    Ultima release pubblicata su GitHub: {updateInfo.latest_version}
                  </p>
                </>
              )}
            </div>
          )}

          {errorMsg && (
            <div className="flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-950/40 p-3 text-red-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
              <span>{errorMsg}</span>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 border-t border-zinc-800 bg-[#131313] px-5 py-3">
          <button
            onClick={onRecheck}
            disabled={checking}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-bold text-zinc-300 hover:border-zinc-500 hover:text-white disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checking ? 'animate-spin' : ''}`} />
            Ricontrolla
          </button>

          <div className="flex items-center gap-2">
            <button
              onClick={onClose}
              className="rounded-lg border border-zinc-700 px-3.5 py-1.5 text-xs font-bold text-zinc-300 hover:bg-zinc-800 hover:text-white"
            >
              {hasUpdate ? 'Più tardi' : 'Chiudi'}
            </button>
            {hasUpdate && canAuto && (
              <button
                onClick={onApplyUpdate}
                disabled={isBusy || checking}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[#FFD300] px-4 py-1.5 text-xs font-black text-black shadow hover:bg-[#FFE344] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <ArrowUpCircle className="h-4 w-4" />
                Aggiorna e Riavvia ora
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
