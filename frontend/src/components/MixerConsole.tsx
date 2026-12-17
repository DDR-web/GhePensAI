import { Info } from './Info';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Disc3,
  Download,
  Drum,
  FileAudio,
  FolderOpen,
  Guitar,
  Headphones,
  Loader2,
  Mic,
  Music2,
  Pause,
  Piano,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  VolumeX,
  XCircle,
  Wand2,
  Waves,
  Wind,
} from 'lucide-react';
import { DownloadProgress } from './JobProgress';
import { ModelNotice } from './ModelNotice';
import { api } from '../lib/api';
import { useMultiTrackMixer } from '../lib/useMultiTrackMixer';
import { usePlayerShortcuts } from '../lib/usePlayerShortcuts';
import type {
  JobStatus,
  MixerAudioFormat,
  MixerPreset,
  MixerSession,
  MixerSessionSummary,
  MixerState,
  PerformanceTier,
  ProjectSummary,
  ReverbType,
  StemChannelState,
  SystemInfo,
} from '../types';

interface ChannelMeta {
  key: 'vocals' | 'guitar' | 'bass' | 'drums' | 'piano' | 'other';
  name: string;
  icon: React.FC<{ className?: string }>;
  color: string;
  ring: string;
  barBg: string;
}

const CHANNELS: ChannelMeta[] = [
  { key: 'vocals', name: 'Voce', icon: Mic, color: 'text-amber-300', ring: 'border-amber-400/60', barBg: 'bg-amber-300' },
  { key: 'guitar', name: 'Chitarra', icon: Guitar, color: 'text-red-400', ring: 'border-red-400/60', barBg: 'bg-red-400' },
  { key: 'bass', name: 'Basso', icon: Volume2, color: 'text-sky-400', ring: 'border-sky-400/60', barBg: 'bg-sky-400' },
  { key: 'drums', name: 'Batteria', icon: Drum, color: 'text-emerald-400', ring: 'border-emerald-400/60', barBg: 'bg-emerald-400' },
  { key: 'piano', name: 'Tastiere', icon: Piano, color: 'text-purple-400', ring: 'border-purple-400/60', barBg: 'bg-purple-400' },
  { key: 'other', name: 'Altro', icon: Disc3, color: 'text-zinc-300', ring: 'border-zinc-400/60', barBg: 'bg-zinc-300' },
];

const MIN_DB = -36;
const MAX_DB = 12;

function defaultChannel(stemName: string): StemChannelState {
  return {
    stem_name: stemName,
    volume_db: 0,
    pan: 0,
    mute: false,
    solo: false,
    warmth: 0,
    punch: 0,
    space: 0,
    reverb_type: 'room',
    gate_threshold_db: -70,
    dereverb: false,
  };
}

function emptyMixerState(): MixerState {
  const channels: Record<string, StemChannelState> = {};
  for (const ch of CHANNELS) {
    channels[ch.key] = defaultChannel(ch.key);
  }
  return {
    preset: 'raw',
    target_lufs: -14.0,
    room_cleanup: false,
    master_gain_db: 0,
    channels,
  };
}

function formatTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '0:00';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, '0')}`;
}

function dbToPercent(db: number): number {
  const clamped = Math.max(MIN_DB, Math.min(MAX_DB, db));
  return ((clamped - MIN_DB) / (MAX_DB - MIN_DB)) * 100;
}

function percentToDb(pct: number): number {
  const clamped = Math.max(0, Math.min(100, pct));
  const raw = MIN_DB + (clamped / 100) * (MAX_DB - MIN_DB);
  return Math.round(raw * 2) / 2; // step 0.5 dB
}

/** Vertical Studio Fader matching the exact rounded gold pill look of the example graphic. */
const VerticalGoldFader: React.FC<{
  valueDb: number;
  disabled?: boolean;
  muted?: boolean;
  vuLevel?: number;
  onChange: (db: number) => void;
  onDoubleClick?: () => void;
}> = ({ valueDb, disabled, muted, vuLevel = 0, onChange, onDoubleClick }) => {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const updateFromClientY = useCallback(
    (clientY: number) => {
      if (!trackRef.current || disabled) return;
      const rect = trackRef.current.getBoundingClientRect();
      const pct = ((rect.bottom - clientY) / rect.height) * 100;
      onChange(percentToDb(pct));
    },
    [disabled, onChange]
  );

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled) return;
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientY(e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClientY(e.clientY);
  };

  const handlePointerUp = () => {
    draggingRef.current = false;
  };

  const fillPct = dbToPercent(valueDb);
  const zeroPct = dbToPercent(0);
  const vuPct = Math.min(100, Math.round(vuLevel * 100));

  return (
    <div className="my-2.5 flex items-center justify-center gap-2 select-none">
      {/* Mini VU peak bar */}
      <div className="relative h-28 w-1.5 overflow-hidden rounded-full bg-zinc-900">
        <div
          className="absolute right-0 bottom-0 left-0 rounded-full bg-gradient-to-t from-emerald-500 via-[#FFD300] to-red-500 transition-[height] duration-75"
          style={{ height: `${muted ? 0 : vuPct}%` }}
        />
      </div>

      {/* Main vertical gold fader */}
      <div
        ref={trackRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onDoubleClick={onDoubleClick}
        title="Trascina per regolare il volume (doppio click = 0 dB)"
        className={`relative h-28 w-3.5 cursor-ns-resize rounded-full bg-zinc-800/95 ring-1 ring-zinc-700/70 transition ${
          disabled ? 'cursor-not-allowed opacity-40' : 'hover:ring-[#FFD300]/60'
        }`}
      >
        {/* 0 dB unity mark */}
        <div
          className="pointer-events-none absolute -right-1.5 -left-1.5 h-px bg-zinc-500/60"
          style={{ bottom: `${zeroPct}%` }}
        />
        {/* Golden active fill */}
        <div
          className={`pointer-events-none absolute right-0 bottom-0 left-0 rounded-full transition-colors ${
            muted ? 'bg-zinc-600/60' : 'bg-[#FFD300]'
          }`}
          style={{ height: `${fillPct}%` }}
        />
        {/* Thumb cap */}
        <div
          className={`pointer-events-none absolute left-1/2 h-3.5 w-6 -translate-x-1/2 translate-y-1/2 rounded-md border shadow ${
            muted
              ? 'border-zinc-500 bg-zinc-700'
              : 'border-black/40 bg-zinc-100 shadow-black/50'
          }`}
          style={{ bottom: `${fillPct}%` }}
        />
      </div>
    </div>
  );
};

interface MixerConsoleProps {
  sysInfo: SystemInfo | null;
  songbookProjects: ProjectSummary[];
  externalSessionId?: string | null;
  externalJobId?: string | null;
  onSendBass: (id: string) => void;
  onJobStartedInSongbook: (jobId: string, projectId: string) => void;
}

export const MixerConsole: React.FC<MixerConsoleProps> = ({
  sysInfo,
  songbookProjects,
  externalSessionId,
  externalJobId,
  onSendBass,
  onJobStartedInSongbook,
}) => {
  const [sessions, setSessions] = useState<MixerSessionSummary[]>([]);
  const [presets, setPresets] = useState<MixerPreset[]>([]);
  const [activeSession, setActiveSession] = useState<MixerSession | null>(null);
  const [mixerState, setMixerState] = useState<MixerState>(emptyMixerState);
  const [selectedStem, setSelectedStem] = useState<ChannelMeta['key']>('vocals');
  const [bypassCompare, setBypassCompare] = useState(false);

  // Upload & Job state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [customTitle, setCustomTitle] = useState('');
  const [tierOverride, setTierOverride] = useState<'auto' | PerformanceTier>('auto');
  const [autoDereverb, setAutoDereverb] = useState(false);
  const [initialPreset, setInitialPreset] = useState('rehearsal_fix');
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [showLogs, setShowLogs] = useState(false);

  // Export & Master Preview & Songbook Handoff state
  const [rawStems, setRawStems] = useState(false);
  const [exportFormat, setExportFormat] = useState<MixerAudioFormat>('mp3');
  const [minusOneStem, setMinusOneStem] = useState<ChannelMeta['key']>('vocals');
  const [exportingMode, setExportingMode] = useState<string | null>(null);
  const [sendingToSongbook, setSendingToSongbook] = useState(false);
  const [masterPreviewMeta, setMasterPreviewMeta] = useState<{
    preview_url: string;
    sessionId: string;
    state: MixerState;
    integrated_lufs: number | null;
    peak_dbfs: number;
  } | null>(null);
  const [renderingMaster, setRenderingMaster] = useState(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const masterAudioRef = useRef<HTMLAudioElement | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const lastMasterVolRef = useRef<number>(0.92);
  const [shortcutHud, setShortcutHud] = useState<string | null>(null);
  const hudTimerRef = useRef<number | null>(null);

  const flashHud = useCallback((text: string) => {
    setShortcutHud(text);
    if (hudTimerRef.current) window.clearTimeout(hudTimerRef.current);
    hudTimerRef.current = window.setTimeout(() => setShortcutHud(null), 1100);
  }, []);

  // Real-time 6-track WebAudio Engine
  const player = useMultiTrackMixer(activeSession, mixerState, bypassCompare);

  const handleMixerVolumeChange = useCallback(
    (v: number) => {
      const clamped = Math.round(Math.max(0, Math.min(1, v)) * 100) / 100;
      if (clamped > 0.001) lastMasterVolRef.current = clamped;
      player.setMasterVolume(clamped);
    },
    [player]
  );

  const handleMixerVolumeBy = useCallback(
    (delta: number) => {
      player.setMasterVolume((prev) => {
        const next = Math.round(Math.max(0, Math.min(1, prev + delta)) * 100) / 100;
        if (next > 0.001) lastMasterVolRef.current = next;
        flashHud(next <= 0.001 ? '🔇 Muto' : `🔊 ${Math.round(next * 100)}%`);
        return next;
      });
    },
    [player, flashHud]
  );

  const handleMixerToggleMute = useCallback(() => {
    player.setMasterVolume((prev) => {
      if (prev <= 0.001) {
        const restored = lastMasterVolRef.current > 0.001 ? lastMasterVolRef.current : 0.85;
        flashHud(`🔊 ${Math.round(restored * 100)}%`);
        return restored;
      }
      lastMasterVolRef.current = prev;
      flashHud('🔇 Muto');
      return 0;
    });
  }, [player, flashHud]);

  const handleMixerTogglePlay = useCallback(() => {
    flashHud(player.isPlaying ? '⏸ Pausa' : '▶ Play');
    player.togglePlay();
  }, [player, flashHud]);

  const handleMixerSeekBy = useCallback(
    (deltaSec: number) => {
      player.seekBy(deltaSec);
      flashHud(deltaSec > 0 ? `⏩ +${deltaSec}s` : `⏪ ${deltaSec}s`);
    },
    [player, flashHud]
  );

  usePlayerShortcuts({
    enabled: Boolean(activeSession),
    isReady: player.isReady,
    onTogglePlay: handleMixerTogglePlay,
    onToggleMute: handleMixerToggleMute,
    onSeekBy: handleMixerSeekBy,
    onVolumeBy: handleMixerVolumeBy,
  });

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    window.setTimeout(() => setToastMsg((prev) => (prev === msg ? null : prev)), 3500);
  }, []);

  const refreshSessions = useCallback(async () => {
    try {
      const res = await api.listMixerSessions();
      setSessions(res.sessions);
      return res.sessions;
    } catch {
      return [];
    }
  }, []);

  useEffect(() => {
    (async () => {
      try {
        const [pRes, sRes] = await Promise.all([api.listMixerPresets(), api.listMixerSessions()]);
        setPresets(pRes.presets);
        setSessions(sRes.sessions);
        if (!externalSessionId && sRes.sessions.length > 0) {
          const full = await api.getMixerSession(sRes.sessions[0].session_id);
          setActiveSession(full);
          setMixerState(full.mixer_state);
        }
      } catch {
        // ignore startup error
      }
    })();
  }, [externalSessionId]);

  // Se arriviamo dal Canzoniere con un job o session_id esterno
  useEffect(() => {
    if (externalJobId) {
      setActiveJob({
        job_id: externalJobId,
        kind: 'mixer_separate',
        status: 'queued',
        phase: 'init',
        progress: 0.05,
        message: 'Preparazione 6-stem nel Sala Prove Mixer...',
        elapsed_sec: 0,
        logs: [],
        session_id: externalSessionId || null,
      });
    } else if (externalSessionId) {
      api
        .getMixerSession(externalSessionId)
        .then((full) => {
          setActiveSession(full);
          setMixerState(full.mixer_state);
        })
        .catch(() => {});
    }
  }, [externalJobId, externalSessionId]);

  // Polling job (separazione 6-stem o AI De-Reverb)
  useEffect(() => {
    if (
      !activeJob ||
      activeJob.status === 'completed' ||
      activeJob.status === 'failed' ||
      activeJob.status === 'cancelled'
    )
      return;
    const timer = window.setInterval(async () => {
      try {
        const st = await api.getJobStatus(activeJob.job_id);
        setActiveJob(st);
        if (st.status === 'completed') {
          window.dispatchEvent(new Event('models-changed'));
          window.clearInterval(timer);
          await refreshSessions();
          if (st.session_id) {
            const full = await api.getMixerSession(st.session_id);
            setActiveSession(full);
            setMixerState(full.mixer_state);
            setMasterPreviewMeta(null);
            showToast(
              st.kind === 'mixer_dereverb'
                ? 'Rimbombo sala prove asciugato con successo!'
                : '6 tracce separate e pronte nel Mini-Mixer!'
            );
          }
        } else if (st.status === 'failed' || st.status === 'cancelled') {
          window.clearInterval(timer);
          if (st.status === 'cancelled') {
            showToast('Elaborazione annullata.');
          }
        }
      } catch {
        // retry next tick
      }
    }, 900);
    return () => window.clearInterval(timer);
  }, [activeJob, refreshSessions, showToast]);

  const handleCancelMixerJob = async () => {
    if (!activeJob) return;
    try {
      const updated = await api.cancelJob(activeJob.job_id);
      setActiveJob(updated);
    } catch {
      // ignore if already finished
    }
  };

  // Persistenza debounced su backend ad ogni modifica di fader/knob
  const persistStateDebounced = useCallback(
    (nextState: MixerState) => {
      if (!activeSession) return;
      if (saveTimerRef.current) window.clearTimeout(saveTimerRef.current);
      const sid = activeSession.session_id;
      saveTimerRef.current = window.setTimeout(() => {
        api.saveMixerState(sid, nextState).catch(() => {});
      }, 350);
    },
    [activeSession]
  );

  const updateMixerState = useCallback(
    (updater: (prev: MixerState) => MixerState) => {
      setMixerState((prev) => {
        const next = updater(prev);
        persistStateDebounced(next);
        return next;
      });
    },
    [persistStateDebounced]
  );

  const updateChannel = useCallback(
    (stemKey: string, patch: Partial<StemChannelState>) => {
      updateMixerState((prev) => {
        const cur = prev.channels[stemKey] || defaultChannel(stemKey);
        return {
          ...prev,
          preset: 'custom',
          channels: {
            ...prev.channels,
            [stemKey]: { ...cur, ...patch },
          },
        };
      });
    },
    [updateMixerState]
  );

  const handleApplyPreset = (preset: MixerPreset) => {
    const mergedChannels: Record<string, StemChannelState> = {};
    for (const ch of CHANNELS) {
      const pCh = preset.state.channels[ch.key] || defaultChannel(ch.key);
      const curCh = mixerState.channels[ch.key];
      const hasDry = Boolean(activeSession?.dereverbed_stems?.[ch.key]);
      // Preserva lo stato AI De-Reverb già attivo sull'audio dell'utente al cambio preset
      const keepDry = hasDry ? (curCh ? curCh.dereverb || pCh.dereverb : pCh.dereverb) : false;
      mergedChannels[ch.key] = {
        ...defaultChannel(ch.key),
        ...pCh,
        dereverb: keepDry,
      };
    }
    const next: MixerState = {
      ...preset.state,
      channels: mergedChannels,
    };
    setMixerState(next);
    persistStateDebounced(next);
    showToast(`Preset applicato: ${preset.name}`);
  };

  const handleFilePicked = (file: File | null) => {
    setSelectedFile(file);
    if (file) {
      setCustomTitle(file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' '));
    }
  };

  const handleStartSeparation = async () => {
    if (!selectedFile) return;
    player.pause();
    try {
      const res = await api.separateMixerAudio({
        file: selectedFile,
        title: customTitle.trim() || undefined,
        tier: tierOverride === 'auto' ? undefined : tierOverride,
        autoDereverb,
        preset: initialPreset,
      });
      setActiveJob({
        job_id: res.job_id,
        kind: 'mixer_separate',
        status: 'queued',
        phase: 'init',
        progress: 0.04,
        message: 'Avvio separazione 6-stem AI...',
        elapsed_sec: 0,
        logs: [],
        session_id: res.session_id,
      });
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore avvio separazione');
    }
  };

  const handleOpenSession = async (sessionId: string) => {
    player.pause();
    setMasterPreviewMeta(null);
    try {
      const full = await api.getMixerSession(sessionId);
      setActiveSession(full);
      setMixerState(full.mixer_state);
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore caricamento sessione mixer');
    }
  };

  const handleDeleteSession = async (sessionId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!confirm('Eliminare questa sessione del Mini-Mixer?')) return;
    await api.deleteMixerSession(sessionId);
    const updated = await refreshSessions();
    if (activeSession?.session_id === sessionId) {
      player.pause();
      if (updated.length > 0) {
        await handleOpenSession(updated[0].session_id);
      } else {
        setActiveSession(null);
        setMixerState(emptyMixerState());
      }
    }
  };

  const handleTriggerDereverb = async () => {
    if (!activeSession) return;
    player.pause();
    try {
      const res = await api.triggerMixerDereverb(activeSession.session_id, undefined, tierOverride);
      setActiveJob({
        job_id: res.job_id,
        kind: 'mixer_dereverb',
        status: 'queued',
        phase: 'dereverb',
        progress: 0.05,
        message: 'Avvio AI De-Reverb sala prove...',
        elapsed_sec: 0,
        logs: [],
        session_id: activeSession.session_id,
      });
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore avvio De-Reverb');
    }
  };

  const handleRenderMasterPreview = async () => {
    if (!activeSession) return;
    player.pause();
    setRenderingMaster(true);
    try {
      const meta = await api.renderMixerPreview(activeSession.session_id, mixerState);
      setMasterPreviewMeta({
        sessionId: activeSession.session_id,
        state: mixerState,
        preview_url: `${meta.preview_url}?t=${Date.now()}`,
        integrated_lufs: meta.integrated_lufs,
        peak_dbfs: meta.peak_dbfs,
      });
      showToast(`Master Pedalboard pronto (${meta.integrated_lufs ?? "—"} LUFS · peak ${meta.peak_dbfs} dBFS)`);
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore rendering master preview');
    } finally {
      setRenderingMaster(false);
    }
  };

  const handleExport = async (
    mode: 'mix' | 'minus_one' | 'stems_zip' | 'single_stem',
    targetStem?: string
  ) => {
    if (!activeSession) return;
    const lockKey = mode === 'single_stem' ? `single_${targetStem}` : mode;
    setExportingMode(lockKey);
    try {
      const blob = await api.exportMixerAudio(activeSession.session_id, {
        mode,
        audio_format: exportFormat,
        exclude_stem: mode === 'minus_one' ? minusOneStem : undefined,
        target_stem: mode === 'single_stem' ? targetStem : undefined,
        apply_dsp: mode === 'single_stem' || mode === 'stems_zip' ? !rawStems : true,
        mixer_state: mixerState,
      });
      const safeTitle = activeSession.title.replace(/[^a-zA-Z0-9_-]+/g, '_') || 'mix';
      const filename =
        mode === 'stems_zip'
          ? `${safeTitle}_stems.zip`
          : mode === 'minus_one'
          ? `${safeTitle}_senza_${minusOneStem}.${exportFormat}`
          : mode === 'single_stem' && targetStem
          ? `${safeTitle}_${targetStem}.${exportFormat}`
          : `${safeTitle}_mix.${exportFormat}`;
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast(`Esportato: ${filename}`);
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore esportazione audio');
    } finally {
      setExportingMode(null);
    }
  };

  const handleSendToSongbook = async () => {
    if (!activeSession) return;
    player.pause();
    setSendingToSongbook(true);
    try {
      const res = await api.sendMixerToSongbook(activeSession.session_id, {
        title: activeSession.title,
        mixer_state: mixerState,
      });
      onJobStartedInSongbook(res.job_id, res.project_id);
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore invio al Canzoniere AI');
    } finally {
      setSendingToSongbook(false);
    }
  };

  const handleImportFromSongbook = async (projectId: string) => {
    if (!projectId) return;
    player.pause();
    try {
      const res = await api.openProjectInMixer(projectId, autoDereverb, tierOverride);
      setActiveJob({
        job_id: res.job_id,
        kind: 'mixer_separate',
        status: 'queued',
        phase: 'init',
        progress: 0.05,
        message: 'Importazione brano dal Canzoniere nel Mixer 6-Stem...',
        elapsed_sec: 0,
        logs: [],
        session_id: res.session_id,
      });
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore importazione dal Canzoniere');
    }
  };

  const isJobRunning = Boolean(activeJob && (activeJob.status === 'queued' || activeJob.status === 'running'));
  const selectedChannelMeta = useMemo(
    () => CHANNELS.find((c) => c.key === selectedStem) || CHANNELS[0],
    [selectedStem]
  );
  const selectedChannelState =
    mixerState.channels[selectedStem] || defaultChannel(selectedStem);
  const availableStemsSet = useMemo(
    () => new Set(activeSession ? Object.keys(activeSession.stems) : CHANNELS.map((c) => c.key)),
    [activeSession]
  );
  const hasAnyDereverb = Boolean(
    activeSession && Object.keys(activeSession.dereverbed_stems || {}).length > 0
  );
  const allDereverbOn = useMemo(() => {
    if (!activeSession) return false;
    const keys = Object.keys(activeSession.dereverbed_stems || {});
    if (keys.length === 0) return false;
    return keys.every((k) => Boolean(mixerState.channels[k]?.dereverb));
  }, [activeSession, mixerState.channels]);

  const avgDereverbPct = useMemo(() => {
    const stats = activeSession?.dereverb_stats || {};
    const vals = Object.values(stats).filter((v) => Number.isFinite(v));
    if (vals.length === 0) return null;
    return Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10;
  }, [activeSession?.dereverb_stats]);

  const handleToggleAllDereverb = (enabled: boolean) => {
    if (!activeSession) return;
    const dryKeys = Object.keys(activeSession.dereverbed_stems || {});
    if (dryKeys.length === 0) return;
    updateMixerState((prev) => {
      const nextCh = { ...prev.channels };
      for (const k of dryKeys) {
        const cur = nextCh[k] || defaultChannel(k);
        nextCh[k] = { ...cur, dereverb: enabled };
      }
      return { ...prev, channels: nextCh };
    });
  };
  const anySoloActive = useMemo(
    () => Object.values(mixerState.channels).some((c) => c.solo && !c.mute),
    [mixerState.channels]
  );

  return (
    <div className="flex h-full min-h-0 overflow-hidden bg-[#121212] text-zinc-100">
      {/* LEFT SIDEBAR: Upload Audio + 6-Stem Options + Live Progress + Saved Mixer Sessions */}
      <aside className="flex w-80 shrink-0 flex-col border-r border-zinc-800 bg-[#171717] lg:w-96">
        <div className="flex-1 space-y-4 overflow-y-auto p-4">
          {/* 1. Drag & Drop Upload */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              handleFilePicked(e.dataTransfer.files?.[0] || null);
            }}
            className={`rounded-2xl border-2 border-dashed p-4 text-center transition ${
              isDragging
                ? 'border-[#FFD300] bg-[#FFD300]/10'
                : selectedFile
                ? 'border-emerald-500/60 bg-emerald-950/20'
                : 'border-zinc-700 bg-[#121212] hover:border-[#FFD300]/60'
            }`}
          >
            <FileAudio className="mx-auto mb-2 h-7 w-7 text-[#FFD300]" />
            {selectedFile ? (
              <div>
                <p className="truncate text-xs font-bold text-emerald-400">
                  ✓ {selectedFile.name}
                </p>
                <p className="text-[11px] text-zinc-400">
                  {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB
                </p>
              </div>
            ) : (
              <p className="text-xs font-semibold text-zinc-300">
                Carica una registrazione da sala prove o brano
                <span className="mt-0.5 block text-[11px] font-normal text-zinc-500">
                  MP3 · WAV · FLAC · M4A · OGG
                </span>
              </p>
            )}

            <label className="mt-3 inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-zinc-800 px-3 py-1.5 text-xs font-bold text-white hover:bg-zinc-700">
              <Upload className="h-3.5 w-3.5" /> Sfoglia File
              <input
                type="file"
                accept=".mp3,.wav,.flac,.m4a,.ogg,.aac,.mp4"
                className="hidden"
                onChange={(e) => handleFilePicked(e.target.files?.[0] || null)}
              />
            </label>
          </div>

          {/* 2. Quick 6-Stem Options */}
          <div className="space-y-3 rounded-2xl border border-zinc-800 bg-[#131313] p-3.5 text-xs">
            <div>
              <label className="mb-1 block font-semibold text-zinc-400">Titolo Sessione</label>
              <input
                value={customTitle}
                onChange={(e) => setCustomTitle(e.target.value)}
                placeholder="Es. Prova Sala Martedì..."
                className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2.5 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block font-semibold text-zinc-400">Preset Iniziale <Info topic="preset" /></label>
                <select
                  value={initialPreset}
                  onChange={(e) => setInitialPreset(e.target.value)}
                  className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                >
                  <option value="rehearsal_fix">Salva Sala Prove</option>
                  <option value="clean_demo">Demo Pulita</option>
                  <option value="vocal_focus">Focus Voce</option>
                  <option value="live_punch">Live Rock</option>
                  <option value="acoustic_warm">Caldo Acustico</option>
                  <option value="raw">Originale (Flat)</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block font-semibold text-zinc-400">Motore AI <Info topic="tier" /></label>
                <select
                  value={tierOverride}
                  onChange={(e) => setTierOverride(e.target.value as 'auto' | PerformanceTier)}
                  className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                >
                  <option value="auto">
                    Auto ({sysInfo?.tier === 'studio' ? 'BS-RoFormer 6s' : 'HTDemucs 6s'})
                  </option>
                  <option value="studio">STUDIO · BS-RoFormer SW</option>
                  <option value="portable">PORTABLE · HTDemucs 6s</option>
                </select>
              </div>
            </div>

            <div className="flex items-center"><label className="flex flex-1 cursor-pointer items-center gap-2 rounded-lg border border-zinc-800 bg-[#181818] px-2.5 py-2 text-[11px] text-zinc-300 hover:border-zinc-700">
              <input
                type="checkbox"
                checked={autoDereverb}
                onChange={(e) => setAutoDereverb(e.target.checked)}
                className="accent-[#FFD300]"
              />
              <span>Asciuga rimbombo ({(tierOverride === 'auto' ? sysInfo?.tier : tierOverride) === 'studio' ? 'AI De-Reverb' : 'DSP'})</span>
            </label> <Info topic="dry" /></div>

            <ModelNotice operation="mixer" tier={tierOverride} dereverb={autoDereverb} />
            {isJobRunning ? (
              <button
                disabled={Boolean(activeJob?.cancel_requested)}
                onClick={handleCancelMixerJob}
                title="Clicca per annullare la separazione in corso"
                className={`group flex w-full items-center justify-center gap-2 rounded-xl border py-3 text-sm font-black shadow-lg transition ${
                  activeJob?.cancel_requested
                    ? 'cursor-wait border-red-500/40 bg-red-950/60 text-red-300'
                    : 'cursor-pointer border-[#FFD300]/50 bg-[#FFD300]/15 text-[#FFD300] hover:border-red-500 hover:bg-red-600 hover:text-white'
                }`}
              >
                {activeJob?.cancel_requested ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" /> ANNULLAMENTO IN CORSO...
                  </>
                ) : (
                  <>
                    <span className="inline-flex items-center gap-2 group-hover:hidden">
                      <Loader2 className="h-4 w-4 animate-spin" /> SEPARAZIONE IN CORSO...
                    </span>
                    <span className="hidden items-center gap-2 group-hover:inline-flex">
                      <XCircle className="h-4 w-4" /> ANNULLA SEPARAZIONE
                    </span>
                  </>
                )}
              </button>
            ) : (
              <button
                disabled={!selectedFile}
                onClick={handleStartSeparation}
                className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#FFD300] py-3 text-sm font-black text-black shadow-lg transition hover:bg-[#FFE344] disabled:cursor-not-allowed disabled:opacity-45"
              >
                <Sliders className="h-4 w-4" /> SEPARA 6 TRACCE
              </button>
            )}

            {songbookProjects.length > 0 && (
              <div className="border-t border-zinc-800 pt-2.5">
                <label className="mb-1 block text-[11px] font-semibold text-zinc-400">
                  Oppure apri un brano già nel Canzoniere:
                </label>
                <select
                  defaultValue=""
                  disabled={isJobRunning}
                  onChange={(e) => {
                    if (e.target.value) {
                      handleImportFromSongbook(e.target.value);
                      e.target.value = '';
                    }
                  }}
                  className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2.5 py-1.5 text-xs text-zinc-200 focus:border-[#FFD300] focus:outline-none"
                >
                  <option value="">Seleziona dal Canzoniere...</option>
                  {songbookProjects.map((p) => (
                    <option key={p.project_id} value={p.project_id}>
                      {p.title}
                    </option>
                  ))}
                </select>
              </div>
            )}
          </div>

          {/* 3. Live Progress Card */}
          {activeJob && (
            <div className="rounded-2xl border border-zinc-800 bg-[#131313] p-3.5 text-xs">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span
                  className={`font-bold ${
                    activeJob.status === 'failed'
                      ? 'text-red-400'
                      : activeJob.status === 'completed'
                      ? 'text-emerald-400'
                      : activeJob.status === 'cancelled'
                      ? 'text-zinc-400'
                      : 'text-[#FFD300]'
                  }`}
                >
                  {activeJob.message}
                </span> <Info topic="progress" />
                <div className="flex shrink-0 items-center gap-2">
                  {isJobRunning && !activeJob.cancel_requested && (
                    <button
                      onClick={handleCancelMixerJob}
                      title="Annulla elaborazione"
                      className="inline-flex items-center gap-1 rounded-md border border-red-500/40 bg-red-950/40 px-2 py-0.5 text-[10px] font-bold text-red-300 transition hover:border-red-500 hover:bg-red-600 hover:text-white"
                    >
                      <XCircle className="h-3 w-3" /> Annulla
                    </button>
                  )}
                  <span className="font-mono text-[11px] text-zinc-400">
                    {activeJob.elapsed_sec.toFixed(0)}s
                  </span>
                </div>
              </div>
              <div className="mb-2 h-2 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className={`h-full transition-all duration-300 ${
                    activeJob.status === 'failed'
                      ? 'bg-red-500'
                      : activeJob.status === 'completed'
                      ? 'bg-emerald-500'
                      : activeJob.status === 'cancelled'
                      ? 'bg-zinc-600'
                      : 'bg-[#FFD300]'
                  }`}
                  style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                />
              </div>
              {activeJob.download && <DownloadProgress transfer={activeJob.download} />}
              <button
                onClick={() => setShowLogs((v) => !v)}
                className="text-[11px] text-zinc-400 underline hover:text-white"
              >
                {showLogs ? 'Nascondi log tecnico' : 'Mostra log tecnico'}
              </button>
              {showLogs && (
                <pre className="mt-2 max-h-36 overflow-y-auto rounded-lg bg-black/70 p-2 font-mono text-[10px] text-zinc-300">
                  {activeJob.logs.join('\n')}
                </pre>
              )}
            </div>
          )}

          {/* 4. Saved Mixer Sessions */}
          <div>
            <div className="mb-2 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-zinc-400">
              <span className="flex items-center gap-1.5">
                <FolderOpen className="h-3.5 w-3.5 text-[#FFD300]" /> Sessioni Mixer ({sessions.length})
              </span>
            </div>
            {sessions.length === 0 ? (
              <p className="rounded-xl border border-zinc-800 bg-[#131313] p-4 text-center text-xs text-zinc-500">
                Nessuna traccia ancora separata. Carica un audio qui sopra per iniziare!
              </p>
            ) : (
              <div className="space-y-1.5">
                {sessions.map((s) => {
                  const selected = activeSession?.session_id === s.session_id;
                  return (
                    <div
                      key={s.session_id}
                      onClick={() => handleOpenSession(s.session_id)}
                      className={`group flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2.5 transition ${
                        selected
                          ? 'border-[#FFD300] bg-[#FFD300]/10'
                          : 'border-zinc-800 bg-[#131313] hover:border-zinc-600'
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-xs font-bold text-white">{s.title}</p>
                        <p className="text-[10px] text-zinc-400">
                          {s.stems_count} stem · {formatTime(s.duration_seconds)}
                          {s.has_dereverb ? ' · Dry AI' : ''}
                        </p>
                      </div>
                      <button
                        onClick={(e) => handleDeleteSession(s.session_id, e)}
                        className="rounded p-1 text-zinc-500 opacity-0 hover:bg-red-950/60 hover:text-red-400 group-hover:opacity-100"
                        title="Elimina sessione mixer"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* MAIN STUDIO CONSOLE AREA — Preserves the exact loved MixerRoadmapPreview aesthetic */}
      <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <div className="flex-1 overflow-y-auto p-6 lg:p-8">
          <div className="mx-auto w-full max-w-5xl rounded-2xl border border-zinc-800 bg-[#1A1A1A] p-6 shadow-2xl lg:p-7">
            {/* Console Header */}
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-[#FFD300]/40 bg-[#FFD300]/10 px-3 py-1 text-xs font-bold text-[#FFD300]">
                  <Sliders className="h-3.5 w-3.5" /> STEP 1 — SALA PROVE MINI-MIXER (ZERO-DAW) <Info topic="mixer" />
                </div>
                <h2 className="text-2xl font-black tracking-tight text-white">
                  {activeSession
                    ? activeSession.title
                    : 'Separatore 6-Stem & Mini-Mixer da Sala Prove'}
                </h2>
                <p className="mt-1 max-w-2xl text-xs text-zinc-400">
                  {activeSession ? (
                    <>
                      Motore: <strong className="text-zinc-200">{activeSession.separation_engine}</strong>{' '}
                      · {Object.keys(activeSession.stems).length} tracce isolate ·{' '}
                      {formatTime(activeSession.duration_seconds)}
                      {hasAnyDereverb && (
                        <span className="ml-2 rounded bg-emerald-950/80 px-1.5 py-0.5 text-[10px] font-bold text-emerald-400">
                          ✓ AI De-Reverb Attivo
                        </span>
                      )}
                    </>
                  ) : (
                    <>
                      Carica a sinistra la tua registrazione: ripulisci il rimbombo, regola i volumi dei 6
                      strumenti senza aprire FL Studio e invia il mix pulito al{' '}
                      <strong className="text-zinc-200">Canzoniere AI</strong>.
                    </>
                  )}
                </p>
              </div>

              {/* Primary Handoff CTA: Step 1 Mixer -> Step 2 Canzoniere AI */}
              {activeSession && (
                <div className="flex flex-wrap items-center gap-2">
                  <Info topic="handoff" />
                  {activeSession.stems.bass && (
                    <button disabled={isJobRunning}
                      onClick={() => { player.pause(); onSendBass(activeSession.session_id); }}
                      className="flex items-center gap-2 rounded-xl border border-[#FFD300]/50 px-4 py-2.5 text-xs font-bold text-[#FFD300] hover:bg-[#FFD300]/10 disabled:opacity-50">
                      <Guitar size={16}/> Trascrivi basso <ArrowRight size={15}/>
                    </button>
                  )}
                  <button
                    onClick={handleSendToSongbook}
                    disabled={sendingToSongbook || isJobRunning}
                    className="flex items-center gap-2 rounded-xl bg-[#FFD300] px-4 py-2.5 text-xs font-black text-black shadow-lg transition hover:bg-[#FFE344] disabled:opacity-50"
                    title="Renderizza il mix pulito e genera subito il Canzoniere con accordi e testo"
                  >
                    {sendingToSongbook ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" /> Invio al Canzoniere...
                      </>
                    ) : (
                      <>
                        <Music2 className="h-4 w-4" /> Invia Mix al Canzoniere AI
                        <ArrowRight className="h-4 w-4" />
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>

            {/* Preset Bar */}
            {presets.length > 0 && (
              <div className="mt-5 flex flex-wrap items-center gap-1.5">
                <span className="mr-1 text-[11px] font-bold uppercase tracking-wider text-zinc-500">
                  Preset:
                </span>
                {presets.map((pr) => {
                  const isActive = mixerState.preset === pr.id;
                  return (
                    <button
                      key={pr.id}
                      disabled={!activeSession}
                      onClick={() => handleApplyPreset(pr)}
                      title={pr.description}
                      className={`rounded-lg border px-2.5 py-1 text-[11px] font-bold transition disabled:opacity-40 ${
                        isActive
                          ? 'border-[#FFD300] bg-[#FFD300] text-black'
                          : 'border-zinc-800 bg-[#131313] text-zinc-300 hover:border-zinc-600 hover:text-white'
                      }`}
                    >
                      {pr.name}
                    </button>
                  );
                })}
                {activeSession && (
                  <button
                    onClick={() => {
                      const rawP = presets.find((p) => p.id === 'raw');
                      if (rawP) handleApplyPreset(rawP);
                    }}
                    className="ml-auto flex items-center gap-1 rounded-lg border border-zinc-800 bg-[#131313] px-2.5 py-1 text-[11px] font-semibold text-zinc-400 hover:border-zinc-600 hover:text-white"
                    title="Ripristina tutti i canali a 0 dB"
                  >
                    <RotateCcw className="h-3 w-3" /> Reset
                  </button>
                )}
              </div>
            )}

            {/* Toast Notification */}
            {toastMsg && (
              <div className="mt-3 rounded-xl border border-emerald-500/40 bg-emerald-950/40 px-3.5 py-2 text-xs font-bold text-emerald-300">
                ✓ {toastMsg}
              </div>
            )}

            {/* WebAudio stem decode progress banner */}
            {activeSession && player.loadingStems && (
              <div className="mt-4 flex items-center gap-3 rounded-xl border border-[#FFD300]/30 bg-[#FFD300]/10 px-4 py-2.5 text-xs text-[#FFD300]">
                <Loader2 className="h-4 w-4 animate-spin shrink-0" />
                <span className="font-bold">
                  Caricamento tracce nel mixer real-time ({player.loadProgress}%)...
                </span>
              </div>
            )}
            {player.loadError && (
              <div className="mt-4 rounded-xl border border-red-500/40 bg-red-950/40 px-4 py-2.5 text-xs text-red-300">
                {player.loadError}
              </div>
            )}

            {/* 6 VERTICAL CHANNEL STRIPS (exact visual language from the loved preview!) */}
            <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-6">
              {CHANNELS.map((meta) => {
                const Icon = meta.icon;
                const present = availableStemsSet.has(meta.key);
                const ch = mixerState.channels[meta.key] || defaultChannel(meta.key);
                const isSelected = selectedStem === meta.key;
                const isEffectivelyMuted =
                  !present || ch.mute || (anySoloActive && !ch.solo);
                const hasMacroActive = ch.warmth > 0 || ch.punch > 0 || ch.space > 0;
                const hasGateActive = (ch.gate_threshold_db ?? -70) > -69;
                const isGateOpen = player.gateOpen[meta.key] ?? true;
                const hasDry = Boolean(activeSession?.dereverbed_stems?.[meta.key]);
                const isDownloadingThis = exportingMode === `single_${meta.key}`;

                return (
                  <div
                    key={meta.key}
                    onClick={() => setSelectedStem(meta.key)}
                    className={`relative flex cursor-pointer flex-col items-center rounded-xl border p-3.5 transition ${
                      !activeSession
                        ? 'border-zinc-800 bg-[#131313] opacity-80'
                        : !present
                        ? 'border-zinc-800/60 bg-[#111111] opacity-40'
                        : isSelected
                        ? `${meta.ring} bg-[#161616] ring-1 ring-[#FFD300]/50 shadow-lg`
                        : 'border-zinc-800 bg-[#131313] hover:border-zinc-700'
                    }`}
                  >
                    {/* Scarica singolo strumento */}
                    {activeSession && present && (
                      <button
                        disabled={exportingMode !== null}
                        onClick={(e) => {
                          e.stopPropagation();
                          handleExport('single_stem', meta.key);
                        }}
                        title={`Scarica solo ${meta.name} (${exportFormat.toUpperCase()})`}
                        className="absolute top-2 right-2 rounded-md border border-zinc-800 bg-zinc-900/90 p-1 text-zinc-400 transition hover:border-[#FFD300] hover:text-[#FFD300] disabled:opacity-40"
                      >
                        {isDownloadingThis ? (
                          <Loader2 className="h-3 w-3 animate-spin text-[#FFD300]" />
                        ) : (
                          <Download className="h-3 w-3" />
                        )}
                      </button>
                    )}

                    <Icon className={`mb-1.5 h-6 w-6 ${meta.color}`} />
                    <span className="text-xs font-bold text-white">{meta.name}</span>
                    <span className="mt-0.5 font-mono text-[10px] font-bold text-[#FFD300]">
                      {ch.mute
                        ? 'MUTO'
                        : `${ch.volume_db > 0 ? '+' : ''}${ch.volume_db.toFixed(1)} dB`}
                    </span>

                    <VerticalGoldFader
                      valueDb={ch.volume_db}
                      disabled={!activeSession || !present}
                      muted={isEffectivelyMuted}
                      vuLevel={player.levels[meta.key] || 0}
                      onChange={(db) => updateChannel(meta.key, { volume_db: db })}
                      onDoubleClick={() => updateChannel(meta.key, { volume_db: 0 })}
                    />

                    {/* Pan L · C · R */}
                    <div className="mb-2.5 w-full px-0.5">
                      <div className="mb-0.5 flex justify-between font-mono text-[9px] text-zinc-500">
                        <span>L</span>
                        <span className="text-zinc-300">
                          {Math.abs(ch.pan) < 0.05
                            ? 'C'
                            : ch.pan < 0
                            ? `L${Math.round(-ch.pan * 100)}`
                            : `R${Math.round(ch.pan * 100)}`}
                        </span>
                        <span>R</span>
                      </div>
                      <input
                        type="range"
                        min={-1}
                        max={1}
                        step={0.05}
                        disabled={!activeSession || !present}
                        value={ch.pan}
                        onClick={(e) => e.stopPropagation()}
                        onDoubleClick={() => updateChannel(meta.key, { pan: 0 })}
                        onChange={(e) =>
                          updateChannel(meta.key, { pan: Number(e.target.value) })
                        }
                        className="h-1 w-full cursor-pointer accent-[#FFD300] disabled:opacity-40"
                      />
                    </div>

                    {/* M / S Buttons */}
                    <div className="flex w-full justify-center gap-1.5 text-[10px] font-black">
                      <button
                        disabled={!activeSession || !present}
                        onClick={(e) => {
                          e.stopPropagation();
                          updateChannel(meta.key, { mute: !ch.mute });
                        }}
                        className={`flex-1 rounded py-1 transition disabled:opacity-40 ${
                          ch.mute
                            ? 'bg-red-600 text-white shadow'
                            : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white'
                        }`}
                        title="Mute (silenzia traccia)"
                      >
                        M
                      </button>
                      <button
                        disabled={!activeSession || !present}
                        onClick={(e) => {
                          e.stopPropagation();
                          updateChannel(meta.key, { solo: !ch.solo });
                        }}
                        className={`flex-1 rounded py-1 transition disabled:opacity-40 ${
                          ch.solo
                            ? 'bg-[#FFD300] text-black shadow'
                            : 'bg-zinc-800 text-zinc-400 hover:bg-zinc-700 hover:text-white'
                        }`}
                        title="Solo (ascolta solo questa traccia)"
                      >
                        S
                      </button>
                    </div>

                    {/* Status pills (DSP / GATE / Dry) */}
                    <div className="mt-2 flex min-h-[16px] flex-wrap items-center justify-center gap-1 text-[9px] font-bold">
                      {hasMacroActive && (
                        <span className="rounded bg-[#FFD300]/15 px-1.5 py-0.5 text-[#FFD300]">
                          FX
                        </span>
                      )}
                      {hasGateActive && (
                        <span
                          title={
                            isGateOpen
                              ? 'Noise Gate aperto (segnale attivo)'
                              : 'Noise Gate chiuso (ronzio tagliato)'
                          }
                          className={`rounded px-1.5 py-0.5 ${
                            player.isPlaying && !isGateOpen
                              ? 'bg-amber-500/25 text-amber-300'
                              : 'bg-sky-500/20 text-sky-300'
                          }`}
                        >
                          GATE
                        </span>
                      )}
                      {hasDry && ch.dereverb && (
                        <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-emerald-400">
                          DRY
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {/* 3 BOTTOM STUDIO CARDS (exact 3-card layout from MixerRoadmapPreview, now 100% live!) */}
            <div className="mt-6 grid gap-3 lg:grid-cols-3">
              {/* Card 1: 3 Macro-Manopole Umane per il canale selezionato */}
              <div className="rounded-xl border border-zinc-800 bg-[#141414] p-4">
                <div className="flex items-center justify-between">
                  <p className="flex items-center gap-1.5 text-xs font-bold text-[#FFD300]">
                    <Sparkles className="h-3.5 w-3.5" /> 3 Macro-Manopole —{' '}
                    <span className={selectedChannelMeta.color}>{selectedChannelMeta.name}</span>
                  </p>
                  {activeSession && (
                    <button
                      onClick={() =>
                        updateChannel(selectedStem, {
                          warmth: 0,
                          punch: 0,
                          space: 0,
                          reverb_type: 'room',
                          gate_threshold_db: -70,
                        })
                      }
                      className="text-[10px] font-semibold text-zinc-500 hover:text-zinc-200"
                    >
                      Azzera
                    </button>
                  )}
                </div>
                <p className="mt-1 text-[11px] text-zinc-500">
                  Clicca uno strumento qui sopra per regolarlo (motore Spotify Pedalboard). <Info topic="channel" />
                </p>

                <div className="mt-3 space-y-2.5 text-xs">
                  <div>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="font-semibold text-zinc-300">Corpo / Calore <Info topic="warmth" /></span>
                      <span className="font-mono font-bold text-[#FFD300]">
                        {Math.round(selectedChannelState.warmth)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      disabled={!activeSession}
                      value={selectedChannelState.warmth}
                      onChange={(e) =>
                        updateChannel(selectedStem, { warmth: Number(e.target.value) })
                      }
                      className="w-full accent-[#FFD300] disabled:opacity-40"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="font-semibold text-zinc-300">Spinta / Presenza <Info topic="punch" /></span>
                      <span className="font-mono font-bold text-[#FFD300]">
                        {Math.round(selectedChannelState.punch)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      disabled={!activeSession}
                      value={selectedChannelState.punch}
                      onChange={(e) =>
                        updateChannel(selectedStem, { punch: Number(e.target.value) })
                      }
                      className="w-full accent-[#FFD300] disabled:opacity-40"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex justify-between text-[11px]">
                      <span className="font-semibold text-zinc-300">Spazio / Ambiente <Info topic="space" /></span>
                      <span className="font-mono font-bold text-[#FFD300]">
                        {Math.round(selectedChannelState.space)}%
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      disabled={!activeSession}
                      value={selectedChannelState.space}
                      onChange={(e) =>
                        updateChannel(selectedStem, { space: Number(e.target.value) })
                      }
                      className="w-full accent-[#FFD300] disabled:opacity-40"
                    />
                    {/* 3 Tipi di Riverbero: Stanza / Sala / Chiesa */}
                    <div className="mt-1.5 flex items-center gap-1">
                      {(
                        [
                          { id: 'room', label: 'Stanza' },
                          { id: 'hall', label: 'Sala' },
                          { id: 'church', label: 'Chiesa' },
                        ] as { id: ReverbType; label: string }[]
                      ).map((rv) => {
                        const activeRev = (selectedChannelState.reverb_type || 'room') === rv.id;
                        return (
                          <button
                            key={rv.id}
                            disabled={!activeSession}
                            onClick={() => updateChannel(selectedStem, { reverb_type: rv.id })}
                            className={`flex-1 rounded-md border py-1 text-[10px] font-bold transition disabled:opacity-40 ${
                              activeRev
                                ? 'border-[#FFD300] bg-[#FFD300] text-black'
                                : 'border-zinc-800 bg-[#1A1A1A] text-zinc-400 hover:text-white'
                            }`}
                          >
                            {rv.label}
                          </button>
                        );
                      })}
                      <button
                        disabled={!activeSession}
                        onClick={() => {
                          const rt: ReverbType = selectedChannelState.reverb_type || 'room';
                          updateMixerState((prev) => {
                            const nextCh = { ...prev.channels };
                            for (const c of CHANNELS) {
                              nextCh[c.key] = { ...(nextCh[c.key] || defaultChannel(c.key)), reverb_type: rt };
                            }
                            return { ...prev, preset: 'custom', channels: nextCh };
                          });
                          showToast(`Riverbero '${rt === 'room' ? 'Stanza' : rt === 'hall' ? 'Sala' : 'Chiesa'}' applicato a tutti gli strumenti`);
                        }}
                        title="Applica questo tipo di riverbero a tutti i 6 strumenti"
                        className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-1 text-[10px] font-semibold text-zinc-400 hover:border-zinc-600 hover:text-white disabled:opacity-40"
                      >
                        Tutti
                      </button>
                    </div>
                  </div>

                  {/* Noise Gate Reale per canale (anti-ronzio / anti-distorsione Basso) */}
                  <div className="border-t border-zinc-800/80 pt-2.5">
                    <div className="mb-1 flex items-center justify-between text-[11px]">
                      <span className="font-semibold text-zinc-300">Noise Gate <Info topic="gate" /></span>
                      <div className="flex items-center gap-1.5">
                        <span className="font-mono font-bold text-sky-400">
                          {(selectedChannelState.gate_threshold_db ?? -70) <= -69
                            ? 'OFF'
                            : `${Math.round(selectedChannelState.gate_threshold_db ?? -70)} dB`}
                        </span>
                        <button
                          disabled={!activeSession}
                          onClick={() =>
                            updateChannel(selectedStem, {
                              gate_threshold_db:
                                (selectedChannelState.gate_threshold_db ?? -70) <= -69 ? -38 : -70,
                            })
                          }
                          className="rounded bg-zinc-800 px-1.5 py-0.5 text-[9px] font-bold text-sky-300 hover:bg-zinc-700 disabled:opacity-40"
                          title="Attiva/disattiva taglio ronzio rapido a -38 dB"
                        >
                          {(selectedChannelState.gate_threshold_db ?? -70) <= -69
                            ? 'Anti-Ronzio (-38 dB)'
                            : 'Spegni'}
                        </button>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={-70}
                      max={-12}
                      step={1}
                      disabled={!activeSession}
                      value={selectedChannelState.gate_threshold_db ?? -70}
                      onChange={(e) =>
                        updateChannel(selectedStem, { gate_threshold_db: Number(e.target.value) })
                      }
                      className="w-full accent-sky-400 disabled:opacity-40"
                    />
                    {selectedStem === 'bass' && (
                      <p className="mt-1 text-[10px] text-sky-400/90">
                        ✓ Protezione anti-distorsione &amp; filtro sub 32 Hz attivi sul Basso fino a +12 dB.
                      </p>
                    )}
                  </div>
                </div>
              </div>

              {/* Card 2: Asciuga Rimbombo Sala Prove (AI De-Reverb + Room Cleanup) */}
              <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-[#141414] p-4">
                <div>
                  <p className="flex items-center gap-1.5 text-xs font-bold text-[#FFD300]">
                    <Wind className="h-3.5 w-3.5" /> Asciuga Rimbombo Sala Prove <Info topic="dry" />
                  </p>
                  <p className="mt-1 text-[11px] text-zinc-400">
                    Pulisce l&apos;eco delle stanze e il fruscio da telefono con{' '}
                    <strong className="text-zinc-200">Mel-Band RoFormer De-Reverb</strong> + Noise
                    Gate automatico.
                  </p>

                  <label className="mt-3 flex cursor-pointer items-center justify-between rounded-lg border border-zinc-800 bg-[#1A1A1A] px-3 py-2 text-[11px]">
                    <span className="font-semibold text-zinc-200">
                      Noise Gate &amp; Filtro Anti-Rimbombo
                    </span>
                    <input
                      type="checkbox"
                      disabled={!activeSession}
                      checked={mixerState.room_cleanup}
                      onChange={(e) =>
                        updateMixerState((prev) => ({
                          ...prev,
                          room_cleanup: e.target.checked,
                        }))
                      }
                      className="h-4 w-4 accent-[#FFD300]"
                    />
                  </label>

                  {activeSession && hasAnyDereverb && (
                    <label className="mt-2 flex cursor-pointer items-center justify-between rounded-lg border border-emerald-500/40 bg-emerald-950/35 px-3 py-2 text-[11px]">
                      <div>
                        <span className="block font-bold text-emerald-300">
                          AI De-Reverb Globale (ON / OFF)
                        </span>
                        {avgDereverbPct !== null && (
                          <span className="text-[10px] text-emerald-400/80">
                            {avgDereverbPct < 2
                              ? 'Audio già asciutto (<2% eco rilevato)'
                              : `−${avgDereverbPct}% eco rimosso in media`}
                          </span>
                        )}
                      </div>
                      <input
                        type="checkbox"
                        checked={allDereverbOn}
                        onChange={(e) => handleToggleAllDereverb(e.target.checked)}
                        className="h-4 w-4 accent-emerald-400"
                      />
                    </label>
                  )}

                  {activeSession && activeSession.dereverbed_stems?.[selectedStem] && (
                    <label className="mt-2 flex cursor-pointer items-center justify-between rounded-lg border border-zinc-800 bg-[#1A1A1A] px-3 py-1.5 text-[11px]">
                      <span className="font-semibold text-zinc-300">
                        De-Reverb su {selectedChannelMeta.name}
                        {typeof activeSession.dereverb_stats?.[selectedStem] === 'number' && (
                          <span className="ml-1.5 font-mono text-[10px] text-emerald-400">
                            (−{activeSession.dereverb_stats[selectedStem].toFixed(1)}%)
                          </span>
                        )}
                      </span>
                      <input
                        type="checkbox"
                        checked={selectedChannelState.dereverb}
                        onChange={(e) =>
                          updateChannel(selectedStem, { dereverb: e.target.checked })
                        }
                        className="h-4 w-4 accent-emerald-400"
                      />
                    </label>
                  )}
                </div>

                <div className="mt-3 space-y-2">
                  {(tierOverride === 'auto' ? sysInfo?.tier : tierOverride) === 'studio' && (
                    <ModelNotice operation="dereverb" tier={tierOverride} />
                  )}
                  <button
                    disabled={!activeSession || isJobRunning}
                    onClick={handleTriggerDereverb}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-[#FFD300]/50 bg-[#FFD300]/10 px-3 py-2 text-xs font-bold text-[#FFD300] transition hover:bg-[#FFD300]/20 disabled:opacity-40"
                  >
                    <Wand2 className="h-3.5 w-3.5" />
                    {hasAnyDereverb ? 'Ripeti' : 'Applica'} De-Reverb · {(tierOverride === 'auto' ? sysInfo?.tier : tierOverride) === 'studio' ? 'AI' : 'DSP'}
                  </button>

                  <button
                    disabled={!activeSession || renderingMaster}
                    onClick={handleRenderMasterPreview}
                    className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800/80 px-3 py-2 text-[11px] font-bold text-zinc-200 hover:border-zinc-500 disabled:opacity-40"
                  >
                    {renderingMaster ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" /> Rendering Master -14 LUFS...
                      </>
                    ) : (
                      <>
                        <Waves className="h-3.5 w-3.5 text-[#FFD300]" /> Anteprima Master Pedalboard (-14 LUFS)
                      </>
                    )}
                  </button>

                  {masterPreviewMeta?.sessionId === activeSession?.session_id && masterPreviewMeta?.state === mixerState && (
                    <div className="rounded-lg border border-zinc-700 bg-black/50 p-2">
                      <div className="mb-1 flex justify-between font-mono text-[10px] text-emerald-400">
                        <span>Master {masterPreviewMeta.integrated_lufs ?? '—'} LUFS</span>
                        <span>Peak {masterPreviewMeta.peak_dbfs} dBFS</span>
                      </div>
                      <audio
                        ref={masterAudioRef}
                        controls
                        src={masterPreviewMeta.preview_url}
                        className="h-8 w-full"
                      />
                    </div>
                  )}
                </div>
              </div>

              {/* Card 3: Export Mix, Minus-One & Stems ZIP (-14 LUFS) */}
              <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-[#141414] p-4">
                <div>
                  <div className="flex items-center justify-between">
                    <p className="flex items-center gap-1.5 text-xs font-bold text-[#FFD300]">
                      <Download className="h-3.5 w-3.5" /> Export Mix &amp; Minus-One <Info topic="mixExport" />
                    </p>
                    <span className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300">
                      {mixerState.target_lufs} LUFS
                    </span>
                  </div>
                  <p className="mt-1 text-[11px] text-zinc-400">
                    Normalizzazione anti-clipping automatica. Esporta il brano finito, una base senza
                    il tuo strumento o le 6 tracce separate.
                  </p>

                  {/* Format selector */}
                  <div className="mt-3 flex gap-1.5">
                    {(['mp3', 'wav', 'flac'] as MixerAudioFormat[]).map((fmt) => (
                      <button
                        key={fmt}
                        onClick={() => setExportFormat(fmt)}
                        className={`flex-1 rounded-lg border py-1 text-[11px] font-bold uppercase transition ${
                          exportFormat === fmt
                            ? 'border-[#FFD300] bg-[#FFD300] text-black'
                            : 'border-zinc-800 bg-[#1A1A1A] text-zinc-400 hover:text-white'
                        }`}
                      >
                        {fmt}
                      </button>
                    ))}
                  </div>

                  <label className="mt-3 flex items-center gap-2 text-xs text-zinc-200">
                    <input
                      type="checkbox"
                      className="accent-[#FFD300]"
                      checked={rawStems}
                      onChange={(e) => setRawStems(e.target.checked)}
                    />
                    Stem singoli e ZIP senza effetti
                  </label>
                  {rawStems && (
                    <p className="mt-1 text-[11px] text-zinc-400">
                      Prima di fader e De-Reverb. Scegli WAV per conservare i file originali.
                    </p>
                  )}

                  {/* Minus-One instrument picker */}
                  <div className="mt-2.5 flex gap-1.5">
                    <select
                      value={minusOneStem}
                      onChange={(e) => setMinusOneStem(e.target.value as ChannelMeta['key'])}
                      disabled={!activeSession}
                      className="flex-1 rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-[11px] text-white focus:border-[#FFD300] focus:outline-none disabled:opacity-40"
                    >
                      {CHANNELS.map((c) => (
                        <option key={c.key} value={c.key}>
                          Senza {c.name} (Minus-One)
                        </option>
                      ))}
                    </select>
                    <button
                      disabled={!activeSession || exportingMode !== null}
                      onClick={() => handleExport('minus_one')}
                      className="rounded-lg border border-zinc-700 bg-zinc-800 px-3 py-1.5 text-[11px] font-bold text-white hover:border-[#FFD300] hover:text-[#FFD300] disabled:opacity-40"
                    >
                      {exportingMode === 'minus_one' ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        'Esporta'
                      )}
                    </button>
                  </div>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-2">
                  <button
                    disabled={!activeSession || exportingMode !== null}
                    onClick={() => handleExport('mix')}
                    className="flex items-center justify-center gap-1.5 rounded-lg bg-[#FFD300] py-2 text-xs font-black text-black hover:bg-[#FFE344] disabled:opacity-40"
                  >
                    {exportingMode === 'mix' ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Download className="h-3.5 w-3.5" />
                    )}
                    Mix Completo
                  </button>
                  <button
                    disabled={!activeSession || exportingMode !== null}
                    onClick={() => handleExport('stems_zip')}
                    className="flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800 py-2 text-xs font-bold text-zinc-200 hover:border-[#FFD300] hover:text-[#FFD300] disabled:opacity-40"
                  >
                    {exportingMode === 'stems_zip' ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      <Download className="h-3.5 w-3.5" />
                    )}
                    Stems ZIP
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* BOTTOM REAL-TIME MULTI-TRACK TRANSPORT BAR */}
        {activeSession && (
          <div className="border-t border-zinc-800 bg-[#181818] px-5 py-3">
            <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-4">
              <Info topic="player" />
              <button
                disabled={!player.isReady}
                onClick={player.togglePlay}
                className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#FFD300] text-black shadow-lg transition hover:bg-[#FFE344] disabled:opacity-40"
                title="Riproduci / Pausa mix real-time (Spazio / K)"
              >
                {player.isPlaying ? (
                  <Pause className="h-5 w-5 fill-black" />
                ) : (
                  <Play className="ml-0.5 h-5 w-5 fill-black" />
                )}
              </button>

              <div className="min-w-[200px] flex-1">
                <div className="mb-1 flex justify-between font-mono text-[11px] text-zinc-400">
                  <span>{formatTime(player.currentTime)}</span>
                  <span className="font-sans text-[11px] font-bold text-zinc-300">
                    {bypassCompare ? 'ASCOLTO: ORIGINALE GREZZO' : 'ASCOLTO: MINI-MIXER LIVE (6 STEM)'}
                  </span>
                  <span>{formatTime(player.duration)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={Math.max(1, player.duration)}
                  step={0.1}
                  disabled={!player.isReady}
                  value={player.currentTime}
                  onChange={(e) => player.seek(Number(e.target.value))}
                  className="h-1.5 w-full cursor-pointer accent-[#FFD300]"
                />
              </div>

              {/* A/B Compare button */}
              <button
                disabled={!player.isReady}
                onClick={() => setBypassCompare((v) => !v)}
                className={`flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-bold transition disabled:opacity-40 ${
                  bypassCompare
                    ? 'border-amber-400 bg-amber-400/20 text-amber-300'
                    : 'border-zinc-700 bg-[#111] text-zinc-300 hover:border-[#FFD300] hover:text-[#FFD300]'
                }`}
                title="Confronta istantaneamente il tuo mix con la registrazione originale"
              >
                <Headphones className="h-3.5 w-3.5" />
                {bypassCompare ? 'A/B: Originale' : 'A/B: Mix AI'}
              </button>

              <Info topic="listen" />
              {/* Master volume & Mute (M · ↑/↓ ±5%) */}
              <div
                className="flex items-center gap-1.5"
                title="Scorciatoie: Spazio/K Play-Pausa · M Muto · ←/→ ±5s · ↑/↓ ±5% Volume"
              >
                <button
                  onClick={handleMixerToggleMute}
                  className={`rounded p-1 transition ${
                    player.masterVolume <= 0.001
                      ? 'text-red-400 hover:bg-red-950/50'
                      : 'text-zinc-400 hover:text-white'
                  }`}
                  title={player.masterVolume <= 0.001 ? 'Riattiva audio (M)' : 'Muta (M)'}
                >
                  {player.masterVolume <= 0.001 ? (
                    <VolumeX className="h-4 w-4" />
                  ) : (
                    <Volume2 className="h-4 w-4" />
                  )}
                </button>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={Math.min(1, player.masterVolume)}
                  onChange={(e) => handleMixerVolumeChange(Number(e.target.value))}
                  className="w-20 accent-[#FFD300]"
                  title="Volume ascolto cuffie/casse (↑/↓ ±5%)"
                />
                <span className="w-8 text-right font-mono text-[10px] text-zinc-400">
                  {player.masterVolume <= 0.001
                    ? 'MUTO'
                    : `${Math.round(Math.min(1, player.masterVolume) * 100)}%`}
                </span>
              </div>
            </div>
          </div>
        )}
      </main>
      {shortcutHud && (
        <div className="pointer-events-none fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-full border border-[#FFD300]/50 bg-black/85 px-4 py-1.5 font-mono text-xs font-bold text-[#FFD300] shadow-2xl backdrop-blur">
          {shortcutHud}
        </div>
      )}
    </div>
  );
};
