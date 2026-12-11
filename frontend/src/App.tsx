import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowUpCircle,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileAudio,
  FileMusic,
  FolderOpen,
  HardDrive,
  Loader2,
  Music2,
  Power,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  XCircle,
} from 'lucide-react';
import { api } from './lib/api';
import { usePlayerShortcuts } from './lib/usePlayerShortcuts';
import type {
  AsrEngine,
  AudioStemSource,
  JobStatus,
  NotationMode,
  PerformanceTier,
  ProjectSummary,
  SongProject,
  StudioTab,
  SystemInfo,
  UpdateCheckInfo,
  VocabMode,
} from './types';
import { AudioPlayerBar } from './components/AudioPlayerBar';
import { LyricsEditorModal } from './components/LyricsEditorModal';
import { MixerConsole } from './components/MixerConsole';
import { ModelManagerModal } from './components/ModelManagerModal';
import { ScoresRoadmapPreview } from './components/RoadmapPreviews';
import { SetlistModal } from './components/SetlistModal';
import { SongbookCanvas } from './components/SongbookCanvas';
import { UpdateModal } from './components/UpdateModal';

const LANGUAGES = [
  { code: 'auto', label: 'Auto-Detection (Qualsiasi Lingua)' },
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

const PIPELINE_STEPS = [
  { key: 'separation', label: '1. 2-Stem AI' },
  { key: 'beats', label: '2. Beat This!' },
  { key: 'chords', label: '3. BTC Accordi' },
  { key: 'lyrics', label: '4. Whisper ASR' },
  { key: 'structure', label: '5. Canzoniere' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<StudioTab>('mixer');
  const [sysInfo, setSysInfo] = useState<SystemInfo | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<SongProject | null>(null);
  const [mixerHandoff, setMixerHandoff] = useState<{ sessionId?: string | null; jobId?: string | null }>({});

  // Analysis form state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [customTitle, setCustomTitle] = useState('');
  const [language, setLanguage] = useState('auto');
  const [tierOverride, setTierOverride] = useState<'auto' | PerformanceTier>('auto');
  const [asrEngine, setAsrEngine] = useState<AsrEngine>('whisper');
  const [snapMs, setSnapMs] = useState(140);
  const [preLyrics, setPreLyrics] = useState('');
  const [dialectGlossary, setDialectGlossary] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  // Active job state
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [showLogs, setShowLogs] = useState(false);

  // Songbook display controls
  const [lightMode, setLightMode] = useState(false);
  const [notation, setNotation] = useState<NotationMode>('en');
  const [vocabMode, setVocabMode] = useState<VocabMode>('full');
  const [semitones, setSemitones] = useState(0);

  // Modals
  const [showModelManager, setShowModelManager] = useState(false);
  const [showSetlistModal, setShowSetlistModal] = useState(false);
  const [showLyricsModal, setShowLyricsModal] = useState(false);

  // Auto-Updater (GitHub)
  const [updateInfo, setUpdateInfo] = useState<UpdateCheckInfo | null>(null);
  const [showUpdateModal, setShowUpdateModal] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updateError, setUpdateError] = useState<string | null>(null);
  const [updatingApp, setUpdatingApp] = useState(false);
  const [updateStageText, setUpdateStageText] = useState('');
  const [updateProgress, setUpdateProgress] = useState(0);
  const updatingAppRef = useRef(false);

  // Synced Audio Player state
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const clientIdRef = useRef<string>(
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `tab_${Math.random().toString(36).slice(2)}_${Date.now()}`
  );
  const closeBeaconSentRef = useRef(false);
  const [stemSource, setStemSource] = useState<AudioStemSource>('original');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [volume, setVolume] = useState(0.95);
  const lastVolumeRef = useRef(0.95);
  const [shortcutHud, setShortcutHud] = useState<string | null>(null);
  const hudTimerRef = useRef<number | null>(null);
  const [serverStopped, setServerStopped] = useState(false);

  const flashHud = useCallback((text: string) => {
    setShortcutHud(text);
    if (hudTimerRef.current) window.clearTimeout(hudTimerRef.current);
    hudTimerRef.current = window.setTimeout(() => setShortcutHud(null), 1100);
  }, []);

  const loadProjects = useCallback(async () => {
    try {
      const res = await api.listProjects();
      setProjects(res.projects);
    } catch {
      // backend might be restarting
    }
  }, []);

  useEffect(() => {
    api.getSystemInfo().then(setSysInfo).catch(() => {});
    loadProjects();
    // Controllo silenzioso e non bloccante degli aggiornamenti su GitHub (100% offline-safe)
    api.checkForUpdates(false).then(setUpdateInfo).catch(() => {});
  }, [loadProjects]);

  // WebSocket live + Heartbeat + Beacon di chiusura per rilascio 100% RAM/VRAM alla chiusura finestra
  useEffect(() => {
    // Rimuove l'eventuale parametro cache-buster `?v=...` dalla barra URL
    try {
      if (window.location.search.includes('v=')) {
        window.history.replaceState(null, '', window.location.pathname);
      }
    } catch {
      // ignore
    }

    const cid = clientIdRef.current;
    let ws: WebSocket | null = null;
    let wsPingTimer: number | null = null;
    let unmounted = false;

    const connectWs = () => {
      if (unmounted || closeBeaconSentRef.current) return;
      try {
        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const sock = new WebSocket(`${proto}//${window.location.host}/api/system/ws/${encodeURIComponent(cid)}`);
        ws = sock;
        sock.onopen = () => {
          if (wsPingTimer) window.clearInterval(wsPingTimer);
          wsPingTimer = window.setInterval(() => {
            if (sock.readyState === WebSocket.OPEN) {
              sock.send('ping');
            }
          }, 15000);
        };
        sock.onclose = () => {
          if (wsPingTimer) {
            window.clearInterval(wsPingTimer);
            wsPingTimer = null;
          }
        };
      } catch {
        // Fallback agli heartbeat HTTP sotto
      }
    };

    const sendHeartbeat = () => {
      fetch('/api/system/heartbeat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ client_id: cid }),
        keepalive: true,
      }).catch(() => {});
    };

    connectWs();
    sendHeartbeat();
    const timer = window.setInterval(sendHeartbeat, 4000);

    const sendClose = () => {
      if (closeBeaconSentRef.current || updatingAppRef.current) return;
      closeBeaconSentRef.current = true;
      try {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.close(1000, 'page_closed');
        }
      } catch {
        // ignore
      }
      try {
        if (audioRef.current) {
          audioRef.current.pause();
          audioRef.current.removeAttribute('src');
        }
      } catch {
        // ignore
      }
      const payload = JSON.stringify({ client_id: cid });
      if (typeof navigator !== 'undefined' && typeof navigator.sendBeacon === 'function') {
        navigator.sendBeacon(
          '/api/system/client-close',
          new Blob([payload], { type: 'application/json' })
        );
      } else {
        fetch('/api/system/client-close', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: payload,
          keepalive: true,
        }).catch(() => {});
      }
    };

    window.addEventListener('pagehide', sendClose);
    window.addEventListener('beforeunload', sendClose);
    window.addEventListener('unload', sendClose);
    return () => {
      unmounted = true;
      window.clearInterval(timer);
      if (wsPingTimer) window.clearInterval(wsPingTimer);
      try {
        ws?.close();
      } catch {
        // ignore
      }
      window.removeEventListener('pagehide', sendClose);
      window.removeEventListener('beforeunload', sendClose);
      window.removeEventListener('unload', sendClose);
    };
  }, []);

  const openProject = useCallback(async (projectId: string) => {
    const proj = await api.getProject(projectId);
    setActiveProject(proj);
    setSemitones(0);
    setStemSource('original');
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(proj.separated_tracks.duration_seconds || 0);
  }, []);

  // Poll job progress
  useEffect(() => {
    if (
      !activeJob ||
      activeJob.status === 'completed' ||
      activeJob.status === 'failed' ||
      activeJob.status === 'cancelled'
    )
      return;
    const timer = window.setTimeout(async () => {
      try {
        const next = await api.getJobStatus(activeJob.job_id);
        setActiveJob(next);
        if (next.status === 'completed' && next.project_id) {
          await loadProjects();
          await openProject(next.project_id);
        }
      } catch {
        // retry next tick
      }
    }, 900);
    return () => window.clearTimeout(timer);
  }, [activeJob, loadProjects, openProject]);

  // Sync HTML5 Audio element source/volume/rate
  const audioSrc = activeProject ? api.getAudioUrl(activeProject.project_id, stemSource) : '';

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    el.volume = volume;
    el.playbackRate = playbackRate;
  }, [volume, playbackRate, audioSrc]);

  const handleStemChange = (nextStem: AudioStemSource) => {
    const el = audioRef.current;
    const prevTime = el ? el.currentTime : currentTime;
    const wasPlaying = isPlaying;
    setStemSource(nextStem);
    window.setTimeout(() => {
      if (audioRef.current) {
        audioRef.current.currentTime = prevTime;
        audioRef.current.playbackRate = playbackRate;
        if (wasPlaying) {
          audioRef.current.play().catch(() => {});
        }
      }
    }, 60);
  };

  const handleTogglePlay = useCallback(() => {
    const el = audioRef.current;
    if (!el || !activeProject) return;
    if (el.paused) {
      el.play().catch(() => {});
      flashHud('▶ Play');
    } else {
      el.pause();
      flashHud('⏸ Pausa');
    }
  }, [activeProject, flashHud]);

  const handleSeek = useCallback((t: number) => {
    const el = audioRef.current;
    const maxDur = el?.duration || duration || activeProject?.separated_tracks.duration_seconds || 0;
    const clamped = Math.max(0, Math.min(t, maxDur > 0 ? maxDur : t));
    if (el) el.currentTime = clamped;
    setCurrentTime(clamped);
  }, [duration, activeProject]);

  const handleSeekBy = useCallback(
    (deltaSec: number) => {
      const el = audioRef.current;
      const base = el ? el.currentTime : currentTime;
      handleSeek(base + deltaSec);
      flashHud(deltaSec > 0 ? `⏩ +${deltaSec}s` : `⏪ ${deltaSec}s`);
    },
    [currentTime, handleSeek, flashHud]
  );

  const handleVolumeChange = useCallback((nextVol: number) => {
    const clamped = Math.round(Math.max(0, Math.min(1, nextVol)) * 100) / 100;
    if (clamped > 0.001) lastVolumeRef.current = clamped;
    setVolume(clamped);
  }, []);

  const handleVolumeBy = useCallback(
    (delta: number) => {
      setVolume((prev) => {
        const clamped = Math.round(Math.max(0, Math.min(1, prev + delta)) * 100) / 100;
        if (clamped > 0.001) lastVolumeRef.current = clamped;
        flashHud(clamped <= 0.001 ? '🔇 Muto' : `🔊 ${Math.round(clamped * 100)}%`);
        return clamped;
      });
    },
    [flashHud]
  );

  const handleToggleMute = useCallback(() => {
    setVolume((prev) => {
      if (prev <= 0.001) {
        const restored = lastVolumeRef.current > 0.001 ? lastVolumeRef.current : 0.85;
        flashHud(`🔊 ${Math.round(restored * 100)}%`);
        return restored;
      }
      lastVolumeRef.current = prev;
      flashHud('🔇 Muto');
      return 0;
    });
  }, [flashHud]);

  const handleManualShutdown = async () => {
    try {
      audioRef.current?.pause();
      await fetch('/api/system/shutdown', { method: 'POST' });
    } catch {
      // ignore
    }
    setServerStopped(true);
  };

  const handleRecheckUpdates = useCallback(async () => {
    setCheckingUpdate(true);
    setUpdateError(null);
    try {
      const info = await api.checkForUpdates(true);
      setUpdateInfo(info);
    } catch (err) {
      setUpdateError(err instanceof Error ? err.message : 'Errore controllo aggiornamenti');
    } finally {
      setCheckingUpdate(false);
    }
  }, []);

  const handleOpenVersionCheck = async () => {
    setShowUpdateModal(true);
    await handleRecheckUpdates();
  };

  const handleApplyUpdate = async () => {
    setUpdateError(null);
    setShowUpdateModal(false);
    updatingAppRef.current = true;
    setUpdatingApp(true);
    setUpdateStageText('Download aggiornamento da GitHub...');
    setUpdateProgress(18);

    const progressTimer = window.setInterval(() => {
      setUpdateProgress((prev) =>
        prev < 55 ? Math.min(55, prev + Math.max(1.5, (55 - prev) * 0.15)) : prev
      );
    }, 150);

    try {
      const res = await api.applyUpdate();
      window.clearInterval(progressTimer);
      setUpdateStageText(`Riavvio server locale (${res.new_version})...`);
      setUpdateProgress(65);

      // Attende lo swap di processo sul backend e poi verifica quando torna online
      await new Promise((r) => window.setTimeout(r, 1200));

      let restartedVersion = res.new_version || 'updated';
      let backOnline = false;
      for (let attempt = 0; attempt < 45; attempt++) {
        setUpdateProgress(Math.min(95, 65 + Math.round((attempt / 45) * 30)));
        try {
          const resp = await fetch(`/api/system/info?t=${Date.now()}`, { cache: 'no-store' });
          if (resp.ok) {
            const info = (await resp.json()) as SystemInfo;
            restartedVersion = info.version || restartedVersion;
            backOnline = true;
            break;
          }
        } catch {
          // Server ancora in riavvio
        }
        await new Promise((r) => window.setTimeout(r, 700));
      }

      setUpdateProgress(100);
      setUpdateStageText(
        backOnline
          ? `Aggiornato a ${restartedVersion}! Ricaricamento...`
          : 'Aggiornamento completato! Ricaricamento...'
      );
      await new Promise((r) => window.setTimeout(r, 350));
      window.location.replace(
        `/?v=${encodeURIComponent(restartedVersion)}&t=${Date.now()}`
      );
    } catch (err) {
      window.clearInterval(progressTimer);
      updatingAppRef.current = false;
      setUpdatingApp(false);
      setUpdateProgress(0);
      setUpdateError(
        err instanceof Error ? err.message : 'Errore durante l’installazione dell’aggiornamento'
      );
      setShowUpdateModal(true);
    }
  };

  usePlayerShortcuts({
    enabled:
      activeTab === 'songbook' &&
      !showModelManager &&
      !showSetlistModal &&
      !showLyricsModal &&
      !showUpdateModal &&
      !updatingApp,
    isReady: Boolean(activeProject),
    onTogglePlay: handleTogglePlay,
    onToggleMute: handleToggleMute,
    onSeekBy: handleSeekBy,
    onVolumeBy: handleVolumeBy,
  });

  const handleSeekAndPlay = (t: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = t;
    setCurrentTime(t);
    el.play().catch(() => {});
  };

  const handleFilePicked = (file: File | null) => {
    if (!file) return;
    setSelectedFile(file);
    const stem = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
    setCustomTitle(stem);
  };

  const handleStartAnalysis = async () => {
    if (!selectedFile) return;
    const res = await api.analyzeAudio({
      file: selectedFile,
      title: customTitle.trim() || undefined,
      language: language === 'auto' ? undefined : language,
      tier: tierOverride === 'auto' ? undefined : tierOverride,
      chordVocabMode: vocabMode,
      snapToleranceMs: snapMs,
      customLyrics: preLyrics.trim() || undefined,
      dialectGlossary: dialectGlossary.trim() || undefined,
      useLrclib: false, // 100% locale di default
      asrEngine,
    });
    const initStatus = await api.getJobStatus(res.job_id);
    setActiveJob(initStatus);
  };

  const handleCancelAnalysis = async () => {
    if (!activeJob) return;
    try {
      const updated = await api.cancelJob(activeJob.job_id);
      setActiveJob(updated);
    } catch {
      // ignore if job already ended
    }
  };

  const handleDeleteProject = async (pid: string, e: React.MouseEvent) => {
    e.stopPropagation();
    await api.deleteProject(pid);
    if (activeProject?.project_id === pid) {
      setActiveProject(null);
      setIsPlaying(false);
    }
    await loadProjects();
  };

  const handleOpenInMixer = async (pid: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      const res = await api.openProjectInMixer(pid, false);
      setMixerHandoff({ sessionId: res.session_id, jobId: res.job_id });
      setActiveTab('mixer');
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore apertura nel Mixer');
    }
  };

  const handleJobStartedFromMixer = useCallback((jobId: string, projectId: string) => {
    setActiveJob({
      job_id: jobId,
      kind: 'analyze',
      status: 'queued',
      phase: 'init',
      progress: 0.04,
      message: 'Mix pulito ricevuto! Avvio generazione Canzoniere AI...',
      elapsed_sec: 0,
      logs: [],
      project_id: projectId,
    });
    setActiveTab('songbook');
  }, []);

  const isJobRunning = activeJob !== null && (activeJob.status === 'queued' || activeJob.status === 'running');
  const currentStepIndex = activeJob
    ? PIPELINE_STEPS.findIndex((s) => s.key === activeJob.phase)
    : -1;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#121212] text-zinc-100">
      {/* Hidden synced audio element */}
      <audio
        ref={audioRef}
        src={audioSrc || undefined}
        onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || duration)}
        onPlay={() => setIsPlaying(true)}
        onPause={() => setIsPlaying(false)}
        onEnded={() => setIsPlaying(false)}
      />

      {/* TOP STUDIO HEADER BAR */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-zinc-800 bg-[#181818] px-4 py-2.5">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#FFD300] text-lg font-black text-black shadow">
            G
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-base font-black tracking-tight text-white">GhePensAI Studio</span>
              <button
                type="button"
                onClick={handleOpenVersionCheck}
                title="Clicca per controllare aggiornamenti su GitHub"
                className="rounded bg-zinc-800 px-1.5 py-0.5 font-mono text-[10px] font-bold text-[#FFD300] transition hover:bg-zinc-700"
              >
                {sysInfo?.version || 'v0.6.3-beta'}
              </button>
              {updateInfo?.update_available && (
                <button
                  type="button"
                  onClick={() => {
                    setUpdateError(null);
                    setShowUpdateModal(true);
                  }}
                  className="inline-flex items-center gap-1 rounded-full border border-[#FFD300]/60 bg-[#FFD300]/20 px-2 py-0.5 text-[10px] font-black text-[#FFD300] shadow transition hover:bg-[#FFD300] hover:text-black"
                  title={`Nuova versione ${updateInfo.latest_version} disponibile su GitHub`}
                >
                  <ArrowUpCircle className="h-3 w-3" />
                  Aggiorna ({updateInfo.latest_version})
                </button>
              )}
            </div>
            <p className="text-[11px] text-zinc-400">
              100% Locale · BS/Mel-Band RoFormer · Pedalboard DSP · Neural BTC 170+ · Whisper Large-v3-Turbo
            </p>
          </div>
        </div>

        {/* 3 Main Studio Tabs (Ordine utente: 1. Sala Prove Mixer -> 2. Canzoniere AI -> 3. Spartiti & Tab) */}
        <nav className="flex items-center rounded-xl border border-zinc-800 bg-[#111111] p-1 text-xs font-bold">
          {(
            [
              { id: 'mixer', label: '1. Sala Prove Mixer', icon: Sliders, badge: null },
              { id: 'songbook', label: '2. Canzoniere AI', icon: Music2, badge: null },
              { id: 'scores', label: '3. Spartiti & Tab', icon: FileMusic, badge: 'Prossimamente' },
            ] as const
          ).map(({ id, label, icon: Icon, badge }) => (
            <button
              key={id}
              onClick={() => setActiveTab(id)}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 transition ${
                activeTab === id
                  ? 'bg-[#FFD300] text-black shadow'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {label}
              {badge && (
                <span
                  className={`rounded px-1.5 py-0.2 text-[9px] uppercase ${
                    activeTab === id
                      ? 'bg-black/20 text-black'
                      : 'bg-zinc-800 text-zinc-400'
                  }`}
                >
                  {badge}
                </span>
              )}
            </button>
          ))}
        </nav>

        {/* Right System Badges & Utilities */}
        <div className="flex items-center gap-2">
          {sysInfo && (
            <div
              className={`hidden items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-bold lg:flex ${
                sysInfo.is_gpu
                  ? 'border-emerald-500/30 bg-emerald-950/40 text-emerald-400'
                  : 'border-amber-500/30 bg-amber-950/40 text-amber-300'
              }`}
              title={`Tier automatico: ${sysInfo.tier.toUpperCase()}`}
            >
              <Cpu className="h-3.5 w-3.5" />
              <span>{sysInfo.short_badge}</span>
              <span className="rounded bg-black/40 px-1.5 py-0.5 text-[10px] uppercase">
                {sysInfo.tier}
              </span>
            </div>
          )}

          <button
            onClick={() => setShowModelManager(true)}
            className="flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-[#222] px-3 py-1.5 text-xs font-bold text-zinc-200 hover:border-[#FFD300] hover:text-[#FFD300]"
          >
            <HardDrive className="h-3.5 w-3.5" /> Modelli AI
          </button>

          <button
            onClick={() => setShowSetlistModal(true)}
            className="flex items-center gap-1.5 rounded-lg border border-[#FFD300]/50 bg-[#FFD300]/10 px-3 py-1.5 text-xs font-bold text-[#FFD300] hover:bg-[#FFD300]/20"
          >
            <BookOpen className="h-3.5 w-3.5" /> Setlist PDF
          </button>

          <button
            onClick={handleManualShutdown}
            className="flex items-center gap-1.5 rounded-lg border border-red-900/60 bg-red-950/40 px-2.5 py-1.5 text-xs font-bold text-red-300 hover:border-red-500 hover:bg-red-900/50 hover:text-white"
            title="Arresto immediato del server locale e rilascio totale di RAM/VRAM"
          >
            <Power className="h-3.5 w-3.5" /> Spegni
          </button>
        </div>
      </header>

      {/* MAIN STUDIO WORKSPACE */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {activeTab === 'mixer' ? (
          <div className="min-h-0 flex-1">
            <MixerConsole
              sysInfo={sysInfo}
              songbookProjects={projects}
              externalSessionId={mixerHandoff.sessionId}
              externalJobId={mixerHandoff.jobId}
              onJobStartedInSongbook={handleJobStartedFromMixer}
            />
          </div>
        ) : activeTab === 'scores' ? (
          <div className="flex-1">
            <ScoresRoadmapPreview />
          </div>
        ) : (
          <>
            {/* LEFT SIDEBAR: Upload + Options + Live Job + Saved Library */}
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
                    const f = e.dataTransfer.files?.[0] || null;
                    handleFilePicked(f);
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
                      Trascina un file audio qui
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

                {/* 2. Quick Analysis Settings */}
                <div className="space-y-3 rounded-2xl border border-zinc-800 bg-[#131313] p-3.5 text-xs">
                  <div>
                    <label className="mb-1 block font-semibold text-zinc-400">Titolo Brano</label>
                    <input
                      value={customTitle}
                      onChange={(e) => setCustomTitle(e.target.value)}
                      placeholder="Autocompilato dal nome file..."
                      className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2.5 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="mb-1 block font-semibold text-zinc-400">Lingua</label>
                      <select
                        value={language}
                        onChange={(e) => setLanguage(e.target.value)}
                        className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                      >
                        {LANGUAGES.map((l) => (
                          <option key={l.code} value={l.code}>
                            {l.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block font-semibold text-zinc-400">Profilo AI</label>
                      <select
                        value={tierOverride}
                        onChange={(e) => setTierOverride(e.target.value as 'auto' | PerformanceTier)}
                        className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                      >
                        <option value="auto">
                          Auto ({sysInfo?.tier === 'studio' ? 'Studio GPU' : 'Portatile'})
                        </option>
                        <option value="studio">Studio GPU (Massima Qualità)</option>
                        <option value="portable">Portatile (Veloce / 0.6B)</option>
                      </select>
                    </div>
                  </div>

                  {language === 'it-lmo' && (
                    <div className="rounded-xl border border-[#FFD300]/30 bg-[#FFD300]/5 p-2.5">
                      <label className="mb-1 block text-[11px] font-semibold text-[#FFD300]">
                        Glossario dialettale / parole chiave (opzionale)
                      </label>
                      <input
                        value={dialectGlossary}
                        onChange={(e) => setDialectGlossary(e.target.value)}
                        placeholder="es. Madunina, minga, nagòt, piscinina, scarpinocc..."
                        className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2.5 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                      />
                    </div>
                  )}

                  <button
                    onClick={() => setShowAdvanced((v) => !v)}
                    className="flex w-full items-center justify-between pt-1 text-[11px] font-semibold text-zinc-400 hover:text-white"
                  >
                    <span>Opzioni Avanzate &amp; Testo Manuale</span>
                    {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                  </button>

                  {showAdvanced && (
                    <div className="space-y-2.5 border-t border-zinc-800 pt-2.5">
                      <div>
                        <label className="mb-1 block text-[11px] text-zinc-400">
                          Motore Trascrizione Testo (ASR)
                        </label>
                        <select
                          value={asrEngine}
                          onChange={(e) => setAsrEngine(e.target.value as AsrEngine)}
                          className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                        >
                          <option value="whisper">Whisper Large-v3-Turbo (Consigliato · Qualità)</option>
                          <option value="qwen3">Qwen3-ASR 1.7B (Sperimentale GPU)</option>
                        </select>
                      </div>
                      <div>
                        <div className="mb-1 flex justify-between text-[11px]">
                          <span className="text-zinc-400">Snap Metrico Beat</span>
                          <span className="font-mono text-[#FFD300]">{snapMs} ms</span>
                        </div>
                        <input
                          type="range"
                          min={50}
                          max={250}
                          step={10}
                          value={snapMs}
                          onChange={(e) => setSnapMs(Number(e.target.value))}
                          className="w-full accent-[#FFD300]"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] text-zinc-400">
                          Glossario dialettale / nomi propri (opzionale):
                        </label>
                        <input
                          value={dialectGlossary}
                          onChange={(e) => setDialectGlossary(e.target.value)}
                          placeholder="es. Madunina, minga, nagòt, scarpinocc..."
                          className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] px-2.5 py-1.5 text-xs text-white focus:border-[#FFD300] focus:outline-none"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-[11px] text-zinc-400">
                          Testo opzionale da allineare (100% offline):
                        </label>
                        <textarea
                          rows={3}
                          value={preLyrics}
                          onChange={(e) => setPreLyrics(e.target.value)}
                          placeholder="Opzionale: incolla qui il testo della tua band..."
                          className="w-full rounded-lg border border-zinc-700 bg-[#1A1A1A] p-2 font-sheet text-[11px] text-white focus:border-[#FFD300] focus:outline-none"
                        />
                      </div>
                    </div>
                  )}

                  {isJobRunning ? (
                    <button
                      disabled={Boolean(activeJob?.cancel_requested)}
                      onClick={handleCancelAnalysis}
                      title="Clicca per annullare la generazione in corso"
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
                            <Loader2 className="h-4 w-4 animate-spin" /> ELABORAZIONE IN CORSO...
                          </span>
                          <span className="hidden items-center gap-2 group-hover:inline-flex">
                            <XCircle className="h-4 w-4" /> ANNULLA GENERAZIONE
                          </span>
                        </>
                      )}
                    </button>
                  ) : (
                    <button
                      disabled={!selectedFile}
                      onClick={handleStartAnalysis}
                      className="flex w-full items-center justify-center gap-2 rounded-xl bg-[#FFD300] py-3 text-sm font-black text-black shadow-lg transition hover:bg-[#FFE344] disabled:cursor-not-allowed disabled:opacity-45"
                    >
                      <Sparkles className="h-4 w-4" /> GENERA CANZONIERE
                    </button>
                  )}
                </div>

                {/* 3. Live 5-Step Progress Card */}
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
                      </span>
                      <div className="flex shrink-0 items-center gap-2">
                        {isJobRunning && !activeJob.cancel_requested && (
                          <button
                            onClick={handleCancelAnalysis}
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

                    <div className="mb-2.5 h-2 overflow-hidden rounded-full bg-zinc-800">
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

                    <div className="grid grid-cols-5 gap-1 text-center text-[9px] font-bold">
                      {PIPELINE_STEPS.map((st, idx) => {
                        const done = activeJob.status === 'completed' || idx < currentStepIndex;
                        const active = activeJob.status === 'running' && idx === currentStepIndex;
                        return (
                          <div
                            key={st.key}
                            className={`rounded py-1 ${
                              done
                                ? 'bg-emerald-950/70 text-emerald-400'
                                : active
                                ? 'bg-[#FFD300] text-black'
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
                        {activeJob.logs.join('\n')}
                      </pre>
                    )}
                  </div>
                )}

                {/* 4. Saved Projects Library */}
                <div>
                  <div className="mb-2 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-zinc-400">
                    <span className="flex items-center gap-1.5">
                      <FolderOpen className="h-3.5 w-3.5 text-[#FFD300]" /> Libreria Canzonieri ({projects.length})
                    </span>
                  </div>
                  {projects.length === 0 ? (
                    <p className="rounded-xl border border-zinc-800 bg-[#131313] p-4 text-center text-xs text-zinc-500">
                      Nessun brano salvato. Carica un audio qui sopra per iniziare!
                    </p>
                  ) : (
                    <div className="space-y-1.5">
                      {projects.map((p) => {
                        const selected = activeProject?.project_id === p.project_id;
                        return (
                          <div
                            key={p.project_id}
                            onClick={() => openProject(p.project_id)}
                            className={`group flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2.5 transition ${
                              selected
                                ? 'border-[#FFD300] bg-[#FFD300]/10'
                                : 'border-zinc-800 bg-[#131313] hover:border-zinc-600'
                            }`}
                          >
                            <div className="min-w-0 flex-1">
                              <p className="truncate text-xs font-bold text-white">{p.title}</p>
                              <p className="text-[10px] text-zinc-400">
                                {p.estimated_key} · {Math.round(p.bpm)} BPM · {p.language.toUpperCase()}
                              </p>
                            </div>
                            <div className="flex items-center gap-1 opacity-0 transition group-hover:opacity-100">
                              <button
                                onClick={(e) => handleOpenInMixer(p.project_id, e)}
                                className="rounded p-1 text-zinc-400 hover:bg-[#FFD300]/20 hover:text-[#FFD300]"
                                title="Apri nel Sala Prove Mixer (6-Stem)"
                              >
                                <Sliders className="h-3.5 w-3.5" />
                              </button>
                              <button
                                onClick={(e) => handleDeleteProject(p.project_id, e)}
                                className="rounded p-1 text-zinc-500 hover:bg-red-950/60 hover:text-red-400"
                                title="Elimina progetto"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            </aside>

            {/* MAIN CONTENT: Songbook Canvas or Welcome Hero */}
            <main className="flex min-w-0 flex-1 flex-col overflow-hidden">
              {activeProject ? (
                <>
                  <div className="min-h-0 flex-1">
                    <SongbookCanvas
                      project={activeProject}
                      currentTime={currentTime}
                      isPlaying={isPlaying}
                      lightMode={lightMode}
                      notation={notation}
                      vocabMode={vocabMode}
                      semitones={semitones}
                      onToggleLightMode={() => setLightMode((v) => !v)}
                      onNotationChange={setNotation}
                      onVocabModeChange={setVocabMode}
                      onSemitonesChange={setSemitones}
                      onSeekAndPlay={handleSeekAndPlay}
                      onPatchChord={async (payload) => {
                        const updated = await api.patchChord(activeProject.project_id, payload);
                        setActiveProject(updated);
                      }}
                      onOpenLyricsEditor={() => setShowLyricsModal(true)}
                    />
                  </div>
                  <AudioPlayerBar
                    isPlaying={isPlaying}
                    currentTime={currentTime}
                    duration={duration || activeProject.separated_tracks.duration_seconds}
                    playbackRate={playbackRate}
                    volume={volume}
                    stemSource={stemSource}
                    sections={activeProject.song_sheet.sections}
                    onTogglePlay={handleTogglePlay}
                    onSeek={handleSeek}
                    onRateChange={setPlaybackRate}
                    onVolumeChange={handleVolumeChange}
                    onToggleMute={handleToggleMute}
                    onStemChange={handleStemChange}
                  />
                </>
              ) : (
                <div className="flex flex-1 flex-col items-center justify-center p-8 text-center">
                  <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-[#FFD300] text-3xl font-black text-black shadow-xl">
                    G
                  </div>
                  <h1 className="text-3xl font-black tracking-tight text-white">
                    Canzoniere AI — GhePensAI Studio
                  </h1>
                  <p className="mt-2 max-w-xl text-sm text-zinc-400">
                    Trascina un file audio nella barra a sinistra per generare un canzoniere{' '}
                    <strong className="text-zinc-200">100% locale</strong> in qualsiasi lingua, con
                    accordi neurali <strong>BTC 170+</strong> allineati alla sillaba, player audio
                    sincronizzato, switch <strong>Do-Re-Mi / C-D-E</strong>, traspositore e diagrammi.
                  </p>
                  <div className="mt-6 grid max-w-2xl grid-cols-1 gap-3 text-left sm:grid-cols-3">
                    <div className="rounded-xl border border-zinc-800 bg-[#181818] p-4">
                      <p className="text-xs font-bold text-[#FFD300]">1. Separazione 2-Stem</p>
                      <p className="mt-1 text-xs text-zinc-400">
                        Mel-Band RoFormer (GPU) o Kim Vocal ONNX (Portatile): voce e base pulitissime in un solo passo.
                      </p>
                    </div>
                    <div className="rounded-xl border border-zinc-800 bg-[#181818] p-4">
                      <p className="text-xs font-bold text-[#FFD300]">2. Accordi BTC + Top-3</p>
                      <p className="mt-1 text-xs text-zinc-400">
                        Transformer neurale sincronizzato ai beat di Beat This! con 3 alternative cliccabili per ogni accordo.
                      </p>
                    </div>
                    <div className="rounded-xl border border-zinc-800 bg-[#181818] p-4">
                      <p className="text-xs font-bold text-[#FFD300]">3. Qwen3-ASR Multilingua</p>
                      <p className="mt-1 text-xs text-zinc-400">
                        Trascrizione cantato in 52 lingue + ForcedAligner millimetrico completamente offline.
                      </p>
                    </div>
                  </div>
                </div>
              )}
            </main>
          </>
        )}
      </div>

      {/* SHORTCUT FEEDBACK HUD */}
      {shortcutHud && (
        <div className="pointer-events-none fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-full border border-[#FFD300]/50 bg-black/85 px-4 py-1.5 font-mono text-xs font-bold text-[#FFD300] shadow-2xl backdrop-blur">
          {shortcutHud}
        </div>
      )}

      {/* MANUAL SHUTDOWN CONFIRMATION OVERLAY */}
      {serverStopped && (
        <div className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#0d0d0d]/95 p-6 text-center backdrop-blur">
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-500/20 text-emerald-400">
            <Power className="h-7 w-7" />
          </div>
          <h2 className="text-xl font-black text-white">GhePensAI Studio arrestato</h2>
          <p className="mt-2 max-w-md text-sm text-zinc-400">
            Tutta la RAM e la VRAM sono state liberate. Puoi chiudere questa finestra.
          </p>
        </div>
      )}

      {/* AUTO-UPDATE & RESTART OVERLAY */}
      {updatingApp && (
        <div
          role="status"
          aria-live="polite"
          className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-900/75 p-6 backdrop-blur-[2px]"
        >
          <div className="w-full max-w-sm rounded-2xl border border-zinc-700/80 bg-[#171717] p-6 text-center shadow-2xl">
            <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-[#FFD300]/15 text-[#FFD300]">
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
            <p className="text-sm font-black tracking-tight text-white">
              Aggiornamento GhePensAI Studio
            </p>
            <p className="mt-1 text-xs text-zinc-400">{updateStageText}</p>
            <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full rounded-full bg-[#FFD300] transition-all duration-200 ease-out"
                style={{ width: `${Math.round(updateProgress)}%` }}
              />
            </div>
            <p className="mt-2 font-mono text-[11px] font-bold text-[#FFD300]">
              {Math.round(updateProgress)}%
            </p>
          </div>
        </div>
      )}

      {/* MODALS */}
      {showUpdateModal && (
        <UpdateModal
          updateInfo={updateInfo}
          checking={checkingUpdate}
          isBusy={isJobRunning}
          errorMsg={updateError}
          onRecheck={handleRecheckUpdates}
          onApplyUpdate={handleApplyUpdate}
          onClose={() => setShowUpdateModal(false)}
        />
      )}
      {showModelManager && <ModelManagerModal onClose={() => setShowModelManager(false)} />}
      {showSetlistModal && (
        <SetlistModal
          projects={projects}
          notation={notation}
          vocabMode={vocabMode}
          onClose={() => setShowSetlistModal(false)}
        />
      )}
      {showLyricsModal && activeProject && (
        <LyricsEditorModal
          initialText={activeProject.transcript.raw_text}
          songTitle={activeProject.title}
          onRealign={async (txt) => {
            const updated = await api.realignLyrics(activeProject.project_id, txt);
            setActiveProject(updated);
          }}
          onFetchLrclib={async (q) => {
            const updated = await api.fetchLrclib(activeProject.project_id, q);
            setActiveProject(updated);
          }}
          onClose={() => setShowLyricsModal(false)}
        />
      )}
    </div>
  );
}
