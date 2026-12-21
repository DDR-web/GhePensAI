import { Heading } from './components/WorkspaceIntro';
import {
  analysisSettings,
  LibraryToggle,
  StudioContext,
  Navigation,
  LANGUAGES,
  usePreferences,
} from './components/Studio';
import { AudioDrop } from './components/AudioDrop';
import { Info } from './components/Info';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  Power,
  ChevronUp,
  FolderOpen,
  Loader2,
  Sliders,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from './lib/api';
import { usePlayerShortcuts } from './lib/usePlayerShortcuts';
import type {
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
import { Montage } from './components/Montage';
import { MixerConsole } from './components/MixerConsole';
import { ModelManagerModal } from './components/ModelManagerModal';
import { ScoreWorkspace } from './components/ScoreWorkspace';
import { CancelJobButton, JobProgressCard } from './components/JobProgress';
import { ModelNotice } from './components/ModelNotice';
import { SetlistModal } from './components/SetlistModal';
import { SongbookCanvas } from './components/SongbookCanvas';
import { UpdateModal } from './components/UpdateModal';

const PIPELINE_STEPS = [
  { key: 'separation', label: '1. Tracce' },
  { key: 'beats', label: '2. Ritmo' },
  { key: 'chords', label: '3. Accordi' },
  { key: 'lyrics', label: '4. Testo' },
  { key: 'structure', label: '5. Foglio' },
];

export default function App() {
  const settings = usePreferences();
  const { prefs, update } = settings;
  const [activeTab, setActiveTab] = useState<StudioTab>(prefs.start);
  const { language, notation, advanced } = prefs;
  const { asr: asrEngine, songTier: tierOverride, mixerTier, snapMs, songNeural } = analysisSettings(prefs);
  const setNotation = (notation: NotationMode) => update({ notation });
  const [sysInfo, setSysInfo] = useState<SystemInfo | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProject, setActiveProject] = useState<SongProject | null>(null);
  const [mixerInput,setMixerInput]=useState<File|null>(null);
  const [scoreInput,setScoreInput]=useState<File|null>(null);
  const [bassHandoff, setBassHandoff] = useState<{ id: string } | null>(null);
  const [mixerHandoff, setMixerHandoff] = useState<{ sessionId?: string | null; jobId?: string | null }>(
    {},
  );

  // Analysis form state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [customTitle, setCustomTitle] = useState('');

  const [preLyrics, setPreLyrics] = useState('');
  const [dialectGlossary, setDialectGlossary] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [upload, setUpload] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState('');

  // Active job state
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);

  // Songbook display controls
  const lightMode = prefs.songLight;
  const vocabMode = prefs.vocabMode;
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
      : `tab_${Math.random().toString(36).slice(2)}_${Date.now()}`,
  );
  const closeBeaconSentRef = useRef(false);
  const [stemSource, setStemSource] = useState<AudioStemSource>('original');
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1.0);
  const [volume, setVolume] = useState(1);
  const lastVolumeRef = useRef(1);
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
    api
      .getSystemInfo()
      .then(setSysInfo)
      .catch(() => {});
    loadProjects();
    // Controllo silenzioso e non bloccante degli aggiornamenti su GitHub (100% offline-safe)
    api
      .checkForUpdates(false)
      .then(setUpdateInfo)
      .catch(() => {});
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
        const sock = new WebSocket(
          `${proto}//${window.location.host}/api/system/ws/${encodeURIComponent(cid)}`,
        );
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
        navigator.sendBeacon('/api/system/client-close', new Blob([payload], { type: 'application/json' }));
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
    let proj: SongProject;
    try {
      proj = await api.getProject(projectId);
    } catch {
      setUploadError('Impossibile aprire questo brano.');
      return;
    }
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
          window.dispatchEvent(new Event('models-changed'));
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

  const handleSeek = useCallback(
    (t: number) => {
      const el = audioRef.current;
      const maxDur = el?.duration || duration || activeProject?.separated_tracks.duration_seconds || 0;
      const clamped = Math.max(0, Math.min(t, maxDur > 0 ? maxDur : t));
      if (el) el.currentTime = clamped;
      setCurrentTime(clamped);
    },
    [duration, activeProject],
  );

  const handleSeekBy = useCallback(
    (deltaSec: number) => {
      const el = audioRef.current;
      const base = el ? el.currentTime : currentTime;
      handleSeek(base + deltaSec);
      flashHud(deltaSec > 0 ? `⏩ +${deltaSec}s` : `⏪ ${deltaSec}s`);
    },
    [currentTime, handleSeek, flashHud],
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
    [flashHud],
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
    if (!confirm('Spegnere Studio? Le elaborazioni in corso si interromperanno.')) return;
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
        prev < 55 ? Math.min(55, prev + Math.max(1.5, (55 - prev) * 0.15)) : prev,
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
      for (let attempt = 0; attempt < 120; attempt++) {
        setUpdateProgress(Math.min(95, 65 + Math.round((attempt / 120) * 30)));
        try {
          const resp = await fetch(`/api/system/info?t=${Date.now()}`, { cache: 'no-store', signal: AbortSignal.timeout(2500) });
          if (resp.ok) {
            const info = (await resp.json()) as SystemInfo;
            if (info.version === res.new_version && (!res.previous_instance || info.instance_id !== res.previous_instance)) {
              restartedVersion = info.version;
              backOnline = true;
              break;
            }
          }
        } catch {
          // Server ancora in riavvio
        }
        await new Promise((r) => window.setTimeout(r, 700));
      }

      if (!backOnline) throw new Error('Studio non risponde ancora. Controlla il terminale e riapri con AVVIA se il server si è arrestato.');
      setUpdateProgress(100);
      setUpdateStageText(`Aggiornato a ${restartedVersion}! Ricaricamento...`);
      await new Promise((r) => window.setTimeout(r, 350));
      window.location.replace(`/?v=${encodeURIComponent(restartedVersion)}&t=${Date.now()}`);
    } catch (err) {
      window.clearInterval(progressTimer);
      updatingAppRef.current = false;
      setUpdatingApp(false);
      setUpdateProgress(0);
      setUpdateError(
        err instanceof Error ? err.message : 'Errore durante l’installazione dell’aggiornamento',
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

  useEffect(() => {
    if (activeTab !== 'songbook') audioRef.current?.pause();
  }, [activeTab]);

  const handleSeekAndPlay = (t: number) => {
    const el = audioRef.current;
    if (!el) return;
    el.currentTime = t;
    setCurrentTime(t);
    el.play().catch(() => {});
  };

  const handleFilePicked = (file: File | null) => {
    setSelectedFile(file);
    if (!file) {
      setCustomTitle('');
      return;
    }
    const stem = file.name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ');
    setCustomTitle(stem);
  };

  const handleStartAnalysis = async () => {
    if (!selectedFile || upload !== null) return;
    setUpload(0);
    setUploadError('');
    try {
      const res = await api.analyzeAudio({
        file: selectedFile,
        progress: setUpload,
        title: customTitle.trim() || undefined,
        language: language === 'auto' ? undefined : language,
        tier: tierOverride === 'auto' ? undefined : tierOverride,
        chordVocabMode: vocabMode,
        snapToleranceMs: snapMs,
        customLyrics: preLyrics.trim() || undefined,
        dialectGlossary: advanced ? dialectGlossary.trim() || undefined : undefined,
        useLrclib: false, // 100% locale di default
        asrEngine,
        neuralBeats:songNeural,
      });
      const initStatus = await api.getJobStatus(res.job_id);
      setActiveJob(initStatus);
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : 'Errore durante l’analisi');
    } finally {
      setUpload(null);
    }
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
    if (!confirm('Eliminare il progetto dal Canzoniere? Perderai testo, accordi e correzioni. Per ricrearli dovrai analizzare di nuovo il brano.')) return;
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
      const res = await api.openProjectInMixer(pid, false, mixerTier);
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

  const isJobRunning =
    activeJob !== null && (activeJob.status === 'queued' || activeJob.status === 'running');

  return (
    <StudioContext.Provider value={settings}>
      <div className="studio text-zinc-100">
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

        <Navigation
          active={activeTab}
          select={setActiveTab}
          sys={sysInfo}
          unsaved={settings.unsaved}
          actions={{
            models: () => setShowModelManager(true),
            setlist: () => setShowSetlistModal(true),
            power: handleManualShutdown,
            version: handleOpenVersionCheck,
          }}
          available={!!updateInfo?.update_available}
        />
        <div className="work">
          <Montage active={activeTab==='montage'} send={(file,target)=>{
            if(target==='mixer'){setMixerHandoff({});setMixerInput(file)}
            else {setBassHandoff(null);setScoreInput(file)}
            setActiveTab(target)
          }}/>
          <ScoreWorkspace
            montageFile={scoreInput}
            active={activeTab === 'scores'}
            handoff={bassHandoff}
            sysInfo={sysInfo}
            shortcuts={!showModelManager && !showSetlistModal && !showLyricsModal && !showUpdateModal}
          />
          <div hidden={activeTab !== 'mixer'} className="h-full min-w-0">
            <MixerConsole
              montageFile={mixerInput}
              active={activeTab === 'mixer'}
              sysInfo={sysInfo}
              songbookProjects={projects}
              externalSessionId={mixerHandoff.sessionId}
              externalJobId={mixerHandoff.jobId}
              onJobStartedInSongbook={handleJobStartedFromMixer}
              onSendBass={(id) => {
                setBassHandoff({ id });
                setActiveTab('scores');
              }}
            />
          </div>
          {activeTab === 'songbook' && (
            <div className={activeProject ? 'editor' : 'landing'}>
              {/* LEFT SIDEBAR: Upload + Options + Live Job + Saved Library */}
              {activeProject && (
                <LibraryToggle
                  module="songbook"
                  title={activeProject.title}
                  busy={isJobRunning || upload !== null}
                />
              )}
              <aside className="flex w-80 shrink-0 flex-col border-r border-zinc-800 bg-surface lg:w-96">
                <div className="workspace-body flex-1 space-y-4 overflow-y-auto p-4">
                  <Heading id="songbook" />
                  <AudioDrop
                    file={selectedFile}
                    change={(f) => {
                      handleFilePicked(f);
                      setUploadError('');
                    }}
                    disabled={isJobRunning || upload !== null}
                    progress={upload}
                  />
                  {uploadError && (
                    <p role="alert" className="text-sm text-red-300">
                      {uploadError}
                    </p>
                  )}
                  {/* 2. Quick Analysis Settings */}
                  <div className="setup space-y-3 rounded-2xl border border-zinc-800 bg-surface p-3.5 text-xs">
                    <div>
                      <label className="mb-1 block font-semibold text-zinc-400">Titolo brano</label>
                      <input
                        aria-label="Titolo brano"
                        value={customTitle}
                        onChange={(e) => setCustomTitle(e.target.value)}
                        placeholder="Nome del file audio"
                        className="w-full rounded-lg border border-zinc-700 bg-surface px-2.5 py-1.5 text-xs text-white focus:border-brand focus:outline-none"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="mb-1 block font-semibold text-zinc-400">
                          Lingua <Info topic="language" />
                        </label>
                        <select
                          aria-label="Lingua"
                          value={language}
                          onChange={(e) => update({ language: e.target.value })}
                          className="w-full rounded-lg border border-zinc-700 bg-surface px-2 py-1.5 text-xs text-white focus:border-brand focus:outline-none"
                        >
                          {LANGUAGES.map((l) => (
                            <option key={l.code} value={l.code}>
                              {l.label}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div>
                        <label className="mb-1 block font-semibold text-zinc-400">
                          Profilo AI <Info topic="tier" />
                        </label>
                        <select
                          aria-label="Profilo AI"
                          title={
                            !advanced
                              ? 'Attiva le impostazioni avanzate per scegliere il modello'
                              : undefined
                          }
                          disabled={!advanced}
                          value={tierOverride}
                          onChange={(e) => update({ songTier: e.target.value as 'auto' | PerformanceTier })}
                          className="w-full rounded-lg border border-zinc-700 bg-surface px-2 py-1.5 text-xs text-white focus:border-brand focus:outline-none"
                        >
                          <option value="auto">
                            Auto ({sysInfo?.tier === 'studio' ? 'STUDIO' : 'PORTABLE'})
                          </option>
                          <option value="studio">Mel-Band RoFormer</option>
                          <option value="portable">Kim Vocal 2</option>
                        </select>
                      </div>
                    </div>

                    <ModelNotice operation="songbook" neural={songNeural} tier={tierOverride} asr={asrEngine} />
                    {advanced && language === 'it-lmo' && asrEngine === 'whisper' && (
                      <div className="rounded-xl border border-brand/30 bg-brand/5 p-2.5">
                        <label className="mb-1 block text-[11px] font-semibold text-brand">
                          Parole dialettali (Whisper) <Info topic="glossary" />
                        </label>
                        <input
                          value={dialectGlossary}
                          onChange={(e) => setDialectGlossary(e.target.value)}
                          placeholder="es. Madunina, minga, nagòt, piscinina, scarpinocc..."
                          className="w-full rounded-lg border border-zinc-700 bg-surface px-2.5 py-1.5 text-xs text-white focus:border-brand focus:outline-none"
                        />
                      </div>
                    )}

                    <button
                      onClick={() => setShowAdvanced((v) => !v)}
                      className="flex w-full items-center justify-between pt-1 text-[11px] font-semibold text-zinc-400 hover:text-white"
                    >
                      <span>{advanced ? 'Parametri e testo manuale' : 'Testo manuale'}</span>
                      {showAdvanced ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                    </button>

                    {showAdvanced && (
                      <div className="space-y-2.5 border-t border-zinc-800 pt-2.5">
                        {advanced && (
                          <>
                            <div>
                              <div className="mb-1 flex justify-between text-[11px]">
                                <span className="text-zinc-400">
                                  Aggancio degli accordi al ritmo <Info topic="snap" />
                                </span>
                                <span className="font-mono text-brand">{snapMs} ms</span>
                              </div>
                              <input
                                aria-label="Aggancio degli accordi al ritmo"
                                type="range"
                                min={50}
                                max={250}
                                step={10}
                                value={snapMs}
                                onChange={(e) => update({ snapMs: Number(e.target.value) })}
                                className="w-full accent-brand"
                              />
                            </div>
                            {language !== 'it-lmo' && asrEngine === 'whisper' && (
                              <div>
                                <label className="mb-1 block text-[11px] text-zinc-400">
                                  Nomi propri e parole dialettali (Whisper) <Info topic="glossary" />
                                </label>
                                <input
                                  value={dialectGlossary}
                                  onChange={(e) => setDialectGlossary(e.target.value)}
                                  placeholder="es. Madunina, minga, nagòt, scarpinocc..."
                                  className="w-full rounded-lg border border-zinc-700 bg-surface px-2.5 py-1.5 text-xs text-white focus:border-brand focus:outline-none"
                                />
                              </div>
                            )}
                          </>
                        )}
                        <div>
                          <label className="mb-1 block text-[11px] text-zinc-400">
                            Testo da allineare (facoltativo) <Info topic="lyrics" />
                          </label>
                          <textarea
                            rows={3}
                            value={preLyrics}
                            onChange={(e) => setPreLyrics(e.target.value)}
                            placeholder="Opzionale: incolla qui il testo della tua band..."
                            className="w-full rounded-lg border border-zinc-700 bg-surface p-2 font-sheet text-[11px] text-white focus:border-brand focus:outline-none"
                          />
                        </div>
                      </div>
                    )}

                    {isJobRunning ? (
                      <CancelJobButton
                        cancelRequested={activeJob?.cancel_requested}
                        onCancel={handleCancelAnalysis}
                      />
                    ) : (
                      <button
                        disabled={!selectedFile || upload !== null}
                        onClick={handleStartAnalysis}
                        className="flex w-full items-center justify-center gap-2 rounded-xl bg-brand py-3 text-sm font-black text-black shadow-lg transition hover:bg-highlight disabled:cursor-not-allowed disabled:opacity-45"
                      >
                        <Sparkles className="h-4 w-4" /> Genera canzoniere
                      </button>
                    )}
                  </div>

                  {activeJob && (
                    <JobProgressCard
                      job={activeJob}
                      steps={PIPELINE_STEPS}
                      onCancel={handleCancelAnalysis}
                    />
                  )}

                  {/* 4. Saved Projects Library */}
                  <div className="saved">
                    <div className="mb-2 flex items-center justify-between text-xs font-bold uppercase tracking-wider text-zinc-400">
                      <span className="flex items-center gap-1.5">
                        <FolderOpen className="h-3.5 w-3.5 text-brand" /> Brani salvati ({projects.length})
                      </span>
                    </div>
                    {projects.length === 0 ? (
                      <p className="rounded-xl border border-zinc-800 bg-surface p-4 text-center text-xs text-zinc-500">
                        Nessun brano salvato. Carica un audio qui sopra per iniziare!
                      </p>
                    ) : (
                      <div className="space-y-1.5">
                        {projects.map((p) => {
                          const selected = activeProject?.project_id === p.project_id;
                          return (
                            <div
                              key={p.project_id}
                              role="button"
                              tabIndex={0}
                              onKeyDown={(e) => {
                                if (e.target === e.currentTarget && e.key === 'Enter')
                                  e.currentTarget.click();
                              }}
                              onClick={() => openProject(p.project_id)}
                              className={`group flex cursor-pointer items-center justify-between rounded-xl border px-3 py-2.5 transition ${
                                selected
                                  ? 'border-brand bg-brand/10'
                                  : 'border-zinc-800 bg-surface hover:border-zinc-600'
                              }`}
                            >
                              <div className="min-w-0 flex-1">
                                <p className="truncate text-xs font-bold text-white">{p.title}</p>
                                <p className="text-[10px] text-zinc-400">
                                  {p.estimated_key} · {Math.round(p.bpm)} BPM · {p.language.toUpperCase()}
                                </p>
                              </div>
                              <div className="flex items-center gap-1 transition">
                                <button
                                  onClick={(e) => handleOpenInMixer(p.project_id, e)}
                                  className="rounded p-1 text-zinc-400 hover:bg-brand/20 hover:text-brand"
                                  title="Apri nel Mixer (6-Stem)"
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
                        onToggleLightMode={() => update({songLight: !lightMode})}
                        onNotationChange={setNotation}
                        onVocabModeChange={(vocabMode) => update({vocabMode})}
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
                ) : null}
              </main>
            </div>
          )}
        </div>

        {/* SHORTCUT FEEDBACK HUD */}
        {shortcutHud && (
          <div className="pointer-events-none fixed bottom-20 left-1/2 z-50 -translate-x-1/2 rounded-full border border-brand/50 bg-black/85 px-4 py-1.5 font-mono text-xs font-bold text-brand shadow-2xl backdrop-blur">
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
            <div className="w-full max-w-sm rounded-2xl border border-zinc-700/80 bg-surface p-6 text-center shadow-2xl">
              <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-brand/15 text-brand">
                <Loader2 className="h-6 w-6 animate-spin" />
              </div>
              <p className="text-sm font-black tracking-tight text-white">Aggiornamento GhePensAI Studio</p>
              <p className="mt-1 text-xs text-zinc-400">{updateStageText}</p>
              <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-brand transition-all duration-200 ease-out"
                  style={{ width: `${Math.round(updateProgress)}%` }}
                />
              </div>
              <p className="mt-2 font-mono text-[11px] font-bold text-brand">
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
        <ModelManagerModal advanced={advanced} open={showModelManager} onClose={() => setShowModelManager(false)} />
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
    </StudioContext.Provider>
  );
}
