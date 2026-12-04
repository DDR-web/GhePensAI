import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './api';
import type { MixerSession, MixerState, StemChannelState } from '../types';

interface StemGraph {
  highpass: BiquadFilterNode;
  warmthShelf: BiquadFilterNode;
  punchPeak: BiquadFilterNode;
  gain: GainNode;
  panner: StereoPannerNode;
  reverbSend: GainNode;
  analyser: AnalyserNode;
}

function dbToLinear(db: number): number {
  if (db <= -59.5) return 0;
  return Math.pow(10, db / 20);
}

/** Genera un impulso riverbero da studio sintetico (Stereo exponential decay) per il monitoraggio real-time. */
function createStudioReverbIR(ctx: AudioContext, seconds = 1.45, decay = 2.6): AudioBuffer {
  const rate = ctx.sampleRate;
  const length = Math.floor(rate * seconds);
  const ir = ctx.createBuffer(2, length, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = ir.getChannelData(ch);
    for (let i = 0; i < length; i++) {
      const env = Math.pow(1 - i / length, decay);
      data[i] = (Math.random() * 2 - 1) * env * 0.45;
    }
  }
  return ir;
}

export function useMultiTrackMixer(
  session: MixerSession | null,
  mixerState: MixerState,
  bypassCompare: boolean
) {
  const [loadingStems, setLoadingStems] = useState(false);
  const [loadProgress, setLoadProgress] = useState(0);
  const [isReady, setIsReady] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [masterVolume, setMasterVolume] = useState(0.92);
  const [levels, setLevels] = useState<Record<string, number>>({});
  const [loadError, setLoadError] = useState<string | null>(null);

  const ctxRef = useRef<AudioContext | null>(null);
  const masterGainRef = useRef<GainNode | null>(null);
  const reverbNodeRef = useRef<ConvolverNode | null>(null);
  const buffersRef = useRef<Record<string, AudioBuffer>>({});
  const dryBuffersRef = useRef<Record<string, AudioBuffer>>({});
  const origBufferRef = useRef<AudioBuffer | null>(null);
  const graphsRef = useRef<Record<string, StemGraph>>({});
  const sourcesRef = useRef<Record<string, AudioBufferSourceNode>>({});
  const origSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const origGainRef = useRef<GainNode | null>(null);
  const stemBusGainRef = useRef<GainNode | null>(null);

  const playStartCtxTimeRef = useRef(0);
  const playOffsetRef = useRef(0);
  const isPlayingRef = useRef(false);
  const rafRef = useRef<number | null>(null);

  const stopSources = useCallback(() => {
    Object.values(sourcesRef.current).forEach((src) => {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // ignore
      }
    });
    sourcesRef.current = {};
    if (origSourceRef.current) {
      try {
        origSourceRef.current.onended = null;
        origSourceRef.current.stop();
        origSourceRef.current.disconnect();
      } catch {
        // ignore
      }
      origSourceRef.current = null;
    }
  }, []);

  const ensureContext = useCallback(() => {
    if (!ctxRef.current) {
      const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();
      const master = ctx.createGain();
      master.gain.value = masterVolume;
      master.connect(ctx.destination);

      const stemBus = ctx.createGain();
      stemBus.gain.value = 1;
      stemBus.connect(master);

      const origGain = ctx.createGain();
      origGain.gain.value = 0;
      origGain.connect(master);

      const convolver = ctx.createConvolver();
      convolver.buffer = createStudioReverbIR(ctx);
      convolver.connect(stemBus);

      ctxRef.current = ctx;
      masterGainRef.current = master;
      stemBusGainRef.current = stemBus;
      origGainRef.current = origGain;
      reverbNodeRef.current = convolver;
    }
    return ctxRef.current;
  }, [masterVolume]);

  // Carica i buffer degli stem (e opzionali stem dereverbed) quando cambia sessione o dereverbed_stems
  const derevKey = session ? Object.keys(session.dereverbed_stems || {}).sort().join(',') : '';
  useEffect(() => {
    stopSources();
    isPlayingRef.current = false;
    setIsPlaying(false);
    setCurrentTime(0);
    playOffsetRef.current = 0;
    setIsReady(false);
    setLoadError(null);
    buffersRef.current = {};
    dryBuffersRef.current = {};
    origBufferRef.current = null;
    graphsRef.current = {};

    if (!session) {
      setDuration(0);
      return;
    }

    let cancelled = false;
    setLoadingStems(true);
    setLoadProgress(0);
    setDuration(session.duration_seconds);

    const loadAll = async () => {
      try {
        const ctx = ensureContext();
        const stemNames = Object.keys(session.stems);
        const derevNames = Object.keys(session.dereverbed_stems || {});
        const totalItems = stemNames.length + derevNames.length + 1;
        let done = 0;

        const fetchDecode = async (url: string): Promise<AudioBuffer | null> => {
          const resp = await fetch(url);
          if (!resp.ok) return null;
          const ab = await resp.arrayBuffer();
          return await ctx.decodeAudioData(ab.slice(0));
        };

        // Carica gli stem principali
        for (const name of stemNames) {
          if (cancelled) return;
          const buf = await fetchDecode(api.getMixerStemUrl(session.session_id, name, false));
          if (buf) buffersRef.current[name] = buf;
          done += 1;
          setLoadProgress(Math.round((done / totalItems) * 100));
        }

        // Carica gli stem dereverbed (se presenti)
        for (const name of derevNames) {
          if (cancelled) return;
          const buf = await fetchDecode(api.getMixerStemUrl(session.session_id, name, true));
          if (buf) dryBuffersRef.current[name] = buf;
          done += 1;
          setLoadProgress(Math.round((done / totalItems) * 100));
        }

        // Carica l'originale per A/B istantaneo
        if (!cancelled) {
          try {
            const origBuf = await fetchDecode(api.getMixerStemUrl(session.session_id, 'original', false));
            if (origBuf) origBufferRef.current = origBuf;
          } catch {
            // opzionale
          }
          done += 1;
          setLoadProgress(100);
        }

        if (cancelled) return;

        // Costruisci il grafo WebAudio per ogni stem
        const stemBus = stemBusGainRef.current!;
        const revNode = reverbNodeRef.current!;
        let maxDur = session.duration_seconds;

        for (const name of Object.keys(buffersRef.current)) {
          maxDur = Math.max(maxDur, buffersRef.current[name].duration);
          const hp = ctx.createBiquadFilter();
          hp.type = 'highpass';
          hp.frequency.value = name === 'bass' || name === 'drums' ? 35 : 80;

          const warmth = ctx.createBiquadFilter();
          warmth.type = 'lowshelf';
          warmth.frequency.value = name === 'bass' || name === 'drums' ? 140 : 210;
          warmth.gain.value = 0;

          const punch = ctx.createBiquadFilter();
          punch.type = 'peaking';
          punch.frequency.value =
            name === 'vocals' ? 3200 : name === 'bass' ? 900 : name === 'drums' ? 3800 : 2300;
          punch.Q.value = 1.1;
          punch.gain.value = 0;

          const gain = ctx.createGain();
          gain.gain.value = 1;

          const panner = ctx.createStereoPanner();
          panner.pan.value = 0;

          const reverbSend = ctx.createGain();
          reverbSend.gain.value = 0;

          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;

          hp.connect(warmth);
          warmth.connect(punch);
          punch.connect(gain);
          gain.connect(panner);
          panner.connect(analyser);
          analyser.connect(stemBus);
          panner.connect(reverbSend);
          reverbSend.connect(revNode);

          graphsRef.current[name] = {
            highpass: hp,
            warmthShelf: warmth,
            punchPeak: punch,
            gain,
            panner,
            reverbSend,
            analyser,
          };
        }

        setDuration(maxDur);
        setIsReady(true);
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Errore caricamento tracce audio');
        }
      } finally {
        if (!cancelled) setLoadingStems(false);
      }
    };

    loadAll();
    return () => {
      cancelled = true;
    };
  }, [session?.session_id, derevKey, ensureContext, stopSources]);

  // Applica in tempo reale (<1ms) fader, pan, mute, solo, macro-manopole e A/B bypass
  useEffect(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;
    const now = ctx.currentTime;

    if (masterGainRef.current) {
      masterGainRef.current.gain.setTargetAtTime(masterVolume, now, 0.015);
    }
    if (stemBusGainRef.current && origGainRef.current) {
      const hasOrig = Boolean(origBufferRef.current);
      const useOrig = bypassCompare && hasOrig;
      stemBusGainRef.current.gain.setTargetAtTime(useOrig ? 0 : 1, now, 0.02);
      origGainRef.current.gain.setTargetAtTime(useOrig ? 1 : 0, now, 0.02);
    }

    const channels = mixerState.channels || {};
    const anySolo = Object.values(channels).some((ch) => ch.solo && !ch.mute);

    for (const [name, graph] of Object.entries(graphsRef.current)) {
      const ch: StemChannelState = channels[name] || {
        stem_name: name,
        volume_db: 0,
        pan: 0,
        mute: false,
        solo: false,
        warmth: 0,
        punch: 0,
        space: 0,
        dereverb: false,
      };

      const audible = !ch.mute && (!anySolo || ch.solo);
      const targetGain = audible ? dbToLinear(ch.volume_db) : 0;
      graph.gain.gain.setTargetAtTime(targetGain, now, 0.015);
      graph.panner.pan.setTargetAtTime(Math.max(-1, Math.min(1, ch.pan)), now, 0.015);

      // Room cleanup highpass
      const hpFreq = mixerState.room_cleanup
        ? name === 'bass' || name === 'drums'
          ? 38
          : 85
        : 20;
      graph.highpass.frequency.setTargetAtTime(hpFreq, now, 0.02);

      // 3 Macro-Manopole Umane (real-time monitor approximation of Pedalboard DSP)
      graph.warmthShelf.gain.setTargetAtTime((ch.warmth / 100) * 6.0, now, 0.02);
      graph.punchPeak.gain.setTargetAtTime((ch.punch / 100) * 5.0, now, 0.02);
      graph.reverbSend.gain.setTargetAtTime(audible ? (ch.space / 100) * 0.42 : 0, now, 0.02);
    }
  }, [mixerState, masterVolume, bypassCompare, isReady]);

  const startPlaybackAt = useCallback(
    async (offsetSec: number) => {
      if (!isReady) return;
      const ctx = ensureContext();
      if (ctx.state === 'suspended') {
        await ctx.resume();
      }
      stopSources();

      const safeOffset = Math.max(0, Math.min(offsetSec, Math.max(0, duration - 0.05)));
      const startWhen = ctx.currentTime + 0.03;
      const channels = mixerState.channels || {};
      let firstSource: AudioBufferSourceNode | null = null;

      for (const [name, rawBuf] of Object.entries(buffersRef.current)) {
        const graph = graphsRef.current[name];
        if (!graph) continue;
        const ch = channels[name];
        const useDry = Boolean(ch?.dereverb && dryBuffersRef.current[name]);
        const buf = useDry ? dryBuffersRef.current[name] : rawBuf;

        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(graph.highpass);
        src.start(startWhen, Math.min(safeOffset, Math.max(0, buf.duration - 0.01)));
        sourcesRef.current[name] = src;
        if (!firstSource) firstSource = src;
      }

      if (origBufferRef.current && origGainRef.current) {
        const oSrc = ctx.createBufferSource();
        oSrc.buffer = origBufferRef.current;
        oSrc.connect(origGainRef.current);
        oSrc.start(startWhen, Math.min(safeOffset, Math.max(0, origBufferRef.current.duration - 0.01)));
        origSourceRef.current = oSrc;
      }

      if (firstSource) {
        firstSource.onended = () => {
          if (isPlayingRef.current) {
            isPlayingRef.current = false;
            playOffsetRef.current = 0;
            setIsPlaying(false);
            setCurrentTime(0);
          }
        };
      }

      playStartCtxTimeRef.current = startWhen;
      playOffsetRef.current = safeOffset;
      isPlayingRef.current = true;
      setIsPlaying(true);
      setCurrentTime(safeOffset);
    },
    [isReady, ensureContext, stopSources, duration, mixerState.channels]
  );

  // Se l'utente attiva/disattiva dereverb di un canale durante la riproduzione, riallinea il buffer live!
  const activeDerevSig = Object.entries(mixerState.channels || {})
    .map(([k, v]) => `${k}:${v.dereverb ? 1 : 0}`)
    .sort()
    .join('|');
  const prevDerevSigRef = useRef(activeDerevSig);
  useEffect(() => {
    if (prevDerevSigRef.current !== activeDerevSig) {
      prevDerevSigRef.current = activeDerevSig;
      if (isPlayingRef.current && ctxRef.current) {
        const elapsed = Math.max(0, ctxRef.current.currentTime - playStartCtxTimeRef.current);
        startPlaybackAt(playOffsetRef.current + elapsed);
      }
    }
  }, [activeDerevSig, startPlaybackAt]);

  const pause = useCallback(() => {
    if (ctxRef.current && isPlayingRef.current) {
      const elapsed = Math.max(0, ctxRef.current.currentTime - playStartCtxTimeRef.current);
      playOffsetRef.current = Math.min(duration, playOffsetRef.current + elapsed);
      setCurrentTime(playOffsetRef.current);
    }
    stopSources();
    isPlayingRef.current = false;
    setIsPlaying(false);
  }, [duration, stopSources]);

  const togglePlay = useCallback(() => {
    if (isPlayingRef.current) {
      pause();
    } else {
      startPlaybackAt(playOffsetRef.current);
    }
  }, [pause, startPlaybackAt]);

  const seek = useCallback(
    (t: number) => {
      const clamped = Math.max(0, Math.min(t, duration));
      playOffsetRef.current = clamped;
      setCurrentTime(clamped);
      if (isPlayingRef.current) {
        startPlaybackAt(clamped);
      }
    },
    [duration, startPlaybackAt]
  );

  // RAF loop per playhead & VU meter live sui 6 canali
  useEffect(() => {
    if (!isPlaying) {
      setLevels({});
      return;
    }
    const scratch = new Uint8Array(128);
    const tick = () => {
      if (!isPlayingRef.current || !ctxRef.current) return;
      const elapsed = Math.max(0, ctxRef.current.currentTime - playStartCtxTimeRef.current);
      const pos = Math.min(duration, playOffsetRef.current + elapsed);
      setCurrentTime(pos);

      const nextLevels: Record<string, number> = {};
      for (const [name, graph] of Object.entries(graphsRef.current)) {
        graph.analyser.getByteTimeDomainData(scratch);
        let peak = 0;
        for (let i = 0; i < scratch.length; i++) {
          const v = Math.abs((scratch[i] - 128) / 128);
          if (v > peak) peak = v;
        }
        nextLevels[name] = Math.min(1, peak * 2.2);
      }
      setLevels(nextLevels);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying, duration]);

  // Cleanup su unmount
  useEffect(() => {
    return () => {
      stopSources();
      if (ctxRef.current) {
        ctxRef.current.close().catch(() => {});
        ctxRef.current = null;
      }
    };
  }, [stopSources]);

  return {
    loadingStems,
    loadProgress,
    loadError,
    isReady,
    isPlaying,
    currentTime,
    duration,
    masterVolume,
    levels,
    setMasterVolume,
    togglePlay,
    pause,
    seek,
  };
}
