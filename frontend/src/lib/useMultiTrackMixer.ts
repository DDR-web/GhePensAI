import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './api';
import type { MixerSession, MixerState, ReverbType, StemChannelState } from '../types';

interface StemGraph {
  inputNode: AudioNode;
  gateWorklet: AudioWorkletNode | null;
  highpass: BiquadFilterNode;
  warmthLow: BiquadFilterNode;
  warmthHigh: BiquadFilterNode;
  warmthShaper: WaveShaperNode | null;
  punchPeak: BiquadFilterNode;
  punchComp: DynamicsCompressorNode;
  punchMakeup: GainNode;
  gain: GainNode;
  limiter: DynamicsCompressorNode;
  panner: StereoPannerNode;
  roomSend: GainNode;
  hallSend: GainNode;
  churchSend: GainNode;
  analyser: AnalyserNode;
}

function dbToLinear(db: number): number {
  if (db <= -59.5) return 0;
  return Math.pow(10, db / 20);
}

/** Curva di saturazione valvolare dolce per Macro Calore (non applicata sul Basso). */
function makeTubeCurve(amount: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const curve = new Float32Array(new ArrayBuffer(n * 4));
  const drive = 1 + amount * 3.2;
  const norm = Math.tanh(drive);
  for (let i = 0; i < n; i++) {
    const x = (i * 2) / (n - 1) - 1;
    curve[i] = amount < 0.02 ? x : Math.tanh(x * drive) / norm;
  }
  return curve;
}

/** Genera impulsi stereo distinti per i 3 riverberi: Stanza, Sala, Chiesa. */
function createReverbIR(ctx: AudioContext, kind: ReverbType): AudioBuffer {
  const rate = ctx.sampleRate;
  const spec =
    kind === 'room'
      ? { seconds: 0.75, decay: 3.9, preDelayMs: 0, gain: 0.55, brightness: 0.45 }
      : kind === 'hall'
      ? { seconds: 2.2, decay: 2.35, preDelayMs: 22, gain: 0.65, brightness: 0.72 }
      : { seconds: 4.8, decay: 1.55, preDelayMs: 45, gain: 0.78, brightness: 0.92 };

  const length = Math.floor(rate * spec.seconds);
  const preSamples = Math.floor((spec.preDelayMs / 1000) * rate);
  const ir = ctx.createBuffer(2, length, rate);

  for (let ch = 0; ch < 2; ch++) {
    const data = ir.getChannelData(ch);
    let lp = 0;
    const alpha = spec.brightness;
    for (let i = 0; i < length; i++) {
      if (i < preSamples) {
        data[i] = 0;
        continue;
      }
      const pos = (i - preSamples) / Math.max(1, length - preSamples);
      const env = Math.pow(1 - pos, spec.decay);
      const white = Math.random() * 2 - 1;
      lp = lp + alpha * (white - lp);
      // Early reflection spike per realismo stanza/sala
      const early = i === preSamples + Math.floor(rate * (0.011 + ch * 0.004)) ? 0.55 : 0;
      data[i] = (lp * env * spec.gain) + early;
    }
  }
  return ir;
}

/** Inline AudioWorkletProcessor per Noise Gate reale (2ms attack, 35ms hold, 95ms release, ratio 8:1). */
const NOISE_GATE_WORKLET_CODE = `
class GhePensAINoiseGateProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: 'thresholdDb', defaultValue: -70, minValue: -70, maxValue: -12, automationRate: 'k-rate' }
    ];
  }
  constructor() {
    super();
    this._env = 0;
    this._gain = 1;
    this._holdSamples = 0;
    this._reportCounter = 0;
    this._lastOpen = true;
  }
  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];
    if (!input || !output || input.length === 0) return true;

    const threshDb = parameters.thresholdDb[0];
    const bypassed = threshDb <= -69.5;
    const threshLin = Math.pow(10, threshDb / 20);
    const sr = sampleRate || 44100;
    const atkCoeff = Math.exp(-1 / (0.002 * sr));
    const relCoeff = Math.exp(-1 / (0.095 * sr));
    const holdLimit = Math.floor(0.035 * sr);

    const nCh = Math.min(input.length, output.length);
    const nFrames = input[0].length;

    if (bypassed) {
      for (let c = 0; c < nCh; c++) output[c].set(input[c]);
      this._gain = 1;
      if (!this._lastOpen) {
        this._lastOpen = true;
        this.port.postMessage({ open: true });
      }
      return true;
    }

    let isOpenNow = this._lastOpen;
    for (let i = 0; i < nFrames; i++) {
      let peak = 0;
      for (let c = 0; c < nCh; c++) {
        const a = Math.abs(input[c][i]);
        if (a > peak) peak = a;
      }
      if (peak > this._env) {
        this._env = atkCoeff * this._env + (1 - atkCoeff) * peak;
      } else {
        this._env = relCoeff * this._env + (1 - relCoeff) * peak;
      }

      let targetGain = 1.0;
      if (this._env >= threshLin) {
        this._holdSamples = holdLimit;
        targetGain = 1.0;
        isOpenNow = true;
      } else if (this._holdSamples > 0) {
        this._holdSamples--;
        targetGain = 1.0;
        isOpenNow = true;
      } else {
        // Ratio 8:1 sotto soglia -> attenuazione netta del ronzio
        const ratio = this._env / Math.max(threshLin, 1e-6);
        targetGain = Math.max(0.015, Math.pow(ratio, 7.0));
        isOpenNow = false;
      }

      const gCoeff = targetGain > this._gain ? atkCoeff : relCoeff;
      this._gain = gCoeff * this._gain + (1 - gCoeff) * targetGain;

      for (let c = 0; c < nCh; c++) {
        output[c][i] = input[c][i] * this._gain;
      }
    }

    this._reportCounter += nFrames;
    if (this._reportCounter >= Math.floor(sr * 0.05) || isOpenNow !== this._lastOpen) {
      this._reportCounter = 0;
      this._lastOpen = isOpenNow;
      this.port.postMessage({ open: isOpenNow });
    }
    return true;
  }
}
registerProcessor('ghepensai-noise-gate', GhePensAINoiseGateProcessor);
`;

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
  const [gateOpen, setGateOpen] = useState<Record<string, boolean>>({});
  const [loadError, setLoadError] = useState<string | null>(null);

  const ctxRef = useRef<AudioContext | null>(null);
  const workletReadyRef = useRef<boolean>(false);
  const masterGainRef = useRef<GainNode | null>(null);
  const masterLimiterRef = useRef<DynamicsCompressorNode | null>(null);
  const reverbNodesRef = useRef<Record<ReverbType, ConvolverNode> | null>(null);
  const buffersRef = useRef<Record<string, AudioBuffer>>({});
  const dryBuffersRef = useRef<Record<string, AudioBuffer>>({});
  const origBufferRef = useRef<AudioBuffer | null>(null);
  const graphsRef = useRef<Record<string, StemGraph>>({});
  const sourcesRef = useRef<Record<string, AudioBufferSourceNode>>({});
  const origSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const origGainRef = useRef<GainNode | null>(null);
  const stemBusGainRef = useRef<GainNode | null>(null);
  const gateStatusRef = useRef<Record<string, boolean>>({});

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

  const ensureContext = useCallback(async () => {
    if (!ctxRef.current) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const ctx = new AudioCtx();

      const master = ctx.createGain();
      master.gain.value = masterVolume;
      master.connect(ctx.destination);

      // Master brickwall anti-clipping limiter (-1.0 dBFS, ratio 20:1)
      const masterLimiter = ctx.createDynamicsCompressor();
      masterLimiter.threshold.value = -1.0;
      masterLimiter.knee.value = 1.5;
      masterLimiter.ratio.value = 20;
      masterLimiter.attack.value = 0.002;
      masterLimiter.release.value = 0.08;
      masterLimiter.connect(master);

      const stemBus = ctx.createGain();
      stemBus.gain.value = 1;
      stemBus.connect(masterLimiter);

      const origGain = ctx.createGain();
      origGain.gain.value = 0;
      origGain.connect(master);

      // 3 distinct parallel stereo ConvolverNode reverb buses
      const roomConv = ctx.createConvolver();
      roomConv.buffer = createReverbIR(ctx, 'room');
      roomConv.connect(stemBus);

      const hallConv = ctx.createConvolver();
      hallConv.buffer = createReverbIR(ctx, 'hall');
      hallConv.connect(stemBus);

      const churchConv = ctx.createConvolver();
      churchConv.buffer = createReverbIR(ctx, 'church');
      churchConv.connect(stemBus);

      ctxRef.current = ctx;
      masterGainRef.current = master;
      masterLimiterRef.current = masterLimiter;
      stemBusGainRef.current = stemBus;
      origGainRef.current = origGain;
      reverbNodesRef.current = { room: roomConv, hall: hallConv, church: churchConv };

      // Carica il Noise Gate AudioWorklet inline via Blob URL
      if (ctx.audioWorklet) {
        try {
          const blob = new Blob([NOISE_GATE_WORKLET_CODE], { type: 'application/javascript' });
          const url = URL.createObjectURL(blob);
          await ctx.audioWorklet.addModule(url);
          URL.revokeObjectURL(url);
          workletReadyRef.current = true;
        } catch {
          workletReadyRef.current = false;
        }
      }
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
    gateStatusRef.current = {};
    setGateOpen({});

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
        const ctx = await ensureContext();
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

        for (const name of stemNames) {
          if (cancelled) return;
          const buf = await fetchDecode(api.getMixerStemUrl(session.session_id, name, false));
          if (buf) buffersRef.current[name] = buf;
          done += 1;
          setLoadProgress(Math.round((done / totalItems) * 100));
        }

        for (const name of derevNames) {
          if (cancelled) return;
          const buf = await fetchDecode(api.getMixerStemUrl(session.session_id, name, true));
          if (buf) dryBuffersRef.current[name] = buf;
          done += 1;
          setLoadProgress(Math.round((done / totalItems) * 100));
        }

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

        const stemBus = stemBusGainRef.current!;
        const revNodes = reverbNodesRef.current!;
        let maxDur = session.duration_seconds;

        for (const name of Object.keys(buffersRef.current)) {
          maxDur = Math.max(maxDur, buffersRef.current[name].duration);

          // 1. Noise Gate Worklet (o GainNode passthrough di fallback)
          let gateWorklet: AudioWorkletNode | null = null;
          let inputNode: AudioNode;
          if (workletReadyRef.current) {
            try {
              gateWorklet = new AudioWorkletNode(ctx, 'ghepensai-noise-gate');
              gateWorklet.port.onmessage = (ev: MessageEvent<{ open: boolean }>) => {
                gateStatusRef.current[name] = Boolean(ev.data?.open);
              };
              inputNode = gateWorklet;
            } catch {
              gateWorklet = null;
              inputNode = ctx.createGain();
            }
          } else {
            inputNode = ctx.createGain();
          }

          // 2. Highpass anti-rimbombo / sub-sonico 32Hz fisso sul Basso
          const hp = ctx.createBiquadFilter();
          hp.type = 'highpass';
          hp.frequency.value = name === 'bass' ? 32 : name === 'drums' ? 38 : 20;

          // 3. Macro Calore: LowShelf + HighShelf + Tube WaveShaper (MAI sul basso!)
          const warmthLow = ctx.createBiquadFilter();
          warmthLow.type = 'lowshelf';
          warmthLow.frequency.value = name === 'bass' || name === 'drums' ? 120 : 210;
          warmthLow.gain.value = 0;

          const warmthHigh = ctx.createBiquadFilter();
          warmthHigh.type = 'highshelf';
          warmthHigh.frequency.value = 8500;
          warmthHigh.gain.value = 0;

          const warmthShaper = name === 'bass' ? null : ctx.createWaveShaper();
          if (warmthShaper) {
            warmthShaper.curve = makeTubeCurve(0);
            warmthShaper.oversample = '2x';
          }

          // 4. Macro Spinta: Presence Peak + Real DynamicsCompressor + Makeup Gain
          const punchPeak = ctx.createBiquadFilter();
          punchPeak.type = 'peaking';
          punchPeak.frequency.value =
            name === 'vocals' ? 3200 : name === 'bass' ? 850 : name === 'drums' ? 3800 : 2200;
          punchPeak.Q.value = 1.1;
          punchPeak.gain.value = 0;

          const punchComp = ctx.createDynamicsCompressor();
          punchComp.threshold.value = -6;
          punchComp.knee.value = 8;
          punchComp.ratio.value = 1.0;
          punchComp.attack.value = name === 'drums' ? 0.006 : 0.012;
          punchComp.release.value = 0.1;

          const punchMakeup = ctx.createGain();
          punchMakeup.gain.value = 1.0;

          // 5. Channel Gain + Anti-Clipping Limiter (protegge il Basso fino a +12 dB!)
          const gain = ctx.createGain();
          gain.gain.value = 1;

          const limiter = ctx.createDynamicsCompressor();
          limiter.threshold.value = name === 'bass' ? -2.0 : -1.5;
          limiter.knee.value = name === 'bass' ? 4.0 : 1.5;
          limiter.ratio.value = 18;
          limiter.attack.value = 0.002;
          limiter.release.value = name === 'bass' ? 0.09 : 0.06;

          const panner = ctx.createStereoPanner();
          panner.pan.value = 0;

          // 6. 3 Parallel Reverb Sends (Stanza, Sala, Chiesa)
          const roomSend = ctx.createGain();
          roomSend.gain.value = 0;
          const hallSend = ctx.createGain();
          hallSend.gain.value = 0;
          const churchSend = ctx.createGain();
          churchSend.gain.value = 0;

          const analyser = ctx.createAnalyser();
          analyser.fftSize = 256;

          // Wiring catena audio completa
          inputNode.connect(hp);
          hp.connect(warmthLow);
          warmthLow.connect(warmthHigh);
          if (warmthShaper) {
            warmthHigh.connect(warmthShaper);
            warmthShaper.connect(punchPeak);
          } else {
            warmthHigh.connect(punchPeak);
          }
          punchPeak.connect(punchComp);
          punchComp.connect(punchMakeup);
          punchMakeup.connect(gain);
          gain.connect(limiter);
          limiter.connect(panner);
          panner.connect(analyser);
          analyser.connect(stemBus);

          panner.connect(roomSend);
          roomSend.connect(revNodes.room);
          panner.connect(hallSend);
          hallSend.connect(revNodes.hall);
          panner.connect(churchSend);
          churchSend.connect(revNodes.church);

          graphsRef.current[name] = {
            inputNode,
            gateWorklet,
            highpass: hp,
            warmthLow,
            warmthHigh,
            warmthShaper,
            punchPeak,
            punchComp,
            punchMakeup,
            gain,
            limiter,
            panner,
            roomSend,
            hallSend,
            churchSend,
            analyser,
          };
          gateStatusRef.current[name] = true;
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

  // Applica in tempo reale (<1ms) fader, pan, mute, solo, Noise Gate, macro DSP e 3 riverberi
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
        reverb_type: 'room',
        gate_threshold_db: -70,
        dereverb: false,
      };

      const audible = !ch.mute && (!anySolo || ch.solo);
      const targetGain = audible ? dbToLinear(ch.volume_db) : 0;
      graph.gain.gain.setTargetAtTime(targetGain, now, 0.015);
      graph.panner.pan.setTargetAtTime(Math.max(-1, Math.min(1, ch.pan)), now, 0.015);

      // Noise Gate threshold (esplicito oppure automatico da room_cleanup)
      const explicitGate = typeof ch.gate_threshold_db === 'number' ? ch.gate_threshold_db : -70;
      const effectiveGate =
        explicitGate > -69.0
          ? explicitGate
          : mixerState.room_cleanup && (name === 'vocals' || name === 'guitar' || name === 'bass' || name === 'drums')
          ? name === 'vocals'
            ? -42
            : -46
          : -70;
      if (graph.gateWorklet) {
        const param = graph.gateWorklet.parameters.get('thresholdDb');
        if (param) param.setTargetAtTime(effectiveGate, now, 0.015);
      }

      // Highpass: sempre 32 Hz sub-sonico sul basso, 38/85 Hz con room_cleanup
      const hpFreq =
        name === 'bass'
          ? 32
          : mixerState.room_cleanup
          ? name === 'drums'
            ? 38
            : 85
          : 20;
      graph.highpass.frequency.setTargetAtTime(hpFreq, now, 0.02);

      // Macro 1: Calore / Corpo (ben udibile)
      const wNorm = Math.max(0, Math.min(1, ch.warmth / 100));
      graph.warmthLow.gain.setTargetAtTime(wNorm * 8.5, now, 0.02);
      graph.warmthHigh.gain.setTargetAtTime(-wNorm * 3.5, now, 0.02);
      if (graph.warmthShaper) {
        graph.warmthShaper.curve = makeTubeCurve(wNorm);
      }

      // Macro 2: Spinta / Presenza (Peak + Compressore reale + Makeup Gain)
      const pNorm = Math.max(0, Math.min(1, ch.punch / 100));
      graph.punchPeak.gain.setTargetAtTime(pNorm * 6.5, now, 0.02);
      graph.punchComp.threshold.setTargetAtTime(pNorm > 0.01 ? -12 - pNorm * 18 : -2, now, 0.02);
      graph.punchComp.ratio.setTargetAtTime(pNorm > 0.01 ? 1.8 + pNorm * 3.7 : 1.0, now, 0.02);
      graph.punchMakeup.gain.setTargetAtTime(dbToLinear(pNorm * 3.0), now, 0.02);

      // Macro 3: Spazio / Ambiente (3 riverberi distinti: Stanza / Sala / Chiesa)
      const sNorm = audible ? Math.max(0, Math.min(1, ch.space / 100)) : 0;
      const revType: ReverbType = ch.reverb_type || 'room';
      graph.roomSend.gain.setTargetAtTime(revType === 'room' ? sNorm * 0.65 : 0, now, 0.02);
      graph.hallSend.gain.setTargetAtTime(revType === 'hall' ? sNorm * 0.78 : 0, now, 0.02);
      graph.churchSend.gain.setTargetAtTime(revType === 'church' ? sNorm * 0.90 : 0, now, 0.02);
    }
  }, [mixerState, masterVolume, bypassCompare, isReady]);

  const startPlaybackAt = useCallback(
    async (offsetSec: number) => {
      if (!isReady) return;
      const ctx = await ensureContext();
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
        src.connect(graph.inputNode);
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

  const seekBy = useCallback(
    (deltaSec: number) => {
      const livePos =
        isPlayingRef.current && ctxRef.current
          ? playOffsetRef.current + Math.max(0, ctxRef.current.currentTime - playStartCtxTimeRef.current)
          : playOffsetRef.current;
      seek(livePos + deltaSec);
    },
    [seek]
  );

  // RAF loop per playhead, VU meter & stato Noise Gate live sui 6 canali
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
      setGateOpen({ ...gateStatusRef.current });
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
    gateOpen,
    setMasterVolume,
    togglePlay,
    pause,
    seek,
    seekBy,
  };
}
