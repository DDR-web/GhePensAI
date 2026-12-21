import type {
  AsrEngine,
  PerformanceTier,
  BassScore,
  ScoreSummary,
  JobStatus,
  MixerAudioFormat,
  MixerPreset,
  MixerSession,
  MixerSessionSummary,
  MixerState,
  ModelItem,
  NotationMode,
  ProjectSummary,
  SongProject,
  SystemInfo,
  UpdateApplyResult,
  UpdateCheckInfo,
  VocabMode,
} from '../types';

export async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

function upload<T>(url: string, body: FormData, progress: (n: number) => void): Promise<T> {
  return new Promise((resolve, reject) => {
    const req = new XMLHttpRequest();
    req.open('POST', url);
    req.responseType = 'json';
    req.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(Math.round((e.loaded * 100) / e.total));
    };
    req.onerror = () => reject(Error('Connessione al server locale interrotta.'));
    req.onload = () =>
      req.status >= 200 && req.status < 300 && req.response
        ? resolve(req.response)
        : reject(Error(req.response?.detail || 'Caricamento non riuscito.'));
    req.send(body);
  });
}

export const api = {
  getSystemInfo(): Promise<SystemInfo> {
    return apiJson<SystemInfo>('/api/system/info');
  },

  checkForUpdates(force = false): Promise<UpdateCheckInfo> {
    return apiJson<UpdateCheckInfo>(`/api/system/update-check?force=${force ? 'true' : 'false'}`);
  },

  applyUpdate(): Promise<UpdateApplyResult> {
    return apiJson<UpdateApplyResult>('/api/system/update-apply', { method: 'POST' });
  },

  modelPlan(operation: string, tier: string, dereverb: boolean, asr: string, neural=true) {
    const query = new URLSearchParams({ operation, tier, dereverb: String(dereverb), asr, neural_beats:String(neural) });
    return apiJson<{ models: ModelItem[] }>(`/api/models/plan?${query}`);
  },

  transcribeBass(body: FormData, progress: (n: number) => void) {
    return upload<{ job_id: string; score_id: string }>('/api/scores/transcribe', body, progress);
  },
  listScores() {
    return apiJson<{ scores: ScoreSummary[] }>('/api/scores');
  },
  getScore(id: string) {
    return apiJson<BassScore>(`/api/scores/${encodeURIComponent(id)}`);
  },
  deleteScore(id: string) {
    return apiJson(`/api/scores/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },

  listModels(): Promise<{ models: ModelItem[]; downloads?: JobStatus[] }> {
    return apiJson<{ models: ModelItem[] }>('/api/models');
  },

  downloadModel(modelId: string): Promise<{ job_id: string; model_id: string }> {
    return apiJson(`/api/models/${encodeURIComponent(modelId)}/download`, { method: 'POST' });
  },

  deleteModel(modelId: string): Promise<{ model_id: string; deleted: boolean }> {
    return apiJson(`/api/models/${encodeURIComponent(modelId)}`, { method: 'DELETE' });
  },

  listProjects(): Promise<{ projects: ProjectSummary[] }> {
    return apiJson<{ projects: ProjectSummary[] }>('/api/projects');
  },

  getProject(projectId: string): Promise<SongProject> {
    return apiJson<SongProject>(`/api/projects/${encodeURIComponent(projectId)}`);
  },

  deleteProject(projectId: string): Promise<{ deleted: boolean }> {
    return apiJson(`/api/projects/${encodeURIComponent(projectId)}`, { method: 'DELETE' });
  },

  async analyzeAudio(params: {
    file: File;
    progress: (n: number) => void;
    title?: string;
    language?: string;
    tier?: string;
    chordVocabMode: VocabMode;
    snapToleranceMs: number;
    customLyrics?: string;
    dialectGlossary?: string;
    useLrclib: boolean;
    asrEngine?: AsrEngine;
    neuralBeats:boolean;
  }): Promise<{ job_id: string; project_id: string }> {
    const fd = new FormData();
    fd.append('file', params.file);
    if (params.title) fd.append('title', params.title);
    if (params.language) fd.append('language', params.language);
    if (params.tier) fd.append('tier', params.tier);
    fd.append('chord_vocab_mode', params.chordVocabMode);
    fd.append('snap_tolerance_ms', String(params.snapToleranceMs));
    if (params.customLyrics?.trim()) fd.append('custom_lyrics', params.customLyrics.trim());
    if (params.dialectGlossary?.trim()) fd.append('dialect_glossary', params.dialectGlossary.trim());
    fd.append('use_lrclib', String(params.useLrclib));
    fd.append('neural_beats', String(params.neuralBeats));
    if (params.asrEngine) fd.append('asr_engine', params.asrEngine);

    return upload('/api/projects/analyze', fd, params.progress);
  },

  getJobStatus(jobId: string): Promise<JobStatus> {
    return apiJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  cancelJob(jobId: string): Promise<JobStatus> {
    return apiJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    });
  },

  patchChord(
    projectId: string,
    payload: {
      chord_id: string;
      new_label?: string;
      new_char_position?: number;
      delete?: boolean;
    },
  ): Promise<SongProject> {
    return apiJson<SongProject>(`/api/projects/${encodeURIComponent(projectId)}/chord`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },

  realignLyrics(projectId: string, customLyrics: string): Promise<SongProject> {
    return apiJson<SongProject>(`/api/projects/${encodeURIComponent(projectId)}/realign-lyrics`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ custom_lyrics: customLyrics }),
    });
  },

  fetchLrclib(projectId: string, query?: string): Promise<SongProject> {
    return apiJson<SongProject>(`/api/projects/${encodeURIComponent(projectId)}/fetch-lrclib`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query || null }),
    });
  },

  getAudioUrl(projectId: string, stem: 'original' | 'vocals' | 'instrumental'): string {
    return `/api/projects/${encodeURIComponent(projectId)}/audio/${stem}`;
  },

  getExportUrl(
    projectId: string,
    fmt: 'pdf' | 'md' | 'cho',
    opts: { notation: NotationMode; semitones: number; vocabMode: VocabMode },
  ): string {
    const q = new URLSearchParams({
      notation: opts.notation,
      semitones: String(opts.semitones),
      vocab_mode: opts.vocabMode,
    });
    return `/api/projects/${encodeURIComponent(projectId)}/export/${fmt}?${q.toString()}`;
  },

  async compileSetlist(payload: {
    project_ids: string[];
    title: string;
    artist_name?: string;
    notation: NotationMode;
    vocab_mode: VocabMode;
  }): Promise<Blob> {
    const resp = await fetch('/api/setlist/compile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const d = await resp.json();
        if (d?.detail) msg = String(d.detail);
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return resp.blob();
  },

  // ── Mixer API ─────────────────────────────────────────

  listMixerPresets(): Promise<{ presets: MixerPreset[] }> {
    return apiJson<{ presets: MixerPreset[] }>('/api/mixer/presets');
  },

  listMixerSessions(): Promise<{ sessions: MixerSessionSummary[] }> {
    return apiJson<{ sessions: MixerSessionSummary[] }>('/api/mixer/sessions');
  },

  getMixerSession(sessionId: string): Promise<MixerSession> {
    return apiJson<MixerSession>(`/api/mixer/sessions/${encodeURIComponent(sessionId)}`);
  },

  deleteMixerSession(sessionId: string): Promise<{ deleted: boolean }> {
    return apiJson(`/api/mixer/sessions/${encodeURIComponent(sessionId)}`, { method: 'DELETE' });
  },

  async separateMixerAudio(params: {
    file: File;
    progress: (n: number) => void;
    title?: string;
    tier?: string;
    autoDereverb: boolean;
    preset?: string;
  }): Promise<{ job_id: string; session_id: string }> {
    const fd = new FormData();
    fd.append('file', params.file);
    if (params.title) fd.append('title', params.title);
    if (params.tier) fd.append('tier', params.tier);
    fd.append('auto_dereverb', String(params.autoDereverb));
    if (params.preset) fd.append('preset', params.preset);
    return upload('/api/mixer/separate', fd, params.progress);
  },

  openProjectInMixer(
    projectId: string,
    autoDereverb = false,
    tier?: string,
  ): Promise<{ job_id: string; session_id: string }> {
    return apiJson(
      `/api/mixer/from-project/${encodeURIComponent(projectId)}?auto_dereverb=${autoDereverb}${tier ? `&tier=${tier}` : ''}`,
      { method: 'POST' },
    );
  },

  saveMixerState(sessionId: string, state: MixerState): Promise<MixerSession> {
    return apiJson<MixerSession>(`/api/mixer/sessions/${encodeURIComponent(sessionId)}/state`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state),
    });
  },

  triggerMixerDereverb(
    sessionId: string,
    stems?: string[],
    tier?: string,
  ): Promise<{ job_id: string; session_id: string }> {
    return apiJson(`/api/mixer/sessions/${encodeURIComponent(sessionId)}/dereverb`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stems: stems || null, tier }),
    });
  },

  getMixerStemUrl(sessionId: string, stemName: string, dereverb = false): string {
    const q = dereverb ? '?dereverb=true' : '';
    return `/api/mixer/sessions/${encodeURIComponent(sessionId)}/stem/${encodeURIComponent(stemName)}${q}`;
  },

  renderMixerPreview(
    sessionId: string,
    state: MixerState,
  ): Promise<{
    preview_url: string;
    duration_seconds: number;
    integrated_lufs: number | null;
    peak_dbfs: number;
  }> {
    return apiJson(`/api/mixer/sessions/${encodeURIComponent(sessionId)}/render-preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state),
    });
  },

  async exportMixerAudio(
    sessionId: string,
    payload: {
      mode: 'mix' | 'minus_one' | 'stems_zip' | 'single_stem';
      audio_format: MixerAudioFormat;
      bitrate: number;
      exclude_stem?: string;
      target_stem?: string;
      apply_dsp?: boolean;
      mixer_state?: MixerState;
    },
  ): Promise<Blob> {
    const resp = await fetch(`/api/mixer/sessions/${encodeURIComponent(sessionId)}/export`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const d = await resp.json();
        if (d?.detail) msg = String(d.detail);
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    return resp.blob();
  },

  sendMixerToSongbook(
    sessionId: string,
    payload: {
      title?: string;
      language?: string;
      tier?: PerformanceTier;
      asr_engine?: AsrEngine;
      neural_beats?: boolean;
      snap_tolerance_ms?:number;
      mixer_state?: MixerState;
    },
  ): Promise<{ job_id: string; project_id: string; session_id: string }> {
    return apiJson(`/api/mixer/sessions/${encodeURIComponent(sessionId)}/send-to-songbook`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  },
};
