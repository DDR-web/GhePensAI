import type {
  JobStatus,
  ModelItem,
  NotationMode,
  ProjectSummary,
  SongProject,
  SystemInfo,
  VocabMode,
} from '../types';

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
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

export const api = {
  getSystemInfo(): Promise<SystemInfo> {
    return apiJson<SystemInfo>('/api/system/info');
  },

  listModels(): Promise<{ models: ModelItem[] }> {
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
    title?: string;
    language?: string;
    tier?: string;
    chordVocabMode: VocabMode;
    snapToleranceMs: number;
    customLyrics?: string;
    useLrclib: boolean;
  }): Promise<{ job_id: string; project_id: string }> {
    const fd = new FormData();
    fd.append('file', params.file);
    if (params.title) fd.append('title', params.title);
    if (params.language) fd.append('language', params.language);
    if (params.tier) fd.append('tier', params.tier);
    fd.append('chord_vocab_mode', params.chordVocabMode);
    fd.append('snap_tolerance_ms', String(params.snapToleranceMs));
    if (params.customLyrics?.trim()) fd.append('custom_lyrics', params.customLyrics.trim());
    fd.append('use_lrclib', String(params.useLrclib));

    return apiJson('/api/projects/analyze', { method: 'POST', body: fd });
  },

  getJobStatus(jobId: string): Promise<JobStatus> {
    return apiJson<JobStatus>(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  patchChord(
    projectId: string,
    payload: {
      chord_id: string;
      new_label?: string;
      new_char_position?: number;
      delete?: boolean;
    }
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
    opts: { notation: NotationMode; semitones: number; vocabMode: VocabMode }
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
};
