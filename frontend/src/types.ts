export type NotationMode = 'en' | 'it';
export type VocabMode = 'full' | 'simplified';
export type PerformanceTier = 'studio' | 'portable';
export type StudioTab = 'songbook' | 'mixer' | 'scores';
export type AudioStemSource = 'original' | 'vocals' | 'instrumental';

export interface SystemInfo {
  app_name: string;
  version: string;
  accelerator: string;
  device_name: string;
  vram_gb: number;
  physical_cores: number;
  logical_cores: number;
  tier: PerformanceTier;
  short_badge: string;
  is_gpu: boolean;
}

export interface ModelItem {
  id: string;
  display_name: string;
  provider: string;
  source: string;
  tier: string;
  role: string;
  size_mb_approx: number;
  phase_tag: string;
  downloaded: boolean;
  disk_mb: number;
}

export interface JobStatus {
  job_id: string;
  kind: 'analyze' | 'model_download';
  status: 'queued' | 'running' | 'completed' | 'failed';
  phase: string;
  progress: number;
  message: string;
  elapsed_sec: number;
  logs: string[];
  project_id?: string | null;
  model_id?: string | null;
  error?: string | null;
}

export interface ChordCandidate {
  chord_label: string;
  confidence: number;
}

export interface WordEvent {
  start_time: number;
  end_time: number;
  text: string;
  probability: number;
}

export interface AlignedChord {
  id: string;
  chord_label: string;
  char_position: number;
  start_time: number;
  end_time: number;
  confidence: number;
  candidates: ChordCandidate[];
}

export interface AlignedLine {
  line_text: string;
  start_time: number;
  end_time: number;
  chords_above: string[];
  chord_positions: number[];
  words: WordEvent[];
  chords_detail: AlignedChord[];
}

export interface SongSection {
  label: string;
  start_time: number;
  end_time: number;
  lines: AlignedLine[];
  repeat_count: number;
}

export interface SongSheet {
  title: string;
  bpm: number;
  estimated_key?: string | null;
  language: string;
  duration_seconds: number;
  sections: SongSection[];
  source_audio: string;
  generated_at?: string | null;
}

export interface CapoSuggestion {
  best_fret: number;
  open_ratio: number;
  original_open_ratio: number;
  mapped_chords: Record<string, string>;
}

export interface ProjectSummary {
  project_id: string;
  title: string;
  created_at: string;
  tier_used: string;
  bpm: number;
  estimated_key: string;
  language: string;
  duration_seconds: number;
  lyrics_source: string;
  sections_count: number;
}

export interface SongProject {
  project_id: string;
  title: string;
  created_at: string;
  tier_used: string;
  separated_tracks: {
    vocals_path: string;
    accompaniment_path: string;
    sample_rate: number;
    duration_seconds: number;
    source_path: string;
  };
  chord_timeline: {
    bpm: number;
    estimated_key?: string | null;
    beat_times: number[];
    downbeat_times: number[];
  };
  transcript: {
    language: string;
    raw_text: string;
    lyrics_source: string;
    words: WordEvent[];
  };
  song_sheet: SongSheet;
  capo_suggestion?: CapoSuggestion;
}
