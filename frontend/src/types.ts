export type NotationMode = 'en' | 'it';
export type VocabMode = 'full' | 'simplified';
export type PerformanceTier = 'studio' | 'portable';
export type StudioTab = 'montage' | 'mixer' | 'songbook' | 'scores';
export type AudioStemSource = 'original' | 'vocals' | 'instrumental';
export type MixerStemName = 'vocals' | 'guitar' | 'bass' | 'drums' | 'piano' | 'other';
export type MixerAudioFormat = 'mp3' | 'wav' | 'flac';
export type ReverbType = 'room' | 'hall' | 'church';
export type AsrEngine = 'whisper' | 'qwen3' | 'qwen3-0.6b' | 'qwen3-1.7b';

export interface SystemInfo {
  instance_id?: string;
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

export interface UpdateCheckInfo {
  enabled: boolean;
  offline: boolean;
  current_version: string;
  latest_version: string;
  update_available: boolean;
  release_name: string;
  release_notes: string;
  release_url: string;
  published_at: string;
  is_prerelease: boolean;
  can_auto_update: boolean;
  cannot_update_reason?: string | null;
}

export interface UpdateApplyResult {
  ok: boolean;
  updated: boolean;
  old_commit: string;
  new_commit: string;
  new_version: string;
  installed_deps: string[];
  previous_instance?: string;
  restarting: boolean;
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
  kind: 'score_transcribe' | 'analyze' | 'model_download' | 'mixer_separate' | 'mixer_dereverb';
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled';
  phase: string;
  progress: number;
  message: string;
  elapsed_sec: number;
  logs: string[];
  project_id?: string | null;
  session_id?: string | null;
  model_id?: string | null;
  error?: string | null;
  cancel_requested?: boolean;
  download?: { name: string; received: number; total: number | null; unit: string } | null;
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

// ---------------------------------------------------------------------------
// FASE 2 — Mixer
// ---------------------------------------------------------------------------

export interface StemChannelState {
  stem_name: string;
  volume_db: number;
  pan: number;
  mute: boolean;
  solo: boolean;
  warmth: number;
  punch: number;
  space: number;
  reverb_type?: ReverbType;
  gate_threshold_db?: number;
  dereverb: boolean;
}

export interface MixerState {
  preset: string;
  target_lufs: number;
  room_cleanup: boolean;
  master_gain_db: number;
  channels: Record<string, StemChannelState>;
}

export interface MixerPreset {
  id: string;
  name: string;
  description: string;
  state: MixerState;
}

export interface MixerSessionSummary {
  session_id: string;
  title: string;
  created_at: string;
  duration_seconds: number;
  tier_used: string;
  separation_engine: string;
  stems_count: number;
  has_bass: boolean;
  has_dereverb: boolean;
  preset: string;
  linked_project_id?: string | null;
}

export interface MixerSession {
  session_id: string;
  title: string;
  created_at: string;
  source_audio: string;
  duration_seconds: number;
  sample_rate: number;
  tier_used: string;
  separation_engine: string;
  stems: Record<string, string>;
  dereverbed_stems: Record<string, string>;
  dereverb_stats?: Record<string, number>;
  mixer_state: MixerState;
  linked_project_id?: string | null;
}

export interface ScoreSummary {
  tuning?: string;
  score_id: string;
  title: string;
  created_at: string;
  duration: number;
  note_count: number;
  separation_engine: string;
  tier_used: PerformanceTier | null;
}

export interface BassScore extends ScoreSummary {
  has_mix: boolean;
  rhythm?: {
    engine: string;
    bpm: number;
    meter: number;
    ppq: number;
    bars: {
      start: number;
      end: number;
      beats: number[];
      events: { note: number | null; offset: number; length: number; label: string; tied: boolean }[];
    }[];
  } | null;
  tabs: Record<string, { name: string; labels: string[]; positions: ([number, number] | null)[] }>;
  notes: { pitch: number; start: number; end: number; velocity: number; confidence: number }[];
}
