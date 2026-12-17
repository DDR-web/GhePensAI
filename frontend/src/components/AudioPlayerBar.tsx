import { Info } from './Info';
import React from 'react';
import { Mic, Music, Pause, Play, Radio, Volume2, VolumeX } from 'lucide-react';
import type { AudioStemSource, SongSection } from '../types';
import { formatTimeMMSS } from '../lib/musicTheory';

interface AudioPlayerBarProps {
  isPlaying: boolean;
  currentTime: number;
  duration: number;
  playbackRate: number;
  volume: number;
  stemSource: AudioStemSource;
  sections: SongSection[];
  onTogglePlay: () => void;
  onSeek: (timeSec: number) => void;
  onRateChange: (rate: number) => void;
  onVolumeChange: (vol: number) => void;
  onToggleMute: () => void;
  onStemChange: (stem: AudioStemSource) => void;
}

export const AudioPlayerBar: React.FC<AudioPlayerBarProps> = ({
  isPlaying,
  currentTime,
  duration,
  playbackRate,
  volume,
  stemSource,
  sections,
  onTogglePlay,
  onSeek,
  onRateChange,
  onVolumeChange,
  onToggleMute,
  onStemChange,
}) => {
  const safeDur = Math.max(duration, 1);
  const isMuted = volume <= 0.001;

  return (
    <div className="border-t border-zinc-800 bg-[#161616] px-4 py-2.5 shadow-xl">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-4">
        {/* Play / Pause */} <Info topic="player" />
        <button
          onClick={onTogglePlay}
          className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-[#FFD300] text-black shadow-md transition hover:scale-105 hover:bg-[#FFE344]"
          title={isPlaying ? 'Pausa (Spazio / K)' : 'Riproduci (Spazio / K)'}
        >
          {isPlaying ? <Pause className="h-5 w-5 fill-current" /> : <Play className="ml-0.5 h-5 w-5 fill-current" />}
        </button>

        {/* Timeline + Section Markers */}
        <div className="min-w-[220px] flex-1">
          <div className="mb-1 flex items-center justify-between text-[11px] font-mono text-zinc-400">
            <span className="font-bold text-[#FFD300]">{formatTimeMMSS(currentTime)}</span>
            <div className="hidden items-center gap-1.5 overflow-hidden sm:flex">
              {sections.slice(0, 7).map((sec, idx) => (
                <button
                  key={`${sec.label}-${idx}`}
                  onClick={() => onSeek(sec.start_time)}
                  className="rounded bg-zinc-800/80 px-1.5 py-0.5 text-[10px] text-zinc-300 hover:bg-[#FFD300] hover:text-black"
                >
                  {sec.label}
                </button>
              ))}
            </div>
            <span>{formatTimeMMSS(duration)}</span>
          </div>

          <input
            type="range"
            min={0}
            max={safeDur}
            step={0.05}
            value={Math.min(currentTime, safeDur)}
            onChange={(e) => onSeek(Number(e.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-zinc-700 accent-[#FFD300]"
          />
        </div>

        <Info topic="stems" />
        {/* Stem Switch (Mix / Vocals / Instrumental) */}
        <div className="flex items-center rounded-xl border border-zinc-800 bg-[#101010] p-0.5 text-xs">
          {(
            [
              { key: 'original', label: 'Mix', icon: Radio },
              { key: 'vocals', label: 'Voce AI', icon: Mic },
              { key: 'instrumental', label: 'Base AI', icon: Music },
            ] as const
          ).map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              onClick={() => onStemChange(key)}
              className={`flex items-center gap-1 rounded-lg px-2.5 py-1 font-semibold transition ${
                stemSource === key
                  ? 'bg-[#FFD300] text-black'
                  : 'text-zinc-400 hover:text-white'
              }`}
            >
              <Icon className="h-3.5 w-3.5" /> {label}
            </button>
          ))}
        </div>

        {/* Playback Speed */}
        <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-[#101010] p-0.5 text-[11px]">
          {[0.75, 1.0, 1.25].map((r) => (
            <button
              key={r}
              onClick={() => onRateChange(r)}
              className={`rounded-md px-2 py-1 font-mono font-bold ${
                playbackRate === r ? 'bg-zinc-700 text-[#FFD300]' : 'text-zinc-400 hover:text-white'
              }`}
            >
              {r}×
            </button>
          ))}
        </div>

        {/* Volume & Mute (M · ↑/↓ ±5%) */}
        <div
          className="flex items-center gap-1.5"
          title="Scorciatoie: Spazio/K Play-Pausa · M Muto · ←/→ ±5s · ↑/↓ ±5% Volume"
        >
          <button
            onClick={onToggleMute}
            className={`rounded p-1 transition ${
              isMuted ? 'text-red-400 hover:bg-red-950/50' : 'text-zinc-400 hover:text-white'
            }`}
            title={isMuted ? 'Riattiva audio (M)' : 'Muta (M)'}
          >
            {isMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </button>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={volume}
            onChange={(e) => onVolumeChange(Number(e.target.value))}
            className="h-1.5 w-20 cursor-pointer appearance-none rounded-full bg-zinc-700 accent-[#FFD300]"
          />
          <span className="w-8 text-right font-mono text-[10px] text-zinc-400">
            {isMuted ? 'MUTO' : `${Math.round(volume * 100)}%`}
          </span>
        </div>
      </div>
    </div>
  );
};
