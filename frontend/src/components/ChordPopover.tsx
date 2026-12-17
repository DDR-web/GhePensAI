import { Info } from './Info';
import React, { useEffect, useState } from 'react';
import { ArrowLeft, ArrowRight, Check, Play, Trash2, X } from 'lucide-react';
import type { AlignedChord, NotationMode, VocabMode } from '../types';
import { formatChordForDisplay, toCanonicalEnChord } from '../lib/musicTheory';
import { ChordDiagram } from './ChordDiagram';

interface ChordPopoverProps {
  chord: AlignedChord;
  maxLineLength: number;
  notation: NotationMode;
  semitones: number;
  vocabMode: VocabMode;
  diagramInstrument: 'guitar' | 'piano';
  lightMode: boolean;
  onSelectLabel: (chordId: string, newEnLabel: string) => void;
  onMovePosition: (chordId: string, newPos: number) => void;
  onDelete: (chordId: string) => void;
  onPlayFromChord: (startTime: number) => void;
  onClose: () => void;
}

export const ChordPopover: React.FC<ChordPopoverProps> = ({
  chord,
  maxLineLength,
  notation,
  semitones,
  vocabMode,
  diagramInstrument,
  lightMode,
  onSelectLabel,
  onMovePosition,
  onDelete,
  onPlayFromChord,
  onClose,
}) => {
  const [customVal, setCustomVal] = useState(chord.chord_label);

  useEffect(() => {
    setCustomVal(chord.chord_label);
  }, [chord.id, chord.chord_label]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      if (e.target instanceof HTMLInputElement) return;
      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onMovePosition(chord.id, Math.max(0, chord.char_position - 1));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        onMovePosition(chord.id, Math.min(maxLineLength + 12, chord.char_position + 1));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [chord.id, chord.char_position, maxLineLength, onClose, onMovePosition]);

  const displayCurrent = formatChordForDisplay(chord.chord_label, {
    notation,
    semitones,
    vocabMode,
  });
  const enCurrent = toCanonicalEnChord(chord.chord_label, semitones, vocabMode);

  const candidates =
    chord.candidates && chord.candidates.length > 0
      ? chord.candidates
      : [{ chord_label: chord.chord_label, confidence: chord.confidence }];

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className={`w-full max-w-md rounded-2xl border p-5 shadow-2xl ${
          lightMode
            ? 'border-stone-300 bg-[#FAF9F5] text-stone-900'
            : 'border-zinc-700 bg-[#1B1B1B] text-zinc-100'
        }`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-3 flex items-center justify-between">
          <div>
            <p className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Modifica rapida accordo <Info topic="chords" />
            </p>
            <h3 className={`text-xl font-black ${lightMode ? 'text-red-700' : 'text-[#FFD300]'}`}>
              {displayCurrent}
            </h3>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              onClick={() => onPlayFromChord(chord.start_time)}
              className="flex items-center gap-1 rounded-lg bg-[#FFD300] px-2.5 py-1.5 text-xs font-bold text-black hover:bg-[#FFE344]"
              title="Ascolta da questo accordo"
            >
              <Play className="h-3.5 w-3.5 fill-current" /> Ascolta
            </button>
            <button
              onClick={onClose}
              className="rounded-lg p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-white"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Top-3 AI Candidates + Diagram */}
        <div className="mb-4 grid grid-cols-[1fr_auto] items-start gap-3">
          <div>
            <p className="mb-2 text-xs font-semibold text-zinc-400">
              Accordi suggeriti
            </p>
            <div className="flex flex-col gap-1.5">
              {candidates.slice(0, 3).map((cand, idx) => {
                const candDisplay = formatChordForDisplay(cand.chord_label, {
                  notation,
                  semitones,
                  vocabMode,
                });
                const isSelected = cand.chord_label === chord.chord_label;
                const pct = Math.round((cand.confidence || 0) * 100);
                return (
                  <button
                    key={`${cand.chord_label}-${idx}`}
                    onClick={() => onSelectLabel(chord.id, cand.chord_label)}
                    className={`flex items-center justify-between rounded-xl border px-3 py-2 text-left transition ${
                      isSelected
                        ? 'border-[#FFD300] bg-[#FFD300]/15'
                        : lightMode
                        ? 'border-stone-300 bg-white hover:border-red-400'
                        : 'border-zinc-700 bg-[#141414] hover:border-zinc-500'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span className="font-sheet text-sm font-bold">{candDisplay}</span>
                      {isSelected && <Check className="h-3.5 w-3.5 text-[#FFD300]" />}
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="h-1.5 w-14 overflow-hidden rounded-full bg-zinc-700/60">
                        <div
                          className="h-full rounded-full bg-[#FFD300]"
                          style={{ width: `${Math.max(8, pct)}%` }}
                        />
                      </div>
                      <span className="w-8 text-right text-[11px] font-semibold text-zinc-400">
                        {pct}%
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <ChordDiagram
            enChord={enCurrent}
            displayLabel={displayCurrent}
            instrument={diagramInstrument}
            lightMode={lightMode}
          />
        </div>

        {/* Sposta Sillaba ← / → */}
        <div className="mb-4 rounded-xl border border-zinc-700/60 bg-black/20 p-3">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="font-semibold text-zinc-400">Posizione nel testo</span>
            <span className="font-mono text-[11px] text-zinc-400">
              Colonna {chord.char_position + 1}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <button
              onClick={() => onMovePosition(chord.id, Math.max(0, chord.char_position - 1))}
              className="flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800/80 py-2 text-xs font-bold text-white hover:border-[#FFD300] hover:text-[#FFD300]"
            >
              <ArrowLeft className="h-3.5 w-3.5" /> Un carattere a sinistra
            </button>
            <button
              onClick={() =>
                onMovePosition(chord.id, Math.min(maxLineLength + 12, chord.char_position + 1))
              }
              className="flex items-center justify-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-800/80 py-2 text-xs font-bold text-white hover:border-[#FFD300] hover:text-[#FFD300]"
            >
              Un carattere a destra <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Custom Input + Delete */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (customVal.trim()) onSelectLabel(chord.id, customVal.trim());
          }}
          className="flex items-center gap-2"
        >
          <input
            type="text"
            value={customVal}
            onChange={(e) => setCustomVal(e.target.value)}
            placeholder="Es. Fmaj7, Am7, D/F#..."
            className={`flex-1 rounded-lg border px-3 py-2 font-sheet text-sm focus:border-[#FFD300] focus:outline-none ${
              lightMode
                ? 'border-stone-300 bg-white text-stone-900'
                : 'border-zinc-700 bg-[#121212] text-white'
            }`}
          />
          <button
            type="submit"
            className="rounded-lg bg-[#FFD300] px-3.5 py-2 text-xs font-bold text-black hover:bg-[#FFE344]"
          >
            Salva
          </button>
          <button
            type="button"
            onClick={() => onDelete(chord.id)}
            className="rounded-lg border border-red-500/40 bg-red-950/50 p-2 text-red-400 hover:bg-red-900/60"
            title="Elimina accordo"
          >
            <Trash2 className="h-4 w-4" />
          </button>
        </form>
      </div>
    </div>
  );
};
