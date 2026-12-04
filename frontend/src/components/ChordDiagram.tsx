import React from 'react';
import { getGuitarVoicing, getPianoPitchClasses } from '../lib/musicTheory';

interface ChordDiagramProps {
  enChord: string;
  displayLabel: string;
  instrument: 'guitar' | 'piano';
  lightMode?: boolean;
  compact?: boolean;
}

export const ChordDiagram: React.FC<ChordDiagramProps> = ({
  enChord,
  displayLabel,
  instrument,
  lightMode = false,
  compact = false,
}) => {
  if (instrument === 'piano') {
    const pcs = new Set(getPianoPitchClasses(enChord));
    const whitePcs = [0, 2, 4, 5, 7, 9, 11];
    const blackKeys: { pc: number; xOffset: number }[] = [
      { pc: 1, xOffset: 11 },
      { pc: 3, xOffset: 27 },
      { pc: 6, xOffset: 59 },
      { pc: 8, xOffset: 75 },
      { pc: 10, xOffset: 91 },
    ];
    const w = compact ? 96 : 116;
    const h = compact ? 52 : 62;
    return (
      <div
        className={`inline-flex flex-col items-center rounded-lg border px-2 py-1.5 ${
          lightMode
            ? 'border-stone-300 bg-white text-stone-900'
            : 'border-zinc-700/80 bg-[#181818] text-zinc-100'
        }`}
      >
        <span className={`mb-1 text-xs font-bold ${lightMode ? 'text-red-700' : 'text-[#FFD300]'}`}>
          {displayLabel}
        </span>
        <svg width={w} height={h} viewBox="0 0 112 58" aria-label={`Piano ${displayLabel}`}>
          {whitePcs.map((pc, idx) => {
            const active = pcs.has(pc);
            return (
              <rect
                key={pc}
                x={idx * 16 + 0.5}
                y={1}
                width={15}
                height={55}
                rx={2}
                fill={active ? (lightMode ? '#DC2626' : '#FFD300') : '#F8FAFC'}
                stroke="#3F3F46"
                strokeWidth={1}
              />
            );
          })}
          {blackKeys.map(({ pc, xOffset }) => {
            const active = pcs.has(pc);
            return (
              <rect
                key={pc}
                x={xOffset}
                y={1}
                width={10}
                height={34}
                rx={1.5}
                fill={active ? (lightMode ? '#991B1B' : '#F59E0B') : '#18181B'}
                stroke="#09090B"
                strokeWidth={0.8}
              />
            );
          })}
        </svg>
      </div>
    );
  }

  // Guitar SVG (6 corde verticali, 4 tasti visibili)
  const { frets, baseFret } = getGuitarVoicing(enChord);
  const w = compact ? 76 : 92;
  const h = compact ? 86 : 102;
  const strokeMain = lightMode ? '#57534E' : '#71717A';
  const dotFill = lightMode ? '#B91C1C' : '#FFD300';
  const dotText = lightMode ? '#FFFFFF' : '#000000';

  return (
    <div
      className={`inline-flex flex-col items-center rounded-lg border px-2 py-1.5 ${
        lightMode
          ? 'border-stone-300 bg-white text-stone-900'
          : 'border-zinc-700/80 bg-[#181818] text-zinc-100'
      }`}
    >
      <span className={`mb-0.5 text-xs font-bold ${lightMode ? 'text-red-700' : 'text-[#FFD300]'}`}>
        {displayLabel}
      </span>
      <svg width={w} height={h} viewBox="0 0 90 96" aria-label={`Guitar ${displayLabel}`}>
        {/* Nut / Base Fret indicator */}
        {baseFret === 1 ? (
          <line x1={18} y1={18} x2={78} y2={18} stroke={lightMode ? '#1C1917' : '#FAFAFA'} strokeWidth={3.5} />
        ) : (
          <text
            x={4}
            y={30}
            fontSize={10}
            fontWeight="bold"
            fill={lightMode ? '#44403C' : '#D4D4D8'}
          >
            {baseFret}fr
          </text>
        )}

        {/* 4 fret horizontal lines */}
        {[0, 1, 2, 3, 4].map((f) => (
          <line
            key={f}
            x1={18}
            y1={18 + f * 17}
            x2={78}
            y2={18 + f * 17}
            stroke={strokeMain}
            strokeWidth={f === 0 ? 1.5 : 1}
          />
        ))}

        {/* 6 strings vertical lines */}
        {[0, 1, 2, 3, 4, 5].map((s) => (
          <line
            key={s}
            x1={18 + s * 12}
            y1={18}
            x2={18 + s * 12}
            y2={86}
            stroke={strokeMain}
            strokeWidth={1.3 - s * 0.1}
          />
        ))}

        {/* X / O markers & Finger dots */}
        {frets.map((fretVal, sIdx) => {
          const cx = 18 + sIdx * 12;
          if (fretVal < 0) {
            return (
              <text
                key={sIdx}
                x={cx}
                y={12}
                textAnchor="middle"
                fontSize={10}
                fontWeight="bold"
                fill="#EF4444"
              >
                ×
              </text>
            );
          }
          if (fretVal === 0) {
            return (
              <circle
                key={sIdx}
                cx={cx}
                cy={9}
                r={3.5}
                fill="none"
                stroke={lightMode ? '#15803D' : '#4ADE80'}
                strokeWidth={1.5}
              />
            );
          }
          const relFret = fretVal - baseFret + 1;
          if (relFret < 1 || relFret > 4) return null;
          const cy = 18 + (relFret - 0.5) * 17;
          return (
            <g key={sIdx}>
              <circle cx={cx} cy={cy} r={5.2} fill={dotFill} />
              <text x={cx} y={cy + 3} textAnchor="middle" fontSize={7.5} fontWeight="bold" fill={dotText}>
                {fretVal}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};
