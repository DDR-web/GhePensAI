import type { BassScore } from '../types';

type Bar = NonNullable<BassScore['rhythm']>['bars'][number];

// Basso elettrico scritto un'ottava sopra il suono. La riga inferiore è Sol2.
const degree = (pitch: number) =>
  Math.floor(pitch / 12) * 7 + [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6][pitch % 12] - 18;
const sharp = (pitch: number) => [1, 3, 6, 8, 10].includes(pitch % 12);

export function staffLayout(bar: Bar, score: BassScore) {
  const pitches = bar.events.flatMap((e) => (e.note === null ? [] : [score.notes[e.note].pitch]));
  const bottom = Math.max(80, 22 + 5 * Math.max(0, ...pitches.map(degree)));
  return { bottom, height: bottom + 44 };
}

export function BassClef({ bottom, height, meter }: { bottom: number; height: number; meter: number }) {
  return (
    <svg width="50" height={height} aria-label="Chiave di basso" role="img">
      <g transform={`translate(0 ${bottom - 40})`} fill="currentColor">
        {[0, 10, 20, 30, 40].map((y) => (
          <path key={y} d={`M0 ${y}H50`} stroke="#71717a" />
        ))}
        <path d="M4 11C4 -4 24 -4 24 11Q24 26 3 35Q20 23 19 10C18 0 8 -1 5 9Z" />
        <circle cx="8" cy="11" r="4" />
        <circle cx="28" cy="5" r="1.8" />
        <circle cx="28" cy="15" r="1.8" />
        <text x="34" y="18" fontFamily="serif" fontSize="21" fontWeight="bold">
          {meter}
        </text>
        <text x="34" y="38" fontFamily="serif" fontSize="21" fontWeight="bold">
          4
        </text>
      </g>
    </svg>
  );
}

export function StaffSymbol({
  bar,
  event,
  score,
  bottom,
  height,
}: {
  bar: Bar;
  event: Bar['events'][number];
  score: BassScore;
  bottom: number;
  height: number;
}) {
  const pitch = event.note === null ? null : score.notes[event.note].pitch;
  const line = pitch === null ? 4 : degree(pitch);
  const sign = pitch !== null && sharp(pitch);
  let previous = false;
  for (const other of bar.events) {
    if (other === event) break;
    if (other.note !== null) {
      const key = score.notes[other.note].pitch;
      if (degree(key) === line) previous = sharp(key);
    }
  }
  const y = bottom - line * 5;
  const up = line < 4;
  const flags = event.length <= 1 ? 3 : event.length <= 3 ? 2 : event.length <= 6 ? 1 : 0;
  const ledger = [];
  for (let n = 10; n <= line; n += 2) ledger.push(n);
  for (let n = -2; n >= line; n -= 2) ledger.push(n);
  return (
    <svg
      width="100%"
      height={height}
      aria-hidden="true"
      className="overflow-visible text-zinc-100 group-aria-current:text-yellow-300"
    >
      {[0, 1, 2, 3, 4].map((n) => (
        <line key={n} x2="100%" y1={bottom - 10 * n} y2={bottom - 10 * n} stroke="#71717a" />
      ))}
      <g transform={`translate(18 ${y})`} fill="currentColor">
        {pitch === null ? (
          <>
            {event.length >= 24 ? (
              <rect x="-6" y={event.length === 48 ? -10 : -5} width="12" height="5" />
            ) : flags ? (
              <g stroke="currentColor">
                <path d="M4 -9L-3 10" />
                {Array.from({ length: flags }, (_, i) => (
                  <path
                    key={i}
                    transform={`translate(${-2 * i} ${6 * i})`}
                    d="M4 -9Q0 -5 -4 -9Q-8 -5 2 -5"
                  />
                ))}
              </g>
            ) : (
              <path d="M-4 -14L4 -5L-1 1L4 7Q-5 5 -1 14Q-11 5 0 4L-5 -2L0 -7Z" />
            )}
          </>
        ) : (
          <>
            {ledger.map((n) => (
              <path key={n} d={`M-10 ${5 * (line - n)}h20`} stroke="currentColor" />
            ))}
            {previous !== sign && (
              <text x="-18" y="5" fontSize="16">
                {sign ? '♯' : '♮'}
              </text>
            )}
            <ellipse
              rx="6"
              ry="4"
              transform="rotate(-20)"
              stroke="currentColor"
              strokeWidth="1.8"
              fill={event.length >= 24 ? '#111' : 'currentColor'}
            />
            {event.length < 48 && (
              <g transform={up ? 'translate(6 -2)' : 'translate(-6 2) scale(1 -1)'}>
                <path d="M0 0V-30" stroke="currentColor" strokeWidth="1.5" />
                {Array.from({ length: flags }, (_, i) => (
                  <path
                    key={i}
                    transform={`translate(0 ${i * 6})`}
                    d="M0 -31Q13 -21 7 -13Q9 -19 0 -24Z"
                  />
                ))}
              </g>
            )}
            {event.tied && <path d="M-17 7Q-10 15 -2 7Q-10 19 -17 7" />}
          </>
        )}
        {event.label.endsWith('.') && <circle cx="11" cy={line % 2 ? 0 : -5} r="1.8" />}
      </g>
      {event.label.endsWith('T') && (
        <text x="15" y="12" fontSize="11" fill="currentColor">
          3
        </text>
      )}
    </svg>
  );
}
