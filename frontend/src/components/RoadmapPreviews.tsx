import React from 'react';
import { FileMusic, Sparkles } from 'lucide-react';

export const ScoresRoadmapPreview: React.FC = () => {
  return (
    <div className="flex h-full flex-col items-center justify-center overflow-y-auto bg-[#121212] p-8 text-zinc-100">
      <div className="w-full max-w-4xl rounded-2xl border border-zinc-800 bg-[#1A1A1A] p-8 shadow-2xl">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-[#FFD300]/40 bg-[#FFD300]/10 px-3 py-1 text-xs font-bold text-[#FFD300]">
          <FileMusic className="h-3.5 w-3.5" /> MILESTONE FINALE — STEP 3
        </div>
        <h2 className="text-2xl font-black text-white">
          Spartiti &amp; Tablature Nota-per-Nota (100% Locale)
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-zinc-400">
          Costruita sopra le tracce isolate 6-stem del <strong>Sala Prove Mixer</strong> e la griglia
          metrica di <strong>Beat This!</strong>, questa sezione trascriverà nota per nota lo
          strumento scelto con visualizzatore interattivo <strong>AlphaTab</strong> (rallentatore
          50%–100% e loop battute).
        </p>

        <div className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {[
            {
              title: 'Chitarra & Basso (Tab)',
              desc: 'YourMT3+ + diteggiatura biomeccanica (Standard E, Drop D, Eb) -> Pentagramma + Tablatura.',
            },
            {
              title: 'Pianoforte / Tastiere',
              desc: 'Aria-AMT / Transkun -> Doppio pentagramma chiave di Violino + Basso.',
            },
            {
              title: 'Batteria & Voce',
              desc: 'Spartito ritmico batteria e melodia vocale con sillabe del testo allineate.',
            },
          ].map((item) => (
            <div key={item.title} className="rounded-xl border border-zinc-800 bg-[#141414] p-4">
              <div className="flex items-center gap-1.5 text-xs font-bold text-[#FFD300]">
                <Sparkles className="h-3.5 w-3.5" /> {item.title}
              </div>
              <p className="mt-1.5 text-xs text-zinc-400">{item.desc}</p>
            </div>
          ))}
        </div>

        <div className="mt-5 rounded-xl border border-zinc-800 bg-[#141414] px-4 py-3 text-xs text-zinc-400">
          Formati di esportazione previsti: <strong className="text-zinc-200">PDF</strong> ·{' '}
          <strong className="text-zinc-200">Guitar Pro (.gp5)</strong> ·{' '}
          <strong className="text-zinc-200">MusicXML (MuseScore)</strong> ·{' '}
          <strong className="text-zinc-200">MIDI</strong>.
        </div>
      </div>
    </div>
  );
};
