import React from 'react';
import {
  Disc3,
  Drum,
  FileMusic,
  Guitar,
  Mic,
  Piano,
  Sliders,
  Sparkles,
  Volume2,
} from 'lucide-react';

export const MixerRoadmapPreview: React.FC = () => {
  const channels = [
    { name: 'Voce', icon: Mic, color: 'text-amber-300' },
    { name: 'Chitarra', icon: Guitar, color: 'text-red-400' },
    { name: 'Basso', icon: Volume2, color: 'text-sky-400' },
    { name: 'Batteria', icon: Drum, color: 'text-emerald-400' },
    { name: 'Tastiere', icon: Piano, color: 'text-purple-400' },
    { name: 'Altro', icon: Disc3, color: 'text-zinc-300' },
  ];

  return (
    <div className="flex h-full flex-col items-center justify-center overflow-y-auto bg-[#121212] p-8 text-zinc-100">
      <div className="w-full max-w-4xl rounded-2xl border border-zinc-800 bg-[#1A1A1A] p-8 shadow-2xl">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-[#FFD300]/40 bg-[#FFD300]/10 px-3 py-1 text-xs font-bold text-[#FFD300]">
          <Sliders className="h-3.5 w-3.5" /> PROSSIMA MILESTONE — FASE 2
        </div>
        <h2 className="text-2xl font-black text-white">
          Separatore 6-Stem &amp; Mini-Mixer da Sala Prove (Zero-DAW)
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-zinc-400">
          L&apos;architettura e i contratti dati (<code className="text-zinc-200">MixerState</code>,{' '}
          <code className="text-zinc-200">BS-RoFormer-SW</code> e{' '}
          <code className="text-zinc-200">Mel-Band RoFormer De-Reverb</code>) sono già predisposti.
          In Fase 2 attiveremo questa console visiva pensata per musicisti che non vogliono aprire FL Studio:
        </p>

        <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-6">
          {channels.map(({ name, icon: Icon, color }) => (
            <div
              key={name}
              className="flex flex-col items-center rounded-xl border border-zinc-800 bg-[#131313] p-4 opacity-80"
            >
              <Icon className={`mb-2 h-6 w-6 ${color}`} />
              <span className="text-xs font-bold">{name}</span>
              <div className="my-3 h-24 w-2 rounded-full bg-zinc-800">
                <div className="mt-8 h-12 w-full rounded-full bg-[#FFD300]/70" />
              </div>
              <div className="flex gap-1 text-[10px] font-bold">
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-400">M</span>
                <span className="rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-400">S</span>
              </div>
            </div>
          ))}
        </div>

        <div className="mt-6 grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-zinc-800 bg-[#141414] p-4">
            <p className="text-xs font-bold text-[#FFD300]">3 Macro-Manopole Umane</p>
            <p className="mt-1 text-xs text-zinc-400">
              <em>Corpo/Calore</em>, <em>Spinta/Presenza</em> e <em>Spazio/Ambiente</em> pilotate da{' '}
              <strong>Spotify Pedalboard</strong> (C++ JUCE).
            </p>
          </div>
          <div className="rounded-xl border border-zinc-800 bg-[#141414] p-4">
            <p className="text-xs font-bold text-[#FFD300]">Asciuga Rimbombo Sala Prove</p>
            <p className="mt-1 text-xs text-zinc-400">
              Pulsante AI De-Reverb + Noise Gate automatico per ripulire registrazioni grezze col telefono.
            </p>
          </div>
          <div className="rounded-xl border border-zinc-800 bg-[#141414] p-4">
            <p className="text-xs font-bold text-[#FFD300]">Export Mix &amp; Minus-One</p>
            <p className="mt-1 text-xs text-zinc-400">
              Normalizzazione anti-clipping -14 LUFS ed esportazione MP3/WAV/FLAC o base senza il tuo strumento.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export const ScoresRoadmapPreview: React.FC = () => {
  return (
    <div className="flex h-full flex-col items-center justify-center overflow-y-auto bg-[#121212] p-8 text-zinc-100">
      <div className="w-full max-w-4xl rounded-2xl border border-zinc-800 bg-[#1A1A1A] p-8 shadow-2xl">
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-[#FFD300]/40 bg-[#FFD300]/10 px-3 py-1 text-xs font-bold text-[#FFD300]">
          <FileMusic className="h-3.5 w-3.5" /> MILESTONE FINALE — FASE 3
        </div>
        <h2 className="text-2xl font-black text-white">
          Spartiti &amp; Tablature Nota-per-Nota (100% Locale)
        </h2>
        <p className="mt-2 max-w-2xl text-sm text-zinc-400">
          Costruita sopra le tracce isolate 6-stem e la griglia metrica di <strong>Beat This!</strong>,
          la Fase 3 trascriverà nota per nota lo strumento scelto con visualizzatore interattivo{' '}
          <strong>AlphaTab</strong> (rallentatore 50%–100% e loop battute).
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
