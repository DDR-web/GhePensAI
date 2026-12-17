import { Info } from './Info';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Edit3,
  FileCode2,
  FileText,
  Guitar,
  Loader2,
  Minus,
  Piano,
  Play,
  Plus,
  ScrollText,
  Sparkles,
  Sun,
  Moon,
} from 'lucide-react';
import type {
  AlignedChord,
  AlignedLine,
  NotationMode,
  SongProject,
  VocabMode,
} from '../types';
import {
  formatChordForDisplay,
  formatTimeMMSS,
  toCanonicalEnChord,
} from '../lib/musicTheory';
import { api } from '../lib/api';
import { ChordDiagram } from './ChordDiagram';
import { ChordPopover } from './ChordPopover';

interface SongbookCanvasProps {
  project: SongProject;
  currentTime: number;
  isPlaying: boolean;
  lightMode: boolean;
  notation: NotationMode;
  vocabMode: VocabMode;
  semitones: number;
  onToggleLightMode: () => void;
  onNotationChange: (n: NotationMode) => void;
  onVocabModeChange: (v: VocabMode) => void;
  onSemitonesChange: (s: number) => void;
  onSeekAndPlay: (timeSec: number) => void;
  onPatchChord: (payload: {
    chord_id: string;
    new_label?: string;
    new_char_position?: number;
    delete?: boolean;
  }) => Promise<void>;
  onOpenLyricsEditor: () => void;
}

export const SongbookCanvas: React.FC<SongbookCanvasProps> = ({
  project,
  currentTime,
  isPlaying,
  lightMode,
  notation,
  vocabMode,
  semitones,
  onToggleLightMode,
  onNotationChange,
  onVocabModeChange,
  onSemitonesChange,
  onSeekAndPlay,
  onPatchChord,
  onOpenLyricsEditor,
}) => {
  const [fontSize, setFontSize] = useState(15);
  const [showDiagrams, setShowDiagrams] = useState(true);
  const [diagramInstrument, setDiagramInstrument] = useState<'guitar' | 'piano'>('guitar');
  const [autoscrollSpeed, setAutoscrollSpeed] = useState(0); // 0 = OFF, 1..5
  const [copied, setCopied] = useState(false);
  const [exportingPdf, setExportingPdf] = useState(false);
  const [pdfProgress, setPdfProgress] = useState(0);
  const [capoApplied, setCapoApplied] = useState(false);
  const [hoveredChord, setHoveredChord] = useState<{ en: string; display: string } | null>(null);
  const [editingChord, setEditingChord] = useState<{ chord: AlignedChord; maxLen: number } | null>(
    null
  );
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const sheet = project.song_sheet;
  const capo = project.capo_suggestion;

  // Autoscroll fluido (manuale o sincronizzato mentre suoni)
  useEffect(() => {
    if (autoscrollSpeed <= 0) return;
    const id = window.setInterval(() => {
      if (scrollRef.current) {
        scrollRef.current.scrollTop += autoscrollSpeed * 0.7;
      }
    }, 35);
    return () => window.clearInterval(id);
  }, [autoscrollSpeed]);

  // Auto-follow linea attiva durante playback (quando autoscroll manuale è off)
  useEffect(() => {
    if (!isPlaying || autoscrollSpeed > 0) return;
    const activeEl = scrollRef.current?.querySelector('[data-active-line="true"]');
    if (activeEl) {
      activeEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }, [Math.floor(currentTime * 2), isPlaying, autoscrollSpeed]);

  // Elenco unico accordi trasformati per la galleria diagrammi in alto
  const uniqueChords = useMemo(() => {
    const seen = new Map<string, { en: string; display: string }>();
    for (const sec of sheet.sections) {
      for (const ln of sec.lines) {
        const list = ln.chords_detail.length
          ? ln.chords_detail.map((c) => c.chord_label)
          : ln.chords_above;
        for (const raw of list) {
          if (!raw || raw === 'N') continue;
          const en = toCanonicalEnChord(raw, semitones, vocabMode);
          const display = formatChordForDisplay(raw, { notation, semitones, vocabMode });
          if (!seen.has(display)) {
            seen.set(display, { en, display });
          }
        }
      }
    }
    return Array.from(seen.values());
  }, [sheet, semitones, vocabMode, notation]);

  const displayedKey = sheet.estimated_key
    ? formatChordForDisplay(sheet.estimated_key, { notation, semitones, vocabMode })
    : '?';

  const handleToggleCapo = () => {
    if (!capo || capo.best_fret <= 0) return;
    if (capoApplied) {
      onSemitonesChange(0);
      setCapoApplied(false);
    } else {
      onSemitonesChange(-capo.best_fret);
      setCapoApplied(true);
    }
  };

  const handleCopyPlain = async () => {
    const out: string[] = [
      `# ${sheet.title}`,
      `BPM: ${Math.round(sheet.bpm)} | Tonalità: ${displayedKey} | Lingua: ${sheet.language.toUpperCase()}`,
      '',
    ];
    for (const sec of sheet.sections) {
      out.push(`## ${sec.label}`);
      for (const ln of sec.lines) {
        const cleanText = ln.line_text.replace(' __INSTRUMENTAL_ZONE__', '').replace('__INSTRUMENTAL_ZONE__', '').trimEnd();
        const details = ln.chords_detail.length
          ? ln.chords_detail.map((c) => ({
              label: formatChordForDisplay(c.chord_label, { notation, semitones, vocabMode }),
              pos: c.char_position,
            }))
          : ln.chords_above.map((c, idx) => ({
              label: formatChordForDisplay(c, { notation, semitones, vocabMode }),
              pos: ln.chord_positions[idx] ?? 0,
            }));
        if (details.length) {
          if (cleanText.startsWith('[') && details.length > 8) {
            for (let cIdx = 0; cIdx < details.length; cIdx += 8) {
              out.push(
                details
                  .slice(cIdx, cIdx + 8)
                  .map((d) => d.label)
                  .join('   ')
              );
            }
          } else {
            let buf = ' '.repeat(Math.max(cleanText.length + 16, 80)).split('');
            let minNext = 0;
            for (const d of details) {
              const p = Math.max(minNext, d.pos);
              while (buf.length < p + d.label.length + 2) buf.push(' ');
              for (let k = 0; k < d.label.length; k++) buf[p + k] = d.label[k];
              minNext = p + d.label.length + 1;
            }
            out.push(buf.join('').trimEnd());
          }
        }
        out.push(cleanText);
        out.push('');
      }
    }
    await navigator.clipboard.writeText(out.join('\n'));
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleExportPdf = async () => {
    if (exportingPdf) return;
    setExportingPdf(true);
    setPdfProgress(14);
    const timer = window.setInterval(() => {
      setPdfProgress((prev) =>
        prev < 88 ? Math.min(88, prev + Math.max(2, (88 - prev) * 0.18)) : prev
      );
    }, 120);

    try {
      const url = api.getExportUrl(project.project_id, 'pdf', {
        notation,
        semitones,
        vocabMode,
      });
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Errore generazione PDF (HTTP ${resp.status})`);
      }
      const blob = await resp.blob();
      const disp = resp.headers.get('Content-Disposition') || '';
      const match = disp.match(/filename="([^"]+)"/i);
      const fallbackName = `${sheet.title.replace(/[^\w\-]+/g, '_') || project.project_id}.pdf`;
      const filename = match?.[1] || fallbackName;

      window.clearInterval(timer);
      setPdfProgress(100);

      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = objUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(objUrl), 1500);

      await new Promise((resolve) => window.setTimeout(resolve, 220));
    } catch (err) {
      alert(err instanceof Error ? err.message : 'Errore durante la generazione del PDF');
    } finally {
      window.clearInterval(timer);
      setExportingPdf(false);
      setPdfProgress(0);
    }
  };

  // In caso di vecchi progetti con intervalli sovrapposti vince l’ultimo attacco.
  const activeChord = useMemo(() => {
    if (!isPlaying) return;
    let active: AlignedChord | undefined;
    for (const section of sheet.sections)
      for (const line of section.lines)
        for (const chord of line.chords_detail)
          if (currentTime >= chord.start_time && currentTime < chord.end_time &&
              (!active || active.start_time < chord.start_time)) active = chord;
    return active;
  }, [sheet, currentTime, isPlaying]);

  const renderLine = (line: AlignedLine, secIdx: number, lineIdx: number) => {
    const cleanText = line.line_text
      .replace(' __INSTRUMENTAL_ZONE__', '')
      .replace('__INSTRUMENTAL_ZONE__', '')
      .trimEnd();
    const isInstrumental = cleanText.startsWith('[');
    const isActiveLine = isPlaying && currentTime >= line.start_time - 0.15 && currentTime <= line.end_time + 0.25;

    // Prepara accordi posizionati senza sovrapposizioni visive (in colonne `ch`)
    const rawDetails: AlignedChord[] = line.chords_detail.length
      ? line.chords_detail
      : line.chords_above.map((lbl, idx) => ({
          id: `legacy_${secIdx}_${lineIdx}_${idx}`,
          chord_label: lbl,
          char_position: line.chord_positions[idx] ?? 0,
          start_time: line.start_time,
          end_time: line.end_time,
          confidence: 1.0,
          candidates: [],
        }));

    const rowEnds: number[] = [];
    const placed = rawDetails.map((cd) => {
      const displayLabel = formatChordForDisplay(cd.chord_label, {
        notation,
        semitones,
        vocabMode,
      });
      const enLabel = toCanonicalEnChord(cd.chord_label, semitones, vocabMode);
      const col = cd.char_position;
      let lane = rowEnds.findIndex(end => end <= col);
      if (lane < 0) lane = rowEnds.length;
      rowEnds[lane] = col + displayLabel.length + 2;
      return { cd, displayLabel, enLabel, col, lane, isChordActive: cd === activeChord };
    });

    const minRowCh = Math.max(cleanText.length + 4, ...rowEnds);

    return (
      <div
        key={`${secIdx}-${lineIdx}`}
        data-active-line={isActiveLine ? 'true' : 'false'}
        className={`group min-w-0 rounded-xl px-3 py-1.5 transition-colors ${
          isActiveLine
            ? lightMode
              ? 'bg-amber-100/80 ring-1 ring-amber-400/70'
              : 'bg-[#FFD300]/10 ring-1 ring-[#FFD300]/40'
            : lightMode
            ? 'hover:bg-stone-200/50'
            : 'hover:bg-zinc-800/35'
        }`}
      >
        {isInstrumental ? (
          <div className="w-full min-w-0">
            {placed.length > 0 && (
              <div
                className="font-sheet mb-1.5 flex w-full flex-wrap items-center gap-x-2.5 gap-y-2 select-none"
                style={{ fontSize: `${fontSize}px` }}
              >
                {placed.map(({ cd, displayLabel, enLabel, isChordActive }) => (
                  <button
                    key={cd.id}
                    onClick={() => setEditingChord({ chord: cd, maxLen: cleanText.length })}
                    onMouseEnter={() => setHoveredChord({ en: enLabel, display: displayLabel })}
                    onMouseLeave={() => setHoveredChord(null)}
                    className={`rounded-md border px-2 py-0.5 font-bold leading-snug transition ${
                      isChordActive
                        ? 'scale-105 border-[#FFD300] bg-[#FFD300] text-black shadow-sm'
                        : lightMode
                        ? 'border-red-300/60 bg-red-50 text-red-700 hover:bg-red-100'
                        : 'border-red-500/20 bg-red-500/5 text-[#FF6B6B] hover:border-[#FFD300]/50 hover:bg-[#FFD300]/15 hover:text-[#FFD300]'
                    }`}
                    title="Ascolta e correggi l’accordo"
                  >
                    {displayLabel}
                  </button>
                ))}
              </div>
            )}
            <div
              className={`font-sheet leading-relaxed ${
                lightMode ? 'italic text-stone-500' : 'italic text-zinc-500'
              }`}
              style={{ fontSize: `${fontSize}px` }}
            >
              <span
                onClick={() => onSeekAndPlay(line.start_time)}
                className="cursor-pointer hover:underline"
              >
                {cleanText}
              </span>
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto">
            {placed.length > 0 && (
              <div
                className="font-sheet relative mb-0.5 select-none"
                style={{
                  fontSize: `${fontSize}px`,
                  height: `${Math.round(fontSize * 1.65 * rowEnds.length)}px`,
                  minWidth: `${minRowCh}ch`,
                }}
              >
                {placed.map(({ cd, displayLabel, enLabel, col, lane, isChordActive }) => (
                  <button
                    key={cd.id}
                    onClick={() => setEditingChord({ chord: cd, maxLen: cleanText.length })}
                    onMouseEnter={() => setHoveredChord({ en: enLabel, display: displayLabel })}
                    onMouseLeave={() => setHoveredChord(null)}
                    style={{ left: `${col}ch`, top: lane * fontSize * 1.65 }}
                    className={`absolute top-0 rounded px-1 py-0.5 font-bold leading-none transition ${
                      isChordActive
                        ? 'scale-105 bg-[#FFD300] text-black shadow-sm'
                        : lightMode
                        ? 'text-red-700 hover:bg-red-100'
                        : 'text-[#FF6B6B] hover:bg-[#FFD300]/20 hover:text-[#FFD300]'
                    }`}
                    title="Ascolta, correggi o sposta l’accordo nel testo"
                  >
                    {displayLabel}
                  </button>
                ))}
              </div>
            )}

            {/* Riga Testo (parole cliccabili per seek istantaneo) */}
            <div
              className={`font-sheet whitespace-pre leading-relaxed ${
                lightMode ? 'text-stone-900' : 'text-zinc-100'
              }`}
              style={{ fontSize: `${fontSize}px` }}
            >
              {line.words && line.words.length > 0 ? (
                line.words.map((w, wIdx) => {
                  const isWordActive =
                    isPlaying && currentTime >= w.start_time - 0.05 && currentTime <= w.end_time + 0.1;
                  return (
                    <React.Fragment key={`${w.start_time}-${wIdx}`}>
                      <span
                        onClick={() => onSeekAndPlay(w.start_time)}
                        className={`cursor-pointer rounded-xs transition ${
                          isWordActive
                            ? lightMode
                              ? 'bg-amber-300 font-bold text-black'
                              : 'bg-[#FFD300]/30 font-bold text-[#FFD300]'
                            : lightMode
                            ? 'hover:bg-stone-300/60'
                            : 'hover:bg-zinc-700/60'
                        }`}
                        title={`Vai a ${formatTimeMMSS(w.start_time)}`}
                      >
                        {w.text}
                      </span>
                      {wIdx < line.words.length - 1 ? ' ' : ''}
                    </React.Fragment>
                  );
                })
              ) : (
                <span
                  onClick={() => onSeekAndPlay(line.start_time)}
                  className="cursor-pointer hover:underline"
                >
                  {cleanText}
                </span>
              )}
            </div>
          </div>
        )}
      </div>
    );
  };

  return (
    <div
      className={`flex h-full flex-col overflow-hidden ${
        lightMode ? 'bg-[#FAF9F5] text-stone-900' : 'bg-[#121212] text-zinc-100'
      }`}
    >
      {/* Sticky Toolbar stile "Accordi e Spartiti Pro" */}
      <div
        className={`flex flex-wrap items-center gap-2 border-b px-4 py-2.5 text-xs ${
          lightMode
            ? 'border-stone-300 bg-[#F2EFE7]'
            : 'border-zinc-800 bg-[#181818]'
        }`}
      >
        {/* Notazione C-D-E <-> Do-Re-Mi */}
        <div
          className={`flex items-center rounded-lg border p-0.5 ${
            lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
          }`}
        >
          <button
            onClick={() => onNotationChange('en')}
            className={`rounded-md px-2 py-1 font-bold transition ${
              notation === 'en' ? 'bg-[#FFD300] text-black' : 'text-zinc-400 hover:text-current'
            }`}
          >
            C D E
          </button>
          <button
            onClick={() => onNotationChange('it')}
            className={`rounded-md px-2 py-1 font-bold transition ${
              notation === 'it' ? 'bg-[#FFD300] text-black' : 'text-zinc-400 hover:text-current'
            }`}
          >
            Do Re Mi
          </button>
        </div>

        {/* Complessità Completi <-> Semplificati */} <Info topic="chords" />
        <button
          onClick={() => onVocabModeChange(vocabMode === 'full' ? 'simplified' : 'full')}
          className={`rounded-lg border px-2.5 py-1.5 font-bold transition ${
            lightMode
              ? 'border-stone-300 bg-white text-stone-800 hover:border-red-500'
              : 'border-zinc-700 bg-[#111] text-zinc-200 hover:border-[#FFD300]'
          }`}
        >
          {vocabMode === 'full' ? 'Completi (7/maj7)' : 'Semplificati (Triadi)'}
        </button>

        {/* Traspositore - / 0 / + */}
        <div
          className={`flex items-center gap-1 rounded-lg border px-1.5 py-0.5 ${
            lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
          }`}
        >
          <button
            onClick={() => {
              setCapoApplied(false);
              onSemitonesChange(Math.max(-12, semitones - 1));
            }}
            className="rounded p-1 hover:bg-zinc-700/40"
            title="Abbassa di 1 semitono"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={() => {
              setCapoApplied(false);
              onSemitonesChange(0);
            }}
            className="min-w-[54px] text-center font-mono font-bold"
            title="Ripristina tonalità originale"
          >
            {semitones === 0 ? 'Orig.' : `${semitones > 0 ? '+' : ''}${semitones} st`}
          </button>
          <button
            onClick={() => {
              setCapoApplied(false);
              onSemitonesChange(Math.min(12, semitones + 1));
            }}
            className="rounded p-1 hover:bg-zinc-700/40"
            title="Alza di 1 semitono"
          >
            <Plus className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Smart Capo Badge */} <Info topic="transpose" />
        {capo && capo.best_fret > 0 && (
          <button
            onClick={handleToggleCapo}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 font-bold transition ${
              capoApplied
                ? 'border-emerald-500 bg-emerald-500/20 text-emerald-400'
                : 'border-[#FFD300]/50 bg-[#FFD300]/10 text-[#FFD300] hover:bg-[#FFD300]/20'
            }`}
            title="Applica la trasposizione per suonare con accordi aperti usando il capotasto"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {capoApplied
              ? `Capotasto ${capo.best_fret}° attivo`
              : `Consiglio Capotasto: ${capo.best_fret}° tasto`}
          </button>
        )}

        {/* Autoscroll */}
        <div
          className={`flex items-center gap-1.5 rounded-lg border px-2 py-1 ${
            lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
          }`}
        >
          <ScrollText className="h-3.5 w-3.5 text-[#FFD300]" />
          <span className="font-semibold">Scorrimento <Info topic="scroll" /></span>
          {[0, 1, 2, 3, 4].map((spd) => (
            <button
              key={spd}
              onClick={() => setAutoscrollSpeed(spd)}
              className={`rounded px-1.5 py-0.5 font-mono text-[11px] font-bold ${
                autoscrollSpeed === spd
                  ? 'bg-[#FFD300] text-black'
                  : 'text-zinc-400 hover:text-current'
              }`}
            >
              {spd === 0 ? 'Auto' : `${spd}×`}
            </button>
          ))}
        </div>

        {/* Diagrammi Toggle + Chitarra/Piano */}
        <div className="flex items-center gap-1">
          <button
            onClick={() => setShowDiagrams((v) => !v)}
            className={`rounded-lg border px-2 py-1.5 font-semibold ${
              showDiagrams
                ? 'border-[#FFD300]/60 bg-[#FFD300]/15 text-[#FFD300]'
                : lightMode
                ? 'border-stone-300 bg-white text-stone-600'
                : 'border-zinc-700 bg-[#111] text-zinc-400'
            }`}
          >
            Diagrammi
          </button>
          <Info topic="diagrams" />
          {showDiagrams && (
            <button
              onClick={() =>
                setDiagramInstrument((i) => (i === 'guitar' ? 'piano' : 'guitar'))
              }
              className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 font-semibold ${
                lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
              }`}
              title="Cambia tra diagrammi Chitarra e Pianoforte"
            >
              {diagramInstrument === 'guitar' ? (
                <>
                  <Guitar className="h-3.5 w-3.5 text-[#FFD300]" /> Chitarra
                </>
              ) : (
                <>
                  <Piano className="h-3.5 w-3.5 text-[#FFD300]" /> Piano
                </>
              )}
            </button>
          )}
        </div>

        {/* Right Group: Zoom, Lyrics Edit, Theme, Exports */}
        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setFontSize((s) => Math.max(11, s - 1))}
            className={`rounded-lg border px-2 py-1.5 font-bold ${
              lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
            }`}
          >
            A-
          </button>
          <button
            onClick={() => setFontSize((s) => Math.min(24, s + 1))}
            className={`rounded-lg border px-2 py-1.5 font-bold ${
              lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
            }`}
          >
            A+
          </button>
          <Info topic="view" />

          <button
            onClick={onOpenLyricsEditor}
            className="flex items-center gap-1 rounded-lg border border-[#FFD300]/50 bg-[#FFD300]/10 px-2.5 py-1.5 font-bold text-[#FFD300] hover:bg-[#FFD300]/20"
          >
            <Edit3 className="h-3.5 w-3.5" /> Testo
          </button>

          <button
            onClick={onToggleLightMode}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 font-semibold ${
              lightMode
                ? 'border-stone-400 bg-stone-800 text-white'
                : 'border-zinc-700 bg-[#111] text-zinc-200 hover:border-zinc-500'
            }`}
            title="Alterna Tema Scuro Studio e Carta Chiara stile Accordi e Spartiti"
          >
            {lightMode ? <Moon className="h-3.5 w-3.5" /> : <Sun className="h-3.5 w-3.5 text-[#FFD300]" />}
            {lightMode ? 'Scuro' : 'Carta'}
          </button>

          <button
            onClick={handleCopyPlain}
            className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 font-semibold ${
              lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
            }`}
          >
            {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
            {copied ? 'Copiato' : 'Copia'}
          </button>

          <Info topic="sheet" />
          <button
            type="button"
            disabled={exportingPdf}
            onClick={handleExportPdf}
            className="flex items-center gap-1 rounded-lg bg-[#FFD300] px-2.5 py-1.5 font-bold text-black transition hover:bg-[#FFE344] disabled:cursor-wait disabled:opacity-60"
            title="Genera e scarica il canzoniere in PDF"
          >
            {exportingPdf ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}{' '}
            PDF
          </button>
          <a
            href={api.getExportUrl(project.project_id, 'md', { notation, semitones, vocabMode })}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 font-semibold ${
              lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
            }`}
            title="Scarica Markdown (.md)"
          >
            <FileText className="h-3.5 w-3.5" /> MD
          </a>
          <a
            href={api.getExportUrl(project.project_id, 'cho', { notation, semitones, vocabMode })}
            className={`flex items-center gap-1 rounded-lg border px-2 py-1.5 font-semibold ${
              lightMode ? 'border-stone-300 bg-white' : 'border-zinc-700 bg-[#111]'
            }`}
            title="Scarica ChordPro (.cho)"
          >
            <FileCode2 className="h-3.5 w-3.5" /> .CHO
          </a>
        </div>
      </div>

      {/* Contenuto Scrollabile del Canzoniere */}
      <div ref={scrollRef} className="relative flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto max-w-4xl">
          {/* Header Brano + Telemetria */}
          <div className="mb-6 flex flex-wrap items-end justify-between gap-4 border-b border-zinc-700/40 pb-4">
            <div>
              <h1 className="text-3xl font-black tracking-tight">{sheet.title}</h1>
              <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs font-semibold">
                <span className="rounded-md bg-[#FFD300] px-2 py-0.5 text-black">
                  Tonalità: {displayedKey}
                </span>
                <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-zinc-200">
                  {Math.round(sheet.bpm)} BPM
                </span>
                <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-zinc-200">
                  Lingua: {sheet.language.toUpperCase()}
                </span>
                <span className="rounded-md bg-zinc-800 px-2 py-0.5 text-zinc-300">
                  Durata: {formatTimeMMSS(sheet.duration_seconds)}
                </span>
                <span className="rounded-md bg-emerald-950/70 px-2 py-0.5 text-emerald-400">
                  Testo: {project.transcript.lyrics_source.toUpperCase()}
                </span>
              </div>
            </div>
            <p className="text-xs text-zinc-500">
              💡 Clicca su una <strong>parola</strong> per ascoltare da lì · Clicca su un <strong>accordo</strong> per correggerlo o spostarlo nel testo
            </p>
          </div>

          {/* Galleria Diagrammi Accordi del Brano */}
          {showDiagrams && uniqueChords.length > 0 && (
            <div className="mb-7">
              <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-zinc-400">
                Accordi nel brano ({uniqueChords.length}) — {diagramInstrument === 'guitar' ? 'Chitarra' : 'Pianoforte'}
              </p>
              <div className="flex flex-wrap gap-2">
                {uniqueChords.slice(0, 14).map((c) => (
                  <ChordDiagram
                    key={c.display}
                    enChord={c.en}
                    displayLabel={c.display}
                    instrument={diagramInstrument}
                    lightMode={lightMode}
                    compact
                  />
                ))}
              </div>
            </div>
          )}

          {/* Sezioni del Canzoniere */}
          <div className="space-y-7 pb-24">
            {sheet.sections.map((section, secIdx) => (
              <section key={`${section.label}-${secIdx}`}>
                <div className="mb-2 flex items-center gap-3">
                  <button
                    onClick={() => onSeekAndPlay(section.start_time)}
                    className={`flex items-center gap-1.5 text-sm font-black uppercase tracking-wider hover:underline ${
                      lightMode ? 'text-amber-700' : 'text-[#FFD300]'
                    }`}
                  >
                    <Play className="h-3.5 w-3.5 fill-current" />
                    {section.label}
                  </button>
                  <span className="font-mono text-xs text-zinc-500">
                    ({formatTimeMMSS(section.start_time)} – {formatTimeMMSS(section.end_time)})
                  </span>
                </div>
                <div className="space-y-2">
                  {section.lines.map((ln, lineIdx) => renderLine(ln, secIdx, lineIdx))}
                </div>
              </section>
            ))}
          </div>
        </div>

        {/* Floating Hover Chord Diagram Tooltip */}
        {hoveredChord && !editingChord && (
          <div className="pointer-events-none fixed bottom-24 right-6 z-40 drop-shadow-2xl">
            <ChordDiagram
              enChord={hoveredChord.en}
              displayLabel={hoveredChord.display}
              instrument={diagramInstrument}
              lightMode={lightMode}
            />
          </div>
        )}
      </div>

      {/* Interactive Click-on-Chord AI Popover */}
      {editingChord && (
        <ChordPopover
          chord={editingChord.chord}
          maxLineLength={editingChord.maxLen}
          notation={notation}
          semitones={semitones}
          vocabMode={vocabMode}
          diagramInstrument={diagramInstrument}
          lightMode={lightMode}
          onSelectLabel={async (chordId, newEnLabel) => {
            await onPatchChord({ chord_id: chordId, new_label: newEnLabel });
            setEditingChord(null);
          }}
          onMovePosition={async (chordId, newPos) => {
            await onPatchChord({ chord_id: chordId, new_char_position: newPos });
            setEditingChord((prev) =>
              prev ? { ...prev, chord: { ...prev.chord, char_position: newPos } } : null
            );
          }}
          onDelete={async (chordId) => {
            await onPatchChord({ chord_id: chordId, delete: true });
            setEditingChord(null);
          }}
          onPlayFromChord={(t) => {
            onSeekAndPlay(t);
          }}
          onClose={() => setEditingChord(null)}
        />
      )}

      {/* Full-screen Semi-Transparent Grey Loading Overlay during On-Demand PDF Generation */}
      {exportingPdf && (
        <div
          role="status"
          aria-live="polite"
          className="fixed inset-0 z-50 flex items-center justify-center bg-zinc-900/70 backdrop-blur-[2px]"
        >
          <div className="w-full max-w-sm rounded-2xl border border-zinc-700/80 bg-[#171717] p-6 text-center shadow-2xl">
            <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-[#FFD300]/15 text-[#FFD300]">
              <Loader2 className="h-6 w-6 animate-spin" />
            </div>
            <p className="text-sm font-black tracking-tight text-white">
              Generazione PDF in corso...
            </p>
            <p className="mt-1 truncate text-xs text-zinc-400">
              {sheet.title} · {notation === 'it' ? 'Do-Re-Mi' : 'C-D-E'}
              {semitones !== 0 ? ` (${semitones > 0 ? '+' : ''}${semitones} st)` : ''}
            </p>
            <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-zinc-800">
              <div
                className="h-full rounded-full bg-[#FFD300] transition-all duration-150 ease-out"
                style={{ width: `${Math.round(pdfProgress)}%` }}
              />
            </div>
            <p className="mt-2 font-mono text-[11px] font-bold text-[#FFD300]">
              {Math.round(pdfProgress)}%
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
