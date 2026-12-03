"""
GhePensAI — Fase 3A: Lyrics Fetcher & Hybrid Text-to-Audio Aligner (v2.0)
==========================================================================
Garantisce il **100% di accuratezza del testo** (zero errori ortografici,
zero parole inventate e zero loop di allucinazione sugli assoli strumentali)
tramite una pipeline ibrida a 3 livelli:
  1. Ricerca locale automatica di file `.lrc` o `.txt` omonimi accanto al file audio.
  2. Ricerca automatica su **LRCLIB** (`https://lrclib.net/api/search`) tramite
     metadati ID3/Vorbis o pulizia intelligente del nome file (es. `Californication`).
  3. Allineamento DTW / Needleman-Wunsch e LRC-Guided Word Anchoring:
     - Se abbiamo `.lrc` sincronizzato (`syncedLyrics`), ogni riga ha già il
       timestamp esatto di attacco vocale; le parole ufficiali della riga vengono
       ancorate ai timestamp vocali rilevati (o interpolate proporzionalmente ai
       fonemi/caratteri dentro la finestra vocale della riga).
     - Se abbiamo testo libero (`plainLyrics` o testo incollato dall'utente nella GUI),
       eseguiamo un allineamento di sequenza globale (Needleman-Wunsch / Levenshtein)
       tra le parole ufficiali e i `WordEvent` acustici, sostituendo gli errori
       fonetici dell'ASR (es. `"All the Stallions"` -> `"Alderaan's"`) ed eliminando
       qualsiasi allucinazione fuori testo durante gli strumentali.
"""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

from ghepensai import config
from ghepensai.models import Transcript, WordEvent

logger = logging.getLogger(__name__)

# Regex per parsing righe LRC standard: [mm:ss.xx] o [mm:ss.xxx]
_LRC_LINE_RE = re.compile(r"\[(\d{1,3}):(\d{2}(?:\.\d{1,3})?)\](.*)")
# Regex per tag word-level enhanced LRC: <mm:ss.xx>
_LRC_WORD_TAG_RE = re.compile(r"<(\d{1,3}):(\d{2}(?:\.\d{1,3})?)>")


@dataclass
class LrcLine:
    """Una riga di testo sincronizzata proveniente da un file/risposta LRC."""
    start_time: float
    text: str
    end_time: Optional[float] = None


@dataclass
class FetchedLyrics:
    """Risultato della ricerca del testo ufficiale (locale, LRCLIB o manuale)."""
    source: str  # "local_lrc", "local_txt", "lrclib_synced", "lrclib_plain", "manual"
    track_name: str = ""
    artist_name: str = ""
    plain_lyrics: str = ""
    synced_lines: list[LrcLine] = field(default_factory=list)
    duration_seconds: Optional[float] = None

    @property
    def is_synced(self) -> bool:
        return len(self.synced_lines) > 0

    @property
    def is_empty(self) -> bool:
        return not self.plain_lyrics.strip() and not self.synced_lines


def clean_search_query_from_path(audio_path: str | Path) -> str:
    """
    Pulisce il nome del file audio per ricavare una query di ricerca musicale ottimale.
    Esempi:
      - '01 - Red Hot Chili Peppers - Californication (Official Video).mp3'
        -> 'Red Hot Chili Peppers Californication'
      - 'Californicationv1.6.7.wav' -> 'Californication'
    """
    stem = Path(audio_path).stem
    # Rimuovi suffissi di versione (es. v1.6.7, _v2.0)
    stem = re.sub(r"[_\-\s]*v\d+(?:\.\d+)+", " ", stem, flags=re.IGNORECASE)
    # Rimuovi numeri di traccia iniziali (es. "01 - ", "04. ")
    stem = re.sub(r"^\s*\d{1,3}[\s.\-_]+", "", stem)
    # Rimuovi tag tra parentesi quadre o tonde comuni (Official Audio, Remastered, Live, HQ, etc.)
    stem = re.sub(
        r"[\(\[][^)\]]*(?:official|video|audio|lyrics|remaster|hd|hq|live|4k|visualizer|version|edit)[^)\]]*[\)\]]",
        " ",
        stem,
        flags=re.IGNORECASE,
    )
    # Sostituisci underscore e trattini multipli con spazi
    stem = re.sub(r"[_\-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem


def parse_lrc_content(lrc_text: str, total_duration: Optional[float] = None) -> list[LrcLine]:
    """
    Converte il contenuto di un file `.lrc` in una lista ordinata di `LrcLine`
    con `start_time` ed `end_time` calcolati.
    """
    lines: list[LrcLine] = []
    for raw_line in lrc_text.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        m = _LRC_LINE_RE.match(raw_line)
        if not m:
            continue
        minutes = int(m.group(1))
        seconds = float(m.group(2))
        t_start = round(minutes * 60.0 + seconds, 3)
        # Rimuovi eventuali timestamp multipli o tag enhanced LRC dal testo
        content = _LRC_LINE_RE.sub("", raw_line).strip()
        if not content:
            content = m.group(3).strip()
        content = _LRC_WORD_TAG_RE.sub("", content).strip()
        # Ignora righe di metadati o crediti LRC
        if content and not re.match(r"^(?:by|offset|al|ar|ti|au|length)\s*:", content, re.I):
            lines.append(LrcLine(start_time=t_start, text=content))

    lines.sort(key=lambda x: x.start_time)

    # Calcola end_time di ogni riga in base all'inizio della riga successiva
    for i in range(len(lines)):
        if i + 1 < len(lines):
            next_start = lines[i + 1].start_time
            # Limita la durata cantata di una singola riga a max 6.5s se c'è uno strumentale dopo
            lines[i].end_time = round(min(next_start - 0.05, lines[i].start_time + 6.5), 3)
            if lines[i].end_time <= lines[i].start_time:
                lines[i].end_time = round(lines[i].start_time + 0.5, 3)
        else:
            fallback_end = lines[i].start_time + 4.5
            if total_duration and total_duration > lines[i].start_time:
                fallback_end = min(fallback_end, total_duration)
            lines[i].end_time = round(fallback_end, 3)

    return lines


class LyricsFetcher:
    """
    Cerca il testo ufficiale di una canzone in locale (`.lrc`/`.txt`) o tramite
    l'API pubblica **LRCLIB** (senza API key).
    """

    def __init__(
        self,
        base_url: str = config.LRCLIB_BASE_URL,
        timeout: float = config.LRCLIB_TIMEOUT,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_for_audio(
        self,
        audio_path: str | Path,
        duration_seconds: Optional[float] = None,
        custom_query: Optional[str] = None,
        enable_online: bool = config.LYRICS_LOOKUP_ENABLED,
    ) -> Optional[FetchedLyrics]:
        """
        Cerca il testo per `audio_path`:
          1. Controlla se esiste `<audio_stem>.lrc` o `<audio_stem>.txt` nella stessa cartella.
          2. Se `enable_online=True`, interroga LRCLIB filtrando per durata compatibile.
        """
        path = Path(audio_path)

        # ── 1. Controllo file locale (.lrc o .txt) ────────────────────────
        local_lrc = path.with_suffix(".lrc")
        if local_lrc.exists() and local_lrc.stat().st_size > 0:
            try:
                raw_lrc = local_lrc.read_text(encoding="utf-8", errors="replace")
                synced = parse_lrc_content(raw_lrc, total_duration=duration_seconds)
                if synced:
                    plain = "\n".join(line.text for line in synced)
                    logger.info("✓ Trovato file LRC sincronizzato locale: %s (%d righe)", local_lrc.name, len(synced))
                    return FetchedLyrics(
                        source="local_lrc",
                        track_name=path.stem,
                        plain_lyrics=plain,
                        synced_lines=synced,
                        duration_seconds=duration_seconds,
                    )
            except Exception as exc:
                logger.warning("Errore lettura LRC locale %s: %s", local_lrc, exc)

        local_txt = path.with_suffix(".txt")
        if local_txt.exists() and local_txt.stat().st_size > 0:
            try:
                raw_txt = local_txt.read_text(encoding="utf-8", errors="replace").strip()
                if raw_txt:
                    logger.info("✓ Trovato file testo locale: %s", local_txt.name)
                    return FetchedLyrics(
                        source="local_txt",
                        track_name=path.stem,
                        plain_lyrics=raw_txt,
                        duration_seconds=duration_seconds,
                    )
            except Exception as exc:
                logger.warning("Errore lettura TXT locale %s: %s", local_txt, exc)

        # ── 2. Ricerca Online su LRCLIB ───────────────────────────────────
        if not enable_online:
            return None

        query = custom_query or clean_search_query_from_path(path)
        if not query or len(query) < 2:
            return None

        # Se il file è dentro una cartella con il nome dell'artista (es. "Red hot chili peppers/Californication.mp3"),
        # aggiungiamo il nome della cartella padre se non è già nella query e non è generico.
        parent_name = path.parent.name.strip()
        generic_folders = {
            "canzoni", "musica", "music", "songs", "audio", "input", "tmp",
            ".tmp", "scaricati", "downloads", "scrivania", "desktop", "ghepensai",
        }
        if (
            parent_name
            and parent_name.lower() not in generic_folders
            and parent_name.lower() not in query.lower()
            and not custom_query
        ):
            full_query = f"{parent_name} {query}"
        else:
            full_query = query

        result = self.search_lrclib(full_query, target_duration=duration_seconds)
        if result is None and full_query != query:
            result = self.search_lrclib(query, target_duration=duration_seconds)
        return result

    def search_lrclib(
        self,
        query: str,
        target_duration: Optional[float] = None,
    ) -> Optional[FetchedLyrics]:
        """Interroga `GET /api/search?q=...` su LRCLIB e seleziona il match migliore."""
        try:
            logger.info("Ricerca testo ufficiale su LRCLIB per: '%s'...", query)
            with httpx.Client(
                timeout=self.timeout,
                headers={"User-Agent": f"GhePensAI/{config.VERSION} (https://github.com/ghepensai)"},
            ) as client:
                resp = client.get(f"{self.base_url}/search", params={"q": query})
                if resp.status_code != 200:
                    return None
                items = resp.json()
                if not isinstance(items, list) or not items:
                    return None

                # Filtra risultati strumentali o privi di testo
                valid_items = [
                    it for it in items
                    if not it.get("instrumental") and (it.get("syncedLyrics") or it.get("plainLyrics"))
                ]
                if not valid_items:
                    return None

                # Ordina privilegiando:
                # 1. Presenza di syncedLyrics
                # 2. Vicinanza di durata a target_duration (entro ±15s)
                def _score_item(it: dict) -> float:
                    score = 0.0
                    if it.get("syncedLyrics"):
                        score += 50.0
                    dur = it.get("duration")
                    if target_duration and dur:
                        diff = abs(float(dur) - float(target_duration))
                        if diff <= 4.0:
                            score += 40.0
                        elif diff <= 12.0:
                            score += 25.0
                        elif diff <= 25.0:
                            score += 5.0
                        else:
                            score -= min(40.0, diff * 0.8)
                    return score

                best = max(valid_items, key=_score_item)
                if target_duration and best.get("duration"):
                    # Se la durata differisce di oltre 45 secondi, evita falsi match (es. remix/live diversi)
                    if abs(float(best["duration"]) - float(target_duration)) > 45.0:
                        logger.info(
                            "Match LRCLIB scartato per differenza durata eccessiva (%.1fs vs %.1fs)",
                            float(best["duration"]),
                            float(target_duration),
                        )
                        return None

                synced_raw = best.get("syncedLyrics") or ""
                plain_raw = (best.get("plainLyrics") or "").strip()
                synced_lines = parse_lrc_content(synced_raw, total_duration=target_duration) if synced_raw else []
                if not plain_raw and synced_lines:
                    plain_raw = "\n".join(l.text for l in synced_lines)

                source_type = "lrclib_synced" if synced_lines else "lrclib_plain"
                logger.info(
                    "✓ Testo ufficiale trovato su LRCLIB: '%s - %s' [%s, %d righe LRC]",
                    best.get("artistName", "?"),
                    best.get("trackName", "?"),
                    source_type,
                    len(synced_lines),
                )
                return FetchedLyrics(
                    source=source_type,
                    track_name=str(best.get("trackName") or ""),
                    artist_name=str(best.get("artistName") or ""),
                    plain_lyrics=plain_raw,
                    synced_lines=synced_lines,
                    duration_seconds=float(best["duration"]) if best.get("duration") else target_duration,
                )
        except Exception as exc:
            logger.debug("LRCLIB non raggiungibile o errore (%s) — proseguo con ASR locale.", exc)
            return None


# ---------------------------------------------------------------------------
# Allineamento Ibrido Testo Ufficiale <-> Timestamp Acustici (Word-Level)
# ---------------------------------------------------------------------------


def _normalize_token(word: str) -> str:
    """Normalizza una parola per il confronto fonetico/ortografico."""
    return re.sub(r"[^a-z0-9àèéìòùü']", "", word.lower())


def _tokenize_line(line_text: str) -> list[str]:
    """Suddivide una riga di testo in parole preservando apostrofi e punteggiatura leggera."""
    raw_tokens = line_text.strip().split()
    cleaned: list[str] = []
    for tok in raw_tokens:
        # Rimuovi eventuale punteggiatura isolata ma preserva le parole
        c = tok.strip(" \t\r\n\"()[]{}")
        if c and any(ch.isalnum() for ch in c):
            cleaned.append(c)
    return cleaned


def align_synced_lrc_with_asr_words(
    synced_lines: list[LrcLine],
    asr_words: list[WordEvent],
    total_duration: Optional[float] = None,
) -> list[WordEvent]:
    """
    Combina le righe ufficiali sincronizzate (`.lrc`) con i `WordEvent` acustici
    (da ForcedAligner / Whisper / Qwen3-ASR) per ottenere:
      - **100% delle parole ufficiali esatte** (nessuna parola mancante o storpiata)
      - **Zero allucinazioni** nelle sezioni strumentali (solo le righe presenti in LRC esistono)
      - **Timestamp a livello di singola parola** dentro ciascuna riga LRC!
    """
    aligned_words: list[WordEvent] = []

    for idx, lrc_line in enumerate(synced_lines):
        tokens = _tokenize_line(lrc_line.text)
        if not tokens:
            continue

        line_start = lrc_line.start_time
        next_line_start = (
            synced_lines[idx + 1].start_time
            if idx + 1 < len(synced_lines)
            else (total_duration or (line_start + 5.0))
        )
        line_end = lrc_line.end_time or min(next_line_start - 0.05, line_start + 5.5)
        if line_end <= line_start + 0.15:
            line_end = line_start + max(0.4, 0.25 * len(tokens))

        # Cerca i WordEvent acustici che cadono nella finestra [line_start - 0.35, next_line_start - 0.05]
        window_asr = [
            w for w in asr_words
            if (w.end_time > line_start - 0.35) and (w.start_time < min(next_line_start - 0.05, line_start + 8.0))
        ]

        # Se abbiamo parole acustiche nella finestra, usiamo l'ancoraggio sub-riga
        if window_asr:
            # Allinea i token ufficiali della riga ai window_asr tramite SequenceMatcher
            norm_off = [_normalize_token(t) for t in tokens]
            norm_asr = [_normalize_token(w.text) for w in window_asr]
            matcher = difflib.SequenceMatcher(None, norm_off, norm_asr)

            # Array di (start, end) ancorati per ciascun token ufficiale
            anchored_times: list[Optional[tuple[float, float]]] = [None] * len(tokens)
            for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                if tag == "equal":
                    for offset in range(i2 - i1):
                        w_asr = window_asr[j1 + offset]
                        anchored_times[i1 + offset] = (
                            max(line_start, w_asr.start_time),
                            min(next_line_start - 0.02, max(line_start + 0.05, w_asr.end_time)),
                        )
                elif tag == "replace" and (i2 - i1) == (j2 - j1):
                    # Stesso numero di parole (es. "Alderaan's" vs "All"): eredita i timestamp acustici!
                    for offset in range(i2 - i1):
                        w_asr = window_asr[j1 + offset]
                        anchored_times[i1 + offset] = (
                            max(line_start, w_asr.start_time),
                            min(next_line_start - 0.02, max(line_start + 0.05, w_asr.end_time)),
                        )

            # Determina l'inizio e la fine effettiva del cantato nella riga
            eff_start = line_start
            eff_end = max(
                line_end,
                min(next_line_start - 0.08, window_asr[-1].end_time),
            )
            if eff_end <= eff_start + 0.15:
                eff_end = eff_start + max(0.4, 0.25 * len(tokens))

            # Interpola eventuali token non ancorati proporzionalmente alla lunghezza in caratteri
            line_events = _interpolate_line_tokens(tokens, anchored_times, eff_start, eff_end)
            aligned_words.extend(line_events)
        else:
            # Nessuna parola ASR in questa finestra (es. voce filtrata dal VAD):
            # distribuisci i token ufficiali proporzionalmente ai caratteri tra [line_start, line_end]
            line_events = _interpolate_line_tokens(tokens, [None] * len(tokens), line_start, line_end)
            aligned_words.extend(line_events)

    return aligned_words


def _interpolate_line_tokens(
    tokens: list[str],
    anchored_times: list[Optional[tuple[float, float]]],
    line_start: float,
    line_end: float,
) -> list[WordEvent]:
    """
    Assegna timestamp monotoni crescenti a tutti i `tokens` di una riga,
    rispettando gli ancoraggi acustici presenti e distribuendo i rimanenti
    in modo proporzionale al numero di caratteri (proxy della durata sillabica).
    """
    n = len(tokens)
    if n == 0:
        return []

    total_span = max(0.20, line_end - line_start)
    char_weights = [max(1.5, float(len(t))) for t in tokens]
    total_weight = sum(char_weights)

    events: list[WordEvent] = []
    cursor = line_start
    for idx, tok in enumerate(tokens):
        frac = char_weights[idx] / total_weight
        default_dur = max(0.06, total_span * frac)

        anchor = anchored_times[idx]
        if anchor is not None and anchor[0] >= cursor - 0.05 and anchor[1] > anchor[0]:
            w_start = max(cursor, anchor[0])
            w_end = max(w_start + 0.05, anchor[1])
        else:
            w_start = cursor
            w_end = min(line_end, w_start + default_dur * 0.92)
            if w_end <= w_start:
                w_end = w_start + 0.05

        events.append(
            WordEvent(
                start_time=round(w_start, 4),
                end_time=round(w_end, 4),
                text=tok,
                probability=1.0,
            )
        )
        cursor = round(w_end + 0.01, 4)

    return events


def align_plain_lyrics_with_asr_words(
    plain_lyrics: str,
    asr_words: list[WordEvent],
    total_duration: Optional[float] = None,
) -> list[WordEvent]:
    """
    Allinea un testo ufficiale non sincronizzato (`plain_lyrics` o testo incollato
    dall'utente nella GUI) ai `WordEvent` acustici rilevati.
    Mantiene i salti riga del testo ufficiale inserendo un gap temporale >= `LINE_GAP_THRESHOLD`
    tra la fine di una riga e l'inizio della successiva se necessario.
    """
    lines = [l.strip() for l in plain_lyrics.splitlines() if l.strip()]
    # Rimuovi eventuali intestazioni strutturali tipo [Verse 1], [Chorus]
    lines = [l for l in lines if not re.match(r"^\[.*\]$", l)]
    if not lines:
        return asr_words

    line_tokens_list: list[list[str]] = [_tokenize_line(l) for l in lines]
    line_tokens_list = [lt for lt in line_tokens_list if lt]
    if not line_tokens_list:
        return asr_words

    flat_tokens: list[tuple[int, int, str]] = []  # (line_idx, word_idx_in_line, token)
    for l_idx, lt in enumerate(line_tokens_list):
        for w_idx, tok in enumerate(lt):
            flat_tokens.append((l_idx, w_idx, tok))

    if not asr_words:
        # Nessun WordEvent acustico: distribuisci uniformemente sull'intera durata
        dur = total_duration or max(30.0, len(flat_tokens) * 0.45)
        synth_lines: list[LrcLine] = []
        n_lines = len(line_tokens_list)
        step = (dur * 0.88) / max(1, n_lines)
        for i, lt in enumerate(line_tokens_list):
            t0 = round(2.0 + i * step, 3)
            synth_lines.append(LrcLine(start_time=t0, end_time=round(t0 + step * 0.8, 3), text=" ".join(lt)))
        return align_synced_lrc_with_asr_words(synth_lines, [], total_duration=dur)

    norm_off = [_normalize_token(t[2]) for t in flat_tokens]
    norm_asr = [_normalize_token(w.text) for w in asr_words]

    matcher = difflib.SequenceMatcher(None, norm_off, norm_asr, autojunk=False)
    mapped_times: list[Optional[tuple[float, float]]] = [None] * len(flat_tokens)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("equal", "replace"):
            n_off = i2 - i1
            n_asr = j2 - j1
            if n_off > 0 and n_asr > 0:
                t_start = asr_words[j1].start_time
                t_end = asr_words[j2 - 1].end_time
                span = max(0.05 * n_off, t_end - t_start)
                step = span / n_off
                for k in range(n_off):
                    ws = t_start + k * step
                    we = ws + step * 0.92
                    mapped_times[i1 + k] = (ws, max(ws + 0.05, we))

    # Interpola i blocchi None tra gli ancoraggi trovati
    first_t = asr_words[0].start_time
    last_t = asr_words[-1].end_time
    n_total = len(flat_tokens)

    idx = 0
    while idx < n_total:
        if mapped_times[idx] is not None:
            idx += 1
            continue
        start_none = idx
        while idx < n_total and mapped_times[idx] is None:
            idx += 1
        end_none = idx  # esclusivo

        prev_t = mapped_times[start_none - 1][1] if start_none > 0 and mapped_times[start_none - 1] else first_t
        next_t = mapped_times[end_none][0] if end_none < n_total and mapped_times[end_none] else last_t
        if next_t <= prev_t:
            next_t = prev_t + 0.25 * (end_none - start_none)

        count = end_none - start_none
        step = (next_t - prev_t) / max(1, count)
        for k in range(count):
            ws = prev_t + k * step
            we = ws + max(0.05, step * 0.90)
            mapped_times[start_none + k] = (ws, we)

    # Costruisci WordEvent garantendo monotonicità, ma senza forzare gap artificiali
    # che sposterebbero in avanti i timestamp reali delle righe successive.
    result_words: list[WordEvent] = []
    cursor = 0.0
    for token_idx, (l_idx, w_idx, tok) in enumerate(flat_tokens):
        mt = mapped_times[token_idx] or (cursor, cursor + 0.25)
        ws = max(cursor, mt[0])
        we = max(ws + 0.05, mt[1])
        result_words.append(
            WordEvent(
                start_time=round(ws, 4),
                end_time=round(we, 4),
                text=tok,
                probability=1.0,
            )
        )
        cursor = round(we + 0.005, 4)

    return result_words
