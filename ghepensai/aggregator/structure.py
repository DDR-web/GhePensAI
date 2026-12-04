"""
GhePensAI — Fase 4: Structure Detector + LLM Refiner
=====================================================
Responsabilità:
  - Raggruppare le AlignedLine in chunk ("gruppi di N linee") e calcolarne
    un fingerprint armonico (frozenset di etichette accordo uniche).
  - Costruire la Self-Similarity Matrix (SSM) tramite similarità di Jaccard
    tra i fingerprint: SSM[i,j] = |A∩B| / |A∪B|.
  - Individuare sezioni ripetute tramite Union-Find sul grafo degli indici
    con SSM[i,j] ≥ similarity_threshold, producendo cluster di "stesso tipo".
  - Assegnare etichette musicali ai cluster in base a frequenza e posizione:
      · Cluster più ripetuto → "Ritornello"
      · Secondo cluster più ripetuto → "Strofa A", "Strofa B", …
      · Cluster singolo in posizione iniziale → "Intro"
      · Cluster singolo isolato → "Ponte"
  - Aggregare i chunk consecutivi con la stessa etichetta in SongSection.
  - (Opzionale) Raffinare la bozza Markdown con un LLM locale via LM Studio
    (server OpenAI-compatible su http://localhost:1234/v1), che agisce da
    "editor tipografico": aggiunge tag [x N] per le ripetizioni e uniforma
    la formattazione — SENZA MAI modificare accordi o testo cantato.

Matematica della SSM (Jaccard su frozenset armonici):
  Fingerprint_i = {c₁, c₂, …} ⊆ {"Am", "G", "F", …}  (accordi unici nel gruppo i)
  SSM[i,j] = |Fingerprint_i ∩ Fingerprint_j| / |Fingerprint_i ∪ Fingerprint_j|
  SSM[i,i] = 1.0  (diagonale principale)

  Blocchi diagonali ad alta similarità = sezioni musicalmente identiche.

LLM Refinement via LM Studio:
  - Backend: LM Studio con server OpenAI-compatible (localhost:1234/v1).
  - Modello target: Qwen 3.5 9B (configurabile).
  - Attivato con StructureConfig(llm_enabled=True).
  - Se LM Studio non è raggiungibile o restituisce risposta vuota, il modulo
    degrada silenziosamente alla bozza originale (fail-safe a tre livelli).
  - Il system prompt impone vincoli ASSOLUTI: il modello può SOLO modificare
    la formattazione Markdown, mai il testo cantato né gli accordi.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from ghepensai import config
from ghepensai.models import (
    AlignedLine,
    ChordTimeline,
    SongSection,
    SongSheet,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configurazione
# ---------------------------------------------------------------------------


@dataclass
class StructureConfig:
    """
    Parametri di configurazione per StructureDetector e LLMRefiner.

    Attributes:
        group_size:           Numero di AlignedLine per fingerprint group.
                              Valori tipici: 4 (un giro armonico standard)
                              o 2 (brani con struttura più densa).
        similarity_threshold: Soglia Jaccard [0,1] per considerare due gruppi
                              della stessa sezione. 0.65 = accordo al 65%.
        min_repeats_for_chorus: Numero minimo di ripetizioni per etichettare
                              un cluster come "Ritornello".
        llm_enabled:          Se True, attiva il raffinamento LLM post-rendering.
        llm_model:            Nome del modello Ollama da usare.
        llm_base_url:         URL base dell'API Ollama.
        llm_timeout:          Timeout in secondi per le chiamate Ollama.
        llm_temperature:      Temperatura del modello (0.1 = quasi-deterministico).
    """
    group_size:                int   = 4
    similarity_threshold:      float = 0.65
    min_repeats_for_chorus:    int   = 2
    llm_enabled:               bool  = False
    llm_model:                 str   = ""
    llm_base_url:              str   = ""
    llm_api_key:               str   = ""
    llm_timeout:               int   = 30
    llm_temperature:           float = 0.0     # Decodifica greedy pura — zero campionamento stocastico

# ---------------------------------------------------------------------------
# StructureDetector
# ---------------------------------------------------------------------------


class StructureDetector:
    """
    Rileva la struttura del brano (Intro / Strofa / Ritornello / Ponte)
    dalla sequenza di AlignedLine tramite Self-Similarity Matrix + clustering.

    La classe è stateless: ogni chiamata a detect() è indipendente.
    """

    def __init__(self, cfg: Optional[StructureConfig] = None) -> None:
        self.cfg = cfg or StructureConfig()

    # ── Metodo pubblico ────────────────────────────────────────────────────

    def detect(
        self,
        aligned_lines:    list[AlignedLine],
        chord_timeline:   ChordTimeline,
        bpm:              float,
        title:            str   = "Brano Sconosciuto",
        duration_seconds: float = 0.0,
        source_audio:     str   = "",
        language:         str   = "it",
        frame_embeddings: Optional[np.ndarray] = None,
        frame_times:      Optional[np.ndarray] = None,
    ) -> SongSheet:
        """
        Analizza la sequenza di AlignedLine e produce un SongSheet strutturato.

        Pipeline interna:
          1. Raggruppa le linee in chunk di group_size.
          2. Calcola il fingerprint armonico di ogni chunk.
          3. Costruisce la SSM (Jaccard).
          4. Clusterizza i chunk tramite Union-Find sulla SSM sogliata.
          5. Assegna etichette di sezione in base a frequenza e posizione.
          6. Unisce chunk consecutivi con la stessa etichetta in SongSection.
          7. Costruisce il SongSheet finale.

        Args:
            aligned_lines:    Lista di AlignedLine da ChordTextAligner.
            chord_timeline:   ChordTimeline (per chiave e bpm).
            bpm:              BPM del brano.
            title:            Titolo del brano.
            duration_seconds: Durata totale in secondi.
            source_audio:     Percorso al file audio originale.
            language:         Lingua del testo (default "it").

        Returns:
            SongSheet con sections, bpm, estimated_key, etc.
        """
        if not aligned_lines:
            logger.warning("Nessuna AlignedLine: SongSheet vuoto.")
            return SongSheet(
                title=title,
                bpm=bpm,
                estimated_key=chord_timeline.estimated_key,
                duration_seconds=max(duration_seconds, 0.01),
                source_audio=source_audio,
                language=language,
                generated_at=datetime.now().isoformat(),
            )

        # ── 1. Raggruppa in chunk ─────────────────────────────────────────
        groups = self._group_lines(aligned_lines)
        n      = len(groups)

        # ── 2. Fingerprint armonico ───────────────────────────────────────
        fingerprints = [self._compute_fingerprint(g) for g in groups]

        # ── 3. Self-Similarity Matrix (Armonica + Embedding Transformer BTC) ──
        ssm = self._compute_ssm(fingerprints)
        if (
            frame_embeddings is not None
            and frame_times is not None
            and len(frame_times) > 0
            and len(groups) > 1
        ):
            emb_ssm = self._compute_embedding_ssm(groups, frame_embeddings, frame_times)
            ssm = (0.55 * ssm + 0.45 * emb_ssm).astype(np.float32)
            np.fill_diagonal(ssm, 1.0)
        logger.debug("SSM calcolata: %dx%d chunk", n, n)

        # ── 4. Union-Find clustering ──────────────────────────────────────
        cluster_ids = self._cluster_groups(ssm)

        # ── 5. Etichette sezione ──────────────────────────────────────────
        section_labels = self._assign_labels(cluster_ids, groups)

        # ── 6 + 7. SongSection e SongSheet ────────────────────────────────
        sections = self._build_sections(groups, cluster_ids, section_labels)

        self._log_structure(sections)

        return SongSheet(
            title=title,
            bpm=bpm,
            estimated_key=chord_timeline.estimated_key,
            duration_seconds=max(duration_seconds, 0.01),
            sections=sections,
            source_audio=source_audio,
            language=language,
            generated_at=datetime.now().isoformat(),
        )

    # ── Grouping ──────────────────────────────────────────────────────────

    def _group_lines(
        self,
        lines: list[AlignedLine],
    ) -> list[list[AlignedLine]]:
        """
        Divide le AlignedLine in chunk fino a group_size righe:
          - Isola sempre le linee strumentali ([Strumentale], [Assolo], [Instrumental / Outro]).
          - Rispetta le pause tra stanze (>= 1.8s).
          - v3.0 Refrain Boundary Guard: separa sempre i versi ricorrenti (es. pre-ritornello
            o ritornello che si ripete nel brano) dai versi narrativi della strofa, evitando
            di lasciare la prima riga del ritornello intrappolata in coda alla strofa precedente.
        """
        if not lines:
            return []

        recurring_flags = self._detect_recurring_lyric_lines(lines)
        gs = self.cfg.group_size
        groups: list[list[AlignedLine]] = []
        current_group: list[AlignedLine] = []
        current_is_recurring: Optional[bool] = None

        for idx, line in enumerate(lines):
            is_instr = line.line_text.strip().startswith("[")
            if is_instr:
                if current_group:
                    groups.append(current_group)
                    current_group = []
                    current_is_recurring = None
                groups.append([line])
                continue

            is_rec = recurring_flags[idx]
            if current_group:
                gap = line.start_time - current_group[-1].end_time
                recurrence_flip = (
                    current_is_recurring is not None and is_rec != current_is_recurring
                )
                if len(current_group) >= gs or gap >= 1.8 or recurrence_flip:
                    groups.append(current_group)
                    current_group = [line]
                    current_is_recurring = is_rec
                else:
                    current_group.append(line)
            else:
                current_group = [line]
                current_is_recurring = is_rec

        if current_group:
            groups.append(current_group)
        return groups

    @staticmethod
    def _detect_recurring_lyric_lines(lines: list[AlignedLine], sim_thresh: float = 0.72) -> list[bool]:
        """Individua quali righe cantate si ripetono in punti diversi del brano (ritornello/refrain)."""
        import difflib
        import re as _re

        n = len(lines)
        flags = [False] * n
        norm_texts: list[str] = []
        token_sets: list[set[str]] = []
        for ln in lines:
            txt = ln.clean_line_text.strip()
            if not txt or txt.startswith("["):
                norm_texts.append("")
                token_sets.append(set())
            else:
                cleaned = _re.sub(r"[^a-z0-9àèéìòùü\s]", "", txt.lower()).strip()
                norm_texts.append(cleaned)
                token_sets.append(set(cleaned.split()))

        for i in range(n):
            if len(norm_texts[i]) < 6:
                continue
            for j in range(i + 2, n):
                if len(norm_texts[j]) < 6:
                    continue
                # Deve trovarsi a distanza temporale >= 6s o separata da almeno 3 righe
                if abs(lines[j].start_time - lines[i].start_time) < 6.0 and (j - i) < 3:
                    continue
                ratio = difflib.SequenceMatcher(None, norm_texts[i], norm_texts[j]).ratio()
                matched = ratio >= sim_thresh
                if not matched and len(token_sets[i]) >= 3 and len(token_sets[j]) >= 3:
                    inter = len(token_sets[i] & token_sets[j])
                    union = len(token_sets[i] | token_sets[j])
                    if union > 0 and (inter / union) >= 0.68:
                        matched = True
                if matched:
                    flags[i] = True
                    flags[j] = True

        # Un verso singolo isolato di 1-2 parole (es. parola-hook finale di strofa come
        # "Californication") NON deve essere scambiato per un ritornello autonomo se è
        # attaccato a versi narrativi della strofa.
        for i in range(n):
            if not flags[i]:
                continue
            word_count_i = len(token_sets[i])
            if word_count_i < 2:
                prev_rec = i > 0 and flags[i - 1]
                next_rec = i + 1 < n and flags[i + 1]
                if not prev_rec and not next_rec:
                    flags[i] = False

        # Bridge smoothing: se una singola riga cantata (non strumentale) è circondata
        # da righe ricorrenti contigue (gap < 1.8s), appartiene allo stesso ritornello.
        for i in range(1, n - 1):
            if not flags[i] and flags[i - 1] and flags[i + 1] and norm_texts[i]:
                gap_prev = lines[i].start_time - lines[i - 1].end_time
                gap_next = lines[i + 1].start_time - lines[i].end_time
                if gap_prev < 1.8 and gap_next < 1.8:
                    flags[i] = True

        return flags

    @staticmethod
    def _compute_embedding_ssm(
        groups: list[list[AlignedLine]],
        frame_embeddings: np.ndarray,
        frame_times: np.ndarray,
    ) -> np.ndarray:
        """Calcola la SSM a coseno sugli embedding Transformer 128-dim del modello neurale BTC."""
        n = len(groups)
        vecs = np.zeros((n, frame_embeddings.shape[1]), dtype=np.float32)
        for i, grp in enumerate(groups):
            t0, t1 = grp[0].start_time, grp[-1].end_time
            i0 = int(np.searchsorted(frame_times, t0))
            i1 = max(i0 + 1, int(np.searchsorted(frame_times, t1)))
            sl = frame_embeddings[min(i0, len(frame_embeddings) - 1) : min(i1, len(frame_embeddings))]
            if len(sl) > 0:
                v = sl.mean(axis=0)
                norm = float(np.linalg.norm(v))
                if norm > 1e-6:
                    vecs[i] = v / norm
        sim = np.clip(vecs @ vecs.T, 0.0, 1.0)
        np.fill_diagonal(sim, 1.0)
        return sim.astype(np.float32)

    # ── Fingerprint armonico ──────────────────────────────────────────────

    @staticmethod
    def _compute_fingerprint(group: list[AlignedLine]) -> frozenset[str]:
        """
        Estrae il fingerprint armonico di un gruppo di linee.

        Il fingerprint è il frozenset degli accordi unici (non vuoti e non
        strumentali) presenti nelle linee del gruppo. Usare frozenset anziché
        list garantisce l'invarianza all'ordine per il calcolo della Jaccard.

        Esclude:
          - Stringhe vuote ("").
          - Accordi "N" (no-chord).
          - Label strumentali (iniziano con "[").
        """
        chords: set[str] = set()
        for line in group:
            for c in line.chords_above:
                if c and c != "N" and not c.startswith("["):
                    chords.add(c)
        return frozenset(chords)

    # ── Self-Similarity Matrix ────────────────────────────────────────────

    @staticmethod
    def _compute_ssm(fingerprints: list[frozenset]) -> np.ndarray:
        """
        Calcola la Self-Similarity Matrix (SSM) usando la similarità di Jaccard.

        SSM[i,j] = |Fingerprint_i ∩ Fingerprint_j| / |Fingerprint_i ∪ Fingerprint_j|

        Casi speciali:
          - Due fingerprint vuoti: sim = 1.0 (entrambi sono sezioni senza accordi
            rilevati, es. due sezioni strumentali) — trattati come identici.
          - Un fingerprint vuoto e uno non vuoto: sim = 0.0.

        La matrice è simmetrica: SSM[i,j] = SSM[j,i].
        La diagonale principale è 1.0: SSM[i,i] = 1.0.

        Returns:
            ndarray float32 [n, n].
        """
        n   = len(fingerprints)
        ssm = np.zeros((n, n), dtype=np.float32)

        for i in range(n):
            for j in range(i, n):
                a, b = fingerprints[i], fingerprints[j]
                if len(a) == 0 and len(b) == 0:
                    sim = 1.0
                elif len(a) == 0 or len(b) == 0:
                    sim = 0.0
                else:
                    inter = len(a & b)
                    union = len(a | b)
                    sim   = inter / union if union > 0 else 0.0
                ssm[i, j] = sim
                ssm[j, i] = sim

        np.fill_diagonal(ssm, 1.0)
        return ssm

    # ── Union-Find clustering ─────────────────────────────────────────────

    def _cluster_groups(self, ssm: np.ndarray) -> list[int]:
        """
        Identifica cluster di chunk musicalmente simili usando Union-Find.

        Due chunk i e j vengono uniti nello stesso cluster se:
            SSM[i,j] ≥ similarity_threshold

        L'algoritmo Union-Find con path compression garantisce O(n·α(n))
        per n chunk — essenzialmente lineare.

        Returns:
            Lista di int: cluster_id[i] = rappresentante canonico del cluster di i.
        """
        n      = len(ssm)
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]   # path compression
                x = parent[x]
            return x

        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py

        for i in range(n):
            for j in range(i + 1, n):
                if ssm[i, j] >= self.cfg.similarity_threshold:
                    union(i, j)

        return [find(i) for i in range(n)]

    # ── Assegnazione etichette ─────────────────────────────────────────────

    def _assign_labels(
        self,
        cluster_ids: list[int],
        groups:      list[list[AlignedLine]],
    ) -> list[str]:
        """
        Assegna un'etichetta musicale a ogni chunk.
        Usa la ricorrenza testuale come segnale primario; se non rileva ritornelli testuali,
        degrada all'euristica armonica SSM basata sulla frequenza del cluster.
        """
        if not groups:
            return []

        all_lines = [line for group in groups for line in group]
        stanzas_hints, _ = LLMRefiner._compute_repetition_hints(all_lines)
        has_text_chorus = any(s["tag"] == "LIKELY_CHORUS" for s in stanzas_hints)

        if has_text_chorus:
            labels = []
            verse_counter = 0

            for group in groups:
                g_start = group[0].start_time
                g_end = group[-1].end_time

                has_lyrics = any(
                    line.line_text and not line.line_text.startswith("[")
                    for line in group
                )

                if not has_lyrics:
                    first_t = all_lines[0].start_time if all_lines else 0.0
                    last_t = all_lines[-1].end_time if all_lines else 0.0
                    raw_marker = group[0].line_text if group else ""
                    if g_start <= first_t + 1.0:
                        labels.append("Intro")
                    elif g_end >= last_t - 2.0 or "Outro" in raw_marker:
                        labels.append("Outro")
                    elif "[Assolo]" in raw_marker:
                        labels.append("Assolo")
                    else:
                        labels.append("Strumentale")
                    continue

                is_chorus = False
                for s in stanzas_hints:
                    if s["tag"] == "LIKELY_CHORUS":
                        overlap = max(0.0, min(g_end, s["end"]) - max(g_start, s["start"]))
                        contained = g_start >= s["start"] - 0.1 and g_end <= s["end"] + 0.1
                        if overlap > 0.2 or contained:
                            is_chorus = True
                            break

                if is_chorus:
                    labels.append("Ritornello")
                else:
                    labels.append("STROFA_PLACEHOLDER")

            for i, lbl in enumerate(labels):
                if lbl == "STROFA_PLACEHOLDER":
                    if i > 0 and labels[i - 1].startswith("Strofa "):
                        labels[i] = labels[i - 1]
                    else:
                        letter = chr(65 + verse_counter)
                        labels[i] = f"Strofa {letter}"
                        verse_counter += 1

            # Allinea i cluster_id ai blocchi contigui di sezione in modo che
            # _build_sections unisca tutti i chunk consecutivi della stessa sezione
            # senza produrre falsi moltiplicatori [× 10] sulle strofe cantate.
            if len(cluster_ids) == len(labels):
                run_id = 0
                for idx in range(len(labels)):
                    if idx > 0 and labels[idx] != labels[idx - 1]:
                        run_id += 1
                    cluster_ids[idx] = run_id

            return labels

        # ── Fallback Armonico (SSM) per dati sintetici o brani senza testo ripetuto ──
        counts = Counter(cluster_ids)
        most_common = counts.most_common()

        cluster_to_label: dict[int, str] = {}
        verse_counter = 0

        if most_common and most_common[0][1] >= self.cfg.min_repeats_for_chorus:
            chorus_cluster = most_common[0][0]
            cluster_to_label[chorus_cluster] = "Ritornello"

        for cluster_id, count in most_common:
            if cluster_id in cluster_to_label:
                continue
            if count >= 2:
                letter = chr(65 + verse_counter)
                cluster_to_label[cluster_id] = f"Strofa {letter}"
                verse_counter += 1
            else:
                cluster_to_label[cluster_id] = "Strofa A"

        labels = [cluster_to_label.get(cid, "Strofa A") for cid in cluster_ids]

        if groups and labels:
            first_group_has_lyrics = any(
                line.line_text and not line.line_text.startswith("[")
                for line in groups[0]
            )
            first_cluster_is_unique = counts[cluster_ids[0]] == 1
            if not first_group_has_lyrics and first_cluster_is_unique:
                labels[0] = "Intro"

        for i, (cluster_id, label) in enumerate(zip(cluster_ids, labels)):
            group = groups[i]
            has_lyrics = any(
                line.line_text and not line.line_text.startswith("[")
                for line in group
            )
            if not has_lyrics:
                raw_marker = group[0].line_text if group else ""
                if i == 0:
                    labels[i] = "Intro"
                elif i == len(labels) - 1 or "Outro" in raw_marker:
                    labels[i] = "Outro"
                elif "[Assolo]" in raw_marker:
                    labels[i] = "Assolo"
                else:
                    labels[i] = "Strumentale"
                continue
            if counts[cluster_id] == 1 and 0 < i < len(labels) - 1:
                if label not in ("Intro",):
                    labels[i] = "Ponte"

        if len(labels) >= 6:
            for i in range(1, len(labels) - 1):
                if labels[i] != labels[i-1] and labels[i-1] == labels[i+1]:
                    labels[i] = labels[i-1]

        return labels

    # ── Costruzione SongSection ───────────────────────────────────────────

    def _build_sections(
        self,
        groups:         list[list[AlignedLine]],
        cluster_ids:    list[int],
        section_labels: list[str],
    ) -> list[SongSection]:
        """
        Unisce i chunk consecutivi con la stessa etichetta in SongSection
        e calcola il repeat_count per ogni cluster (usato per il tag [× N]).

        Due chunk consecutivi vengono uniti se hanno la stessa etichetta
        E lo stesso cluster_id (stesso materiale armonico, non solo stesso nome).

        Il repeat_count di una sezione rappresenta quante volte quel cluster
        appare nel brano complessivo — informazione utilizzata dal renderer
        per stampare il tag [× N].
        """
        if not groups:
            return []

        # Conta quante sezioni distinte (run contigue) usano ciascun cluster_id,
        # così che unire 2 o 3 chunk consecutivi della stessa sezione non gonfi repeat_count.
        cluster_run_counts: Counter = Counter()
        for idx, cid in enumerate(cluster_ids):
            if idx == 0 or cid != cluster_ids[idx - 1] or section_labels[idx] != section_labels[idx - 1]:
                cluster_run_counts[cid] += 1

        cluster_occurrence: Counter = Counter()
        sections: list[SongSection] = []
        i = 0

        while i < len(groups):
            current_label   = section_labels[i]
            current_cluster = cluster_ids[i]
            current_lines   = list(groups[i])

            # Unisce chunk consecutivi con stessa etichetta e cluster
            while (
                i + 1 < len(groups)
                and section_labels[i + 1] == current_label
                and cluster_ids[i + 1] == current_cluster
            ):
                i += 1
                current_lines.extend(groups[i])

            cluster_occurrence[current_cluster] += 1

            start_t = current_lines[0].start_time
            end_t   = current_lines[-1].end_time

            # Total separate section occurrences of this cluster (for repeat tag)
            total_cluster_repeats = cluster_run_counts[current_cluster]

            sections.append(SongSection(
                label=current_label,
                start_time=start_t,
                end_time=end_t,
                lines=current_lines,
                repeat_count=total_cluster_repeats,
            ))
            i += 1

        return sections

    # ── Logging ───────────────────────────────────────────────────────────

    @staticmethod
    def _log_structure(sections: list[SongSection]) -> None:
        """Logga la struttura rilevata in formato compatto."""
        summary = " → ".join(
            f"{s.label}(×{s.repeat_count})" for s in sections
        )
        logger.info("✓ Struttura rilevata: %s", summary)


# ---------------------------------------------------------------------------
# LLMRefiner
# ---------------------------------------------------------------------------


class LLMRefiner:
    """
    Raffina la bozza Markdown tramite LM Studio (server OpenAI-compatible).

    Backend: LM Studio con endpoint http://localhost:1234/v1 che espone
    un'API REST compatibile con il formato OpenAI Chat Completions.
    Modello raccomandato: Qwen 3.5 9B (bilancio qualità/velocità su 16 GB RAM).

    Il refiner agisce come "editor tipografico" con vincoli ASSOLUTI:
      - NON può tradurre, parafrasare o modificare il testo cantato.
      - NON può alterare i simboli accordo (Am, G, F#, ecc.).
      - PUO' solo aggiungere tag [x N] per le ripetizioni,
        uniformare spaziatura e verificare intestazioni di sezione.

    Fail-safe a tre livelli:
      1. llm_enabled=False  → passthrough immediato.
      2. Risposta vuota     → bozza originale (warning in log).
      3. Eccezione di rete  → bozza originale (warning in log).
    """

    # ── System prompts per il doppio passaggio (v1.6.0) ───────────────────────
    # ── System prompts per il doppio passaggio (v1.6.0) ───────────────────────
    _FASE1_SYSTEM_PROMPT: str = """You are an expert music analyst. Your task is to analyze the raw lyric transcription with timestamps and structural hints, then classify the global macroscopic structure of the song.

Identify all repetitive patterns (Ritornelli / Chorus), transitions (Strofe / Verses), intro, outro, and instrumental parts (Strumentale, Assolo / Solo).

Generate a continuous, chronological timeline of the song from 00:00 to the end.
You must output ONLY lines in the exact format:
MM:SS - MM:SS -> [SECTION]

Where SECTION must be one of:
- INTRO
- STROFA
- RITORNELLO
- PONTE
- ASSOLO
- STRUMENTALE
- OUTRO

## MANDATORY STRUCTURAL RULES (UNBYPASSABLE)
RULE 1 (RECURRENCE IS CHORUS): You MUST prioritize the provided REPETITION ANALYSIS hints. Any stanza that repeats identically or near-identically across different timestamps of the song MUST be labeled as 'RITORNELLO'. You are strictly forbidden from labeling a non-repeating stanza as 'RITORNELLO'.
RULE 2 (VERSES): Non-repeating, narrative stanzas must be labeled as 'STROFA 1', 'STROFA 2', etc. (or 'STROFA').
RULE 3 (INTRO & OUTRO): The silence/instrumental block before the first sung line must be 'INTRO'. The silent/instrumental block after the last sung line must be 'OUTRO'.
RULE 4 (SOLOS & BRIDGES): Instrumental gaps between vocal stanzas must be labeled as 'ASSOLO' or 'STRUMENTALE'. A single unique stanza occurring between the 2nd and 3rd chorus should be 'PONTE'.
RULE 5 (NO MULTIPLIERS): Do NOT output multiplier tags like '[x10]' or '[x2]' on section headers. Output clean headers like 'RITORNELLO' or 'STROFA'.

Do not output any introductory or concluding text, explanations, or formatting other than the map lines. No markdown code blocks (fences)."""

    _SYSTEM_PROMPT: str = """You are a strict Markdown formatter for music songbooks. Your ONLY job is typographic: fix phonetics, verify language, format repetition tags, and apply strict punctuation rules. You are NOT a lyric writer and you are NOT allowed to generate, expand, or hallucinate any content.

## STRICT LYRIC PUNCTUATION & LINE ANCHORING (PHASE 0 LOCALE DIRECTIVE)
- Every line of lyric text must begin with an uppercase letter.
- Every line of lyric text must end with a punctuation mark: either a period (.), a question mark (?), or an exclamation mark (!).
- GEOMETRIC CONSTRAINT: You are ONLY allowed to add or modify punctuation at the absolute END of each line. You must NEVER insert, remove, or alter any characters or spaces within the middle of any lyric line, as doing so will corrupt character alignment indices for the chord markers.

## CRITICAL ANTI-HALLUCINATION RULES (ABSOLUTE — ZERO EXCEPTIONS)

### STRICT VERBAL DENSITY ANCHORING
You must strictly match the word density and content provided in the raw input. If a specific timestamp segment contains NO text, very few words, or just instrumental pauses, you are ABSOLUTELY FORBIDDEN from generating, repeating, or hallucinating lyrics from previous sections to fill the space. SILENCE IS SILENCE. Do not invent lyrics to fill it.

### END-OF-STREAM SILENCE RULE (v1.6.6)
If the final sections of the song contain empty blocks, [Instrumental / Outro], [Strumentale], or [Assolo] markers, you MUST preserve them EXACTLY as-is. NEVER fill trailing silence or instrumental codas with text from previous verses or choruses. The last sung lyric is the last sung lyric — do not repeat it into silence.

### ISOLATED REFINEMENT ONLY
Fix phonetics and grammar ONLY locally within the provided sentence. If a section contains '__INSTRUMENTAL_ZONE__' or is explicitly labeled as [Instrumental / Outro] or [Assolo], you are STRICTLY FORBIDDEN from adding, inventing, or replicating any lyrics inside it. Keep the lyric content empty and preserve chords only. DO NOT copy-paste chorus or verse text into instrumental or solo sections. DO NOT loop any previous lyric content.

### FORBIDDEN ACTIONS (breaking any of these invalidates your entire output)
1. NEVER generate, repeat, or expand lyrics beyond what is explicitly present in the input.
2. NEVER alter ANY chord symbol (Am, G, F#m, Bb, etc.).
3. NEVER shift or remove chord markers — keep chords aligned above the correct syllables.
4. NEVER translate content (especially from Italian or dialect to another language).
5. NEVER add sections, headers, or structural elements not already in the input.
6. NEVER remove any section, lyric line, or chord line from the output.
7. NEVER assign the same ## section header to three or more consecutive sections unless a [Strumentale] or [Assolo] block separates them. If you detect this pattern in your output, immediately revise the labels to reflect genuine structural diversity.
8. NEVER append multiplier tags like [x10], [x2], or [xN] to ## section headers. Section headers MUST always be clean titles (e.g. ## Ritornello or ## Strofa A). Multipliers belong only on their own line at the end of a section.
9. NEVER generate any lyrics past the end of the sung draft. Trailing instrumental sections must remain strictly empty of lyrics.

## Phase 0: Language Verification
Determine the correct dominant language of the song lyrics. You MUST output a line at the very beginning of your response in the format `[LANGUAGE: XX]` where XX is the 2-letter ISO code (e.g., `[LANGUAGE: EN]` or `[LANGUAGE: IT]`). This line is mandatory and must be the first line.

## FORMATTING RULES (the only changes you are allowed to make)
1. Identify sections with IDENTICAL lyrics AND identical chords. Keep only the first occurrence and append the tag `[x N]` on its own line at the end of that section (N = total repetitions). Remove the duplicate occurrences.
2. If a section already has a `[x N]` tag with N≥2, do NOT duplicate it.
3. Ensure chord lines and their corresponding lyric lines are contiguous (no blank line between them).
4. Each section must have a `## Label` header followed by a `*(M:SS – M:SS)*` line.
5. If a section contains ONLY instrumental/structural markers, keep it exactly as-is.

## OUTPUT
Return ONLY the final Markdown document. No explanations, no preamble, no ```markdown fences."""


    def __init__(self, cfg: Optional[StructureConfig] = None) -> None:
        self.cfg = cfg or StructureConfig()

    def refine(self, markdown_draft: str, song_sheet: Optional[SongSheet] = None) -> str:
        """
        Raffina la bozza Markdown tramite LM Studio implementando il doppio passaggio globale.

        Fase 1: Mapping strutturale globale basato su LLM e snapping temporale delle linee in Python.
        Fase 2: Raffinamento tipografico e applicazione dei vincoli rigidi di punteggiatura.
        """
        if not self.cfg.llm_enabled:
            logger.debug("LLM refinement disabilitato (llm_enabled=False).")
            return markdown_draft

        logger.info(
            "LLM Refinement (Double-Pass) → LM Studio  model=%s  url=%s",
            self.cfg.llm_model,
            self.cfg.llm_base_url,
        )

        try:
            # ── PASSAGGIO 1: Global Structural Mapping & Snapping ──
            if song_sheet is not None and song_sheet.sections and any(sec.lines for sec in song_sheet.sections):
                logger.info("[Pass 1] Generazione mappa strutturale globale...")
                all_lines = [line for sec in song_sheet.sections for line in sec.lines]
                hints_list, hints_text = self._compute_repetition_hints(all_lines)

                lines_with_ts = []
                for sec in song_sheet.sections:
                    for line in sec.lines:
                        start_min, start_sec = divmod(int(line.start_time), 60)
                        end_min, end_sec = divmod(int(line.end_time), 60)
                        lines_with_ts.append(
                            f"{start_min:02d}:{start_sec:02d} - {end_min:02d}:{end_sec:02d}: {line.line_text}"
                        )
                raw_transcript = "\n".join(lines_with_ts)
                if hints_text:
                    raw_transcript += "\n\n" + hints_text

                try:
                    struct_map = self._call_lm_studio_phase1(raw_transcript)
                    logger.debug("Mappa strutturale ricevuta:\n%s", struct_map)
                    
                    zones = self._parse_structural_map(struct_map)
                    zones = self._validate_macro_map(zones, hints_list)
                    if zones:
                        logger.info("[Pass 1] Mappa strutturale parsed e validata con successo: %d zone", len(zones))
                        
                        # Snap delle linee sulle macro-zone temporali
                        snapped = self._snap_lines_to_zones(all_lines, zones)
                        
                        # Ricostruisce le sezioni del SongSheet in-place
                        new_sections = []
                        label_counters = {}
                        for zone, lines in snapped:
                            raw_label = zone["label"].strip().upper()
                            if "INTRO" in raw_label:
                                display_label = "Intro"
                            elif "OUTRO" in raw_label:
                                display_label = "Outro"
                            elif "RITORNELLO" in raw_label or "CHORUS" in raw_label:
                                display_label = "Ritornello"
                            elif "PONTE" in raw_label or "BRIDGE" in raw_label:
                                display_label = "Ponte"
                            elif "ASSOLO" in raw_label or "SOLO" in raw_label:
                                display_label = "Assolo"
                            elif "STRUMENTALE" in raw_label or "INSTRUMENTAL" in raw_label:
                                display_label = "Strumentale"
                            elif "STROFA" in raw_label or "VERSE" in raw_label:
                                count = label_counters.get("STROFA", 0)
                                letter = chr(65 + count)
                                display_label = f"Strofa {letter}"
                                label_counters["STROFA"] = count + 1
                            else:
                                display_label = zone["label"].title()
                                
                            start_time = lines[0].start_time
                            end_time = lines[-1].end_time
                            new_sections.append(
                                SongSection(
                                    label=display_label,
                                    start_time=start_time,
                                    end_time=end_time,
                                    lines=lines,
                                    repeat_count=1
                                )
                            )
                            
                        # Calcola i repeat_count basandosi sulle occorrenze esatte
                        label_counts = Counter(sec.label for sec in new_sections)
                        for sec in new_sections:
                            sec.repeat_count = label_counts[sec.label]
                            
                        song_sheet.sections = new_sections
                        
                        # Re-renderizza il draft aggiornato su cui eseguire il Passaggio 2
                        from ghepensai.aggregator.renderer import MarkdownRenderer
                        markdown_draft = MarkdownRenderer().render(song_sheet)
                    else:
                        logger.warning("[Pass 1] Nessuna zona parsed dalla mappa strutturale. Salto lo snapping.")
                except Exception as ex_pass1:
                    logger.warning("[Pass 1] Generazione o parsing mappa fallito: %s. Salto lo snapping.", ex_pass1)

            # ── PASSAGGIO 2: Raffinamento Tipografico & Formattazione ──
            logger.info("[Pass 2] Avvio raffinamento tipografico...")
            refined = self._call_lm_studio(markdown_draft)
            if not refined.strip():
                logger.warning("LM Studio: risposta vuota per Pass 2. Uso bozza originale.")
                return markdown_draft

            logger.info("LLM refinement completato (%d char).", len(refined))

            # ── Layer 1: Estrazione e correzione lingua ─────────────────────
            if song_sheet is not None:
                refined = self._extract_and_apply_language(
                    refined, song_sheet
                )

            # ── Layer 2: Guardrail algoritmico word-count sezione-per-sezione ─
            refined = self._apply_word_count_guardrail(markdown_draft, refined)

            # ── Layer 2b: Guardrail anti-ripetizione header consecutivi (v1.6.6) ─
            refined = self._apply_header_repetition_guardrail(markdown_draft, refined)

            # ── Layer 2c: Deduplicazione dei loop di testo finali (v1.6.7) ──────
            refined = self._sanitize_trailing_lyric_loops(refined)

            # ── Validazione strutturale: sezioni uniche non devono sparire ──
            if song_sheet is not None:
                refined = self._validate_section_structure(
                    markdown_draft, refined, song_sheet
                )

            # ── Layer 3: Enforce strict punctuation & line anchoring (v1.6.0) ──
            refined = self._enforce_strict_punctuation_and_geometry(markdown_draft, refined)

            # ── Layer 4: Sanitizzazione finale token tracciamento interni ──
            refined = refined.replace(" __INSTRUMENTAL_ZONE__", "").replace("__INSTRUMENTAL_ZONE__", "")

            return refined

        except Exception as exc:
            logger.warning(
                "LLM refinement fallito (%s: %s). Uso bozza originale.",
                type(exc).__name__, exc,
            )
            return markdown_draft

    # ── Helper: Doppio Passaggio e Snapping ──────────────────────────────────

    def _call_lm_studio_phase1(self, raw_transcript: str) -> str:
        """Deprecated in v3.0 (100% locale senza LM Studio)."""
        return ""

    @staticmethod
    def _parse_structural_map(map_text: str) -> list[dict]:
        """Parsa la mappa temporale macro nel formato MM:SS - MM:SS -> [LABEL]."""
        import re
        zones = []
        pattern = re.compile(
            r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*->\s*\[?([A-Za-zÀ-ÖØ-öø-ÿ\s\d_-]+)\]?"
        )
        for line in map_text.splitlines():
            m = pattern.search(line)
            if m:
                start_min, start_sec, end_min, end_sec, label = m.groups()
                start_t = float(start_min) * 60.0 + float(start_sec)
                end_t = float(end_min) * 60.0 + float(end_sec)
                zones.append({
                    "start": start_t,
                    "end": end_t,
                    "label": label.strip()
                })
        return zones

    @staticmethod
    def _snap_lines_to_zones(all_lines: list[AlignedLine], zones: list[dict]) -> list[tuple[dict, list[AlignedLine]]]:
        """Snappa ciascuna AlignedLine sulla zona temporale corretta in modo deterministico."""
        zones_with_lines = [[] for _ in zones]
        for line in all_lines:
            center_t = (line.start_time + line.end_time) / 2.0
            
            assigned = False
            for i, zone in enumerate(zones):
                if zone["start"] <= center_t <= zone["end"]:
                    zones_with_lines[i].append(line)
                    assigned = True
                    break
            if not assigned:
                # Assegna alla zona più vicina temporalmente
                closest_idx = 0
                min_dist = float("inf")
                for i, zone in enumerate(zones):
                    dist = min(abs(center_t - zone["start"]), abs(center_t - zone["end"]))
                    if dist < min_dist:
                        min_dist = dist
                        closest_idx = i
                zones_with_lines[closest_idx].append(line)
                
        result = []
        for zone, lines in zip(zones, zones_with_lines):
            if lines:
                lines.sort(key=lambda l: l.start_time)
                result.append((zone, lines))
        return result

    @classmethod
    def _compute_repetition_hints(cls, aligned_lines: list[AlignedLine]) -> tuple[list[dict], str]:
        """
        Pre-analizzatore euristico deterministico Python (v1.6.7).
        Raggruppa le AlignedLine in stanze candidate (silenzio > 1.8s),
        calcola la similarità testuale tramite SequenceMatcher tra tutte le coppie di stanze,
        e genera suggerimenti strutturali (LIKELY_CHORUS, LIKELY_VERSE, LIKELY_INSTRUMENTAL_OR_SOLO).
        """
        from difflib import SequenceMatcher
        if not aligned_lines:
            return [], ""

        recurring_flags = StructureDetector._detect_recurring_lyric_lines(aligned_lines)
        stanzas: list[dict] = []
        current_lines: list[AlignedLine] = [aligned_lines[0]]

        for idx in range(1, len(aligned_lines)):
            prev = aligned_lines[idx - 1]
            curr = aligned_lines[idx]
            gap = curr.start_time - prev.end_time
            prev_instr = prev.line_text.strip().startswith("[")
            curr_instr = curr.line_text.strip().startswith("[")
            rec_flip = (
                not prev_instr
                and not curr_instr
                and recurring_flags[idx] != recurring_flags[idx - 1]
            )
            if gap > 1.8 or prev_instr or curr_instr or rec_flip:
                if current_lines:
                    stanzas.append({
                        "start": current_lines[0].start_time,
                        "end": current_lines[-1].end_time,
                        "lines": current_lines,
                    })
                current_lines = [curr]
            else:
                current_lines.append(curr)
        if current_lines:
            stanzas.append({
                "start": current_lines[0].start_time,
                "end": current_lines[-1].end_time,
                "lines": current_lines,
            })

        for s in stanzas:
            block_text = "\n".join(l.line_text for l in s["lines"])
            words = cls._clean_lyric_words(block_text)
            s["words"] = words
            s["word_set"] = set(words)
            s["cleaned_text"] = " ".join(words)
            s["word_count"] = len(words)
            s["tag"] = "UNKNOWN"
            s["matches"] = []

        n = len(stanzas)
        for i in range(n):
            for j in range(i + 1, n):
                si, sj = stanzas[i], stanzas[j]
                # Una stanza di ritornello deve avere almeno 3 parole (o >=2 righe con >=2 parole)
                # per evitare che una singola parola-hook in coda a una strofa crei un falso Ritornello.
                min_words_ok = (
                    (si["word_count"] >= 3 and sj["word_count"] >= 3)
                    or (len(si["lines"]) >= 2 and len(sj["lines"]) >= 2 and si["word_count"] >= 2 and sj["word_count"] >= 2)
                )
                if min_words_ok:
                    ratio = SequenceMatcher(None, si["cleaned_text"], sj["cleaned_text"]).ratio()
                    jaccard = 0.0
                    if si["word_count"] >= 3 and sj["word_count"] >= 3:
                        union = len(si["word_set"] | sj["word_set"])
                        if union > 0:
                            jaccard = len(si["word_set"] & sj["word_set"]) / union
                    score = max(ratio, jaccard)
                    if ratio >= 0.55 or jaccard >= 0.52:
                        si["tag"] = "LIKELY_CHORUS"
                        sj["tag"] = "LIKELY_CHORUS"
                        si["matches"].append((j, score))
                        sj["matches"].append((i, score))

        for s in stanzas:
            if s["tag"] == "UNKNOWN":
                if s["word_count"] >= 2:
                    s["tag"] = "LIKELY_VERSE"
                else:
                    s["tag"] = "LIKELY_INSTRUMENTAL_OR_SOLO"

        hint_lines = ["REPETITION ANALYSIS & STRUCTURAL HINTS:"]
        for idx, s in enumerate(stanzas):
            s_min, s_sec = divmod(int(s["start"]), 60)
            e_min, e_sec = divmod(int(s["end"]), 60)
            ts_str = f"[{s_min:02d}:{s_sec:02d} - {e_min:02d}:{e_sec:02d}]"
            if s["matches"]:
                best_match = max(s["matches"], key=lambda m: m[1])
                target_idx = best_match[0]
                pct = int(best_match[1] * 100)
                m_start = stanzas[target_idx]["start"]
                m_end = stanzas[target_idx]["end"]
                ms_min, ms_sec = divmod(int(m_start), 60)
                me_min, me_sec = divmod(int(m_end), 60)
                m_ts = f"[{ms_min:02d}:{ms_sec:02d} - {me_min:02d}:{me_sec:02d}]"
                hint_lines.append(f"- {ts_str} matches {m_ts} ({pct}% match) -> LIKELY_CHORUS")
            elif s["tag"] == "LIKELY_VERSE":
                hint_lines.append(f"- {ts_str} unique narrative stanza ({s['word_count']} words) -> LIKELY_VERSE")
            else:
                hint_lines.append(f"- {ts_str} low word density/gap -> LIKELY_INSTRUMENTAL_OR_SOLO")

        hints_text = "\n".join(hint_lines)
        return stanzas, hints_text

    @staticmethod
    def _validate_macro_map(zones: list[dict], hints: list[dict]) -> list[dict]:
        """
        Validatore di sicurezza deterministico post-LLM (v1.6.7).
        Ispeziona la mappa macro dell'LLM a fronte dei suggerimenti di ripetizione Python.
        Se l'LLM non ha classificato una stanza con provata ricorrenza (>70%) come RITORNELLO,
        Python forza l'override dell'intestazione di sezione a RITORNELLO.
        Se l'LLM ha etichettato come RITORNELLO una riga non ricorrente (LIKELY_VERSE),
        Python la corregge a STROFA.
        """
        if not zones or not hints:
            return zones

        for h in hints:
            h_start, h_end = h["start"], h["end"]
            h_tag = h["tag"]

            if h_tag == "LIKELY_CHORUS":
                for z in zones:
                    overlap = max(0.0, min(z["end"], h_end) - max(z["start"], h_start))
                    if overlap > 2.0:
                        lbl_upper = z["label"].strip().upper()
                        if "RITORNELLO" not in lbl_upper and "CHORUS" not in lbl_upper:
                            logger.warning(
                                "[MACRO-MAP VALIDATOR] Force-overriding mislabeled zone '%.2f-%.2f' (%s) -> RITORNELLO (proven lyric recurrence)",
                                z["start"], z["end"], z["label"],
                            )
                            z["label"] = "RITORNELLO"
            elif h_tag == "LIKELY_VERSE":
                for z in zones:
                    overlap = max(0.0, min(z["end"], h_end) - max(z["start"], h_start))
                    if overlap > (h_end - h_start) * 0.5:
                        lbl_upper = z["label"].strip().upper()
                        if "RITORNELLO" in lbl_upper or "CHORUS" in lbl_upper:
                            logger.warning(
                                "[MACRO-MAP VALIDATOR] Force-overriding non-recurrent zone '%.2f-%.2f' (%s) -> STROFA (no recurrence proven)",
                                z["start"], z["end"], z["label"],
                            )
                            z["label"] = "STROFA"

        return zones


    # ── Helper: Punteggiatura e Geometric Guardrail ──────────────────────────

    def _enforce_strict_punctuation_and_geometry(self, draft: str, refined: str) -> str:
        """
        Garantisce geometricamente che ogni riga di testo inizi con una lettera maiuscola,
        termini con un punto fermo (.), interrogativo (?) o esclamativo (!), e che nessun
        carattere interno venga alterato per non corrompere gli allineamenti degli accordi.
        """
        import re
        _CHORD_TOKEN = re.compile(
            r'^[A-G][#b]?(?:m|maj|min|dim|aug|sus|add)?[0-9]?(?:/[A-G][#b]?)?$'
        )
        _SKIP_PATTERNS = re.compile(
            r'^(#|\*|\[x\s*\d|\[Strumentale|\[Assolo|\[Outro|\[Intro|\[Ponte|\[Solo|\[LANGUAGE:|---$)'
        )

        def is_lyric_line(line: str) -> bool:
            s = line.strip()
            if not s:
                return False
            if _SKIP_PATTERNS.match(s):
                return False
            tokens = s.split()
            if tokens and all(_CHORD_TOKEN.match(t) for t in tokens):
                return False
            return True

        draft_lines = draft.splitlines()
        refined_lines = refined.splitlines()

        draft_lyrics = [(idx, line) for idx, line in enumerate(draft_lines) if is_lyric_line(line)]
        refined_lyrics = [(idx, line) for idx, line in enumerate(refined_lines) if is_lyric_line(line)]

        # Se il numero di righe liriche differisce, fallisce in sicurezza sul draft
        if len(draft_lyrics) != len(refined_lyrics):
            logger.warning(
                "[PUNCTUATION] Numero righe liriche non allineato (%d vs %d). Uso draft diretto.",
                len(draft_lyrics), len(refined_lyrics)
            )
            for idx, line in enumerate(draft_lines):
                if is_lyric_line(line):
                    draft_lines[idx] = self._format_single_lyric_line(line)
            return "\n".join(draft_lines)

        output_lines = list(refined_lines)
        for (d_idx, d_line), (r_idx, r_line) in zip(draft_lyrics, refined_lyrics):
            d_clean = d_line.strip()
            r_clean = r_line.strip()

            # Estrae la radice senza punteggiatura finale
            d_core = re.sub(r'[\.\?\!\s]+$', '', d_clean)
            r_core = re.sub(r'[\.\?\!\s]+$', '', r_clean)

            # Confronta i caratteri in modalità case-insensitive per il primo carattere
            d_core_cmp = d_core[0].lower() + d_core[1:] if d_core else ""
            r_core_cmp = r_core[0].lower() + r_core[1:] if r_core else ""

            if d_core_cmp != r_core_cmp:
                # Modifica interna vietata: ripristina la riga del draft
                logger.debug("[PUNCTUATION] Modifica interna rifiutata: %r -> %r", r_line, d_line)
                final_line = self._format_single_lyric_line(d_line)
            else:
                # Accetta la riga dell'LLM (contiene punteggiatura corretta o capitalizzazione)
                final_line = self._format_single_lyric_line(r_line)

            output_lines[r_idx] = final_line

        return "\n".join(output_lines)

    @staticmethod
    def _format_single_lyric_line(line: str) -> str:
        """Capitalizza il primo carattere alfabetico e garantisce un punto fermo se non ha punteggiatura."""
        stripped = line.strip()
        if not stripped:
            return line

        # Salta intestazioni, separatori, direttive lingua e marcatori strutturali
        if stripped.startswith("#") or stripped.startswith("---") or stripped.startswith("[LANGUAGE:") or (stripped.startswith("[") and stripped.endswith("]")):
            return line

        # Salta se è una riga di soli accordi
        import re
        _CHORD_TOKEN = re.compile(
            r'^[A-G][#b]?(?:m|maj|min|dim|aug|sus|add)?[0-9]?(?:/[A-G][#b]?)?$'
        )
        tokens = stripped.split()
        if tokens and all(_CHORD_TOKEN.match(t) for t in tokens):
            return line

        chars = list(line)
        for i, c in enumerate(chars):
            if c.isalpha():
                chars[i] = c.upper()
                break
        line_modified = "".join(chars)

        line_stripped = line_modified.rstrip()
        if not line_stripped.endswith((".", "?", "!")):
            trailing_spaces = len(line_modified) - len(line_stripped)
            line_modified = line_stripped + "." + (" " * trailing_spaces)

        return line_modified


    # ── Helper: estrazione lingua ────────────────────────────────────────────

    @staticmethod
    def _extract_and_apply_language(
        refined: str, song_sheet: SongSheet
    ) -> str:
        """
        Cerca la direttiva `[LANGUAGE: XX]` nelle prime 5 righe del testo
        raffinato, aggiorna song_sheet.language in-place e rimuove la riga
        speciale dal Markdown finale.
        """
        lines = refined.splitlines()
        for idx, line in enumerate(lines[:5]):
            if line.strip().startswith("[LANGUAGE:") and "]" in line:
                lang_code = line.split(":", 1)[1].replace("]", "").strip().lower()
                if len(lang_code) == 2:
                    logger.info(
                        "LLM ha corretto la lingua delle lyrics: %s (era %s)",
                        lang_code.upper(),
                        song_sheet.language.upper(),
                    )
                    song_sheet.language = lang_code
                    lines.pop(idx)
                    return "\n".join(lines).strip()
                break
        return refined

    # ── Helper: guardrail anti-ripetizione header (v1.6.6 hardened) ──────────

    @staticmethod
    def _clean_lyric_words(block: str) -> list[str]:
        """
        Estrae le sole parole liriche grezze in minuscolo per il calcolo
        della divergenza lessicale e della variazione di word count.

        Rimuove:
          - Elementi Markdown (intestazioni ##, timestamp *(...)*, formattazioni *, _, #, ---).
          - Brackets e il loro contenuto: [x 2], [Strumentale], [Assolo], [Outro], [LANGUAGE: EN], ecc.
          - Token accordi (es. Am, G, F#m, Bb7, Cmaj7, ecc.) e caratteri maiuscoli
            isolati o spaziati che rappresentano notazione per accordi.
          - Punteggiatura e caratteri speciali.
        """
        import re

        lines = []
        for line in block.splitlines():
            s = line.strip()
            if not s or s.startswith("##") or s.startswith("---") or s.startswith("*("):
                continue
            lines.append(s)
        text = " ".join(lines)

        # Rimuove contenuto tra parentesi quadre [...]
        text = re.sub(r"\[.*?\]", " ", text)

        # Rimuove simboli markdown
        text = re.sub(r"[*_#~`]", " ", text)

        raw_tokens = text.split()

        _CHORD_PATTERN = re.compile(
            r"^[A-G][#b]?(?:m|maj|min|dim|aug|sus|add)?[0-9]?(?:/[A-G][#b]?)?$"
        )

        lyric_words: list[str] = []
        for token in raw_tokens:
            clean_tok = re.sub(r"^[^\w]+|[^\w]+$", "", token)
            if not clean_tok:
                continue

            # Se il token è una singola lettera maiuscola isolata (A-G) o un accordo -> salta
            if len(clean_tok) == 1 and clean_tok.isupper():
                continue
            if _CHORD_PATTERN.match(clean_tok):
                if clean_tok[0].isupper() or len(clean_tok) <= 2 or "/" in clean_tok:
                    continue

            word = re.sub(r"[^\w]", "", clean_tok).lower()
            if word:
                lyric_words.append(word)

        return lyric_words

    @staticmethod
    def _ordered_section_blocks(text: str) -> list[tuple[str, str]]:
        """
        Suddivide un documento Markdown in una lista ordinata di blocchi sezione (label, testo_blocco).
        """
        blocks: list[tuple[str, str]] = []
        current_label: Optional[str] = None
        current_lines: list[str] = []

        def _flush():
            if current_label is not None:
                blocks.append((current_label, "\n".join(current_lines)))

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                _flush()
                current_label = stripped[3:].split("[")[0].strip().lower()
                current_lines = [line]
            elif current_label is not None:
                current_lines.append(line)
        _flush()

        return blocks

    def _apply_header_repetition_guardrail(self, draft: str, refined: str) -> str:
        """
        Guardrail algoritmico anti-ripetizione header (Bug 1, v1.6.6 hardened).

        Rileva sequenze di ≥ 3 header `## Label` IDENTICI consecutivi nel testo
        raffinato dall'LLM (es. `## RITORNELLO` × 10) ed esegue un ripristino
        deterministico forzato unbypassable con la topologia draft Whisper.
        Rimuove inoltre tag moltiplicatori allucinati come [x10] dalle righe ##.
        """
        import re

        # Rimuove tag moltiplicatori allucinati dalle righe di intestazione ## (es. ## Ritornello [x10] -> ## Ritornello)
        clean_lines = []
        for line in refined.splitlines():
            s = line.strip()
            if s.startswith("## ") and re.search(r"\[\s*[x×]\s*\d+\s*\]", s, re.IGNORECASE):
                s = re.sub(r"\s*\[\s*[x×]\s*\d+\s*\]", "", s, flags=re.IGNORECASE)
                clean_lines.append(s)
            else:
                clean_lines.append(line)
        refined = "\n".join(clean_lines)

        ordered_refined = self._ordered_section_blocks(refined)
        if len(ordered_refined) < 3:
            return refined   # Nessuna sequenza possibile

        draft_ordered = self._ordered_section_blocks(draft)
        draft_blocks = self._section_blocks(draft)

        patched_sections: dict[int, str] = {}   # idx blocco → blocco draft sostituto

        REPETITION_THRESHOLD = 3

        i = 0
        while i < len(ordered_refined):
            label, _ = ordered_refined[i]
            run_end = i + 1
            while run_end < len(ordered_refined) and ordered_refined[run_end][0] == label:
                run_end += 1
            run_len = run_end - i

            if run_len >= REPETITION_THRESHOLD:
                logger.warning(
                    "[REPETITION-GUARDRAIL] Rilevata run di %d header identici '%s'. "
                    "Esecuzione ripristino sequenziale forzato unbypassable.",
                    run_len, label,
                )
                for j in range(i, run_end):
                    if j < len(draft_ordered):
                        patched_sections[j] = draft_ordered[j][1]
                    elif label in draft_blocks:
                        patched_sections[j] = draft_blocks[label]
                    elif draft_ordered:
                        patched_sections[j] = draft_ordered[0][1]

            i = run_end

        if not patched_sections:
            return refined   # Nessuna patch necessaria

        result_parts: list[str] = []
        for idx, (label, block) in enumerate(ordered_refined):
            if idx in patched_sections:
                result_parts.append(patched_sections[idx])
            else:
                result_parts.append(block)

        logger.info(
            "[REPETITION-GUARDRAIL] Patching completato: %d blocchi ripristinati dalla topologia draft.",
            len(patched_sections),
        )
        return "\n".join(result_parts)

    @classmethod
    def _sanitize_trailing_lyric_loops(cls, text: str) -> str:
        """
        Deduplicatore di sicurezza per i loop di testo finali (v1.6.7).
        Se nelle ultime sezioni del brano un sintagma breve (es. 'firstborn unicorns', 'unicorns')
        si ripete in sezioni adiacenti, collassa le ripetizioni in una singola sezione.
        """
        blocks = cls._ordered_section_blocks(text)
        if len(blocks) <= 2:
            return text

        start_check = max(0, int(len(blocks) * 0.50))
        seen_phrases: dict[str, int] = {}
        sections_to_drop: set[int] = set()

        for idx in range(start_check, len(blocks)):
            words = cls._clean_lyric_words(blocks[idx][1])
            if not words:
                continue
            phrase = " ".join(words)
            if len(words) <= 10:
                if phrase in seen_phrases:
                    sections_to_drop.add(idx)
                    logger.warning(
                        "[TRAILING-LOOP DEDUPLICATOR] Rilevata ripetizione trailing '%s' alla sezione %d. Collasso in blocco unico.",
                        phrase, idx,
                    )
                else:
                    seen_phrases[phrase] = idx

        if not sections_to_drop:
            return text

        rebuilt_blocks: list[str] = []
        for idx, (label, block) in enumerate(blocks):
            if idx in sections_to_drop:
                continue
            rebuilt_blocks.append(block)

        return "\n".join(rebuilt_blocks)

    # ── Helper: guardrail algoritmico word count ─────────────────────────────

    @staticmethod
    def _section_blocks(text: str) -> dict[str, str]:
        """
        Suddivide un documento Markdown in blocchi sezione.

        Ritorna un dizionario {label_normalizzata: testo_blocco} dove il testo
        include tutte le righe tra un'intestazione `## ...` e la successiva.
        L'etichetta è normalizzata a lowercase per il confronto case-insensitive.
        """
        blocks: dict[str, str] = {}
        current_label: Optional[str] = None
        current_lines: list[str] = []

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                # Salva il blocco corrente
                if current_label is not None:
                    blocks[current_label] = "\n".join(current_lines)
                # Avvia un nuovo blocco: prendi solo il testo (escludi tag [x N])
                current_label = stripped[3:].split("[")[0].strip().lower()
                current_lines = [line]
            elif current_label is not None:
                current_lines.append(line)

        # Salva l'ultimo blocco
        if current_label is not None:
            blocks[current_label] = "\n".join(current_lines)

        return blocks

    @staticmethod
    def _count_lyric_words(block_text: str) -> int:
        """
        Conta le parole di testo cantato in un blocco Markdown di sezione.

        Esclude:
          - Righe di accordi.
          - Righe di timestamp `*(M:SS – M:SS)*`.
          - Intestazioni `##`.
          - Tag strutturali `[Strumentale]`, `[x N]`, `__INSTRUMENTAL_ZONE__`, ecc.
          - Righe vuote.
        """
        import re
        _CHORD_TOKEN = re.compile(
            r'^[A-G][#b]?(?:m|maj|min|dim|aug|sus|add)?[0-9]?(?:/[A-G][#b]?)?$'
        )
        _SKIP_PATTERNS = re.compile(
            r'^(##|\*|\[x\s*\d|\[Strumentale|\[Assolo|\[Outro|\[Intro|\[Ponte|\[Solo|__INSTRUMENTAL_ZONE__|---$)'
        )

        total = 0
        for line in block_text.splitlines():
            s = line.strip()
            if not s:
                continue
            if _SKIP_PATTERNS.match(s):
                continue
            tokens = s.split()
            if tokens and all(_CHORD_TOKEN.match(t) for t in tokens):
                continue
            lyric_tokens = [t for t in tokens if not _CHORD_TOKEN.match(t) and t != "__INSTRUMENTAL_ZONE__"]
            total += len(lyric_tokens)

        return total

    def _apply_word_count_guardrail(
        self,
        draft: str,
        refined: str,
        expansion_factor: float = 2.0,
        max_new_words: int = 10,
    ) -> str:
        """
        Guardrail algoritmico sezione-per-sezione.

        Per ogni sezione presente nel draft originale, confronta il word count
        delle parole di testo cantato (escludendo accordi, timestamp e tag)
        tra il draft Whisper e il refined LLM.

        Se per una sezione vale:
            refined_wc > draft_wc * expansion_factor + max_new_words
        oppure la sezione nel draft è strumentale (word count 0) e l'LLM ha allucinato testo,
        quella sezione è considerata "allucinata" e viene sostituita
        chirurgicamente con la versione originale del draft.
        """
        draft_blocks   = self._section_blocks(draft)
        refined_blocks = self._section_blocks(refined)

        if not draft_blocks or not refined_blocks:
            return refined

        patched = refined
        any_patched = False

        for label, draft_block in draft_blocks.items():
            if label not in refined_blocks:
                continue  # Gestito da _validate_section_structure

            draft_wc   = self._count_lyric_words(draft_block)
            refined_wc = self._count_lyric_words(refined_blocks[label])

            is_instrumental_draft = (
                draft_wc == 0
                or "__INSTRUMENTAL_ZONE__" in draft_block
                or "[Instrumental / Outro]" in draft_block
                or "[Assolo]" in draft_block
                or "[Strumentale]" in draft_block
            )

            threshold = draft_wc * expansion_factor + max_new_words

            if (is_instrumental_draft and refined_wc > 0) or (refined_wc > threshold):
                logger.warning(
                    "[GUARDRAIL] Allucinazione rilevata in sezione '%s': "
                    "input=%d parole  output=%d parole  soglia=%.0f. "
                    "Ripristino dal draft Whisper originale.",
                    label, draft_wc, refined_wc, threshold,
                )
                patched = patched.replace(
                    refined_blocks[label],
                    draft_block,
                    1,
                )
                any_patched = True

        if any_patched:
            logger.info(
                "[GUARDRAIL] Patching completato. Sezioni corrette ripristinate dal draft."
            )

        return patched

    # ── Helper: validazione strutturale ─────────────────────────────────────

    def _validate_section_structure(
        self,
        draft: str,
        refined: str,
        song_sheet: SongSheet,
    ) -> str:
        """
        Verifica che tutte le sezioni uniche del SongSheet originale siano
        presenti nel testo raffinato. Se mancano sezioni, scarta l'intero
        raffinamento e ritorna il draft originale per preservare la timeline.
        """
        unique_sections = {s.label.strip().lower() for s in song_sheet.sections}

        refined_headers: set[str] = set()
        for line in refined.splitlines():
            if line.strip().startswith("##"):
                header_text = line.replace("##", "").split("[")[0].strip().lower()
                refined_headers.add(header_text)

        missing = unique_sections - refined_headers
        if missing:
            logger.warning(
                "[STRUTTURA] LLM Refinement scartato: sezioni mancanti nel raffinato: %s. "
                "Uso bozza originale per preservare la timeline.",
                missing,
            )
            return draft

        return refined

    def _call_lm_studio(self, markdown_draft: str) -> str:
        """Deprecated in v3.0 (100% locale senza LM Studio)."""
        return ""


# ---------------------------------------------------------------------------
# Funzione convenience
# ---------------------------------------------------------------------------


def detect_structure(
    aligned_lines:    list[AlignedLine],
    chord_timeline:   ChordTimeline,
    title:            str   = "Brano Sconosciuto",
    duration_seconds: float = 0.0,
    source_audio:     str   = "",
    group_size:       int   = 4,
    llm_enabled:      bool  = False,
) -> SongSheet:
    """
    Entry point semplificato per il rilevamento struttura.

    Args:
        aligned_lines:    Lista di AlignedLine da ChordTextAligner.
        chord_timeline:   ChordTimeline con bpm e estimated_key.
        title:            Titolo del brano.
        duration_seconds: Durata totale in secondi.
        source_audio:     Percorso file audio originale.
        group_size:       Linee per gruppo SSM.
        llm_enabled:      Attiva il raffinamento LLM post-render.

    Returns:
        SongSheet con sezioni, BPM, tonalità e metadata.
    """
    cfg = StructureConfig(group_size=group_size, llm_enabled=llm_enabled)
    return StructureDetector(cfg).detect(
        aligned_lines=aligned_lines,
        chord_timeline=chord_timeline,
        bpm=chord_timeline.bpm,
        title=title,
        duration_seconds=duration_seconds,
        source_audio=source_audio,
    )
