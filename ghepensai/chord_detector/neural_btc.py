"""
GhePensAI Studio v3.0 — Real Neural BTC Transformer Chord Recognizer
====================================================================
Usa il vero modello neurale **Bi-Directional Transformer for Chord Recognition**
(`puar-playground/btc-chord`, 8-layer Transformer, 170 accordi, licenza MIT)
sulla traccia strumentale separata (`instrumental.wav`):
  - Zero `librosa.effects.hpss` su CPU: 144-bin log-CQT -> Transformer su GPU ROCm/CUDA o CPU.
  - Decodifica di Viterbi sincronizzata ai beat/downbeat di `Beat This!`.
  - Estrazione delle **Top-3 ipotesi accordo con probabilità calibrate** (`ChordEvent.candidates`)
    per il Popover interattivo stile *Accordi e Spartiti Pro*.
  - Rilevamento slash-bass (`/basso`) dai bin gravi (C1–B3) dello stesso spettrogramma CQT.
  - Restituisce anche gli embedding Transformer 128-dim per frame per la segmentazione strutturale.
"""

from __future__ import annotations

import importlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy.stats import pearsonr

from ghepensai import config
from ghepensai.chord_detector.btc_recognizer import (
    NOTE_NAMES,
    _KK_MAJOR_PROFILE,
    _KK_MINOR_PROFILE,
    simplify_chord_label,
)
from ghepensai.hardware import HardwareBackendManager
from ghepensai.models import ChordCandidate, ChordEvent, ChordTimeline

logger = logging.getLogger(__name__)

# Parametri architetturali fissi del checkpoint BTC ISMIR 2019 (170 accordi)
_BTC_MODEL_CFG = dict(
    feature_size=144,
    timestep=108,
    input_dropout=0.2,
    layer_dropout=0.2,
    attention_dropout=0.2,
    relu_dropout=0.2,
    num_layers=8,
    num_heads=4,
    hidden_size=128,
    total_key_depth=128,
    total_value_depth=128,
    filter_size=128,
    loss="ce",
    probs_out=False,
    num_chords=170,
)
_BTC_FEATURE_CFG = dict(
    sr_target=22050,
    inst_len=10.0,
    n_bins=144,
    bins_per_octave=24,
    hop_length=2048,
)
_BTC_TIMESTEP = 108
_BTC_FRAME_SEC = _BTC_FEATURE_CFG["inst_len"] / _BTC_TIMESTEP  # ~0.0925926 s

_HARTE_QUALITY_MAP: dict[str, str] = {
    "maj": "",
    "min": "m",
    "dim": "dim",
    "aug": "aug",
    "min6": "m6",
    "maj6": "6",
    "min7": "m7",
    "minmaj7": "m(maj7)",
    "maj7": "maj7",
    "7": "7",
    "dim7": "dim7",
    "hdim7": "m7b5",
    "sus2": "sus2",
    "sus4": "sus4",
}

_ROOT_TO_PC: dict[str, int] = {
    "C": 0, "C#": 1, "Db": 1,
    "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8,
    "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def harte_to_songbook(harte_label: str) -> str:
    """
    Converte una label in notazione Harte prodotta da BTC (`A:min`, `C:maj7`, `D:hdim7`)
    nella notazione compatta da canzoniere (`Am`, `Cmaj7`, `Dm7b5`).
    """
    if not harte_label:
        return "N"
    raw = harte_label.strip()
    if raw in ("N", "X"):
        return "N"
    if ":" not in raw:
        return raw
    root, qual = raw.split(":", 1)
    # Eventuale basso dopo '/' nella notazione Harte
    bass_suffix = ""
    if "/" in qual:
        qual, bass_part = qual.split("/", 1)
        bass_suffix = f"/{bass_part}"
    mapped_qual = _HARTE_QUALITY_MAP.get(qual, qual)
    return f"{root}{mapped_qual}{bass_suffix}"


@dataclass
class NeuralBTCResult:
    """Risultato completo dell'inferenza neurale BTC."""

    timeline: ChordTimeline
    frame_embeddings: Optional[np.ndarray] = None  # [T, 128] float32
    frame_times: Optional[np.ndarray] = None       # [T] float32


class NeuralBTCChordRecognizer:
    """
    Riconoscitore di accordi basato sul vero modello Transformer BTC (`puar-playground/btc-chord`).
    """

    def __init__(
        self,
        repo_id: str = config.BTC_NEURAL_REPO,
        device: Optional[str] = None,
        cache_dir: Path = config.MODELS_DIR / "hf",
    ) -> None:
        self.repo_id = repo_id
        self.device = device or HardwareBackendManager.get_device_for_task("btc")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._mean = None
        self._std = None
        self._idx_to_chord: dict[int, str] = {}
        self._features_mod = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        from huggingface_hub import snapshot_download

        t0 = time.perf_counter()
        repo_root = Path(
            snapshot_download(self.repo_id, cache_dir=str(self.cache_dir))
        )
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        btc_model_mod = importlib.import_module("btc_src.btc_model")
        features_mod = importlib.import_module("btc_src.features")

        dev = "cuda:0" if self.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        model = btc_model_mod.BTC_model(config=_BTC_MODEL_CFG).to(dev)
        ckpt_path = repo_root / "btc_model_large_voca.pt"
        # weights_only=False richiesto perché il checkpoint BTC salva scalari numpy mean/std
        ckpt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval()

        self._model = model
        self._mean = ckpt["mean"]
        self._std = ckpt["std"]
        self._idx_to_chord = features_mod.idx2voca_chord()
        self._features_mod = features_mod
        self.device = dev
        logger.info(
            "✓ Modello neurale BTC (170 accordi) caricato su %s in %.2fs",
            dev,
            time.perf_counter() - t0,
        )

    def clear_model(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            HardwareBackendManager.clear_memory()

    @torch.no_grad()
    def recognize_audio(
        self,
        audio_path: str | Path,
        *,
        bpm: float = 120.0,
        beat_times: Optional[np.ndarray | list[float]] = None,
        downbeat_times: Optional[np.ndarray | list[float]] = None,
        vocab_mode: str = config.CHORD_VOCAB_MODE,
        snap_tolerance_ms: float = config.SNAP_TOLERANCE_MS,
        min_chord_duration: float = config.CHORD_MIN_DURATION,
        enable_slash_chords: bool = True,
    ) -> NeuralBTCResult:
        """
        Esegue l'inferenza neurale BTC sul file audio (preferibilmente `instrumental.wav`)
        e restituisce `ChordTimeline` con candidati Top-3 + embedding Transformer per frame.
        """
        self._load_model()
        assert self._model is not None and self._features_mod is not None

        t0 = time.perf_counter()
        raw_cqt = self._features_mod.audio_to_features(
            str(audio_path),
            **_BTC_FEATURE_CFG,
        )  # [144, T_real]

        t_real = int(raw_cqt.shape[1])
        if t_real == 0:
            return NeuralBTCResult(
                timeline=ChordTimeline(bpm=bpm, estimated_key="?", events=[])
            )

        feat = (raw_cqt.T - self._mean) / self._std  # [T_real, 144]
        n = _BTC_TIMESTEP
        rem = feat.shape[0] % n
        num_pad = (n - rem) % n
        if num_pad > 0:
            feat = np.pad(feat, ((0, num_pad), (0, 0)), mode="constant", constant_values=0.0)
        num_chunks = feat.shape[0] // n

        x = torch.tensor(feat, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs_chunks: list[np.ndarray] = []
        emb_chunks: list[np.ndarray] = []

        for c_idx in range(num_chunks):
            chunk = x[:, n * c_idx : n * (c_idx + 1), :]
            attn_out, _ = self._model.self_attn_layers(chunk)
            logits = self._model.output_layer.output_projection(attn_out)
            probs = torch.softmax(logits, dim=-1)
            probs_chunks.append(probs.squeeze(0).detach().cpu().numpy())
            emb_chunks.append(attn_out.squeeze(0).detach().cpu().numpy())

        frame_probs = np.concatenate(probs_chunks, axis=0)[:t_real]      # [T_real, 170]
        frame_embs = np.concatenate(emb_chunks, axis=0)[:t_real]         # [T_real, 128]
        frame_times = (np.arange(t_real, dtype=np.float32) * _BTC_FRAME_SEC)

        timeline = self.decode_probabilities(
            frame_probs=frame_probs,
            frame_times=frame_times,
            raw_cqt=raw_cqt,
            bpm=bpm,
            beat_times=beat_times,
            downbeat_times=downbeat_times,
            vocab_mode=vocab_mode,
            snap_tolerance_ms=snap_tolerance_ms,
            min_chord_duration=min_chord_duration,
            enable_slash_chords=enable_slash_chords,
        )

        # Normalizza gli embedding L2 per la matrice di auto-similarità strutturale
        emb_norms = np.linalg.norm(frame_embs, axis=1, keepdims=True)
        emb_norms = np.where(emb_norms < 1e-6, 1.0, emb_norms)
        frame_embs_norm = (frame_embs / emb_norms).astype(np.float32)

        logger.info(
            "✓ Neural BTC completato in %.2fs: %d eventi, tonalità=%s",
            time.perf_counter() - t0,
            len(timeline.events),
            timeline.estimated_key,
        )
        return NeuralBTCResult(
            timeline=timeline,
            frame_embeddings=frame_embs_norm,
            frame_times=frame_times,
        )

    def decode_probabilities(
        self,
        frame_probs: np.ndarray,
        frame_times: np.ndarray,
        *,
        raw_cqt: Optional[np.ndarray] = None,
        idx_to_chord: Optional[dict[int, str]] = None,
        bpm: float = 120.0,
        beat_times: Optional[np.ndarray | list[float]] = None,
        downbeat_times: Optional[np.ndarray | list[float]] = None,
        vocab_mode: str = "full",
        snap_tolerance_ms: float = config.SNAP_TOLERANCE_MS,
        min_chord_duration: float = config.CHORD_MIN_DURATION,
        enable_slash_chords: bool = True,
    ) -> ChordTimeline:
        """
        Decodifica Beat-Synchronized Viterbi sulle probabilità `[T, K]` con estrazione
        Top-3 candidati per evento e stima della tonalità. Separato per testabilità unitaria.
        """
        label_map = idx_to_chord or self._idx_to_chord
        n_frames, n_states = frame_probs.shape
        if n_frames == 0:
            return ChordTimeline(bpm=bpm, estimated_key="?", events=[])

        beats_arr = np.asarray(beat_times, dtype=np.float64) if beat_times is not None and len(beat_times) > 0 else None
        downbeats_arr = np.asarray(downbeat_times, dtype=np.float64) if downbeat_times is not None and len(downbeat_times) > 0 else None

        log_probs = np.log(np.clip(frame_probs, 1e-7, 1.0))
        path = self._beat_viterbi(
            log_probs=log_probs,
            frame_times=frame_times,
            beat_times=beats_arr,
            downbeat_times=downbeats_arr,
        )

        # Run-length encoding con estrazione Top-3 candidati neurali per segmento
        hop_sec = float(frame_times[1] - frame_times[0]) if n_frames > 1 else _BTC_FRAME_SEC
        events: list[ChordEvent] = []
        start_idx = 0
        for i in range(1, n_frames + 1):
            if i == n_frames or path[i] != path[start_idx]:
                state = int(path[start_idx])
                t_start = float(frame_times[start_idx])
                t_end = float(frame_times[i]) if i < n_frames else float(frame_times[-1]) + hop_sec
                seg_probs = frame_probs[start_idx:i].mean(axis=0)

                raw_label = harte_to_songbook(label_map.get(state, "N"))
                if raw_label != "N" and (t_end - t_start) >= min_chord_duration:
                    top_candidates = self._extract_top_candidates(
                        seg_probs=seg_probs,
                        label_map=label_map,
                        vocab_mode=vocab_mode,
                        top_k=3,
                    )
                    final_label = simplify_chord_label(raw_label, mode=vocab_mode)
                    if (
                        enable_slash_chords
                        and vocab_mode == "full"
                        and raw_cqt is not None
                        and (t_end - t_start) >= 0.75
                    ):
                        final_label = self._maybe_add_slash_from_cqt(
                            final_label, raw_cqt[:, start_idx:i]
                        )

                    # Assicura che il label vincente sia il primo nei candidati
                    conf = float(np.clip(seg_probs[state], 0.0, 1.0))
                    top_candidates = self._ensure_winner_first(final_label, conf, top_candidates)

                    events.append(
                        ChordEvent(
                            start_time=round(t_start, 4),
                            end_time=round(t_end, 4),
                            chord_label=final_label,
                            confidence=round(conf, 4),
                            candidates=top_candidates,
                        )
                    )
                start_idx = i

        # Pulizia micro-accordi di passaggio (< 0.55s con bassa confidenza < 0.58)
        events = self._smooth_transient_chords(events)

        # Merge di eventi contigui identici (es. dopo semplificazione vocab_mode)
        events = self._merge_adjacent(events)

        # Snap ai beat/downbeat rispettando snap_tolerance_ms
        if beats_arr is not None and len(beats_arr) > 0:
            events = self._snap_to_beats(
                events=events,
                beat_times=beats_arr,
                downbeat_times=downbeats_arr,
                snap_tolerance=max(0.03, float(snap_tolerance_ms) / 1000.0),
            )

        estimated_key = self._estimate_key(events, raw_cqt)
        return ChordTimeline(
            bpm=bpm,
            estimated_key=estimated_key,
            events=events,
            beat_times=[round(float(t), 3) for t in beats_arr] if beats_arr is not None else [],
            downbeat_times=[round(float(t), 3) for t in downbeats_arr] if downbeats_arr is not None else [],
        )

    @staticmethod
    def _beat_viterbi(
        log_probs: np.ndarray,
        frame_times: np.ndarray,
        beat_times: Optional[np.ndarray],
        downbeat_times: Optional[np.ndarray],
        base_switch_penalty: float = 2.4,
    ) -> np.ndarray:
        """Viterbi O(T*K) su log-probabilità neurali modulato dalla griglia metrica."""
        n_frames, n_states = log_probs.shape
        penalties = np.full(n_frames, base_switch_penalty, dtype=np.float64)

        if beat_times is not None and len(beat_times) > 0:
            bf = np.clip(np.searchsorted(frame_times, beat_times), 0, n_frames - 1)
            for idx in bf:
                penalties[max(0, idx - 1) : min(n_frames, idx + 2)] = base_switch_penalty * 0.45

        if downbeat_times is not None and len(downbeat_times) > 0:
            dbf = np.clip(np.searchsorted(frame_times, downbeat_times), 0, n_frames - 1)
            for idx in dbf:
                penalties[max(0, idx - 1) : min(n_frames, idx + 2)] = base_switch_penalty * 0.18

        backpointers = np.zeros((n_frames, n_states), dtype=np.int32)
        dp = log_probs[0].astype(np.float64).copy()

        for t in range(1, n_frames):
            pen = penalties[t]
            best_prev = int(np.argmax(dp))
            switch_val = dp[best_prev] - pen
            switched = dp < switch_val
            backpointers[t] = np.where(switched, best_prev, np.arange(n_states))
            dp = log_probs[t] + np.where(switched, switch_val, dp)

        path = np.zeros(n_frames, dtype=np.int32)
        path[-1] = int(np.argmax(dp))
        for t in range(n_frames - 1, 0, -1):
            path[t - 1] = backpointers[t, path[t]]
        return path

    @staticmethod
    def _extract_top_candidates(
        seg_probs: np.ndarray,
        label_map: dict[int, str],
        vocab_mode: str,
        top_k: int = 3,
    ) -> list[ChordCandidate]:
        """Aggrega le probabilità per etichetta normalizzata e restituisce i Top-K candidati."""
        agg: dict[str, float] = {}
        top_indices = np.argsort(seg_probs)[::-1][:16]
        for idx in top_indices:
            raw_lbl = harte_to_songbook(label_map.get(int(idx), "N"))
            if raw_lbl == "N":
                continue
            lbl = simplify_chord_label(raw_lbl, mode=vocab_mode)
            agg[lbl] = agg.get(lbl, 0.0) + float(seg_probs[int(idx)])

        ranked = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        total = sum(p for _, p in ranked) or 1.0
        return [
            ChordCandidate(
                chord_label=lbl,
                confidence=round(min(1.0, max(0.0, p / max(1.0, total))), 4),
            )
            for lbl, p in ranked
        ]

    @staticmethod
    def _ensure_winner_first(
        winner_label: str,
        winner_conf: float,
        candidates: list[ChordCandidate],
    ) -> list[ChordCandidate]:
        filtered = [c for c in candidates if c.chord_label != winner_label]
        out = [ChordCandidate(chord_label=winner_label, confidence=round(winner_conf, 4))]
        out.extend(filtered[:2])
        return out

    @staticmethod
    def _maybe_add_slash_from_cqt(base_label: str, cqt_slice: np.ndarray) -> str:
        """
        Rileva eventuali rivolti (/basso) dai primi 60 bin della CQT log (C1–B3, 24 bin/ottava)
        senza ricalcolare una seconda CQT.
        """
        if cqt_slice.shape[0] < 60 or cqt_slice.shape[1] == 0:
            return base_label
        # Root pitch class dell'accordo
        root_str = base_label[:2] if len(base_label) >= 2 and base_label[1] in ("#", "b") else base_label[:1]
        chord_root = _ROOT_TO_PC.get(root_str)
        if chord_root is None:
            return base_label

        # Energia lineare nei 60 bin bassi (2 bin/semitono) -> fold in 12 pitch-class
        bass_mag = np.exp(cqt_slice[:60, :]).mean(axis=1)  # [60]
        bass_pc = np.zeros(12, dtype=np.float64)
        for b in range(60):
            # BTC CQT parte da C1 (fmin default librosa = C1) -> semitono = b // 2
            semitone = (b // 2) % 12
            bass_pc[semitone] += bass_mag[b]

        norm = np.linalg.norm(bass_pc)
        if norm < 1e-6:
            return base_label
        bass_pc /= norm

        dom_pc = int(np.argmax(bass_pc))
        dom_strength = float(bass_pc[dom_pc])
        root_strength = float(bass_pc[chord_root])

        if dom_pc != chord_root and dom_strength >= 0.62 and dom_strength > root_strength * 2.2:
            interval = (dom_pc - chord_root) % 12
            if interval in {3, 4, 10}:
                return f"{base_label}/{NOTE_NAMES[dom_pc]}"
        return base_label

    @staticmethod
    def _smooth_transient_chords(
        events: list[ChordEvent],
        max_transient_dur: float = 0.55,
        min_keep_conf: float = 0.58,
    ) -> list[ChordEvent]:
        """
        Assorbe micro-accordi di passaggio spuri (< 0.55s e bassa confidenza < 0.58)
        nel vicino più forte (es. un breve `D` da 0.5s in mezzo a un `Dm` tenuto),
        preservando tutti i veri cambi di accordo veloci ad alta confidenza.
        """
        if len(events) < 3:
            return events

        cleaned: list[ChordEvent] = list(events)
        idx = 0
        while idx < len(cleaned):
            ev = cleaned[idx]
            dur = ev.end_time - ev.start_time
            if dur < max_transient_dur and ev.confidence < min_keep_conf and len(cleaned) >= 2:
                prev_ev = cleaned[idx - 1] if idx > 0 else None
                next_ev = cleaned[idx + 1] if idx + 1 < len(cleaned) else None

                # Preferisci il vicino con la stessa etichetta dell'altro lato o confidenza maggiore
                if prev_ev is not None and next_ev is not None:
                    if prev_ev.chord_label == next_ev.chord_label or prev_ev.confidence >= next_ev.confidence:
                        cleaned[idx - 1] = ChordEvent(
                            start_time=prev_ev.start_time,
                            end_time=ev.end_time,
                            chord_label=prev_ev.chord_label,
                            confidence=prev_ev.confidence,
                            candidates=prev_ev.candidates,
                        )
                    else:
                        cleaned[idx + 1] = ChordEvent(
                            start_time=ev.start_time,
                            end_time=next_ev.end_time,
                            chord_label=next_ev.chord_label,
                            confidence=next_ev.confidence,
                            candidates=next_ev.candidates,
                        )
                    cleaned.pop(idx)
                    continue
            idx += 1
        return cleaned

    @staticmethod
    def _merge_adjacent(events: list[ChordEvent]) -> list[ChordEvent]:
        if not events:
            return []
        merged: list[ChordEvent] = [events[0]]
        for ev in events[1:]:
            prev = merged[-1]
            if ev.chord_label == prev.chord_label and (ev.start_time - prev.end_time) < 0.35:
                merged[-1] = ChordEvent(
                    start_time=prev.start_time,
                    end_time=ev.end_time,
                    chord_label=prev.chord_label,
                    confidence=round((prev.confidence + ev.confidence) / 2.0, 4),
                    candidates=prev.candidates or ev.candidates,
                )
            else:
                merged.append(ev)
        return merged

    @staticmethod
    def _snap_to_beats(
        events: list[ChordEvent],
        beat_times: np.ndarray,
        downbeat_times: Optional[np.ndarray],
        snap_tolerance: float,
    ) -> list[ChordEvent]:
        snapped: list[ChordEvent] = []
        for ev in events:
            new_start = ev.start_time
            if downbeat_times is not None and len(downbeat_times) > 0:
                db_dists = np.abs(downbeat_times - new_start)
                min_db = int(np.argmin(db_dists))
                if db_dists[min_db] <= snap_tolerance * 1.25:
                    new_start = float(downbeat_times[min_db])
                else:
                    b_dists = np.abs(beat_times - new_start)
                    min_b = int(np.argmin(b_dists))
                    if b_dists[min_b] <= snap_tolerance:
                        new_start = float(beat_times[min_b])
            else:
                b_dists = np.abs(beat_times - new_start)
                min_b = int(np.argmin(b_dists))
                if b_dists[min_b] <= snap_tolerance:
                    new_start = float(beat_times[min_b])

            new_end = ev.end_time
            if new_end <= new_start + 0.05:
                new_start = ev.start_time
            snapped.append(
                ChordEvent(
                    start_time=round(new_start, 4),
                    end_time=round(new_end, 4),
                    chord_label=ev.chord_label,
                    confidence=ev.confidence,
                    candidates=ev.candidates,
                )
            )
        return snapped

    @staticmethod
    def _estimate_key(events: list[ChordEvent], raw_cqt: Optional[np.ndarray]) -> str:
        """Stima la tonalità combinando profilo pitch-class CQT e durata degli accordi rilevati."""
        pc_profile = np.zeros(12, dtype=np.float64)
        for ev in events:
            lbl = ev.chord_label.split("/")[0]
            root_str = lbl[:2] if len(lbl) >= 2 and lbl[1] in ("#", "b") else lbl[:1]
            pc = _ROOT_TO_PC.get(root_str)
            if pc is None:
                continue
            dur = max(0.1, ev.duration)
            is_minor = lbl[len(root_str) :].startswith("m") and not lbl[len(root_str) :].startswith("maj")
            pc_profile[pc] += dur * 1.5
            pc_profile[(pc + (3 if is_minor else 4)) % 12] += dur * 1.0
            pc_profile[(pc + 7) % 12] += dur * 0.8

        if pc_profile.sum() < 1e-6 and raw_cqt is not None and raw_cqt.shape[0] >= 24:
            mag = np.exp(raw_cqt).mean(axis=1)
            for b in range(len(mag)):
                pc_profile[(b // 2) % 12] += mag[b]

        if pc_profile.sum() < 1e-6:
            return "?"

        best_key = "?"
        best_corr = -np.inf
        for root in range(12):
            c_maj, _ = pearsonr(pc_profile, np.roll(_KK_MAJOR_PROFILE, root))
            if c_maj > best_corr:
                best_corr = c_maj
                best_key = NOTE_NAMES[root]
            c_min, _ = pearsonr(pc_profile, np.roll(_KK_MINOR_PROFILE, root))
            if c_min > best_corr:
                best_corr = c_min
                best_key = f"{NOTE_NAMES[root]}m"
        return best_key
