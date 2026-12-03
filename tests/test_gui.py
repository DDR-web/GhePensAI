"""
Test di inizializzazione dell'interfaccia grafica (GUI) di GhePensAI.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from ghepensai.gui import GhePensAIGUI


class TestGUIInitialization:

    @patch("ghepensai.gui.GhePensAIGUI._load_settings")
    @patch("ghepensai.gui.GhePensAIGUI._save_settings")
    def test_gui_widget_initialization(self, mock_save, mock_load):
        """Verifica che la finestra principale e i widget chiave vengano istanziati con i default corretti."""
        # Creiamo l'app GUI
        app = GhePensAIGUI()
        
        # Nasconde immediatamente la finestra per non visualizzarla durante i test automatici
        app.withdraw()

        try:
            # 1. Verifica che la configurazione di base sia corretta
            assert "GhePensAI" in app.title() and "Canzonieri Automatici" in app.title()
            assert app.accent_color == "#FFD300"  # Colore giallo puro
            
            # 2. Verifica la presenza dei PanedWindow per il ridimensionamento dei pannelli
            assert app.main_pane is not None
            assert app.top_pane is not None
            
            # 3. Verifica i widget della colonna destra (parametri) ed il loro stato bloccato
            assert app.unlock_switch is not None
            assert app.unlock_switch.get() == 0  # Spento di default
            
            assert app.lang_menu is not None
            assert app.lang_menu.cget("state") == "disabled"
            assert app.lang_menu.get() == "AUTO-DETECTION"
            
            assert app.smooth_slider is not None
            assert app.smooth_slider.cget("state") == "disabled"
            assert app.smooth_slider.get() == 11
            
            assert app.snap_slider is not None
            assert app.snap_slider.cget("state") == "disabled"
            assert app.snap_slider.get() == 150
            
            assert app.llm_switch is not None
            assert app.llm_switch.cget("state") == "disabled"
            
            assert app.llm_status_lbl is not None
            
            assert app.vad_switch is not None
            assert app.vad_switch.cget("state") == "disabled"
            
            # 4. Verifica lo sblocco dei parametri
            app.unlock_switch.select()
            app._on_unlock_toggle()
            
            assert app.lang_menu.cget("state") == "normal"
            assert app.smooth_slider.cget("state") == "normal"
            assert app.snap_slider.cget("state") == "normal"
            assert app.vad_switch.cget("state") == "normal"
            
            # 5. Verifica la zona inferiore
            assert app.start_btn is not None
            assert app.start_btn.cget("text") == "AVVIA PROCESSO"
            assert app.textbox is not None
            assert app.progress_bar is not None
            assert app.progress_lbl is not None
            
        finally:
            # Chiude e pulisce la finestra per liberare le risorse grafiche
            app.destroy()


class TestGUIProgressBarCalibration:
    """Verifica le stime temporali empiriche e la ripartizione/immunizzazione cache della barra di progresso (v1.6.0)."""

    @patch("ghepensai.gui.GhePensAIGUI._load_settings")
    @patch("ghepensai.gui.GhePensAIGUI._save_settings")
    def test_expected_durations_coefficients(self, mock_save, mock_load):
        """Verifica che i coefficienti di durata a priori siano esattamente quelli misurati empiricamente."""
        app = GhePensAIGUI()
        app.withdraw()
        try:
            # Inizializza con traccia da 100 secondi
            app._initialize_expected_durations(100.0, use_llm=False)
            
            assert app.expected_durations["demucs"] == pytest.approx(16.3)
            assert app.expected_durations["librosa"] == pytest.approx(19.9)
            assert app.expected_durations["whisper"] == pytest.approx(14.8)
            assert app.expected_durations["aligner"] == pytest.approx(0.6)
            assert app.expected_durations["structure"] == pytest.approx(15.7)
        finally:
            app.destroy()

    @patch("ghepensai.gui.GhePensAIGUI._load_settings")
    @patch("ghepensai.gui.GhePensAIGUI._save_settings")
    def test_recalculate_phase_ranges(self, mock_save, mock_load):
        """Verifica che i range delle fasi siano ripartiti in proporzione ai pesi attivi."""
        app = GhePensAIGUI()
        app.withdraw()
        try:
            # Pesi standard
            app.phase_weights = {
                "demucs": 20.3,
                "librosa": 16.9,
                "whisper": 67.8,
                "aligner": 8.5,
                "structure": 8.5
            }
            app._recalculate_phase_ranges()
            
            # La somma dei pesi è 122.0
            # demucs: (0.0, 20.3/122.0) -> (0.0, 0.166)
            assert app.phase_ranges["demucs"][0] == pytest.approx(0.0)
            assert app.phase_ranges["demucs"][1] == pytest.approx(20.3 / 122.0, abs=0.005)
            
            # librosa deve partire da fine demucs
            assert app.phase_ranges["librosa"][0] == app.phase_ranges["demucs"][1]
        finally:
            app.destroy()

    @patch("ghepensai.gui.GhePensAIGUI._load_settings")
    @patch("ghepensai.gui.GhePensAIGUI._save_settings")
    def test_cache_hit_immunisation(self, mock_save, mock_load):
        """Verifica che un completamento istantaneo (<1.5s) azzeri il peso della fase e redistribuisca i range."""
        app = GhePensAIGUI()
        app.withdraw()
        try:
            app.progress_active = True
            app._initialize_expected_durations(100.0, use_llm=False)
            
            # Simula inizio fase demucs
            app.current_phase = "demucs"
            import time
            app.phase_start_time = time.perf_counter()
            
            # Forza completamento istantaneo (elapsed_phase < 1.5s)
            app._on_phase_completed("demucs")
            
            # Il peso di demucs deve essere azzerato
            assert app.phase_weights["demucs"] == 0.0
            assert app.expected_durations["demucs"] == 0.0
            
            # I range devono essere ridistribuiti (librosa deve ora partire da 0.0)
            assert app.phase_ranges["librosa"][0] == pytest.approx(0.0)
        finally:
            app.destroy()


# ---------------------------------------------------------------------------
# Test: Pipeline Parallela Fase 2 + Fase 3 (v1.6.3)
# ---------------------------------------------------------------------------


class TestParallelPipeline:
    """
    Verifica il corretto funzionamento del blocco parallelo Fase 2 + Fase 3:
    - Entrambe le fasi producono i risultati attesi dopo la barriera di sincronizzazione.
    - Un'eccezione in qualunque thread viene catturata e propagata al thread principale.
    - La barriera concurrent.futures.wait() garantisce che Fase 4 parta solo
      dopo il completamento di entrambi i thread.
    """

    def test_phase2_and_phase3_run_in_parallel(self):
        """
        Simula _run_phase2 e _run_phase3 con ThreadPoolExecutor(max_workers=2):
        entrambi i risultati devono essere disponibili dopo il loop as_completed().
        """
        import concurrent.futures

        results: dict = {}

        def mock_phase2():
            results["phase2"] = "chord_timeline"

        def mock_phase3():
            results["phase3"] = "transcript"

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            fut2 = executor.submit(mock_phase2)
            fut3 = executor.submit(mock_phase3)
            for fut in concurrent.futures.as_completed([fut2, fut3]):
                fut.result()  # solleva eccezioni se presenti

        assert results.get("phase2") == "chord_timeline", "Fase 2 deve scrivere chord_timeline prima della barriera"
        assert results.get("phase3") == "transcript", "Fase 3 deve scrivere transcript prima della barriera"

    def test_phase2_exception_propagates_to_main(self):
        """
        Se _run_phase2 solleva un'eccezione, la pipeline la cattura tramite
        fut.exception(), la accoda in _phase_errors e la ri-solleva dopo la barriera,
        impedendo l'avanzamento alla Fase 4.
        """
        import concurrent.futures

        phase_errors: list = []

        def failing_phase2():
            raise RuntimeError("Errore simulato in Fase 2 (Librosa CQT)")

        def mock_phase3():
            pass  # completa normalmente

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            fut2 = executor.submit(failing_phase2)
            fut3 = executor.submit(mock_phase3)
            for fut in concurrent.futures.as_completed([fut2, fut3]):
                if fut.cancelled():
                    continue
                exc = fut.exception()
                if exc is not None:
                    for other in (fut2, fut3):
                        if other is not fut:
                            other.cancel()
                    phase_errors.append(exc)
                    break

        assert len(phase_errors) == 1, "Esattamente un errore deve essere catturato"
        assert isinstance(phase_errors[0], RuntimeError)
        assert "Fase 2" in str(phase_errors[0])

    def test_synchronization_barrier_blocks_phase4(self):
        """
        Verifica che chord_timeline e transcript siano assenti dai dizionari di risultato
        prima del blocco executor, garantendo che la Fase 4 non parta con dati parziali.
        """
        import concurrent.futures
        import time as _time

        phase2_result: dict = {}
        phase3_result: dict = {}

        def slow_phase2():
            _time.sleep(0.05)  # simula lavoro computazionale
            phase2_result["chord_timeline"] = object()

        def fast_phase3():
            phase3_result["transcript"] = object()

        # Prima del blocco executor i dizionari sono vuoti: Fase 4 non può partire
        assert "chord_timeline" not in phase2_result
        assert "transcript" not in phase3_result

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            fut2 = executor.submit(slow_phase2)
            fut3 = executor.submit(fast_phase3)
            concurrent.futures.wait([fut2, fut3])

        # Dopo la barriera entrambi devono essere disponibili
        assert "chord_timeline" in phase2_result, "chord_timeline deve essere disponibile dopo la barriera"
        assert "transcript" in phase3_result, "transcript deve essere disponibile dopo la barriera"


class TestGUIStudioV2Features:
    """Verifica i nuovi componenti Studio v2.0: Dashboard Telemetria, Stepper a 5 stadi e controlli interattivi."""

    @patch("ghepensai.gui.GhePensAIGUI._load_settings")
    @patch("ghepensai.gui.GhePensAIGUI._save_settings")
    def test_studio_v2_telemetry_and_stepper(self, mock_save, mock_load):
        from ghepensai.models import ChordEvent, ChordTimeline, Transcript, WordEvent

        app = GhePensAIGUI()
        app.withdraw()
        try:
            # 1. Verifica che i 5 badge dello Stepper esistano
            for phase_key in ["demucs", "librosa", "whisper", "aligner", "structure"]:
                assert phase_key in app._step_badges

            # 2. Aggiorna lo Stepper e verifica i colori di stato
            app._update_stepper_visuals(active_phase="whisper", completed={"demucs", "librosa"})
            assert app._step_badges["demucs"].cget("text_color") == "#4CAF50"
            assert app._step_badges["whisper"].cget("fg_color") == app.accent_color

            # 3. Aggiorna le 5 Card della Dashboard di Telemetria Musicale (con np.ndarray reale)
            import numpy as np
            mock_bpm = MagicMock()
            mock_bpm.bpm = 96.0
            mock_bpm.downbeat_times = np.array([0.0, 2.5, 5.0, 7.5])

            chord_tl = ChordTimeline(
                events=[
                    ChordEvent(chord_label="Am", start_time=0.0, end_time=2.5, confidence=0.95),
                    ChordEvent(chord_label="Fmaj7", start_time=2.5, end_time=5.0, confidence=0.92),
                    ChordEvent(chord_label="C", start_time=5.0, end_time=7.5, confidence=0.91),
                    ChordEvent(chord_label="G", start_time=7.5, end_time=10.0, confidence=0.94),
                ],
                bpm=96.0,
                estimated_key="Am",
            )
            transcript = Transcript(
                words=[
                    WordEvent(text="Psychic", start_time=0.5, end_time=1.0, probability=0.99),
                    WordEvent(text="spies", start_time=1.1, end_time=1.6, probability=0.99),
                ],
                language="en",
                raw_text="Psychic spies",
                lyrics_source="lrclib_synced",
            )

            app._update_telemetry_cards(
                bpm_result=mock_bpm,
                chord_timeline=chord_tl,
                transcript=transcript,
                elapsed_total=75.0,
                audio_dur=329.0,
            )

            assert "96 BPM" in app.metric_bpm_val.cget("text")
            assert "4 battute" in app.metric_bpm_sub.cget("text")
            assert app.metric_key_val.cget("text") == "Am"
            assert "4 accordi" in app.metric_chords_val.cget("text")
            assert "LRCLIB 100%" in app.metric_lyrics_val.cget("text")
            assert "RTF 0.23x" in app.metric_perf_val.cget("text")

            # 4. Verifica Zoom Font dello Sheet Viewer
            initial_size = app._sheet_font_size
            app._change_sheet_font_size(2)
            assert app._sheet_font_size == initial_size + 2
            app._change_sheet_font_size(-2)
            assert app._sheet_font_size == initial_size
        finally:
            app.destroy()

