<div align="center">

<img src="assets/logo.svg" width="112" height="112" alt="GhePensAI Studio Logo" />

# GhePensAI Studio

**Suite AI 100% locale e open-source per musicisti e band: ripulisci e mixa tracce da sala prove senza DAW e genera canzonieri interattivi con accordi sincronizzati sulla sillaba esatta.**

Un'applicazione studio costruita con **Python**, **FastAPI** e **React + TypeScript** per **Linux**, **Windows** e **macOS** — zero cloud, zero API key, piena accelerazione **AMD ROCm**, **NVIDIA CUDA**, **Apple Silicon MPS** e **CPU**.

[![Pre-Release](https://img.shields.io/github/v/release/DDR-web/GhePensAI?include_prereleases&color=FFD300&style=flat-square)](https://github.com/DDR-web/GhePensAI/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-10B981?style=flat-square)](LICENSE)
[![Stack: FastAPI + React](https://img.shields.io/badge/stack-FastAPI%20%2B%20React%2019-F97316?style=flat-square)](#architettura)
[![100% Local AI](https://img.shields.io/badge/100%25%20Local-ROCm%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-3B82F6?style=flat-square)](#installazione-rapida)

<br>

<img src="assets/screenshot.png" alt="GhePensAI Studio — Canzoniere AI con diagrammi accordi, rilevamento struttura e player sincronizzato" width="860" />

</div>

---

## Demo

<p align="center">
  <strong>Interfaccia interattiva in azione (Canzoniere AI, player sincronizzato &amp; strumenti live)</strong><br><br>
  <img src="assets/demo.gif" alt="GhePensAI Studio Demo" width="860" /><br>
  <sub><a href="assets/demo.webm">Scarica / apri il video originale in alta risoluzione (.webm)</a></sub>
</p>

---

## Roadmap & Stato del Progetto

La versione **1.0** verrà rilasciata quando tutte e tre le aree principali della suite saranno attive e funzionanti. Nell'interfaccia il flusso è ordinato in base al lavoro reale del musicista: **prima sistemi l'audio da sala prove, poi generi il canzoniere (e in futuro spartiti/tab)**.

| Ordine UI | Modulo | Stato | Versione |
| :---: | :--- | :---: | :---: |
| **Step 1** | **Sala Prove Mini-Mixer** (*6-stem BS-RoFormer, AI De-Reverb, 3 macro-manopole Pedalboard zero-DAW, export -14 LUFS & invio al Canzoniere*) | **Attiva (Beta)** | `v0.6.0-beta` |
| **Step 2** | **Canzoniere AI** (*Testo multilingua + Accordi neurali sulla sillaba esatta + Export PDF/MD/ChordPro & Setlist*) | **Attiva (Beta)** | `v0.3.0-beta` → `v0.6.0-beta` |
| **Step 3** | **Spartiti & Tablature Nota-per-Nota** (*Chitarra, Basso, Piano, Batteria, Voce con player AlphaTab & `.gp5`/MusicXML*) | Pianificata | `v1.0.0` |

---

## Funzionalità Attive (`v0.6.0-beta`)

| Categoria | Capacità |
| --- | --- |
| **Step 1 · Separatore 6-Stem & Mini-Mixer** | Isola **Voce**, **Chitarra**, **Basso**, **Batteria**, **Tastiere** e **Altro** con **BS-RoFormer SW** (GPU Studio) o `htdemucs_6s`, con console a 6 fader verticali, Pan stereo `L · C · R`, **Mute/Solo**, VU-meter e monitoraggio **WebAudio real-time** a latenza zero con switch **A/B Originale vs Mix**. |
| **Step 1 · 3 Macro-Manopole & De-Reverb AI** | Nessuna DAW da imparare: regola **Corpo / Calore**, **Spinta / Presenza** e **Spazio / Ambiente** (motore C++ **Spotify Pedalboard**), applica 6 preset da sala prove, asciuga il rimbombo con **Mel-Band RoFormer De-Reverb** + Noise Gate automatico e invia il mix pulito al Canzoniere AI in un click. |
| **Step 1 · Export Studio (-14 LUFS)** | Normalizzazione anti-clipping automatica `-14 LUFS` (`pyloudnorm` + true-peak limiter) per esportare **Mix Completo**, **Minus-One** (base senza lo strumento scelto) o **Stems ZIP** in **MP3**, **WAV** e **FLAC**. |
| **Step 2 · Separazione Vocale & Accordi BTC** | Separazione 2-stem **Mel-Band RoFormer** (*Studio*) / **Kim_Vocal_2.onnx** (*Portable*), beat/downbeat via **Beat This!** e Transformer neurale **BTC** (170 accordi con candidati **Top-3** e bassi slash `C/E`). |
| **Step 2 · ASR Cantato Multilingua** | **Qwen3-ASR-1.7B** (*Studio*) / **0.6B** (*Portable*) + **Qwen3-ForcedAligner-0.6B** con auto-rilevamento reale della lingua, chunking sui silenzi, vocal RMS gate adattivo e filtri anti-allucinazione. |
| **Step 2 · Canzoniere Interattivo & Export** | Layout stile *Accordi e Spartiti* senza accordi duplicati sui cambi sezione, popover **Top-3 IA** e spostamento sillabico `◀` / `▶`, switch `C D E` ⇄ `Do Re Mi`, **Traspositore**, **Capotasto Intelligente**, diagrammi SVG Chitarra/Piano, player sincronizzato (`Mix / Voce / Base`), export **PDF / MD / ChordPro** e **Setlist PDF**. |
| **Hardware Auto-Tier** | Rileva automaticamente GPU **AMD ROCm**, **NVIDIA CUDA**, **Apple Silicon MPS**, **DirectML** o **CPU** e seleziona il tier ottimale (`STUDIO` ≥ 12 GB VRAM vs `PORTABLE`). |

---

## Performance Reali

Test eseguiti in locale su **AMD Radeon RX 7800 XT (16 GB VRAM, ROCm)** + Ryzen 5 7600 (Tier `STUDIO`):

| Tipo di Audio | Durata Brano | Tempo Elaborazione | Velocità (RTF) |
| :--- | :---: | :---: | :---: |
| **Brano Studio Italiano** | `~3:00` | **~61 s** | `0.34x` |
| **Registrazione Sala Prove Live** | `~5:00` | **~150 s** | `0.50x` |

---

## Installazione Rapida

### Prerequisiti
- **Python 3.10+** (consigliato 3.12 / 3.13)
- **FFmpeg** installato nel `PATH` (o in `~/.local/bin/ffmpeg`)
- **PyTorch** con supporto alla propria GPU (ROCm, CUDA o MPS; funziona anche su CPU in Tier `PORTABLE`)
- *(Opzionale, solo per modificare il frontend)* **Node.js 20+**

### 1. Clona il repository e crea l'ambiente virtuale

```bash
git clone https://github.com/DDR-web/GhePensAI.git
cd GhePensAI
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Installa PyTorch per la tua GPU + GhePensAI

Installa prima la build di PyTorch corretta dal sito [pytorch.org](https://pytorch.org/get-started/locally/) (CUDA, ROCm o CPU), poi installa il pacchetto:

```bash
pip install -e .
```

### 3. Avvia GhePensAI Studio

**Linux / macOS:**

```bash
./run_studio.sh
```

**Windows (PowerShell):**

```powershell
.\run_studio.ps1
```

**Oppure da CLI:**

```bash
ghepensai studio           # Avvia l'app web locale su http://127.0.0.1:8765
ghepensai check            # Verifica dipendenze, GPU, Tier e cache modelli
ghepensai process song.mp3 # Genera il canzoniere direttamente da terminale
```

> Al primo utilizzo di un modello AI, GhePensAI scarica automaticamente i pesi nella cartella locale `cache/models/` (gestibili anche dal pannello **Modelli AI** nell'interfaccia). Una volta scaricati, l'intera suite gira **100% offline**.

---

## Architettura

```text
GhePensAI/
├── assets/                  # Logo (SVG/PNG), screenshot e demo
├── ghepensai/
│   ├── hardware.py          # Rilevamento GPU multi-backend & Auto-Tier (STUDIO / PORTABLE)
│   ├── model_manager.py     # Registro & cache locale modelli AI
│   ├── separator/           # Mel-Band RoFormer, BS-RoFormer 6-Stem, AI De-Reverb, HTDemucs
│   ├── mixer/               # Motore Sala Prove Mini-Mixer (Spotify Pedalboard + -14 LUFS)
│   ├── chord_detector/      # Neural BTC Transformer (170 accordi), Beat This!, teoria musicale
│   ├── transcriber/         # Qwen3-ASR + Qwen3-ForcedAligner (+ fallback faster-whisper)
│   ├── aggregator/          # Allineamento sillaba-accordo, struttura brano, PDF/MD/ChordPro
│   ├── server/              # Backend FastAPI locale, coda job sequenziale, HTTP 206 streaming
│   └── cli.py               # CLI Typer (studio, process, check, models, setlist)
├── frontend/                # Interfaccia React 19 + TypeScript + Tailwind v4 (dist pre-compilato)
├── tests/                   # Suite di test pytest (326 test)
├── run_studio.sh            # Launcher Linux / macOS
└── run_studio.ps1           # Launcher Windows
```

---

## Licenza

Distribuito sotto licenza **MIT**. Vedi [`LICENSE`](LICENSE) per i dettagli.
