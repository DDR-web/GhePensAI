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
| **Step 1** | **Sala Prove Mini-Mixer** (*6-stem BS-RoFormer, Noise Gate reale, 3 riverberi Stanza/Sala/Chiesa, anti-distorsione Basso, AI De-Reverb, annullamento job, export singolo strumento & -14 LUFS*) | **Attiva (Beta)** | `v0.6.3-beta` |
| **Step 2** | **Canzoniere AI** (*Whisper Large-v3-Turbo Vocal-Island VAD + Neural BTC 170+ Beat-Sync arpeggi/metal + Preset Milanese + Structure Engine v2 + Export PDF on-demand/MD/ChordPro & Setlist*) | **Attiva (Beta)** | `v0.3.0-beta` → `v0.6.3-beta` |
| **Step 3** | **Spartiti & Tablature Nota-per-Nota** (*Chitarra, Basso, Piano, Batteria, Voce con player AlphaTab & `.gp5`/MusicXML*) | Pianificata | `v1.0.0` |

---

## Funzionalità Attive (`v0.6.3-beta`)

| Categoria | Capacità |
| --- | --- |
| **Step 1 · Separatore 6-Stem & Mini-Mixer** | Isola **Voce**, **Chitarra**, **Basso**, **Batteria**, **Tastiere** e **Altro** con **BS-RoFormer SW** (GPU Studio) o `htdemucs_6s`, console a 6 fader verticali, Pan stereo `L · C · R`, **Mute/Solo**, VU-meter, **download diretto del singolo strumento (`↓`)** e monitoraggio **WebAudio real-time** con switch **A/B Originale vs Mix**. |
| **Step 1 · Noise Gate, 3 Riverberi & De-Reverb AI** | Nessuna DAW da imparare: **3 macro-manopole** (*Corpo/Calore*, *Spinta/Presenza*, *Spazio/Ambiente*), **3 riverberi distinti** (**Stanza**, **Sala**, **Chiesa**), **Noise Gate reale** (`AudioWorklet` + `Pedalboard` con LED live `GATE` e pulsante `Anti-Ronzio -38 dB`), **protezione anti-distorsione sul Basso** (filtro sub `32 Hz` + compressore ottico + limiter fino a `+12 dB`) e switch globale **AI De-Reverb ON/OFF** con `% eco rimosso`. |
| **Step 1 · Export Studio (-14 LUFS)** | Normalizzazione anti-clipping automatica `-14 LUFS` (`pyloudnorm` + true-peak limiter) per esportare **Mix Completo**, **Singolo Strumento**, **Minus-One** (base senza lo strumento scelto) o **Stems ZIP** in **MP3**, **WAV** e **FLAC**, più invio diretto al Canzoniere AI in un click. |
| **Step 2 · Separazione Vocale & Accordi BTC Beat-Sync** | Separazione 2-stem **Mel-Band RoFormer** (*Studio*, `overlap=4` GPU batch) / **Kim_Vocal_2.onnx** (*Portable*), beat/downbeat via **Beat This!** e **Neural BTC 170+** con decodifica **Beat-Synchronous Viterbi**, soglia energetica locale (~20s) per arpeggi intro ad alta dinamica, recupero buchi `"N"` e power chord rapidi su riff metal distorti, durata minima adattiva al BPM, accordi pedale sostenuti su intere strofe e anticipazione sul battere ai confini strofa/ritornello (con **Top-3** e bassi slash `C/E`). |
| **Step 2 · ASR Cantato & Structure Engine v2** | **Whisper Large-v3-Turbo** di default con **Vocal-Island Silero VAD** (trascrizione indipendente per sezione senza salti dopo assoli lunghi o parole teletrasportate), **preset `Italiano / Milanese (Lombardo)`** con prompt naturale e **glossario dialettale personalizzabile**, pulizia vocali tenute (+ **Qwen3-ASR 1.7B** selezionabile in *Opzioni Avanzate* con Timestamp-Collapse Guard) e **Song Structure Engine v2** (Foote Checkerboard Novelty + strofe numerate cronologicamente `Strofa 1, 2, …`). |
| **Step 2 · Canzoniere Interattivo, Annulla, PDF On-Demand & Zero-RAM** | Layout stile *Accordi e Spartiti* con **wrap automatico degli accordi su assoli/strumentali lunghi** (UI, PDF, MD), **generazione PDF strettamente on-demand** al clic (con overlay grigio semitrasparente e barra di caricamento), **pulsante Annulla cooperativo** su hover (Canzoniere e Mini-Mixer) con rilascio immediato RAM/VRAM, popover **Top-3 IA**, `C D E` ⇄ `Do Re Mi`, **Traspositore**, **Capotasto Intelligente**, diagrammi SVG Chitarra/Piano, **scorciatoie stile YouTube** (`Spazio`/`K`, `M`, `←`/`→` ±5s, `↑`/`↓` ±5% con HUD) e **spegnimento automatico via WebSocket** (o pulsante **Spegni**) che libera **100% RAM e VRAM** alla chiusura del browser. |
| **Hardware Auto-Tier & Auto-Update** | Rileva automaticamente GPU **AMD ROCm**, **NVIDIA CUDA**, **Apple Silicon MPS**, **DirectML** o **CPU** (`STUDIO` ≥ 7.5 GB VRAM vs `PORTABLE`), pre-carica `libcublas.so.12` dal `.venv` su laptop NVIDIA con **fallback trasparente `CUDA → CPU int8`**, e integra **controllo/aggiornamento automatico da GitHub in 1 clic** (100% offline-safe, con modale changelog, protezione di PyTorch/ROCm/CUDA e riavvio automatico). |

---

## Performance Reali

Test eseguiti in locale su **AMD Radeon RX 7800 XT (16 GB VRAM, ROCm)** + Ryzen 5 7600 (Tier `STUDIO`, qualità massima `overlap=4`):

| Tipo di Audio | Durata Brano | Tempo Elaborazione | Velocità (RTF) |
| :--- | :---: | :---: | :---: |
| **Brano Studio Italiano** | `~3:00` | **~61 s** | `0.34x` |
| **Brano Studio FLAC (5:30)** | `~5:30` | **~121 s** | `0.37x` |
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
ghepensai studio           # Avvia l'app web locale su http://127.0.0.1:8420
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
│   ├── updater.py           # Controllo release GitHub (offline-safe) & self-updater 1-clic
│   ├── model_manager.py     # Registro & cache locale modelli AI
│   ├── separator/           # Mel-Band RoFormer, BS-RoFormer 6-Stem, AI De-Reverb, HTDemucs
│   ├── mixer/               # Motore Sala Prove Mini-Mixer (Spotify Pedalboard + -14 LUFS)
│   ├── chord_detector/      # Neural BTC Transformer (170 accordi, Beat-Sync), Beat This!, teoria musicale
│   ├── transcriber/         # Whisper Large-v3-Turbo (default) + Qwen3-ASR & ForcedAligner
│   ├── aggregator/          # Allineamento sillaba-accordo, Structure Engine v2, PDF/MD/ChordPro
│   ├── server/              # Backend FastAPI locale, WebSocket auto-shutdown, coda job, HTTP 206 streaming
│   └── cli.py               # CLI Typer (studio, process, check, models, setlist)
├── frontend/                # Interfaccia React 19 + TypeScript + Tailwind v4 (dist pre-compilato)
├── tests/                   # Suite di test pytest (350 test)
├── run_studio.sh            # Launcher Linux / macOS
└── run_studio.ps1           # Launcher Windows
```

---

## Licenza

Distribuito sotto licenza **MIT**. Vedi [`LICENSE`](LICENSE) per i dettagli.
