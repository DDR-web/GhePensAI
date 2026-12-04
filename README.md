# GhePensAI Studio (`v0.3.0-beta`)

> **Suite AI 100% locale e open-source per musicisti e band:** trasforma qualsiasi file audio (studio, live o registrazione da sala prove) in un canzoniere interattivo con accordi sincronizzati sulla sillaba esatta — zero cloud, zero API key, massima privacy.

![Version](https://img.shields.io/badge/version-v0.3.0--beta-FFD300?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-emerald?style=flat-square)
![Local AI](https://img.shields.io/badge/100%25%20Local-ROCm%20%7C%20CUDA%20%7C%20MPS%20%7C%20CPU-blue?style=flat-square)

---

## Roadmap & Stato del Progetto

La versione **1.0** verrà rilasciata quando tutte e tre le aree principali della suite saranno attive e funzionanti:

| Fase | Modulo | Stato | Versione |
| :---: | :--- | :---: | :---: |
| **Fase 1** | **Canzoniere AI** (*Testo + Accordi sulla sillaba esatta + Export PDF/MD/ChordPro*) | **Attiva (Beta)** | `v0.3.0-beta` |
| **Fase 2** | **Sala Prove Mini-Mixer** (*6-stem BS-RoFormer, De-Reverb AI, macro-manopole zero-DAW, export -14 LUFS*) | In arrivo | `v0.6.0-beta` |
| **Fase 3** | **Spartiti & Tablature Nota-per-Nota** (*Chitarra, Basso, Piano, Batteria, Voce con player AlphaTab & `.gp5`/MusicXML*) | Pianificata | `v1.0.0` |

---

## Funzionalità Attive in `v0.3.0-beta` (Fase 1 — Canzoniere AI)

### Pipeline AI 100% Locale
- **Separazione Vocale SOTA (1 passaggio):** `Mel-Band RoFormer` (Tier *Studio*) / `Kim_Vocal_2.onnx` (Tier *Portable*) con fallback `HTDemucs`.
- **Riconoscimento Accordi Neurale (170 accordi):** Transformer bi-direzionale `BTC` (`puar-playground/btc-chord`) con decodifica Viterbi Beat-Synchronized, candidati **Top-3** neurali, bassi slash (`C/E`) e rilevamento beat/downbeat via `Beat This!`.
- **Trascrizione Cantato Multilingua & Forced Alignment:** `Qwen3-ASR-1.7B` (*Studio*) / `Qwen3-ASR-0.6B` (*Portable*) + `Qwen3-ForcedAligner-0.6B` con **auto-rilevamento reale della lingua** (italiano, inglese, spagnolo, francese, tedesco, giapponese, ecc.), chunking automatico sui silenzi (per brani lunghi e registrazioni da sala prove) e vocal RMS gate adattivo.
- **Analisi Strutturale:** rilevamento automatico di `Intro`, `Strofa`, `Ritornello`, `Assolo`, `Strumentale` e `Outro`.
- **Hardware Auto-Tier:** rileva automaticamente GPU AMD ROCm, NVIDIA CUDA, Apple Silicon MPS, Windows DirectML o CPU e seleziona il tier ottimale (`STUDIO` ≥ 12 GB VRAM vs `PORTABLE`).

### Interfaccia Web Locale (React + FastAPI)
- **Canzoniere interattivo in stile *Accordi e Spartiti*:** accordi posizionati sopra la sillaba esatta con font monospazio e tema Chiaro (Stampa) / Scuro (Palco).
- **Popover Accordi Interattivo:** clicca qualsiasi accordo per scegliere al volo tra i **Top-3 candidati IA**, digitarne uno personalizzato o spostarlo sulla sillaba adiacente (`◀` / `▶`).
- **Strumenti per Musicisti in Tempo Reale:**
  - Notazione `C D E` ⇄ `Do Re Mi`
  - Modalità accordi **Completi** (`7`, `maj7`, `sus4`, slash) ⇄ **Semplificati** (triadi)
  - **Traspositore** `-12 … +12` semitoni e **Capotasto Intelligente** (suggerimento tasto ottimale per accordi aperti)
  - **Diagrammi SVG** per Chitarra e Pianoforte al passaggio del mouse
  - **Player Audio Sincronizzato** con switch istantaneo `Mix` / `Voce` / `Base`, karaoke parola-per-parola e **Autoscroll** a velocità regolabile
- **Esportazione & Scalette:** export in **PDF**, **Markdown (`.md`)** e **ChordPro (`.cho`)** (con trasposizione e notazione correnti) + **Compilatore Scaletta PDF** multi-brano per concerti.

---

## Performance Reali (Testate su Hardware Locale)

Test eseguiti su **AMD Radeon RX 7800 XT (16 GB VRAM, ROCm)** + Ryzen 5 7600 (Tier `STUDIO`):
- **Brano studio italiano (3 min):** ~**61 secondi** (RTF `0.34x`)
- **Registrazione sala prove live (5 min):** ~**150 secondi** (RTF `0.50x`)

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
*(Su Windows è disponibile anche lo script `install.ps1`.)*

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
ghepensai studio          # Avvia l'app web locale su http://127.0.0.1:8765
ghepensai check           # Verifica dipendenze, GPU, Tier e cache modelli
ghepensai process song.mp3 # Genera il canzoniere direttamente da terminale
```

> Al primo utilizzo di un modello AI, GhePensAI scarica automaticamente i pesi nella cartella locale `cache/models/` (puoi anche gestirli dalla sezione **Gestione Modelli** nell'interfaccia). Una volta scaricati, tutto gira **100% offline**.

---

## Architettura

```text
GhePensAI/
├── ghepensai/
│   ├── hardware.py          # Rilevamento GPU multi-backend & Auto-Tier (STUDIO / PORTABLE)
│   ├── model_manager.py     # Registro & cache locale modelli AI
│   ├── separator/           # Mel-Band RoFormer / Kim_Vocal_2 / HTDemucs
│   ├── chord_detector/      # Neural BTC Transformer (170 accordi), Beat This!, teoria musicale
│   ├── transcriber/         # Qwen3-ASR + Qwen3-ForcedAligner (+ fallback faster-whisper)
│   ├── aggregator/          # Allineamento sillaba-accordo, struttura brano, PDF/MD/ChordPro
│   ├── server/              # Backend FastAPI locale, coda job sequenziale, HTTP 206 streaming
│   └── cli.py               # CLI Typer (studio, process, check, models, setlist)
├── frontend/                # Interfaccia React 19 + TypeScript + Tailwind v4 (dist pre-compilato)
├── tests/                   # Suite di test pytest (318 test)
├── run_studio.sh            # Launcher Linux / macOS
└── run_studio.ps1           # Launcher Windows
```

---

## Licenza

Distribuito sotto licenza **MIT**. Vedi [`LICENSE`](LICENSE) per i dettagli.
