<div align="center">

<img src="assets/logo.svg" width="112" height="112" alt="GhePensAI Studio Logo" />

# GhePensAI Studio

**Suite AI 100% locale e open-source per musicisti e band: ripulisci e mixa tracce da sala prove, genera canzonieri con accordi sincronizzati al testo e trascrivi il basso su pentagramma e tablatura.**

Un'applicazione studio costruita con **Python**, **FastAPI** e **React + TypeScript** per **Linux**, **Windows** e **macOS** — zero cloud, zero API key, piena accelerazione **AMD ROCm**, **NVIDIA CUDA**, **Apple Silicon MPS** e **CPU**.

[![Pre-Release](https://img.shields.io/github/v/release/DDR-web/GhePensAI?include_prereleases&color=FFD300&style=flat-square)](https://github.com/DDR-web/GhePensAI/releases)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-10B981?style=flat-square)](LICENSE)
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
| **Step 1** | **Sala Prove Mini-Mixer** (*6-stem BS-RoFormer, Noise Gate reale, 3 riverberi Stanza/Sala/Chiesa, anti-distorsione Basso, AI De-Reverb, annullamento job, export singolo strumento & -14 LUFS*) | **Attiva (Beta)** | `v0.6.6-beta` |
| **Step 2** | **Canzoniere AI** (*Whisper Large-v3-Turbo Vocal-Island VAD + Neural BTC 170+ Beat-Sync arpeggi/metal + Preset Milanese + Structure Engine v2 + Export PDF on-demand/MD/ChordPro & Setlist*) | **Attiva (Beta)** | `v0.3.0-beta` → `v0.6.6-beta` |
| **Step 3** | **Spartiti & Tablature Nota-per-Nota** (*Basso a 4 corde, player sincronizzato, TAB, MIDI, MusicXML e GP5*) | **Basso attivo (Beta)** | `v0.6.6-beta` → `v1.0.0` |

---

[Precisione del Canzoniere e del basso — confronto prima e dopo](docs/precisione-fasi-2-3.md)

## Step 1 — Mixer (`v0.6.6-beta`)

Il pan stereo conserva entrambi i lati della registrazione anche agli estremi. L’anteprima master mostra il volume integrato misurato dopo la limitazione e il picco dei campioni in dBFS. Il livello di −14 LUFS è un obiettivo. La protezione dei picchi a −0,5 dBFS e il limite di guadagno possono impedire di raggiungerlo. Per il silenzio o un frammento troppo breve il valore LUFS appare come un trattino.

Attiva **Stem singoli e ZIP senza effetti** per scaricare le tracce prima del De-Reverb, dei fader e degli effetti di canale. Scegli WAV per ottenere una copia identica degli stem WAV. La scelta non modifica il mix completo e il Minus-One.

## Step 3 — Basso (`v0.6.6-beta`)

In **3. Spartiti & Tab** è attivo il basso. Gli altri strumenti restano visibili e disabilitati.

- **Brano intero** separa il basso con BS-RoFormer SW (STUDIO) o HTDemucs 6s (PORTABLE). Auto suggerisce il profilo. Puoi scegliere STUDIO anche su un portatile. Su CPU la separazione può richiedere diversi minuti.
- **Basso isolato** usa la registrazione direttamente. Disattiva Beat This! per lavorare senza scaricare pesi.
- **Dal Mixer** riutilizza lo stem originale della sessione, prima del De-Reverb e degli effetti. Puoi anche scegliere **Trascrivi basso** direttamente nel Mixer.

Premi **Trascrivi basso** per avviare il job. Puoi annullarlo tra le fasi e le finestre di analisi. Un download o una separazione già in corso devono terminare prima dell'arresto. Seleziona una nota per ascoltarla nella traccia, modifica la velocità o scarica il MIDI. Le trascrizioni e una copia WAV del basso rimangono in `cache/projects/_scores/` finché non le elimini dalla cronologia. L'eliminazione non modifica gli stem del Mixer.

La trascrizione monofonica usa pYIN + DSP sulla CPU in entrambi i profili. Conserva i tempi dell'esecuzione e può contenere errori, soprattutto con distorsione o note sovrapposte. Il grafico mostra gli eventi rilevati.

**Tablatura interattiva** — Scegli Standard (E A D G), Drop D (D A D G) o Mi♭ (Eb Ab Db Gb). Seleziona un tasto per riascoltare la nota e usa le frecce per cambiare battuta. **Scarica TAB (.txt)** include accordatura, battute e valori ritmici quando disponibili.

**Ritmo** — Beat This! viene caricato su richiesta e condiviso con il Canzoniere. Il primo download richiede circa 78 MB. La griglia segue i battiti locali e stima una metrica prevalente di 3/4 o 4/4. Un basso isolato o sincopato può rendere ambiguo il primo movimento. Se il modello è disattivato o indisponibile, librosa prova a stimare i battiti in 4/4. In assenza di una griglia utilizzabile la TAB mostra la sequenza delle note.

La posizione e la larghezza delle celle seguono il ritmo quantizzato. Un quarto vale un battito, un ottavo mezzo battito e un sedicesimo un quarto di battito. Il punto aggiunge metà del valore. T indica una terzina, P una pausa e ~ la continuazione di una nota. L’audio e il MIDI mantengono il tempo dell’esecuzione.

**Ascolto sincronizzato** — Se disponibile, il mix viene salvato in `mix.wav`. Nel player puoi passare dal basso al brano intero mantenendo posizione e velocità. Per le trascrizioni senza mix usa **Apri brano intero** con la stessa versione della registrazione.

**Guitar Pro (.gp5)** esporta la TAB con la griglia ritmica e l’accordatura selezionata. Le note fuori estensione diventano pause annotate con il numero MIDI. L’esportazione usa la dipendenza separata [PyGuitarPro 0.11](https://pypi.org/project/PyGuitarPro/0.11/) (LGPL-3.0-only).

**Risultati precedenti** — Apri la trascrizione e premi **Ricalcola note e battute**. Viene creata una nuova copia dal WAV locale, senza separare di nuovo il brano. Il filtro riduce i brevi cambi di altezza privi di un nuovo attacco e le instabilità all’inizio della nota. Può perdere abbellimenti legati. Confronta il risultato con l’audio.

**Guida** — Nelle tre fasi e nei menu passa il mouse sulle icone ⓘ, raggiungile con Tab o toccale per leggere una spiegazione pratica e il dettaglio tecnico. Esc chiude la guida.

La diteggiatura suggerita considera un basso a quattro corde con 20 tasti e cerca di contenere i salti della mano. Lo zero indica una corda a vuoto, il punto interrogativo una nota fuori estensione. Cambiare accordatura lascia invariati audio e MIDI.

**Pentagramma e MuseScore** — Sopra la TAB trovi la stessa battuta in chiave di basso. Premi una nota o il tasto corrispondente per ascoltarla. **MusicXML · MuseScore** genera un file locale con un pentagramma, le durate quantizzate, le pause, le legature e le indicazioni di corda e tasto per le posizioni disponibili. La parte è scritta un’ottava sopra il suono reale del basso elettrico. MuseScore può scegliere una propria diteggiatura. Il file usa il BPM mediano, il player segue l’audio originale. Il pulsante compare quando è disponibile una griglia ritmica.

### Da terminale

Da uno **stem isolato di basso** o da una traccia DI puoi estrarre note monofoniche con pitch MIDI, inizio e fine in secondi, intensità relativa e confidenza. Il comando usa pYIN su CPU e non scarica modelli.

```bash
python -m ghepensai.notation "bass.wav" > bass.json
```

[Guida e benchmark AMT](docs/amt-basso-0.6.4.md) per MIDI diagnostico, CREPE e Basic Pitch opzionali. Il MIDI diagnostico è integrato dalla v0.6.5-beta.

## Funzionalità Attive (`v0.6.6-beta`)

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

> I pesi si scaricano alla prima operazione che li richiede o dal pannello **Modelli AI**. Il De-Reverb nel Mixer è facoltativo e inizialmente disattivato. Prima di lavorare senza rete verifica la disponibilità dei modelli per il profilo scelto. Oltre a `cache/models/` e `cache/whisper/` possono essere utilizzate le cache condivise di Torch Hub e Hugging Face.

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
├── tests/                   # Suite di test pytest (500 test con gli extra AMT)
├── run_studio.sh            # Launcher Linux / macOS
└── run_studio.ps1           # Launcher Windows
```

---

## Licenza

Copyright (c) 2026 GhePensAI Contributors

Dalla conversione, GhePensAI è distribuito sotto la **GNU Affero General Public License, versione 3 o successiva** (`AGPL-3.0-or-later`). Le release precedenti, fino a `v0.6.6-beta` compresa, restano distribuite sotto la licenza originaria MIT.

Chi modifica GhePensAI e lo offre come servizio di rete deve offrire in modo ben visibile a tutti gli utenti che vi interagiscono da remoto la possibilità di scaricare gratuitamente il sorgente corrispondente alla versione modificata (sezione 13 della [GNU AGPLv3](LICENSE)).

Per le licenze delle dipendenze consulta gli [avvisi di terze parti](THIRD_PARTY_NOTICES.md).
