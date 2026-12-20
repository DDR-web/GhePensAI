<div align="center">

<img src="assets/logo.svg" width="88" height="88" alt="Logo GhePensAI" />

# GhePensAI Studio

Da una registrazione delle prove ricavi una base per esercitarti, un canzoniere e la parte di basso.

[![Pre-Release](https://img.shields.io/github/v/release/DDR-web/GhePensAI?include_prereleases&label=Pre-Release&color=FFD300&style=flat-square)](https://github.com/DDR-web/GhePensAI/releases)
[![Licenza AGPL-3.0-or-later](https://img.shields.io/badge/licenza-AGPL--3.0--or--later-10B981?style=flat-square)](LICENSE)
[![Stack FastAPI e React 19](https://img.shields.io/badge/stack-FastAPI%20%2B%20React%2019-F97316?style=flat-square)](#architettura)
[![100% locale](https://img.shields.io/badge/100%25-locale-3B82F6?style=flat-square)](#avvio-rapido)

</div>

## Parte 1 — Cosa puoi fare

Apri una registrazione sul tuo computer e scegli da dove iniziare. Puoi usare i tre strumenti anche separatamente.

### 1. Sala Prove Mini-Mixer

Se la voce si perde dietro la batteria, alzala e riascolta il ritornello. Puoi regolare separatamente voce, chitarra, basso, batteria, tastiere e altri suoni, ridurre il rumore nelle pause e attenuare il riverbero della stanza.

Per esercitarti, togli il tuo strumento ed esporta la base. Puoi anche salvare il mix completo o le singole tracce.

![Le sei tracce di Borgo della Musica nel mixer, con i controlli del volume e degli effetti](assets/screenshot-fase1.png)

### 2. Canzoniere AI

Segui il testo mentre ascolti. Gli accordi compaiono sopra le parole e i diagrammi mostrano come suonarli alla chitarra o al piano. Fai clic su una parola per ripartire da lì, oppure salta direttamente al ritornello.

![Canzoniere di Borgo della Musica con la parola cantata evidenziata, gli accordi e il diagramma per chitarra](assets/screenshot-fase2.png)

Se la tonalità è scomoda per chi canta, sposta tutti gli accordi insieme. Puoi passare da Do Re Mi a C D E, correggere il testo e stampare in PDF un brano o l’intera scaletta.

![Durante l’ascolto cambiano la notazione degli accordi e la tonalità del canzoniere](assets/demo-fase2.gif)

### 3. Spartiti & Tab

**Basso in Beta** · **Batteria e Chitarra in arrivo**

Carica il brano intero o una traccia di basso isolata. Sul pentagramma leggi le note e il ritmo. Nella tablatura subito sotto trovi la corda e il tasto da suonare.

![Spartito di basso di Borgo della Musica con pentagramma e tablatura a quattro corde](assets/screenshot-fase3.png)

Fai clic su una nota per riascoltare il passaggio, avanza di una battuta o cambia accordatura. La tablatura si adatta a Standard, Drop D e Mi♭. Puoi rallentare la riproduzione per controllare i passaggi più veloci.

![Selezione di una nota sulla tablatura, passaggio a Drop D e navigazione fra battute](assets/demo-fase3.gif)

<!-- MP4 H.264 muti <10MB pronti in assets/demo-fase2.mp4 e assets/demo-fase3.mp4: trascinali nell'editor web di README.md su GitHub per sostituire le GIF con il player video nativo espandibile -->

> Le demo mostrano trascrizioni automatiche di *Borgo della Musica*. Prima di stampare, riascolta i passaggi in cui più strumenti si sovrappongono e verifica parole, accordi e note.

## Requisiti di sistema

Scegli **PORTABLE** se lavori senza scheda video dedicata. Con una GPU compatibile, **STUDIO** usa modelli di separazione più impegnativi.

| | 🟢 Minimi — Modalità PORTABLE | 🟡 Consigliati — Modalità STUDIO |
| --- | --- | --- |
| Sistema operativo testato | Zorin OS 18.2, Linux a 64 bit | Zorin OS 18.2, Linux a 64 bit |
| Processore di riferimento | AMD Ryzen 5 7600, 6 core e 12 thread | AMD Ryzen 5 7600, 6 core e 12 thread |
| Alternativa Intel (indicativa) | [Core i5-12400](https://www.intel.com/content/www/us/en/products/sku/134586/intel-core-i512400-processor-18m-cache-up-to-4-40-ghz/specifications.html) | [Core i5-13400](https://www.intel.com/content/www/us/en/products/sku/230495/intel-core-i513400-processor-20m-cache-up-to-4-60-ghz/specifications.html) |
| RAM di sistema | 16 GB | 32 GB |
| Scheda video | Nessuna GPU dedicata richiesta | AMD Radeon RX 7800 XT |
| Alternativa NVIDIA (indicativa) | Facoltativa, ad esempio [GeForce RTX 3050](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/) da 6 GB | [GeForce RTX 4060 Ti](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/) da 8 o 16 GB con CUDA |
| [Apple Silicon](https://support.apple.com/en-us/111837) (indicativo) | M2, GPU integrata, 16 GB di memoria unificata | M2 Pro, GPU integrata con MPS, 32 GB di memoria unificata |
| Memoria video dedicata (AMD/NVIDIA) | Nessuna VRAM dedicata richiesta | 8 GB VRAM (16 GB consigliati) |
| Spazio su SSD per i modelli principali | 1,85 GB | 3,43 GB |
| Sala Prove Mini-Mixer | Circa 2 min 45 s | Circa 1 min 12 s |
| Canzoniere AI | Circa 4 min | Circa 2 min 17 s |
| Basso da brano intero | Circa 3 min 42 s | Circa 1 min 20 s |
| **Tempo complessivo** | **10–11 min** | **4–5 min** |

> Le alternative Intel, NVIDIA e Apple sono esempi non testati. I tempi della tabella si riferiscono alla configurazione AMD. Su Apple Silicon CPU e GPU condividono la memoria. Con MPS disponibile, Auto seleziona STUDIO anche su M2. Puoi scegliere PORTABLE nelle impostazioni per ridurre il consumo di memoria.
>
> **Prova su *Borgo della Musica* (5 min 47 s).** I tempi complessivi includono due separazioni a 6 tracce indipendenti (Mixer e Basso da brano intero).
>
> **Riutilizzando la traccia di basso dal Mixer**, Mixer e Canzoniere insieme richiedono circa **3 min 30 s in STUDIO** e **6 min 45 s in PORTABLE**. Per ottenere anche lo spartito, la stima sale rispettivamente a **3 min 45 s** e **8 min 15 s**. Abbiamo sommato ai tempi dei primi due passi una prova separata di trascrizione sulla stessa traccia di basso salvata dal Mixer STUDIO (16 s su GPU e CPU, 92 s su sola CPU).
>
> I test PORTABLE sono stati eseguiti su CPU con 32 GB di RAM fisica, anche limitando il processo a 16 GiB senza swap. In STUDIO abbiamo usato una RX 7800 XT da 16 GB e ripetuto la prova limitando al 50% la memoria video gestita da PyTorch. Gli 8 GB sono quindi una simulazione sulla stessa scheda. Le configurazioni sono riferimenti pratici. Il processore minimo necessario resta da determinare.
>
> I tempi si riferiscono a Linux con modelli già scaricati. Su Windows e macOS le prestazioni possono variare. Oltre ai modelli, prevedi spazio per l’installazione, le tracce separate e i progetti salvati.

## Avvio rapido

Servono Git, **Python 3.10 o successivo** e **FFmpeg** disponibile nel `PATH`. L’interfaccia è già compilata. Node.js serve solo per lo sviluppo del frontend.

**1. Scarica il progetto.**

```bash
git clone https://github.com/DDR-web/GhePensAI.git
cd GhePensAI
```

**2. Crea e attiva l’ambiente virtuale** dalla radice del progetto.

Linux e macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**3. Installa e avvia Studio.** Nell’ambiente attivo installa prima `torch` e `torchaudio` in versioni compatibili con il tuo sistema seguendo il [selettore PyTorch](https://pytorch.org/get-started/locally/). Puoi usare anche la CPU.

```bash
python -m pip install -e .
ghepensai studio
```

Studio si apre nel browser, normalmente su [127.0.0.1:8420](http://127.0.0.1:8420). Per gli avvii successivi puoi usare [`./run_studio.sh`](run_studio.sh) su Linux e macOS oppure [`.\run_studio.ps1`](run_studio.ps1) su Windows. Entrambi usano la `.venv` del progetto.

Al primo utilizzo Studio scarica i modelli necessari. Per lavorare senza rete, preparali prima dal pannello **Modelli AI** e verifica la configurazione con `ghepensai check`.

## Parte 2 — Approfondimento tecnico

| Modulo | Stato in `v0.6.6-beta` | Esportazioni |
| --- | --- | --- |
| Sala Prove Mini-Mixer | Beta, separazione in sei tracce | Mix, Minus-One, tracce singole e ZIP |
| Canzoniere AI | Beta, testo e accordi sincronizzati | PDF, scaletta PDF, Markdown, ChordPro |
| Spartiti & Tab | Beta, basso monofonico a quattro corde | TAB testuale, MIDI, MusicXML, Guitar Pro 5.1 (`.gp5`) |

### Profili e accelerazione

La scelta automatica è definita in [hardware.py](ghepensai/hardware.py). Il profilo determina i modelli di separazione. Ogni fase seleziona il dispositivo di calcolo compatibile.

| Profilo | Scelta automatica | Mixer e spartiti | Canzoniere |
| --- | --- | --- | --- |
| `STUDIO` | ROCm o CUDA con almeno 7,5 GB di VRAM, oppure Apple Silicon con MPS | BS-RoFormer SW | Mel-Band RoFormer |
| `PORTABLE` | CPU, DirectML, ROCm o CUDA sotto la soglia | HTDemucs 6s | Kim_Vocal_2.onnx |

Puoi scegliere il profilo nell’interfaccia o impostare `GHEPENSAI_TIER=studio` oppure `GHEPENSAI_TIER=portable`. Su MPS la scelta automatica di STUDIO prescinde dalla soglia di VRAM.

### 1. Separazione e mix

Il separatore sfrutta la GPU quando il modello e il dispositivo lo consentono. Pedalboard applica gli effetti su CPU. Il De-Reverb è facoltativo. Il master punta a −14 LUFS con un tetto di −0,5 dBFS sui campioni. La protezione dei picchi può limitare il volume raggiungibile.

Per conservare i WAV originali del separatore, seleziona **Stem singoli e ZIP senza effetti**. L’opzione esclude anche il De-Reverb da queste esportazioni.

### 2. Testo, accordi e struttura

Studio separa voce e accompagnamento. Beat This! rileva pulsazioni e inizi di battuta, Neural BTC stima gli accordi e li allinea al ritmo. Il Canzoniere combina i tempi del cantato con gli accordi e organizza le sezioni del brano.

Whisper large-v3-turbo è il motore predefinito. Usa CUDA quando CTranslate2 e le librerie necessarie sono disponibili, altrimenti la CPU. Qwen3-ASR è opzionale. Qwen3-ASR e Beat This! possono usare ROCm, CUDA o MPS. BTC usa ROCm o CUDA, altrimenti la CPU.

### 3. Trascrizione del basso

Il motore analizza la traccia prima degli effetti con pYIN ed elaborazione del segnale su CPU. Per il ritmo usa il mix quando disponibile. Se Beat This! è disattivato o la griglia risulta inutilizzabile, riprova con librosa.

Il MIDI conserva i tempi eseguiti. Per pentagramma, MusicXML e GP5 le note vengono quantizzate in 3/4 o 4/4, con 12 unità per quarto. Senza una griglia affidabile resta disponibile la TAB sequenziale.

Per analizzare da terminale **una traccia di basso già isolata** e salvare note e MIDI, esegui nell’ambiente attivo:

```bash
python -m ghepensai.notation bass.wav --midi bass.mid > bass.json
```

La [guida ai benchmark del basso](docs/amt-basso-0.6.4.md) descrive anche i confronti opzionali con CREPE e Basic Pitch. Le [prove di precisione](docs/precisione-fasi-2-3.md) documentano allineamento, riattacchi e pause.

### Performance reali

Misure già raccolte su AMD Radeon RX 7800 XT (16 GB di VRAM, ROCm) e Ryzen 5 7600, profilo `STUDIO` con `overlap=4`. Il fattore RTF è il rapporto tra tempo di elaborazione e durata del brano.

| Registrazione | Durata | Elaborazione | RTF |
| --- | ---: | ---: | ---: |
| Brano italiano in studio | ~3:00 | ~61 s | 0,34× |
| Brano in studio, FLAC | ~5:30 | ~121 s | 0,37× |
| Sala prove dal vivo | ~5:00 | ~150 s | 0,50× |

### Architettura

```text
GhePensAI/
├── assets/                 Logo e demo
├── docs/                   Guide, misure e annotazioni
├── frontend/
│   ├── src/                React 19, TypeScript e Tailwind CSS
│   └── dist/               Interfaccia precompilata
├── ghepensai/
│   ├── aggregator/         Allineamento, struttura e canzonieri
│   ├── chord_detector/     Accordi, tempo e pulsazioni
│   ├── mixer/              Effetti e master
│   ├── notation/           Basso, ritmo, TAB ed esportatori
│   ├── separator/          Lettura audio e separazione delle tracce
│   ├── server/             FastAPI, progetti e coda di lavoro
│   ├── transcriber/        Trascrizione del cantato
│   ├── hardware.py         Profili e dispositivi
│   └── cli.py              Comandi da terminale
├── tests/                  Suite pytest
├── pyproject.toml          Dipendenze e configurazione
├── run_studio.sh           Avvio Linux e macOS
└── run_studio.ps1          Avvio Windows
```

I progetti locali risiedono in `cache/projects/`, gli spartiti in `cache/projects/_scores/`. Per lo sviluppo dell’interfaccia usa Node.js 20+ e, da `frontend/`, esegui `npm ci`, `npx tsc --noEmit` e `npm run build`.

**541 test pytest superati** nell’ambiente di sviluppo con gli extra di trascrizione disponibili. Altri dettagli nella [documentazione](docs/).

## Licenza

Copyright (c) 2026 GhePensAI Contributors

GhePensAI è distribuito sotto **GNU AGPLv3 or later** (`AGPL-3.0-or-later`), la GNU Affero General Public License versione 3 o successiva. Le release precedenti alla conversione, fino a **`v0.6.6-beta` compresa**, restano distribuite sotto la licenza originaria **MIT**.

Chi modifica il software e lo offre come servizio di rete o cloud deve offrire in modo ben visibile a tutti gli utenti che vi interagiscono da remoto la possibilità di scaricare gratuitamente il sorgente corrispondente alla versione modificata, come previsto dalla sezione 13 della [licenza integrale](LICENSE).

Le dipendenze conservano le proprie licenze. Gli [avvisi di terze parti](THIRD_PARTY_NOTICES.md) includono PyGuitarPro 0.11 (LGPL-3.0-only), spotify/pedalboard (GPLv3) e PyMuPDF (AGPLv3 o licenza commerciale Artifex).
