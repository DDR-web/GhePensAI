<div align="center">

<img src="desktop/studio.png" width="88" height="88" alt="Logo GhePensAI" />

# GhePensAI Studio

Trasforma una registrazione audio — ad esempio una prova registrata in sala con la band — in un **mixer** per creare basi, un **canzoniere** con testo e accordi sincronizzati e uno **spartito con tablatura** per il basso.

**Gira interamente sul tuo computer, senza inviare file su internet.**

[![Pre-Release](https://img.shields.io/github/v/release/DDR-web/GhePensAI?include_prereleases&label=Pre-Release&color=FFD300&style=flat-square)](https://github.com/DDR-web/GhePensAI/releases)
[![Licenza AGPL-3.0-or-later](https://img.shields.io/badge/licenza-AGPL--3.0--or--later-10B981?style=flat-square)](LICENSE)
[![Stack FastAPI e React 19](https://img.shields.io/badge/stack-FastAPI%20%2B%20React%2019-F97316?style=flat-square)](#architettura-del-progetto)
[![100% locale](https://img.shields.io/badge/100%25-locale-3B82F6?style=flat-square)](#come-installarlo-e-avviarlo)

**Scarica GhePensAI Studio [v0.8.03-beta](https://github.com/DDR-web/GhePensAI/releases/tag/v0.8.03-beta)**

[Zorin e Ubuntu · DEB](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-amd64.deb) · [Linux · AppImage](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-x86_64.AppImage) · [Windows · EXE](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-x64.exe) · [Mac Apple Silicon · ZIP](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-arm64.app.zip)

[Istruzioni per l’app](#app-desktop) · [Installazione manuale](#installazione-manuale)

</div>

---

## Cos'è GhePensAI Studio

GhePensAI Studio è un programma che gira **direttamente sul tuo computer**, senza cloud e senza abbonamenti: i tuoi file audio restano sempre in locale.

Parti da una qualsiasi registrazione (anche grezza, fatta in sala prove con il telefono o un registratore) e GhePensAI ti mette a disposizione **quattro moduli**, che puoi usare tutti insieme oppure **anche separatamente**:

1. **Taglia & Monta** — seleziona e riordina parti di una registrazione, cambia tonalità e prepara il brano per il Mixer o gli Spartiti.
2. **Sala Prove Mini-Mixer** — separa gli strumenti per alzare/abbassare i volumi e creare basi senza il tuo strumento (*Minus-One*).
3. **Canzoniere AI** — ricava testo e accordi sincronizzati alla musica, pronti da leggere, modificare e stampare.
4. **Spartiti & Tab (Basso)** — trascrive le note del basso su pentagramma e tablatura.

---

## Avvio ed esportazione

Studio si apre su **Taglia & Monta**. Puoi scegliere un altro modulo in **Impostazioni → All’avvio**.

**Al primo avvio dopo l’aggiornamento** usa il browser, il profilo e l’indirizzo locale abituali, porta inclusa. Studio importa le preferenze precedenti in `settings/preferences.json` nella cartella di GhePensAI. Da quel momento ogni browser o porta che apre la stessa installazione legge il file all’avvio. Le modifiche vengono salvate automaticamente. Il file comprende tema, impostazioni di analisi, modulo iniziale e aggancio ai battiti. Rimane escluso da Git. Per trasferire le preferenze in un’altra installazione, a programma chiuso copia anche questo file.

Ogni modulo ha un pulsante **Esporta**. Scegli contenuto, formato e nome del file. Nei browser compatibili puoi scegliere la cartella al salvataggio. Negli altri browser valgono le impostazioni dei download. Per l’audio puoi usare WAV, FLAC o MP3 a 128, 192, 256 o 320 kbps. La scelta vale anche per le tracce negli archivi ZIP.

## I quattro moduli

### 1. Taglia & Monta

La barra sotto la forma d’onda segue la posizione nell’intero brano a qualsiasi zoom. Mostra tempo trascorso e durata. Passa il puntatore sulla barra per leggere il tempo prima di spostarti. Trascina sulla forma d’onda per selezionare un tratto. **Ctrl+C** copia, **Ctrl+X** taglia e **Ctrl+V** inserisce al cursore. **Canc** o **Backspace** eliminano la selezione conservando gli appunti. **Ctrl+Z** annulla l’ultima modifica e **Ctrl+Maiusc+Z** la ripete. Gli appunti audio valgono per il montaggio aperto.

All’apertura del montaggio l’analisi parte automaticamente. Il pulsante **Battiti** indica i BPM e permette di nascondere le barre grigie. Ogni barra rappresenta un battito, senza distinguere il primo della battuta. Con **Aggancia ai battiti**, attivo di default, il cursore e gli estremi della selezione si allineano a una barra entro 10 pixel. Tieni premuto **Alt** per posizionarti liberamente. Ingrandisci con la rotella e verifica il taglio in loop. Le barre seguono i tagli nella sessione corrente. Se aggiungi audio l’analisi riparte. Fai clic sulla forma d’onda o sul righello e premi **Ascolta** per partire da quel punto.

### 2. Sala Prove Mini-Mixer

Carichi un brano in qualsiasi formato audio. GhePensAI separa le tracce degli strumenti in **6 piste distinte**:

- Voce
- Chitarra
- Basso
- Batteria
- Tastiere
- Altri suoni

Puoi regolare il volume di ogni traccia, **ridurre il rumore nelle pause** e **attenuare il riverbero della stanza**. Quando la base suona come vuoi, puoi silenziare il tuo strumento per esercitarti sopra ed esportare:

- la base **Minus-One** (senza lo strumento che hai tolto);
- il **mix completo**;
- le **singole tracce** in WAV, FLAC o MP3, anche in un archivio **ZIP**.

![Le sei tracce di Borgo della Musica nel mixer, con i controlli del volume e degli effetti](assets/screenshot-fase1.png)

### 3. Canzoniere AI

Carichi un brano in qualsiasi formato audio. GhePensAI isola la voce per **trascrivere le parole cantate con il loro istante esatto**. Contemporaneamente analizza il **ritmo** e gli **accordi** dell'accompagnamento, incrocia i dati e impagina strofe e ritornelli.

Mentre ascolti, il testo scorre sincronizzato e gli accordi compaiono sopra le parole con i **diagrammi per chitarra o pianoforte**. Puoi:

- fare clic su una parola per ripartire da lì o saltare al ritornello;
- cambiare tonalità spostando tutti gli accordi insieme;
- passare dalla notazione italiana (`Do Re Mi`) a quella inglese (`C D E`);
- correggere il testo a mano;
- esportare il brano in **PDF**, **Markdown** o **ChordPro**, oppure l’intera scaletta in **PDF**.

![Canzoniere di Borgo della Musica con la parola cantata evidenziata, gli accordi e il diagramma per chitarra](assets/screenshot-fase2.png)

![Durante l’ascolto cambiano la notazione degli accordi e la tonalità del canzoniere](assets/demo-fase2.gif)

### 4. Spartiti & Tab

**Basso in Beta** · *Batteria e Chitarra in arrivo*

Parti da una **traccia di basso già isolata** (senza effetti) oppure da un **brano intero**: nel secondo caso GhePensAI rimuove da solo gli altri strumenti e gli effetti.

Un algoritmo riconosce le singole note suonate e le allinea al tempo del brano. Sul **pentagramma** leggi note e ritmo; nella **tablatura** subito sotto vedi corda e tasto da suonare. Puoi:

- fare clic su una nota per riascoltare quel passaggio, rallentare la riproduzione e ripetere una sezione con **Loop A–B**;
- adattare la tablatura all'accordatura **Standard**, **Drop D** o **Mi♭**;
- esportare in **TAB testuale**, **MIDI**, **MusicXML** o **Guitar Pro 5.1 (`.gp5`)**.

#### Da uno spartito alla TAB

In **Spartiti & Tab → Spartito → TAB**, accanto a **Dal Mixer**, scegli un MusicXML, MXL, PDF o una foto JPG/PNG (massimo 32 MB, fino a 20 pagine per PDF). Serve una linea monofonica con metro costante in 2/4, 3/4 o 4/4.

1. Premi **Leggi spartito** e scegli la parte se ce ne sono più di una. Controlla BPM, accordatura e ottava. Per PDF e foto l'app propone il suono un'ottava sotto lo scritto.
2. Confronta le battute con l'originale, soprattutto diesis, bemolli e pause. Puoi inserire o eliminare note e correggere altezza, durata e legature. **Lega alla precedente** unisce due note consecutive della stessa altezza anche a cavallo di battuta. Fai clic sull'avviso per raggiungere la prima battuta da correggere.
3. Conferma il confronto e premi **Crea e salva TAB**. L'app salva la parte selezionata e genera un ascolto sintetico. Le bozze e la cronologia delle ultime 100 modifiche per parte restano disponibili solo durante la revisione.

La lettura ottica standard avviene sul PC con [Audiveris](https://github.com/Audiveris/audiveris/releases) e può perdere anche intere battute. Su Linux x86_64 con `dpkg-deb`, se manca, GhePensAI scarica Audiveris 5.11.0 al primo utilizzo. Sugli altri sistemi installalo prima e, se necessario, imposta `GHEPENSAI_AUDIVERIS` sul percorso dell'eseguibile prima di avviare l'app. MusicXML e MXL si aprono direttamente.

Per una linea di basso manoscritta in chiave di Fa, seleziona il metro e premi **Leggi manoscritto**. Il lettore sperimentale lavora senza scaricare modelli e si attiva anche se la lettura standard fallisce. Presuppone un rigo senza armatura e propone 100 BPM indicativi. Verifica le note acute, le durate e le legature. Le ripetizioni di sezione non vengono espanse.

Puoi anche scegliere **Trascrivi a mano**. Inserisci le note nella prima battuta accanto all’anteprima. **Duplica battuta** aggiunge in coda una copia della battuta selezionata. Controlla BPM, ripetizioni e alterazioni prima di salvare.

#### Correggere uno spartito salvato

Aprilo dalla libreria e premi **Correggi spartito**. Puoi cambiare note, pause, durate e legature. Nelle TAB senza griglia puoi modificare altezza, inizio e fine di ciascuna nota in secondi. **Salva copia corretta** conserva l’originale e crea una nuova voce in libreria con MIDI e TAB aggiornati.

Per gli spartiti importati viene rigenerato l’ascolto sintetico. Per le trascrizioni da audio resta la registrazione originale. Se modifichi solo le altezze il MIDI mantiene gli attacchi e le durate rilevati. Se modifichi il ritmo dello spartito, il MIDI segue la griglia delle battute.

![Spartito di basso di Borgo della Musica con pentagramma e tablatura a quattro corde](assets/screenshot-fase3.png)

![Selezione di una nota sulla tablatura, passaggio a Drop D e navigazione fra battute](assets/demo-fase3.gif)

<!-- MP4 H.264 muti <10MB pronti in assets/demo-fase2.mp4 e assets/demo-fase3.mp4: trascinali nell'editor web di README.md su GitHub per sostituire le GIF con il player video nativo espandibile -->

> **Nota sulle demo:** gli esempi mostrano trascrizioni automatiche di *Borgo della Musica*. Prima di stampare o salvare la versione definitiva, conviene riascoltare i punti in cui più strumenti si sovrappongono e controllare parole, accordi e note.

---

## Come funziona tutto GhePensAI

Invece di fare tutto con una sola "scatola nera", GhePensAI divide il lavoro in una **catena di passaggi specializzati**: ogni modello o algoritmo fa bene un solo compito e passa il risultato pulito al passaggio successivo.

```mermaid
flowchart TD
    A["File audio (brano intero o prova)"] --> B["1. Separazione degli strumenti"]
    B --> C["6 tracce separate\n(voce, basso, batteria, chitarra, tastiere, altri)"]
    B --> D["2 tracce pulite\n(voce + accompagnamento)"]

    C --> M["Sala Prove Mini-Mixer\n(volumi, pulizia rumore, De-Reverb)\n→ WAV / Minus-One / ZIP"]
    C --> P["pYIN su traccia di basso\n(rileva le note)"]

    D --> W["Whisper / Qwen3-ASR\n(trascrive il testo con i tempi)"]
    D --> BT["Beat This!\n(trova il battito e le battute)"]
    D --> BTC["Neural BTC\n(riconosce gli accordi)"]

    BT --> BTC
    BT --> P
    W --> CZ["Canzoniere AI\n(incrocia testo, ritmo e accordi)\n→ PDF / Markdown / ChordPro"]
    BTC --> CZ
    P --> SP["Spartiti & Tab\n(pentagramma e tablatura)\n→ TAB / MIDI / MusicXML / .gp5"]
```

In pratica, ecco cosa succede sotto il cofano:

1. **Si pulisce il suono.** Un brano completo è troppo "affollato" per trascrivere bene parole, accordi o note. Per questo GhePensAI prima separa gli strumenti: ottiene **6 tracce** per il Mixer e il basso, oppure **2 tracce** (voce e base strumentale) per il Canzoniere.
2. **Si ascolta ogni elemento da solo.**
   - La **voce isolata** va a un modello che riconosce il cantato e annota quando inizia e finisce ogni parola.
   - L'**accompagnamento** va a due reti neurali: una trova il tempo (*Beat This!*) e l'altra riconosce gli accordi (*Neural BTC*) appoggiandoli alla griglia del ritmo.
   - Il **basso isolato** (prima degli effetti) viene analizzato da un algoritmo matematico (*pYIN*) che misura l'altezza esatta di ogni nota.
3. **Si rimette tutto insieme.** Il programma combina i risultati per creare schermate interattive pronte da ascoltare, modificare ed esportare.
4. **Si adatta al tuo computer.** All'avvio GhePensAI controlla quanta potenza hai (`hardware.py`) e sceglie da solo il profilo migliore tra **STUDIO** e **PORTABLE**, così funziona sia con una buona scheda video sia su un PC normale.

---

## I modelli AI e gli algoritmi: cosa fanno

Ogni fase di GhePensAI ha un profilo **STUDIO** (più preciso, pensato per chi ha una scheda video dedicata o un Mac Apple Silicon) e un profilo **PORTABLE** (più leggero, pensato per funzionare anche solo con il processore).

### Separazione degli strumenti (Mixer e Spartiti)

| Modello | Profilo | Cosa fa in parole semplici |
| --- | --- | --- |
| **BS-RoFormer SW** | `STUDIO` | È il modello principale ad alta precisione usato per dividere la registrazione nelle **6 tracce** del Mixer e per isolare il basso prima di trascriverne lo spartito. |
| **HTDemucs 6s** | `PORTABLE` | È l'alternativa più leggera per dividere il brano in **6 tracce** quando non c'è una scheda video potente a disposizione. |
| **Mel-Band RoFormer De-Reverb** | `STUDIO` *(opzionale)* | Riduce il riverbero della stanza sulle tracce del Mixer. Utile soprattutto per le registrazioni dal vivo o in sala prove. |

### Separazione voce / accompagnamento (Canzoniere)

| Modello | Profilo | Cosa fa in parole semplici |
| --- | --- | --- |
| **Mel-Band RoFormer** | `STUDIO` | Modello specializzato nel separare in modo molto pulito la **voce** dall'**accompagnamento musicale** per preparare i dati del Canzoniere. |
| **Kim_Vocal_2.onnx** | `PORTABLE` | Modello leggero in formato ONNX usato senza scheda video dedicata per estrarre la voce e l'accompagnamento destinati al Canzoniere. |

### Trascrizione del testo cantato

| Modello | Scelta | Cosa fa in parole semplici |
| --- | --- | --- |
| **Whisper large-v3-turbo** | Predefinito | Riconosce le parole cantate sulla traccia vocale e registra **quando inizia e finisce** ogni parola. Usa accelerazione GPU su **NVIDIA (CUDA)**, **AMD (ROCm)** e **Apple Silicon (MLX)** quando disponibile, altrimenti gira sulla **CPU**. |
| **Qwen3-ASR** | Opzionale | Motore alternativo multilingua per la trascrizione del cantato (`1.7B` in STUDIO, `0.6B` in PORTABLE e su CUDA sotto 6 GiB). Può sfruttare schede video **AMD (ROCm)**, **NVIDIA (CUDA)** o chip **Apple (MPS)**. Con il modulo opzionale **Qwen3-ForcedAligner 0.6B** affina ulteriormente il momento esatto di ogni parola. |

> Per attivare Qwen3-ASR apri **Impostazioni → Impostazioni avanzate → Trascrizione**. Disattivando l'opzione torni a Whisper. I dettagli sull'accelerazione GPU di Whisper sono in [docs/whisper-gpu.md](docs/whisper-gpu.md).

### Ritmo e accordi

| Modello | Profilo | Cosa fa in parole semplici |
| --- | --- | --- |
| **Beat This!** | `STUDIO` e `PORTABLE` | Rete neurale che ascolta il brano e individua le **pulsazioni (il battito)** e l'**inizio di ogni battuta musicale**. Funziona su ROCm, CUDA o MPS (oppure CPU). |
| **Neural BTC** *(BTC)* | `STUDIO` e `PORTABLE` | Rete neurale (Transformer a 170 accordi) che analizza l'accompagnamento strumentale per riconoscere gli **accordi** (es. *Do*, *Sol*, *La minore*) e li allinea alla griglia ritmica trovata da Beat This!. |

### Trascrizione del basso

La TAB supporta bassi a quattro corde fino al **24° tasto**. Studio propone Standard (Mi1–Sol4), Drop D (Re1–Sol4) o Mi♭ (Mi♭1–Sol♭4) in base alle note rilevate. Se il brano non scende sotto Mi1, propone Standard. Puoi cambiare accordatura prima di esportare.

| Strumento | Tipo | Cosa fa in parole semplici |
| --- | --- | --- |
| **pYIN** | Algoritmo DSP | **Non è una rete neurale pesante**, ma un algoritmo matematico di elaborazione del segnale che gira direttamente sul **processore (CPU)** per rilevare l'altezza esatta delle note nella traccia di basso isolata. |
| **librosa** | Libreria di supporto | Se Beat This! viene disattivato o non riesce a costruire una griglia ritmica affidabile per il basso, GhePensAI usa librosa come **riserva** per ricavare il tempo. |

---

## Quale profilo scegliere e requisiti di sistema

Se non sai cosa scegliere, lascia la modalità **Auto**: GhePensAI seleziona **STUDIO** se trova una GPU AMD ROCm o NVIDIA CUDA con almeno **7,5 GiB di VRAM** oppure un Mac **Apple Silicon (MPS)**. Altrimenti usa **PORTABLE**. Puoi cambiare profilo anche manualmente nelle impostazioni oppure con la variabile d'ambiente `GHEPENSAI_TIER=studio` / `GHEPENSAI_TIER=portable`.

### Requisiti minimi per STUDIO

Su **RTX 3050 Laptop da 4 GB** seleziona **STUDIO** manualmente. Nella prova su Zorin con Ryzen 7 5700U e 16 GB di RAM il Canzoniere ha impiegato circa **250 secondi (4 min 10 s)**. I tre RoFormer hanno funzionato uno alla volta con 3,68 GiB utilizzabili, precisione mista e batch da 1. Il tempo del Canzoniere comprende anche le fasi successive alla separazione.

| Componente | Minimo o riferimento indicativo |
| --- | --- |
| RAM | 16 GB |
| CPU portatile | Ryzen 7 5700U (8 core, 16 thread) oppure Core i5-1240P, i5-12500H o i7-1165G7 |
| CPU desktop | Ryzen 5 5600/5600X, Ryzen 7 3700X/5700X, Core i5-12400/12400F, i5-11400 o i7-10700 |
| NVIDIA CUDA | 4 GB, verificati sulla RTX 3050 Laptop. Su desktop GTX 1650/1650 SUPER da 4 GB indicative, RTX 3050 da 6 o 8 GB oppure RTX 3060 da 12 GB. Consigliati almeno 8 GB per Qwen3-ASR 1.7B e altre app aperte. |
| AMD ROCm | 8 GB su scheda supportata. Su Linux RX 7600 o RX 7800 XT. Il setup esclude RX 6600 e RX 6500 XT. Su Windows verifica i [modelli supportati](docs/windows-gpu.md). |
| Apple | Apple Silicon con MPS e memoria unificata |

Con Intel Arc o grafica integrata Intel i RoFormer usano la CPU. Studio non include XPU su Linux e DirectML su Windows non accelera questi modelli. Le alternative hardware sono indicative, salvo le configurazioni indicate come provate.

### Configurazioni di riferimento e tempi su desktop

| | 🟢 Minimi — Modalità PORTABLE | 🟡 Consigliati — Modalità STUDIO |
| --- | --- | --- |
| Sistema operativo testato | Zorin OS 18.2 x64 e Windows 11 x64 | Zorin OS 18.2 x64 e Windows 11 x64 |
| Processore di riferimento | AMD Ryzen 5 7600, 6 core e 12 thread | AMD Ryzen 5 7600, 6 core e 12 thread |
| Alternativa Intel (indicativa) | [Core i5-12400](https://www.intel.com/content/www/us/en/products/sku/134586/intel-core-i512400-processor-18m-cache-up-to-4-40-ghz/specifications.html) | [Core i5-13400](https://www.intel.com/content/www/us/en/products/sku/230495/intel-core-i513400-processor-20m-cache-up-to-4-60-ghz/specifications.html) |
| RAM di sistema | 16 GB | 16 GB (32 GB consigliati) |
| Scheda video | Nessuna GPU dedicata richiesta | AMD Radeon RX 7800 XT |
| Alternativa NVIDIA (indicativa) | Facoltativa, es. [GeForce RTX 3050](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3050/) da 6 GB | [GeForce RTX 4060 Ti](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/) da 8 o 16 GB con CUDA |
| [Apple Silicon](https://support.apple.com/en-us/111837) (indicativo) | M2, GPU integrata, 16 GB di memoria unificata | M2 Pro, GPU integrata con MPS, 32 GB di memoria unificata |
| Memoria video dedicata (AMD/NVIDIA) | Nessuna VRAM dedicata richiesta | CUDA 4 GB (8 GB consigliati), ROCm 8 GB |
| Solo modelli principali con Whisper (circa) | 1,85 GB | 3,43 GB |
| Sala Prove Mini-Mixer | Circa 2 min 45 s | Circa 1 min 12 s |
| Canzoniere AI | Circa 4 min | Circa 2 min 17 s |
| Basso da brano intero | Circa 3 min 42 s | Circa 1 min 20 s |
| **Tempo complessivo** | **10–11 min** | **4–5 min** |

**Spazio su disco.** Nelle prove con STUDIO su un portatile Zorin e su un desktop Windows, l’installazione con i modelli in uso occupava circa **10–15 GB**. Su Zorin con AMD ROCm 7.2 abbiamo misurato **17,55 GB** prima dei modelli, per un totale stimato di **circa 21 GB** con i modelli principali di STUDIO. Il solo download iniziale su ROCm era di 7,27 GB.

L’ingombro dipende soprattutto dalle librerie della GPU e dai modelli scaricati. Se cambi profilo, le librerie già installate restano sul disco. Durante l’installazione prevedi spazio aggiuntivo per i file temporanei e la cache di pip. Anche i modelli opzionali, i progetti e le tracce separate occupano spazio extra.

> **Qualità di PORTABLE.** Senza GPU dedicata puoi usare HTDemucs 6s e Kim_Vocal_2.onnx. Rispetto a BS-RoFormer SW e Mel-Band RoFormer di STUDIO, nelle tracce isolate restano più suoni degli altri strumenti. Questi rientri si sentono nelle basi Minus-One e possono ridurre la precisione di testo e accordi nel Canzoniere e soprattutto delle note di basso in Spartiti & Tab. Se la GPU ha memoria sufficiente, scegli **STUDIO**.

> Le alternative Intel, NVIDIA e Apple della tabella desktop sono indicative. I tempi si riferiscono a una prova su Linux con configurazione AMD sul brano *Borgo della Musica* (5 min 47 s), con modelli già scaricati.
>
> **Riutilizzando la traccia di basso già creata dal Mixer**, i tempi scendono: Mixer + Canzoniere richiedono circa **3 min 30 s in STUDIO** e **6 min 45 s in PORTABLE**; aggiungendo anche lo spartito del basso si arriva a circa **3 min 45 s** (STUDIO) e **8 min 15 s** (PORTABLE).
>
> Su Apple Silicon CPU e GPU condividono la memoria: Auto seleziona STUDIO se MPS è disponibile, ma puoi passare a PORTABLE nelle impostazioni se vuoi consumare meno memoria. Oltre ai modelli, prevedi spazio su disco per l'installazione, le tracce audio separate e i progetti salvati.

---

## Come installarlo e avviarlo

### App desktop

Scegli un solo pacchetto. Per l’app desktop puoi saltare tutti i comandi dell’installazione manuale. Questa prerelease è sperimentale. I pacchetti sono privi di firma digitale e il sistema potrebbe bloccarne l’apertura.

| Download diretto | Come aprire Studio |
| --- | --- |
| [Zorin e Ubuntu · DEB](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-amd64.deb) | Su Zorin o Ubuntu x86-64 apri il file, scegli **Installa** e cerca **GhePensAI Studio** nel menu delle applicazioni. |
| [Linux · AppImage](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-x86_64.AppImage) | Su Linux x86-64 con FUSE consenti l’esecuzione in **Proprietà → Permessi**, poi apri il file. |
| [Windows · EXE](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-x64.exe) | Su Windows x64 conserva il file e aprilo con un doppio clic a ogni avvio. |
| [Mac Apple Silicon · ZIP](https://github.com/DDR-web/GhePensAI/releases/download/v0.8.03-beta/GhePensAI-0.8.3b0-arm64.app.zip) | Estrai lo ZIP, trascina **GhePensAI.app** in **Applicazioni** e aprila. |

**Su Zorin con NVIDIA** usa il DEB e verifica che il driver proprietario sia attivo prima del primo avvio. L’app sceglie le librerie CUDA in base al driver. Con una RTX 3050 da 4 GB il profilo Auto dovrebbe indicare **PORTABLE**. Controlla che la GPU sia riconosciuta anche in questo profilo. Se compare CPU, consulta la [guida Linux](docs/linux-gpu.md) e il file `installazione.log`.

Studio si apre in una finestra dedicata con il simbolo dell’onda audio gialla e nera. Python e l’interfaccia sono inclusi. Al primo avvio resta connesso a Internet mentre l’app scarica FFmpeg, il motore grafico Qt WebEngine e le librerie AI. Tieni a disposizione [spazio sufficiente](#quale-profilo-scegliere-e-requisiti-di-sistema) anche per i modelli, che si scaricano al primo utilizzo. Se il motore grafico non parte, Studio prova ad aprirsi nel browser. Per riaprirlo usa sempre la stessa app.

L’app crea una nuova libreria separata dalle installazioni manuali. I risultati, le preferenze e i file `installazione.log` e `studio.log` restano in `~/.local/share/GhePensAI` su Linux (o nella directory dati XDG), `%LOCALAPPDATA%\GhePensAI` su Windows e `~/Library/Application Support/GhePensAI` su Mac. Rimuovere il pacchetto lascia questi dati sul disco.

### Installazione manuale

Scegli il tuo sistema e segui solo la sua sezione. **INSTALLA** prepara il programma una volta sola. **AVVIA** lo apre ogni volta che vuoi usarlo. L’interfaccia è già pronta. Su Windows e Linux il programma di installazione sceglie le librerie per la scheda video e verifica se funzionano.

Prima di iniziare, aggiorna il driver della scheda video, collegati a Internet e controlla lo [spazio libero](#quale-profilo-scegliere-e-requisiti-di-sistema). Il download può occupare diversi GB. I comandi creano la cartella `GhePensAI` nella tua cartella personale. Se hai già Studio, vai agli [aggiornamenti](#aggiornamenti-e-pulizia-del-disco).

### Windows 10 e 11 x64

1. Apri **Start**, scrivi **Prompt dei comandi** e aprilo. Esegui una riga alla volta e attendi che ogni installazione finisca.

```bat
winget install --id Python.Python.3.12 -e
winget install --id Git.Git -e
winget install --id Gyan.FFmpeg -e
```

2. **Chiudi e riapri il Prompt** per rendere disponibili i nuovi programmi. Esegui queste righe nell’ordine indicato. Se una riga dà errore, fermati e consulta [Se qualcosa non funziona](#se-qualcosa-non-funziona).

```bat
cd /d "%USERPROFILE%"
curl.exe -fL https://raw.githubusercontent.com/DDR-web/GhePensAI/main/SCARICA.py -o SCARICA.py
py -3.12 SCARICA.py
cd GhePensAI
INSTALLA.bat
```

3. Quando leggi **Installazione completata**, premi un tasto. Apri Esplora file, scrivi `%USERPROFILE%\GhePensAI` nella barra degli indirizzi e premi Invio. Fai doppio clic su **AVVIA.bat**. Per averlo sul desktop, crea un collegamento e lascia il file originale nella cartella.

### Zorin OS e Ubuntu x86-64

Apri il **Terminale** con **Ctrl+Alt+T**. Copia il primo blocco e inserisci la password se richiesta. Mentre la scrivi il terminale può restare vuoto.

```bash
sudo apt update && sudo apt install -y curl git python3 python3-venv python3-dev build-essential ffmpeg
```

Se hai una GeForce, esegui `nvidia-smi`. Se la scheda non compare, scegli il driver NVIDIA in **Driver aggiuntivi**, riavvia e riprova. Per AMD consulta la [guida Linux](docs/linux-gpu.md).

Ora scarica, installa e avvia Studio con il tuo utente normale.

```bash
cd "$HOME" &&
curl -fL https://raw.githubusercontent.com/DDR-web/GhePensAI/main/SCARICA.py -o SCARICA.py &&
python3 SCARICA.py &&
cd GhePensAI &&
bash INSTALLA.sh && bash AVVIA.sh
```

### macOS

Apri **Terminale** da Applicazioni → Utility. Se manca il comando `brew`, installa prima [Homebrew](https://brew.sh/) e segui le istruzioni finali per attivarlo. Poi esegui il blocco seguente. Su Apple Silicon il programma include Whisper per MLX.

```bash
brew install git python@3.12 ffmpeg &&
cd "$HOME" &&
curl -fL https://raw.githubusercontent.com/DDR-web/GhePensAI/main/SCARICA.py -o SCARICA.py &&
python3.12 SCARICA.py &&
cd GhePensAI &&
bash INSTALLA.sh && bash AVVIA.sh
```

### Come riaprire Studio

Per l’app desktop segui la [tabella dei pacchetti](#app-desktop). Le istruzioni qui sotto valgono solo per l’installazione manuale.

| Sistema | Ogni volta che vuoi usare Studio |
| --- | --- |
| Windows | Doppio clic su **AVVIA.bat** nella cartella GhePensAI |
| Linux e macOS | Apri il Terminale ed esegui `bash "$HOME/GhePensAI/AVVIA.sh"` |

**Lascia aperto il terminale** mentre lavori. Studio apre una finestra o una scheda del browser. Se non appare, copia nel browser l’indirizzo indicato accanto a **Studio URL**, di solito [http://127.0.0.1:8420](http://127.0.0.1:8420). Per arrestare il programma, salva il lavoro e premi **Ctrl+C** nel terminale.

### Primo brano e scelta della scheda video

1. Apri **Canzoniere AI** per testo e accordi, **Sala Prove Mini-Mixer** per separare gli strumenti oppure **Spartiti & Tab** per il basso. Scegli un file audio breve per la prima prova.
2. Avvia l’analisi e attendi il download dei modelli richiesti. Le volte successive Studio riusa i modelli salvati. Per prepararli prima di lavorare senza Internet, apri **Modelli AI**.
3. Per iniziare lascia **Automatico**. Con una **RTX 3050 da 4 GB** è normale leggere **CUDA** e **PORTABLE** insieme. Per usare i modelli STUDIO, apri **Impostazioni**, attiva **Impostazioni avanzate** e scegli le voci qui sotto. La scelta vale dalla prossima analisi.

| Menu | Modello STUDIO |
| --- | --- |
| Mixer · 6 tracce | BS-RoFormer SW |
| Canzoniere · voce | Mel-Band RoFormer |
| Spartiti · basso | BS-RoFormer SW |
| Trascrizione | Lascia Whisper large-v3-turbo per la prima prova |

### Se qualcosa non funziona

- **Il download si ferma su “Installing collected packages”.** L’installazione di PyTorch può richiedere diversi minuti. Attendi il messaggio finale. Se il programma segnala un errore, controlla spazio e connessione e rilancia **INSTALLA** dalla cartella GhePensAI.
- **Windows non trova un comando.** Riapri il Prompt e prova `py -3.12 -V`, `git --version` e `ffmpeg -version`. Se manca `winget`, puoi installare [Python 3.12 x64](https://www.python.org/downloads/windows/) con il launcher `py`, [Git](https://git-scm.com/download/win) e [FFmpeg](https://ffmpeg.org/download.html) aggiungendo la cartella `bin` di FFmpeg al PATH.
- **La cartella esiste già.** Se il download è riuscito, apri la cartella e riparti da **INSTALLA**. Se hai già installato il programma, usa **AVVIA**. Conserva la cartella con i tuoi progetti.
- **Vedi CPU anche con una GPU dedicata.** Dalla cartella GhePensAI esegui `bash INSTALLA.sh --diagnosi` su Linux o `INSTALLA.bat --diagnosi` nel Prompt di Windows. Controlla i [driver Linux](docs/linux-gpu.md) o i [driver Windows](docs/windows-gpu.md), poi ripeti l’installazione. Se preferisci usare la CPU, sostituisci `--diagnosi` con `--cpu`.
- **Whisper usa la CPU su una vecchia installazione CUDA 13.** Segui la [guida Whisper](docs/whisper-gpu.md). L’installazione guidata Linux per NVIDIA configura già CUDA 12 e verifica cuBLAS.

Se hai già scaricato il progetto con Git, puoi usare direttamente **INSTALLA** e **AVVIA** nella cartella del progetto. [SCARICA.py](https://github.com/DDR-web/GhePensAI/blob/main/SCARICA.py) usa Git per scaricare solo i file necessari al tuo sistema, inclusa l’interfaccia compilata.

### Aggiornamenti e pulizia del disco

Con **Aggiorna Studio** il server si riavvia sulla stessa porta. Tieni aperto il terminale. La pagina si ricarica quando la nuova versione è pronta. Se la finestra non torna, Studio prova a riaprirla automaticamente.

In **Strumenti → Cache e progetti** puoi cercare un brano, filtrare per categoria e vedere dimensioni e data di ultima modifica. Le voci più vecchie compaiono per prime in ciascuna categoria. Scegli cosa rimuovere e premi **Rivedi selezione**. Controlla i progetti coinvolti e conferma solo dopo aver salvato le modifiche aperte.

- **Temporanei** comprende conversioni audio rigenerabili senza collegamenti ai progetti salvati.
- **Tracce** permette di rimuovere singoli strumenti. Se elimini il basso, per riutilizzarlo dal Mixer dovrai separare di nuovo il brano originale.
- Eliminare un **progetto** rimuove le modifiche salvate e le sue copie private. Le tracce separate si selezionano a parte. Modelli AI, esportazioni e originali esterni restano sul disco.

### Installazione manuale e sviluppo

**1. Scarica il progetto.**

```bash
git clone --depth 1 --single-branch https://github.com/DDR-web/GhePensAI.git
cd GhePensAI
```

**2. Crea e attiva l'ambiente virtuale** dalla cartella principale del progetto.

> Su **Windows**, anche dopo un clone, usa `INSTALLA.bat` e poi `AVVIA.bat` per configurare AMD ROCm, NVIDIA CUDA o DirectML. In questo caso salta i passaggi 2 e 3. Prosegui qui solo se vuoi gestire PyTorch manualmente.

Linux e macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Windows Prompt dei comandi (`cmd.exe`):

```bat
py -3.12 -m venv .venv
.\.venv\Scripts\activate.bat
```

Verifica con `python -c "import sys; print(sys.executable)"` che il percorso contenga `.venv` prima di installare i pacchetti.

**3. Installa PyTorch e avvia GhePensAI Studio.** Installa prima `torch` e `torchaudio` compatibili con il tuo computer seguendo il [selettore ufficiale PyTorch](https://pytorch.org/get-started/locally/) (puoi scegliere anche la versione solo CPU).

```bash
python -m pip install -e .
ghepensai studio
```

Studio si apre nel browser, di norma su [127.0.0.1:8420](http://127.0.0.1:8420).

Per gli avvii successivi puoi usare:
- [`./run_studio.sh`](run_studio.sh) su Linux e macOS
- [`.\run_studio.ps1`](run_studio.ps1) su Windows

Al primo utilizzo GhePensAI scarica automaticamente i modelli che gli servono. Se vuoi lavorare **senza connessione internet**, scaricali prima dal pannello **Modelli AI** nell'app e controlla che sia tutto pronto con:

```bash
ghepensai check
```

---

## Approfondimento tecnico

### Riepilogo moduli ed esportazioni (`v0.8.03-beta`)

| Modulo | Stato | Esportazioni |
| --- | --- | --- |
| Taglia & Monta | Beta, montaggio locale | Brano, selezione o ZIP in WAV, FLAC o MP3 |
| Sala Prove Mini-Mixer | Beta, separazione in 6 tracce | Mix, Minus-One, tracce singole e ZIP in WAV, FLAC o MP3 |
| Canzoniere AI | Beta, testo e accordi sincronizzati | PDF, scaletta PDF, Markdown, ChordPro |
| Spartiti & Tab | Beta, basso monofonico a 4 corde | TAB testuale, MIDI, MusicXML, Guitar Pro 5.1 (`.gp5`) |

### Dettagli utili per chi vuole spingersi oltre

- **Effetti e master nel Mixer:** `pedalboard` applica gli effetti su CPU. Il De-Reverb è facoltativo. Il volume master punta a −14 LUFS con un tetto di −0,5 dBFS sui campioni. Per esportare i WAV grezzi appena usciti dal separatore, spunta **Tracce originali senza effetti**.
- **Quantizzazione del basso:** il file MIDI conserva i tempi esatti suonati. Per pentagramma, MusicXML e `.gp5` le note vengono quantizzate in `3/4` o `4/4` (12 unità per quarto). Se la griglia ritmica non è abbastanza affidabile resta disponibile la TAB sequenziale.
- **Analisi del basso da terminale:** su una traccia di basso già isolata puoi lanciare:

  ```bash
  python -m ghepensai.notation bass.wav --midi bass.mid > bass.json
  ```

- **Benchmark e misure:** consulta [docs/amt-basso-0.6.4.md](docs/amt-basso-0.6.4.md) (confronti opzionali con CREPE e Basic Pitch), [docs/precisione-fasi-2-3.md](docs/precisione-fasi-2-3.md) (allineamento, riattacchi e pause) e [docs/whisper-gpu.md](docs/whisper-gpu.md) (Whisper su ROCm e Apple Silicon).

### Performance reali misurate

Misure su AMD Radeon RX 7800 XT (16 GB VRAM, ROCm) e Ryzen 5 7600, profilo `STUDIO` con `overlap=4`. L'RTF indica il rapporto tra tempo di elaborazione e durata del brano (più è basso, più è veloce):

| Registrazione | Durata | Elaborazione | RTF |
| --- | ---: | ---: | ---: |
| Brano italiano in studio | ~3:00 | ~61 s | 0,34× |
| Brano in studio, FLAC | ~5:30 | ~121 s | 0,37× |
| Sala prove dal vivo | ~5:00 | ~150 s | 0,50× |

#### Windows 11 x64 · STUDIO

Test su Windows 11 build 26300, ROCm 10.2.0, Adrenalin 32.0.32031.5009, Python 3.12.10, Ryzen 5 7600 (6 core, 12 thread), 32 GB di RAM e Radeon RX 7800 XT da 16 GB. Brano *Can't Stop* dei Red Hot Chili Peppers (MP3, 278,5 s). Modelli già scaricati e tracce ricalcolate da zero, salvo le righe che indicano il riuso del basso. Anche PORTABLE è stato verificato su questo desktop.

| Modulo / Fase | Modello / Motore | Tempo misurato | RTF |
| --- | --- | ---: | ---: |
| Caricamento audio | FFmpeg / soundfile | **0,55 s** | — |
| **1. Sala Prove Mini-Mixer (6 tracce)** | `BS-RoFormer SW` (`overlap=4`, `batch_size=4`) | **56,5 s** | `0,20×` |
| **2. Canzoniere AI — Totale** | Pipeline completa 5 fasi | **1 min 33 s** (`92,7 s`) | `0,33×` |
| &nbsp;&nbsp;↳ 2.1 Separazione 2-stem | `Mel-Band RoFormer` | `69,0 s` | `0,25×` |
| &nbsp;&nbsp;↳ 2.2 Ritmo e battute | `Beat This!` | `14,1 s` | `0,05×` |
| &nbsp;&nbsp;↳ 2.3 Riconoscimento accordi | `Neural BTC 170` (106 accordi) | `1,9 s` | `0,01×` |
| &nbsp;&nbsp;↳ 2.4 Trascrizione testo | `Whisper large-v3-turbo` (`cuda/float16` ROCm, 523 parole) | `7,4 s` | `0,03×` |
| &nbsp;&nbsp;↳ 2.5 Allineamento & Struttura | Aligner + StructureDetector | `0,2 s` | — |
| **3. Spartiti & Tab (Basso) — Da brano intero** | `BS-RoFormer SW` 6-stem + `Beat This!` + `pYIN` (624 note) | **1 min 17 s** (`76,8 s`) | `0,28×` |
| &nbsp;&nbsp;↳ Solo `pYIN` su stem basso isolato | `pYIN` (CPU) | `6,3 s` | `0,02×` |
| &nbsp;&nbsp;↳ Riutilizzando lo stem basso dal Mixer | `Beat This!` + `pYIN` | **20,4 s** | `0,07×` |
| **Totale 3 moduli (separati, senza cache)** | Mixer + Canzoniere + Basso da brano intero | **~3 min 46 s** (`225,9 s`) | — |
| **Totale 3 moduli (riutilizzando basso dal Mixer)** | Mixer + Canzoniere + Basso da Mixer | **~2 min 50 s** (`169,5 s`) | — |

### Architettura del progetto

```text
GhePensAI/
├── assets/                 Logo, screenshot e demo
├── docs/                   Guide, misure e note tecniche
├── frontend/
│   ├── src/                Interfaccia web (React 19, TypeScript, Tailwind CSS)
│   └── dist/               Interfaccia già compilata
├── ghepensai/
│   ├── aggregator/         Allineamento testo/accordi, struttura e canzonieri
│   ├── chord_detector/     Riconoscimento accordi, tempo e pulsazioni
│   ├── mixer/              Effetti audio e master
│   ├── notation/           Basso, ritmo, TAB ed esportatori
│   ├── separator/          Lettura audio e separazione delle tracce
│   ├── server/             Backend FastAPI, progetti e coda di lavoro
│   ├── transcriber/        Trascrizione del cantato
│   ├── hardware.py         Scelta automatica di profilo e dispositivo
│   └── cli.py              Comandi da terminale
├── tests/                  Test automatici (pytest)
├── pyproject.toml          Dipendenze e configurazione
├── SCARICA.py              Download per sistema operativo
├── settings/               Preferenze locali, escluse da Git
├── INSTALLA.sh / AVVIA.sh  Installazione e avvio rapido su Linux e macOS
├── INSTALLA.bat / AVVIA.bat  Installazione e avvio rapido su Windows
├── run_studio.sh           Avvio Linux e macOS
└── run_studio.ps1          Avvio Windows PowerShell
```

I progetti locali vengono salvati in `cache/projects/`, gli spartiti in `cache/projects/_scores/`. Per sviluppare il frontend servono Node.js 20+ e, da `frontend/`, i comandi `npm ci`, `npx tsc --noEmit` e `npm run build`.

---

## Licenza

Copyright (c) 2026 GhePensAI Contributors

GhePensAI è distribuito sotto **GNU AGPLv3 or later** (`AGPL-3.0-or-later`), la GNU Affero General Public License versione 3 o successiva. Le release precedenti alla conversione, fino a **`v0.6.6-beta` compresa**, restano distribuite sotto la licenza originaria **MIT**.

Chi modifica il software e lo offre come servizio di rete o cloud deve rendere disponibile gratuitamente a tutti gli utenti che vi interagiscono da remoto il sorgente corrispondente alla versione modificata, come previsto dalla sezione 13 della [licenza integrale](LICENSE).

Le dipendenze conservano le proprie licenze. Gli [avvisi di terze parti](THIRD_PARTY_NOTICES.md) includono PyGuitarPro 0.11 (LGPL-3.0-only), spotify/pedalboard (GPLv3) e PyMuPDF (AGPLv3 o licenza commerciale Artifex).
