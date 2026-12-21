# Studio su Linux x86-64

Dalla cartella del progetto, con il tuo utente normale, esegui una volta

```bash
./INSTALLA.sh
```

Per aprire Studio esegui

```bash
./AVVIA.sh
```

Se hai scaricato uno ZIP e il terminale segnala «Permesso negato», usa
`bash INSTALLA.sh` e `bash AVVIA.sh`. Non serve attivare manualmente Python.

## Prima di scaricare

- Con `./INSTALLA.sh --diagnosi` controlli schede e ordine dei tentativi senza installare nulla.
- Su Zorin servono Python 3.10–3.13 con venv, FFmpeg e i componenti per compilare le dipendenze audio. Se mancano, i pacchetti di sistema sono `python3-venv`, `python3-dev`, `ffmpeg` e `build-essential`. Il programma non cambia driver, gruppi o pacchetti di sistema.
- I pacchetti GPU richiedono diversi GB di download. Su AMD il solo archivio PyTorch 2.11 per Python 3.12 è di circa 6,2 GB. Prevedi spazio per estrazione, cache di pip, modelli e progetti. Attendi **Installazione completata** anche se pip ha già finito i download.
- Con `./INSTALLA.sh --cpu` salti il rilevamento e installi la versione CPU.

## Come viene scelta la GPU

Le GPU candidate vengono provate in ordine di memoria video. Se nessuna supera i controlli il setup tenta la CPU.

| Hardware | Controllo | Pacchetti |
| --- | --- | --- |
| NVIDIA | `nvidia-smi` e driver da 570.26 | PyTorch 2.9.1 CUDA 12.8 |
| NVIDIA | Driver da 525.60.13 a prima di 570.26 | PyTorch 2.9.1 CUDA 12.6, con compatibilità tra versioni minori sotto 560.28.03 |
| AMD | Architettura KFD prevista dal setup, accesso a `/dev/kfd` e al dispositivo di rendering | PyTorch 2.11.0 ROCm 7.2 |
| CPU | Nessuna GPU utilizzabile o scelta esplicita | PyTorch 2.9.1 CPU |

Su portatile con Radeon integrata e GeForce dedicata verifica che `nvidia-smi` elenchi la GeForce. Se manca, controlla il driver NVIDIA in **Driver aggiuntivi** e ripeti la diagnosi dopo il riavvio. Con meno di 7,5 GiB la modalità automatica resta PORTABLE anche con CUDA funzionante.

Il setup esegue `pip check`, verifica il dispositivo scelto, il calcolo FP16 e la FFT complessa. Per Whisper controlla separatamente CTranslate2. Se Whisper usa la CPU, le altre fasi compatibili possono comunque usare la GPU. I modelli AI vengono scaricati al primo utilizzo o dal gestore modelli.

## Installazioni esistenti

Ogni tentativo usa un ambiente separato sotto `.linux/`. L'indicazione dell'ambiente attivo in `.linux/active.json` cambia solo dopo la verifica. Ripetendo il setup con la stessa configurazione, l'ambiente viene ricontrollato e riutilizzato. Dopo un cambio di scheda o driver ripeti il setup.

`AVVIA.sh` usa il nuovo ambiente. In assenza di una configurazione attiva usa `run_studio.sh` con la vecchia `.venv`. L'override esplicito `GHEPENSAI_PYTHON` mantiene la precedenza. Gli ambienti già verificati restano disponibili sul disco.

Riferimenti tecnici per le [versioni di PyTorch](https://pytorch.org/get-started/previous-versions/) e le [versioni dei driver NVIDIA](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html).
