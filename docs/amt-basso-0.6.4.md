# Trascrizione sperimentale di basso · v0.6.4-beta

Il prototipo accetta una registrazione monofonica di basso, anche stereo, in un formato leggibile da SoundFile. Preferire una DI oppure il file `bass.wav` del Mixer prima di effetti e filtri. Un mix completo, accordi, slap e slide non sono obiettivi di questa versione. Il motore non modifica il file sorgente. La CLI diagnostica è indipendente dai job dell'interfaccia.

## Avvio

Dalla radice del progetto, con l'ambiente di GhePensAI attivo, eseguire

```bash
python -m ghepensai.notation "bass.wav" > bass.json
python -m ghepensai.notation.benchmark pyin --seed 183
```

Il JSON conserva la durata del brano e le note in ordine temporale. `pitch` è il numero MIDI all'altezza sonora, `start` ed `end` sono secondi, `velocity` stima l'intensità relativa. `confidence` è un indicatore del rilevatore, non una probabilità calibrata tra motori. Le note sono monofoniche e non quantizzate. L'analisi usa finestre da 8 s con 500 ms di contesto per lato. Il segnale completo rimane in RAM.

## Accessori opzionali per il confronto

Comandi di preparazione usati su Linux con Python 3.13. Non sono necessari per pYIN. La destinazione è una cartella separata, ignorata da Git. Nessuna risoluzione di dipendenze Torch. Per Mido serve anche `packaging` già presente nell'ambiente. Per CREPE servono Torch e torchaudio già compatibili. Per Basic Pitch serve ONNX Runtime CPU. Dopo questa preparazione l'inferenza è offline.

```bash
mkdir -p cache/amt064
# Solo per il MIDI
python -m pip install --no-deps --only-binary=:all: --target cache/amt064/optional mido==1.3.3
# Solo per CREPE
python -m pip install --no-deps --only-binary=:all: --target cache/amt064/optional torchcrepe==0.0.24 resampy==0.4.3
# Solo per Basic Pitch, estrarre il grafo senza installare TensorFlow
python -m pip download --only-binary=:all: --no-deps -d cache/amt064 basic-pitch==0.4.0
unzip -p cache/amt064/basic_pitch-0.4.0-*.whl '*/nmp.onnx' > cache/amt064/nmp.onnx
export PYTHONPATH="$PWD/cache/amt064/optional"
python -m ghepensai.notation "bass.wav" --midi bass.mid > bass.json
```

Scegliere nomi di uscita diversi dal file sorgente. Il MIDI diagnostico è di tipo 0, con scala fissa di 1 ms per tick. Il tempo convenzionale di 120 BPM serve a conservare i tempi reali e non rappresenta una misura del BPM del brano.

[torchcrepe](https://github.com/maxrmorrison/torchcrepe) è distribuito con licenza MIT e [Basic Pitch](https://github.com/spotify/basic-pitch) con Apache 2.0. Nessun peso viene committato. Gli adapter verificano gli hash SHA-256 dei file di queste versioni prima di caricarli.

## Riproduzione delle misure

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m ghepensai.notation.benchmark pyin --seed 183 --stems cache/stems_v3/*/bass.wav
python -m ghepensai.notation.benchmark full --device cuda --seed 183 --stems cache/stems_v3/*/bass.wav
python -m ghepensai.notation.benchmark basic --onnx cache/amt064/nmp.onnx --seed 183 --stems cache/stems_v3/*/bass.wav
```

Usare `full`, `full-native` o `tiny` con `--device cpu` oppure `cuda` (anche su ROCm). Full e Tiny analizzano il segnale riprodotto un'ottava sopra e riportano il pitch all'altezza originale. Full-native lavora all'altezza originale. Basic usa il massimo monofonico delle attivazioni di nota ONNX. Tutti usano lo stesso rilevatore di attacchi, la stessa segmentazione e il controllo delle armoniche. Sui transitori brevi incerti interviene anche l'autocorrelazione. I risultati confrontano queste pipeline, non i decoder originali dei singoli progetti.

Il corpus sintetico comprende 127 note in nove sequenze con scala cromatica, ripetizioni, sedicesimi a 120 e 180 BPM, ottave, fondamentali attenuate, vibrato, rumore e pause. Il seme 183 cambia fasi, rumore e dinamica rispetto al seme di sviluppo 64, mantenendo le stesse frasi. L'abbinamento è uno a uno con tolleranza 50 ms e pitch esatto. Per F1 con durata la tolleranza sulla fine è il maggiore fra 50 ms e il 20% della durata di riferimento. Le metriche sono aggregate sulle note.

## Risultati locali del 16 dicembre 2026

Ryzen 5 7600, RX 7800 XT, Python 3.13.14, Torch e torchaudio 2.11.0+rocm7.13.0, librosa 0.11.0, NumPy 2.4.6, SciPy 1.18.1 e ONNX Runtime 1.31.0. Un processo per configurazione. Il tempo è la somma di quattro estratti centrali da 30 s degli stem in cache, dopo il riscaldamento. Esclude lettura del file, caricamento, separazione e generazione MIDI. RSS è il picco di processo misurato con GNU time, GPU il picco dei tensori allocati da Torch. I tempi sono indicativi, con altri carichi presenti sulla macchina durante alcune misure.

| Pipeline | Precisione | Recall | F1 note | F1 con fine | Errori ottava | 120 s reali | RSS MiB | GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pYIN CPU | 99,21% | 99,21% | 99,21% | 99,21% | 0 | 3,646 s | 313 | — |
| CREPE Full ROCm | 96,18% | 99,21% | 97,67% | 97,67% | 1 | 10,243 s | 947 | 437 |
| CREPE Full nativo ROCm | 96,09% | 96,85% | 96,47% | 96,47% | 0 | 10,179 s | 946 | 437 |
| CREPE Full CPU | 96,18% | 99,21% | 97,67% | 97,67% | 1 | 164,562 s | 1240 | — |
| CREPE Tiny ROCm | 91,24% | 98,43% | 94,70% | 94,70% | 2 | 3,328 s | 1772 | 74 |
| CREPE Tiny CPU | 91,24% | 98,43% | 94,70% | 94,70% | 2 | 7,317 s | 805 | — |
| Basic Pitch CPU | 69,68% | 85,04% | 76,60% | 73,05% | 7 | 1,441 s | 210 | — |

**Scelta provvisoria per il basso** — pYIN con DSP come motore predefinito. Sulle frasi sintetiche rileva 126 note su 127, incluse tutte le 16 ripetizioni, i 32 sedicesimi e le 8 fondamentali attenuate. Perde una nota nell'esempio con rumore. CREPE Full trasposto migliora rispetto al registro nativo sui gravi. Basic Pitch è veloce ma in questa riduzione monofonica recupera solo una delle otto fondamentali attenuate.

Nessuno dei quattro stem reali ha annotazioni di riferimento. Qui i conteggi servono a individuare divergenze da controllare all'ascolto. Per esempio, sul secondo estratto di 30 s pYIN propone 72 eventi, CREPE Full trasposto 129 e Basic Pitch 98. Non è possibile stabilire il vincitore su registrazioni vere, né certificare le soglie per DI e sala prove.

### Durata, stabilità e cancellazione

Test aggiuntivo sui primi 180 e 360 secondi di due stem reali concatenati in memoria, dopo il riscaldamento, con le stesse impostazioni.

| Pipeline | 3 minuti | 6 minuti |
|---|---:|---:|
| pYIN CPU | 5,611 s | 10,814 s |
| CREPE Full ROCm | 16,177 s | 32,601 s |
| Basic Pitch CPU | 2,133 s | 4,248 s |

Dieci cicli per motore sullo stesso estratto di 30 s, ricreando e rilasciando ogni volta il motore. Risultati identici entro ciascuna serie. RSS dopo la pulizia nello stesso processo con Torch importato, in sequenza, pari a 761 MiB per pYIN, 783–817 MiB per Basic Pitch e 1006–1007 MiB per CREPE Full. Dopo il rilascio del modello GPU e lo svuotamento della cache, Torch continuava a segnalare 32 MiB allocati, stabili. MIOpen ha segnalato un database di ottimizzazione gfx1101 non leggibile. Il primo avvio può richiedere autotuning. Non è stata modificata l'installazione ROCm.

Interruzione cooperativa simulata con una scadenza a 50 ms dal via, motore già caricato. Ritardo osservato oltre la scadenza per una prova per motore di circa 213 ms per pYIN, 8 ms per Basic Pitch e 86 ms per CREPE Full su ROCm. Non è un limite garantito. La verifica riguarda la callback AMT, senza chiamate HTTP.

Il MIDI di prova su uno stem intero di 329,733 s è stato riletto con Mido, verificando sequenza degli 888 pitch e durata finale entro un millisecondo. Questa verifica riguarda la fedeltà della scrittura ai dati estratti.
