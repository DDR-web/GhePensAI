# Avvisi di terze parti

GhePensAI è distribuito sotto [AGPL-3.0-or-later](LICENSE). I componenti di terzi conservano le proprie licenze. Questo inventario copre le dipendenze principali di [Python](pyproject.toml), del [frontend](frontend/package.json) e della [guida AMT](docs/amt-basso-0.6.4.md). Prima di distribuire un pacchetto, verificare anche le versioni effettive, le librerie native, i pesi e gli avvisi inclusi in ciascun artefatto.

## Componenti con copyleft

- [Spotify Pedalboard](https://github.com/spotify/pedalboard) (GPLv3, indicata anche come GPL-3.0) fornisce il DSP del mixer. La sezione 13 della [GPLv3](https://www.gnu.org/licenses/gpl-3.0.html#section13) e della [AGPLv3](LICENSE) permette la combinazione con GhePensAI. Pedalboard resta sotto GPLv3. Conservare il testo e gli avvisi GPLv3 originali, inclusi quelli delle librerie incorporate. L’obbligo di offerta via rete riguarda la combinazione e comprende il sorgente corrispondente delle parti GPLv3 incorporate.
- [PyGuitarPro 0.11](https://pypi.org/project/PyGuitarPro/0.11/) (`LGPL-3.0-only`) è una dipendenza Python separata. [L’esportatore GP5](ghepensai/notation/gp5.py) importa `guitarpro` e usa i suoi modelli e `guitarpro.write` per scrivere la tablatura.
- [fpdf2](https://pypi.org/project/fpdf2/) per i PDF dichiara `LGPL-3.0-only` nella versione verificata (2.8.8).
- Per distribuzioni binarie o pacchettizzate che combinano queste librerie LGPLv3 con GhePensAI, includere gli avvisi d’uso e di copyright e i testi integrali di [GPLv3](https://www.gnu.org/licenses/gpl-3.0.txt) e [LGPLv3](https://www.gnu.org/licenses/lgpl-3.0.txt). Rispettare la sezione 4 LGPLv3, in particolare la possibilità di usare una versione modificata compatibile della libreria e di eseguire il debug delle modifiche. Fornire i sorgenti richiesti per le copie distribuite.
- [PyMuPDF](https://pypi.org/project/PyMuPDF/) (1.28.2 verificata) offre AGPLv3 o licenza commerciale Artifex. Verificare i termini di PyMuPDF e MuPDF per la versione inclusa, anche prima di applicare una versione successiva dell’AGPL alla combinazione.
- [FFmpeg](https://ffmpeg.org/legal.html) ha condizioni che dipendono dalla configurazione. Prima di includere binari, verificare opzioni GPL, versioni e componenti non ridistribuibili. Controllare anche libsndfile (SoundFile), soxr e lameenc per gli obblighi LGPL. Nessuna dipendenza diretta esclusivamente `GPL-2.0-only` identificata tra quelle esaminate. Verificare separatamente le build Windows con Torch-DirectML.

## Audio, modelli e trascrizione

- [CPJKU Beat This!](https://github.com/CPJKU/beat_this) rileva beat e downbeat. Codice e pesi pubblicati sono MIT. Gli autori segnalano che alcuni file di addestramento sono interamente protetti da copyright o soggetti a licenze Creative Commons restrittive. Spetta all’utilizzatore valutarne le implicazioni per il proprio uso.
- Demucs, audio-separator e faster-whisper sono MIT. PyTorch e torchaudio usano licenze BSD, librosa ISC, Qwen-ASR e Transformers Apache-2.0. Verificare separatamente i diritti sui checkpoint scaricati, inclusi quelli di separazione e di riconoscimento degli accordi.
- La guida AMT installa i confronti opzionali fuori dall’ambiente principale. L’unico extra dichiarato in `pyproject.toml` è `dev`. Per CREPE si usa [torchcrepe 0.0.24](https://pypi.org/project/torchcrepe/0.0.24/) (MIT) con resampy 0.4.3 (ISC). Per Basic Pitch 0.4.0 (Apache-2.0 secondo la guida) si estrae solo `nmp.onnx`, eseguito con ONNX Runtime CPU (MIT). I pesi non sono inclusi nel repository. Prima di ridistribuirli verificare la licenza del modello e conservare gli eventuali avvisi applicabili. Mido 1.3.3 (MIT) è indicato per il MIDI diagnostico.

## Frontend

Per React, React DOM e Scheduler (Meta), Tailwind CSS (Tailwind Labs) e lucide-react (Lucide e Feather) si riportano gli avvisi delle copie locali. Vite e il plugin React sono MIT, TypeScript è Apache-2.0.

### React, React DOM e Scheduler

```text
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Tailwind CSS

```text
MIT License

Copyright (c) Tailwind Labs, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### lucide-react

```text
ISC License

Copyright (c) for portions of Lucide are held by Cole Bemis 2013-2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
```
