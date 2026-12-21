# Accelerazione di Whisper large-v3-turbo

Whisper è il motore predefinito sia in STUDIO sia in PORTABLE. Per provare Qwen3-ASR, apri **Impostazioni → Impostazioni avanzate → Trascrizione**. Disattivando le impostazioni avanzate torni a Whisper. I pesi di Qwen e dell'allineatore sono facoltativi.

## NVIDIA su Linux

Il setup installa PyTorch CUDA 12.8 o 12.6 in base al driver. Se usi già PyTorch CUDA 13 e Studio segnala che manca `libcublas.so.12`, chiudi Studio e installa la libreria richiesta da CTranslate2 nello stesso ambiente Python. Per l'ambiente locale nella cartella del progetto esegui `.venv/bin/python -m pip install nvidia-cublas-cu12`. Mantieni la versione di PyTorch installata. Riavvia Studio e verifica il dispositivo Whisper con `.venv/bin/python -m ghepensai check`. Se la libreria resta indisponibile Whisper usa CPU int8.

Sulle NVIDIA con meno di 6 GiB utilizzabili, il piano di download e la trascrizione usano Qwen3-ASR 0.6B anche se selezioni 1.7B, per lasciare memoria all'allineatore.

## AMD su Linux e Windows x86-64

Installa PyTorch e torchaudio per ROCm compatibili con il sistema e la GPU, poi installa GhePensAI come descritto nella guida di avvio. DirectML e la versione CPU di PyTorch non abilitano ROCm.

Al primo avvio di `ghepensai studio`, `ghepensai process` o `ghepensai check` con una GPU ROCm rilevata, Studio scarica l'archivio ufficiale [CTranslate2 4.9.4 per ROCm](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.4). Su Linux il download è di circa 267 MiB. Il programma verifica l'hash SHA-256, seleziona la wheel compatibile con Python e prova il supporto FP16 in un processo separato.

Il runtime resta nella cartella dati dell'utente, separato dall'ambiente Python. Su Linux è in `$XDG_DATA_HOME/ghepensai` (di norma `~/.local/share/ghepensai`), su Windows in `%LOCALAPPDATA%\ghepensai`. A parità di versione del runtime e di Python, gli avvii successivi riutilizzano la copia installata.

- Per vedere il dispositivo esegui `ghepensai check`. Il valore `cuda · float16` su AMD è il nome usato da CTranslate2 anche per ROCm.
- Se il download o la verifica falliscono, Studio continua con il runtime standard. Il download viene ritentato a un avvio successivo, trascorsa un'ora.
- Per usare la CPU imposta `WHISPER_DEVICE=cpu`. Con `HF_HUB_OFFLINE=1` il programma evita di scaricare il runtime e può riutilizzare quello già presente. Per lavorare offline prepara prima anche i pesi dal gestore modelli.

## Apple Silicon

L'installazione su macOS arm64 include mlx-whisper. Con Metal disponibile, il gestore modelli usa [Whisper Turbo per MLX](https://huggingface.co/mlx-community/whisper-large-v3-turbo). MLX usa decodifica greedy. I pesi per CPU sono distinti e al primo passaggio su CPU possono richiedere un download. I modelli personalizzati diversi da large-v3-turbo usano CTranslate2 su CPU.
