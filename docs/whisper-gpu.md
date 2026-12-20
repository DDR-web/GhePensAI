# Accelerazione di Whisper large-v3-turbo

Whisper è il motore predefinito sia in STUDIO sia in PORTABLE. Per provare Qwen3-ASR, apri **Impostazioni → Impostazioni avanzate → Trascrizione**. Disattivando le impostazioni avanzate torni a Whisper. I pesi di Qwen e dell'allineatore sono facoltativi.

## AMD su Linux e Windows x86-64

Installa PyTorch e torchaudio per ROCm compatibili con il sistema e la GPU, poi installa GhePensAI come descritto nella guida di avvio. DirectML e la versione CPU di PyTorch non abilitano ROCm.

Al primo avvio di `ghepensai studio`, `ghepensai process` o `ghepensai check` con una GPU ROCm rilevata, Studio scarica l'archivio ufficiale [CTranslate2 4.9.4 per ROCm](https://github.com/OpenNMT/CTranslate2/releases/tag/v4.9.4). Su Linux il download è di circa 267 MiB. Il programma verifica l'hash SHA-256, seleziona la wheel compatibile con Python e prova il supporto FP16 in un processo separato.

Il runtime resta nella cartella dati dell'utente, separato dall'ambiente Python. Su Linux è in `$XDG_DATA_HOME/ghepensai` (di norma `~/.local/share/ghepensai`), su Windows in `%LOCALAPPDATA%\ghepensai`. A parità di versione del runtime e di Python, gli avvii successivi riutilizzano la copia installata.

- Per vedere il dispositivo esegui `ghepensai check`. Il valore `cuda · float16` su AMD è il nome usato da CTranslate2 anche per ROCm.
- Se il download o la verifica falliscono, Studio continua con il runtime standard. Il download viene ritentato a un avvio successivo, trascorsa un'ora.
- Per usare la CPU imposta `WHISPER_DEVICE=cpu`. Con `HF_HUB_OFFLINE=1` il programma evita di scaricare il runtime e può riutilizzare quello già presente. Per lavorare offline prepara prima anche i pesi dal gestore modelli.

## Apple Silicon

L'installazione su macOS arm64 include mlx-whisper. Con Metal disponibile, il gestore modelli usa [Whisper Turbo per MLX](https://huggingface.co/mlx-community/whisper-large-v3-turbo). MLX usa decodifica greedy. I pesi per CPU sono distinti e al primo passaggio su CPU possono richiedere un download. I modelli personalizzati diversi da large-v3-turbo usano CTranslate2 su CPU.
