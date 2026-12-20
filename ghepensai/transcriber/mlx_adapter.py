"""Whisper Turbo su Metal. I risultati usano lo stesso contratto di faster-whisper."""

from types import SimpleNamespace

from ghepensai.download_progress import whisper_snapshot


class MetalWhisper:
    def __init__(self, cache_dir: str):
        from mlx_whisper.transcribe import ModelHolder, transcribe

        self.holder = ModelHolder
        self.decode = transcribe
        self.path = whisper_snapshot("large-v3-turbo", cache_dir, mlx=True)

    def transcribe(self, audio, **options):
        if isinstance(audio, str):
            from faster_whisper.audio import decode_audio

            audio = decode_audio(audio, sampling_rate=16000)
        # MLX usa decodifica greedy. Le isole vocali sono già separate a monte.
        for key in ("beam_size", "vad_filter", "vad_parameters"):
            options.pop(key, None)
        options["logprob_threshold"] = options.pop("log_prob_threshold")
        result = self.decode(audio, path_or_hf_repo=self.path, **options)
        segments = [
            SimpleNamespace(
                start=s["start"], end=s["end"], text=s["text"],
                words=[SimpleNamespace(**word) for word in s.get("words", [])],
            )
            for s in result["segments"]
        ]
        return segments, SimpleNamespace(
            duration=len(audio) / 16000,
            language=result["language"],
            # MLX non restituisce la probabilità della lingua rilevata.
            language_probability=1.0 if options.get("language") else 0.0,
        )

    def close(self):
        import mlx.core as mx

        if self.holder.model_path == self.path:
            self.holder.model = self.holder.model_path = None
            mx.clear_cache()
