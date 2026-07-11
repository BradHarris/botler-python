"""Chatterbox Turbo TTS engine shared across all bots."""

from __future__ import annotations

import io
import logging
import tempfile
import threading
from pathlib import Path

import warnings

warnings.filterwarnings(
    "ignore",
    message=".*LoRACompatibleLinear.*",
    category=FutureWarning,
)

import numpy as np
import scipy.io.wavfile
import scipy.signal
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

log = logging.getLogger(__name__)


def resolve_device(device: str = "auto") -> str:
    """Pick cuda, mps, or cpu based on availability."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _tensor_to_int16_pcm(wav) -> np.ndarray:
    """Convert model output tensor to mono int16 PCM."""
    if hasattr(wav, "detach"):
        audio = wav.detach().cpu().numpy()
    else:
        audio = np.asarray(wav)

    if audio.ndim > 1:
        audio = audio.squeeze()

    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767).astype(np.int16)


def resample_pcm(pcm: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample int16 PCM to a different sample rate."""
    if source_rate == target_rate:
        return pcm
    num_samples = int(len(pcm) * target_rate / source_rate)
    resampled = scipy.signal.resample(pcm.astype(np.float32), num_samples)
    return np.clip(resampled, -32768, 32767).astype(np.int16)


class TTSEngine:
    """Chatterbox Turbo TTS with voice cloning from a reference WAV."""

    def __init__(
        self,
        tts_cfg: dict,
        config_dir: Path | None = None,
        *,
        _local: bool = False,
    ):
        self._tts_cfg = tts_cfg
        self._config_dir = config_dir or Path.cwd()
        self._local = _local
        self._runner = None
        self._inference_lock = threading.Lock()

        if _local:
            self._load_model(tts_cfg)
        else:
            from tts_synth_process import SynthProcessRunner

            self._runner = SynthProcessRunner(tts_cfg, self._config_dir)
            self.sample_rate = self._runner.sample_rate
            self.device = tts_cfg.get("device", "auto")
            self.voice_prompt = (self._config_dir / tts_cfg["voice_prompt"]).resolve()

    def _load_model(self, tts_cfg: dict) -> None:
        voice_prompt = tts_cfg.get("voice_prompt")
        if not voice_prompt:
            raise ValueError(
                "tts.voice_prompt is required — set it to a reference WAV file path "
                "(~10 seconds recommended for voice cloning)."
            )

        self.voice_prompt = (self._config_dir / voice_prompt).resolve()
        if not self.voice_prompt.is_file():
            raise FileNotFoundError(
                f"Voice reference WAV not found: {self.voice_prompt}"
            )

        model_id = tts_cfg.get("model_id", "ResembleAI/chatterbox-turbo")
        self.device = resolve_device(tts_cfg.get("device", "auto"))
        log.info(
            "Loading TTS model %s on %s with voice prompt %s",
            model_id,
            self.device,
            self.voice_prompt,
        )
        self.model = ChatterboxTurboTTS.from_pretrained(device=self.device)
        self.sample_rate = self.model.sr

    def _synthesize_pcm_local(self, text: str, target_rate: int) -> np.ndarray:
        if not text or not text.strip():
            return np.array([], dtype=np.int16)

        with self._inference_lock:
            wav = self.model.generate(
                text.strip(),
                audio_prompt_path=str(self.voice_prompt),
            )

        pcm = _tensor_to_int16_pcm(wav)
        return resample_pcm(pcm, self.sample_rate, target_rate)

    def synthesize(self, text: str, target_rate: int = 48000) -> bytes:
        """Synthesize text and return mono int16 PCM bytes at target_rate."""
        if self._local:
            return self._synthesize_pcm_local(text, target_rate).tobytes()

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            self.synthesize_to_file(path, text, target_rate=target_rate)
            rate, data = scipy.io.wavfile.read(path)
            if data.ndim > 1:
                data = data[:, 0]
            if rate != target_rate and len(data) > 0:
                data = resample_pcm(data.astype(np.int16), rate, target_rate)
            return np.asarray(data, dtype=np.int16).tobytes()
        finally:
            path.unlink(missing_ok=True)

    def synthesize_to_file(
        self,
        path: Path,
        text: str,
        target_rate: int | None = None,
    ) -> Path:
        """Synthesize text and write a mono int16 WAV file."""
        rate = target_rate if target_rate is not None else self.sample_rate

        if self._local:
            pcm = self._synthesize_pcm_local(text, rate)
            scipy.io.wavfile.write(path, rate=rate, data=pcm)
            return path

        job_id = self._runner.submit(path, text, rate)
        return self._runner.wait(job_id)

    def synthesize_wav_bytes(self, text: str, target_rate: int | None = None) -> bytes:
        """Synthesize text and return a complete WAV file."""
        rate = target_rate if target_rate is not None else self.sample_rate
        if self._local:
            pcm = self._synthesize_pcm_local(text, rate)
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                path = Path(tmp.name)
            try:
                self.synthesize_to_file(path, text, target_rate=rate)
                rate, pcm = scipy.io.wavfile.read(path)
                if pcm.ndim > 1:
                    pcm = pcm[:, 0]
            finally:
                path.unlink(missing_ok=True)

        buf = io.BytesIO()
        scipy.io.wavfile.write(buf, rate=rate, data=pcm)
        buf.seek(0)
        return buf.read()

    def submit_synthesis(self, path: Path, text: str, target_rate: int) -> int:
        """Submit a non-blocking synthesis job (subprocess mode only)."""
        if self._local:
            raise RuntimeError("submit_synthesis requires subprocess mode")
        return self._runner.submit(path, text, target_rate)

    def wait_synthesis(self, job_id: int) -> Path:
        """Wait for a submitted synthesis job to complete."""
        if self._local:
            raise RuntimeError("wait_synthesis requires subprocess mode")
        return self._runner.wait(job_id)

    def shutdown(self) -> None:
        if self._runner:
            self._runner.shutdown()
