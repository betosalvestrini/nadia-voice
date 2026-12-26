"""Silero VAD gatekeeper (via sherpa-onnx) with pure-RMS fallback for unit tests."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any


def read_wav_mono_f32(wav_path: Path) -> tuple[Any, int]:
    """Read a PCM WAV file into a mono float32 numpy array in [-1, 1] and sample rate."""
    import numpy as np

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), sample_rate


def _resample_linear(samples: Any, src_sr: int, dst_sr: int) -> Any:
    import numpy as np

    if src_sr == dst_sr or len(samples) == 0:
        return samples
    duration = len(samples) / float(src_sr)
    dst_len = max(1, int(round(duration * dst_sr)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class SileroVadGatekeeper:
    """Voice Activity Detection gatekeeper preventing STT hallucinations on silence."""

    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float = 0.5,
        energy_threshold: float = 0.015,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.threshold = threshold
        self.energy_threshold = energy_threshold

    def has_speech(self, pcm_frame: bytes, sample_rate: int = 16000) -> bool:
        """Check whether a raw 16-bit PCM frame contains speech."""
        import numpy as np

        if not pcm_frame:
            return False
        samples = np.frombuffer(pcm_frame, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return False
        rms = float(np.sqrt(np.mean(samples * samples)))
        return rms >= self.energy_threshold

    def detect_speech_wav(self, wav_path: Path) -> dict[str, Any]:
        """Run Silero VAD (if model present) or RMS energy gate over a WAV file."""
        import numpy as np

        samples, sr = read_wav_mono_f32(Path(wav_path))
        total_s = round(len(samples) / max(float(sr), 1.0), 3)
        if len(samples) == 0:
            return {
                "has_speech": False,
                "backend": "empty",
                "total_duration_s": 0.0,
                "speech_duration_s": 0.0,
                "segments": [],
            }

        if self.model_path is not None and self.model_path.is_file():
            import sherpa_onnx

            s16 = _resample_linear(samples, sr, 16000)
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(self.model_path)
            cfg.silero_vad.threshold = self.threshold
            cfg.silero_vad.min_silence_duration = 0.35
            cfg.silero_vad.min_speech_duration = 0.15
            cfg.sample_rate = 16000
            cfg.num_threads = 1

            window = 512
            vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
            for off in range(0, len(s16), window):
                chunk = s16[off : off + window]
                if len(chunk) < window:
                    chunk = np.pad(chunk, (0, window - len(chunk)))
                vad.accept_waveform(chunk.tolist())
            vad.flush()

            segments: list[dict[str, float]] = []
            while not vad.empty():
                seg = vad.front
                start_s = round(seg.start / 16000.0, 3)
                dur_s = round(len(seg.samples) / 16000.0, 3)
                segments.append({"start_s": start_s, "duration_s": dur_s})
                vad.pop()
            speech_s = round(sum(s["duration_s"] for s in segments), 3)
            return {
                "has_speech": len(segments) > 0 and speech_s > 0.05,
                "backend": "silero-vad",
                "total_duration_s": total_s,
                "speech_duration_s": speech_s,
                "segments": segments,
            }

        # Pure-RMS fallback (unit tests / no ONNX file)
        rms = float(np.sqrt(np.mean(samples * samples)))
        has = rms >= self.energy_threshold
        return {
            "has_speech": has,
            "backend": "rms-fallback",
            "total_duration_s": total_s,
            "speech_duration_s": total_s if has else 0.0,
            "segments": [{"start_s": 0.0, "duration_s": total_s}] if has else [],
        }
