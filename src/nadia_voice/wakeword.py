"""Phase 12 optional ultra-lightweight wake-word & live barge-in contracts."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class WakeWordConfig(BaseModel):
    """Configuration for opt-in hands-free wake-word detection (~10-15 MB ONNX when enabled)."""

    enabled: bool = False
    phrase: str = "hey mochi"
    threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    sample_rate: int = 16000
    barge_in_enabled: bool = True
    barge_in_rms_threshold: float = Field(default=0.06, ge=0.01, le=0.5)


class WakeWordDetection(BaseModel):
    """Outcome from scanning a single audio frame or transcript."""

    detected: bool
    confidence: float = 0.0
    phrase: str = ""
    backend: str = "disabled"


class WakeWordDetector:
    """Optional wake-word listener (uses openwakeword if installed; zero overhead when off)."""

    def __init__(self, config: WakeWordConfig | None = None) -> None:
        self.config = config or WakeWordConfig()
        self._model: Any = None
        self._backend = "disabled"

    @property
    def backend(self) -> str:
        return self._backend

    def is_available(self) -> bool:
        try:
            import openwakeword  # type: ignore[import-not-found]  # noqa: F401

            return True
        except ImportError:
            return False

    def check_transcript(self, text: str) -> WakeWordDetection:
        """Lightweight zero-ML phrase matcher for transcript-triggered wake fallback."""
        if not self.config.enabled:
            return WakeWordDetection(detected=False, backend="disabled")
        phrase = self.config.phrase.strip().lower()
        low = (text or "").strip().lower()
        hit = bool(phrase and phrase in low)
        return WakeWordDetection(
            detected=hit,
            confidence=1.0 if hit else 0.0,
            phrase=phrase if hit else "",
            backend="transcript_fallback",
        )

    def process_pcm_frame(self, pcm_f32: list[float] | Any) -> WakeWordDetection:
        """Run wake-word detection on a 16 kHz mono float32 frame when enabled."""
        if not self.config.enabled:
            return WakeWordDetection(detected=False, backend="disabled")
        if self._model is None and self.is_available():
            try:
                from openwakeword.model import Model  # type: ignore[import-not-found]

                self._model = Model()
                self._backend = "openwakeword"
            except Exception:
                self._backend = "unavailable"
        if self._model is not None:
            try:
                preds = self._model.predict(pcm_f32)
                if isinstance(preds, dict) and preds:
                    best_k, best_v = max(preds.items(), key=lambda kv: float(kv[1]))
                    conf = float(best_v)
                    return WakeWordDetection(
                        detected=conf >= self.config.threshold,
                        confidence=round(conf, 4),
                        phrase=str(best_k),
                        backend="openwakeword",
                    )
            except Exception:
                pass
        return WakeWordDetection(detected=False, backend=self._backend or "unavailable")


class BargeInController:
    """Decides when live mic energy should interrupt active TTS playback."""

    def __init__(self, *, enabled: bool = True, rms_threshold: float = 0.06, min_frames: int = 2):
        self.enabled = enabled
        self.rms_threshold = rms_threshold
        self.min_frames = max(1, min_frames)
        self._hot_frames = 0

    def reset(self) -> None:
        self._hot_frames = 0

    def should_interrupt(self, *, is_speaking: bool, mic_rms: float) -> bool:
        if not self.enabled or not is_speaking:
            self._hot_frames = 0
            return False
        if mic_rms >= self.rms_threshold:
            self._hot_frames += 1
            if self._hot_frames >= self.min_frames:
                self._hot_frames = 0
                return True
        else:
            self._hot_frames = 0
        return False
