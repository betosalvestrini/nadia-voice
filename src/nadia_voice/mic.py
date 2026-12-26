"""Push-to-talk microphone capture and local WAV playback helpers."""

from __future__ import annotations

import queue
import threading
import time
import wave
from pathlib import Path
from typing import Any


def normalize_pcm16_wav(wav_path: Path, target_peak: float = 0.70) -> bool:
    """Boost quiet microphone recordings in place if speech RMS exceeds noise floor."""
    import numpy as np

    target = Path(wav_path)
    if not target.is_file():
        return False
    with wave.open(str(target), "rb") as wf:
        params = wf.getparams()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return False
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if arr.size == 0:
        return False
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    # Skip pure silence / low hiss so we don't amplify background noise.
    if rms < 0.008 or peak < 0.02 or peak >= target_peak * 0.9:
        return False
    gain = min(target_peak / peak, 10.0)
    scaled = np.clip(arr * gain * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(target), "wb") as wf:
        wf.setparams(params)
        wf.writeframes(scaled.tobytes())
    return True


def write_pcm16_wav(
    chunks: list[Any],
    output_wav: Path,
    sample_rate: int = 16000,
    normalize: bool = True,
) -> Path:
    """Write recorded int16 PCM numpy chunks into a mono 16-bit WAV file."""
    import numpy as np

    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    if chunks:
        merged = np.concatenate(chunks, axis=0).astype(np.int16)
        if merged.ndim > 1:
            merged = merged[:, 0]
    else:
        merged = np.zeros(0, dtype=np.int16)

    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(merged.tobytes())
    if normalize and merged.size > 0:
        normalize_pcm16_wav(out)
    return out


def record_push_to_talk(
    output_wav: Path,
    sample_rate: int = 16000,
    max_seconds: float = 15.0,
    auto_stop: bool = False,
    silence_seconds: float = 1.6,
    speech_rms_threshold: float = 0.015,
) -> Path:
    """Record mono 16 kHz PCM until Enter is pressed, cap hit, or optional silence tail."""
    import numpy as np
    import sounddevice as sd

    chunks: list[Any] = []
    stop_ev = threading.Event()
    state: dict[str, Any] = {"spoke": False, "last_voice": time.monotonic()}

    def _callback(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
        if stop_ev.is_set():
            return
        chunks.append(indata.copy())
        if auto_stop:
            arr = indata.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(arr * arr)))
            now = time.monotonic()
            if rms >= speech_rms_threshold:
                state["spoke"] = True
                state["last_voice"] = now
            elif state["spoke"] and (now - state["last_voice"]) >= silence_seconds:
                stop_ev.set()

    def _wait_enter() -> None:
        try:
            input()
        except EOFError:
            pass
        finally:
            stop_ev.set()

    waiter = threading.Thread(target=_wait_enter, daemon=True)
    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
        callback=_callback,
    ):
        waiter.start()
        stop_ev.wait(timeout=max_seconds)
        stop_ev.set()

    return write_pcm16_wav(chunks, output_wav, sample_rate=sample_rate, normalize=True)


class StreamingAudioPlayer:
    """Background speaker queue playing TTS chunks while later sentences synthesize."""

    def __init__(self) -> None:
        self._queue: queue.Queue[tuple[list[float], int] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._started = False

    def start(self) -> None:
        if not self._started:
            self._started = True
            self._thread.start()

    def enqueue(self, samples: list[float], sample_rate: int) -> None:
        if not samples:
            return
        self.start()
        self._queue.put((samples, sample_rate))

    def finish(self, wait: bool = True) -> None:
        if not self._started:
            return
        self._queue.put(None)
        if wait:
            self._thread.join(timeout=120.0)

    def _run(self) -> None:
        import numpy as np

        try:
            import sounddevice as sd
        except Exception:
            sd = None
        while True:
            item = self._queue.get()
            if item is None:
                break
            samples, sr = item
            if sd is None:
                continue
            try:
                arr = np.asarray(samples, dtype=np.float32)
                sd.play(arr, sr)
                sd.wait()
            except Exception:
                continue


def play_wav(wav_path: Path) -> bool:
    """Play a local WAV file through the default speaker. Returns True if played."""
    target = Path(wav_path)
    if not target.is_file():
        return False
    try:
        import winsound

        winsound.PlaySound(str(target), winsound.SND_FILENAME)
        return True
    except Exception:
        pass
    try:
        import sounddevice as sd

        from nadia_voice.vad import read_wav_mono_f32

        samples, sr = read_wav_mono_f32(target)
        sd.play(samples, sr)
        sd.wait()
        return True
    except Exception:
        return False
