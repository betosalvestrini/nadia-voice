"""Streaming sentence-level Piper VITS ONNX TTS via sherpa-onnx."""

from __future__ import annotations

import io
import re
import time
import wave
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

_SENTENCE_END_RE = re.compile(r"([.!?]+[\"'”’)]*\s+|\n+)")


def split_sentences(token_stream: Iterable[str], min_chars: int = 8) -> Iterator[str]:
    """Incrementally group streamed LLM tokens into speakable sentences."""
    buf = ""
    for chunk in token_stream:
        if not chunk:
            continue
        buf += chunk
        while True:
            m = _SENTENCE_END_RE.search(buf)
            if not m:
                break
            cut = m.end()
            candidate = buf[:cut].strip()
            if len(candidate) < min_chars:
                # Keep short abbreviations like "Dr. " attached to the next chunk
                next_m = _SENTENCE_END_RE.search(buf, pos=cut)
                if not next_m:
                    break
                cut = next_m.end()
                candidate = buf[:cut].strip()
            buf = buf[cut:]
            if candidate:
                yield candidate
    tail = buf.strip()
    if tail:
        yield tail


def _samples_to_wav_bytes(samples: list[float], sample_rate: int) -> bytes:
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype(np.int16)
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return bio.getvalue()


def _concat_samples_to_wav(chunks: list[list[float]], sample_rate: int, output_path: Path) -> Path:
    import numpy as np

    if chunks:
        merged = np.concatenate([np.asarray(c, dtype=np.float32) for c in chunks])
    else:
        merged = np.zeros(0, dtype=np.float32)
    pcm = np.clip(merged * 32767.0, -32768.0, 32767.0).astype(np.int16)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out


class PiperOnnxTts:
    """CPU-first Piper VITS ONNX text-to-speech engine backed by sherpa-onnx."""

    def __init__(self, model_dir: Path, num_threads: int = 2, speed: float = 1.0) -> None:
        self.model_dir = Path(model_dir)
        self.num_threads = num_threads
        self.speed = speed
        self._tts: Any = None

    def _ensure_loaded(self) -> Any:
        if self._tts is not None:
            return self._tts
        import sherpa_onnx

        onnx_files = sorted(self.model_dir.rglob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"No .onnx voice model found under {self.model_dir}")
        tokens_files = sorted(self.model_dir.rglob("tokens.txt"))
        if not tokens_files:
            raise FileNotFoundError(f"No tokens.txt found under {self.model_dir}")
        data_dirs = [p for p in self.model_dir.rglob("espeak-ng-data") if p.is_dir()]
        data_dir = str(data_dirs[0]) if data_dirs else ""
        lex_files = sorted(self.model_dir.rglob("*lexicon*.txt"))
        lexicon = str(lex_files[0]) if lex_files else ""

        vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx_files[0]),
            tokens=str(tokens_files[0]),
            lexicon=lexicon,
            data_dir=data_dir,
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            vits=vits_cfg,
            num_threads=self.num_threads,
            provider="cpu",
        )
        tts_cfg = sherpa_onnx.OfflineTtsConfig(model=model_cfg)
        self._tts = sherpa_onnx.OfflineTts(tts_cfg)
        return self._tts

    def synthesize_with_metrics(
        self, text: str, output_path: Path
    ) -> tuple[Path, float, float, float]:
        """Synthesize text to WAV. Returns (path, synth_ms, audio_s, tts_rtf)."""
        tts = self._ensure_loaded()
        t0 = time.perf_counter()
        audio = tts.generate(text, sid=0, speed=self.speed)
        synth_s = max(time.perf_counter() - t0, 1e-6)
        samples = list(audio.samples)
        sr = int(audio.sample_rate)
        audio_s = max(len(samples) / max(float(sr), 1.0), 1e-6)
        out = _concat_samples_to_wav([samples], sr, output_path)
        return out, round(synth_s * 1000, 1), round(audio_s, 3), round(synth_s / audio_s, 3)

    def synthesize(self, text: str, output_path: Path) -> Path:
        out, _, _, _ = self.synthesize_with_metrics(text, output_path)
        return out

    def synthesize_stream(
        self,
        token_stream: Iterable[str],
        output_path: Path | None = None,
    ) -> tuple[str, Path | None, dict[str, Any]]:
        """Stream LLM tokens into sentence-by-sentence TTS, timing first audio."""
        tts = self._ensure_loaded()
        t_stream0 = time.perf_counter()
        first_audio_ms: float | None = None
        total_synth_s = 0.0
        total_audio_s = 0.0
        all_chunks: list[list[float]] = []
        sentences: list[str] = []
        sr = 22050

        for sentence in split_sentences(token_stream):
            sentences.append(sentence)
            t0 = time.perf_counter()
            audio = tts.generate(sentence, sid=0, speed=self.speed)
            synth_s = max(time.perf_counter() - t0, 1e-6)
            samples = list(audio.samples)
            sr = int(audio.sample_rate)
            audio_s = max(len(samples) / max(float(sr), 1.0), 1e-6)
            if first_audio_ms is None:
                first_audio_ms = round((time.perf_counter() - t_stream0) * 1000, 1)
            total_synth_s += synth_s
            total_audio_s += audio_s
            all_chunks.append(samples)

        out_path = _concat_samples_to_wav(all_chunks, sr, output_path) if output_path else None
        tts_rtf = round(total_synth_s / max(total_audio_s, 1e-6), 3) if total_audio_s > 0 else 0.0
        metrics = {
            "sentences": len(sentences),
            "first_audio_ms": first_audio_ms or 0.0,
            "total_synth_ms": round(total_synth_s * 1000, 1),
            "audio_s": round(total_audio_s, 3),
            "tts_rtf": tts_rtf,
            "sample_rate": sr,
        }
        return " ".join(sentences), out_path, metrics
