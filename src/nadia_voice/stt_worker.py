"""Transient zero-residency STT subprocess worker (Moonshine Tiny / Whisper Tiny ONNX)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from nadia_voice.vad import read_wav_mono_f32


def _find_first(model_dir: Path, patterns: tuple[str, ...]) -> Path:
    for pat in patterns:
        hits = sorted(model_dir.rglob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not find any of {patterns} under {model_dir}")


def infer_stt_engine(model_dir_or_id: str | Path) -> str:
    """Infer sherpa-onnx STT recognizer family from a sidecar id or directory path."""
    name = Path(str(model_dir_or_id)).name.lower()
    if "moonshine" in name:
        return "moonshine"
    if "whisper" in name:
        return "whisper"
    if "parakeet" in name or "nemo" in name:
        if "ctc" in name:
            return "nemo_ctc"
        return "nemo_transducer"
    return "moonshine"


def _create_recognizer(model_dir: Path, engine: str, num_threads: int = 2) -> Any:
    import sherpa_onnx

    resolved_engine = infer_stt_engine(model_dir) if engine == "auto" else engine
    tokens = _find_first(model_dir, ("*tokens.txt", "tokens.txt"))
    if resolved_engine == "moonshine":
        preprocessor = _find_first(model_dir, ("preprocess*.onnx",))
        encoder = _find_first(model_dir, ("encode*.onnx",))
        uncached = _find_first(model_dir, ("uncached_decode*.onnx",))
        cached = _find_first(model_dir, ("cached_decode*.onnx",))
        return sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(preprocessor),
            encoder=str(encoder),
            uncached_decoder=str(uncached),
            cached_decoder=str(cached),
            tokens=str(tokens),
            num_threads=num_threads,
            provider="cpu",
        )
    if resolved_engine == "whisper":
        # Prefer int8 quantized encoder/decoder when both fp32 and int8 are bundled.
        encoder = _find_first(model_dir, ("*encoder.int8.onnx", "*encoder*.onnx"))
        decoder = _find_first(model_dir, ("*decoder.int8.onnx", "*decoder*.onnx"))
        return sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(encoder),
            decoder=str(decoder),
            tokens=str(tokens),
            language="en",
            task="transcribe",
            num_threads=num_threads,
            provider="cpu",
        )
    if resolved_engine == "nemo_transducer":
        encoder = _find_first(model_dir, ("*encoder.int8.onnx", "*encoder*.onnx"))
        decoder = _find_first(model_dir, ("*decoder.int8.onnx", "*decoder*.onnx"))
        joiner = _find_first(model_dir, ("*joiner.int8.onnx", "*joiner*.onnx"))
        return sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            tokens=str(tokens),
            num_threads=num_threads,
            provider="cpu",
            model_type="nemo_transducer",
        )
    if resolved_engine == "nemo_ctc":
        model_onnx = _find_first(model_dir, ("model.int8.onnx", "*.onnx"))
        return sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(model_onnx),
            tokens=str(tokens),
            num_threads=num_threads,
            provider="cpu",
        )
    raise ValueError(
        f"Unsupported STT engine '{engine}'. Use 'moonshine', 'whisper', 'nemo_ctc', "
        "'nemo_transducer', or 'auto'."
    )


def run_stt_in_process(
    wav_path: Path,
    model_dir: Path,
    engine: str = "moonshine",
    num_threads: int = 2,
) -> dict[str, Any]:
    """Run sherpa-onnx offline STT inside current process (invoked by transient subprocess)."""
    t0 = time.perf_counter()
    samples, sample_rate = read_wav_mono_f32(Path(wav_path))
    audio_s = max(len(samples) / max(float(sample_rate), 1.0), 1e-6)
    recognizer = _create_recognizer(Path(model_dir), engine=engine, num_threads=num_threads)
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, samples)
    recognizer.decode_stream(stream)
    text = str(stream.result.text).strip()
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    return {
        "engine": engine,
        "text": text,
        "audio_s": round(audio_s, 3),
        "elapsed_s": round(elapsed_s, 3),
        "rtf": round(elapsed_s / audio_s, 3),
    }


def _rss_mb(pid: int) -> float:
    import psutil

    total = 0
    try:
        proc = psutil.Process(pid)
        total += proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
    except psutil.Error:
        pass
    return total / (1024**2)


class SubprocessSttWorker:
    """Zero-residency STT worker spawning a fresh subprocess per turn (0 MB retained)."""

    def __init__(
        self,
        model_dir: Path,
        engine: str = "moonshine",
        num_threads: int = 2,
        timeout_s: float = 60.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.engine = engine
        self.num_threads = num_threads
        self.timeout_s = timeout_s
        self.last_metrics: dict[str, Any] = {}

    def transcribe_with_metrics(self, audio_path: Path) -> tuple[str, dict[str, Any]]:
        import psutil

        wav = Path(audio_path)
        if not wav.is_file():
            raise FileNotFoundError(f"Audio WAV file not found: {wav}")

        parent_before_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
        cmd = [
            sys.executable,
            "-m",
            "nadia_voice.stt_worker",
            str(wav),
            "--model-dir",
            str(self.model_dir),
            "--engine",
            self.engine,
            "--threads",
            str(self.num_threads),
        ]
        env = dict(os.environ)
        src_root = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        if src_root not in existing_pp:
            env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        peak_child_mb = 0.0
        t0 = time.perf_counter()
        while proc.poll() is None:
            peak_child_mb = max(peak_child_mb, _rss_mb(proc.pid))
            if (time.perf_counter() - t0) > self.timeout_s:
                proc.kill()
                raise TimeoutError(f"STT subprocess timed out after {self.timeout_s:.1f}s")
            time.sleep(0.015)

        stdout, stderr = proc.communicate(timeout=5)
        if proc.returncode != 0:
            raise RuntimeError(
                f"STT subprocess failed ({proc.returncode}): {stderr.strip()[-400:]}"
            )
        payload = json.loads(stdout.strip())
        parent_after_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
        metrics = {
            "engine": payload.get("engine", self.engine),
            "audio_s": payload.get("audio_s", 0.0),
            "elapsed_s": payload.get("elapsed_s", 0.0),
            "stt_rtf": payload.get("rtf", 0.0),
            "transient_ram_mb": round(peak_child_mb, 2),
            "leaked_ram_mb": round(max(parent_after_mb - parent_before_mb, 0.0), 2),
        }
        self.last_metrics = metrics
        return str(payload.get("text", "")), metrics

    def transcribe(self, audio_path: Path) -> str:
        text, _ = self.transcribe_with_metrics(audio_path)
        return text


class WarmSttWorker:
    """In-process warm STT worker for low-latency interactive chat on >= 8 GB hosts."""

    def __init__(
        self,
        model_dir: Path,
        engine: str = "auto",
        num_threads: int = 2,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.engine = infer_stt_engine(self.model_dir) if engine == "auto" else engine
        self.num_threads = num_threads
        self._recognizer: Any = None
        self.last_metrics: dict[str, Any] = {}

    def _ensure_loaded(self) -> Any:
        if self._recognizer is None:
            self._recognizer = _create_recognizer(
                self.model_dir, engine=self.engine, num_threads=self.num_threads
            )
        return self._recognizer

    def transcribe_with_metrics(self, audio_path: Path) -> tuple[str, dict[str, Any]]:
        import psutil

        wav = Path(audio_path)
        if not wav.is_file():
            raise FileNotFoundError(f"Audio WAV file not found: {wav}")
        t0 = time.perf_counter()
        rec = self._ensure_loaded()
        samples, sample_rate = read_wav_mono_f32(wav)
        audio_s = max(len(samples) / max(float(sample_rate), 1.0), 1e-6)
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples)
        rec.decode_stream(stream)
        text = str(stream.result.text).strip()
        elapsed_s = max(time.perf_counter() - t0, 1e-6)
        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
        metrics = {
            "engine": self.engine,
            "audio_s": round(audio_s, 3),
            "elapsed_s": round(elapsed_s, 3),
            "stt_rtf": round(elapsed_s / audio_s, 3),
            "transient_ram_mb": round(rss_mb, 2),
            "leaked_ram_mb": 0.0,
            "warm": True,
        }
        self.last_metrics = metrics
        return text, metrics

    def transcribe(self, audio_path: Path) -> str:
        text, _ = self.transcribe_with_metrics(audio_path)
        return text


def _main() -> None:
    parser = argparse.ArgumentParser(description="N.A.D.I.A. transient STT worker subprocess")
    parser.add_argument("wav_path", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "moonshine", "whisper", "nemo_ctc", "nemo_transducer"],
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    out = run_stt_in_process(
        args.wav_path,
        model_dir=args.model_dir,
        engine=args.engine,
        num_threads=args.threads,
    )
    print(json.dumps(out))


if __name__ == "__main__":
    _main()
