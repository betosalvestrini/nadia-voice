"""Streaming sentence-level Piper VITS ONNX TTS via sherpa-onnx."""

from __future__ import annotations

import io
import queue
import re
import threading
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from nadia_voice.speech_norm import normalize_text_for_speech

_SENTENCE_END_RE = re.compile(r"([.!?]+[\"'”’)]*\s+|\n+)")

# Verified Kokoro IPA entries for common words/names absent from lexicon-us/gb-en.txt.
_KOKORO_EXTRA_LEXICON: dict[str, str] = {
    "nadia": "n ˈ ɑ d i ə",
    "kilometers": "k ə l ˈ ɑ m ə ɾ ə ɹ z",
    "kilometres": "k ə l ˈ ɑ m ə ɾ ə ɹ z",
    "pugh": "p j ˈ u",
    "pugh's": "p j ˈ u z",
    "gigabytes": "ɡ ˈ ɪ ɡ ə b ˌ I t s",
    "megabytes": "m ˈ ɛ ɡ ə b ˌ I t s",
    "kilobytes": "k ˈ ɪ l ə b ˌ I t s",
    "milliseconds": "m ˈ ɪ l ɪ s ˌ ɛ k ə n d z",
    "kilohertz": "k ˈ ɪ l ə h ˌ ɜ ɹ t s",
    "thunderbolts": "θ ˈ ʌ n d ə ɹ b ˌ O l t s",
    "yelena": "j ə l ˈ ɛ n ə",
    "belova": "b ə l ˈ O v ə",
    "hawkeye": "h ˈ ɔ k ˌ I",
    "midsommar": "m ˈ ɪ d s ˌ ɑ m ə ɹ",
    "shiba": "ʃ ˈ i b ə",
    "inu": "ˈ i n u",
    "ollama": "O l ˈ ɑ m ə",
    "movies": "m ˈ u v i z",
    "episodes": "ˈ ɛ p ə s ˌ O d z",
    "today's": "t ə d ˈ A z",
}


def _ensure_kokoro_extra_lexicon(model_dir: Path, tokens_path: Path) -> Path | None:
    """Write validated supplement IPA entries using only phonemes present in tokens.txt."""
    try:
        valid_tokens = {
            ln.split(" ", 1)[0].strip()
            for ln in tokens_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        lines: list[str] = []
        for word, ipa in _KOKORO_EXTRA_LEXICON.items():
            phones = ipa.split()
            if all(p in valid_tokens for p in phones):
                lines.append(f"{word} {ipa}")
        if not lines:
            return None
        out = model_dir / "lexicon-nadia-extra.txt"
        content = "\n".join(lines) + "\n"
        if not out.is_file() or out.read_text(encoding="utf-8") != content:
            out.write_text(content, encoding="utf-8")
        return out
    except OSError:
        return None


def clean_for_speech(text: str) -> str:
    """Clean markdown and expand numbers, units, times & acronyms so TTS reads naturally."""
    return normalize_text_for_speech(text)


_CLAUSE_END_RE = re.compile(r"([,;:]\s+)")


def split_sentences(
    token_stream: Iterable[str],
    min_chars: int = 8,
    early_first_clause: bool = False,
    first_chunk_max_chars: int = 44,
    clause_min_chars: int = 14,
    clause_trigger_len: int = 20,
    first_chunk_min_cut: int = 22,
) -> Iterator[str]:
    """Incrementally group streamed LLM tokens into speakable sentences (or early 1st phrase)."""
    buf = ""
    emitted_any = False
    for chunk in token_stream:
        if not chunk:
            continue
        buf += chunk
        while True:
            if early_first_clause and not emitted_any:
                if len(buf) >= clause_trigger_len:
                    cm = _CLAUSE_END_RE.search(buf, pos=min(clause_min_chars, len(buf)))
                    if cm:
                        cut = cm.end()
                        candidate = buf[:cut].strip()
                        if candidate:
                            buf = buf[cut:]
                            emitted_any = True
                            yield candidate
                            continue
                if len(buf) >= first_chunk_max_chars:
                    cut = len(buf) if buf[-1].isspace() else buf.rfind(" ")
                    if cut >= first_chunk_min_cut:
                        candidate = buf[:cut].strip()
                        if candidate:
                            buf = buf[cut:].lstrip()
                            emitted_any = True
                            yield candidate
                            continue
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
                emitted_any = True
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


def detect_tts_engine(model_dir: Path) -> str:
    """Auto-detect whether a local TTS directory is kokoro-onnx, sherpa Kokoro, or Piper VITS."""
    d = Path(model_dir)
    if any(d.rglob("voices-v1.0.bin")):
        return "kokoro_onnx"
    if any(d.rglob("voices.bin")):
        return "kokoro"
    return "vits"


class SherpaOnnxTts:
    """CPU-first ONNX TTS supporting kokoro-onnx (full G2P), sherpa Kokoro, and Piper VITS."""

    def __init__(
        self,
        model_dir: Path,
        num_threads: int = 2,
        speed: float = 1.0,
        speaker_id: int = 0,
        engine: str = "auto",
        voice: str = "af_heart",
        warmup: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.num_threads = num_threads
        self.speed = speed
        self.speaker_id = speaker_id
        self.voice = voice
        self.warmup = warmup
        self.engine = detect_tts_engine(self.model_dir) if engine == "auto" else engine
        self._tts: Any = None
        self._warmed_up: bool = False

    def warmup_session(self) -> None:
        """Run a tiny 1-word silent synthesis once so ONNX JIT does not penalize turn 1."""
        if self._warmed_up:
            return
        self._ensure_loaded()
        try:
            self._generate_raw("Hi.")
        except Exception:
            pass
        self._warmed_up = True

    def _ensure_loaded(self) -> Any:
        if self._tts is not None:
            return self._tts
        if self.engine == "kokoro_onnx":
            import logging

            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            onnx_files = sorted(self.model_dir.rglob("*.int8.onnx")) or sorted(
                self.model_dir.rglob("*.onnx")
            )
            voices_files = sorted(self.model_dir.rglob("voices*.bin"))
            if not onnx_files or not voices_files:
                raise FileNotFoundError(
                    f"kokoro-onnx requires .onnx and voices*.bin under {self.model_dir}"
                )
            # Silence harmless onnxruntime-qnn fallback warning on CPU-only Kokoro session.
            logging.getLogger("kokoro_onnx").setLevel(logging.ERROR)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = min(max(self.num_threads, 4), 6)
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.log_severity_level = 3
            session = ort.InferenceSession(
                str(onnx_files[0]), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tts = Kokoro.from_session(session, str(voices_files[0]))
            if self.warmup and not self._warmed_up:
                self._warmed_up = True
                try:
                    self._tts.create("Hi.", voice=self.voice, speed=self.speed, lang="en-us")
                except Exception:
                    pass
            return self._tts
        import sherpa_onnx

        onnx_files = sorted(self.model_dir.rglob("*.int8.onnx")) or sorted(
            self.model_dir.rglob("*.onnx")
        )
        if not onnx_files:
            raise FileNotFoundError(f"No .onnx voice model found under {self.model_dir}")
        tokens_files = sorted(self.model_dir.rglob("tokens.txt"))
        if not tokens_files:
            raise FileNotFoundError(f"No tokens.txt found under {self.model_dir}")
        data_dirs = [p for p in self.model_dir.rglob("espeak-ng-data") if p.is_dir()]
        data_dir = str(data_dirs[0]) if data_dirs else ""

        if self.engine == "kokoro":
            voices_files = sorted(self.model_dir.rglob("voices.bin"))
            if not voices_files:
                raise FileNotFoundError(f"No voices.bin found for Kokoro under {self.model_dir}")
            lex_us = sorted(self.model_dir.rglob("lexicon-us-en.txt"))
            lex_gb = sorted(self.model_dir.rglob("lexicon-gb-en.txt"))
            lex_any = sorted(self.model_dir.rglob("*lexicon*.txt"))
            lex_parts: list[str] = []
            if lex_us:
                lex_parts.append(str(lex_us[0]))
            if lex_gb:
                lex_parts.append(str(lex_gb[0]))
            if not lex_parts and lex_any:
                lex_parts.append(str(lex_any[0]))
            extra_lex = _ensure_kokoro_extra_lexicon(self.model_dir, tokens_files[0])
            if extra_lex is not None:
                lex_parts.append(str(extra_lex))
            lexicon = ",".join(lex_parts)
            dict_dirs = [
                p for p in self.model_dir.rglob("dict") if p.is_dir() and "espeak" not in p.name
            ]
            dict_dir = str(dict_dirs[0]) if dict_dirs else ""
            kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
                model=str(onnx_files[0]),
                voices=str(voices_files[0]),
                tokens=str(tokens_files[0]),
                lexicon=lexicon,
                data_dir=data_dir,
                dict_dir=dict_dir,
                lang="en",
            )
            model_cfg = sherpa_onnx.OfflineTtsModelConfig(
                kokoro=kokoro_cfg,
                num_threads=self.num_threads,
                provider="cpu",
            )
        else:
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

    def _generate_raw(
        self,
        spoken: str,
        *,
        voice: str | None = None,
        speed: float | None = None,
        speaker_id: int | None = None,
    ) -> tuple[list[float], int]:
        tts = self._ensure_loaded()
        eff_speed = self.speed if speed is None else float(speed)
        if self.engine == "kokoro_onnx":
            eff_voice = self.voice if voice is None else str(voice)
            samples_arr, sr = tts.create(spoken, voice=eff_voice, speed=eff_speed, lang="en-us")
            return list(samples_arr), int(sr)
        eff_sid = self.speaker_id if speaker_id is None else int(speaker_id)
        audio = tts.generate(spoken, sid=eff_sid, speed=eff_speed)
        return list(audio.samples), int(audio.sample_rate)

    def synthesize_with_metrics(
        self,
        text: str,
        output_path: Path,
        *,
        voice: str | None = None,
        speed: float | None = None,
        speaker_id: int | None = None,
    ) -> tuple[Path, float, float, float]:
        """Synthesize text to WAV. Returns (path, synth_ms, audio_s, tts_rtf)."""
        spoken = clean_for_speech(text) or text.strip()
        t0 = time.perf_counter()
        samples, sr = self._generate_raw(spoken, voice=voice, speed=speed, speaker_id=speaker_id)
        synth_s = max(time.perf_counter() - t0, 1e-6)
        audio_s = max(len(samples) / max(float(sr), 1.0), 1e-6)
        out = _concat_samples_to_wav([samples], sr, output_path)
        return out, round(synth_s * 1000, 1), round(audio_s, 3), round(synth_s / audio_s, 3)

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        voice: str | None = None,
        speed: float | None = None,
        speaker_id: int | None = None,
    ) -> Path:
        out, _, _, _ = self.synthesize_with_metrics(
            text, output_path, voice=voice, speed=speed, speaker_id=speaker_id
        )
        return out

    def synthesize_stream(
        self,
        token_stream: Iterable[str],
        output_path: Path | None = None,
        on_chunk: Callable[[list[float], int], None] | None = None,
        *,
        voice: str | None = None,
        speed: float | None = None,
        speaker_id: int | None = None,
    ) -> tuple[str, Path | None, dict[str, Any]]:
        """Stream LLM tokens into sentence-by-sentence TTS, overlapping decode & synth."""
        self._ensure_loaded()
        t_stream0 = time.perf_counter()
        first_audio_ms: float | None = None
        total_synth_s = 0.0
        total_audio_s = 0.0
        all_chunks: list[list[float]] = []
        sentences: list[str] = []
        sr = 24000 if self.engine in {"kokoro", "kokoro_onnx"} else 22050

        if self.engine == "kokoro_onnx":
            split_kwargs = {
                "early_first_clause": True,
                "first_chunk_max_chars": 26,
                "clause_min_chars": 10,
                "clause_trigger_len": 12,
                "first_chunk_min_cut": 14,
            }
        else:
            split_kwargs = {"early_first_clause": True}

        sent_q: queue.Queue[str | None] = queue.Queue(maxsize=4)
        prod_err: list[BaseException] = []

        def _produce() -> None:
            try:
                for sent in split_sentences(token_stream, **split_kwargs):
                    sent_q.put(sent)
            except BaseException as exc:  # pragma: no cover - propagated to caller
                prod_err.append(exc)
            finally:
                sent_q.put(None)

        producer = threading.Thread(target=_produce, name="nadia-tts-producer", daemon=True)
        producer.start()

        while True:
            sentence = sent_q.get()
            if sentence is None:
                break
            sentences.append(sentence)
            spoken = clean_for_speech(sentence)
            if not spoken:
                continue
            t0 = time.perf_counter()
            samples, sr = self._generate_raw(
                spoken, voice=voice, speed=speed, speaker_id=speaker_id
            )
            synth_s = max(time.perf_counter() - t0, 1e-6)
            audio_s = max(len(samples) / max(float(sr), 1.0), 1e-6)
            if first_audio_ms is None:
                first_audio_ms = round((time.perf_counter() - t_stream0) * 1000, 1)
            total_synth_s += synth_s
            total_audio_s += audio_s
            all_chunks.append(samples)
            if on_chunk is not None and samples:
                on_chunk(samples, sr)

        producer.join(timeout=2.0)
        if prod_err:
            raise prod_err[0]

        out_path = _concat_samples_to_wav(all_chunks, sr, output_path) if output_path else None
        tts_rtf = round(total_synth_s / max(total_audio_s, 1e-6), 3) if total_audio_s > 0 else 0.0
        metrics = {
            "engine": self.engine,
            "voice": self.voice if voice is None else str(voice),
            "sentences": len(sentences),
            "first_audio_ms": first_audio_ms or 0.0,
            "total_synth_ms": round(total_synth_s * 1000, 1),
            "audio_s": round(total_audio_s, 3),
            "tts_rtf": tts_rtf,
            "sample_rate": sr,
        }
        return " ".join(sentences), out_path, metrics


# Backward-compatible alias used by NADIA and external callers.
PiperOnnxTts = SherpaOnnxTts
