"""Voice I/O contracts (VAD, STT, TTS) and Gate 6 evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


@dataclass(frozen=True)
class VoicePipelineConfig:
    vad_id: str = "silero-vad"
    stt_id: str = "tstt"
    tts_id: str = "chotu-tts"
    unload_stt_between_turns: bool = True
    stream_sentence_tts: bool = True
    max_first_audio_ms: float = 1000.0


@dataclass(frozen=True)
class VoiceTurnMetrics:
    first_audio_ms: float
    stt_rtf: float
    tts_rtf: float
    peak_total_ram_gb: float


class VoiceLoopGateResult(BaseModel):
    stt_id: str
    tts_id: str
    first_audio_ms: float
    stt_rtf: float
    tts_rtf: float
    peak_total_ram_gb: float
    budget_gb: float
    max_first_audio_ms: float = 1000.0
    passed_latency: bool
    passed_realtime: bool
    passed_memory_budget: bool
    overall_pass: bool
    notes: list[str] = []


def evaluate_voice_loop_gate(
    stt_id: str,
    tts_id: str,
    first_audio_ms: float,
    stt_rtf: float,
    tts_rtf: float,
    peak_total_ram_gb: float,
    budget_gb: float,
    max_first_audio_ms: float = 1000.0,
) -> VoiceLoopGateResult:
    passed_latency = first_audio_ms <= max_first_audio_ms
    passed_rt = stt_rtf < 1.0 and tts_rtf < 1.0
    passed_mem = peak_total_ram_gb <= budget_gb
    notes: list[str] = []
    if not passed_latency:
        notes.append(
            f"First-audio latency {first_audio_ms:.0f} ms exceeded "
            f"{max_first_audio_ms:.0f} ms target."
        )
    if not passed_rt:
        notes.append(
            f"Voice loop not faster than real time (stt_rtf={stt_rtf:.2f}, tts_rtf={tts_rtf:.2f})."
        )
    if not passed_mem:
        notes.append(
            f"Peak voice+LLM RAM ({peak_total_ram_gb:.2f} GB) exceeded budget ({budget_gb:.2f} GB)."
        )
    return VoiceLoopGateResult(
        stt_id=stt_id,
        tts_id=tts_id,
        first_audio_ms=round(first_audio_ms, 1),
        stt_rtf=round(stt_rtf, 3),
        tts_rtf=round(tts_rtf, 3),
        peak_total_ram_gb=round(peak_total_ram_gb, 2),
        budget_gb=round(budget_gb, 2),
        max_first_audio_ms=max_first_audio_ms,
        passed_latency=passed_latency,
        passed_realtime=passed_rt,
        passed_memory_budget=passed_mem,
        overall_pass=passed_latency and passed_rt and passed_mem,
        notes=notes,
    )


class VadGatekeeper(Protocol):
    def has_speech(self, pcm_frame: bytes, sample_rate: int = 16000) -> bool: ...


class SttWorker(Protocol):
    def transcribe(self, audio_path: Path) -> str: ...


class TtsSynthesizer(Protocol):
    def synthesize(self, text: str, output_path: Path) -> Path: ...


class VoiceOrchestrator(Protocol):
    def run_turn(self, audio_path: Path) -> tuple[str, VoiceTurnMetrics]: ...
