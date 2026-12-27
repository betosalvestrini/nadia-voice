"""End-to-end local CPU Voice Orchestrator: VAD -> transient STT -> LLM stream -> TTS."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nadia_voice.pipeline import VoiceTurnMetrics, evaluate_voice_loop_gate
from nadia_voice.stt_worker import SubprocessSttWorker
from nadia_voice.tts import PiperOnnxTts
from nadia_voice.vad import SileroVadGatekeeper


def _stream_openai_tokens(
    llm_base_url: str,
    user_text: str,
    model_id: str = "local",
    max_tokens: int = 96,
    system_prompt: str = "Reply clearly and concisely in 1 to 2 short sentences for voice output.",
    timeout_s: float = 120.0,
    web_search: bool | None = None,
    assistant_tools: bool | None = None,
) -> Iterator[str]:
    import httpx

    url = f"{llm_base_url.rstrip('/')}/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if web_search is not None:
        payload["web_search"] = web_search
    if assistant_tools is not None:
        payload["assistant_tools"] = assistant_tools
    with httpx.stream("POST", url, json=payload, timeout=timeout_s) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            obj = json.loads(raw)
            delta = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
            if delta:
                yield str(delta)


class LocalVoiceOrchestrator:
    """Chains Silero VAD, zero-residency STT subprocess, LLM SSE stream, and Piper TTS."""

    def __init__(
        self,
        vad: SileroVadGatekeeper,
        stt: SubprocessSttWorker,
        tts: PiperOnnxTts,
        llm_base_url: str = "http://127.0.0.1:8080",
        model_id: str = "local",
        budget_gb: float = 7.5,
    ) -> None:
        self.vad = vad
        self.stt = stt
        self.tts = tts
        self.llm_base_url = llm_base_url
        self.model_id = model_id
        self.budget_gb = budget_gb

    def run_turn_detailed(
        self,
        audio_path: Path,
        output_wav_path: Path,
        max_tokens: int = 96,
        web_search: bool | None = None,
        assistant_tools: bool | None = None,
    ) -> dict[str, Any]:
        import psutil

        t_turn0 = time.perf_counter()
        vad_info = self.vad.detect_speech_wav(Path(audio_path))
        if not vad_info["has_speech"]:
            return {
                "speech_detected": False,
                "vad": vad_info,
                "transcript": "",
                "reply": "",
                "output_wav": None,
                "metrics": {
                    "first_audio_ms": 0.0,
                    "llm_to_first_audio_ms": 0.0,
                    "stt_rtf": 0.0,
                    "tts_rtf": 0.0,
                    "peak_total_ram_gb": round(
                        psutil.Process(os.getpid()).memory_info().rss / (1024**3), 3
                    ),
                },
                "gate": None,
            }

        transcript, stt_metrics = self.stt.transcribe_with_metrics(Path(audio_path))
        t_llm0 = time.perf_counter()
        token_gen = _stream_openai_tokens(
            self.llm_base_url,
            transcript,
            model_id=self.model_id,
            max_tokens=max_tokens,
            web_search=web_search,
            assistant_tools=assistant_tools,
        )
        reply_text, wav_out, tts_metrics = self.tts.synthesize_stream(
            token_gen, output_path=Path(output_wav_path)
        )
        llm_to_first_audio_ms = round(float(tts_metrics["first_audio_ms"]), 1)
        total_first_audio_ms = round(
            (time.perf_counter() - t_turn0) * 1000
            - max((time.perf_counter() - t_llm0) * 1000 - llm_to_first_audio_ms, 0.0),
            1,
        )
        proc_rss_gb = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        stt_peak_gb = float(stt_metrics.get("transient_ram_mb", 0.0)) / 1024.0
        peak_ram_gb = round(proc_rss_gb + stt_peak_gb, 3)

        gate = evaluate_voice_loop_gate(
            stt_id=str(stt_metrics.get("engine", "moonshine")),
            tts_id="piper-lessac",
            first_audio_ms=llm_to_first_audio_ms,
            stt_rtf=float(stt_metrics.get("stt_rtf", 0.0)),
            tts_rtf=float(tts_metrics.get("tts_rtf", 0.0)),
            peak_total_ram_gb=peak_ram_gb,
            budget_gb=self.budget_gb,
        )
        return {
            "speech_detected": True,
            "vad": vad_info,
            "transcript": transcript,
            "reply": reply_text,
            "output_wav": str(wav_out) if wav_out else None,
            "metrics": {
                "first_audio_ms": llm_to_first_audio_ms,
                "end_to_end_first_audio_ms": total_first_audio_ms,
                "stt_rtf": float(stt_metrics.get("stt_rtf", 0.0)),
                "tts_rtf": float(tts_metrics.get("tts_rtf", 0.0)),
                "stt_transient_ram_mb": stt_metrics.get("transient_ram_mb", 0.0),
                "stt_leaked_ram_mb": stt_metrics.get("leaked_ram_mb", 0.0),
                "peak_total_ram_gb": peak_ram_gb,
                "sentences": tts_metrics.get("sentences", 0),
                "audio_s": tts_metrics.get("audio_s", 0.0),
            },
            "gate": gate.model_dump(mode="json"),
        }

    def run_turn(self, audio_path: Path) -> tuple[str, VoiceTurnMetrics]:
        tmp_out = Path(audio_path).with_suffix(".reply.wav")
        res = self.run_turn_detailed(audio_path, tmp_out)
        m = res["metrics"]
        return str(res["reply"]), VoiceTurnMetrics(
            first_audio_ms=float(m["first_audio_ms"]),
            stt_rtf=float(m["stt_rtf"]),
            tts_rtf=float(m["tts_rtf"]),
            peak_total_ram_gb=float(m["peak_total_ram_gb"]),
        )
