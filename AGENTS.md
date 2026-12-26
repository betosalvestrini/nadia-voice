# AGENTS.md — nadia-voice

**Layer 6 (Service 6)** of [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA): on-demand CPU-first voice interaction contracts (`silero-vad`, STT, streaming TTS) and Gate 6 evaluator.

- **Dependencies**: `pydantic>=2.7` only (100% standalone, zero coupling to other `nadia-*` packages).
- **Key exports**: `VoicePipelineConfig`, `VoiceTurnMetrics`, `VoiceLoopGateResult`, `VadGatekeeper`, `SttWorker`, `TtsSynthesizer`, `VoiceOrchestrator`, `evaluate_voice_loop_gate`.

## Commands
```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```

## Invariants
- Support unloading STT workers between turns (`unload_stt_between_turns=True`) to fit within 4–8 GB RAM ceilings.
- Gate 6 requires latency (`first_audio_ms <= max_first_audio_ms`), real-time speed (`stt_rtf < 1.0` and `tts_rtf < 1.0`), and memory budget compliance.
