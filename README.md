<p align="center">
  <img src="assets/logo.jpg" alt="nadia-voice Pixel-Art Shiba Inu Logo" width="180" />
</p>

# nadia-voice

**N.A.D.I.A. Layer 6 (Service 6) — On-Demand CPU-First Voice Interaction**

Contracts and Gate 6 evaluator for building voice-enabled assistants that fit inside **4–16 GB RAM** by pairing lightweight always-on `silero-vad` with on-demand STT (`tstt`, `whisper.cpp`, `Moonshine`, `Faster Whisper`, `VibeVoice`) and streaming sentence-by-sentence TTS (`Chotu-TTS`, `Paradee`, `Piper`, `Pocket TTS`, `speech.cpp`).

Part of the [N.A.D.I.A.](https://github.com/betosalvestrini/NADIA) ecosystem — **100% standalone (`pydantic` only)**.

## Install

```bash
pip install git+https://github.com/betosalvestrini/nadia-voice.git
# Or for local development:
pip install -e ".[dev]"
```

## Quickstart (Embed in Any Voice Assistant or Mascot UI)

```python
from nadia_voice import (
    VoicePipelineConfig,
    evaluate_voice_loop_gate,
)

# 1. Define a RAM-safe CPU-first voice configuration
cfg = VoicePipelineConfig(
    vad_id="silero-vad",
    stt_id="tstt",
    tts_id="chotu-tts",
    unload_stt_between_turns=True,   # Reclaim STT RAM when idle
    stream_sentence_tts=True,        # Begin audio before full LLM response finishes
    max_first_audio_ms=1000.0,
)
print(cfg)

# 2. Validate real-time speed, latency & memory budget (Gate 6)
gate = evaluate_voice_loop_gate(
    stt_id=cfg.stt_id,
    tts_id=cfg.tts_id,
    first_audio_ms=650.0,
    stt_rtf=0.35,
    tts_rtf=0.22,
    peak_total_ram_gb=2.1,
    budget_gb=2.5,
)
print("Gate 6 pass:", gate.overall_pass, gate.notes)
```

Implement the `VadGatekeeper`, `SttWorker`, and `TtsSynthesizer` protocols to plug in your preferred audio engine and coordinate turns with `VoiceOrchestrator`.

## Key Public API

| Symbol | Purpose |
| :--- | :--- |
| `VoicePipelineConfig` | VAD/STT/TTS selection, STT unloading policy, streaming TTS & latency floor |
| `VadGatekeeper` / `SttWorker` / `TtsSynthesizer` | Pluggable Python `Protocol` contracts for voice engines |
| `VoiceOrchestrator` | Turn coordinator interface |
| `VoiceTurnMetrics` | Turn telemetry (`first_audio_ms`, `stt_rtf`, `tts_rtf`, `peak_total_ram_gb`) |
| `evaluate_voice_loop_gate(...)` | Gate 6 evaluator (latency, real-time factor `< 1.0`, and RAM budget) |

## Ecosystem

| Layer | Repository | Role |
| :--- | :--- | :--- |
| Layer 1 | [nadia-profiler](https://github.com/betosalvestrini/nadia-profiler) | Hardware probe & memory governor |
| Layer 2 | [nadia-router](https://github.com/betosalvestrini/nadia-router) | CPU/GPU/NPU execution dispatcher |
| Layer 3 | [nadia-compute](https://github.com/betosalvestrini/nadia-compute) | Backend adapters & prebuilt installer |
| Layer 4 | [nadia-memory](https://github.com/betosalvestrini/nadia-memory) | `mmap`/`mlock`/MoE residency & reservations |
| Layer 5 | [nadia-vision](https://github.com/betosalvestrini/nadia-vision) | Zero-residency optical OCR recall |
| Layer 6 | **nadia-voice** (this repo) | On-demand VAD/STT/TTS voice contracts |
| Orchestrator | [NADIA](https://github.com/betosalvestrini/NADIA) | CLI, catalogs, web search, gateway |

## Hardware-Tiered Sidecars (`4gb` Default Preserved)

`select_voice_profile(ram_tier)` chooses local `sherpa-onnx` models matched to system RAM while keeping **`4gb` minimal defaults unchanged**:

| RAM Tier | Default STT | Default TTS | Residency |
| :--- | :--- | :--- | :--- |
| **`4gb`** *(default)* | `moonshine-tiny` (INT8) | `piper-lessac` (`16 kHz` INT8) | Transient subprocess (`0 MB` retained) |
| **`8gb`** | `whisper-base` (INT8) | `piper-kristin-medium` (`22.05 kHz` INT8) | Transient subprocess (`0 MB` retained) |
| **`12-16gb` / `16gb+`** | `parakeet-tdt-0.6b-v3` (INT8) | `kokoro-onnx` (`24 kHz` full G2P, `0` OOV) | Opt-in warm STT (`WarmSttWorker`) + mic cleanup + streaming playback |

Install optional full-G2P Kokoro support with `pip install "nadia-voice[kokoro]"`. Additional exports: `SherpaOnnxTts` (`kokoro_onnx` / `kokoro` / `vits`; `PiperOnnxTts` retained as alias), `WarmSttWorker`, `StreamingAudioPlayer`, `preprocess_mic_pcm`, `normalize_pcm16_wav`, `normalize_text_for_speech`, `clean_for_speech`, `record_push_to_talk`, and `play_wav`.

## Test

```bash
ruff check src tests
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
