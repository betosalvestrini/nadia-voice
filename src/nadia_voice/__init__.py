"""N.A.D.I.A. Layer 6 (Service 6): On-Demand CPU-First Voice Pipeline."""

from nadia_voice.models import SIDECAR_SPECS, VoiceSidecarManager, default_sidecars_dir
from nadia_voice.orchestrator import LocalVoiceOrchestrator
from nadia_voice.pipeline import (
    SttWorker,
    TtsSynthesizer,
    VadGatekeeper,
    VoiceLoopGateResult,
    VoiceOrchestrator,
    VoicePipelineConfig,
    VoiceTurnMetrics,
    evaluate_voice_loop_gate,
)
from nadia_voice.stt_worker import SubprocessSttWorker, run_stt_in_process
from nadia_voice.tts import PiperOnnxTts, split_sentences
from nadia_voice.vad import SileroVadGatekeeper, read_wav_mono_f32

__version__ = "0.3.0"

__all__ = [
    "SIDECAR_SPECS",
    "LocalVoiceOrchestrator",
    "PiperOnnxTts",
    "SileroVadGatekeeper",
    "SttWorker",
    "SubprocessSttWorker",
    "TtsSynthesizer",
    "VadGatekeeper",
    "VoiceLoopGateResult",
    "VoiceOrchestrator",
    "VoicePipelineConfig",
    "VoiceSidecarManager",
    "VoiceTurnMetrics",
    "default_sidecars_dir",
    "evaluate_voice_loop_gate",
    "read_wav_mono_f32",
    "run_stt_in_process",
    "split_sentences",
]
