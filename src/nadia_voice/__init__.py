"""N.A.D.I.A. Layer 6 (Service 6): On-Demand CPU-First Voice Pipeline."""

from nadia_voice.mic import (
    StreamingAudioPlayer,
    normalize_pcm16_wav,
    play_wav,
    preprocess_mic_pcm,
    record_push_to_talk,
    write_pcm16_wav,
)
from nadia_voice.models import (
    KOKORO_VOICES,
    PIPER_VOICES,
    SIDECAR_SPECS,
    VoiceSidecarManager,
    default_sidecars_dir,
    list_voice_presets,
    resolve_voice_target,
    select_voice_profile,
)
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
from nadia_voice.speech_norm import normalize_text_for_speech
from nadia_voice.stt_worker import (
    SubprocessSttWorker,
    WarmSttWorker,
    infer_stt_engine,
    run_stt_in_process,
)
from nadia_voice.tts import (
    PiperOnnxTts,
    SherpaOnnxTts,
    clean_for_speech,
    detect_tts_engine,
    split_sentences,
)
from nadia_voice.vad import SileroVadGatekeeper, read_wav_mono_f32
from nadia_voice.wakeword import (
    BargeInController,
    WakeWordConfig,
    WakeWordDetection,
    WakeWordDetector,
)

__version__ = "0.6.0"

__all__ = [
    "BargeInController",
    "KOKORO_VOICES",
    "PIPER_VOICES",
    "SIDECAR_SPECS",
    "WakeWordConfig",
    "WakeWordDetection",
    "WakeWordDetector",
    "LocalVoiceOrchestrator",
    "PiperOnnxTts",
    "SherpaOnnxTts",
    "SileroVadGatekeeper",
    "StreamingAudioPlayer",
    "SttWorker",
    "SubprocessSttWorker",
    "TtsSynthesizer",
    "VadGatekeeper",
    "VoiceLoopGateResult",
    "VoiceOrchestrator",
    "VoicePipelineConfig",
    "VoiceSidecarManager",
    "VoiceTurnMetrics",
    "WarmSttWorker",
    "clean_for_speech",
    "default_sidecars_dir",
    "detect_tts_engine",
    "evaluate_voice_loop_gate",
    "infer_stt_engine",
    "list_voice_presets",
    "normalize_pcm16_wav",
    "normalize_text_for_speech",
    "play_wav",
    "preprocess_mic_pcm",
    "read_wav_mono_f32",
    "record_push_to_talk",
    "resolve_voice_target",
    "run_stt_in_process",
    "select_voice_profile",
    "split_sentences",
    "write_pcm16_wav",
]
