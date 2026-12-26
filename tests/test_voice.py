"""Unit tests for nadia-voice."""

from __future__ import annotations

from nadia_voice import VoicePipelineConfig, evaluate_voice_loop_gate


def test_voice_config_and_gate() -> None:
    cfg = VoicePipelineConfig()
    assert cfg.unload_stt_between_turns is True
    assert evaluate_voice_loop_gate("tstt", "chotu-tts", 420.0, 0.3, 0.02, 1.5, 2.5).overall_pass
    assert not evaluate_voice_loop_gate(
        "slow", "slow", 1500.0, 1.1, 0.2, 3.0, 2.5
    ).overall_pass
