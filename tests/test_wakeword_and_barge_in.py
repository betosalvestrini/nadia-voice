"""Tests for Phase 12 optional wake-word & live barge-in contracts."""

from __future__ import annotations

from nadia_voice.wakeword import BargeInController, WakeWordConfig, WakeWordDetector


def test_wakeword_disabled_and_transcript_fallback() -> None:
    det_off = WakeWordDetector(WakeWordConfig(enabled=False))
    assert det_off.check_transcript("hey mochi turn on lights").detected is False
    assert det_off.process_pcm_frame([0.0] * 160).detected is False

    det_on = WakeWordDetector(WakeWordConfig(enabled=True, phrase="hey mochi"))
    hit = det_on.check_transcript("Hey Mochi, what time is it?")
    assert hit.detected is True
    assert hit.backend == "transcript_fallback"
    assert det_on.check_transcript("unrelated phrase").detected is False


def test_barge_in_controller_debounce() -> None:
    ctrl = BargeInController(enabled=True, rms_threshold=0.06, min_frames=2)
    assert ctrl.should_interrupt(is_speaking=False, mic_rms=0.2) is False
    assert ctrl.should_interrupt(is_speaking=True, mic_rms=0.08) is False
    assert ctrl.should_interrupt(is_speaking=True, mic_rms=0.09) is True
    assert ctrl.should_interrupt(is_speaking=True, mic_rms=0.01) is False
