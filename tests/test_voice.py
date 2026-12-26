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


def test_split_sentences_and_vad_silence_vs_speech(tmp_path) -> None:
    import wave

    import numpy as np

    from nadia_voice import SileroVadGatekeeper, split_sentences

    tokens = ["Hello ", "world! ", "How are ", "you today? ", "Fine."]
    assert list(split_sentences(tokens)) == ["Hello world!", "How are you today?", "Fine."]

    # Silence WAV
    silent_wav = tmp_path / "silence.wav"
    with wave.open(str(silent_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.zeros(16000, dtype=np.int16).tobytes())

    # Active tone WAV
    speech_wav = tmp_path / "tone.wav"
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    sig = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)
    with wave.open(str(speech_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(sig.tobytes())

    vad = SileroVadGatekeeper(model_path=None)
    assert vad.detect_speech_wav(silent_wav)["has_speech"] is False
    assert vad.detect_speech_wav(speech_wav)["has_speech"] is True
    assert vad.has_speech(sig.tobytes(), 16000) is True
    assert vad.has_speech(np.zeros(1024, dtype=np.int16).tobytes(), 16000) is False
