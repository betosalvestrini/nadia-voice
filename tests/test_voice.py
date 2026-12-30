"""Unit tests for nadia-voice."""

from __future__ import annotations

from pathlib import Path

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


def test_write_pcm16_wav_roundtrip(tmp_path) -> None:
    import numpy as np

    from nadia_voice import read_wav_mono_f32, write_pcm16_wav

    chunk = (np.sin(np.linspace(0, 20, 8000)) * 10000).astype(np.int16).reshape(-1, 1)
    out = write_pcm16_wav([chunk, chunk], tmp_path / "mic_test.wav", sample_rate=16000)
    assert out.is_file()
    samples, sr = read_wav_mono_f32(out)
    assert sr == 16000
    assert len(samples) == 16000


def test_tiered_voice_profiles_and_helpers(tmp_path) -> None:
    import numpy as np

    from nadia_voice import (
        clean_for_speech,
        detect_tts_engine,
        infer_stt_engine,
        normalize_pcm16_wav,
        read_wav_mono_f32,
        select_voice_profile,
        write_pcm16_wav,
    )

    p4 = select_voice_profile("4gb")
    assert p4["stt_id"] == "moonshine-tiny"
    assert p4["tts_id"] == "piper-lessac"
    assert p4["keep_stt_warm"] is False

    p8 = select_voice_profile("8gb")
    assert p8["stt_id"] == "whisper-base"
    assert p8["tts_id"] == "piper-kristin-medium"

    p16 = select_voice_profile("16gb+")
    assert p16["stt_id"] == "parakeet-tdt-0.6b-v3"
    assert p16["stt_engine"] == "nemo_transducer"
    assert p16["tts_id"] in {"kokoro-onnx", "kokoro-en"}
    assert p16["keep_stt_warm"] is True

    assert clean_for_speech("**Hello** [1] — check [Madrid](https://example.com)!") == (
        "Hello, check Madrid!"
    )
    assert clean_for_speech("N.A.D.I.A. knows MCU facts.") == "Nadia knows M C U facts."
    assert infer_stt_engine("sherpa-onnx-whisper-distil-small.en") == "whisper"
    assert infer_stt_engine("sherpa-onnx-moonshine-tiny-en-int8") == "moonshine"
    assert infer_stt_engine("sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8") == "nemo_ctc"
    assert infer_stt_engine("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8") == "nemo_transducer"

    kokoro_dir = tmp_path / "kokoro"
    kokoro_dir.mkdir()
    (kokoro_dir / "voices.bin").write_bytes(b"stub")
    ko_dir = tmp_path / "kokoro_onnx"
    ko_dir.mkdir()
    (ko_dir / "voices-v1.0.bin").write_bytes(b"stub")
    vits_dir = tmp_path / "vits"
    vits_dir.mkdir()
    assert detect_tts_engine(kokoro_dir) == "kokoro"
    assert detect_tts_engine(ko_dir) == "kokoro_onnx"
    assert detect_tts_engine(vits_dir) == "vits"

    quiet = (np.sin(np.linspace(0, 40, 8000)) * 1200).astype(np.int16)
    wav = write_pcm16_wav([quiet], tmp_path / "quiet.wav", sample_rate=16000, normalize=False)
    assert normalize_pcm16_wav(wav, target_peak=0.70) is True
    boosted, _ = read_wav_mono_f32(wav)
    assert float(np.max(np.abs(boosted))) > 0.30


def test_normalize_text_for_speech() -> None:
    from nadia_voice import normalize_text_for_speech

    wx = normalize_text_for_speech(
        "Madrid: 3.9°C (39°F), low -1.1°C, wind 5.2 km/h, 15% chance."
    )
    assert "three point nine degrees Celsius" in wx
    assert "thirty nine degrees Fahrenheit" in wx
    assert "minus one point one degrees Celsius" in wx
    assert "five point two kilometers per hour" in wx
    assert "fifteen percent" in wx

    tm = normalize_text_for_speech("It is Sunday, December 27th, 2026 at 12:44 AM (00:44).")
    assert "twenty seventh" in tm
    assert "twenty twenty six" in tm
    assert "twelve forty four A M" in tm

    money = normalize_text_for_speech("Budget is $48,500.50 or €100 on Disney+ in 2021.")
    assert "forty eight thousand five hundred dollars and fifty cents" in money
    assert "one hundred euros" in money
    assert "Disney Plus" in money
    assert "twenty twenty one" in money

    mcu = normalize_text_for_speech("She starred in *Black Widow* (MCU) and **Thunderbolts**.")
    assert "*" not in mcu
    assert "M C U" in mcu
    assert "B and B" in normalize_text_for_speech("Book a B&B tonight.")


def test_preprocess_mic_pcm_trims_silence_and_click() -> None:
    import numpy as np

    from nadia_voice import preprocess_mic_pcm

    sr = 16000
    sil = np.zeros(int(sr * 0.5), dtype=np.int16)
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
    tone = (np.sin(2 * np.pi * 440 * t) * 2000).astype(np.int16)
    raw = np.concatenate([sil, tone, sil])
    cleaned = preprocess_mic_pcm(raw, sample_rate=sr, trim_tail_click_ms=80)
    assert len(cleaned) < len(raw)
    assert int(np.max(np.abs(cleaned))) > 10000


def test_split_sentences_early_first_phrase_word_boundary() -> None:
    from nadia_voice import split_sentences

    long_no_comma = (
        "Computer memory stores temporary information that running programs need right now "
        "so your laptop stays fast and responsive."
    )
    tokens = [w + " " for w in long_no_comma.split()]
    chunks_early = list(split_sentences(tokens, early_first_clause=True))
    assert len(chunks_early) >= 2
    assert len(chunks_early[0]) <= 50
    # Must not chop any word mid-token.
    assert " ".join(chunks_early).split() == long_no_comma.split()

    chunks_default = list(split_sentences(tokens, early_first_clause=False))
    assert len(chunks_default) == 1
    assert chunks_default[0] == long_no_comma


def test_multivoice_presets_and_gender_resolution(tmp_path: Path) -> None:
    from nadia_voice import (
        KOKORO_VOICES,
        PIPER_VOICES,
        VoiceSidecarManager,
        list_voice_presets,
        resolve_voice_target,
        select_voice_profile,
    )

    # 4 GB defaults stay lightweight; male picks ryan-low.
    assert select_voice_profile("4gb", gender="female")["tts_id"] == "piper-lessac"
    assert select_voice_profile("4gb", gender="male")["tts_id"] == "piper-ryan-low"
    assert select_voice_profile("8gb", gender="female")["tts_id"] == "piper-kristin-medium"
    assert select_voice_profile("8gb", gender="male")["tts_id"] == "piper-ryan-medium"
    assert select_voice_profile("16gb", gender="male")["voice"] == "am_michael"
    assert select_voice_profile("16gb", gender="female")["voice"] == "af_heart"

    mgr = VoiceSidecarManager(sidecars_dir=tmp_path)
    # Create stub Piper male voice directory.
    ryan_dir = tmp_path / "vits-piper-en_US-ryan-low"
    ryan_dir.mkdir()
    (ryan_dir / "model.onnx").write_bytes(b"stub")

    presets = list_voice_presets(mgr, ram_tier="4gb")
    assert len(presets) == len(PIPER_VOICES)
    by_id = {p["id"]: p for p in presets}
    assert by_id["piper-ryan-low"]["installed"] is True
    assert by_id["piper-lessac"]["installed"] is False
    assert by_id["piper-ryan-low"]["gender"] == "male"
    assert by_id["piper-ryan-low"]["extra_ram_mb"] == 0

    # Auto male resolves to installed piper-ryan-low on 4 GB host.
    resolved = resolve_voice_target(mgr, "4gb", voice_id="auto", gender="male")
    assert resolved["tts_dir"] == ryan_dir
    assert resolved["voice"] == "piper-ryan-low"

    # Kokoro presets appear on 16gb tier with 0 extra RAM.
    presets_16 = list_voice_presets(mgr, ram_tier="16gb")
    assert len(presets_16) == len(KOKORO_VOICES) + len(PIPER_VOICES)
    ko_dir = tmp_path / "kokoro-onnx-v1_0"
    ko_dir.mkdir()
    (ko_dir / "kokoro-v1.0.int8.onnx").write_bytes(b"stub")
    (ko_dir / "voices-v1.0.bin").write_bytes(b"stub")
    res_male = resolve_voice_target(mgr, "16gb", voice_id="am_adam", gender="male")
    assert res_male["voice"] == "am_adam"
    assert res_male["gender"] == "male"
    assert res_male["speaker_id"] == 7


def test_kokoro_early_clause_and_zero_reload_voice_override(tmp_path: Path) -> None:
    from nadia_voice import SherpaOnnxTts, split_sentences

    text = "Sure thing, I can check the weather and set a timer for you."
    tokens = [w + " " for w in text.split()]
    chunks = list(
        split_sentences(
            tokens,
            early_first_clause=True,
            first_chunk_max_chars=26,
            clause_min_chars=10,
            clause_trigger_len=12,
            first_chunk_min_cut=14,
        )
    )
    assert len(chunks) >= 2
    assert chunks[0] == "Sure thing,"

    calls: list[str] = []

    class _FakeKokoro:
        def create(self, spoken: str, voice: str, speed: float, lang: str = "en-us"):
            calls.append(f"{voice}:{speed}")
            return [0.0] * 240, 24000

    tts = SherpaOnnxTts(model_dir=tmp_path, engine="kokoro_onnx", voice="af_heart")
    tts._tts = _FakeKokoro()
    _, _, metrics = tts.synthesize_stream(
        ["Hello there, ", "how can I help you today?"],
        voice="am_michael",
        speed=1.1,
    )
    assert metrics["engine"] == "kokoro_onnx"
    assert metrics["voice"] == "am_michael"
    assert all(c == "am_michael:1.1" for c in calls)
    assert len(calls) >= 1
