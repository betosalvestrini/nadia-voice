"""Download and resolve compact ONNX voice sidecars under ~/.nadia/sidecars/."""

from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
MOONSHINE_TINY_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-moonshine-tiny-en-int8.tar.bz2"
)
WHISPER_TINY_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-tiny.en.tar.bz2"
)
WHISPER_BASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-base.en.tar.bz2"
)
WHISPER_DISTIL_SMALL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-distil-small.en.tar.bz2"
)
WHISPER_SMALL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-whisper-small.en.tar.bz2"
)
MOONSHINE_BASE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-moonshine-base-en-int8.tar.bz2"
)
PARAKEET_TDT_110M_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8.tar.bz2"
)
PARAKEET_TDT_06B_V3_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"
)
KOKORO_ONNX_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.int8.onnx"
)
KOKORO_ONNX_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)
PIPER_LESSAC_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-lessac-low-int8.tar.bz2"
)
PIPER_KRISTIN_MEDIUM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-kristin-medium-int8.tar.bz2"
)
PIPER_AMY_MEDIUM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-amy-medium.tar.bz2"
)
PIPER_RYAN_LOW_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-ryan-low.tar.bz2"
)
PIPER_ALAN_LOW_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_GB-alan-low.tar.bz2"
)
PIPER_RYAN_MEDIUM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-ryan-medium.tar.bz2"
)
PIPER_JOE_MEDIUM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-joe-medium.tar.bz2"
)
PIPER_ALAN_MEDIUM_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_GB-alan-medium.tar.bz2"
)
KOKORO_EN_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "kokoro-int8-multi-lang-v1_0.tar.bz2"
)
PIPER_LEXICON_EN_US_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt"
)

SIDECAR_SPECS: dict[str, dict[str, Any]] = {
    "silero-vad": {
        "url": SILERO_VAD_URL,
        "archive": False,
        "filename": "silero_vad.onnx",
        "kind": "vad",
        "min_tier": "4gb",
    },
    # --- 4 GB defaults (unchanged) ---
    "moonshine-tiny": {
        "url": MOONSHINE_TINY_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-moonshine-tiny-en-int8",
        "kind": "stt",
        "engine": "moonshine",
        "min_tier": "4gb",
    },
    "whisper-tiny": {
        "url": WHISPER_TINY_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-whisper-tiny.en",
        "kind": "stt",
        "engine": "whisper",
        "min_tier": "4gb",
    },
    "piper-lessac": {
        "url": PIPER_LESSAC_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-lessac-low-int8",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "4gb",
        "gender": "female",
        "accent": "en-US",
        "disk_mb": 16,
    },
    "piper-ryan-low": {
        "url": PIPER_RYAN_LOW_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-ryan-low",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "4gb",
        "gender": "male",
        "accent": "en-US",
        "disk_mb": 20,
    },
    "piper-alan-low": {
        "url": PIPER_ALAN_LOW_URL,
        "archive": True,
        "dir_name": "vits-piper-en_GB-alan-low",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "4gb",
        "gender": "male",
        "accent": "en-GB",
        "disk_mb": 20,
    },
    # --- Upgraded STT sidecars (8 GB / 16 GB+) ---
    "moonshine-base": {
        "url": MOONSHINE_BASE_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-moonshine-base-en-int8",
        "kind": "stt",
        "engine": "moonshine",
        "min_tier": "8gb",
    },
    "whisper-base": {
        "url": WHISPER_BASE_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-whisper-base.en",
        "kind": "stt",
        "engine": "whisper",
        "min_tier": "8gb",
    },
    "parakeet-tdt-110m": {
        "url": PARAKEET_TDT_110M_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-nemo-parakeet_tdt_ctc_110m-en-36000-int8",
        "kind": "stt",
        "engine": "nemo_ctc",
        "min_tier": "8gb",
    },
    "whisper-distil-small": {
        "url": WHISPER_DISTIL_SMALL_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-whisper-distil-small.en",
        "kind": "stt",
        "engine": "whisper",
        "min_tier": "12-16gb",
    },
    "whisper-small": {
        "url": WHISPER_SMALL_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-whisper-small.en",
        "kind": "stt",
        "engine": "whisper",
        "min_tier": "16gb+",
    },
    "parakeet-tdt-0.6b-v3": {
        "url": PARAKEET_TDT_06B_V3_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        "kind": "stt",
        "engine": "nemo_transducer",
        "min_tier": "12-16gb",
    },
    # --- Upgraded Natural TTS sidecars (8 GB / 16 GB+) ---
    "piper-kristin-medium": {
        "url": PIPER_KRISTIN_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-kristin-medium-int8",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
        "gender": "female",
        "accent": "en-US",
        "disk_mb": 22,
    },
    "piper-amy-medium": {
        "url": PIPER_AMY_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-amy-medium",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
        "gender": "female",
        "accent": "en-US",
        "disk_mb": 63,
    },
    "piper-ryan-medium": {
        "url": PIPER_RYAN_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-ryan-medium",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
        "gender": "male",
        "accent": "en-US",
        "disk_mb": 63,
    },
    "piper-joe-medium": {
        "url": PIPER_JOE_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-joe-medium",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
        "gender": "male",
        "accent": "en-US",
        "disk_mb": 63,
    },
    "piper-alan-medium": {
        "url": PIPER_ALAN_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_GB-alan-medium",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
        "gender": "male",
        "accent": "en-GB",
        "disk_mb": 63,
    },
    "kokoro-en": {
        "url": KOKORO_EN_URL,
        "archive": True,
        "dir_name": "kokoro-int8-multi-lang-v1_0",
        "kind": "tts",
        "engine": "kokoro",
        "needs_lexicon": False,
        "min_tier": "12-16gb",
        "gender": "multi",
        "accent": "multi",
        "disk_mb": 130,
    },
    "kokoro-onnx": {
        "archive": False,
        "dir_name": "kokoro-onnx-v1_0",
        "files": {
            "kokoro-v1.0.int8.onnx": KOKORO_ONNX_MODEL_URL,
            "voices-v1.0.bin": KOKORO_ONNX_VOICES_URL,
        },
        "kind": "tts",
        "engine": "kokoro_onnx",
        "needs_lexicon": False,
        "min_tier": "12-16gb",
        "gender": "multi",
        "accent": "multi",
        "disk_mb": 115,
    },
}


def _has_kokoro_onnx() -> bool:
    try:
        import kokoro_onnx  # noqa: F401

        return True
    except ImportError:
        return False


# Built-in voices bundled inside Kokoro voices-v1.0.bin (0 extra RAM / 0 extra disk).
KOKORO_VOICES: tuple[dict[str, Any], ...] = (
    {
        "id": "af_heart",
        "name": "Heart (Warm US)",
        "gender": "female",
        "accent": "en-US",
        "speaker_id": 0,
    },
    {
        "id": "af_bella",
        "name": "Bella (Clear US)",
        "gender": "female",
        "accent": "en-US",
        "speaker_id": 1,
    },
    {
        "id": "af_sarah",
        "name": "Sarah (Soft US)",
        "gender": "female",
        "accent": "en-US",
        "speaker_id": 2,
    },
    {
        "id": "af_nova",
        "name": "Nova (Bright US)",
        "gender": "female",
        "accent": "en-US",
        "speaker_id": 3,
    },
    {
        "id": "bf_emma",
        "name": "Emma (British)",
        "gender": "female",
        "accent": "en-GB",
        "speaker_id": 4,
    },
    {
        "id": "bf_isabella",
        "name": "Isabella (Calm British)",
        "gender": "female",
        "accent": "en-GB",
        "speaker_id": 5,
    },
    {
        "id": "am_michael",
        "name": "Michael (Warm US)",
        "gender": "male",
        "accent": "en-US",
        "speaker_id": 6,
    },
    {
        "id": "am_adam",
        "name": "Adam (Deep US)",
        "gender": "male",
        "accent": "en-US",
        "speaker_id": 7,
    },
    {
        "id": "am_fenrir",
        "name": "Fenrir (Crisp US)",
        "gender": "male",
        "accent": "en-US",
        "speaker_id": 8,
    },
    {
        "id": "am_echo",
        "name": "Echo (Smooth US)",
        "gender": "male",
        "accent": "en-US",
        "speaker_id": 9,
    },
    {
        "id": "bm_george",
        "name": "George (British)",
        "gender": "male",
        "accent": "en-GB",
        "speaker_id": 10,
    },
    {
        "id": "bm_lewis",
        "name": "Lewis (Calm British)",
        "gender": "male",
        "accent": "en-GB",
        "speaker_id": 11,
    },
)

PIPER_VOICES: tuple[dict[str, Any], ...] = (
    {
        "id": "piper-lessac",
        "name": "Lessac (Light US)",
        "gender": "female",
        "accent": "en-US",
        "min_tier": "4gb",
        "disk_mb": 16,
    },
    {
        "id": "piper-ryan-low",
        "name": "Ryan (Light US)",
        "gender": "male",
        "accent": "en-US",
        "min_tier": "4gb",
        "disk_mb": 20,
    },
    {
        "id": "piper-alan-low",
        "name": "Alan (Light British)",
        "gender": "male",
        "accent": "en-GB",
        "min_tier": "4gb",
        "disk_mb": 20,
    },
    {
        "id": "piper-kristin-medium",
        "name": "Kristin (Medium US)",
        "gender": "female",
        "accent": "en-US",
        "min_tier": "8gb",
        "disk_mb": 22,
    },
    {
        "id": "piper-amy-medium",
        "name": "Amy (Medium US)",
        "gender": "female",
        "accent": "en-US",
        "min_tier": "8gb",
        "disk_mb": 63,
    },
    {
        "id": "piper-ryan-medium",
        "name": "Ryan (Medium US)",
        "gender": "male",
        "accent": "en-US",
        "min_tier": "8gb",
        "disk_mb": 63,
    },
    {
        "id": "piper-joe-medium",
        "name": "Joe (Medium US)",
        "gender": "male",
        "accent": "en-US",
        "min_tier": "8gb",
        "disk_mb": 63,
    },
    {
        "id": "piper-alan-medium",
        "name": "Alan (Medium British)",
        "gender": "male",
        "accent": "en-GB",
        "min_tier": "8gb",
        "disk_mb": 63,
    },
)

_KOKORO_VOICE_MAP: dict[str, dict[str, Any]] = {v["id"]: v for v in KOKORO_VOICES}
_PIPER_VOICE_MAP: dict[str, dict[str, Any]] = {v["id"]: v for v in PIPER_VOICES}

_TTS_AUTO_PREFERENCE: tuple[str, ...] = (
    "kokoro-onnx",
    "kokoro-en",
    "piper-amy-medium",
    "piper-kristin-medium",
    "piper-ryan-medium",
    "piper-joe-medium",
    "piper-alan-medium",
    "piper-lessac",
    "piper-ryan-low",
    "piper-alan-low",
)

_STT_AUTO_PREFERENCE: tuple[str, ...] = (
    "parakeet-tdt-0.6b-v3",
    "whisper-small",
    "whisper-distil-small",
    "moonshine-base",
    "parakeet-tdt-110m",
    "whisper-base",
    "moonshine-tiny",
    "whisper-tiny",
)


def select_voice_profile(ram_tier: str, gender: str = "female") -> dict[str, Any]:
    """Select the recommended STT/TTS sidecars and residency policy for a RAM tier."""
    tier = ram_tier.strip().lower()
    norm_gender = "male" if str(gender).strip().lower() == "male" else "female"
    if tier in {"12-16gb", "16gb", "16gb+", "32gb", "64gb+"}:
        use_ko = _has_kokoro_onnx()
        return {
            "ram_tier": tier,
            "stt_id": "parakeet-tdt-0.6b-v3",
            "stt_engine": "nemo_transducer",
            "tts_id": "kokoro-onnx" if use_ko else "kokoro-en",
            "tts_engine": "kokoro_onnx" if use_ko else "kokoro",
            "voice": "am_michael" if norm_gender == "male" else "af_heart",
            "gender": norm_gender,
            "keep_stt_warm": True,
        }
    if tier == "8gb":
        return {
            "ram_tier": tier,
            "stt_id": "whisper-base",
            "stt_engine": "whisper",
            "tts_id": "piper-ryan-medium" if norm_gender == "male" else "piper-kristin-medium",
            "tts_engine": "vits",
            "voice": "piper-ryan-medium" if norm_gender == "male" else "piper-kristin-medium",
            "gender": norm_gender,
            "keep_stt_warm": False,
        }
    # Preserve the original 4 GB minimal default strictly unchanged (male adds ryan-low).
    tts_4gb = "piper-ryan-low" if norm_gender == "male" else "piper-lessac"
    return {
        "ram_tier": "4gb",
        "stt_id": "moonshine-tiny",
        "stt_engine": "moonshine",
        "tts_id": tts_4gb,
        "tts_engine": "vits",
        "voice": tts_4gb,
        "gender": norm_gender,
        "keep_stt_warm": False,
    }


def list_voice_presets(
    mgr: VoiceSidecarManager,
    ram_tier: str = "4gb",
) -> list[dict[str, Any]]:
    """Return lightweight voice presets with installation state and extra RAM cost."""
    presets: list[dict[str, Any]] = []
    ko_onnx_installed = mgr.resolve_tts_dir("kokoro-onnx") is not None and _has_kokoro_onnx()
    ko_en_installed = mgr.resolve_tts_dir("kokoro-en") is not None
    ko_installed = ko_onnx_installed or ko_en_installed
    ko_sidecar = (
        "kokoro-onnx" if ko_onnx_installed else ("kokoro-en" if ko_en_installed else "kokoro-onnx")
    )
    ko_engine = "kokoro_onnx" if ko_onnx_installed else "kokoro"
    tier_low = ram_tier.strip().lower()
    show_kokoro = ko_installed or tier_low in {"12-16gb", "16gb", "16gb+", "32gb", "64gb+"}

    if show_kokoro:
        for v in KOKORO_VOICES:
            presets.append(
                {
                    "id": v["id"],
                    "name": v["name"],
                    "gender": v["gender"],
                    "accent": v["accent"],
                    "engine": ko_engine,
                    "tts_sidecar": ko_sidecar,
                    "kokoro_voice": v["id"],
                    "speaker_id": int(v["speaker_id"]),
                    "min_tier": "12-16gb",
                    "installed": ko_installed,
                    "disk_mb": 0 if ko_installed else 115,
                    "extra_ram_mb": 0,
                }
            )

    for v in PIPER_VOICES:
        sid = str(v["id"])
        installed = mgr.resolve_tts_dir(sid) is not None
        presets.append(
            {
                "id": sid,
                "name": v["name"],
                "gender": v["gender"],
                "accent": v["accent"],
                "engine": "vits",
                "tts_sidecar": sid,
                "kokoro_voice": None,
                "speaker_id": 0,
                "min_tier": v["min_tier"],
                "installed": installed,
                "disk_mb": 0 if installed else int(v["disk_mb"]),
                "extra_ram_mb": 0,
            }
        )
    return presets


def resolve_voice_target(
    mgr: VoiceSidecarManager,
    ram_tier: str,
    *,
    voice_id: str = "auto",
    gender: str = "female",
    tts_choice: str = "auto",
) -> dict[str, Any]:
    """Resolve (tts_dir, tts_sidecar, voice, speaker_id, gender) with zero duplicate RAM."""
    norm_gender = "male" if str(gender).strip().lower() == "male" else "female"
    vid = (voice_id or "auto").strip().lower()
    tchoice = (tts_choice or "auto").strip().lower()

    if vid in _KOKORO_VOICE_MAP:
        meta = _KOKORO_VOICE_MAP[vid]
        ko_dir = mgr.resolve_tts_dir("kokoro-onnx") if _has_kokoro_onnx() else None
        ko_sidecar = "kokoro-onnx"
        if ko_dir is None:
            ko_dir = mgr.resolve_tts_dir("kokoro-en")
            ko_sidecar = "kokoro-en"
        return {
            "tts_dir": ko_dir,
            "tts_sidecar": ko_sidecar,
            "voice": vid,
            "speaker_id": int(meta["speaker_id"]),
            "gender": str(meta["gender"]),
        }

    if vid in _PIPER_VOICE_MAP:
        meta = _PIPER_VOICE_MAP[vid]
        return {
            "tts_dir": mgr.resolve_tts_dir(vid),
            "tts_sidecar": vid,
            "voice": vid,
            "speaker_id": 0,
            "gender": str(meta["gender"]),
        }

    if tchoice != "auto":
        t_dir = mgr.resolve_tts_dir(tchoice)
        spec = SIDECAR_SPECS.get(tchoice) or {}
        if tchoice in {"kokoro-onnx", "kokoro-en"}:
            default_kv = "am_michael" if norm_gender == "male" else "af_heart"
            return {
                "tts_dir": t_dir,
                "tts_sidecar": tchoice,
                "voice": default_kv,
                "speaker_id": int(_KOKORO_VOICE_MAP[default_kv]["speaker_id"]),
                "gender": norm_gender,
            }
        return {
            "tts_dir": t_dir,
            "tts_sidecar": tchoice,
            "voice": tchoice,
            "speaker_id": 0,
            "gender": str(spec.get("gender") or norm_gender),
        }

    # Auto mode: prefer Kokoro (zero extra RAM for male/female switching) if installed.
    ko_dir = mgr.resolve_tts_dir("kokoro-onnx") if _has_kokoro_onnx() else None
    if ko_dir is not None:
        default_kv = "am_michael" if norm_gender == "male" else "af_heart"
        return {
            "tts_dir": ko_dir,
            "tts_sidecar": "kokoro-onnx",
            "voice": default_kv,
            "speaker_id": int(_KOKORO_VOICE_MAP[default_kv]["speaker_id"]),
            "gender": norm_gender,
        }
    ko_en_dir = mgr.resolve_tts_dir("kokoro-en")
    if ko_en_dir is not None:
        default_kv = "am_michael" if norm_gender == "male" else "af_heart"
        return {
            "tts_dir": ko_en_dir,
            "tts_sidecar": "kokoro-en",
            "voice": default_kv,
            "speaker_id": int(_KOKORO_VOICE_MAP[default_kv]["speaker_id"]),
            "gender": norm_gender,
        }

    # Next prefer installed Piper voice matching requested gender.
    prof = select_voice_profile(ram_tier, gender=norm_gender)
    preferred_piper = str(prof["tts_id"])
    if preferred_piper in _PIPER_VOICE_MAP:
        p_dir = mgr.resolve_tts_dir(preferred_piper)
        if p_dir is not None:
            return {
                "tts_dir": p_dir,
                "tts_sidecar": preferred_piper,
                "voice": preferred_piper,
                "speaker_id": 0,
                "gender": norm_gender,
            }
    for pv in PIPER_VOICES:
        if pv["gender"] == norm_gender:
            p_dir = mgr.resolve_tts_dir(str(pv["id"]))
            if p_dir is not None:
                return {
                    "tts_dir": p_dir,
                    "tts_sidecar": str(pv["id"]),
                    "voice": str(pv["id"]),
                    "speaker_id": 0,
                    "gender": norm_gender,
                }

    # Final fallback: any installed TTS dir.
    any_dir = mgr.resolve_tts_dir("auto")
    return {
        "tts_dir": any_dir,
        "tts_sidecar": preferred_piper,
        "voice": any_dir.name if any_dir is not None else preferred_piper,
        "speaker_id": 0,
        "gender": norm_gender,
    }


def default_sidecars_dir() -> Path:
    return Path(os.environ.get("NADIA_HOME", Path.home() / ".nadia")) / "sidecars"


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "nadia-voice/0.3"})
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    os.replace(tmp, dest)
    return dest


class VoiceSidecarManager:
    """Manages local ONNX voice sidecars (VAD, STT, TTS) outside git."""

    def __init__(self, sidecars_dir: Path | None = None) -> None:
        self.sidecars_dir = Path(sidecars_dir) if sidecars_dir else default_sidecars_dir()

    def ensure_sidecar(self, sidecar_id: str) -> Path:
        if sidecar_id not in SIDECAR_SPECS:
            raise KeyError(
                f"Unknown voice sidecar '{sidecar_id}'. "
                f"Valid: {', '.join(sorted(SIDECAR_SPECS))}"
            )
        spec = SIDECAR_SPECS[sidecar_id]
        self.sidecars_dir.mkdir(parents=True, exist_ok=True)

        if not spec["archive"]:
            if "files" in spec:
                target_dir = self.sidecars_dir / spec["dir_name"]
                target_dir.mkdir(parents=True, exist_ok=True)
                for fname, url in spec["files"].items():
                    fpath = target_dir / fname
                    if not (fpath.is_file() and fpath.stat().st_size > 100_000):
                        _download_file(url, fpath)
                return target_dir
            target = self.sidecars_dir / spec["filename"]
            if target.is_file() and target.stat().st_size > 100_000:
                return target
            return _download_file(spec["url"], target)

        target_dir = self.sidecars_dir / spec["dir_name"]
        needs_lexicon = bool(spec.get("needs_lexicon", False))
        if target_dir.is_dir() and any(target_dir.rglob("*.onnx")):
            if needs_lexicon and not any(target_dir.rglob("*lexicon*.txt")):
                _download_file(PIPER_LEXICON_EN_US_URL, target_dir / "lexicon-en-us.txt")
            return target_dir

        archive_path = self.sidecars_dir / f"{spec['dir_name']}.tar.bz2"
        _download_file(spec["url"], archive_path)
        try:
            with tarfile.open(archive_path, "r:bz2") as tf:
                # Safe extraction check preventing path traversal
                base = self.sidecars_dir.resolve()
                for member in tf.getmembers():
                    dest = (self.sidecars_dir / member.name).resolve()
                    if not str(dest).startswith(str(base)):
                        raise ValueError(f"Unsafe archive member path: {member.name}")
                tf.extractall(self.sidecars_dir)
        finally:
            archive_path.unlink(missing_ok=True)

        if not target_dir.is_dir():
            prefix = spec["dir_name"].split("-low")[0].split("-medium")[0]
            matches = [
                p for p in self.sidecars_dir.iterdir()
                if p.is_dir() and prefix in p.name
            ]
            if matches:
                resolved = matches[0]
                if needs_lexicon and not any(resolved.rglob("*lexicon*.txt")):
                    _download_file(PIPER_LEXICON_EN_US_URL, resolved / "lexicon-en-us.txt")
                return resolved
        if needs_lexicon and not any(target_dir.rglob("*lexicon*.txt")):
            _download_file(PIPER_LEXICON_EN_US_URL, target_dir / "lexicon-en-us.txt")
        return target_dir

    def ensure_default_stack(
        self,
        stt: str = "moonshine-tiny",
        tts: str = "piper-lessac",
    ) -> dict[str, Path]:
        return {
            "vad": self.ensure_sidecar("silero-vad"),
            "stt": self.ensure_sidecar(stt),
            "tts": self.ensure_sidecar(tts),
        }

    def ensure_tier_stack(self, ram_tier: str) -> dict[str, Path]:
        """Ensure Silero VAD plus the recommended STT/TTS sidecars for a RAM tier."""
        prof = select_voice_profile(ram_tier)
        return self.ensure_default_stack(stt=prof["stt_id"], tts=prof["tts_id"])

    def resolve_vad_path(self) -> Path | None:
        p = self.sidecars_dir / "silero_vad.onnx"
        return p if p.is_file() else None

    def resolve_stt_dir(self, engine: str = "moonshine") -> Path | None:
        key = engine.strip().lower()
        if key == "auto":
            for cand in _STT_AUTO_PREFERENCE:
                p = self.sidecars_dir / SIDECAR_SPECS[cand]["dir_name"]
                if p.is_dir() and any(p.rglob("*.onnx")):
                    return p
            return None
        if key == "moonshine":
            key = "moonshine-tiny"
        elif key == "whisper":
            key = "whisper-tiny"
        spec = SIDECAR_SPECS.get(key)
        if spec is None or spec.get("kind") != "stt":
            return None
        p = self.sidecars_dir / spec["dir_name"]
        return p if p.is_dir() and any(p.rglob("*.onnx")) else None

    def resolve_tts_dir(self, tts_id: str = "piper-lessac") -> Path | None:
        key = tts_id.strip().lower()
        if key == "auto":
            for cand in _TTS_AUTO_PREFERENCE:
                if cand == "kokoro-onnx" and not _has_kokoro_onnx():
                    continue
                p = self.sidecars_dir / SIDECAR_SPECS[cand]["dir_name"]
                if p.is_dir() and any(p.rglob("*.onnx")):
                    return p
            return None
        spec = SIDECAR_SPECS.get(key)
        if spec is not None and spec.get("kind") == "tts":
            target = self.sidecars_dir / spec["dir_name"]
            if target.is_dir() and any(target.rglob("*.onnx")):
                return target
            return None
        for p in self.sidecars_dir.glob("vits-piper-*"):
            if p.is_dir() and any(p.rglob("*.onnx")):
                return p
        return None
