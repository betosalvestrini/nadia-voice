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
    },
    "piper-amy-medium": {
        "url": PIPER_AMY_MEDIUM_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-amy-medium",
        "kind": "tts",
        "engine": "vits",
        "needs_lexicon": True,
        "min_tier": "8gb",
    },
    "kokoro-en": {
        "url": KOKORO_EN_URL,
        "archive": True,
        "dir_name": "kokoro-int8-multi-lang-v1_0",
        "kind": "tts",
        "engine": "kokoro",
        "needs_lexicon": False,
        "min_tier": "12-16gb",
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
    },
}


def _has_kokoro_onnx() -> bool:
    try:
        import kokoro_onnx  # noqa: F401

        return True
    except ImportError:
        return False


_TTS_AUTO_PREFERENCE: tuple[str, ...] = (
    "kokoro-onnx",
    "kokoro-en",
    "piper-amy-medium",
    "piper-kristin-medium",
    "piper-lessac",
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


def select_voice_profile(ram_tier: str) -> dict[str, Any]:
    """Select the recommended STT/TTS sidecars and residency policy for a RAM tier."""
    tier = ram_tier.strip().lower()
    if tier in {"12-16gb", "16gb", "16gb+"}:
        use_ko = _has_kokoro_onnx()
        return {
            "ram_tier": tier,
            "stt_id": "parakeet-tdt-0.6b-v3",
            "stt_engine": "nemo_transducer",
            "tts_id": "kokoro-onnx" if use_ko else "kokoro-en",
            "tts_engine": "kokoro_onnx" if use_ko else "kokoro",
            "keep_stt_warm": True,
        }
    if tier == "8gb":
        return {
            "ram_tier": tier,
            "stt_id": "whisper-base",
            "stt_engine": "whisper",
            "tts_id": "piper-kristin-medium",
            "tts_engine": "vits",
            "keep_stt_warm": False,
        }
    # Preserve the original 4 GB minimal default strictly unchanged.
    return {
        "ram_tier": "4gb",
        "stt_id": "moonshine-tiny",
        "stt_engine": "moonshine",
        "tts_id": "piper-lessac",
        "tts_engine": "vits",
        "keep_stt_warm": False,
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
