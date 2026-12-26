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
PIPER_LESSAC_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
    "vits-piper-en_US-lessac-low-int8.tar.bz2"
)
PIPER_LEXICON_EN_US_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt"
)

SIDECAR_SPECS: dict[str, dict[str, Any]] = {
    "silero-vad": {
        "url": SILERO_VAD_URL,
        "archive": False,
        "filename": "silero_vad.onnx",
    },
    "moonshine-tiny": {
        "url": MOONSHINE_TINY_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-moonshine-tiny-en-int8",
    },
    "whisper-tiny": {
        "url": WHISPER_TINY_URL,
        "archive": True,
        "dir_name": "sherpa-onnx-whisper-tiny.en",
    },
    "piper-lessac": {
        "url": PIPER_LESSAC_URL,
        "archive": True,
        "dir_name": "vits-piper-en_US-lessac-low-int8",
    },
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
            target = self.sidecars_dir / spec["filename"]
            if target.is_file() and target.stat().st_size > 100_000:
                return target
            return _download_file(spec["url"], target)

        target_dir = self.sidecars_dir / spec["dir_name"]
        if target_dir.is_dir() and any(target_dir.rglob("*.onnx")):
            if sidecar_id == "piper-lessac" and not any(target_dir.rglob("*lexicon*.txt")):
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
            # Some archives omit exact int8 suffix on root folder name
            matches = [
                p for p in self.sidecars_dir.iterdir()
                if p.is_dir() and spec["dir_name"].split("-low")[0] in p.name
            ]
            if matches:
                resolved = matches[0]
                if sidecar_id == "piper-lessac" and not any(resolved.rglob("*lexicon*.txt")):
                    _download_file(PIPER_LEXICON_EN_US_URL, resolved / "lexicon-en-us.txt")
                return resolved
        if sidecar_id == "piper-lessac" and not any(target_dir.rglob("*lexicon*.txt")):
            _download_file(PIPER_LEXICON_EN_US_URL, target_dir / "lexicon-en-us.txt")
        return target_dir

    def ensure_default_stack(self, stt: str = "moonshine-tiny") -> dict[str, Path]:
        return {
            "vad": self.ensure_sidecar("silero-vad"),
            "stt": self.ensure_sidecar(stt),
            "tts": self.ensure_sidecar("piper-lessac"),
        }

    def resolve_vad_path(self) -> Path | None:
        p = self.sidecars_dir / "silero_vad.onnx"
        return p if p.is_file() else None

    def resolve_stt_dir(self, engine: str = "moonshine") -> Path | None:
        key = "moonshine-tiny" if engine == "moonshine" else "whisper-tiny"
        p = self.sidecars_dir / SIDECAR_SPECS[key]["dir_name"]
        return p if p.is_dir() and any(p.rglob("*.onnx")) else None

    def resolve_tts_dir(self) -> Path | None:
        target = self.sidecars_dir / SIDECAR_SPECS["piper-lessac"]["dir_name"]
        if target.is_dir() and any(target.rglob("*.onnx")):
            return target
        for p in self.sidecars_dir.glob("vits-piper-*"):
            if p.is_dir() and any(p.rglob("*.onnx")):
                return p
        return None
