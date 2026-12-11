"""Offline text-to-speech with Windows OneCore voices (batch mode, one PowerShell process)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

PS_SCRIPT = Path(__file__).with_name("tts_batch.ps1")
SAMPLE_RATE = 16_000
VOICES = {
    "heera": ("Heera", "en-IN", "female"),
    "ravi": ("Ravi", "en-IN", "male"),
    "mark": ("Mark", "en-US", "male"),
    "zira": ("Zira", "en-US", "female"),
}


@dataclass(frozen=True)
class TTSJob:
    text: str
    voice: str  # key of VOICES
    rate: float = 1.0

    def key(self) -> str:
        raw = json.dumps([self.text, self.voice, round(self.rate, 3)], ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def synthesize(jobs: list[TTSJob], cache_dir: Path) -> dict[str, Path]:
    """Render every job to `cache_dir/<key>.wav` (skipping ones already rendered).

    Returns job key -> wav path. Raises RuntimeError if any file is missing afterwards.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {j.key(): cache_dir / f"{j.key()}.wav" for j in jobs}
    todo = [j for j in jobs if not out[j.key()].exists()]
    unique = {j.key(): j for j in todo}
    if unique:
        payload = [
            {"text": j.text, "voice": VOICES[j.voice][0], "out": str(out[k].resolve()), "rate": j.rate}
            for k, j in unique.items()
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            jobs_path = f.name
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(PS_SCRIPT), "-JobsJson", jobs_path],
                check=True,
                capture_output=True,
                text=True,
                timeout=600 + 2 * len(unique),
            )
        finally:
            Path(jobs_path).unlink(missing_ok=True)
    missing = [str(p) for p in out.values() if not p.exists()]
    if missing:
        raise RuntimeError(f"TTS did not produce {len(missing)} files, e.g. {missing[0]}")
    return out


def load_wav(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} has sample rate {sr}, expected {SAMPLE_RATE}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio
