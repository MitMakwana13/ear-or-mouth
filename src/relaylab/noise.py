"""Mix real recorded noise (DEMAND, CC BY 4.0) into speech at a target signal-to-noise ratio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-12))


def load_noise(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path}: sample rate {sr}, expected {SAMPLE_RATE}")
    return audio if audio.ndim == 1 else audio[:, 0]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float | None, rng: np.random.Generator,
               pad_s: float = 0.3) -> np.ndarray:
    """Add a random excerpt of `noise` scaled so that 10*log10(P_speech/P_noise) == snr_db.

    Speech power is measured on the original utterance (before padding). `snr_db=None` returns the
    padded clean signal, so clean and noisy conditions share identical timing.
    """
    pad = np.zeros(int(pad_s * SAMPLE_RATE), dtype=np.float32)
    clean = np.concatenate([pad, speech.astype(np.float32), pad])
    if snr_db is None:
        return clean
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))) + 1)
    start = int(rng.integers(0, len(noise) - len(clean) + 1))
    excerpt = noise[start : start + len(clean)].astype(np.float32)
    gain = rms(speech) / (rms(excerpt) * 10 ** (snr_db / 20))
    mixed = clean + gain * excerpt
    peak = float(np.max(np.abs(mixed)))
    return mixed / peak * 0.99 if peak > 0.99 else mixed
