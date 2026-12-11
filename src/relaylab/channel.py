"""Phone-channel simulation and a synthetic street-noise source (pure numpy).

phone(): 300-3400 Hz band-pass, decimate to 8 kHz, 8-bit mu-law encode/decode (G.711-like),
then back to 16 kHz so the recognizer sees what a narrowband call delivers.

street_noise(): seeded, traffic-like noise (1/f^0.9 rumble, a modulated engine drone and
occasional two-tone horn bursts). It is a stand-in for recorded street noise and is reported
as such.
"""

from __future__ import annotations

import numpy as np

SR = 16_000


def _bandpass(x: np.ndarray, lo: float, hi: float, sr: int = SR) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    spec[(freqs < lo) | (freqs > hi)] = 0
    return np.fft.irfft(spec, n=len(x))


def _mulaw(x: np.ndarray, mu: int = 255) -> np.ndarray:
    x = np.clip(x, -1, 1)
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((y + 1) / 2 * mu) / mu * 2 - 1  # 8-bit quantisation
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def phone(x: np.ndarray) -> np.ndarray:
    n = len(x) - len(x) % 2
    band = _bandpass(x[:n].astype(np.float64), 300, 3400)
    narrow = _mulaw(band[::2])  # 8 kHz
    spec = np.fft.rfft(narrow)
    up = np.fft.irfft(spec, n=2 * len(narrow)) * 2  # zero-padded spectrum = ideal upsample
    return up.astype(np.float32)


def street_noise(seconds: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    shape = 1 / np.maximum(freqs, 20) ** 0.9
    spec = shape * (rng.standard_normal(len(freqs)) + 1j * rng.standard_normal(len(freqs)))
    rumble = np.fft.irfft(spec, n=n)
    rumble /= np.std(rumble)
    t = np.arange(n) / SR
    drone = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for f0 in (38.0, 51.0) for k in (1, 2, 3))
    drone *= 0.5 * (1 + 0.5 * np.sin(2 * np.pi * 0.2 * t))
    horns = np.zeros(n)
    for _ in range(max(1, int(seconds / 6))):
        start = int(rng.uniform(0, max(1, n - SR)))
        length = int(rng.uniform(0.25, 0.7) * SR)
        seg = np.arange(length) / SR
        tone = sum(np.sin(2 * np.pi * f * k * seg) / k for f in (420.0, 520.0) for k in (1, 2, 3))
        env = np.minimum(1, np.minimum(seg, seg[::-1]) * 40)
        horns[start : start + length] += 1.5 * tone[: n - start] * env[: n - start]
    out = rumble + 0.6 * drone / np.std(drone) + horns
    return (out / np.max(np.abs(out)) * 0.9).astype(np.float32)
