"""Speech-to-text with faster-whisper, returning the confidence signals a production guard could use."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np


@dataclass
class Word:
    text: str
    start: float
    end: float
    prob: float


@dataclass
class Transcript:
    text: str
    avg_logprob: float  # duration-weighted mean over segments
    min_avg_logprob: float
    max_no_speech_prob: float
    max_compression_ratio: float
    min_word_prob: float
    mean_word_prob: float
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=4)
def _model(size: str, threads: int):
    from faster_whisper import WhisperModel

    return WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=threads)


def transcribe(audio: np.ndarray, size: str = "base", language: str = "en", threads: int = 8) -> Transcript:
    """Deterministic decoding (beam 5, temperature 0, no fallback) on a 16 kHz float32 array."""
    segs, _ = _model(size, threads).transcribe(
        audio.astype(np.float32),
        language=language,
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=False,
    )
    segs = list(segs)
    words = [Word(w.word.strip(), w.start, w.end, w.probability) for s in segs for w in (s.words or [])]
    if not segs:
        return Transcript("", -10.0, -10.0, 1.0, 0.0, 0.0, 0.0, [])
    dur = np.array([max(s.end - s.start, 1e-3) for s in segs])
    lp = np.array([s.avg_logprob for s in segs])
    probs = np.array([w.prob for w in words]) if words else np.array([0.0])
    return Transcript(
        text=" ".join(s.text.strip() for s in segs).strip(),
        avg_logprob=float((lp * dur).sum() / dur.sum()),
        min_avg_logprob=float(lp.min()),
        max_no_speech_prob=float(max(s.no_speech_prob for s in segs)),
        max_compression_ratio=float(max(s.compression_ratio for s in segs)),
        min_word_prob=float(probs.min()),
        mean_word_prob=float(probs.mean()),
        words=words,
    )
