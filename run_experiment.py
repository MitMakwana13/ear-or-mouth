"""Run the whole pipeline: stimuli -> TTS -> channel -> Whisper -> relay -> rows.jsonl.

Every stage is cached and seeded, so a re-run reproduces the same rows without recomputing.

    python run_experiment.py                  # the preregistered run (seed 2026, 60 messages)
    python run_experiment.py --seed 7 --n 4 --out results/smoke   # pipeline smoke test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from relaylab import asr, channel, noise, stimuli, tts
from relaylab.llm import LLM
from relaylab.relay import MODEL, relay
from relaylab.score import fact_diff, score

VOICES = ["heera", "ravi"]
CONDITIONS = {  # name -> (snr_db or None, phone channel?)
    "clean": (None, False),
    "phone": (None, True),
    "phone_10db": (10.0, True),
    "phone_5db": (5.0, True),
    "phone_0db": (0.0, True),
}
ASR_SIZE = "small"


def _seed(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:8], 16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="results/main")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "cache"

    msgs = stimuli.generate(args.n, args.seed)
    (out / "stimuli.json").write_text(json.dumps([m.to_dict() for m in msgs], indent=1), encoding="utf-8")

    jobs = {(m.id, v): tts.TTSJob(m.text, v) for m in msgs for v in VOICES}
    wavs = tts.synthesize(list(jobs.values()), cache / "tts")
    street = channel.street_noise(120.0, seed=args.seed)

    llm = LLM(MODEL, cache / "llm.jsonl")
    gold_relay = {m.id: relay(llm, m.text) for m in msgs}

    asr_cache_path = cache / f"asr_{ASR_SIZE}.jsonl"
    asr_cache = {}
    if asr_cache_path.exists():
        for line in asr_cache_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            asr_cache[rec["key"]] = rec["transcript"]

    rows = []
    t0 = time.time()
    for k, m in enumerate(msgs):
        gold = m.to_dict()
        gold_relay_score = score(gold_relay[m.id], gold)
        for v in VOICES:
            speech = tts.load_wav(wavs[jobs[(m.id, v)].key()])
            for cond, (snr, is_phone) in CONDITIONS.items():
                key = f"{jobs[(m.id, v)].key()}|{cond}|{args.seed}|{ASR_SIZE}"
                if key not in asr_cache:
                    rng = np.random.default_rng(_seed(m.id, v, cond, str(args.seed)))
                    audio = noise.mix_at_snr(speech, street, snr, rng)
                    if is_phone:
                        audio = channel.phone(audio)
                    tr = asr.transcribe(audio, size=ASR_SIZE).to_dict()
                    tr.pop("words")
                    asr_cache[key] = tr
                    with asr_cache_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "transcript": tr}) + "\n")
                tr = asr_cache[key]
                relayed = relay(llm, tr["text"])
                rows.append({
                    "msg": m.id, "voice": v, "condition": cond,
                    "plate_style": m.plate_style, "agent_gold": m.agent, "polarity_gold": m.polarity,
                    "script": m.text, "transcript": tr["text"], "relay": relayed, "gold_relay": gold_relay[m.id],
                    "asr": {k2: tr[k2] for k2 in ("avg_logprob", "min_avg_logprob", "max_no_speech_prob",
                                                  "max_compression_ratio", "min_word_prob", "mean_word_prob")},
                    "score_transcript": score(tr["text"], gold).to_dict(),
                    "score_relay": score(relayed, gold).to_dict(),
                    "score_gold_relay": gold_relay_score.to_dict(),
                    "fact_diff": fact_diff(tr["text"], relayed, m.act),
                })
        print(f"[{k + 1}/{len(msgs)}] {time.time() - t0:.0f}s  llm calls={llm.calls} hits={llm.hits}", flush=True)

    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out / 'rows.jsonl'}")


if __name__ == "__main__":
    main()
