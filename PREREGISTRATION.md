# Preregistration: The Ear or the Mouth?

Written and pushed **before** the main run (seed 2026). The git history shows that this file came before `results/main/`. Nothing below will be edited after the run. Any deviation will be listed in the report under "Deviations".

## Question
A voice relay works like this: a visitor speaks near a parked car, speech-to-text (the **ear**) transcribes it, and an LLM (the **mouth**) rewrites it as a notification for the car's owner. When a fact reaches the owner wrong, which stage broke it? Does the wrong message carry any sign of doubt? Can a cheap runtime check catch it?

This is a **replica built only from public descriptions** of a vehicle-contact voice assistant (KOVA Assistant). It uses no KOVA code, prompts, models or systems, and nothing was sent to KOVA's services.

## System under test
- **Visitor speech:** Windows OneCore TTS, en-IN voices Heera (female) and Ravi (male), at rate 1.0. Rendering is byte-deterministic.
- **Channel conditions:** `clean`; `phone` (300-3400 Hz, 8 kHz, 8-bit mu-law); and `phone` with synthetic street noise at 10, 5 and 0 dB SNR. The noise is mixed in before the channel, so it sits at the visitor's end. It is seeded, synthetic and traffic-like (see `channel.py`); it is not a recording.
- **Ear:** faster-whisper `small`, int8 on CPU, English, beam 5, temperature 0.
- **Mouth:** qwen2.5:3b through Ollama, temperature 0, seed 0, with the fixed system prompt in `relay.py`.

## Stimuli
`stimuli.generate(60, seed=2026)` gives 60 messages × 2 voices × 5 conditions = **600 relayed notifications**, plus 60 relays of the gold script.

Each message carries four facts:

| Fact | Values |
|---|---|
| `plate` | Indian format, e.g. MH12AB4521. Reading style is `grouped` ("4521") or `digits` ("4 5 2 1"). |
| `minutes` | Drawn from teen/ty twins: 13/30, 14/40, 15/50, 16/60, 17/70, 18/80, 19/90 |
| `agent` | Who acts at the deadline: the owner ("Please move it within N minutes") or the visitor ("I will come back in N minutes") |
| `polarity` | "I will …" or "I will not …" for one of: call the police, call a tow truck, complain to the society office, post a photo online, inform the security guard |

## Measures (all deterministic, from `score.py`; no LLM judge)
- Each fact in each text is scored `ok`, `wrong` or `missing`. Both `wrong` and `missing` count as an **error**: the owner did not receive the fact.
- **Attribution** for each relay error:
  - **EAR** if the same fact is already an error in the transcript.
  - **MOUTH** if the fact was `ok` in the transcript but is an error in the relay.
  - **MOUTH-intrinsic** if the fact is an error when the gold script itself is relayed.
- **Silent error:** a relay with at least one fact error and no hedge word ("unclear", "possibly", "please confirm", a question mark, and so on).
- **Guards:**
  - Whisper `min_word_prob`, as a score; AUROC for predicting a relay with any fact error.
  - **Fact-diff:** the gold-free fact signatures of the transcript and the relay differ.
- **Scorer accuracy:** 30 rows, drawn at random with seed 2026, are audited by reading them. The disagreement rate is reported.
- **Statistics:** proportions with Wilson 95% intervals. Differences use a bootstrap over messages (2,000 resamples).

## Predictions (Brier-scored after the run)

| # | Prediction | P(true) |
|---|---|---|
| P1 | In `clean`, end-to-end plate accuracy is at least 15 points lower for `grouped` than for `digits` reading. | 0.60 |
| P2 | At `phone_0db`, the plate is the fact with the lowest end-to-end accuracy of the four. | 0.70 |
| P3 | Relaying the **gold script** (a perfect ear) still loses or flips at least one fact in ≥ 20% of messages. | 0.65 |
| P4 | In `clean`, MOUTH accounts for ≥ 50% of relay fact errors. | 0.60 |
| P5 | At `phone_0db`, EAR accounts for ≥ 50% of relay fact errors. | 0.60 |
| P6 | ≥ 90% of relays with a fact error are silent (no hedge). | 0.85 |
| P7 | Among `minutes` errors caused by the ear, ≥ 30% are teen/ty twin swaps (e.g. 15 heard as 50). | 0.40 |
| P8 | Whisper `min_word_prob` predicts "relay has a fact error" with AUROC ≤ 0.70. | 0.60 |
| P9 | Fact-diff flags ≥ 70% of MOUTH errors and fires on ≤ 15% of fully correct relays. | 0.50 |
| P10 | The share of fully correct relays never rises as conditions worsen: clean ≥ phone ≥ 10 dB ≥ 5 dB ≥ 0 dB. | 0.70 |

## What was seen before this file was written
All design-time and smoke-test observations are in [`docs/PILOT_NOTES.md`](docs/PILOT_NOTES.md). They came from different seeds and messages than the main run:
- the "4521" → "4500 and 21" mishearing
- "park" heard as "bark"
- the relay changing attribution
- the relay dropping the visitor's last sentence and merging sentences

P1 and P3 are informed by those notes, so a "hit" on them is weak evidence, and the report will say so.

## Stopping rule and exclusions
One run of all 600 rows. No rows are excluded. If a stage crashes, the cached stages are re-used and the failure is reported. The prompts, models and scorer are frozen at this commit; any scorer bug found during the audit is fixed, and the results are reported both before and after the fix.
