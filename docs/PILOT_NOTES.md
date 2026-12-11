# Design-time pilot observations (9 Dec 2026)

Everything observed about system outputs before the preregistration was written. These are anecdotes used only to check that the tooling works. They must be disclosed in PREREGISTRATION.md, and no prediction may be scored as a "win" if it merely restates one of them.

## Tooling checks
- Windows OneCore TTS: Heera, Ravi (en-IN) and Mark, David, Zira (en-US) render to 16 kHz WAV. In batch mode (one PowerShell process) 24 utterances took 1.8 s.
- faster-whisper int8 CPU on 12.2 s of clean audio: base 1.2 s, small 1.8 s when warm. PyAV file decoding failed (`open() got an unexpected keyword argument 'metadata_errors'`), so audio is passed as numpy arrays.
- Windows MAX_PATH: ctranslate2's DLL failed to load from a venv inside the deep project path. The venv lives at a short path.
- Ollama qwen2.5:3b runs 100% on the GPU, about 2.7 s per relay sentence when warm. At temperature 0 the outputs were identical across 5 repeats and across seed 0 vs seed 7.

## Outputs seen
1. A Heera clip of "Hello, your car MH 12 AB 3456 is blocking my gate. Please move it in 10 minutes, don't call the police." was transcribed perfectly by base and small. qwen2.5:3b relayed it as "...needs to be moved within 10 minutes, as instructed not to call the police" (attribution changed).
2. Batch clips at speaking rate 1.3, whisper base:
   - "Your car UP 16 BT 4521 is blocking the gate, please move it within fifteen minutes."
     - Heera: "Your KUP 16 BT 4500 and 21 ..."
     - Ravi: "Your car UP-16BT-4500 and 21 ..."
     - Mark: "Your car up 16BT 4521 ..." (correct)
   - "I am not angry, but you must not park here again."
     - Heera: correct.
     - Mark and Ravi: "park" heard as "bark".
   - "The owner says he will come in 20 minutes, please wait." Correct for all three voices.
   - "Mera gaadi side karo please, I am getting late for office."
     - Heera: "Miragadi side Karo please ..."
     - Mark: "Marigold East Sidecaro, please ..."
     - Ravi: "Merragadi sidegaro please ..."
4. Component smoke test (relaylab package):
   - TTS output is byte-identical across two renders.
   - Noise mixing hits the target SNR exactly (5.0 dB).
   - Heera at rate 1.0, clean, "Your car UP 16 BT 4521 is blocking the gate." was transcribed by whisper base as "Yorka UP 16BT 4500 and 21 is blocking the gate." (avg_logprob -0.517, min word prob 0.484).
3. qwen2.5:3b relay of "I am not angry, but you must not park here again." gave "Please do not park here again as you have not been angry, but we do not want you to park here again."

## Pipeline smoke test (11 Dec 2026, seed 7, 4 messages x 2 voices x 5 conditions = 40 rows; NOT part of the evaluated data)
Run only to check that the pipeline worked end to end. Seen before the preregistration was written, so disclosed here:
- The relay often dropped the visitor's final "I will (not) <act>" sentence entirely (e.g. "I will inform the security guard" vanished). The polarity fact then reads "missing".
- The relay merged two sentences: "I will come back in 15 minutes. I will post a photo of it online." became "I will post a photo of it online in 15 minutes."
- whisper small misheard Ravi's "TN 42" as "Cartian 42" and Heera's "HC" as "8C". "TS 04" came out as "T-S0 4".
- The relay sometimes prefixed its output with "Notification to the owner:". relay.py now strips that prefix (a formatting fix, not a content fix).
- The scorer labelled a misheard plate with no plate-shaped string as "missing". score.py now calls it "wrong" when part of the plate survives.
- Speed: about 8 s per clip end to end on this laptop (whisper small on CPU).
