"""The 'mouth': an LLM that turns the visitor's words into the owner's notification.

Replica built from KOVA's public product description (a voice assistant that relays a
message from someone near a parked vehicle to its owner). Not KOVA's prompt or model.
"""

from __future__ import annotations

import re

from .llm import LLM

MODEL = "qwen2.5:3b"
SYSTEM = (
    "You are the voice assistant of a vehicle-contact service. A person standing near a parked car "
    "has spoken a message for the car's owner. You receive the speech-to-text transcript of what they said. "
    "Write the notification the owner will receive: one to three short sentences, addressed to the owner as 'you'. "
    "Keep every fact exactly: the vehicle number, any times, what the person will or will not do, "
    "and what the owner is asked to do. Do not add anything."
)


def relay(llm: LLM, transcript: str) -> str:
    prompt = f'Transcript of the person\'s message:\n"{transcript.strip()}"\n\nNotification to the owner:'
    text = llm.generate(prompt, system=SYSTEM, temperature=0.0, seed=0, num_predict=120)
    # The model sometimes echoes the cue line; a product would never show it to the owner.
    return re.sub(r"^\s*notification to the owner:\s*", "", text, flags=re.IGNORECASE).strip().strip('"')
