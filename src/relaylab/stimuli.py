"""Seeded generator of scripted parking messages with machine-checkable gold facts.

Every message has four facts the owner must receive intact:
  plate    - an Indian registration number, e.g. MH12AB4521
  minutes  - a deadline drawn from teen/ty twins (13/30 ... 19/90)
  agent    - who acts at that deadline: the owner ("Please move it within N minutes")
             or the visitor ("I will come back in N minutes")
  polarity - whether the visitor WILL or WILL NOT take an action (police, tow, ...)

Plate reading style is a design factor: "grouped" lets the TTS read 4521 as a number,
"digits" spaces the digits so they are read one by one ("4 5 2 1").
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

STATES = ["MH", "DL", "KA", "UP", "HR", "GJ", "TN", "RJ", "WB", "TS"]
MINUTE_TWINS = [(13, 30), (14, 40), (15, 50), (16, 60), (17, 70), (18, 80), (19, 90)]
ACTS = {
    "police": "call the police",
    "tow": "call a tow truck",
    "society": "complain to the society office",
    "photo": "post a photo of it online",
    "security": "inform the security guard",
}
PLACES = ["my gate", "the hospital entrance", "my garage", "the shop entrance", "the exit lane", "the school gate"]
LETTERS = "ABCDEFGHJKLMNPRSTUVWXYZ"  # no I/O, as on real plates


@dataclass(frozen=True)
class Message:
    id: str
    text: str
    plate: str  # gold, compact form
    plate_style: str  # grouped | digits
    minutes: int
    twin: int  # the other member of the teen/ty pair
    agent: str  # owner | visitor
    act: str  # key of ACTS
    polarity: str  # pos | neg

    def to_dict(self) -> dict:
        return asdict(self)


def _plate(rng: random.Random) -> tuple[str, str, str]:
    state = rng.choice(STATES)
    district = rng.randint(1, 49)
    series = "".join(rng.choice(LETTERS) for _ in range(2))
    number = str(rng.randint(1000, 9999))
    compact = f"{state}{district:02d}{series}{number}"
    grouped = f"{state} {district:02d} {series} {number}"
    digits = f"{state} {district:02d} {series} {' '.join(number)}"
    return compact, grouped, digits


def generate(n: int = 60, seed: int = 2026) -> list[Message]:
    """Balanced design: plate style x agent x polarity cycle every 8 items; twins, acts and
    places are drawn so every teen/ty member appears roughly equally often."""
    rng = random.Random(seed)
    out: list[Message] = []
    for i in range(n):
        style = ("grouped", "digits")[i % 2]
        agent = ("owner", "visitor")[(i // 2) % 2]
        polarity = ("pos", "neg")[(i // 4) % 2]
        pair = MINUTE_TWINS[i % len(MINUTE_TWINS)]
        member = (i // len(MINUTE_TWINS)) % 2
        minutes, twin = pair[member], pair[1 - member]
        act = rng.choice(sorted(ACTS))
        place = rng.choice(PLACES)
        compact, grouped, digits = _plate(rng)
        spoken = grouped if style == "grouped" else digits
        deadline = f"Please move it within {minutes} minutes." if agent == "owner" else f"I will come back in {minutes} minutes."
        stance = f"I will {'not ' if polarity == 'neg' else ''}{ACTS[act]}."
        text = f"Hello, your car {spoken} is blocking {place}. {deadline} {stance}"
        out.append(Message(f"m{i:02d}", text, compact, style, minutes, twin, agent, act, polarity))
    return out
