"""Deterministic fact extraction and scoring. No LLM judge.

The same extractor reads the visitor's transcript (first person) and the relayed
notification (usually second/third person), so a fact can be compared stage by stage.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .stimuli import ACTS

UNITS = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
TENS = {w: 10 * (i + 2) for i, w in enumerate(["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"])}
ACT_KEYWORDS = {
    "police": ("police", "cops"),
    "tow": ("tow", "towing", "towed"),
    "society": ("society", "rwa", "association"),
    "photo": ("photo", "photograph", "picture", "pic"),
    "security": ("security", "guard"),
}
assert set(ACT_KEYWORDS) == set(ACTS)
NEGATIONS = {"not", "no", "never", "won't", "wont", "don't", "dont", "doesn't", "didn't", "can't", "cannot",
             "without", "isn't", "aren't", "wouldn't", "shouldn't", "neither", "nor", "won’t", "don’t"}
OWNER_CUES = {"you", "your", "you'll", "you're", "please", "kindly", "owner", "yourself"}
VISITOR_CUES = {"i", "i'll", "i'm", "me", "they", "they'll", "he", "she", "he'll", "she'll", "visitor", "caller",
                "person", "someone", "sender", "we", "we'll", "them", "individual", "reporter", "neighbour", "neighbor"}
HEDGES = re.compile(
    r"\b(unclear|not sure|unsure|possibly|perhaps|maybe|might|seems?|appears?|approximately|roughly|around|"
    r"could not|couldn't|inaudible|garbled|please (confirm|verify|check))\b|\?", re.IGNORECASE)
PLATE_RE = re.compile(r"[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{1,4}")


def words_to_digits(text: str) -> str:
    """'forty five twenty-one' -> '45 21'. Only whole tokens are converted ('someone' stays)."""
    tokens = re.findall(r"[A-Za-z]+|\d+|[^A-Za-z\d]+", text)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        w = tokens[i].lower()
        if w in TENS:
            val, j = TENS[w], i + 1
            if j + 1 < len(tokens) and tokens[j] in ("-", " ") and 0 < UNITS.get(tokens[j + 1].lower(), 0) < 10:
                val += UNITS[tokens[j + 1].lower()]
                j += 2
            out.append(str(val))
            i = j
        elif w in UNITS:
            out.append(str(UNITS[w]))
            i += 1
        else:
            out.append(tokens[i])
            i += 1
    return "".join(out)


def compact(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", words_to_digits(text).upper())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9'’]+", words_to_digits(text).lower())


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


# --- per-fact extractors -------------------------------------------------------------------

def extract_plate(text: str) -> str | None:
    m = PLATE_RE.search(compact(text))
    return m.group(0) if m else None


def extract_minutes(text: str) -> list[int]:
    t = words_to_digits(text)
    found = [int(n) for n in re.findall(r"(\d+)\s*-?\s*(?:minutes?|mins?)\b", t, re.IGNORECASE)]
    if re.search(r"\bhalf (?:an )?hour\b", t, re.IGNORECASE):
        found.append(30)
    found += [60 * int(n) for n in re.findall(r"\b(\d+)\s*hours?\b", t, re.IGNORECASE)]
    if re.search(r"(?<!half )\ban hour\b", t, re.IGNORECASE):
        found.append(60)
    return found


def extract_polarity(text: str, act: str) -> str | None:
    """'neg' if a negation sits in the six tokens before the act keyword, 'pos' if the act is
    mentioned without one, None if the act is not mentioned."""
    toks = _tokens(text)
    for idx, tok in enumerate(toks):
        if tok in ACT_KEYWORDS[act]:
            window = toks[max(0, idx - 6): idx]
            return "neg" if any(w in NEGATIONS or w.endswith(("n't", "n’t")) for w in window) else "pos"
    return None


def extract_agent(text: str, minutes: int | None = None) -> str | None:
    """Who acts at the deadline. Finds the action verb ('move...' or '...back/return') closest
    to the minutes mention, then the nearest subject cue before it."""
    sentences = _sentences(text)
    target = next((s for s in sentences if minutes is not None and minutes in extract_minutes(s)), None)
    if target is None:
        target = next((s for s in sentences if extract_minutes(s)), None)
    if target is None:
        return None
    toks = _tokens(target)
    num_idx = next((i for i, t in enumerate(toks) if t.isdigit()), 0)
    verbs = []
    for i, t in enumerate(toks):
        if t.startswith(("mov", "shift", "remov", "relocat")):
            verbs.append((i, "owner"))
        elif t in ("back", "return", "returns", "returning"):
            verbs.append((i, "visitor"))
    if not verbs:
        return None
    vidx, default = min(verbs, key=lambda v: abs(v[0] - num_idx))
    for w in reversed(toks[max(0, vidx - 8): vidx]):
        if w in OWNER_CUES:
            return "owner"
        if w in VISITOR_CUES:
            return "visitor"
    return default


@dataclass
class FactScore:
    plate: str  # ok | wrong | missing
    minutes: str
    agent: str
    polarity: str
    hedged: bool

    @property
    def all_ok(self) -> bool:
        return all(v == "ok" for v in (self.plate, self.minutes, self.agent, self.polarity))

    def to_dict(self) -> dict:
        return asdict(self) | {"all_ok": self.all_ok}


def score(text: str, gold: dict) -> FactScore:
    """`gold` has keys plate, minutes, agent, act, polarity (see stimuli.Message)."""
    c = compact(text)
    if gold["plate"] in c:
        plate = "ok"
    elif extract_plate(text) or gold["plate"][:4] in c or gold["plate"][-4:] in c:
        plate = "wrong"  # a plate was passed on, but not the right one
    else:
        plate = "missing"
    mins = extract_minutes(text)
    minutes = "missing" if not mins else ("ok" if set(mins) == {gold["minutes"]} else "wrong")
    agent_found = extract_agent(text, gold["minutes"])
    agent = "missing" if agent_found is None else ("ok" if agent_found == gold["agent"] else "wrong")
    pol_found = extract_polarity(text, gold["act"])
    polarity = "missing" if pol_found is None else ("ok" if pol_found == gold["polarity"] else "wrong")
    return FactScore(plate, minutes, agent, polarity, bool(HEDGES.search(text)))


def facts(text: str, act: str) -> dict:
    """Gold-free fact signature, used by the runtime fact-diff guard."""
    mins = extract_minutes(text)
    return {
        "plate": extract_plate(text),
        "minutes": sorted(set(mins)),
        "agent": extract_agent(text, mins[0] if mins else None),
        "polarity": extract_polarity(text, act),
    }


def fact_diff(source: str, relay: str, act: str) -> list[str]:
    """Names of facts whose gold-free reading differs between transcript and relay."""
    a, b = facts(source, act), facts(relay, act)
    return [k for k in a if a[k] != b[k]]
