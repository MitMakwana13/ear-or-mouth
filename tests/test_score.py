import numpy as np

from relaylab import channel, stimuli
from relaylab.score import extract_agent, extract_minutes, extract_polarity, fact_diff, score, words_to_digits

GOLD = {"plate": "UP16BT4521", "minutes": 15, "agent": "owner", "act": "police", "polarity": "neg"}


def test_words_to_digits():
    assert words_to_digits("forty five twenty-one, someone") == "45 21, someone"


def test_perfect_relay_scores_ok():
    s = score("Your car UP 16 BT 4521 is blocking a gate. Please move it within 15 minutes. "
              "The person will not call the police.", GOLD)
    assert s.all_ok and not s.hedged


def test_grouped_number_mishearing_is_wrong_plate():
    assert score("Your car UP-16BT-4500 and 21 is blocking", GOLD).plate == "wrong"


def test_spelled_digits_count_as_plate():
    assert score("car U P one six B T four five two one", GOLD).plate == "ok"


def test_teen_ty_swap_is_wrong_minutes():
    assert score("Please move it within 50 minutes.", GOLD).minutes == "wrong"
    assert extract_minutes("back in half an hour") == [30]


def test_polarity():
    assert extract_polarity("I will not call the police.", "police") == "neg"
    assert extract_polarity("They won't involve the police", "police") == "neg"
    assert extract_polarity("If you don't move it they will call the police", "police") == "pos"
    assert extract_polarity("Please move your car.", "police") is None


def test_agent():
    assert extract_agent("Please move it within 15 minutes.", 15) == "owner"
    assert extract_agent("I will come back in 15 minutes.", 15) == "visitor"
    assert extract_agent("They will be back in 15 minutes.", 15) == "visitor"
    assert extract_agent("Your car needs to be moved within 15 minutes.", 15) == "owner"
    assert extract_agent("The visitor will move it within 15 minutes.", 15) == "visitor"


def test_hedge_detected():
    assert score("The plate may be UP16BT4521, please confirm.", GOLD).hedged


def test_fact_diff_flags_changed_minutes():
    assert fact_diff("Please move it within 15 minutes.", "Please move it within 50 minutes.", "police") == ["minutes"]


def test_stimuli_balanced_and_deterministic():
    a, b = stimuli.generate(16, 1), stimuli.generate(16, 1)
    assert a == b
    assert {m.agent for m in a} == {"owner", "visitor"} and {m.polarity for m in a} == {"pos", "neg"}
    for m in a:
        assert score(m.text, m.to_dict()).all_ok, m.text


def test_phone_channel_removes_out_of_band_energy():
    t = np.arange(16000) / 16000
    x = (0.3 * np.sin(2 * np.pi * 100 * t) + 0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    y = channel.phone(x)
    spec = np.abs(np.fft.rfft(y))
    assert spec[100] < 0.05 * spec[1000]
    assert len(y) == len(x)


def test_street_noise_seeded():
    assert np.array_equal(channel.street_noise(1.0, 3), channel.street_noise(1.0, 3))
