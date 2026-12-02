"""The rep counter of the live page: swings of the accelerometer, counted only when accepted."""

import json
import math

import numpy as np
from fastapi.testclient import TestClient

from uaar.live.reps import RepCounter
from uaar.live.server import make_app


def stream(seconds, hz, amp_g=0.6, axis=0, t0=0.0, seq0=0, noise=0.01, seed=0):
    """Raw rows of a wrist swinging at ``hz`` with ``amp_g`` on one accelerometer axis."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(int(seconds * 50)):
        t = t0 + i / 50
        acc = rng.normal(0, noise, 3)
        acc[2] += 1.0
        if hz > 0:
            acc[axis] += amp_g * math.sin(2 * math.pi * hz * (t - t0))
        counts = np.round(acc * 4096).astype(int)
        rows.append([round(t * 1000), *(int(c) for c in counts), 0, 0, 0, 2, (seq0 + i) % 65536])
    return rows


def run(counter, rows, answer):
    """Feed rows one second at a time; ``answer(t_end)`` gives (label, unknown)."""
    state = counter.state()
    for i in range(0, len(rows), 50):
        chunk = rows[i : i + 50]
        counter.add_samples(chunk)
        t_end = chunk[-1][0] / 1000
        state = counter.on_window(t_end, *answer(t_end))
    return state


def test_counts_slow_and_fast_repetitions():
    for hz, seconds, axis in ((0.4, 30, 0), (1.2, 20, 1)):
        c = RepCounter()
        s = run(c, stream(seconds, hz, axis=axis), lambda t: ("Curl", False))
        expected = hz * seconds
        assert abs(s["set_reps"] - expected) <= 2, (hz, s)
        assert s["label"] == "Curl" and s["totals"] == {"Curl": s["set_reps"]}


def test_nothing_is_counted_at_rest_or_while_unknown():
    still = run(RepCounter(), stream(20, 0.0), lambda t: ("Curl", False))
    assert still["set_reps"] == 0 and still["totals"] == {}
    c = RepCounter()
    moving = run(c, stream(20, 0.5), lambda t: ("Curl", True))
    assert moving["set_reps"] == 0 and moving["totals"] == {} and moving["unknown"] is True
    assert moving["label"] is None


def test_reps_go_to_the_exercise_the_model_names_and_sets_end():
    c = RepCounter()
    rows = stream(20, 0.5) + stream(20, 0.5, axis=1, t0=20.0, seq0=1000, seed=1)
    s = run(c, rows, lambda t: ("Curl", False) if t < 20 else ("Lateral raise", False))
    assert set(s["totals"]) == {"Curl", "Lateral raise"}
    assert abs(s["totals"]["Curl"] - 10) <= 2 and abs(s["totals"]["Lateral raise"] - 10) <= 2
    assert s["label"] == "Lateral raise" and s["set_reps"] == s["totals"]["Lateral raise"]

    # six seconds of "unknown" end the set; the totals stay
    rest = stream(6, 0.0, t0=40.0, seq0=2000)
    s = run(c, rest, lambda t: ("Curl", True))
    assert s["label"] is None and s["set_reps"] == 0 and s["totals"]["Curl"] >= 8
    c.reset()
    assert c.state() == {"label": None, "unknown": True, "set_reps": 0, "totals": {}}


def test_a_gap_in_the_stream_restarts_the_filters():
    c = RepCounter()
    c.add_samples(stream(5, 0.5))
    c.add_samples(stream(1, 0.5, t0=60.0))  # a new stream, 55 s later
    assert c._n == 50 and c.candidates == []


class _Always:
    """A predictor that accepts everything as one exercise, or rejects everything."""

    tau = 0.5

    def __init__(self, name, unknown):
        self.name, self.title, self.unknown = name, name.title(), unknown
        self.classes = ["Curl"]

    def predict(self, X):
        score = 0.9 if self.unknown else 0.1
        return {"label": "Curl", "p": 0.9, "score": score, "tau": 0.5, "probs": {"Curl": 0.9}}


def test_the_server_reports_reps_of_the_chosen_card():
    app = make_app([_Always("plain", True), _Always("edl", False)], reps_card="edl")
    with TestClient(app).websocket_connect("/ws") as ws:
        status = json.loads(ws.receive_text())
        assert status["reps_card"] == "edl"
        rows = stream(12, 0.5)
        last = None
        for i in range(0, len(rows), 25):
            ws.send_text(json.dumps({"type": "samples", "samples": rows[i : i + 25]}))
        for _ in range(11):  # 12 s of data: 11 windows
            last = json.loads(ws.receive_text())
        assert last["type"] == "prediction" and last["reps"]["label"] == "Curl"
        assert 3 <= last["reps"]["set_reps"] <= 7 and last["reps"]["unknown"] is False
        ws.send_text(json.dumps({"type": "reps_reset"}))
        ws.send_text(json.dumps({"type": "samples", "samples": stream(1, 0, t0=12.0, seq0=600)}))
        after = json.loads(ws.receive_text())
        assert after["reps"]["totals"] == {} and after["reps"]["set_reps"] == 0

    # without a chosen card the messages carry no rep state
    with TestClient(make_app([_Always("edl", False)])).websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["reps_card"] is None
        ws.send_text(json.dumps({"type": "samples", "samples": stream(2, 0.5)}))
        assert "reps" not in json.loads(ws.receive_text())


def test_the_page_can_switch_the_card_that_counts():
    """``reps_choices`` are the cards the page may switch the counter to, per connection."""
    cards = [_Always("plain", False), _Always("edl", False), _Always("mcdropout", True)]
    app = make_app(cards, reps_card="edl", reps_choices=["edl", "mcdropout"])

    def after(ws, message, second):
        """The rep state of the next window after sending ``message``."""
        ws.send_text(json.dumps(message))
        rows = stream(1, 0.5, t0=float(second), seq0=50 * second)
        ws.send_text(json.dumps({"type": "samples", "samples": rows}))
        return json.loads(ws.receive_text())["reps"]

    with TestClient(app).websocket_connect("/ws") as ws:
        status = json.loads(ws.receive_text())
        assert (status["reps_card"], status["reps_choices"]) == ("edl", ["edl", "mcdropout"])
        ws.send_text(json.dumps({"type": "samples", "samples": stream(2, 0.5)}))
        first = json.loads(ws.receive_text())["reps"]
        assert (first["card"], first["unknown"]) == ("edl", False)
        other = after(ws, {"type": "reps_card", "card": "mcdropout"}, 2)
        assert (other["card"], other["unknown"]) == ("mcdropout", True)  # this card rejects
        # a card that is not offered, or not a card at all, changes nothing
        assert after(ws, {"type": "reps_card", "card": "plain"}, 3)["card"] == "mcdropout"
        assert after(ws, {"type": "reps_card", "card": "nope"}, 4)["card"] == "mcdropout"
        back = after(ws, {"type": "reps_card", "card": "edl"}, 5)
        assert (back["card"], back["unknown"]) == ("edl", False)
    # another connection starts with the configured card again
    with TestClient(app).websocket_connect("/ws") as ws:
        json.loads(ws.receive_text())
        ws.send_text(json.dumps({"type": "samples", "samples": stream(2, 0.5)}))
        assert json.loads(ws.receive_text())["reps"]["card"] == "edl"

    # without choices the configured card is the only one
    with TestClient(make_app(cards, reps_card="edl")).websocket_connect("/ws") as ws:
        assert json.loads(ws.receive_text())["reps_choices"] == ["edl"]
