"""A repetition counter that only counts while a model accepts the movement.

This is the "one model at work" view of the live page (docs/decisions.md, 2026-11-30): the
taught EDL model decides, window by window, whether the wearer is doing one of the known
exercises; repetitions are counted only then and are credited to that exercise. While the
model answers "unknown" nothing is counted. Written for UAAR; it shares no code with any other
project.

The counter itself is plain signal processing on the accelerometer, sample by sample:

1. Remove the slow part of the signal (gravity and posture) with a 1 s moving average and
   smooth what is left over 0.15 s. The average is kept short so that the counter settles
   within a few seconds after the arm changes posture between two movements.
2. Follow the direction in which the wrist moves most: the main direction of the last 3 s
   of that signal (the first principal direction, tracked with one power-iteration step per
   sample). A single sensor axis is not enough: in a slow press the motion is spread over all
   three axes and "the axis that moves most" keeps changing.
3. A repetition is one full swing along that direction: the signal rises above ``+h`` and then
   falls below ``-h``, where ``h`` is half the recent standard deviation and at least
   ``min_swing_g``. Two repetitions are at least ``min_period_s`` apart.

Each detected swing is a *candidate* with a time stamp. The next model window that covers it
decides: accepted as exercise X, it becomes a repetition of X; answered "unknown", it is
dropped.
"""

from __future__ import annotations

import math

from uaar.data import wearable as w


class RepCounter:
    """Counts repetitions of the exercise the model currently accepts.

    Args:
        fs: sample rate in Hz.
        min_swing_g: smallest half-swing, in g, that can count (rejects sensor noise and
            small posture changes).
        min_period_s: shortest time between two repetitions.
        idle_s: a set ends when the model has answered "unknown" for this long.
    """

    def __init__(
        self,
        fs: float = w.SAMPLE_RATE_HZ,
        min_swing_g: float = 0.08,
        min_period_s: float = 0.5,
        idle_s: float = 5.0,
    ):
        self.fs = fs
        self.min_swing = min_swing_g
        self.min_period = min_period_s
        self.idle_s = idle_s
        self._a_slow = 1.0 - math.exp(-1.0 / (1.0 * fs))  # 1 s baseline
        self._a_fast = 1.0 - math.exp(-1.0 / (0.15 * fs))  # 0.15 s smoothing
        self._a_var = 1.0 - math.exp(-1.0 / (3.0 * fs))  # 3 s variance
        self.reset()

    def reset(self) -> None:
        """Forget the signal state and all counts."""
        self._reset_signal()
        self.label: str | None = None
        self.set_reps = 0
        self.totals: dict[str, int] = {}
        self.unknown = True
        self._last_known_t: float | None = None

    def _reset_signal(self) -> None:
        self._base: list[float] | None = None
        self._smooth = [0.0, 0.0, 0.0]
        self._cov = [[0.0] * 3 for _ in range(3)]  # covariance of the smoothed signal, 3 s
        self._dir = [1.0, 0.0, 0.0]  # unit vector: the main direction of motion
        self._high = False
        self._last_rep_t = -1e9
        self._last_t: float | None = None
        self._n = 0
        self.candidates: list[float] = []

    # ---- signal ------------------------------------------------------------------------------
    def add_samples(self, rows: list[list[int]]) -> None:
        """Feed raw rows ``[t_ms, ax, ay, az, gx, gy, gz, flags, seq]`` (counts)."""
        for r in rows:
            t = int(r[0]) / 1000.0
            a = [int(r[1 + i]) / w.ACC_LSB_PER_G for i in range(3)]
            if self._last_t is not None and not (0.0 < t - self._last_t < 0.5):
                self._reset_signal()  # a gap or a new stream: start the filters again
            self._last_t = t
            if self._base is None:
                self._base = a[:]
            self._n += 1
            d = self._smooth
            for i in range(3):
                self._base[i] += self._a_slow * (a[i] - self._base[i])
                d[i] += self._a_fast * (a[i] - self._base[i] - d[i])
            cov = self._cov
            for i in range(3):
                for j in range(3):
                    cov[i][j] += self._a_var * (d[i] * d[j] - cov[i][j])
            # one power-iteration step keeps ``_dir`` on the first principal direction; it
            # cannot flip sign from one sample to the next, so a swing keeps its sign
            v = self._dir
            u = [sum(cov[i][j] * v[j] for j in range(3)) for i in range(3)]
            norm = math.sqrt(sum(x * x for x in u))
            if norm > 1e-12:
                v = self._dir = [x / norm for x in u]
            if self._n < self.fs:  # the first second only settles the filters
                continue
            s = sum(d[i] * v[i] for i in range(3))
            var = sum(v[i] * cov[i][j] * v[j] for i in range(3) for j in range(3))
            h = max(0.5 * math.sqrt(max(var, 0.0)), self.min_swing)
            if not self._high and s > h:
                self._high = True
            elif self._high and s < -h:
                self._high = False
                if t - self._last_rep_t >= self.min_period:
                    self._last_rep_t = t
                    self.candidates.append(t)

    # ---- the model's decision ----------------------------------------------------------------
    def on_window(self, t_end: float, label: str, unknown: bool) -> dict:
        """Apply the model's answer for the window ending at ``t_end`` (seconds).

        Candidates up to ``t_end`` are counted for ``label`` if the model accepted the window,
        and dropped if it answered "unknown". Returns :meth:`state`.
        """
        due = [t for t in self.candidates if t <= t_end + 1e-6]
        self.candidates = [t for t in self.candidates if t > t_end + 1e-6]
        self.unknown = bool(unknown)
        if unknown:
            if self._last_known_t is not None and t_end - self._last_known_t >= self.idle_s:
                self.label, self.set_reps = None, 0  # the set is over
        else:
            if label != self.label:
                self.label, self.set_reps = label, 0  # a new set of another exercise
            self._last_known_t = t_end
            self.set_reps += len(due)
            if due:
                self.totals[label] = self.totals.get(label, 0) + len(due)
        return self.state()

    def state(self) -> dict:
        """``label`` (exercise of the current set, or None), ``unknown`` (the model's last
        answer), ``set_reps`` and ``totals`` (per exercise)."""
        return {
            "label": self.label,
            "unknown": self.unknown,
            "set_reps": self.set_reps,
            "totals": dict(self.totals),
        }
