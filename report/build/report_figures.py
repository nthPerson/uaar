"""The two generated figures of the final report (report/build/report.js places them).

    uv run python report/build/report_figures.py

``fig_unknown_accepted.png``  share of unknown-exercise windows accepted, plain against taught,
                              read from reports/tables/scores_by_protocol.csv
``fig_class_sizes.png``       minutes per eligible RecoFit class in two columns: the compact
                              form of eda_class_sizes.png, drawn from the same numbers (eda.load)

Both are sized for the page they are printed on (3.25 in and 6.5 in wide) at 300 dpi.
"""

from __future__ import annotations

from pathlib import Path

import eda  # the exploratory script next to this file: data loading, colours, short names
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

plt.switch_backend("Agg")

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "assets"
DPI = 300

INK, SECONDARY, MUTED, GRID = eda.INK, eda.SECONDARY, eda.MUTED, eda.GRID
PLAIN, TAUGHT = "#898781", "#2a78d6"  # neutral baseline against one accent

# (method, plain score, taught score, label on the axis); the scores are the ones of Table 2.
ROWS = [
    ("logreg", "msp", None, "Logistic\nregression"),
    ("softmax", "msp", "msp", "Softmax\nnetwork"),
    ("mcdropout", "entropy", "entropy", "MC Dropout\n(entropy)"),
    ("edl", "vacuity", "vacuity", "EDL\n(vacuity)"),
]


def fig_unknown_accepted() -> Path:
    t = pd.read_csv(REPO / "reports" / "tables" / "scores_by_protocol.csv")

    def cell(protocol: str, method: str, score: str) -> tuple[float, float]:
        r = t[(t.protocol == protocol) & (t.method == method) & (t.score == score)]
        assert len(r) == 1 and int(r.n_runs.iloc[0]) == 15, (protocol, method, score)
        return 100 * float(r.unknown_accepted_mean.iloc[0]), 100 * float(
            r.unknown_accepted_sd.iloc[0]
        )

    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.25, 2.15))
    w, gap = 0.36, 0.03
    for i, (method, s_plain, s_taught, _) in enumerate(ROWS):
        bars = [(i - (w + gap) / 2, PLAIN, cell("k4plain", method, s_plain))]
        if s_taught:
            bars.append((i + (w + gap) / 2, TAUGHT, cell("k4taught", method, s_taught)))
        else:
            # No taught logistic regression exists; the report's caption says so.
            ax.text(i + (w + gap) / 2, 2, "n/a", ha="center", va="bottom", color=SECONDARY)
        for x, colour, (mean, sd) in bars:
            ax.bar(x, mean, w, color=colour, zorder=3)
            ax.errorbar(x, mean, yerr=sd, color=SECONDARY, lw=0.7, capsize=1.5, capthick=0.7,
                        zorder=4)  # fmt: skip
            label = f"{mean:.0f}" if mean >= 10 else f"{mean:.1f}"
            ax.text(x, mean + sd + 1.5, label, ha="center", va="bottom", color=INK)
            print(f"{method:10s} {colour} {mean:5.1f} ± {sd:4.1f}")
    ax.set_xticks(range(len(ROWS)), [r[3] for r in ROWS])
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("unknown-exercise windows\naccepted (%)")
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.legend(
        handles=[Patch(color=PLAIN, label="Plain"), Patch(color=TAUGHT, label="Taught")],
        loc="upper right", ncols=2, frameon=False, handlelength=1.2, columnspacing=1.0,
        borderaxespad=0.0, bbox_to_anchor=(1.0, 1.08),
    )  # fmt: skip
    fig.tight_layout(pad=0.4)
    path = OUT / "fig_unknown_accepted.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def fig_class_sizes() -> Path:
    d = eda.load()
    stats, known, lookalike = d["stats"], d["known"], d["lookalike"]  # sorted, largest first
    half = (len(stats) + 1) // 2
    plt.rcParams.update({"font.size": 6.5, "hatch.linewidth": 0.8})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), sharex=True)
    for ax, part in zip(axes, (stats.iloc[:half], stats.iloc[half:]), strict=True):
        y = np.arange(len(part))[::-1]
        for yi, (label, row) in zip(y, part.iterrows(), strict=True):
            style = {"color": MUTED}
            if label in known:
                style = {"color": eda.KNOWN_COLOUR[label]}
            elif label in lookalike:
                style = {"color": eda.LOOKALIKE, "hatch": "////", "edgecolor": "white", "lw": 0}
            ax.barh(yi, row.minutes, 0.72, zorder=3, **style)
            ax.text(row.minutes + 1.5, yi, f"{int(row.subjects)}", va="center", color=SECONDARY)
        ax.set_yticks(y, [eda.short(s) for s in part.index])
        for tick, label in zip(ax.get_yticklabels(), part.index, strict=True):
            if label in known:
                tick.set_fontweight("bold")
            elif label in lookalike:
                tick.set_fontstyle("italic")
        ax.set_ylim(-0.6, half - 0.4)
        ax.set_xlim(0, 160)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("minutes of data")
    fig.legend(
        handles=[
            Patch(color=INK, label="known exercise (bold, coloured bar)"),
            Patch(facecolor=eda.LOOKALIKE, hatch="////", edgecolor="white", lw=0,
                  label="variant of a known exercise (italic)"),
            Patch(color=MUTED, label="other exercise: background or held out"),
        ],
        loc="lower center", ncols=3, frameon=False, handlelength=1.6, columnspacing=1.6,
        borderaxespad=0.0,
    )  # fmt: skip
    fig.tight_layout(pad=0.4, w_pad=1.2, rect=(0, 0.075, 1, 1))
    path = OUT / "fig_class_sizes.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for p in (fig_unknown_accepted(), fig_class_sizes()):
        print("wrote", p.relative_to(REPO))
