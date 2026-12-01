"""Exploratory figures of the RecoFit windows for the report, and the numbers the docs cite.

    uv run python report/build/eda.py

Reads ``data/processed/recofit/windows`` (nothing under ``data/`` is written) and writes
``report/assets/eda_class_sizes.png``, ``eda_subject_exercise.png`` and ``eda_signals.png``.
The numbers quoted in docs/data-pipeline.md, section "Exploratory analysis", are printed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch

from uaar.config import Config
from uaar.data import registry, splits

plt.switch_backend("Agg")

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "assets"
DPI = 200  # 8 in wide -> 1600 px

INK, SECONDARY, MUTED, GRID = "#0b0b0b", "#52514e", "#b9b7b0", "#e1e0d9"
LOOKALIKE, ABSENT = "#898781", "#f1f0ec"
# Known-exercise colours, keyed by the RecoFit label (configs/known4_recofit.yaml).
KNOWN_COLOUR = {
    "Two-arm Dumbbell Curl (both arms, not alternating)": "#eda100",
    "Shoulder Press (dumbbell)": "#1baf7a",
    "Lateral Raise": "#eb6834",
    "Jumping Jacks": "#2a78d6",
}
# Shorter display names for the longest labels (the data keep the full strings).
SHORT = {
    "Two-arm Dumbbell Curl (both arms, not alternating)": "Two-arm Dumbbell Curl",
    "Triceps Kickback (knee on bench) (label spans both arms)": "Triceps Kickback (knee on bench)",
    "Dumbbell Row (knee on bench) (label spans both arms)": "Dumbbell Row (knee on bench)",
    "Lunge (alternating both legs, weight optional)": "Lunge (alternating legs)",
    "Squat (arms in front of body, parallel to ground)": "Squat (arms in front of body)",
    "Sit-up (hands positioned behind head)": "Sit-up (hands behind head)",
    "Dynamic Stretch (at your own pace)": "Dynamic Stretch (own pace)",
    "Static Stretch (at your own pace)": "Static Stretch (own pace)",
}
# The four participant groups of docs/data-pipeline.md ("cohorts"), each named by the labels
# the docs give as examples of its exercise list. A subject belongs to a group when it has
# single-file windows of at least one of these labels.
GROUPS = {
    "Group 1": [
        "Two-arm Dumbbell Curl (both arms, not alternating)",
        "Dip",
        "Burpee",
        "Shoulder Press (dumbbell)",
    ],
    "Group 2": ["Lateral Raise", "Jump Rope", "Crunch", "Kettlebell Swing"],
    "Group 3": ["Bicep Curl", "Squat", "Sit-ups", "Pushups", "Jumping Jacks"],
    "Group 4": ["Running (treadmill)", "Elliptical machine", "Rowing machine"],
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SECONDARY,
        "axes.edgecolor": MUTED,
        "xtick.color": SECONDARY,
        "ytick.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.color": "white",
        "hatch.linewidth": 1.0,
    }
)


def short(label: str) -> str:
    return SHORT.get(label, label)


def title(fig: plt.Figure, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=INK)


def load() -> dict:
    """Windows, config and the per-class tables every figure uses."""
    cfg = Config.load(None, [])
    hop = float(cfg.data.hop_s)
    nonex = list(cfg.get("split.nonexercise_labels", []))
    source = cfg.get("split.class_source")
    spec = yaml.safe_load((REPO / "configs" / "known4_recofit.yaml").read_text())
    X, meta = registry.load_windows("recofit")
    eligible = splits.eligible_classes(
        meta, cfg.split.min_subjects, cfg.split.min_minutes, hop, exclude=nonex, source=source
    )
    single = meta[meta["source"].astype(str) == source]
    cls = single[single["label"].isin(eligible)]
    stats = cls.groupby("label").agg(subjects=("subject", "nunique"), windows=("subject", "size"))
    stats["minutes"] = stats["windows"] * hop / 60.0
    stats = stats.sort_values("minutes", ascending=False)
    return {
        "cfg": cfg,
        "hop": hop,
        "nonex": nonex,
        "X": X,
        "meta": meta,
        "single": single,
        "eligible": eligible,
        "cls": cls,
        "stats": stats,
        "known": list(spec["known"]),
        "lookalike": list(spec.get("lookalike") or []),
    }


# ---- Numbers ---------------------------------------------------------------------------------
def report_numbers(d: dict) -> None:
    meta, cls, stats, hop = d["meta"], d["cls"], d["stats"], d["hop"]
    src = meta["source"].astype(str)
    lab = meta["label"].astype(str)
    print("== windows")
    print(
        f"all windows: {len(meta):,} ({(src == 'single').sum():,} single, "
        f"{(src == 'multi').sum():,} multi); subjects: {meta['subject'].nunique()}"
    )
    nonex_multi = meta[(src == "multi") & lab.isin(d["nonex"])]
    all_cls = meta[(src == "single") & (lab != "") & ~lab.isin(d["nonex"])]
    print(
        f"class windows (single, all {all_cls['label'].nunique()} labels): {len(all_cls):,}; "
        f"of the {len(d['eligible'])} eligible classes: {len(cls):,}; "
        f"non-exercise windows (multi): {len(nonex_multi):,}"
    )
    # The duplicate: the same exercise labels counted in the multi file.
    multi_cls = meta[(src == "multi") & lab.isin(d["eligible"])]
    print(
        f"windows of the 38 classes in the multi file too: {len(multi_cls):,} "
        f"({len(multi_cls) / len(cls):.3f} x the single file)"
    )

    print("== class sizes (minutes = windows x hop / 60)")
    mins = stats["minutes"]
    print(
        f"minutes per class: min {mins.min():.1f} ({mins.idxmin()}), median {mins.median():.1f}, "
        f"max {mins.max():.1f} ({mins.idxmax()}); max/min {mins.max() / mins.min():.1f}"
    )
    print(
        f"subjects per class: min {stats['subjects'].min()}, median "
        f"{stats['subjects'].median():.0f}, max {stats['subjects'].max()} "
        f"({stats['subjects'].idxmax()})"
    )
    rank = {c: i + 1 for i, c in enumerate(stats.index)}
    for c in d["known"] + d["lookalike"]:
        role = "known" if c in d["known"] else "look-alike"
        r = stats.loc[c]
        print(
            f"  {role:10s} {short(c):28s} {r['minutes']:5.1f} min, "
            f"{int(r['subjects']):2d} subjects, {int(r['windows']):5d} windows, "
            f"rank {rank[c]} of {len(stats)}"
        )
    print(
        f"total minutes of the 38 classes: {stats['minutes'].sum():.1f} "
        f"({stats['windows'].sum() * hop / 3600:.1f} h)"
    )

    print("== subjects x exercises")
    pres = presence(d)
    per_subj = pres.sum(axis=1)
    has = per_subj[per_subj > 0]
    print(
        f"subjects with windows of an eligible class: {len(has)} of {len(pres)}; "
        f"classes per such subject: min {has.min()}, median {has.median():.0f}, "
        f"max {has.max()} (of {pres.shape[1]})"
    )
    print(
        f"cells filled: {int(pres.to_numpy().sum())} of {pres.size} ({pres.to_numpy().mean():.0%})"
    )
    member = group_membership(d)
    n_groups = member.sum(axis=1)
    for g in GROUPS:
        only = member[g] & (n_groups == 1)
        print(
            f"  {g}: {int(member[g].sum())} subjects, {int(only.sum())} in this group only; "
            f"eligible classes of this group: {sum(1 for c in class_group(d).values() if c == g)}"
        )
    print(
        f"subjects in exactly one group: {int((n_groups == 1).sum())}; in two or more: "
        f"{int((n_groups >= 2).sum())}; in none: {int((n_groups == 0).sum())}"
    )
    none = sorted(per_subj.index[per_subj == 0])
    print(
        f"subjects without eligible-class windows: {len(none)}, all in group 4 only: "
        f"{bool(member.loc[none, 'Group 4'].all() and (n_groups[none] == 1).all())}"
    )

    print("== twin labels (configs/near_unknown_recofit.yaml, tied)")
    near = yaml.safe_load((REPO / "configs" / "near_unknown_recofit.yaml").read_text())
    subj = d["single"].groupby("label")["subject"].agg(set)
    for a, b in near.get("tied") or []:
        sa, sb = subj.get(a, set()), subj.get(b, set())
        print(f"  {short(a)} ({len(sa)}) / {short(b)} ({len(sb)}): {len(sa & sb)} subjects in both")


def presence(d: dict) -> pd.DataFrame:
    """Boolean subjects x eligible classes: the subject has single-file windows of the class."""
    tab = pd.crosstab(d["cls"]["subject"], d["cls"]["label"]) > 0
    subjects = sorted(d["meta"]["subject"].astype(str).unique(), key=_subject_key)
    return tab.reindex(index=subjects, columns=d["stats"].index, fill_value=False)


def group_membership(d: dict) -> pd.DataFrame:
    """Boolean subjects x groups (a subject may belong to several)."""
    s = d["single"]
    subjects = sorted(d["meta"]["subject"].astype(str).unique(), key=_subject_key)
    out = {}
    for g, labels in GROUPS.items():
        did = set(s.loc[s["label"].isin(labels), "subject"].astype(str))
        out[g] = [x in did for x in subjects]
    return pd.DataFrame(out, index=subjects)


def class_group(d: dict) -> dict[str, str]:
    """Each eligible class -> the group whose members hold most of its subjects."""
    member = group_membership(d)
    pres = presence(d)
    return {c: max(GROUPS, key=lambda g, c=c: (pres[c] & member[g]).sum()) for c in pres.columns}


def _subject_key(s: str) -> tuple[int, str]:
    return (int(s), s) if s.isdigit() else (10**9, s)


# ---- Figure 1: class sizes -------------------------------------------------------------------
def fig_class_sizes(d: dict) -> Path:
    stats = d["stats"].iloc[::-1]  # largest at the top
    known, look = set(d["known"]), set(d["lookalike"])
    fig, ax = plt.subplots(figsize=(8, 8.6))
    y = np.arange(len(stats))
    for yi, (c, r) in zip(y, stats.iterrows(), strict=True):
        if c in known:
            kw = {"color": KNOWN_COLOUR[c]}
        elif c in look:
            kw = {"color": LOOKALIKE, "hatch": "////", "linewidth": 0}
        else:
            kw = {"color": MUTED}
        ax.barh(yi, r["minutes"], height=0.72, **kw)
        ax.text(
            r["minutes"] + 1.2,
            yi,
            f"{int(r['subjects'])}",
            va="center",
            ha="left",
            fontsize=8.5,
            color=SECONDARY,
        )
    ax.set_yticks(y, [short(c) for c in stats.index], fontsize=9)
    for tick, c in zip(ax.get_yticklabels(), stats.index, strict=True):
        if c in known:
            tick.set_fontweight("bold")
        elif c in look:
            tick.set_fontstyle("italic")
    ax.set_ylim(-0.7, len(stats) + 0.5)
    ax.set_xlim(0, stats["minutes"].max() * 1.08)
    ax.axvline(d["cfg"].split.min_minutes, color=SECONDARY, lw=0.8, ls=(0, (3, 3)), zorder=0)
    ax.text(
        d["cfg"].split.min_minutes + 1.0,
        len(stats) - 0.05,
        f"eligibility floor: {d['cfg'].split.min_minutes:g} min and "
        f"{d['cfg'].split.min_subjects} subjects",
        fontsize=8.5,
        color=SECONDARY,
        va="center",
    )
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("minutes of 2 s windows (windows x 1 s hop / 60); number at bar end = subjects")
    handles = [
        tuple(Patch(color=KNOWN_COLOUR[c]) for c in d["known"]),
        Patch(facecolor=LOOKALIKE, hatch="////", linewidth=0),
        Patch(color=MUTED),
    ]
    ax.legend(
        handles,
        ["known (bold)", "look-alike (italic)", "background or held-out"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="lower right",
        frameon=False,
        fontsize=9,
        handlelength=3.2,
    )
    lo, hi = stats["minutes"].min(), stats["minutes"].max()
    title(
        fig, f"Eligible exercises have {lo:.0f} to {hi:.0f} minutes; Jumping Jacks is the smallest"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    return save(fig, "eda_class_sizes.png")


# ---- Figure 2: subjects x exercises ----------------------------------------------------------
def fig_subject_exercise(d: dict) -> Path:
    pres = presence(d)
    member = group_membership(d)
    n_groups = member.sum(axis=1)
    cgroup = class_group(d)

    # Subject blocks: each group's single-group subjects, then the subjects of several groups.
    blocks: list[tuple[str, list[str]]] = []
    for g in GROUPS:
        subs = [s for s in pres.index if member.loc[s, g] and n_groups[s] == 1]
        blocks.append((f"{g}\nonly", subs))
    multi = [s for s in pres.index if n_groups[s] >= 2]
    multi.sort(key=lambda s: (tuple(~member.loc[s].to_numpy()), _subject_key(s)))
    blocks.append(("2 or more\ngroups", multi))
    assert sum(len(b) for _, b in blocks) == len(pres), "every subject in exactly one block"

    # Class rows: by group, then by subjects (most first).
    rows: list[str] = []
    row_breaks: list[int] = []
    for g in GROUPS:
        cs = [c for c in pres.columns if cgroup[c] == g]
        cs.sort(key=lambda c: (-pres[c].sum(), c))
        if cs:
            if rows:
                row_breaks.append(len(rows))
            rows += cs

    gap = 3  # blank cells between blocks
    cols: list[str | None] = []
    spans = []
    for name, subs in blocks:
        if cols:
            cols += [None] * gap
        spans.append((name, len(cols), len(cols) + len(subs)))
        cols += subs
    known, look = set(d["known"]), set(d["lookalike"])

    # Row positions, with a half-row gap between the groups' exercise blocks.
    ypos = np.array([ri + 0.6 * sum(ri >= rb for rb in row_breaks) for ri in range(len(rows))])

    fig, ax = plt.subplots(figsize=(8, 7.6))
    for ri, c in enumerate(rows):
        on = KNOWN_COLOUR.get(c, LOOKALIKE if c in look else SECONDARY)
        for ci, s in enumerate(cols):
            if s is None:
                continue
            ax.add_patch(
                plt.Rectangle(
                    (ci, ypos[ri]), 0.86, 0.8, color=on if pres.loc[s, c] else ABSENT, lw=0
                )
            )
    ax.set_xlim(-0.5, len(cols) + 0.5)
    ax.set_ylim(ypos[-1] + 1.2, -3.4)
    ax.set_yticks(ypos + 0.4, [short(c) for c in rows], fontsize=8.5)
    for tick, c in zip(ax.get_yticklabels(), rows, strict=True):
        if c in known:
            tick.set_fontweight("bold")
        elif c in look:
            tick.set_fontstyle("italic")
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    for name, a, b in spans:
        if b == a:
            continue
        ax.plot([a, b - 0.14], [-0.6, -0.6], color=SECONDARY, lw=0.8, clip_on=False)
        ax.text(
            (a + b) / 2,
            -0.9,
            f"{name} ({b - a})",
            ha="center",
            va="bottom",
            fontsize=8,
            color=INK,
            linespacing=1.15,
        )
    # Which group each block of rows belongs to, at the right edge.
    starts = [0] + row_breaks + [len(rows)]
    names = [g for g in GROUPS if any(cgroup[c] == g for c in rows)]
    for g, a, b in zip(names, starts[:-1], starts[1:], strict=True):
        mid = (ypos[a] + ypos[b - 1] + 0.8) / 2
        ax.text(
            len(cols) + 0.9,
            mid,
            f"{g}\nexercises",
            rotation=90,
            ha="left",
            va="center",
            fontsize=8,
            color=SECONDARY,
            clip_on=False,
        )
    ax.set_xlabel(
        f"one column per subject ({len(pres)}), grouped by the lists they did; "
        "filled = has windows of the exercise",
        fontsize=9,
    )
    n_one = int((n_groups == 1).sum())
    title(fig, f"{n_one} of {len(pres)} subjects did the exercise list of one group only")
    fig.tight_layout(rect=(0, 0, 0.985, 0.975))
    return save(fig, "eda_subject_exercise.png")


# ---- Figure 3: signals -----------------------------------------------------------------------
def stitched(d: dict, subject: str, label: str, n_windows: int, skip: int = 5) -> np.ndarray:
    """Accelerometer (3, n_windows * hop samples) from consecutive windows of one recording."""
    s = d["single"]
    w = s[(s["subject"].astype(str) == subject) & (s["label"] == label)].sort_values("start_s")
    rec = w.groupby("recording_id").size().idxmax()
    w = w[w["recording_id"] == rec]
    starts = w["start_s"].to_numpy()
    hop_n = int(round(d["hop"] * d["X"].shape[2] / float(d["cfg"].data.window_s)))
    for k in range(skip, len(w) - n_windows + 1):
        if np.allclose(np.diff(starts[k : k + n_windows]), d["hop"], atol=0.01):
            idx = w.index.to_numpy()[k : k + n_windows]
            return np.concatenate([np.asarray(d["X"][i, :3, :hop_n]) for i in idx], axis=1)
    raise ValueError(f"{subject} {label}: no {n_windows} consecutive windows")


def fig_signals(d: dict, seconds: int = 6) -> Path:
    s = d["single"]
    has_all = s[s["label"].isin(d["known"])].groupby("subject")["label"].nunique()
    subject = sorted(has_all.index[has_all == len(d["known"])].astype(str), key=_subject_key)[0]
    rate = d["X"].shape[2] / float(d["cfg"].data.window_s)
    sig = {c: stitched(d, subject, c, seconds) for c in d["known"]}
    lim = max(np.abs(v).max() for v in sig.values()) * 1.05
    shades = {"x": INK, "y": "#7a7974", "z": MUTED}
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True, sharey=True)
    for ax, c in zip(axes.flat, d["known"], strict=True):
        v = sig[c]
        t = np.arange(v.shape[1]) / rate
        for k, col in enumerate(shades.values()):
            ax.plot(t, v[k], color=col, lw=1.3)
        for axis, yl in zip(shades, spread(v[:, -1], 0.17 * lim), strict=True):
            ax.text(t[-1] + 0.12, yl, axis, color=SECONDARY, fontsize=9, va="center")
        ax.set_title(short(c), loc="left", fontsize=10.5, fontweight="bold", pad=10, x=0.04)
        ax.add_patch(
            plt.Rectangle(
                (0.0, 1.035),
                0.025,
                0.06,
                transform=ax.transAxes,
                color=KNOWN_COLOUR[c],
                clip_on=False,
            )
        )
        ax.set_ylim(-lim, lim)
        ax.set_xlim(0, seconds + 0.5)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.axhline(0, color=MUTED, lw=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("acceleration (g)")
    for ax in axes[1, :]:
        ax.set_xlabel("time (s)")
    title(
        fig,
        f"The four known exercises differ in rhythm and amplitude (subject {subject}, "
        f"{seconds} s each)",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.6)
    print(
        f"== signals: subject {subject} (subjects with all {len(d['known'])} known exercises: "
        f"{', '.join(sorted(has_all.index[has_all == len(d['known'])], key=_subject_key))}), "
        f"{seconds} s each"
    )
    for c, v in sig.items():
        print(
            f"  {short(c):28s} peak |a| {np.abs(v).max():.2f} g, "
            f"sd per axis (x, y, z) {', '.join(f'{x:.2f}' for x in v.std(axis=1))} g"
        )
    return save(fig, "eda_signals.png")


def spread(y: np.ndarray, min_gap: float) -> np.ndarray:
    """Label positions near ``y``, in the same order, at least ``min_gap`` apart."""
    order = np.argsort(y)
    out = np.asarray(y, dtype=float)[order].copy()
    for _ in range(50):
        moved = False
        for i in range(1, len(out)):
            if out[i] - out[i - 1] < min_gap:
                push = (min_gap - (out[i] - out[i - 1])) / 2
                out[i - 1] -= push
                out[i] += push
                moved = True
        if not moved:
            break
    res = np.empty_like(out)
    res[order] = out
    return res


def save(fig: plt.Figure, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO)}")
    return path


def main() -> None:
    d = load()
    report_numbers(d)
    fig_class_sizes(d)
    fig_subject_exercise(d)
    fig_signals(d)


if __name__ == "__main__":
    main()
