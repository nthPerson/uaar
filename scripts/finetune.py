#!/usr/bin/env python3
"""Fine-tune a RecoFit-trained model on our own wearable recordings and report before/after.

Two people (train on one, test on the other; swap for the other direction):

    uv run scripts/finetune.py --run models/k4taught_recofit_edl_fold0_bg0_seed0 \
        --train data/wearable/W01 --test data/wearable/W02

One person (docs/finetune-plan.md): test on held-out sets of the same recordings, then train
the model that is kept:

    uv run scripts/finetune.py --run models/k4taught_recofit_edl_fold0_bg0_seed0 \
        --train data/wearable/W01/20261201-181830 --holdout-sets      # report only, no model
    uv run scripts/finetune.py --run models/k4taught_recofit_edl_fold0_bg0_seed0 \
        --train data/wearable/W01/20261201-181830                     # the model, to models/

``--run`` is a trained softmax or EDL model folder. ``--train`` and ``--test`` take subject
folders (every session in them) or single session folders.

What it does (docs/decisions.md, 2026-11-23): the convolutional trunk is frozen, the input
normalization is re-fitted on the training windows, the two output layers are trained on the
known-exercise sets, and a taught model also keeps being told to be uncertain on the
background movements. An EDL model repeats its KL ramp and keeps no epoch of it
(``uaar.models.finetune``). Validation sets give early stopping and the new rejection thresholds:
the last set of every label, or with ``--holdout-sets`` the set after the test set. Windows
that contain a gap of lost samples are left out.

``--holdout-sets`` repeats this once per known-exercise set: that set is the test set, the
next one validates and the rest trains (``uaar.data.wearable_windows.holdout_split``). The
movements listed as unknown or shifted in ``configs/wearable.yaml`` are test data in every
round. The report gives the mean and standard deviation over the rounds; no model is saved.

Output without ``--holdout-sets``, in ``models/`` (tracked in git), a folder the live page can
load (``configs/demo.yaml``):

    <out>/model.pt, config.json, preprocess.json   the fine-tuned model
    <out>/threshold.json                           thresholds from the validation sets
    <out>/history.csv, finetune.json               training curve, settings, window counts
    <out>/report.json, report.md                   before/after on ``--test``, if given

For a softmax ``--run`` the MC Dropout model built on the fine-tuned network is saved next to
it (``..._mcdropout_...``) and reported as well. With ``--holdout-sets`` the report goes to
``reports/finetune/<run>_holdout-<name>/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from uaar.data.wearable_windows import (
    Roles,
    holdout_split,
    set_ranks,
    subject_windows,
    validation_split,
)
from uaar.eval import threshold
from uaar.models import factory
from uaar.models.finetune import finetune
from uaar.models.mcdropout import MCDropoutMethod

ROOT = Path(__file__).resolve().parents[1]


def encode(table: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Class index of every window (-1 where the window has no model class)."""
    index = {c: i for i, c in enumerate(classes)}
    return np.array([index.get(c, -1) for c in table["class_name"]], dtype=np.int64)


def load_windows(dirs: list[Path], roles: Roles, classes: list[str], who: str):
    """Windows of the given folders, without the ones that contain lost samples."""
    X, table = subject_windows(dirs, roles)
    if table.attrs["ignored"]:
        print(f"{who}: ignored labels without a role: {table.attrs['ignored']}")
    named = set(table.loc[table["role"].isin(["known", "shifted"]), "class_name"])
    if named - set(classes):
        sys.exit(
            f"{who}: labels map to classes the model does not have: {sorted(named - set(classes))}"
        )
    clean = (table["n_gaps"] == 0).to_numpy()
    if not clean.all():
        print(
            f"{who}: {int((~clean).sum())} of {len(clean)} windows contain lost samples; left out"
        )
    return X[clean], table[clean].reset_index(drop=True)


def split_counts(table: pd.DataFrame, parts: dict[str, np.ndarray]) -> str:
    """Windows per role and label in each part of a split, as a printable table."""
    frame = table[["role", "label"]].copy()
    frame["part"] = "unused"
    for name, mask in parts.items():
        frame.loc[mask, "part"] = name
    counts = frame.groupby(["role", "label", "part"]).size().unstack(fill_value=0)
    return counts.reindex(columns=[*parts, "unused"], fill_value=0).to_string()


def thresholds(method, X: np.ndarray, accept: float) -> dict[str, float]:
    """The ``accept`` quantile of every score on known validation windows."""
    scores = method.predict(X).scores
    return {name: threshold.select_tau(s, accept) for name, s in scores.items()}


def evaluate(method, taus: dict[str, float], score: str, X: np.ndarray, table: pd.DataFrame):
    """Metrics of one model on a set of windows, for its primary score.

    Returns a dict: ``accuracy`` and ``macro_f1`` on the known windows, ``known_kept`` (share
    of known windows accepted), and the share accepted of the unknown movements (never trained
    on), the background movements and the known exercise recorded with the kit worn
    differently (with its accuracy). A role without windows is left out.
    """
    y = encode(table, list(method.classes))
    pred = method.predict(X)
    accepted = pred.scores[score] <= taus[score]
    out: dict[str, float | int] = {}
    known = (table["role"] == "known").to_numpy()
    if known.any():
        out["n_known"] = int(known.sum())
        out["accuracy"] = float((pred.label[known] == y[known]).mean())
        labels = sorted(set(y[known]))
        out["macro_f1"] = float(
            f1_score(y[known], pred.label[known], average="macro", labels=labels)
        )
        out["known_kept"] = float(accepted[known].mean())
    for role, key in (("unknown", "unknown_accepted"), ("background", "background_accepted")):
        rows = (table["role"] == role).to_numpy()
        if rows.any():
            out[f"n_{role}"] = int(rows.sum())
            out[key] = float(accepted[rows].mean())
    shifted = (table["role"] == "shifted").to_numpy()
    if shifted.any():
        out["n_shifted"] = int(shifted.sum())
        out["shifted_accuracy"] = float((pred.label[shifted] == y[shifted]).mean())
        out["shifted_kept"] = float(accepted[shifted].mean())
    return out


COLUMNS = [
    ("accuracy", "known accuracy"),
    ("macro_f1", "macro-F1"),
    ("known_kept", "known kept"),
    ("unknown_accepted", "unknown movements accepted"),
    ("background_accepted", "rest and taught movements accepted"),
    ("shifted_accuracy", "shifted-kit accuracy"),
    ("shifted_kept", "shifted-kit kept"),
]


def to_markdown(rows: list[dict]) -> str:
    """One row per model; a ``<key>_sd`` next to a key is shown as "mean ± sd"."""
    cols = [(k, title) for k, title in COLUMNS if any(k in r for r in rows)]
    lines = [
        "| model | score | " + " | ".join(t for _, t in cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for r in rows:
        cells = []
        for k, _ in cols:
            cell = f"{r[k]:.3f}" if k in r else ""
            if f"{k}_sd" in r:
                cell += f" ± {r[f'{k}_sd']:.3f}"
            cells.append(cell)
        lines.append(f"| {r['model']} | {r['score']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_run(method, run_dir: Path, taus: dict, accept: float, info: dict, history=None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    method.save(run_dir)
    (run_dir / "threshold.json").write_text(
        json.dumps({"accept_rate": accept, "tau": taus, "source": "wearable validation"}, indent=2)
    )
    (run_dir / "finetune.json").write_text(json.dumps(info, indent=2))
    if history is not None:
        history.write(run_dir / "history.csv")


def tune(args, X, table, train, val):
    """Load the source model fresh and fine-tune it on ``train``, validating on ``val``.

    Returns ``(method, taus, history, counts)``; ``taus`` come from the known validation
    windows. The source folder is read again on every call because fine-tuning changes the
    model in place.
    """
    method = factory.load(args.run)
    classes = list(method.classes)
    y = encode(table, classes)
    known = (table["role"] == "known").to_numpy()
    bg = (table["role"] == "background").to_numpy()
    counts = {
        "train_known": int((known & train).sum()),
        "val_known": int((known & val).sum()),
        "train_background": int((bg & train).sum()),
        "val_background": int((bg & val).sum()),
        "per_class_train": {
            c: int(((y == i) & known & train).sum()) for i, c in enumerate(classes)
        },
    }
    empty = [c for c, n in counts["per_class_train"].items() if n == 0]
    if empty or counts["val_known"] == 0:
        sys.exit(f"no training or validation windows for: {empty or 'the known classes'}")
    history = finetune(
        method,
        X[known & train],
        y[known & train],
        X[known & val],
        y[known & val],
        X[bg & train],
        X[bg & val],
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        patience=args.patience,
        accept=args.accept,
        freeze=not args.full,
        seed=args.seed,
    )
    return method, thresholds(method, X[known & val], args.accept), history, counts


def with_mcdropout(method, args, X, table, val, background):
    """The MC Dropout model on a fine-tuned softmax network, with its thresholds and score."""
    mc = MCDropoutMethod.from_softmax(method, T=args.T, seed=args.seed)
    known = (table["role"] == "known").to_numpy()
    return (
        mc,
        thresholds(mc, X[known & val], args.accept),
        factory.primary_score("mcdropout", background),
    )


def holdout(args, roles: Roles) -> int:
    """Test on held-out sets of the training recordings; mean and sd over the rounds."""
    source = factory.load(args.run)
    background = getattr(source, "background", "none")
    score = factory.primary_score(source.name, background)
    src_taus = json.loads((args.run / "threshold.json").read_text())["tau"]
    X, table = load_windows(args.train, roles, list(source.classes), "--train")
    rank, count = set_ranks(table)
    known = (table["role"] == "known").to_numpy()
    n_rounds = int(count[known].min()) if known.any() else 0
    if n_rounds < 3:
        sys.exit("--holdout-sets needs at least three recorded sets of every known exercise")
    extra = load_windows(args.test, roles, list(source.classes), "--test") if args.test else None

    if args.dry_run:
        for fold in range(n_rounds):
            train, val, test = holdout_split(table, fold)
            print(f"round {fold + 1} of {n_rounds}")
            print(split_counts(table, {"train": train, "validation": val, "test": test}))
        return 0

    per_model: dict[tuple[str, str, str], list[dict]] = {}

    def add(model: str, sc: str, where: str, metrics: dict) -> None:
        per_model.setdefault((model, sc, where), []).append(metrics)

    for fold in range(n_rounds):
        train, val, test = holdout_split(table, fold)
        bg_val = val & (table["role"] == "background").to_numpy()
        # the background movements have no test set of their own: report their validation
        # sets (which did choose the checkpoint) next to the real test windows
        shown = test | bg_val
        Xs, ts = X[shown], table[shown].reset_index(drop=True)
        add(
            f"{source.name}, RecoFit only",
            score,
            "held-out sets",
            evaluate(source, src_taus, score, Xs, ts),
        )
        method, taus, history, counts = tune(args, X, table, train, val)
        print(
            f"round {fold + 1} of {n_rounds}: {counts['train_known']} known training windows, "
            f"best epoch {history.best_epoch}, validation score {history.best_val_f1:.3f}"
        )
        add(
            f"{source.name}, fine-tuned",
            score,
            "held-out sets",
            evaluate(method, taus, score, Xs, ts),
        )
        models = [(f"{source.name}, fine-tuned", method, taus, score)]
        if source.name == "softmax":
            mc, mc_taus, mc_score = with_mcdropout(method, args, X, table, val, background)
            add(
                "mcdropout, fine-tuned",
                mc_score,
                "held-out sets",
                evaluate(mc, mc_taus, mc_score, Xs, ts),
            )
            models.append(("mcdropout, fine-tuned", mc, mc_taus, mc_score))
        if extra is not None:
            add(
                f"{source.name}, RecoFit only",
                score,
                "other session",
                evaluate(source, src_taus, score, *extra),
            )
            for name, m, t, sc in models:
                add(name, sc, "other session", evaluate(m, t, sc, *extra))

    blocks = []
    for where in ("held-out sets", "other session"):
        rows = []
        for (model, sc, w), runs in per_model.items():
            if w != where:
                continue
            row: dict = {"model": model, "score": sc}
            for key in {k for r in runs for k in r if not k.startswith("n_")}:
                values = [r[key] for r in runs if key in r]
                row[key], row[f"{key}_sd"] = float(np.mean(values)), float(np.std(values))
            rows.append(row)
        if rows:
            blocks.append((where, rows))

    name = "+".join(p.name for p in args.train)
    out = args.out or ROOT / "reports" / "finetune" / f"{args.run.name}_holdout-{name}"
    out.mkdir(parents=True, exist_ok=True)
    head = (
        f"Fine-tuned and tested on {name}: {n_rounds} rounds, each with one set of every known "
        "exercise held out for testing and the next one for validation; mean ± sd over the "
        "rounds. Unknown movements and shifted placements are never trained on. The background "
        "column is measured on the background validation sets.\n"
    )
    text = head
    for where, rows in blocks:
        title = (
            "Held-out sets of the training session"
            if where == "held-out sets"
            else ("Another session (" + "+".join(p.name for p in args.test) + "), never trained on")
        )
        text += f"\n**{title}**\n\n{to_markdown(rows)}\n"
    (out / "report.md").write_text(text)
    (out / "report.json").write_text(json.dumps({w: r for w, r in blocks}, indent=2))
    print("\n" + text + f"\nwritten to {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run", type=Path, required=True, help="trained softmax or EDL model folder")
    ap.add_argument(
        "--train", type=Path, nargs="+", required=True, help="subject or session folder(s)"
    )
    ap.add_argument("--test", type=Path, nargs="*", default=[], help="subject or session folder(s)")
    ap.add_argument(
        "--holdout-sets", action="store_true", help="test on held-out sets; no model saved"
    )
    ap.add_argument("--dry-run", action="store_true", help="print the window counts and stop")
    ap.add_argument("--roles", type=Path, default=ROOT / "configs" / "wearable.yaml")
    ap.add_argument("--out", type=Path, default=None, help="default: models/<run>_ft-<train names>")
    ap.add_argument("--full", action="store_true", help="also train the convolutional trunk")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--accept", type=float, default=0.95, help="share of known windows kept")
    ap.add_argument("--T", type=int, default=30, help="MC Dropout passes")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    roles = Roles.load(args.roles)
    source = factory.load(args.run)
    if source.name not in ("softmax", "edl"):
        sys.exit(f"--run must be a softmax or EDL run, got {source.name}")
    if args.holdout_sets:
        return holdout(args, roles)

    background = getattr(source, "background", "none")
    classes = list(source.classes)
    score = factory.primary_score(source.name, background)
    tag = "+".join(p.name for p in args.train)
    out = args.out or ROOT / "models" / f"{args.run.name}_ft-{tag}"

    X, table = load_windows(args.train, roles, classes, "--train")
    train, val = validation_split(table)
    print(f"{args.run.name}: {source.name}, background mode {background}")
    if args.dry_run:
        used = table["role"].isin(["known", "background"]).to_numpy()  # the rest is not trained on
        print(split_counts(table, {"train": train & used, "validation": val & used}))
        return 0

    # ---- before: the RecoFit-trained model with its RecoFit thresholds, on the test windows
    rows = []
    extra = load_windows(args.test, roles, classes, "--test") if args.test else None
    if extra is not None:
        src_taus = json.loads((args.run / "threshold.json").read_text())["tau"]
        before = evaluate(source, src_taus, score, *extra)
        rows.append({"model": f"{source.name}, RecoFit only", "score": score, **before})

    method, taus, history, counts = tune(args, X, table, train, val)
    print(f"train on {tag}: {counts}")
    info = {
        "source_run": args.run.name,
        "train": [str(p) for p in args.train],
        "test": [str(p) for p in args.test],
        "recipe": "normalization re-fitted; "
        + ("all layers trained" if args.full else "trunk frozen, fc and head trained"),
        "validation": "last set of every label; taught models: open-set validation macro-F1"
        + ("; no epoch of the KL ramp is kept" if source.name == "edl" else ""),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "patience": args.patience,
        "seed": args.seed,
        "best_epoch": history.best_epoch,
        "best_val_score": history.best_val_f1,
        "counts": counts,
    }
    save_run(method, out, taus, args.accept, info, history)
    print(
        f"fine-tuned: best epoch {history.best_epoch}, validation score {history.best_val_f1:.3f}"
    )
    print(f"saved {out}")
    if extra is not None:
        rows.append(
            {
                "model": f"{source.name}, fine-tuned",
                "score": score,
                **evaluate(method, taus, score, *extra),
            }
        )

    # ---- MC Dropout on the fine-tuned softmax network
    if source.name == "softmax":
        mc, mc_taus, mc_score = with_mcdropout(method, args, X, table, val, background)
        mc.source_run = out.name
        mc_out = out.with_name(
            out.name.replace("_softmax_", "_mcdropout_")
            if "_softmax_" in out.name
            else out.name + "-mcdropout"
        )
        save_run(mc, mc_out, mc_taus, args.accept, {**info, "T": args.T})
        print(f"saved {mc_out}")
        if extra is not None:
            rows.append(
                {
                    "model": "mcdropout, fine-tuned",
                    "score": mc_score,
                    **evaluate(mc, mc_taus, mc_score, *extra),
                }
            )

    if rows:
        md = to_markdown(rows)
        head = f"Trained on {tag}, tested on {'+'.join(p.name for p in args.test)}.\n\n"
        (out / "report.md").write_text(head + md + "\n")
        (out / "report.json").write_text(json.dumps(rows, indent=2))
        print("\n" + head + md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
