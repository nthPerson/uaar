# Data pipeline

How to get from downloads to windows and splits, what the numbers are, and where they come from.
Commands are copy-pasteable and re-run before each milestone.

## Commands

```bash
uv run scripts/prepare_data.py recofit --steps recordings windows splits
uv run scripts/prepare_data.py recofit --steps background_splits   # the four-exercise benchmark
uv run scripts/prepare_data.py recofit --steps labels        # per-label minutes and subjects
uv run scripts/prepare_data.py wearable --steps recordings windows
uv run python report/build/eda.py                           # exploratory figures and numbers
```

Inputs live under `data/external/<dataset>/` (gitignored); outputs under `data/processed/<dataset>/`
in the layout of [design/development-spec.md §3](design/development-spec.md#3-data-contracts).

## Raw and processed datasets

The RecoFit data are too large to put in git or in the submission, so they are described here
with the commands that rebuild them.

**Raw** (`data/external/recofit/`, about 3.0 GB, not in git). The two MATLAB files
`exercise_data.50.0000_singleonly.mat` and `exercise_data.50.0000_multionly.mat` (1.5 GB each;
sizes and SHA-256 in the RecoFit section below) from Microsoft's public repository
https://github.com/microsoft/Exercise-Recognition-from-Wearable-Sensors (Morris et al., CHI 2014;
CDLA-Permissive-2.0). They are Git LFS objects, so the download goes through
`https://media.githubusercontent.com/media/microsoft/Exercise-Recognition-from-Wearable-Sensors/main/<file>`
([design/datasets.md §1](design/datasets.md#1-recofit-primary)).

**Processed** (`data/processed/recofit/`, about 2.1 GB, not in git):

| File | Size | Contents |
|---|---|---|
| `recordings.parquet` (+ `recordings.meta.json`) | 963 MB | every sample, one row each, with subject, recording, label; rate, units and provenance |
| `windows/X.npy` | 1.1 GB | float32 (473,859, 6, 100): 2 s windows, 1 s hop, g and °/s |
| `windows/meta.parquet` | 3.6 MB | one row per window: subject, recording, source (`single`/`multi`), label, start |
| `splits/*.json` | 144 KB | 35 split files: 5 folds x (`rand0`–`rand2`, `near`, `bg0`–`bg2`) |

Rebuild from nothing (download about 3 GB; on the ThinkPad `recordings` took 55 s and
`windows` 96 s):

```bash
uv run scripts/prepare_data.py recofit --steps download
uv run scripts/prepare_data.py recofit --steps recordings windows splits background_splits
```

Each step skips when its outputs exist; add `--force` to rebuild them. The handcrafted features
of logistic regression are computed in memory and not stored.

**Our own recordings** are small (under 1 MB so far) and tracked in git under
`data/wearable/<subject>/<session>/` ([wearable-recording.md](wearable-recording.md)).

## Exploratory analysis

What we learned from looking at the RecoFit windows before designing the benchmark. Every
number here is printed by `uv run python report/build/eda.py`, which reads the processed windows
(it writes nothing under `data/`) and draws the three figures in `report/assets/`.

- **The two files hold the same exercise data.** The 38 eligible classes have 84,007 windows in
  the single-exercise file and 84,437 in the multi-activity file (1.005 times as many); details
  in "The two files hold the same exercise data" below. Class windows are therefore taken from
  the single file only, and the non-exercise windows (116,305) from the multi file.
- **Class sizes are uneven, and the known classes are among the small ones.** The 38 eligible
  classes have 11.4 to 149.5 minutes each (median 32.0, a factor of 13; 1,400 minutes in all) and
  25 to 61 subjects (median 30). The stretches are the largest classes. Of the four known
  exercises, the two-arm dumbbell curl has 33.5 minutes (44 subjects), the dumbbell shoulder
  press 25.7 (43), the lateral raise 22.5 (30) and jumping jacks 11.4 (25), the smallest of all
  38. The look-alikes have 28.8 (`Bicep Curl`, 25 subjects) and 30.8 minutes
  (`Squat Rack Shoulder Press`, 29). This is one reason for the class-weighted loss and for
  reporting macro-averaged scores.

  ![Minutes per eligible class](../report/assets/eda_class_sizes.png)

  *Minutes of windows for each of the 38 eligible classes, with the four known exercises in
  colour, the two look-alikes hatched, and the number of subjects at the end of each bar.*

- **Each subject did only part of the exercise list.** 86 of the 94 subjects have windows of an
  eligible class, and they did 4 to 38 of the 38 (median 13); 35 % of the subject-exercise
  pairs have data. Grouping the subjects by the example exercises of the four participant
  groups (the cohort paragraph below): group 1 has 44 subjects and 14 eligible classes, group 2
  30 and 13, group 3 25 and 11, group 4 22 and none (all its exercises have fewer than 25
  subjects). 76 subjects did the list of one group only and 18 did exercises of two or more
  groups. The 8 subjects who did only group 4's list contribute non-exercise windows and no
  class windows. Because an exercise comes from a subset of the subjects, random subject folds
  can leave a class with one validation subject; this is why the folds are stratified by
  exercise ("Subject folds are stratified by exercise" below).

  ![Subjects by exercises](../report/assets/eda_subject_exercise.png)

  *One column per subject, one row per eligible class, filled where the subject has windows of
  the class; subjects are grouped by the participant groups whose lists they did.*

- **Some exercises appear under two labels.** Each of the four generic labels of group 3
  (`Bicep Curl`, `Squat`, `Sit-ups`, `Pushups`) has a twin with a specific name in group 1; 7
  subjects have windows of both labels of each pair (5 for the two static-stretch labels). Twins
  are kept on the same side of every class split (`tied` in `configs/near_unknown_recofit.yaml`),
  and `Bicep Curl` is one of the two look-alikes of the four-exercise benchmark.
- **The four known exercises look different in the raw signal.** Over 6 s from subject 3 (one
  of the 4 subjects, 3, 23, 76 and 81, who did all four), jumping jacks reach 3.90 g and have a
  per-axis standard deviation of 0.97 to 1.31 g; the curl, the lateral raise and the shoulder
  press stay below 1.7 g, and the shoulder press varies least (0.11 to 0.18 g).

  ![Accelerometer signals of the known exercises](../report/assets/eda_signals.png)

  *Six seconds of forearm accelerometer (x, y, z in g) for each known exercise from subject 3,
  stitched from consecutive 1 s hops of one recording.*

## RecoFit

Source files (copied 2026-11-03 from the FormCoach machine; same public LFS objects):

| File | Bytes | SHA-256 |
|---|---|---|
| `exercise_data.50.0000_singleonly.mat` | 1,562,300,284 | `70eea039362555daccb00065e3775ce37fff421f18d533c60933a9d859f33f8a` |
| `exercise_data.50.0000_multionly.mat` | 1,571,881,721 | `d14a8fa3a6ddb6740ff09f7aa4a3039d3ee5524513a8d4b65ac66e00d14ab509` |

First run 2026-11-03 (`recordings` 55 s, `windows` 96 s, `splits` 0.1 s on the ThinkPad):

| Stage | Result |
|---|---|
| recordings | 4157 recordings (26,411,908 samples, 146.7 h): 4,037 single-exercise recordings after dropping 650 junk ones (device taps, band adjustment, "Note", "Invalid") and 126 multi-activity visits from 94 subjects |
| windows | 473,859 kept, 48,192 dropped by the 80 % purity rule; `X.npy` is 1.1 GB |
| splits | 5 folds x 3 random class splits with the spec defaults (20 subjects, 5 min): **52 eligible classes**, 39 known / 13 unknown per split; `Non-Exercise` and `Rest` are excluded from the class pool (`split.nonexercise_labels`) and form the P1-b set |

The window count above includes both copies of the exercise data; see the next section.

### The two files hold the same exercise data (found 2026-11-04)

The single-exercise file is a copy of the labelled segments of the multi-activity file: 65 of
the 68 labels have exactly the same number of samples in both sources (`Non-Exercise` differs by
4 samples, `Walk` by 1, and the unlabelled stretches exist only in the multi file), and a
200-sample stretch of one recording compared bit for bit matched exactly. Taking exercise windows from both sources, as the first run did,
counts every sample twice (no subject leakage, since splits are by subject, but double the
minutes and double the training time). Since 2026-11-04 `split.class_source: single` restricts
class eligibility and the train/val/test selections to the single file, as
[design/datasets.md §1](design/datasets.md#1-recofit-primary) intended; the non-exercise set
(P1-b) still comes from the multi file. Unique data: 132,787 exercise windows (single) and
104,171 non-exercise windows (multi), before `Walk` was moved to the non-exercise set on
2026-11-05.

### Labels (from the windows, one source each; `prepare_data.py recofit --steps labels`)

Minutes are `windows x hop / 60`, the quantity the eligibility rule uses.

| Label | Minutes | Subjects | Windows |
|---|---|---|---|
| Non-Exercise *(non-exercise set)* | 1703.7 | 94 | 102219 |
| Walk *(non-exercise set)* | 202.2 | 25 | 12134 |
| Static stretch | 149.5 | 37 | 8970 |
| Running (treadmill) | 119.1 | 21 | 7148 |
| Elliptical machine | 108.5 | 22 | 6508 |
| Static Stretch (at your own pace) | 107.4 | 30 | 6444 |
| Rowing machine | 103.4 | 22 | 6202 |
| Dynamic Stretch (at your own pace) | 99.8 | 29 | 5986 |
| Jump Rope | 59.9 | 30 | 3595 |
| Plank | 51.0 | 61 | 3061 |
| Butterfly Sit-up | 45.5 | 29 | 2729 |
| Lunge (alternating both legs, weight optional) | 42.9 | 43 | 2573 |
| Repetitive Stretching | 40.5 | 16 | 2430 |
| Wall Squat | 39.6 | 30 | 2374 |
| Squat (arms in front of body, parallel to ground) | 38.1 | 43 | 2285 |
| Burpee | 37.5 | 43 | 2253 |
| Triceps Kickback (knee on bench) (label spans both arms) | 35.3 | 30 | 2119 |
| Dumbbell Row (knee on bench) (label spans both arms) | 33.8 | 29 | 2025 |
| Two-arm Dumbbell Curl (both arms, not alternating) | 33.5 | 44 | 2011 |
| Sit-ups | 33.2 | 25 | 1993 |
| Sit-up (hands positioned behind head) | 33.2 | 43 | 1991 |
| V-up | 32.8 | 43 | 1970 |
| Rest *(non-exercise set)* | 32.5 | 9 | 1952 |
| Russian Twist | 32.5 | 33 | 1951 |
| Dumbbell Squat (hands at side) | 32.4 | 30 | 1944 |
| Walking lunge | 32.1 | 25 | 1928 |
| Crunch | 31.9 | 30 | 1911 |
| Squat Rack Shoulder Press | 30.8 | 29 | 1850 |
| Dumbbell Deadlift Row | 29.3 | 25 | 1759 |
| Bicep Curl | 28.8 | 25 | 1729 |
| Overhead Triceps Extension | 27.5 | 41 | 1649 |
| Shoulder Press (dumbbell) | 25.7 | 43 | 1543 |
| Squat | 25.0 | 25 | 1499 |
| Triceps extension (lying down) | 24.4 | 22 | 1467 |
| Fast Alternating Punches | 24.4 | 30 | 1464 |
| Dip | 24.1 | 44 | 1447 |
| Seated Back Fly | 23.7 | 30 | 1422 |
| Medicine Ball Slam | 22.8 | 22 | 1369 |
| Kettlebell Swing | 22.6 | 30 | 1354 |
| Lateral Raise | 22.5 | 30 | 1351 |
| Chest Press (rack) | 21.6 | 21 | 1294 |
| Biceps Curl (band) | 19.7 | 22 | 1181 |
| Squat (kettlebell / goblet) | 19.4 | 21 | 1165 |
| Band Pull-Down Row | 19.3 | 21 | 1157 |
| Pushup (knee or foot variation) | 19.3 | 44 | 1157 |
| Squat (hands behind head) | 19.0 | 21 | 1138 |
| Power Boat pose | 18.0 | 25 | 1081 |
| Side Plank Left side | 18.0 | 25 | 1081 |
| Side Plank Right side | 17.8 | 25 | 1068 |
| Squat Jump | 17.8 | 25 | 1065 |
| Wall Ball | 17.4 | 23 | 1041 |
| Lawnmower (right arm) | 17.1 | 21 | 1028 |
| Lawnmower (left arm) | 15.9 | 21 | 953 |
| Pushups | 11.5 | 25 | 690 |
| Jumping Jacks | 11.4 | 25 | 685 |
| Unlisted Exercise | 7.2 | 4 | 433 |
| Triceps Kickback (knee on bench) (right arm) | 6.9 | 14 | 413 |
| Dumbbell Row (knee on bench) (right arm) | 6.7 | 15 | 402 |
| Triceps Kickback (knee on bench) (left arm) | 6.2 | 13 | 374 |
| Dumbbell Row (knee on bench) (left arm) | 6.2 | 15 | 372 |
| Box Jump (on bench) | 2.8 | 3 | 170 |
| Lawnmower (label spans both arms) | 2.3 | 3 | 139 |
| Overhead Triceps Extension (label spans both arms) | 2.3 | 2 | 138 |
| Alternating Dumbbell Curl | 1.1 | 1 | 69 |
| Triceps extension (lying down) (left arm) | 0.5 | 1 | 28 |
| Triceps extension (lying down) (right arm) | 0.5 | 1 | 27 |
| Arm straight up | 0.1 | 1 | 6 |

RecoFit is four subject cohorts, each with its own exercise list (18 of the 94 subjects did
exercises of two or more cohorts; "Exploratory analysis" above): about
44 subjects (Two-arm Dumbbell Curl, Dip, Burpee, Shoulder Press (dumbbell), ...), 30 (Lateral
Raise, Jump Rope, Crunch, Kettlebell Swing, ...), 25 (the generic names: Bicep Curl, Squat,
Sit-ups, Pushups, Jumping Jacks, Walk, ...) and 21 (Running, Elliptical, Rowing, the band and
rack exercises). The 25-subject cohort's generic labels duplicate better-supported ones in the
44-subject cohort (`Bicep Curl` / `Two-arm Dumbbell Curl ...`, `Squat` / `Squat (arms in front
...)`, `Sit-ups` / `Sit-up (hands positioned behind head)`, `Pushups` / `Pushup (knee or foot
variation)`), which matters for the class splits: a random split can hold out one twin while
the other is known.

### Eligibility (decided 2026-11-05, item 4.4)

Eligible exercise classes (`Non-Exercise`, `Rest` and `Walk` excluded, single file only) by
threshold:

| min subjects | >= 5 min | >= 10 min | >= 20 min | >= 30 min |
|---|---|---|---|---|
| 20 | 51 | 51 | 37 | 24 |
| 21 | 51 | 51 | 37 | 24 |
| 25 | 38 | 38 | 31 | 21 |
| 29 | 27 | 27 | 26 | 19 |
| 30 | 23 | 23 | 22 | 15 |
| 40 | 11 | 11 | 10 | 7 |

Going from 20 to 25 subjects at 10 minutes drops 13 of the 51 classes: Band Pull-Down Row,
Biceps Curl (band), Chest Press (rack), Elliptical machine, Lawnmower (left arm), Lawnmower
(right arm), Medicine Ball Slam, Rowing machine, Running (treadmill), Squat (hands behind head),
Squat (kettlebell / goblet), Triceps extension (lying down), Wall Ball.

**Chosen: 25 subjects, 10 minutes** (`configs/base.yaml`): 38 classes. The 28-class hard case
(`rand0`–`rand2`, `near`) keeps 28 of them known and holds out 10; the four-exercise benchmark
divides them into 4 known, 2 look-alikes, 16 background and 16 held-out classes ("Background
splits" below). With `Walk` in the non-exercise set the unique data are
120,659 class windows (single file) and 116,305 non-exercise windows (multi file). Reasons and the alternatives are in `decisions.md`.

### Splits of the 28-class hard case (T1 input)

`uv run scripts/prepare_data.py recofit --steps splits --force` writes 20 files: 5 subject folds
x (`rand0`, `rand1`, `rand2`, `near`); the 15 `bg` files of the four-exercise benchmark are
written by `background_splits` (below). The `near` pairs and the tied twin labels are in
`configs/near_unknown_recofit.yaml`; the folds are class-stratified (next section). Windows per
part, fold 0:

| Split | Known | Unknown | Train | Val | Test known | Test unknown | Test non-exercise |
|---|---|---|---|---|---|---|---|
| fold0_near | 28 | 10 | 43,371 | 7,254 | 12,478 | 3,750 | 26,341 |
| fold0_rand0 | 28 | 10 | 44,847 | 7,880 | 12,563 | 3,665 | 26,341 |
| fold0_rand1 | 28 | 10 | 37,011 | 6,470 | 10,931 | 5,297 | 26,341 |
| fold0_rand2 | 28 | 10 | 44,560 | 7,652 | 12,451 | 3,777 | 26,341 |

Fold 0 has 63 training, 12 validation and 19 test subjects. Its non-exercise test set is 23,849
`Non-Exercise`, 2,375 `Walk` and 117 `Rest` windows from the multi file.

### Subject folds are stratified by exercise (decided 2026-11-05)

This section is written to be reused in the report (data description and experimental setup)
and in the presentation.

**The problem.** RecoFit was collected in four groups of participants, and each group did its
own list of exercises (the cohort note above). An exercise therefore has data from only 25 to
61 of the 94 subjects (median 30). The usual way to make subject-independent folds, shuffling
the subjects and cutting the list into five, ignores this, so by chance one fold can receive
most of a cohort's subjects as training subjects and almost none as validation or test
subjects. With the unstratified folds of the first run (seed 0), counting subjects per
eligible class:

| Fold | Val subjects per class: min / median | Classes with < 3 val subjects (of 38) | Test subjects per class: min / median | Classes with < 3 test subjects |
|---|---|---|---|---|
| 0 | 2 / 4 | 13 | 5 / 7 | 0 |
| 1 | 2 / 4 | 3 | 3 / 6 | 0 |
| 2 | 2 / 3 | 2 | 6 / 7 | 0 |
| 3 | **1** / 2 | **24** | **2** / 7 | **11** |
| 4 | 3 / 5 | 0 | 4 / 6 | 0 |

In fold 3, 24 of the 38 classes had one or two validation subjects (Lateral Raise had one,
Jumping Jacks two) and 11 classes had two test subjects.

**Why it matters for this project in particular.**

1. *The rejection threshold comes from the validation subjects.* τ is the 95th percentile of
   the validation known-class scores, and it is never re-tuned. If a class is represented by
   one validation subject, τ for every method depends on how that one person moves.
2. *Model selection uses validation macro-F1* (for the taught models, open-set validation
   macro-F1; `methods.md`), which weights every class equally. A class with one validation
   subject contributes as much to early stopping as a class with eight.
3. *The headline metrics are averaged over classes.* A class with two test subjects has an
   unstable per-class score.
4. *Results are reported as mean ± sd over folds.* If folds differ mainly in which classes are
   under-represented, the spread reflects fold composition and not the methods.

**What we do instead.** Subjects are assigned to folds by *iterative stratification*
(Sechidis, Tsoumakas & Vlahavas 2011, a standard method for multi-label data), treating each
subject as an example and "this subject performed exercise c" as its labels. The exercise
with the fewest unassigned subjects is dealt out first; each of its subjects goes to the fold
that still lacks the most subjects of that exercise (ties: the fold lacking the most subjects
overall, then at random with the seed). The same procedure then separates the validation
subjects (15 %) from the training subjects inside each fold. Code:
`uaar.data.splits.stratified_assign` and `make_subject_folds(stratify_classes=...)`, switched
on by `split.stratify_folds: true`, recorded in every split file as
`"fold_strategy": "class_stratified"`, tested in `tests/test_splits.py`.

**Result** (same seed, same data):

| Fold | Train / val / test subjects | Val subjects per class: min / median / max | Test subjects per class: min / median / max | Classes with < 3 val or test subjects |
|---|---|---|---|---|
| 0 | 63 / 12 / 19 | 3 / 4 / 8 | 5 / 6 / 11 | 0 |
| 1 | 64 / 11 / 19 | 3 / 4 / 7 | 5 / 6 / 12 | 0 |
| 2 | 64 / 11 / 19 | 3 / 4 / 7 | 5 / 6 / 13 | 0 |
| 3 | 64 / 11 / 19 | 3 / 4 / 8 | 5 / 6 / 12 | 0 |
| 4 | 65 / 11 / 18 | 3 / 4 / 7 | 5 / 6 / 13 | 0 |

Every class now has at least 3 validation subjects, at least 5 test subjects and at least 17
training subjects in every fold, and the five folds look alike. In all 20 split files every
known class has at least 3 validation and 5 test subjects.

**What did not change, and why this is still a fair test.**

- A subject is still in exactly one of train, validation and test; every subject is a test
  subject in exactly one fold. The evaluation is as subject-independent as before.
- The fold sizes are the same (18 or 19 test subjects, 11 or 12 validation subjects).
- The only information used is *which exercises each subject performed*, which is a fact about
  how the dataset was collected. No signal, no model output and no result was used.
- The known/unknown class splits are unchanged; they do not depend on the folds.
- It was decided from the subject counts above, before any full results were compared. The
  fold-0 runs made on the unstratified folds (two class splits) are kept aside in
  `reports/runs/unstratified-fold0/` and are not used in any table.

**Limitation to state.** Three validation subjects per class is still few, because the data
have only 25 subjects for the smallest classes. Stratification makes the folds even; it cannot
add subjects. This is one reason results are reported as a mean and spread over five folds.

**Short form for a slide.** "RecoFit's participants did different exercise lists, so random
subject folds left some exercises with 1–2 validation subjects (24 of 38 classes in one fold).
We stratify the subject folds by exercise: every class now has ≥ 3 validation and ≥ 5 test
subjects in every fold. Subjects never cross between train and test."

### Background splits `bg0`–`bg2` (decided 2026-11-23)

The four-exercise benchmark (`methods.md`, "Background windows in training") uses its own class
splits, written next to the `rand`/`near` files by
`uv run scripts/prepare_data.py recofit --steps background_splits` from
`configs/known4_recofit.yaml`. The subject folds are the same five stratified folds.

| List in the split file | Classes | Role |
|---|---|---|
| `known_classes` (4) | `Two-arm Dumbbell Curl (both arms, not alternating)`, `Shoulder Press (dumbbell)`, `Lateral Raise`, `Jumping Jacks` | the only classes a model is asked to recognize |
| `lookalike_classes` (2) | `Bicep Curl`, `Squat Rack Shoulder Press` | variants of a known exercise: never trained on, not counted as unknown, tested as their own set |
| `background_classes` (16) | half of the other 32 eligible classes, drawn per seed | windows a taught or Other-class model may be shown in training |
| `unknown_classes` (16) | the other half | test only; no model sees them in any form |

Classes tied in `configs/near_unknown_recofit.yaml` (its twin-label groups and its look-alike
pairs, for example `Squat` / `Squat (arms in front ...)` / `Dumbbell Squat`, `Pushups` /
`Pushup (...)`, the two side planks, the two static stretches) stay on one side, so a held-out
class never has a twin among the background classes. The held-out classes per division:

- `bg0`: Crunch, Dip, Dumbbell Deadlift Row, Dumbbell Row, Dynamic Stretch, Jump Rope, Lunge,
  Overhead Triceps Extension, Sit-up, Sit-ups, both Static Stretch labels, Triceps Kickback,
  V-up, Walking lunge, Wall Squat.
- `bg1`: Butterfly Sit-up, Crunch, Fast Alternating Punches, Lunge, Overhead Triceps
  Extension, Plank, Russian Twist, Seated Back Fly, both Side Planks, both Static Stretch
  labels, Triceps Kickback, V-up, Walking lunge, Wall Squat.
- `bg2`: Crunch, Dynamic Stretch, Fast Alternating Punches, Overhead Triceps Extension, Plank,
  Power Boat pose, Pushup, Pushups, Seated Back Fly, Sit-up, Sit-ups, Squat Jump, both Static
  Stretch labels, V-up, Wall Squat.

Windows per part (range over the 15 files): train known 3,751–3,878; validation known 607–691;
test known 1,062–1,191; test unknown (held-out exercises) 8,106–10,892; test background
4,763–6,829; test look-alike 635–803; non-exercise test 19,722–26,341. Every known class has at
least 3 validation and 5 test subjects in every fold. The background training pool has
17,417–22,117 exercise windows and 75,324–81,641 non-exercise windows per fold; each run draws
8,000 and 4,000 of them (1,200 and 600 for validation; `background.*` in `configs/base.yaml`).

## Our wearable

See [wearable-recording.md](wearable-recording.md) for the sessions. The `wearable` dataset is
built from `data/wearable/<subject>/<session>/` by `uaar.data.wearable.to_recordings`.
Fine-tuning (`scripts/finetune.py`) does not use it: it reads the session folders directly
through `uaar.data.wearable_windows`, with the label roles of `configs/wearable.yaml`. The only
session recorded so far is the bench test `W01/test-60s`.
