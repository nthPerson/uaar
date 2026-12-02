# Fine-tuning plan: one person, one kit

Written 2026-12-01 for Robert to run on the machine with the eGPU. Nothing in this plan has
been trained yet: the numbers below come from running the existing models on the new recording
(inference only) and from counting windows.

## Decision

**Proceed with fine-tuning on the one recorded person.** The models trained on RecoFit only
are not usable on the wrist kit as they are (table below), the recording is complete and
clean, and the person who recorded it is the person who will demonstrate. What this buys and
what it does not:

- It buys a demo model adapted to this wearer, this kit and this way of wearing it.
- It does not show that the models work for other people. The report must call it
  "personalised to one wearer" and must not claim cross-person results for the wearable.
- If Sirena records a session later, the cross-person test of `docs/wearable-recording.md`
  ("After the session") can be run in addition; nothing here blocks it.

## The data

| Session (`data/wearable/W01/`) | Kit | Sets | Lost inside sets | Use |
|---|---|---|---|---|
| `20261201-181830` | UAAR-BD44 | 26: all 12 labels of the protocol, complete | 100 samples in one `standing_still` set, 0 elsewhere | training, validation and held-out test |
| `20261201-181054` | UAAR-BD44 | 6: `curl` × 3, `shoulder_press` × 3 | 0 | independent test session (never trained on) |
| `20261201-155527` | UAAR-8428 | 2 `curl` | 415 of 6,870 samples lost in the session | not used |
| `20261201-175008` | UAAR-8428 | 7 | more samples lost (45,203) than received (41,920) | not used |
| `test-60s` | UAAR-8428 | bench test | 0 | not used (label has no role) |

The two UAAR-BD44 sessions are committed with this plan. The two UAAR-8428 sessions of the
same day are left out of git: the Bluetooth loss on that kit makes them unusable.

`20261201-181830` in detail (2 s windows, 1 s hop): 871 windows, 3 of them contain lost
samples and are left out automatically.

| Role | Labels | Sets each | Windows each |
|---|---|---|---|
| known | `curl`, `shoulder_press`, `lateral_raise`, `jumping_jacks` | 3 | 101 to 102 |
| background (taught "unsure") | `standing_still`, `walking` | 2 | 84 to 88 |
| background (taught "unsure") | `arm_circles`, `shadow_boxing` | 2 | 58 |
| unknown (test only) | `waving`, `torso_twists` | 2 | 58 |
| shifted (test only) | `curl_rotated90`, `curl_loose` | 1 | 29 |

Checks that passed: 50 Hz inside every set; gravity reads 1.02 g at rest; every label has the
planned number of sets; lost samples fall between sets (57 of 62 gaps) except in one set.

Things to know about this recording:

- **The kit has a constant gyroscope offset** of about (9.4, 10.4, 13.6) °/s on x, y, z, in
  both of its sessions, although its "calibrated" flag is set. The other kit reads about 1 °/s.
  Fine-tuning re-fits the input normalization, so the offset is absorbed, **as long as the kit
  is not calibrated again before the demo**. Recalibrating would shift the gyroscope input by
  about 10 °/s relative to what the fine-tuned models saw.
- **The sensor clips in the fastest movements**: 16 gyroscope samples at the ±1000 °/s limit
  and 2 accelerometer samples above 7.5 g (limit 8 g), in `jumping_jacks` and `shadow_boxing`.
  Negligible for training; worth one sentence in the report.
- **One recording session** means the same strap position and the same day for training and
  testing. Results on held-out sets of the same session are optimistic. The second BD44 session
  is the only check across sessions, and only for two exercises.

## Why fine-tuning is needed: the RecoFit-only models on this recording

All 871 windows of `20261201-181830`, thresholds as trained on RecoFit, no training:

| Model | Known accuracy | Known kept | Unknown movements accepted | Rest and taught movements accepted |
|---|---|---|---|---|
| Plain softmax | 0.81 | 0.73 | 0.80 | 0.79 |
| Taught softmax | 0.94 | 0.72 | 0.00 | 0.33 |
| Taught MC Dropout | 0.90 | 0.71 | 0.00 | 0.33 |
| Taught EDL | 0.80 | 0.85 | 0.39 | 0.34 |

- `jumping_jacks` and `shoulder_press` transfer: the plain softmax model accepts and names
  100 of 101 and 101 of 102 windows correctly.
- `lateral_raise` does not: the plain model gets 7 of 102 (71 rejected, 24 called curl), the
  taught EDL model 13 of 102.
- `curl` is partial: 58 of 101 (plain), 74 of 101 (taught EDL).
- **Standing still is accepted as "lateral raise"** by the plain model (87 of 87 windows) and
  by the taught EDL model (85 of 87). Walking is accepted by the plain model (88 of 88) and
  mostly rejected by the taught EDL model (8 of 88 accepted).

So the two things the demo needs most, recognising a lateral raise and saying "unknown" for an
arm at rest, are the two things that fail without fine-tuning.

## Method

The recipe is the one decided on 2026-11-23 (`docs/decisions.md`): convolutional trunk frozen,
input normalization re-fitted, the two output layers trained; taught models keep the
"be uncertain" term on the background movements; EDL re-initializes its last layer and repeats
the KL ramp, and keeps no epoch of that ramp (added after the first run, `docs/decisions.md`,
2026-12-01). Two things are new for a single person, both implemented in `scripts/finetune.py`
and tested on synthetic sessions (`tests/test_finetune.py`):

1. **Testing on held-out sets (`--holdout-sets`).** There is nobody else to test on, so whole
   sets are held out. Three rounds; in each, one set of every known exercise is the test set,
   the next one validates and the third trains. A background label has two sets: one trains,
   one validates. `waving`, `torso_twists` and the two shifted placements are never trained on
   and are test data in every round. The report gives mean ± sd over the three rounds. Per
   round there are 33 to 34 training windows per known exercise, which is little; expect
   round-to-round spread.
2. **Taught models are selected on open-set validation macro-F1**, with the background
   validation sets, as in their first training (accepted 2026-11-24). The rejection threshold
   is the 95 % quantile of the known validation windows.

The model that is kept is trained afterwards on all sets except the last of each label, which
validates (68 training windows per known exercise).

## Steps

On the eGPU machine, in a clone of this repository. The RecoFit data are **not** needed: the
models are in `models/` and the recordings in `data/wearable/`.

```bash
git pull
uv sync --extra cu128 --group dev        # or --extra cpu: this training takes seconds on a CPU
uv run pytest -q tests/test_finetune.py  # the tooling works on this machine
```

A GPU is not required. `uaar.models.train_loop.device_for` uses CUDA when it is available.

**1. Look before training** (prints the window counts of every split and stops):

```bash
S=data/wearable/W01/20261201-181830
T=data/wearable/W01/20261201-181054
uv run scripts/finetune.py --run models/k4taught_recofit_edl_fold0_bg0_seed0 --train $S --holdout-sets --dry-run
```

**2. Estimate** (three rounds each; writes `reports/finetune/<model>_holdout-20261201-181830/report.md`,
saves no model):

```bash
for run in k4plain_recofit_softmax k4taught_recofit_softmax k4taught_recofit_edl; do
  uv run scripts/finetune.py --run models/${run}_fold0_bg0_seed0 --train $S --test $T --holdout-sets
done
```

The taught softmax run also reports MC Dropout on the fine-tuned network. Each report has two
tables: the held-out sets of the training session, and the other session (`curl` and
`shoulder_press` only), each with the RecoFit-only model as the "before" row.

**3. Check the estimate against the targets below.** If it misses, try in this order and
re-run step 2: `--epochs 120 --patience 40`; `--lr 3e-3`; `--full` (also trains the trunk).
Change one thing at a time and note what was changed.

**4. Train the models that are kept** (written to `models/<model>_ft-20261201-181830/`, the
taught softmax run also writes the `_mcdropout_` folder):

```bash
for run in k4plain_recofit_softmax k4taught_recofit_softmax k4taught_recofit_edl; do
  uv run scripts/finetune.py --run models/${run}_fold0_bg0_seed0 --train $S --test $T
done
```

Use the same extra options as in the accepted step 2.

**5. Put them on the live page.** In `configs/demo.yaml` set the three `run:` lines to

```
models/k4plain_recofit_softmax_fold0_bg0_seed0_ft-20261201-181830
models/k4taught_recofit_mcdropout_fold0_bg0_seed0_ft-20261201-181830
models/k4taught_recofit_edl_fold0_bg0_seed0_ft-20261201-181830
```

then `uv run scripts/demo.py --replay data/wearable/W01/20261201-181830` and watch the page
through the recording (`?speed=4` in the address plays it faster), and once more live with the
kit on. Check the rep-counter tab as well.

**6. Commit** `models/*_ft-*`, `configs/demo.yaml` and the `reports/finetune/` reports
(`git add -f reports/finetune` is not needed: only `reports/runs/` is ignored).

## Targets

These are judgement calls for a demo, not thresholds from the literature. On the held-out sets
(mean over the three rounds), for the two taught models:

| Measure | Target | RecoFit-only today |
|---|---|---|
| Known accuracy | at least 0.90 | 0.80 to 0.94 |
| Known windows kept | at least 0.85 | 0.71 to 0.85 |
| `lateral_raise` named correctly (see the per-round output) | most windows | 7 to 13 of 102 |
| Rest and taught movements accepted | at most 0.10 | 0.33 |
| Unknown movements (`waving`, `torso_twists`) accepted | at most 0.20 | 0.00 to 0.39 |

The plain softmax model is fine-tuned too so that the left card of the page stays a fair
"no uncertainty training" comparison: it should recognise the four exercises and is expected
to keep accepting unknown movement.

If the taught softmax and MC Dropout models lose their 0.00 on unknown movements after
fine-tuning, that is the price of adapting on four taught movements only; report it as found.

## What goes into the report and the slides

- One table: RecoFit-only against fine-tuned, on the held-out sets and on the second session.
  This is protocol P4 (zero-shot) and P4-ft of `docs/design/evaluation.md`, for one person.
- The three findings above (two exercises transfer, lateral raise does not, rest is accepted
  as an exercise) are worth stating whether or not fine-tuning fixes them.
- Limits to state: one wearer, one kit, one day; held-out sets come from the training session;
  three rounds with about 34 training windows per exercise.

## For the demo

- Use kit **UAAR-BD44**, worn as in the recording (left wrist, arrow toward the elbow), and do
  **not** calibrate its gyroscope again before the demo.
- The other kit (UAAR-8428) lost half its samples over Bluetooth on Dec 1. Do not use it on
  stage until that is understood.
- A cleaner test, if there is time: record one more short session on another day (one set of
  each of the twelve labels) and pass it as `--test`. It would be the first test across days.

## Open points

- Whether the gyroscope offset of UAAR-BD44 comes from a calibration done while the kit was
  moving. Checking it means recalibrating, which would invalidate this recording for the demo,
  so it waits until after Dec 3.
- Why UAAR-8428 loses samples over Bluetooth (`docs/decisions.md`, 2026-11-23 and 2026-12-01).
