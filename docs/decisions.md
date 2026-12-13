# Decisions

Dated log of design and plan changes. Each entry says what changed, why, and which design document was updated. The design docs under `design/` are the source of truth for *what*; `design/development-spec.md` for *how*.

## 2026-11-03

**Own firmware, FormCoach-compatible wire format.** The wearable runs UAAR firmware v0.1.0 (`firmware/`), a 50 Hz IMU streamer with a button-driven session marker and no on-device inference, instead of the FormCoach (BDA 696) firmware the design docs assumed. Reasons: the live demo needs a device with no sleep mode and no gate chatter; a firmware written for this course keeps the course boundary clean; both kits are flashed from this repository. The packet layout and CSV columns are deliberately identical to FormCoach's so one recorder reads either device and FormCoach's browser viewer can sanity-check a UAAR kit. Updated: `design/software-and-firmware.md` §4 (annotated), `firmware/README.md`.

**BMI160 configuration.** The range registers must be written after the sensors are in normal power mode, with a short delay between writes (datasheet interface idle time, 450 µs in suspend). Verified on kit UAAR-8428: 50.00 Hz, 20 ms spacing, zero dropped samples over 60 s, |a| = 0.987 g at rest, so the **(verify)** on units in `design/software-and-firmware.md` §4 is resolved: 4096 LSB/g and 32.8 LSB per °/s.

**Live demo (new deliverable D8).** The final presentation includes a live demonstration: a kit streams over BLE to a browser page (Web Bluetooth in Windows Chrome, because WSL2 has no Bluetooth stack), the page forwards samples over a WebSocket to a FastAPI backend in WSL that runs the trained models, and the page shows per-window predictions, probabilities and the uncertainty score for the four methods side by side, with "unknown" flagged above τ. A replay mode that feeds a recorded session through the same path is the on-stage fallback. The Streamlit upload app required by the course is kept and shares the inference code. *Superseded 2026-11-23: the live page is the course app, with three cards.*

**Fine-tuning on our own recordings (new experiment P4-ft).** Besides the zero-shot wearable test (P4), the backbone pretrained on RecoFit is fine-tuned on our recordings (head and normalization statistics; backbone frozen unless ablated) and evaluated leave-one-subject-out between the two of us. One model is fine-tuned on both subjects for the demo. Updated: `design/evaluation.md` (P4-ft to be added with the recipe at item 6.2), `design/models.md` §6. *Superseded by the fine-tuning recipe of 2026-11-23 (train on one person, test on the other).*

**Exercise set (shortlist, to confirm against the printed RecoFit label list).** Known: bicep curl, dumbbell shoulder press, lateral raise, squat, jumping jacks (all in RecoFit and MM-Fit, visible from the wrist, doable in a classroom with light weights or a water bottle). Unknown: two or three of arm circles, shadow boxing, waving, towel wringing. Plus one minute each of standing still and walking. About 20 minutes per subject in one sitting. *Superseded: RecoFit labels chosen 2026-11-05; four exercises (no squat) and MM-Fit dropped 2026-11-23.*

**Repository.** `~/academics/COMPE510_uaar` on the WSL ext4 filesystem, GitHub `uaar` (public). The design folder of the proposal repository is frozen and copied to `docs/design/`; the OneDrive repository keeps the proposal deck and course handouts.

**Datasets.** The public downloads were copied from the FormCoach machine's `data/external/` (same public files; download facts in `design/datasets.md` are cited from FormCoach's profiling). Only data files, no code.

**Schedule.** The Oct 8 week plan did not run; §10 of the development spec was rewritten from Nov 3 to Dec 8 with the decision point moved to Nov 18.

**RecoFit junk labels and the class pool (first real run).** Dropped as junk: the device-tap labels
("Tap Left Device", "Tap Right Device", "Tap IMU Device"), "Arm Band Adjustment", "Device on
Table", "<Initial Activity>", "Note", "Invalid" (650 single-exercise recordings, about 11 h).
Kept: "Non-Exercise" and "Rest" as the non-exercise set (P1-b), never as classes
(`split.nonexercise_labels`); "Unlisted Exercise" (4 subjects, never eligible) and "Walk" as
ordinary labels for now. The eligibility thresholds are still the spec defaults; the counts per
alternative are in `data-pipeline.md` and the decision is item 4.4. *Superseded 2026-11-05: eligibility 25 subjects / 10 minutes; `Walk` is non-exercise.*

## 2026-11-04

**RecoFit exercise windows come from the single file only (bug fix).** The single-exercise file
is a copy of the labelled segments of the multi-activity file (65 of 68 labels have identical
sample counts in both; one recording compared bit for bit), and the first pipeline run took
class windows from both, so every exercise sample was counted twice. There was no subject
leakage (splits are by subject), but per-class minutes and training time were doubled. New
config key `split.class_source: single`, stored in each split file and honoured by
`splits.select` and `splits.eligible_classes`; the non-exercise set still comes from the multi
file. This is what `design/datasets.md` §1 specified. Unique data: 132,787 exercise windows.
Split files written before this date have no `class_source` and select from both sources; they
are regenerated with the eligibility decision. Updated: `data-pipeline.md` (tables in unique
minutes), `design/development-spec.md` §3.3.

**MC Dropout shares the convolutional trunk across passes.** The backbone's only Dropout layers
sit after the global pooling, so the T stochastic passes differ only in the two-layer head.
`MCDropoutMethod` computes the convolutional features once per batch and repeats the head T
times by default (`share_trunk=True`); `share_trunk=False` runs the full network T times with
identical outputs. Consequence for Q3: with this backbone MC Dropout does not cost T full
passes (2.8 s against 19.2 s for the fold-0 test windows at T = 30; softmax 1.3 s), so the cost
comparison with EDL must report both the general T-pass cost and the shared-trunk cost.
To confirm with Sirena (owner of M4). *Inference cost was not measured (2026-11-25).*

**Evaluation and logistic regression: where the code differs from the spec's wording.**
(1) Logistic regression has 102 features, not "about 90" (the spec's own list gives 8 x 12 + 6).
(2) C is chosen with an explicit `GroupKFold` loop over a warm-started C path instead of
`GridSearchCV` (same model, scoring and refit; about three times faster). (3) `metrics.json`
holds the score-independent metrics (closed-set, calibration) once under `test_known` and the
per-score metrics under `scores`; the layout is documented in `uaar/eval/runner.py`.
(4) Standard AURC is 0 only when there are no errors, so the spec's "AURC of a perfect ranking
= 0" test is done on the excess AURC (`eaurc`), which is also reported. (5) `train.py` now
passes the training subjects to methods whose `fit` accepts `groups`, and indexes windows by
row position instead of assuming `window_id` equals the row. (6) No `uaar.mplstyle` file; the
plot style is a dict in `uaar/eval/plots.py`.

## 2026-11-05

Decided by Robert; the options and counts are in `data-pipeline.md`.

**Class eligibility: at least 25 subjects and 10 unique minutes** (`split.min_subjects: 25`,
`split.min_minutes: 10`, counted in the single file). 38 classes are eligible; each split has
28 known and 10 unknown. This is the tightest cut that keeps the demo exercises (Jumping Jacks
has 25 subjects and 11.4 minutes) and it drops the 21-subject cohort, whose classes would have
about four test subjects per fold. The plan's target of 10–16 known classes is replaced by 28:
it cannot be reached with thresholds without losing the demo exercises, and hand-picking a
smaller pool would be harder to defend. *Superseded 2026-11-23: four known exercises; the
28-class benchmark is kept as the hard case.*

**Demo and recording exercise set (RecoFit label strings).**
`Two-arm Dumbbell Curl (both arms, not alternating)`, `Shoulder Press (dumbbell)`,
`Lateral Raise`, `Squat (arms in front of body, parallel to ground)`, `Jumping Jacks`. The
specific curl and squat labels are used instead of the generic `Bicep Curl` and `Squat`: they
have 44 and 43 subjects instead of 25, and they fix the arm position, which is what a wrist
sensor measures. We perform them as named (both arms together; arms held out in front).
Updated: `wearable-recording.md` (protocol labels). *Superseded 2026-11-23: the squat is
dropped; four exercises.*

**Walk is non-exercise.** `Walk` (12,128 windows, the largest label by far) joins `Non-Exercise`
and `Rest` in `split.nonexercise_labels`: never a class, part of the P1-b test set, taken from
the multi file. Everyday motion is something the recognizer should reject, and the recording
protocol already has walking in its rest block.

**Near split and twin labels** (`configs/near_unknown_recofit.yaml`). The `near` split holds
out ten look-alikes of known classes: Bicep Curl, Squat, Dumbbell Squat (hands at side), Squat
Rack Shoulder Press, Sit-ups, Pushups, Side Plank Right side, Walking lunge, Static Stretch (at
your own pace), Dumbbell Deadlift Row. All five demo exercises are known in it, so the `near`
models are the ones used for the wearable tests (P4) and the live demo. In the random splits,
five pairs of labels that name the same exercise in two cohorts (Bicep Curl / Two-arm Dumbbell
Curl, Squat / Squat (arms in front ...), Sit-ups / Sit-up (hands positioned behind head),
Pushups / Pushup (knee or foot variation), Static stretch / Static Stretch (at your own pace))
are kept on the same side (`tied`), so a random split never holds out an exercise whose twin is
known; the `near` split does that on purpose. *Superseded 2026-11-23 for the demo and the
wearable tests: they use the fold-0 `bg0` four-exercise models.*

**Subject folds are stratified by exercise** (`split.stratify_folds: true`; decided by Robert
the same day, after the counts below were shown). *Problem:* RecoFit is four participant
cohorts with their own exercise lists, so an exercise has data from only 25 to 61 of the 94
subjects, and folds made by shuffling subjects left some classes almost without validation or
test subjects: in fold 3, 24 of the 38 eligible classes had one or two validation subjects and
11 had two test subjects. *Why it matters here:* the rejection threshold τ and early stopping
come from the validation subjects, the headline metrics are macro-averaged over classes with
confidence intervals that resample test subjects, and methods are compared fold by fold; a
class resting on one person makes all of these depend on that person. *Change:* subjects are
dealt into folds, and then into validation and training, by iterative stratification on the
subject x exercise table (Sechidis, Tsoumakas & Vlahavas 2011), implemented in
`uaar.data.splits.stratified_assign`. *Result:* every class has at least 3 validation, 5 test
and 17 training subjects in every fold. *Unchanged:* subjects are disjoint between train,
validation and test; fold sizes; the class splits. Only the list of exercises each subject
performed is used, no signals and no results. *Cost:* the split files were regenerated and the
fold-0 runs restarted; the runs made on the old folds (two class splits) are kept in
`reports/runs/unstratified-fold0/` and are not used. This replaces the plain `GroupKFold` of
`design/datasets.md` §6. Full write-up with the before and after tables, worded for the
report and slides: `data-pipeline.md`, "Subject folds are stratified by exercise". *No
confidence intervals or significance tests were computed (2026-11-25).*

**EDL trains with the digamma loss, not the squared-error loss** (`configs/p1/edl.yaml`:
`loss: digamma`; Robert asked for this to be tested on 2026-11-05 after the diagnostics below,
and for alternatives to be tried). *Problem:* with the paper's preferred loss (Eq. 5, squared
error) and its 10-epoch KL ramp, EDL did not train on the 28 known classes. On the four fold-0
class splits the test macro-F1 was 0.19 to 0.31 (softmax: 0.67 to 0.77), and in three of the
four runs early stopping kept the weights of the first epoch, because validation macro-F1 fell
as the KL weight ramped in. With early stopping off and a 60-epoch ramp the squared-error loss
still reached only 0.55 macro-F1 on `near`, and more than half of the windows had zero evidence
for every class (vacuity exactly 1, every probability 1/28). *Change:* the expected
cross-entropy loss (Eq. 4 of Sensoy et al. 2018, the digamma form) with the same KL term and
the same 10-epoch ramp. *Result (fold 0, seed 0, four class splits):* macro-F1 0.72, 0.64, 0.66,
0.70 (mean 0.68, softmax 0.72); unknown AUROC by vacuity 0.59, 0.62, 0.70, 0.58 (mean 0.62,
softmax 0.59, MC Dropout 0.66); training takes about two minutes per run. *Weak spot:* the
expected probabilities are far too low for the accuracy, ECE 0.36 to 0.41 (softmax 0.08).

Variants tried on fold 0, seed 0 (`near` / `rand0`; runs in `reports/runs/edl-debug/`, not in
any table). `kl_weight` is the value the KL weight ramps to (the paper uses 1).

| EDL variant | macro-F1 | ECE | unknown AUROC (vacuity) | non-exercise AUROC | misclassification AUROC |
|---|---|---|---|---|---|
| digamma, `kl_weight` 1 (default) | 0.723 / 0.643 | 0.409 / 0.358 | 0.585 / 0.624 | 0.768 / 0.754 | 0.855 / 0.784 |
| digamma, `kl_weight` 0.1 | 0.752 / 0.642 | 0.213 / 0.220 | 0.571 / 0.576 | 0.769 / 0.717 | 0.818 / 0.749 |
| digamma, `kl_weight` 0.01 | 0.730 / 0.647 | 0.114 / 0.096 | 0.566 / 0.618 | 0.720 / 0.667 | 0.782 / 0.674 |
| digamma, `kl_weight` 0 (no KL term) | 0.676 / 0.634 | 0.107 / 0.073 | 0.524 / 0.624 | 0.659 / 0.628 | 0.649 / 0.586 |
| log marginal likelihood (Eq. 3), `kl_weight` 1 | 0.713 / 0.593 | 0.374 / 0.362 | 0.597 / 0.599 | 0.776 / 0.744 | 0.866 / 0.800 |
| digamma, exponential evidence | 0.715 / 0.620 | 0.217 / 0.278 | 0.574 / 0.568 | 0.790 / 0.743 | 0.872 / 0.802 |
| softmax, 1 − max p (for reference) | 0.774 / 0.667 | 0.076 / 0.078 | 0.586 / 0.542 | 0.799 / 0.730 | 0.857 / 0.793 |

What the variants show: (1) no variant detects unknowns better than the default; (2) the KL
weight trades calibration against the quality of vacuity: lowering it brings ECE down to the
softmax level, but vacuity then separates wrong from right predictions, and exercise from
non-exercise, worse; (3) with the full KL weight the Dirichlet has evidence for one class only,
so vacuity, 1 − max p̂, entropy, mutual information and differential entropy rank the windows
the same way (unknown AUROC equal to within 0.002), and a different score cannot help; with a
low KL weight they differ, and 1 − max p̂ is then the better score for misclassification.
One fold, one seed and two class splits: differences of a few points between variants are not
established. *Open for Robert:* keep `kl_weight` 1 for the main comparison (the published
schedule, best vacuity, poor ECE) and report the KL weight as an ablation, or adopt 0.1.
Code: `kl_weight` and `loss: log` were added to `uaar.models.edl` for these runs. The runs made
with the squared-error loss are kept in `reports/runs/edl-mse-fold0/` and are not used.
*The KL weight stays 1 (2026-11-25).*

## 2026-11-23

Decided by Robert in a session with the AI assistant, after the fold-0 results of Nov 5 were
reviewed (84 to 93 % of unknown windows accepted at τ by every method on the 28-class
benchmark; FPR@95 86 to 91 %).
Write-up for the report and slides: `methods.md`, "Background windows in training".

**The benchmark is cut to four known exercises.** `Two-arm Dumbbell Curl (both arms, not
alternating)`, `Shoulder Press (dumbbell)`, `Lateral Raise` and `Jumping Jacks`: the exercises
of the demo, chosen because the wrist moves in all of them (the squat of the Nov 5 list barely
moves the wrist and was dropped). *Why:* the project only needs to be a small example, the
presentation (Dec 3) is 6 to 7 minutes long, and with 28 similar classes the models are unsure
about so many known windows that the 95 % threshold accepts almost everything. The 28-class
runs of fold 0 are kept as the hard case and are not extended to the other folds.

**Variants of a known exercise are not unknowns.** `Bicep Curl` and `Squat Rack Shoulder
Press` are left out of training and out of the unknown test set (`lookalike_classes`); they
are evaluated as their own set, where every model accepts about 90 % of their windows.

**Three tiers** (`background.mode`; protocols `k4plain`, `k4taught`, `k4other`). (1) *Plain*:
the four methods trained on the four exercises only; this is the problem statement. (2)
*Taught*: softmax with a uniform-target term (weight 0.5) and EDL with KL(Dir(α) ‖ Dir(1))
(weight 1) on background windows, MC Dropout on the taught softmax network; this is the main
result and the demo. (3) *Other class*: softmax with the background windows as a fifth class,
one reference row. Logistic regression stays plain. *Why taught and not only an Other class:*
with an Other class the rejection is ordinary classification and every method does the same
thing; in the taught models the uncertainty score still makes the decision, so the methods'
scores can be compared, which is the subject of the project. The Other class is reported so
that the comparison is on the table.

**Background and held-out classes** (`configs/known4_recofit.yaml`, split files
`fold{k}_bg{0,1,2}.json`). The 32 other eligible classes are divided at random, three times,
into 16 background classes (windows a model may see in training) and 16 held-out classes (the
unknown test set). Twin labels and the look-alike pairs of `configs/near_unknown_recofit.yaml`
stay on one side. *Why this was added by the assistant:* in the first trial run the division
ignored the twins, so `Pushups` could be background while `Pushup (knee or foot variation)` was
"unknown", and a "never-seen" exercise could have been seen under its other label. The
division now rules that out (the effect on the numbers was not measured separately). Background training data per
run: 8,000 exercise windows and 4,000 non-exercise windows of the training subjects.

**Results** (5 folds × 3 divisions × 1 seed, 15 runs per row; share of unknown exercise windows
accepted at τ). Plain: logistic regression 59.9 %, softmax 64.7 %, MC Dropout (mutual
information) 77.4 %, EDL 63.0 %. Taught: softmax 6.3 %, MC Dropout (entropy) 6.1 %, EDL 5.2 %.
Other class: 5.1 %. Known accuracy is 0.96 in every tier. The taught models and the Other
class are level; the fold-0 trial that suggested this (7 %, 4 %, 3 %) was confirmed on all
folds only after the checkpoint criterion below was fixed.

**Taught models are selected on open-set validation macro-F1** (assistant's change, for Robert
to confirm). The first full sweep kept the usual criterion, macro-F1 on the known validation
windows. That is 1.0 from the first epochs of a four-class problem, so early stopping kept
checkpoints from before the background term had been learned: 12.9 ± 11.4 % (softmax) and
17.0 ± 16.3 % (EDL) of unknown windows accepted, 68 % in the worst run (best epoch 0). The
criterion now is macro-F1 over the four classes plus "rejected" on the known and background
validation windows, with the threshold at the 95 % quantile of the known validation scores
(`uaar.models.base.open_macro_f1`), which mirrors how the Other-class model is selected. It
uses validation data only and was fixed before the re-run, but the change was prompted by
test results; the report should say so. The first runs are in
`reports/runs/k4taught-f1-selection/`. *Accepted by Robert 2026-11-24.*

**MC Dropout's primary score is entropy for taught networks**
(`uaar.models.factory.primary_score`). Mutual information accepts 97 % of unknown windows
there (AUROC 0.34): the taught network is flat in every dropout pass, so the passes agree.
For plain networks the primary score stays mutual information.

**MM-Fit and RecGym are dropped** (stretch goals 1 and 2; neither loader was started).
Robert asked for confirmation that the course does not require more than one dataset; the
requirement map in `design/README.md` §7 lists one public dataset, and the original
instruction document is not on this machine, so that check is Robert's. *Checked 2026-11-24:
one dataset is enough.*

**Not decided here:** the EDL KL weight (still 1, the open question of Nov 5); whether the
report's headline uses the share accepted at τ or FPR@95 (they differ most in fold 4, where τ
from the validation subjects rejects about 10 % of the test subjects' known windows).
*Headline decided 2026-11-24: the share accepted at τ. The KL weight stays 1 (2026-11-25).*

**The course app is the live page, not a separate Streamlit app** (Robert, 2026-11-23). The
requirement "upload data, show prediction, explain output" is met by `web/index.html`, served
with the predictions by one command (`scripts/demo.py`): upload is the live Bluetooth stream of
the kit or a recorded `raw.csv`; prediction is one card per model; the presenters explain the
output, and each card names the model's uncertainty measure in plain words. Cards: the plain
softmax network, taught MC Dropout (predictive entropy) and taught EDL (vacuity). The bars
share a 0–100 % scale (each score divided by its largest possible value), so they are
comparable in direction; each model's limit comes from its own validation data. `--replay`
plays a recording on load (testing, and the fallback on stage). The earlier console is
`/record.html`. `scripts/serve_web.py` and `scripts/live_server.py` are removed.

**Final models are tracked in git** (Robert, 2026-11-23): `models/`, filled by
`scripts/export_model.py` and `scripts/finetune.py`, so the page runs from a fresh clone. It
holds the eight fold-0 `bg0` four-exercise models and will hold the fine-tuned ones; the other
cross-validation runs stay in `reports/runs/` (not in git).

**Fine-tuning recipe for our own recordings** (Robert approved the outline, 2026-11-23;
`uaar.models.finetune`, `scripts/finetune.py`). Start from a RecoFit four-exercise model;
freeze the convolutional trunk; re-fit the input normalization on the training person's
windows; train the two output layers on their known sets; a taught model keeps its
"be uncertain" term on their background movements (`standing_still`, `walking`,
`arm_circles`, `shadow_boxing`); the last set of every label is validation, for early stopping
and a new threshold; test on the other person, both directions. `waving` and `torso_twists`
are never trained on and are the unknown test. Label roles: `configs/wearable.yaml`.
*EDL differs (assistant's change, for Robert to review):* on the fold-0 taught EDL model the
outputs before the softplus are near −8.5 for anything unfamiliar, where the softplus slope is
about 0.0002, so the last layer hardly moves and fine-tuning stayed at "no evidence for
anything". The EDL fine-tune therefore re-initializes the last layer and repeats the KL ramp of
the first training. *Status:* tested only on synthetic sessions (sinusoids per label), where
softmax and EDL both reached 1.0 known accuracy on the second "person"; nothing is known yet
about real wrist data. `--full` also trains the trunk, as a fallback.

**Bluetooth sample loss is not understood yet.** A browser session on 2026-11-23 lost 110 of
about 2,600 samples (4 %) while the kit was worn and moved; a 90 s comparison of the Bluetooth
and USB streams with the kit lying still lost none of 4,414. The firmware does not check
whether a notification was accepted. The recording tools must show loss per set.

## 2026-11-24

**Checkpoint selection for the taught models is accepted** (Robert): they are selected on
open-set validation macro-F1 (the entry of 2026-11-23). The report states the rule; it does
not need to narrate how it was arrived at.

**Headline metric: the share of windows accepted at the threshold** (Robert), for unknown
exercises and for non-exercise, with known accuracy next to it. FPR@95 and AUROC stay in the
tables as supporting numbers.

**One dataset is enough.** The course handout (`Project_instruction.pdf`, read on this date)
asks for "a real-life engineering problem ... and associated dataset" and for at least two
related papers; it has no requirement for several datasets. Dropping MM-Fit and RecGym
(2026-11-23) stands. The handout's report outline has eleven sections, "Individual
contributions" is mandatory, AI use must be documented in the report, and the final
presentation is described there as 10 to 15 slides in 10 minutes; the instructor has since set
it at 6 to 7 minutes on Dec 3 (Robert), so the deck has seven slides.

## 2026-11-25

**Documentation brought in line with the project.** The README, `docs/`, `docs/design/`,
`web/README.md` and `models/README.md` were checked against the code, the configs and the
result tables, and now describe the project as it is: one dataset (RecoFit), the four-exercise
benchmark in three tiers as the main experiment, the 28-class benchmark (fold 0 only) as the
hard case, and the live page as the course app. Plans that were dropped are named in one
sentence with a pointer to the dated entry here; earlier entries of this log are not rewritten,
only given one-line pointers to the entries that supersede them.

**Not done, and not planned before submission unless time allows:** several training seeds
(results are mean ± sd over 15 runs, one seed); significance tests and bootstrap confidence
intervals (`uaar.eval.stats` was never written); inference-cost measurements (`uaar.eval.cost`
was never written); figures (the plotting functions in `uaar.eval.plots` exist, no script calls
them); LED feedback from the page to the kit. The EDL KL weight stays 1, the value of the
published schedule (the open question of 2026-11-05).

**Ownership.** The two ownerships recorded are the course rule of one new algorithm per member:
EDL is Robert's and MC Dropout is Sirena's. The design documents no longer assign other modules
or roles; what each member did is recorded in `contributions.md`, where each member writes
their own entries.



## 2026-11-30

**Submission date is Dec 13** (Robert): the video, the code (a separate copy made for the
submission), the final report, the proposal slides and the final slides are all due Dec 13
2026. The presentation stays on Dec 3. This replaces the Dec 8 date used until now.

**The app gets a second view that puts one model to work: a rep counter** (Robert). The
handout asks the app to demonstrate one model ("You only need to demonstrate one"); the page
showed three side by side. The demo now has two steps: first the comparison of the three
models, then a view in which the taught EDL model alone drives a task: repetitions are counted
only while the model accepts a known exercise and are attributed to that exercise; while it
answers "unknown" nothing is counted. EDL is used because it had the lowest share of unknown
windows accepted among the taught models and needs one pass. *Course boundary:* rep counting is
also part of Robert's BDA 696 project (FormCoach) and was listed as out of scope in the UAAR
design overview. The counter here is written from scratch for UAAR, with no FormCoach code,
and is a small signal-processing step on top of the model's decision; the overlap in topic is
for Robert to state in both reports.

**Exploratory analysis and the datasets in the report** (Robert): the report includes the
exploratory findings with generated figures; the raw and processed data (about 3.0 and 2.1 GB)
are described with their source and the commands that rebuild them, not shipped.

**A slide on the wearable** is added to the deck just before the app slide (Sirena's idea):
two photos supplied by the team, one of the kit being assembled and one of the finished kit
with the sensor axes drawn on it. The deck has eight slides.

**Kit K1 is not gyro-calibrated yet**; both kits are calibrated at the recording session.
Module ownership beyond EDL and MC Dropout stays as recorded on 2026-11-25 for now.

**No GPU is used.** Fine-tuning trains two small layers on a few hundred windows and takes
seconds on the laptop CPU; the full 120-run sweep took about 50 minutes on it.

## 2026-12-01

**Fine-tune on one person's recordings** (Robert). Robert recorded the full protocol alone on
2026-12-01 (`data/wearable/W01/20261201-181830`, kit UAAR-BD44); Sirena may not record. A
model adapted to one wearer and one kit is better for the demo than no adaptation, and is
reported as "personalised to one wearer", not as a cross-person result. Plan, data checks and
commands: `finetune-plan.md`. Training is run by Robert on his machine, not by the assistant.

*What the recording showed before any training:* the RecoFit-only models recognise
`jumping_jacks` and `shoulder_press` on the wrist kit almost perfectly, `curl` partly and
`lateral_raise` hardly at all (7 to 13 of 102 windows), and both the plain softmax and the
taught EDL model accept an arm at rest as "lateral raise" (87 and 85 of 87 windows).

*Tooling added for this* (`scripts/finetune.py`, `uaar.data.wearable_windows`,
`uaar.models.finetune`): `--holdout-sets` tests on held-out sets of the same recordings in
three rounds; `--train`/`--test` accept single session folders; windows containing lost
samples are left out; a window belongs to the set its middle lies in (before, the first window
of a set could be grouped apart from its set); taught models are selected on open-set
validation macro-F1 when fine-tuned, as in their first training; `--dry-run` prints the split.

**Kits.** UAAR-BD44 has a constant gyroscope offset of about (9.4, 10.4, 13.6) °/s although
its calibrated flag is set; it must not be recalibrated between this recording and the demo.
UAAR-8428 lost more samples than it delivered over Bluetooth in one session that day and is
not used on stage until that is understood.

**Fine-tuning was run the same evening** (by the assistant on Robert's machine, at his request;
PyTorch 2.11 with CUDA on the RTX 3070 eGPU, although a CPU is enough). `finetune-plan.md`
was followed without changes: default settings (60 epochs, patience 20, learning rate 1e-3,
trunk frozen); none of the fallbacks of step 3 were needed.

*Held-out sets, mean over the three rounds* (`reports/finetune/*_holdout-20261201-181830/`),
RecoFit only → fine-tuned:

| Model | Known accuracy | Known kept | Unknown accepted | Rest and taught accepted |
|---|---|---|---|---|
| Plain softmax | 0.81 → 0.98 | 0.73 → 0.93 | 0.80 → 0.73 | 0.81 → 0.92 |
| Taught softmax | 0.94 → 0.99 | 0.72 → 0.94 | 0.00 → 0.00 | 0.32 → 0.01 |
| Taught MC Dropout (no "before" row in the report) | 0.99 | 0.95 | 0.00 | 0.01 |
| Taught EDL | 0.80 → 0.99 | 0.85 → 0.95 | 0.39 → 0.07 | 0.33 → 0.01 |

All targets of the plan are met by the three taught models. Per label, summed over the three
rounds: `lateral_raise` is named correctly in 101 to 102 of 102 held-out windows (7 to 13
before), and the taught models accept 0 of 124 `standing_still` windows. The plain softmax
model still accepts rest, walking and waving as exercises, as expected: it stays the "no
uncertainty training" card. The 0.07 of the taught EDL model is `torso_twists` (23 of 174
windows accepted); it accepts no `waving` window.

*Found on the way, to state in the report:*

- **A kit worn differently is rejected.** The taught models accept 2 to 6 % of the
  `curl_rotated90` and `curl_loose` windows after fine-tuning (48 to 50 % before). The EDL
  model still names 94 % of them "curl" but does not accept them; the two softmax models name
  the rotated curl wrongly. Personalising made the models specific to how the kit was worn.
- **Across sessions the taught EDL model keeps fewer known windows** than on its own session:
  0.84 ± 0.11 of the `curl` and `shoulder_press` windows of `20261201-181054` in the three
  rounds, 0.95 for the model that is kept (accuracy 1.00 in both). The softmax models keep
  0.92 to 0.99.

*The models that are kept* are in `models/*_ft-20261201-181830/` and on the live page
(`configs/demo.yaml`). Checked by sending the whole recording through the page's server
(`/ws`) at four times its speed: the two taught cards name the four exercises in 90 to 99 of
about 100 windows each and accept none of the 171 `standing_still` and `walking` windows; the
rep counter shows 13 to 17 repetitions per set of curl, press and raise and 26 to 28 jumping
jacks. This replay contains the training sets, so it tests the page, not the models. Not done:
the check with the kit on.

*The live server cannot answer eight windows per second on this machine.* A replay at eight
times the recorded speed falls behind until the connection drops; `?speed=4` works.

**An EDL fine-tune keeps no epoch of its KL ramp** (Robert, after a live test the same evening).
On the live page the rep counter, which the taught EDL model drives, recognised the exercises
less readily than the three cards of the comparison. It was the same fine-tuned model; the
cause was the checkpoint. The model kept above was epoch 3 of a fine-tune whose last layer is
re-initialized and whose KL weight ramps over 10 epochs: it had little evidence for anything,
so on recognised exercises its vacuity sat at 73 to 94 % of the rejection limit (softmax and
MC Dropout: 0 to 43 % of theirs), and a small change in how the kit sits pushed it over. It
was chosen because the open-set validation score is nearly flat over the epochs (0.970 at
epoch 3, 0.956 to 0.966 later: a few of 277 windows) and the earliest best epoch wins.

*Rule:* in an EDL fine-tune the weights come from the first epoch with the full KL weight or a
later one (`uaar.models.train_loop.fit(min_epoch=...)`, set by `uaar.models.finetune`). The
cut-off follows from the training settings (`kl_anneal_epochs`); later cut-offs kept even more
windows of the second session but would have been chosen on that test session. Softmax
fine-tunes are unchanged, so the plain softmax and the two taught softmax-based models above
stand.

*The taught EDL model again* (same commands; these numbers replace the EDL numbers above):

| Taught EDL | Known accuracy | Known kept | Unknown accepted | Rest and taught accepted | Second session: known kept |
|---|---|---|---|---|---|
| Epoch 3 (before) | 0.995 | 0.948 | 0.066 | 0.005 | 0.84 ± 0.11; kept model 0.946 |
| Rule above | 0.995 | 0.948 | 0.034 | 0.012 | 0.90 ± 0.06; kept model 0.990 |

The plan's targets are still met. Per label over the three rounds: `lateral_raise` 102 of 102
named correctly (99 accepted), 0 of 124 `standing_still`, 12 of 174 `torso_twists`, 0 `waving`,
5 of 87 `shadow_boxing`. A kit worn differently is still rejected (2 % of the `curl_rotated90`
and `curl_loose` windows kept; 99 % of them named "curl"). The kept model is epoch 21. On the
page's live path it accepts 201 of 204 windows of the second session with the right name and
rejects none in the middle of a set (192 and 9 before); its vacuity on recognised exercises is
40 to 79 % of the limit.

**The rep view can switch its model** (Robert): "Count with" hands the counter to the taught
EDL network or to MC Dropout (`reps.choices` in `configs/demo.yaml`), to compare the two live.
EDL stays the model the view opens with (decided 2026-11-30); which one is used on stage is
open until both have been tried with the kit on. The counts are kept when the model changes.

## 2026-12-02

**The live page uses models fine-tuned on both of us** (decided by the assistant on Robert's
instruction to fine-tune on Sirena's recording, compare with the models of 2026-12-01 and put
the best set on the page; Robert asked for a choice between the two sets, the set trained on
both is the assistant's addition). The W01-only models stay available:
`uv run scripts/demo.py --config configs/demo-w01.yaml`.

*Sirena's recordings* (`data/wearable/W02`, kit UAAR-BD44, **right wrist**; W01 wore it on the
left). `20261201-225415` is used: 24 sets, the ten labels of the protocol without the two
shifted placements, 50 Hz, no lost samples, no gyroscope clipping, three accelerometer samples
above 7.5 g. `20261201-165950` is left out: one `curl` set, no summary in its `meta.json`, and
the kit's clock restarts in the middle of its `raw.csv`. Same commands as `finetune-plan.md`, same
settings.

*Models fine-tuned on W01, on W02 and on both, on the same held-out sets* (three rounds, mean;
MC Dropout / EDL, both taught). The two W02-only rows and the pooled result are also in
`reports/finetune/*_holdout-20261201-225415/` and `*_holdout-W01+W02/`; the split by wearer of
the other rows comes from a one-off script with the functions of `scripts/finetune.py`.

| Fine-tuned on | Tested on | Known accuracy | Known kept | Unknown accepted | Rest and taught accepted |
|---|---|---|---|---|---|
| W01 | W01 | 0.99 / 1.00 | 0.95 / 0.95 | 0.00 / 0.03 | 0.01 / 0.01 |
| W02 | W01 | 0.26 / 0.21 | 0.76 / 0.62 | 0.73 / 0.39 | 0.86 / 0.34 |
| both | W01 | 0.98 / 0.98 | 0.98 / 0.94 | 0.00 / 0.02 | 0.05 / 0.08 |
| W01 | W02 | 0.53 / 0.63 | 0.09 / 0.25 | 0.00 / 0.00 | 0.00 / 0.07 |
| W02 | W02 | 1.00 / 0.99 | 0.92 / 0.95 | 0.53 / 0.55 | 0.09 / 0.03 |
| both | W02 | 1.00 / 1.00 | 0.88 / 0.95 | 0.30 / 0.41 | 0.03 / 0.05 |

- **Between the two sets that were asked about, the W01 models are the better ones.** On their
  own wearer both recognise the exercises, but the W02 models accept more than half of the
  unknown movements (target of `finetune-plan.md`: at most 0.20), most of it
  `torso_twists` (157 to 162 of 174 windows; `waving` 26 to 28). On the other wearer the W01 models answer
  "unknown" (they keep 9 to 25 % of the windows); the W02 models keep most windows and name
  them wrongly (accuracy 0.21 to 0.26, below chance).
- **The difference between us is mostly the wrist.** With W02's windows mirrored to the other
  wrist (sign of `ay`, `gx`, `gz`), the W01 models name 0.86 to 0.99 of them correctly, and the
  W02 models 0.95 to 0.98 of W01's mirrored windows.
- **The models trained on both are as good on W01 as the W01 models and work on W02.** On W01
  they cost some rejection of the taught movements (`shadow_boxing`: 16 to 21 of 87 windows
  accepted, `arm_circles`: 19 of 87 by EDL; `standing_still` 0 of 124, `walking` at most 2 of
  132) and, for EDL,
  `lateral_raise` (86 of 102 accepted, 99 before). They gain tolerance to how the kit is worn:
  84 to 85 of 87 `curl_loose` windows are accepted with the right name (4 to 10 before), and on
  W01's second session they keep 0.99 of the known windows in every round (0.90 to 0.94
  before). On W02 `torso_twists` is still accepted as an exercise (101 to 141 of 174) and
  MC Dropout rejects a third of her `lateral_raise` windows: with her wearing the kit the rep
  counter should stay on the EDL network.
- Pooled over both wearers the taught models reach accuracy 0.99, known kept 0.95, rest and
  taught movements accepted 0.04 to 0.07, unknown movements accepted 0.13 (MC Dropout) to 0.21.

**The gyroscope offset of UAAR-BD44 is a stored calibration, and W02's recordings do not have
it.** Every sample of W01's sessions carries the calibrated flag and reads about
(9.4, 10.4, 13.6) °/s at rest; every sample of W02's two sessions has the flag cleared and
reads about 0. The firmware stores the bias once it is calibrated and never clears it, so
W02's sessions were either recorded before the kit was calibrated (their folder names say
16:59 and 22:54, W01's 18:10 and 18:18: the two laptops' clocks would then disagree) or the
kit's memory was erased afterwards. Which state the kit is in now is not known. Removing the
offset from W01's held-out windows costs the W01 models 7 to 10 points of known windows kept
(0.94 to 0.95 → 0.84 to 0.88); the models trained on both keep 0.95 to 0.97, and with the
offset added to W02's windows 0.88 to 0.93. This replaces the instruction of 2026-12-01 not to
recalibrate: with the page's default models either state works. Check the state before the
demo (the flag of a fresh recording, or the kit's boot banner) and leave it as it is.

**A simpler short deck for Dec 3.** After a rehearsal Robert and Sirena found
`report/slides_short.pptx` too dense for about ten minutes with the demo. A new deck,
`report/slides_short_v2.pptx` (generator `report/build/slides_short_v2.js`), keeps the seven
slides and the style and says less on each; the old deck is kept unchanged for comparison.
Decided by Robert:

- Title "How to make AI less of a know-it-all", subtitle "Uncertainty-aware activity recognition
  on a custom built wearable IMU". The title visual is two speech bubbles for one movement
  that is not exercise: an activity tracker left on at lunch, the wearer eats a burger, the
  standard model says "Curl. I'm 90% sure." and the uncertainty-aware one says "I don't know
  this movement." (Robert's example; an illustration, not a measured case.)
- *The headline numbers of the deck are for non-exercise movement* (`test_nonex`: rest, walking,
  non-exercise), not for the 16 unseen exercises: the plain softmax network accepts 74 % of
  these windows, the taught one 3 % (MC Dropout 73 to 3, evidential 67 to 2; means of 15 runs).
  *Why:* resting and walking are easier to explain in a short talk. The unseen-exercise numbers
  (65 to 6) stay the headline of the report and are in the speaker notes. Note for questions:
  the taught models see rest from other people in training.
- The results slide shows this as two grids of 100 dots (plain, taught) for the softmax network,
  with the other two networks in one line. Logistic regression is on the models slide only.
- The training slide is ordered plain, "Other" class, taught, with taught marked as our
  approach. The four protocol facts (5 folds, 16 exercises, 16 others + rest, 15 runs) moved to
  the models slide.
- Citations are small and sit where each idea is used (RecoFit in the task, MC Dropout and
  evidential deep learning on the models slide, outlier exposure on the taught panel); the
  "We build on" paragraph is gone.

**The model cards show the class probabilities** (Robert, after feedback that the page showed
only the uncertainty score). Each card of the live page, in both views, has a row of tiles, one
per exercise in the exercise's colour: the stronger the colour, the higher the model's
probability for that exercise. Only the top exercise shows its percentage. Chosen by Robert
from a mockup over a split bar, small bars and a heatmap over time, to add the probabilities
without more labels and numbers. To make room the subtitle of a card gives way to a one-word
`tag` beside the model's name (Plain, Taught; `configs/demo*.yaml`); the tag is the
assistant's addition, accepted with the mockup. A switch, "Class probabilities" (on by
default, one setting for both views, remembered in the browser), turns the tiles off: the
cards are then exactly as before, as a fallback on stage. The probabilities were already in
the server's messages; the change is in `web/` and the `tag` field. Checked with the
recording `data/wearable/W01/20261201-181830` replayed through the page in headless Edge at
1920×1080: tiles on, tiles off and the rep view fit one screen. Not checked with the kit on.

## 2026-12-10

**The final report** (Robert, answering the assistant's questions after its review of Sirena's
draft, `Uncertainty-Aware Activity Recognition_Project Report.pdf`). The report is
`report/final_report.docx`, generated by `report/build/report.js` (figures:
`report/build/report_figures.py`); `report/final_report.pdf` is the same file exported through
Word.

- *Approach:* a fresh text written from `report/outline.docx` and the documents, with the
  draft as the list of what to cover, not an edit of the draft.
- *Length:* seven pages for everything (all eleven sections of the handout, no separate title
  page), single column, 1 inch margins, 11 pt.
- *Our wearable:* a short subsection of the results with one table (the taught EDL model:
  RecoFit only, fine-tuned on Robert, the same model on Sirena, fine-tuned on both), worded as
  models personalised to two wearers.
- *MC Dropout in the main table:* the entropy rows only, in both setups (63 % and 6.1 %), as in
  the bar chart. The headline range of the plain models is therefore 60 to 65 %, not 60 to
  77 %; mutual information (77 % plain, 97 % taught) is one paragraph of the results.
- *Figures:* the bar chart of unknown windows accepted, a new screenshot of the live page, the
  class-size figure, the photo of the kit with its axes, and Sirena's pipeline diagram
  (`report/assets/UAAR_pipeline.png`, supplied by Robert).
- *Section 11:* Sirena's contributions are drafted from the project record and highlighted
  for Sirena to correct; AI use is one paragraph that names Claude Code and says it wrote most
  of the code, ran the experiments and drafted the report.

*Added by the assistant, to be checked:* the class-size figure is redrawn in two columns
(`fig_class_sizes.png`) and placed before the list of exploratory findings, so that it fits
the page; the screenshot shows the recording of 2026-12-01 while the wearer stands still (the
plain network answers "Lateral raise", both taught models "Unknown"); the report states that
the epoch rule of the taught models was changed after a first evaluation on the test people
(entry of 2026-11-24). Highlighted in yellow in the file and still open: the video link, and
what Sirena did on MC Dropout.

*If the Word file is edited by hand,* `report/build/report.js` will overwrite those edits: make
later changes in one place only.
