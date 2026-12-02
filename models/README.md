# Final models

The final copy of every model the live page or the report depends on. `reports/runs/` holds
all runs of all sweeps and is not in git; a model is copied here with
`uv run scripts/export_model.py <run_dir>`, and `scripts/finetune.py` writes here directly.
Each folder loads like a run directory (`uaar.models.factory.load`, `configs/demo.yaml`).

| Folder | What it is |
|---|---|
| `k4plain_recofit_{softmax,mcdropout,edl,logreg}_fold0_bg0_seed0` | the four methods trained on the four exercises only (fold 0, background split `bg0`) |
| `k4taught_recofit_{softmax,mcdropout,edl}_fold0_bg0_seed0` | the taught models: also trained to be uncertain on other RecoFit movements |
| `k4other_recofit_softmax_fold0_bg0_seed0` | the reference softmax with an explicit "Other" class |
| `*_ft-<recordings>` | a model above fine-tuned on wearable recordings (`scripts/finetune.py`); `finetune.json` and `report.md` say how and how well. A softmax fine-tune also writes the matching `_mcdropout_` folder |
| `..._ft-20261201-181830` (plain softmax and MC Dropout, taught softmax, MC Dropout and EDL) | fine-tuned on W01's session of 2026-12-01 (left wrist, kit UAAR-BD44, `docs/finetune-plan.md`): personalised to one wearer. `configs/demo-w01.yaml` puts them on the live page |
| `..._ft-20261201-225415` (the same five) | fine-tuned on W02's session of 2026-12-01 (right wrist, same kit). Kept as the other half of the two-person comparison; not on the live page |
| `..._ft-W01+W02` (the same five) | fine-tuned on both sessions together. **The live page uses these** (`configs/demo.yaml`: plain softmax, taught MC Dropout, taught EDL), chosen on 2026-12-02 (`docs/decisions.md`). Held-out estimates of all three sets are in `reports/finetune/` |

Fold 0 is one of five folds; the numbers in the report are means over all folds and background
splits, not the numbers of these particular models.
