Fine-tuned and tested on 20261201-181830: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.800 ± 0.038 | 0.798 ± 0.034 | 0.845 ± 0.012 | 0.388 ± 0.000 | 0.332 ± 0.012 | 0.966 ± 0.000 | 0.500 ± 0.000 |
| edl, fine-tuned | vacuity | 0.995 ± 0.007 | 0.995 ± 0.007 | 0.948 ± 0.027 | 0.066 ± 0.028 | 0.005 ± 0.007 | 0.937 ± 0.045 | 0.023 ± 0.033 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.966 ± 0.000 | 0.982 ± 0.000 | 0.985 ± 0.000 |
| edl, fine-tuned | vacuity | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.844 ± 0.108 |
