Fine-tuned and tested on 20261201-181830+20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.493 ± 0.025 | 0.511 ± 0.026 | 0.586 ± 0.024 | 0.194 ± 0.000 | 0.236 ± 0.010 | 0.966 ± 0.000 | 0.500 ± 0.000 |
| edl, fine-tuned | vacuity | 0.988 ± 0.005 | 0.988 ± 0.005 | 0.947 ± 0.006 | 0.211 ± 0.035 | 0.065 ± 0.009 | 0.902 ± 0.089 | 0.667 ± 0.142 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.966 ± 0.000 | 0.982 ± 0.000 | 0.985 ± 0.000 |
| edl, fine-tuned | vacuity | 0.995 ± 0.000 | 0.998 ± 0.000 | 0.990 ± 0.000 |
