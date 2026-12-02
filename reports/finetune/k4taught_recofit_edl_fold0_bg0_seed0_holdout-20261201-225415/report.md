Fine-tuned and tested on 20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted |
|---|---|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.186 ± 0.085 | 0.197 ± 0.065 | 0.328 ± 0.041 | 0.000 ± 0.000 | 0.142 ± 0.007 |
| edl, fine-tuned | vacuity | 0.985 ± 0.016 | 0.985 ± 0.016 | 0.949 ± 0.043 | 0.546 ± 0.085 | 0.032 ± 0.012 |

**Another session (20261201-181830), never trained on**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| edl, RecoFit only | vacuity | 0.800 ± 0.000 | 0.798 ± 0.000 | 0.845 ± 0.000 | 0.388 ± 0.000 | 0.337 ± 0.000 | 0.966 ± 0.000 | 0.500 ± 0.000 |
| edl, fine-tuned | vacuity | 0.212 ± 0.024 | 0.118 ± 0.011 | 0.653 ± 0.263 | 0.388 ± 0.278 | 0.410 ± 0.193 | 0.000 ± 0.000 | 0.391 ± 0.184 |
