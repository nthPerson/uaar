Fine-tuned and tested on 20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted |
|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.537 ± 0.111 | 0.510 ± 0.141 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| softmax, fine-tuned | msp | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.929 ± 0.060 | 0.618 ± 0.093 | 0.080 ± 0.034 |
| mcdropout, fine-tuned | entropy | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.919 ± 0.065 | 0.526 ± 0.097 | 0.089 ± 0.026 |

**Another session (20261201-181830), never trained on**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.941 ± 0.000 | 0.941 ± 0.000 | 0.722 ± 0.000 | 0.000 ± 0.000 | 0.323 ± 0.000 | 0.707 ± 0.000 | 0.483 ± 0.000 |
| softmax, fine-tuned | msp | 0.262 ± 0.005 | 0.169 ± 0.016 | 0.690 ± 0.118 | 0.658 ± 0.033 | 0.479 ± 0.219 | 0.040 ± 0.057 | 0.230 ± 0.094 |
| mcdropout, fine-tuned | entropy | 0.260 ± 0.005 | 0.164 ± 0.017 | 0.751 ± 0.142 | 0.739 ± 0.089 | 0.877 ± 0.084 | 0.040 ± 0.057 | 0.374 ± 0.022 |
