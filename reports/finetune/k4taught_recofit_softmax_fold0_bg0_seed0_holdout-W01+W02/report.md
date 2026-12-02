Fine-tuned and tested on 20261201-181830+20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.738 ± 0.049 | 0.743 ± 0.051 | 0.360 ± 0.009 | 0.000 ± 0.000 | 0.157 ± 0.011 | 0.707 ± 0.000 | 0.483 ± 0.000 |
| softmax, fine-tuned | msp | 0.991 ± 0.005 | 0.991 ± 0.005 | 0.948 ± 0.023 | 0.216 ± 0.040 | 0.047 ± 0.002 | 0.552 ± 0.074 | 0.494 ± 0.008 |
| mcdropout, fine-tuned | entropy | 0.988 ± 0.005 | 0.988 ± 0.005 | 0.946 ± 0.022 | 0.131 ± 0.071 | 0.040 ± 0.002 | 0.534 ± 0.051 | 0.494 ± 0.016 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.990 ± 0.000 | 0.995 ± 0.000 | 0.990 ± 0.000 |
| softmax, fine-tuned | msp | 0.987 ± 0.002 | 0.993 ± 0.001 | 0.990 ± 0.004 |
| mcdropout, fine-tuned | entropy | 0.985 ± 0.000 | 0.992 ± 0.000 | 0.992 ± 0.002 |
