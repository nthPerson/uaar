Fine-tuned and tested on 20261201-181830: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.941 ± 0.018 | 0.941 ± 0.018 | 0.722 ± 0.016 | 0.000 ± 0.000 | 0.316 ± 0.019 | 0.707 ± 0.000 | 0.483 ± 0.000 |
| softmax, fine-tuned | msp | 0.988 ± 0.004 | 0.988 ± 0.004 | 0.941 ± 0.037 | 0.000 ± 0.000 | 0.012 ± 0.007 | 0.494 ± 0.008 | 0.052 ± 0.042 |
| mcdropout, fine-tuned | entropy | 0.985 ± 0.006 | 0.985 ± 0.006 | 0.948 ± 0.037 | 0.000 ± 0.000 | 0.009 ± 0.003 | 0.500 ± 0.014 | 0.057 ± 0.049 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.990 ± 0.000 | 0.995 ± 0.000 | 0.990 ± 0.000 |
| softmax, fine-tuned | msp | 0.990 ± 0.000 | 0.995 ± 0.000 | 0.924 ± 0.050 |
| mcdropout, fine-tuned | entropy | 0.985 ± 0.000 | 0.992 ± 0.000 | 0.943 ± 0.018 |
