Fine-tuned and tested on 20261201-181830+20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.857 ± 0.006 | 0.858 ± 0.006 | 0.563 ± 0.007 | 0.759 ± 0.000 | 0.790 ± 0.041 | 0.483 ± 0.000 | 0.672 ± 0.000 |
| softmax, fine-tuned | msp | 0.982 ± 0.011 | 0.982 ± 0.011 | 0.950 ± 0.019 | 0.605 ± 0.190 | 0.626 ± 0.246 | 0.500 ± 0.000 | 0.661 ± 0.228 |
| mcdropout, fine-tuned | mi | 0.982 ± 0.011 | 0.982 ± 0.011 | 0.941 ± 0.011 | 0.313 ± 0.098 | 0.756 ± 0.093 | 0.500 ± 0.000 | 0.931 ± 0.051 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.985 ± 0.000 | 0.992 ± 0.000 | 0.916 ± 0.000 |
| softmax, fine-tuned | msp | 0.995 ± 0.004 | 0.998 ± 0.002 | 0.941 ± 0.038 |
| mcdropout, fine-tuned | mi | 0.995 ± 0.004 | 0.998 ± 0.002 | 0.923 ± 0.023 |
