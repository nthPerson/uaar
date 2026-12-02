Fine-tuned and tested on 20261201-225415: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted |
|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.907 ± 0.021 | 0.909 ± 0.020 | 0.397 ± 0.026 | 0.716 ± 0.000 | 0.776 ± 0.036 |
| softmax, fine-tuned | msp | 0.993 ± 0.006 | 0.993 ± 0.006 | 0.914 ± 0.090 | 0.621 ± 0.258 | 0.929 ± 0.048 |
| mcdropout, fine-tuned | mi | 0.990 ± 0.007 | 0.990 ± 0.007 | 0.968 ± 0.007 | 0.371 ± 0.100 | 0.844 ± 0.023 |

**Another session (20261201-181830), never trained on**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.808 ± 0.000 | 0.795 ± 0.000 | 0.729 ± 0.000 | 0.802 ± 0.000 | 0.788 ± 0.000 | 0.483 ± 0.000 | 0.672 ± 0.000 |
| softmax, fine-tuned | msp | 0.671 ± 0.112 | 0.591 ± 0.106 | 0.880 ± 0.151 | 0.572 ± 0.127 | 0.684 ± 0.325 | 0.402 ± 0.053 | 0.661 ± 0.151 |
| mcdropout, fine-tuned | mi | 0.685 ± 0.092 | 0.613 ± 0.076 | 0.805 ± 0.170 | 0.158 ± 0.039 | 0.503 ± 0.313 | 0.397 ± 0.061 | 0.816 ± 0.144 |
