Fine-tuned and tested on 20261201-181830: 3 rounds, each with one set of every known exercise held out for testing and the next one for validation; mean ± sd over the rounds. Unknown movements and shifted placements are never trained on. The background column is measured on the background validation sets.

**Held-out sets of the training session**

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.808 ± 0.011 | 0.795 ± 0.007 | 0.729 ± 0.025 | 0.802 ± 0.000 | 0.805 ± 0.046 | 0.483 ± 0.000 | 0.672 ± 0.000 |
| softmax, fine-tuned | msp | 0.978 ± 0.011 | 0.978 ± 0.011 | 0.931 ± 0.027 | 0.733 ± 0.061 | 0.922 ± 0.050 | 0.500 ± 0.000 | 0.828 ± 0.219 |
| mcdropout, fine-tuned | mi | 0.975 ± 0.013 | 0.975 ± 0.013 | 0.924 ± 0.025 | 0.287 ± 0.065 | 0.812 ± 0.039 | 0.500 ± 0.000 | 0.966 ± 0.024 |

**Another session (20261201-181054), never trained on**

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.985 ± 0.000 | 0.992 ± 0.000 | 0.916 ± 0.000 |
| softmax, fine-tuned | msp | 0.992 ± 0.002 | 0.996 ± 0.001 | 0.964 ± 0.037 |
| mcdropout, fine-tuned | mi | 0.992 ± 0.002 | 0.996 ± 0.001 | 0.956 ± 0.028 |
