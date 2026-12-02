Trained on 20261201-225415, tested on 20261201-181830.

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.941 | 0.941 | 0.722 | 0.000 | 0.323 | 0.707 | 0.483 |
| softmax, fine-tuned | msp | 0.254 | 0.152 | 0.660 | 0.422 | 0.201 | 0.000 | 0.086 |
| mcdropout, fine-tuned | entropy | 0.254 | 0.142 | 0.628 | 0.422 | 0.431 | 0.000 | 0.052 |
