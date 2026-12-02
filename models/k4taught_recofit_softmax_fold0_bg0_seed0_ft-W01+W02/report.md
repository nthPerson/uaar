Trained on 20261201-181830+20261201-225415, tested on 20261201-181054.

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.990 | 0.995 | 0.990 |
| softmax, fine-tuned | msp | 0.990 | 0.995 | 0.985 |
| mcdropout, fine-tuned | entropy | 0.985 | 0.992 | 0.990 |
