Trained on 20261201-181830+20261201-225415, tested on 20261201-181054.

| model | score | known accuracy | macro-F1 | known kept |
|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.985 | 0.992 | 0.916 |
| softmax, fine-tuned | msp | 0.995 | 0.998 | 0.961 |
| mcdropout, fine-tuned | mi | 0.995 | 0.998 | 0.911 |
