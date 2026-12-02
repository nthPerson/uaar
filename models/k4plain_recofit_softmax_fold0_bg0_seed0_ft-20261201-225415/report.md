Trained on 20261201-225415, tested on 20261201-181830.

| model | score | known accuracy | macro-F1 | known kept | unknown movements accepted | rest and taught movements accepted | shifted-kit accuracy | shifted-kit kept |
|---|---|---|---|---|---|---|---|---|
| softmax, RecoFit only | msp | 0.808 | 0.795 | 0.729 | 0.802 | 0.788 | 0.483 | 0.672 |
| softmax, fine-tuned | msp | 0.749 | 0.665 | 0.998 | 0.716 | 0.948 | 0.448 | 0.862 |
| mcdropout, fine-tuned | mi | 0.749 | 0.665 | 0.975 | 0.198 | 0.774 | 0.431 | 0.948 |
