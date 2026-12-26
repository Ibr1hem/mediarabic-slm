# Model card

## The model

| | 60M model (main) | 21M model (earlier) |
|---|---|---|
| Parameters | 60,140,160 | about 21.3 million |
| Layers | 8 | 6 |
| Width (`d_model`) | 640 | 512 |
| Vocabulary | 32,000 | 10,922 |

Both are decoder-only Transformers with RoPE, RMSNorm, SwiGLU and tied embeddings.
They were trained from random weights, not from an existing model.

The trained weights are **not in this repository**. The model and training code are.

## Training

The 60M model started from random weights and was trained only on about 10,800
question-and-answer examples. It had no general language training first, which is a
big reason it is weak. Most examples were written by hand or generated from templates.

Training loss fell to 0.0014 while validation loss stayed near 0.077. That gap means
the model memorised much of its small training set.

## Results

These are small internal tests with fixed questions. They are **not clinical
validation**. In both columns the model was given a short opening that names the
concept, so these are not scores for the model on its own.

| Test | 21M model | 60M model |
|---|---:|---:|
| Explains the right concept | 7.1% | 39.3% |
| Understands other names and typos | 32.1% | 46.4% |
| Answer good enough to show | 53.6% | 62.5% |

The 60M model talked about the wrong concept 11 times in this test, against 7 for the
smaller model. The quality check caught all of them and showed a written note instead.

## Limits

- The model is often wrong or vague on its own. The app depends on the written notes
  and the quality check.
- About 350 of the 573 written notes are general placeholders, not real explanations.
- No doctor has reviewed the notes or the answers. In the data, "approved" means
  approved by the project, not by a clinician.
- The safety rules look for known wording, so an unusual phrasing could get past them.
- It covers a limited set of topics: 227 medical concepts.
