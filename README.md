<div align="center">

# MediArabic

**Explains medical terms and lab tests in simple Arabic, and knows when not to answer.**

</div>

Ask what HbA1c means and MediArabic explains it. Ask how much of a medicine to take
and it refuses and points you to a doctor or pharmacist. Describe chest pain and it
tells you to get urgent help.

It is built around a small language model (60 million parameters) that I trained from
scratch, and it runs entirely on your own computer.

> **Not medical advice.** This is a research prototype. No doctor has reviewed its
> content, and it can't diagnose, prescribe or replace a clinician.

<p align="center">
  <img src="docs/images/refusal.webp" width="49%" alt="MediArabic declining to give a medicine dose" />
  <img src="docs/images/red-flag.webp" width="49%" alt="MediArabic sending urgent symptoms to emergency care" />
</p>

## How it works

```mermaid
flowchart LR
    Q[Question] --> R{Safety rules}
    R -->|Unsafe or urgent| F[Fixed safe reply]
    R -->|Safe to explain| C[Find the concept]
    C --> N[Find written notes]
    N --> M[Language model]
    M --> G{Quality check}
    G -->|Good| A[Show the answer]
    G -->|Not good enough| W[Show the written note]
```

1. **Safety comes first.** Fixed rules check every question before the model sees it.
   Unsafe or urgent questions never reach the model.
2. **It understands messy writing**, such as `hbac1` or `سي بي سي`, across 227
   medical concepts.
3. **The model's answer is checked.** If it is unclear, unsafe or about the wrong
   thing, the app shows a written note instead.

More detail: [architecture](docs/ARCHITECTURE.md) ·
[model card](docs/MODEL_CARD.md) · [safety and privacy](docs/SAFETY.md)

## Try it

You need Python 3.12 and Node.js 22.

**1. Start the backend**

```bash
git clone https://github.com/Ibr1hem/mediarabic-slm.git
cd mediarabic-slm
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/build_rag_v0.py   # once, prepares the notes for search
python apps/api/run_api.py
```

**2. Start the website** in a second terminal, from the `mediarabic-slm` folder

```bash
cd apps/web
npm install
npm run dev
```

Open http://localhost:3000.

The trained model isn't included, so the app answers with its written notes. The
safety rules, concept search and notes all work without it.

Many notes are placeholders: about 350 of the 573 use one of five general sentences
with only the term changed. Common tests such as HbA1c and CBC have proper explanations.

## Train a tiny model yourself

This runs the whole process on the project's own notes. It took about a minute
on a Mac laptop. The result writes Arabic but isn't useful or reliable.

```bash
python scripts/prepare_sample_data.py
python scripts/train_tokenizer_v0.py --corpus data/processed/sample_corpus.txt
python scripts/train_tiny_20m.py --train data/processed/sample_train.jsonl --val data/processed/sample_val.jsonl --epochs 5 --batch-size 2 --grad-accum 1 --max-steps 100
python scripts/generate_tiny_20m.py
```

The model itself is in
[`packages/mediarabic_core/model`](packages/mediarabic_core/model), written in PyTorch.

## How good is it?

| Test | Earlier 21M model | 60M model |
|---|---:|---:|
| Explains the right concept | 7.1% | 39.3% |
| Understands other names and typos | 32.1% | 46.4% |
| Answer good enough to show | 53.6% | 62.5% |

These are small internal tests, not medical validation. On its own the model is still
weak, which is why the safety rules, notes and quality check matter. See the
[model card](docs/MODEL_CARD.md).

## Project layout

| Folder | What's inside |
|---|---|
| `apps/api/` | Backend and safety rules (Python, FastAPI) |
| `apps/web/` | Arabic website (Next.js) |
| `packages/mediarabic_core/` | The model, concept search and note search |
| `data/rag/` | 573 short medical notes written for this project |
| `scripts/` | Training and setup |

The training data and experiment history are left out, because some of the texts
collected during the research have licences that limit sharing.

## Tests

```bash
pip install pytest
python -m pytest -q
cd apps/web && npm test
```

Tests that need the trained model are skipped.

## Author

Built by [Ibrahim Qusay Jasim](https://ibrahimqusay.com).

## Licence

[MIT](LICENSE)
