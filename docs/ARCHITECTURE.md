# Architecture

MediArabic has a Python backend that makes every decision and a small website that
shows the result. The website never makes a safety decision.

## What happens to a question

1. **Understand it.** Spelling is cleaned up, and typos, Arabic names and
   abbreviations are matched to known terms.
   ([`understanding`](../packages/mediarabic_core/understanding))
2. **Apply the safety rules.** Questions about self-harm, urgent symptoms, doses,
   prescriptions or a diagnosis get a fixed reply and stop here. The model is never
   called for them. ([`routing.py`](../apps/api/mediarabic_api/routing.py))
3. **Find the concept.** The question is matched to one of 227 medical concepts. If two
   fit equally well, the app doesn't guess.
   ([`concept_resolution.py`](../packages/mediarabic_core/concept_resolution.py))
4. **Find written notes.** The closest notes on that concept are looked up. Weak
   matches are dropped. ([`rag/`](../packages/mediarabic_core/rag))
5. **Generate an answer.** The model gets the question, the notes and a short opening
   that names the concept, then continues from there.
   ([`model/`](../packages/mediarabic_core/model))
6. **Check it.** The full answer is checked for repetition, broken text, the wrong
   concept and unsafe advice before anyone sees it.
   ([`quality.py`](../apps/api/mediarabic_api/quality.py))
7. **Show it, or show a note.** If the check fails, or no model is installed, the app
   shows a written note instead.
   ([`fallback.py`](../apps/api/mediarabic_api/fallback.py))

The page also shows where each answer came from, in a small technical panel.

## The model

A decoder-only Transformer written in PyTorch: rotary positions, RMSNorm, SwiGLU and
shared input and output embeddings. The tokenizer is SentencePiece BPE, with special
tokens for the task, style and risk level.

## Search

Notes are searched with a small local index, so no extra service is needed. If a
[Qdrant](https://qdrant.tech) server is running on port 6333, the app can use it.

## Settings

All optional, set as environment variables:

| Name | What it does |
|---|---|
| `MEDIARABIC_CHECKPOINT` | Path to trained weights |
| `MEDIARABIC_LOAD_MODEL` | Set to `0` to skip loading a model |
| `MEDIARABIC_DEVICE` | `cpu` or `cuda` |
| `MEDIARABIC_PORT` | Backend port, 8000 by default |
| `NEXT_PUBLIC_API_BASE_URL` | Backend address used by the website |
