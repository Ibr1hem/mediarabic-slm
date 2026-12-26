"""Sampling / text generation for the tiny MediArabic model.

This is a plain autoregressive loop (no KV cache) which is fine for the short
prompts used in this pipeline proof. It does NOT guarantee medical correctness;
it only verifies that generation runs end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from ..postprocess import CONTROL_TOKEN_RE, postprocess_generated_text
from .transformer import TinyDecoderLM


@dataclass
class GenerationResult:
    prompt: str
    prompt_ids: list[int]
    generated_ids: list[int]
    generated_text: str
    full_text: str
    raw_generated_text: str = ""


def build_prompt_ids(prompt: str, tokenizer: Any, scaffold: bool = True) -> list[int]:
    """Encode a prompt, optionally wrapping it in a <USER>/<ASSISTANT> scaffold.

    The model is trained on ``... <USER> {text} <ASSISTANT> {answer} <EOS>``, so
    the scaffold nudges generation toward assistant-style continuation.
    """

    text = f"<USER>\n{prompt}\n<ASSISTANT>\n" if scaffold else prompt
    return [int(i) for i in tokenizer.EncodeAsIds(text)]


def _filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Apply top-k then top-p (nucleus) filtering to a (vocab,) logit vector."""

    logits = logits.clone()
    if top_k and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, top_k).values[..., -1, None]
        logits[logits < kth_value] = float("-inf")

    if top_p and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return logits


def _control_token_ids(tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    for piece in (
        "<USER>",
        "<TASK>",
        "<STYLE>",
        "<RISK>",
        "<CONTEXT>",
        "<SYS>",
        "<PAD>",
        "<ASSISTANT>",
    ):
        try:
            piece_id = int(tokenizer.PieceToId(piece))
        except Exception:
            continue
        if piece_id >= 0:
            ids.add(piece_id)
    return ids


def _apply_repetition_penalty(logits: torch.Tensor, token_ids: list[int], penalty: float) -> torch.Tensor:
    if not penalty or penalty <= 1.0:
        return logits
    for token_id in set(token_ids):
        if logits[token_id] < 0:
            logits[token_id] *= penalty
        else:
            logits[token_id] /= penalty
    return logits


def _blocked_ngram_tokens(token_ids: list[int], ngram_size: int) -> set[int]:
    if not ngram_size or ngram_size <= 0 or len(token_ids) < ngram_size - 1:
        return set()
    prefix = tuple(token_ids[-(ngram_size - 1):]) if ngram_size > 1 else tuple()
    blocked: set[int] = set()
    for idx in range(0, len(token_ids) - ngram_size + 1):
        ngram = token_ids[idx : idx + ngram_size]
        if ngram_size == 1 or tuple(ngram[:-1]) == prefix:
            blocked.add(int(ngram[-1]))
    return blocked


@torch.no_grad()
def generate(
    model: TinyDecoderLM,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    no_repeat_ngram_size: int = 0,
    device: str | torch.device = "cpu",
    scaffold: bool = True,
    eos_id: int | None = None,
    seed: int | None = None,
) -> GenerationResult:
    """Autoregressively sample a continuation for ``prompt``."""

    model.eval()
    device = torch.device(device)
    model.to(device)

    if eos_id is None:
        eos_id = int(tokenizer.PieceToId("<EOS>"))
    if seed is not None:
        torch.manual_seed(seed)

    prompt_ids = build_prompt_ids(prompt, tokenizer, scaffold=scaffold)
    stop_ids = _control_token_ids(tokenizer)
    generated: list[int] = []
    ids = list(prompt_ids)
    max_seq_len = model.config.max_seq_len

    for _ in range(max_new_tokens):
        context = ids[-max_seq_len:]
        input_tensor = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(input_tensor)["logits"][0, -1, :].float()
        logits = _apply_repetition_penalty(logits, generated, repetition_penalty)
        blocked = _blocked_ngram_tokens(generated, no_repeat_ngram_size)
        if blocked:
            logits[list(blocked)] = float("-inf")

        if temperature and temperature > 0:
            logits = logits / temperature
            logits = _filter_logits(logits, top_k, top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        else:  # greedy
            next_id = int(torch.argmax(logits).item())

        if next_id == eos_id:
            break
        if generated and next_id in stop_ids:
            break
        generated.append(next_id)
        ids.append(next_id)

    raw_generated_text = tokenizer.DecodeIds(generated)
    generated_text = postprocess_generated_text(raw_generated_text)
    full_text = tokenizer.DecodeIds(ids)
    return GenerationResult(
        prompt=prompt,
        prompt_ids=prompt_ids,
        generated_ids=generated,
        generated_text=generated_text,
        full_text=full_text,
        raw_generated_text=raw_generated_text,
    )


@dataclass
class StreamChunk:
    """One streaming step: the incremental text delta plus running state."""

    delta: str
    token_id: int
    text: str  # cumulative cleaned text so far


@torch.no_grad()
def stream_generate(
    model: TinyDecoderLM,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    no_repeat_ngram_size: int = 0,
    device: str | torch.device = "cpu",
    scaffold: bool = True,
    eos_id: int | None = None,
    seed: int | None = None,
) -> Iterator[StreamChunk]:
    """Autoregressively sample a continuation, yielding one ``StreamChunk`` per token.

    This is the streaming twin of :func:`generate`. It reuses the exact same
    sampling logic but ``yield``s incremental decoded text so a backend can push
    SSE token events. There is no KV cache, so keep ``max_new_tokens`` modest.

    SentencePiece pieces do not map one-to-one to characters (byte fallback,
    Arabic joining), so the delta is computed by decoding the growing id list and
    diffing against the previously emitted text. Any control-token substring that
    leaks into a delta is stripped defensively before it is yielded.
    """

    model.eval()
    device = torch.device(device)
    model.to(device)

    if eos_id is None:
        eos_id = int(tokenizer.PieceToId("<EOS>"))
    if seed is not None:
        torch.manual_seed(seed)

    prompt_ids = build_prompt_ids(prompt, tokenizer, scaffold=scaffold)
    stop_ids = _control_token_ids(tokenizer)
    generated: list[int] = []
    ids = list(prompt_ids)
    max_seq_len = model.config.max_seq_len
    prev_emitted = ""

    for _ in range(max_new_tokens):
        context = ids[-max_seq_len:]
        input_tensor = torch.tensor([context], dtype=torch.long, device=device)
        logits = model(input_tensor)["logits"][0, -1, :].float()
        logits = _apply_repetition_penalty(logits, generated, repetition_penalty)
        blocked = _blocked_ngram_tokens(generated, no_repeat_ngram_size)
        if blocked:
            logits[list(blocked)] = float("-inf")

        if temperature and temperature > 0:
            logits = logits / temperature
            logits = _filter_logits(logits, top_k, top_p)
            probs = F.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        else:  # greedy
            next_id = int(torch.argmax(logits).item())

        if next_id == eos_id:
            break
        if generated and next_id in stop_ids:
            break

        generated.append(next_id)
        ids.append(next_id)

        # Strip control tokens on the CUMULATIVE decoded text (so a hidden token
        # split across two token deltas, e.g. "<E" + "OS>", is still caught), then
        # hold back an incomplete trailing byte-fallback char or a half-open tag so
        # neither is ever emitted mid-stream.
        cleaned = CONTROL_TOKEN_RE.sub("", tokenizer.DecodeIds(generated))
        stable = cleaned[:-1] if cleaned.endswith("�") else cleaned
        dangling = stable.rfind("<")
        if dangling > stable.rfind(">"):
            stable = stable[:dangling]

        if stable.startswith(prev_emitted) and len(stable) > len(prev_emitted):
            delta = stable[len(prev_emitted):]
            prev_emitted = stable
            yield StreamChunk(delta=delta, token_id=next_id, text=stable)
