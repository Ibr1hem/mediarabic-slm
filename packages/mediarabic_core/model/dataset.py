"""Causal-LM dataset for the tiny MediArabic model.

Each unified example is rendered with the existing ``format_training_example``
helper (hidden task/style/risk control tokens + user/assistant turns), tokenized
with the trained SentencePiece tokenizer, terminated with ``<EOS>``, then the
whole corpus is packed into fixed-length next-token-prediction blocks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from ..tokenizer import encode_sft_training_example, format_training_example

IGNORE_INDEX = -100


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
    return rows


def get_special_ids(tokenizer: Any) -> tuple[int, int]:
    """Return (eos_id, pad_id) from the SentencePiece tokenizer."""

    eos_id = tokenizer.PieceToId("<EOS>")
    pad_id = tokenizer.PieceToId("<PAD>")
    return int(eos_id), int(pad_id)


def encode_example(row: dict[str, Any], tokenizer: Any, eos_id: int) -> list[int]:
    """Format one row, tokenize it, and guarantee an <EOS> terminator."""

    text = format_training_example(row)
    ids = [int(i) for i in tokenizer.EncodeAsIds(text)]
    if not ids or ids[-1] != eos_id:
        ids.append(eos_id)
    return ids


def build_token_stream(rows: list[dict[str, Any]], tokenizer: Any, eos_id: int) -> list[int]:
    stream: list[int] = []
    for row in rows:
        stream.extend(encode_example(row, tokenizer, eos_id))
    return stream


def blocks_from_stream(
    stream: list[int], seq_len: int, pad_id: int
) -> list[tuple[list[int], list[int]]]:
    """Pack a token stream into fixed-length (input_ids, labels) blocks.

    Labels are the next-token targets. Trailing padding positions get label
    ``IGNORE_INDEX`` so they are excluded from the loss.
    """

    blocks: list[tuple[list[int], list[int]]] = []
    total = len(stream)
    start = 0
    while start < total - 1:
        chunk = stream[start : start + seq_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        if len(x) < seq_len:
            pad_n = seq_len - len(x)
            x = x + [pad_id] * pad_n
            y = y + [IGNORE_INDEX] * pad_n
        blocks.append((x, y))
        start += seq_len

    if not blocks:
        # Corpus shorter than a single block: emit one padded block.
        x = (stream[:seq_len] + [pad_id] * seq_len)[:seq_len]
        y_src = stream[1 : seq_len + 1]
        y = (y_src + [IGNORE_INDEX] * seq_len)[:seq_len]
        blocks.append((x, y))
    return blocks


class TokenizedBlocksDataset(Dataset):
    """Fixed-length causal-LM blocks as tensors."""

    def __init__(self, blocks: list[tuple[list[int], list[int]]]) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        x, y = self.blocks[index]
        return {
            "input_ids": torch.tensor(x, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
        }


class SFTExamplesDataset(Dataset):
    """One SFT example per item with assistant-only loss masking."""

    def __init__(self, items: list[tuple[list[int], list[int]]], stats: dict[str, float]) -> None:
        self.items = items
        self.stats = stats

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        x, y = self.items[index]
        return {
            "input_ids": torch.tensor(x, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
        }


def build_dataset(
    jsonl_path: str | Path,
    tokenizer: Any,
    seq_len: int,
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> TokenizedBlocksDataset:
    """Build a packed causal-LM dataset from a unified JSONL file."""

    if eos_id is None or pad_id is None:
        resolved_eos, resolved_pad = get_special_ids(tokenizer)
        eos_id = resolved_eos if eos_id is None else eos_id
        pad_id = resolved_pad if pad_id is None else pad_id

    rows = read_jsonl(jsonl_path)
    stream = build_token_stream(rows, tokenizer, eos_id)
    blocks = blocks_from_stream(stream, seq_len, pad_id)
    return TokenizedBlocksDataset(blocks)


def _fit_sft_to_seq_len(
    prompt_ids: list[int],
    assistant_ids: list[int],
    seq_len: int,
) -> tuple[list[int], list[int], int]:
    """Fit prompt + assistant ids into seq_len+1 full ids, preserving answer."""

    max_full = seq_len + 1
    if len(prompt_ids) + len(assistant_ids) <= max_full:
        return prompt_ids, assistant_ids, 0

    truncated = 0
    max_prompt = max_full - len(assistant_ids)
    if max_prompt >= 1:
        truncated = len(prompt_ids) - max_prompt
        return prompt_ids[-max_prompt:], assistant_ids, max(truncated, 0)

    # Very long answer: keep at least one prompt token and the tail of the answer
    # so labels still train the assistant section.
    keep_answer = max_full - 1
    truncated = len(prompt_ids) - 1 + max(len(assistant_ids) - keep_answer, 0)
    return prompt_ids[-1:], assistant_ids[-keep_answer:], max(truncated, 0)


def build_sft_dataset(
    jsonl_path: str | Path,
    tokenizer: Any,
    seq_len: int,
    eos_id: int | None = None,
    pad_id: int | None = None,
) -> SFTExamplesDataset:
    """Build an SFT dataset with prompt/control labels masked to IGNORE_INDEX."""

    if eos_id is None or pad_id is None:
        resolved_eos, resolved_pad = get_special_ids(tokenizer)
        eos_id = resolved_eos if eos_id is None else eos_id
        pad_id = resolved_pad if pad_id is None else pad_id

    rows = read_jsonl(jsonl_path)
    items: list[tuple[list[int], list[int]]] = []
    prompt_counts: list[int] = []
    assistant_counts: list[int] = []
    ignored = 0
    total_labels = 0
    truncated_tokens = 0

    for row in rows:
        encoded = encode_sft_training_example(row, tokenizer, eos_id=eos_id)
        prompt_ids = [int(i) for i in tokenizer.EncodeAsIds(encoded["prompt_text"])]
        assistant_ids = [int(i) for i in tokenizer.EncodeAsIds(encoded["assistant_text"])] + [int(eos_id)]
        prompt_ids, assistant_ids, truncated = _fit_sft_to_seq_len(prompt_ids, assistant_ids, seq_len)
        truncated_tokens += truncated

        full_ids = prompt_ids + assistant_ids
        x = full_ids[:-1]
        y = full_ids[1:]
        prompt_token_count = len(prompt_ids)
        for idx in range(len(y)):
            if idx + 1 < prompt_token_count:
                y[idx] = IGNORE_INDEX

        if len(x) < seq_len:
            pad_n = seq_len - len(x)
            x.extend([int(pad_id)] * pad_n)
            y.extend([IGNORE_INDEX] * pad_n)

        ignored += sum(1 for label in y if label == IGNORE_INDEX)
        total_labels += len(y)
        prompt_counts.append(prompt_token_count)
        assistant_counts.append(len(assistant_ids))
        items.append((x[:seq_len], y[:seq_len]))

    if not items:
        items.append(([int(pad_id)] * seq_len, [IGNORE_INDEX] * seq_len))
        total_labels = seq_len
        ignored = seq_len

    stats = {
        "assistant_only_loss": True,
        "num_examples": float(len(rows)),
        "num_items": float(len(items)),
        "average_prompt_tokens": sum(prompt_counts) / max(len(prompt_counts), 1),
        "average_assistant_tokens": sum(assistant_counts) / max(len(assistant_counts), 1),
        "percent_labels_ignored": 100.0 * ignored / max(total_labels, 1),
        "unmasked_label_count": float(total_labels - ignored),
        "truncated_tokens": float(truncated_tokens),
    }
    return SFTExamplesDataset(items, stats)
