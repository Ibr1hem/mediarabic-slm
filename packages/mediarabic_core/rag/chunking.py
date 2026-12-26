from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schemas import RagChunk, validate_chunk


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_rag_chunks(rag_dir: str | Path) -> tuple[list[RagChunk], list[str]]:
    chunks: list[RagChunk] = []
    failures: list[str] = []
    for path in sorted(Path(rag_dir).glob("*.jsonl")):
        if path.name == "rag_config_v0.yaml":
            continue
        for idx, row in enumerate(read_jsonl(path)):
            try:
                chunks.append(validate_chunk(row))
            except ValueError as exc:
                failures.append(f"{path.name}:{idx}: {exc}")
    return chunks, failures
