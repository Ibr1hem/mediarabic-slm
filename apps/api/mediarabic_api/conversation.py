"""local, session-scoped conversation storage.

Design goals (see docs/SAFETY.md for the full privacy explanation):

- Store only VISIBLE turns (the user's message and the final, already-verified
  answer that was actually shown) -- never raw/unverified model output, never
  hidden chain-of-thought (this system never produces any).
- One JSONL file per conversation under ``data/conversations/`` -- append-only,
  same pattern as ``routes/feedback.py``'s ``feedback_log.jsonl``, chosen over
  SQLite because this project already has zero SQLite usage and an established,
  working JSONL-append convention.
- This is session/local-dev conversation memory, NOT a long-term medical
  profile: there is no cross-conversation aggregation, no user identity, and
  no automatic use in training (see ``docs/SAFETY.md``).
- ``conversation_id`` arrives from the client, so it is treated as untrusted
  input: it is validated as a UUID before being used to build a filesystem
  path, closing an obvious path-traversal risk (e.g. ``"../../etc/passwd"``).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


def new_conversation_id() -> str:
    return str(uuid.uuid4())


def is_valid_conversation_id(value: str | None) -> bool:
    """A conversation_id is only ever trusted if it is a well-formed UUID.

    This is what keeps a client-supplied ``conversation_id`` safe to use as
    part of a filesystem path -- anything else (including path-traversal
    attempts) is rejected and a fresh id is minted instead.
    """

    if not value:
        return False
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


@dataclass(frozen=True)
class StoredTurn:
    """One persisted, already-visible turn.

    Assistant-only fields (``target_canonical_term`` etc.) are ``None``/empty
    on user turns and on controlled/unsafe assistant turns (mirroring
    ``routing.Route``'s own convention that concept fields are never
    populated for a controlled route).
    """

    role: str  # "user" | "assistant"
    text: str
    message_id: str
    timestamp: str
    controlled: bool = False
    risk_level: str | None = None
    target_canonical_term: str | None = None
    target_arabic_alias: str | None = None
    target_entity_type: str | None = None
    target_collection: str | None = None
    concept_id: str | None = None
    concept_match_type: str | None = None
    concept_match_confidence: float = 0.0
    expected_terms: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["expected_terms"] = list(self.expected_terms)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StoredTurn":
        known = {f for f in cls.__dataclass_fields__}
        clean = {k: v for k, v in d.items() if k in known}
        if "expected_terms" in clean:
            clean["expected_terms"] = tuple(clean["expected_terms"] or ())
        return cls(**clean)


class ConversationStore:
    """Append-only JSONL conversation storage, one file per conversation."""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)

    def _path(self, conversation_id: str) -> Path:
        if not is_valid_conversation_id(conversation_id):
            raise ValueError(f"invalid conversation_id: {conversation_id!r}")
        return self.base_dir / f"{conversation_id}.jsonl"

    def append_turn(self, conversation_id: str, turn: StoredTurn) -> None:
        path = self._path(conversation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(turn.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")

    def load_recent_turns(self, conversation_id: str, limit: int = 6) -> list[StoredTurn]:
        try:
            path = self._path(conversation_id)
        except ValueError:
            return []
        if not path.exists():
            return []
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        turns: list[StoredTurn] = []
        for line in lines[-limit:]:
            try:
                turns.append(StoredTurn.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                continue
        return turns

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation's local history file. Returns True if it existed."""

        try:
            path = self._path(conversation_id)
        except ValueError:
            return False
        if path.exists():
            path.unlink()
            return True
        return False
