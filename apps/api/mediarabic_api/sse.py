"""Minimal Server-Sent Events (SSE) formatting.

Kept dependency-free so the service uses only Starlette's StreamingResponse. The
wire format follows the blueprint: ``event: token`` / ``data: {...}`` frames ended
by an ``event: done`` frame.
"""

from __future__ import annotations

import json
from typing import Any


def sse_event(event: str, data: Any) -> str:
    """Serialize one SSE frame.

    ``data`` is JSON-encoded (Arabic kept as UTF-8, not escaped).
    """

    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"
