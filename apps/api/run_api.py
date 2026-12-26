"""Launcher for the MediArabic backend API.

Mirrors the repo's script convention: it inserts ``packages/`` and ``apps/api`` on
``sys.path`` (the project is not pip-installed), then runs uvicorn.

Usage:
    python apps/api/run_api.py            # serve on 127.0.0.1:8000
    MEDIARABIC_DEVICE=cuda python apps/api/run_api.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
API_DIR = Path(__file__).resolve().parent
for extra in (REPO_ROOT / "packages", API_DIR):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import uvicorn  # noqa: E402

from mediarabic_api.app import create_app  # noqa: E402

app = create_app()


def main() -> None:
    host = os.environ.get("MEDIARABIC_HOST", "127.0.0.1")
    port = int(os.environ.get("MEDIARABIC_PORT", "8000"))
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
