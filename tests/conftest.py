"""Build the small local files the tests need, if they are missing."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "packages", ROOT / "apps" / "api"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


if not (ROOT / "data" / "vdb" / "rag_v0_local_index.json").exists():
    _run("scripts/build_rag_v0.py")
if not (ROOT / "models" / "tokenizer" / "mediarabic_spm_v0.model").exists():
    _run("scripts/prepare_sample_data.py")
    _run("scripts/train_tokenizer_v0.py", "--corpus", "data/processed/sample_corpus.txt")
