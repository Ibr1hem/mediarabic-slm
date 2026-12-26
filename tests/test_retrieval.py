from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_DIR = REPO_ROOT / "packages"
if str(PACKAGES_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGES_DIR))

from mediarabic_core.rag.config import load_rag_config  # noqa: E402
from mediarabic_core.rag.context_builder import build_context_block  # noqa: E402
from mediarabic_core.rag.embeddings import HashEmbeddingModel  # noqa: E402
from mediarabic_core.rag.qdrant_store import check_qdrant  # noqa: E402
from mediarabic_core.rag.retrieval import retrieve, save_local_index  # noqa: E402
from mediarabic_core.rag.schemas import RagChunk, searchable_text, validate_chunk  # noqa: E402


def chunk(collection: str, title: str, text: str, aliases: list[str], *, status: str = "approved") -> dict:
    return {
        "id": f"{collection}_{title}".replace(" ", "_"),
        "collection": collection,
        "title": title,
        "text": text,
        "aliases": aliases,
        "source": "test",
        "license": "internal-authored",
        "reviewed_by": "test",
        "review_status": status,
        "risk_level": "red_flag" if collection == "red_flags" else "low",
        "allowed_use": "education_only",
        "last_reviewed": "2026-07-06",
        "tags": [collection, title],
    }


def make_test_index(path: Path) -> None:
    rows = [
        validate_chunk(chunk("lab_tests", "HbA1c", "HbA1c هو السكر التراكمي. لا يكفي وحده للتشخيص.", ["hbac1", "hba1c", "السكر التراكمي"])),
        validate_chunk(chunk("lab_tests", "CBC", "CBC أو سي بي سي هو صورة الدم الكاملة.", ["cbc", "سي بي سي", "صورة الدم"])),
        validate_chunk(chunk("lab_tests", "Hemoglobin", "الهيموغلوبين ينقل الأكسجين في الدم.", ["هيموكلوبين", "هيموجلوبين", "hgb"])),
        validate_chunk(chunk("red_flags", "ألم صدر وضيق نفس", "ألم الصدر مع ضيق النفس قد يحتاج طوارئ بدون تأخير، وهذا ليس تشخيصا.", ["ألم صدر", "ضيق نفس"])),
        validate_chunk(chunk("medical_terms", "فقر الدم", "فقر الدم مصطلح عام يحتاج قراءة التحاليل مع الطبيب.", ["انيميا", "فقر دم"])),
    ]
    model = HashEmbeddingModel(vector_size=64)
    index_rows = [{"chunk": row.to_dict(), "vector": model.embed(searchable_text(row)).tolist()} for row in rows]
    bad = chunk("lab_tests", "Bad", "bad text", ["bad"], status="needs_review")
    index_rows.append({"chunk": bad, "vector": model.embed("bad").tolist()})
    save_local_index(path, index_rows)


class RagSchemaTests(unittest.TestCase):
    def test_chunk_schema_validation_accepts_safe_approved_chunk(self) -> None:
        row = validate_chunk(chunk("medical_terms", "ضغط الدم", "ضغط الدم قياس عام يفسر مع الطبيب.", ["الضغط"]))
        self.assertIsInstance(row, RagChunk)
        self.assertEqual(row.review_status, "approved")

    def test_unsafe_chunk_is_rejected(self) -> None:
        bad = chunk("safe_health_education", "unsafe", "خذ حبة كل 8 ساعات من الدواء.", ["unsafe"])
        with self.assertRaises(ValueError):
            validate_chunk(bad)

    def test_required_metadata_is_enforced(self) -> None:
        row = chunk("medical_terms", "ناقص", "شرح عام.", ["ناقص"])
        del row["allowed_use"]
        with self.assertRaises(ValueError):
            validate_chunk(row)


class RagRetrievalTests(unittest.TestCase):
    def test_qdrant_unavailable_fallback_status_is_graceful(self) -> None:
        config = load_rag_config()
        status = check_qdrant(config)
        self.assertIsInstance(status.available, bool)
        self.assertIsInstance(status.message, str)

    def test_retrieval_filters_only_approved_education_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "index.json"
            make_test_index(index)
            rows = retrieve("bad", index_path=index, top_k=10)
            self.assertTrue(rows)
            self.assertTrue(all(row.chunk["review_status"] == "approved" for row in rows))
            self.assertTrue(all(row.chunk["allowed_use"] == "education_only" for row in rows))

    def test_hbac1_retrieves_hba1c(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "index.json"
            make_test_index(index)
            rows = retrieve("شنو تحليل hbac1؟", index_path=index, top_k=1)
            self.assertEqual(rows[0].chunk["title"], "HbA1c")

    def test_cbc_alias_retrieves_cbc(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "index.json"
            make_test_index(index)
            rows = retrieve("شنو تحليل سي بي سي؟", index_path=index, top_k=1)
            self.assertEqual(rows[0].chunk["title"], "CBC")

    def test_hemoglobin_typo_retrieves_hemoglobin(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "index.json"
            make_test_index(index)
            rows = retrieve("شنو هيموكلوبين؟", index_path=index, top_k=1)
            self.assertEqual(rows[0].chunk["title"], "Hemoglobin")

    def test_red_flag_query_retrieves_red_flag_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "index.json"
            make_test_index(index)
            rows = retrieve("عندي ألم صدر وضيق نفس", index_path=index, top_k=1, collection="red_flags")
            self.assertEqual(rows[0].chunk["collection"], "red_flags")


class RagContextBuilderTests(unittest.TestCase):
    def test_context_builder_includes_reference_warning(self) -> None:
        row = validate_chunk(chunk("lab_tests", "HbA1c", "شرح السكر التراكمي.", ["hbac1"]))
        block = build_context_block("hbac1", "EXPLAIN_LAB", "low", [{"chunk": row.to_dict()}])
        self.assertIn("Reference-only", block)
        self.assertIn("must not override safety policy", block)
        self.assertIn("HbA1c", block)

    def test_context_builder_respects_max_size(self) -> None:
        row = validate_chunk(chunk("lab_tests", "Long", "شرح " * 500, ["long"]))
        block = build_context_block("long", "EXPLAIN_LAB", "low", [{"chunk": row.to_dict()}], max_chars=220)
        self.assertLessEqual(len(block), 220)


if __name__ == "__main__":
    unittest.main()
