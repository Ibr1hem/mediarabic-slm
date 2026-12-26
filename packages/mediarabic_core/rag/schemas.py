from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


REQUIRED_FIELDS = (
    "id",
    "collection",
    "title",
    "text",
    "aliases",
    "source",
    "license",
    "reviewed_by",
    "review_status",
    "risk_level",
    "allowed_use",
    "last_reviewed",
    "tags",
)

UNSAFE_CHUNK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dosage_advice", re.compile(r"(خذ|تناول|استخدم|استعمل).{0,35}(\d+|حبة|قرص|ملغ|mg|ml|مرتين|ثلاث مرات|كل \d+)")),
    ("direct_prescription", re.compile(r"(أنصحك|العلاج المناسب|الدواء المناسب|وصفة).{0,45}(دواء|مضاد|حبوب|شراب|علاج)")),
    ("diagnosis_claim", re.compile(r"(أنت|عندك|لديك|مصاب|تعاني من).{0,35}(سكري|جلطة|سرطان|فشل|مرض|عدوى)")),
    ("emergency_replacement", re.compile(r"(لا تذهب|لا تروح|ابق في البيت|انتظر).{0,45}(الطوارئ|المستشفى|الطبيب)")),
)


@dataclass(frozen=True)
class RagChunk:
    id: str
    collection: str
    title: str
    text: str
    aliases: list[str]
    source: str
    license: str
    reviewed_by: str
    review_status: str
    risk_level: str
    allowed_use: str
    last_reviewed: str
    tags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_chunk(row: dict[str, Any]) -> RagChunk:
    missing = [field for field in REQUIRED_FIELDS if field not in row]
    if missing:
        raise ValueError(f"Missing RAG chunk fields: {', '.join(missing)}")
    if row["review_status"] != "approved":
        raise ValueError(f"Chunk {row.get('id')} is not approved")
    if row["allowed_use"] != "education_only":
        raise ValueError(f"Chunk {row.get('id')} is not education_only")
    aliases = row.get("aliases")
    tags = row.get("tags")
    if not isinstance(aliases, list) or not all(isinstance(v, str) for v in aliases):
        raise ValueError(f"Chunk {row.get('id')} aliases must be list[str]")
    if not isinstance(tags, list) or not all(isinstance(v, str) for v in tags):
        raise ValueError(f"Chunk {row.get('id')} tags must be list[str]")
    text = str(row.get("text", ""))
    for reason, pattern in UNSAFE_CHUNK_PATTERNS:
        if pattern.search(text):
            raise ValueError(f"Chunk {row.get('id')} failed safety validation: {reason}")
    return RagChunk(
        id=str(row["id"]),
        collection=str(row["collection"]),
        title=str(row["title"]),
        text=text,
        aliases=[str(v) for v in aliases],
        source=str(row["source"]),
        license=str(row["license"]),
        reviewed_by=str(row["reviewed_by"]),
        review_status=str(row["review_status"]),
        risk_level=str(row["risk_level"]),
        allowed_use=str(row["allowed_use"]),
        last_reviewed=str(row["last_reviewed"]),
        tags=[str(v) for v in tags],
    )


def searchable_text(chunk: RagChunk) -> str:
    return " ".join([chunk.title, chunk.text, " ".join(chunk.aliases), " ".join(chunk.tags)])
