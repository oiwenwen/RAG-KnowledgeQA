"""Local comparisons of extracted document text and saved citation sentences."""
from difflib import SequenceMatcher
import re
from pathlib import Path

from rag_system.documents import document_pages


def sentences(content: str) -> list[str]:
    return [s.strip() for s in re.findall(r"[^。！？；\n]+[。！？；]?", content) if s.strip()]


def document_sentences(path: Path) -> list[str]:
    # Extract before splitting into overlapping retrieval chunks.
    parts = [sentence for text, _ in document_pages(path) for sentence in sentences(text)]
    if not parts:
        raise ValueError("文档中没有可对比的文本，扫描版 PDF 请先进行 OCR。")
    return parts


def compare_documents(previous: Path, candidate: Path) -> dict:
    old = document_sentences(previous)
    new = document_sentences(candidate)
    removed = added = 0
    examples = []
    for op, i, end_i, j, end_j in SequenceMatcher(None, old, new).get_opcodes():
        if op == "equal":
            continue
        removed += end_i - i
        added += end_j - j
        if len(examples) < 20:
            examples.append(("\n".join(old[i:end_i])[:800], "\n".join(new[j:end_j])[:800]))
    return {"removed": removed, "added": added, "examples": examples}


NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def number_pattern(text: str) -> list[str]:
    return ["".join(part.split()) for part in NUMBER.split(text)]


def number_changes(original: str, current: str) -> list[tuple[str, str]]:
    if number_pattern(original) != number_pattern(current):
        return []
    return [(old, new) for old, new in zip(NUMBER.findall(original), NUMBER.findall(current))
            if old != new]


def locate_sentence(original: str, chunks: list[dict]) -> tuple[str, int | None] | None:
    """Only align unique sentences with identical wording around the numbers."""
    pattern = number_pattern(original)
    if not any(pattern):
        return None
    matches = {}
    for chunk in chunks:
        for sentence in sentences(chunk["content"]):
            if number_pattern(sentence) == pattern:
                matches.setdefault(sentence, chunk["page_number"])
                if len(matches) > 1:
                    return None
    return next(iter(matches.items()), None)
