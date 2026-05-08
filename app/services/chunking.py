import re
from dataclasses import dataclass

from app.services.extraction import TextSection


@dataclass(frozen=True)
class TextChunk:
    text: str
    page_number: int | None
    token_count: int


def chunk_sections(sections: list[TextSection], chunk_words: int, overlap_words: int) -> list[TextChunk]:
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    chunks: list[TextChunk] = []
    for section in sections:
        words = list(re.finditer(r"\S+", section.text))
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            text = section.text[words[start].start() : words[end - 1].end()].strip()
            if text:
                chunks.append(
                    TextChunk(
                        text=text,
                        page_number=section.page_number,
                        token_count=max(1, int(len(words[start:end]) * 1.3)),
                    )
                )
            if end == len(words):
                break
            start = max(0, end - overlap_words)
    return chunks
