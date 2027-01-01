"""Section-aware chunking. Chunks never cross a section boundary, and every chunk's text is
exactly `document.text[char_start:char_end]`, so citations can be checked by offset."""

from __future__ import annotations

import re

from klaude.corpus.document import Document, Span
from klaude.schemas import Chunk

# Sentence end: . ! or ? followed by whitespace and an uppercase letter, digit or bracket.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_WORD = re.compile(r"\S+")


def _words(text: str) -> int:
    return len(_WORD.findall(text))


def _sentences(text: str, span: Span) -> list[Span]:
    piece = text[span.start : span.end]
    out, pos = [], 0
    for m in _SENTENCE_END.finditer(piece):
        out.append(Span(start=span.start + pos, end=span.start + m.start()))
        pos = m.end()
    out.append(Span(start=span.start + pos, end=span.end))
    return out


def chunk_document(doc: Document, max_words: int = 160, min_words: int = 40) -> list[Chunk]:
    """Pack whole paragraphs (or, for long paragraphs, whole sentences) up to `max_words`.

    A trailing chunk under `min_words` is merged into the previous chunk of the same
    section, so sections do not end in fragments.
    """
    chunks: list[Chunk] = []
    for section in doc.sections:
        units: list[Span] = []
        for para in section.paragraphs:
            if _words(doc.text[para.start : para.end]) > max_words:
                units.extend(_sentences(doc.text, para))
            else:
                units.append(para)

        groups: list[list[Span]] = []
        count = 0
        for unit in units:
            n = _words(doc.text[unit.start : unit.end])
            if groups and count + n <= max_words:
                groups[-1].append(unit)
                count += n
            else:
                groups.append([unit])
                count = n
        if len(groups) > 1:
            last = groups[-1]
            if _words(doc.text[last[0].start : last[-1].end]) < min_words:
                groups[-2].extend(groups.pop())

        for i, group in enumerate(groups):
            start, end = group[0].start, group[-1].end
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.source.source_id}#{section.name}-{i:02d}",
                    source_id=doc.source.source_id,
                    text=doc.text[start:end],
                    section=section.heading,
                    char_start=start,
                    char_end=end,
                )
            )
    return chunks
