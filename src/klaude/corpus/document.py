"""A parsed source document: plain text plus section/paragraph spans into that text."""

from __future__ import annotations

from pydantic import BaseModel

from klaude.schemas import Source


class Span(BaseModel):
    start: int
    end: int


class Section(BaseModel):
    name: str  # stable slug, used in chunk IDs
    heading: str  # human heading, kept on chunks for retrieval context
    paragraphs: list[Span]


class Document(BaseModel):
    source: Source
    text: str
    sections: list[Section]


class DocumentBuilder:
    """Appends headings and paragraphs while recording exact character spans."""

    def __init__(self, title: str) -> None:
        self._parts: list[str] = []
        self._len = 0
        self.sections: list[Section] = []
        self._append(f"{title}\n\n")

    def _append(self, s: str) -> tuple[int, int]:
        start = self._len
        self._parts.append(s)
        self._len += len(s)
        return start, self._len

    def section(self, name: str, heading: str) -> None:
        self._append(f"## {heading}\n\n")
        self.sections.append(Section(name=name, heading=heading, paragraphs=[]))

    def paragraph(self, text: str) -> None:
        if not self.sections:
            raise ValueError("paragraph() before section()")
        start, end = self._append(text)
        self._append("\n\n")
        self.sections[-1].paragraphs.append(Span(start=start, end=end))

    def build(self, source: Source) -> Document:
        sections = [s for s in self.sections if s.paragraphs]
        return Document(source=source, text="".join(self._parts), sections=sections)
