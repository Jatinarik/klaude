"""SQLite corpus store: sources, full document text, and chunks.

Plain SQL only (no SQLite-specific features beyond `INSERT OR REPLACE`), so it can move
to Postgres later.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from klaude.corpus.document import Document
from klaude.schemas import Chunk, Source

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    payload   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    source_id TEXT PRIMARY KEY REFERENCES sources(source_id),
    text      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   TEXT PRIMARY KEY,
    source_id  TEXT NOT NULL REFERENCES sources(source_id),
    ord        INTEGER NOT NULL,
    section    TEXT,
    text       TEXT NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_source ON chunks(source_id, ord);
"""


class CorpusStore:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def put(self, doc: Document, chunks: list[Chunk]) -> None:
        """Replace one document and all of its chunks, atomically."""
        for c in chunks:
            if doc.text[c.char_start : c.char_end] != c.text:
                raise ValueError(f"chunk {c.chunk_id} does not match its document span")
        sid = doc.source.source_id
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE source_id = ?", (sid,))
            self.db.execute(
                "INSERT OR REPLACE INTO sources VALUES (?, ?)",
                (sid, doc.source.model_dump_json()),
            )
            self.db.execute("INSERT OR REPLACE INTO documents VALUES (?, ?)", (sid, doc.text))
            self.db.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.chunk_id, sid, i, c.section, c.text, c.char_start, c.char_end)
                    for i, c in enumerate(chunks)
                ],
            )

    def sources(self) -> list[Source]:
        rows = self.db.execute("SELECT payload FROM sources ORDER BY source_id")
        return [Source.model_validate_json(p) for (p,) in rows]

    def source(self, source_id: str) -> Source | None:
        row = self.db.execute(
            "SELECT payload FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone()
        return Source.model_validate_json(row[0]) if row else None

    def document_text(self, source_id: str) -> str | None:
        row = self.db.execute(
            "SELECT text FROM documents WHERE source_id = ?", (source_id,)
        ).fetchone()
        return row[0] if row else None

    def _chunk(self, row: tuple) -> Chunk:
        cid, sid, section, text, start, end = row
        return Chunk(
            chunk_id=cid, source_id=sid, section=section, text=text,
            char_start=start, char_end=end,
        )  # fmt: skip

    def chunks(self) -> list[Chunk]:
        rows = self.db.execute(
            "SELECT chunk_id, source_id, section, text, char_start, char_end "
            "FROM chunks ORDER BY source_id, ord"
        )
        return [self._chunk(r) for r in rows]

    def chunk(self, chunk_id: str) -> Chunk | None:
        row = self.db.execute(
            "SELECT chunk_id, source_id, section, text, char_start, char_end "
            "FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        return self._chunk(row) if row else None

    def stats(self) -> dict[str, int]:
        (n_sources,) = self.db.execute("SELECT COUNT(*) FROM sources").fetchone()
        (n_chunks,) = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()
        return {"sources": n_sources, "chunks": n_chunks}
