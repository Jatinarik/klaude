"""Pluggable boundaries: the RAG system being evaluated, and the judges that score it."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from klaude.schemas import (
    Chunk,
    Claim,
    ClaimAlignment,
    EvalItem,
    RAGResponse,
    RetrievedChunk,
)


@runtime_checkable
class Retriever(Protocol):
    """Ranks corpus chunks for a query. Must be deterministic for a fixed corpus."""

    name: str

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]: ...


@runtime_checkable
class RAGSystemUnderTest(Protocol):
    """Adapter for any RAG pipeline (LangChain, LlamaIndex, custom).

    Implementations must return the chunks they retrieved (with ranks) and any citations
    they emitted, so retrieval and citation metrics can be computed.
    """

    name: str
    version: str

    def answer(self, item: EvalItem) -> RAGResponse: ...


@runtime_checkable
class ClaimExtractor(Protocol):
    def extract(self, answer: str) -> list[Claim]: ...


@runtime_checkable
class Judge(Protocol):
    """Aligns one claim against candidate evidence. Must be deterministic (temperature 0)
    and record its name and prompt version in each ClaimAlignment.judges entry."""

    name: str
    prompt_version: str | None

    def align(self, claim: Claim, evidence: list[Chunk]) -> ClaimAlignment: ...
