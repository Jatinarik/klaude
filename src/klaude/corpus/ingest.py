"""Build the corpus: fetch every manifest entry, chunk it, store it. One missing page never
aborts the build; it is reported in `IngestReport.skipped`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from klaude.corpus import manifest
from klaude.corpus.chunker import chunk_document
from klaude.corpus.document import Document
from klaude.corpus.sources import (
    CacheMiss,
    Fetcher,
    NotFound,
    clinvar_gene,
    medlineplus_condition,
    medlineplus_gene,
)
from klaude.corpus.store import CorpusStore


@dataclass
class IngestReport:
    documents: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=list)


def ingest(
    store: CorpusStore,
    fetcher: Fetcher,
    conditions: list[str] | None = None,
    genes: list[str] | None = None,
    variants_per_gene: int = manifest.CLINVAR_VARIANTS_PER_GENE,
    max_words: int = 160,
    on_progress: Callable[[str], None] | None = None,
) -> IngestReport:
    conditions = list(manifest.CONDITIONS) if conditions is None else conditions
    genes = manifest.GENES if genes is None else genes

    jobs: list[tuple[str, Callable[[], Document]]] = []
    jobs += [(f"condition {s}", lambda s=s: medlineplus_condition(fetcher, s)) for s in conditions]
    jobs += [(f"gene {g}", lambda g=g: medlineplus_gene(fetcher, g)) for g in genes]
    jobs += [
        (f"clinvar {g}", lambda g=g: clinvar_gene(fetcher, g, variants_per_gene)) for g in genes
    ]

    report = IngestReport()
    for label, build in jobs:
        try:
            doc = build()
        except (NotFound, CacheMiss, httpx.HTTPError, ValueError) as e:
            report.skipped.append(f"{label}: {type(e).__name__}: {e}")
            continue
        chunks = chunk_document(doc, max_words=max_words)
        store.put(doc, chunks)
        report.documents += 1
        report.chunks += len(chunks)
        if on_progress:
            on_progress(f"{label}: {len(chunks)} chunks")
    return report
