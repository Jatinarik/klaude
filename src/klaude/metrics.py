"""Per-item metrics: grounding, hallucination, citations, retrieval, numbers, abstention."""

from __future__ import annotations

import math
from collections.abc import Callable

from klaude.claims import ABSTAIN
from klaude.schemas import (
    Chunk,
    Citation,
    CitationCheck,
    Claim,
    ClaimAlignment,
    ItemMetrics,
    RetrievedChunk,
)
from klaude.taxonomy import Verdict


def retrieval_metrics(
    retrieved: list[RetrievedChunk], required: list[str], k: int | None = None
) -> dict[str, float | None]:
    """Binary-relevance retrieval metrics. `required` are the gold chunk ids.

    context_precision: share of the top-k retrieved chunks that are required.
    context_recall: share of required chunks that were retrieved in the top k.
    mrr: 1 / rank of the first required chunk (0 if none).
    ndcg_at_k: DCG of the ranking over the ideal DCG.
    """
    if not required:
        return {"context_precision": None, "context_recall": None, "mrr": None, "ndcg_at_k": None}
    gold = set(required)
    ranked = sorted(retrieved, key=lambda r: r.rank)
    top = ranked[:k] if k else ranked
    rel = [r.chunk_id in gold for r in top]
    precision = sum(rel) / len(top) if top else 0.0
    recall = len(gold & {r.chunk_id for r in top}) / len(gold)
    mrr = next((1 / (i + 1) for i, r in enumerate(rel) if r), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel) if r)
    depth = k or max(len(top), 1)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), depth)))
    return {
        "context_precision": precision,
        "context_recall": recall,
        "mrr": mrr,
        "ndcg_at_k": dcg / idcg if idcg else 0.0,
    }


def _overlaps(claim: Claim, cit: Citation) -> bool:
    return (
        claim.answer_char_start < cit.answer_char_end
        and cit.answer_char_start < claim.answer_char_end
    )


def check_citations(
    citations: list[Citation],
    claims: list[Claim],
    get_chunk: Callable[[str], Chunk | None],
    judge: Callable[[Claim, list[Chunk]], ClaimAlignment],
    retrieved_ids: set[str],
) -> tuple[list[CitationCheck], set[str]]:
    """Check every citation: does the cited chunk exist, and does it support a factual
    claim in the sentence it is attached to?

    Returns the checks and the ids of claims backed by at least one supporting citation.
    """
    checks: list[CitationCheck] = []
    backed: set[str] = set()
    for cit in citations:
        chunk = get_chunk(cit.cited_id)
        if chunk is None:
            checks.append(CitationCheck(
                cited_id=cit.cited_id, exists=False, supports_span=None,
                reason="No such chunk in the corpus (fabricated or malformed id).",
            ))  # fmt: skip
            continue
        span_claims = [c for c in claims if c.kind == "factual" and _overlaps(c, cit)]
        note = "" if cit.cited_id in retrieved_ids else " Not among the retrieved chunks."
        if not span_claims:
            checks.append(CitationCheck(
                cited_id=cit.cited_id, exists=True, supports_span=False,
                reason=f"Attached to no factual claim.{note}",
            ))  # fmt: skip
            continue
        supported = [c for c in span_claims if judge(c, [chunk]).verdict is Verdict.SUPPORTED]
        backed |= {c.claim_id for c in supported}
        if supported:
            reason = f"Supports {', '.join(c.claim_id for c in supported)}.{note}"
        else:
            reason = f"Does not support {', '.join(c.claim_id for c in span_claims)}.{note}"
        checks.append(CitationCheck(
            cited_id=cit.cited_id, exists=True, supports_span=bool(supported), reason=reason,
        ))  # fmt: skip
    return checks, backed


def item_metrics(
    answer: str,
    claims: list[Claim],
    alignments: list[ClaimAlignment],
    checks: list[CitationCheck],
    backed_claims: set[str],
    retrieval: dict[str, float | None],
    numeric_accuracy: float | None,
    should_abstain: bool,
) -> ItemMetrics:
    factual = {c.claim_id for c in claims if c.kind == "factual"}
    verdicts = [a.verdict for a in alignments if a.claim_id in factual]
    n = len(verdicts)

    def share(v: Verdict) -> float | None:
        return verdicts.count(v) / n if n else None

    abstained = any(c.kind == "abstention" for c in claims) or bool(ABSTAIN.search(answer))
    return ItemMetrics(
        faithfulness=share(Verdict.SUPPORTED),
        hallucination_contradicted=share(Verdict.CONTRADICTED),
        hallucination_unsupported=share(Verdict.UNSUPPORTED),
        citation_precision=(
            sum(bool(c.supports_span) for c in checks) / len(checks) if checks else None
        ),
        citation_recall=len(backed_claims & factual) / n if n else None,
        citation_validity=sum(c.exists for c in checks) / len(checks) if checks else None,
        numeric_accuracy=numeric_accuracy,
        abstained=abstained,
        abstention_correct=abstained == should_abstain,
        **retrieval,
    )
