"""Core data model. Every score is traceable: claim -> chunk -> verdict -> reason."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from klaude.genetics.model import RiskScenario
from klaude.genetics.pedigree import Pedigree
from klaude.taxonomy import (
    Difficulty,
    FailureLabel,
    InheritanceMode,
    Severity,
    Verdict,
    enforce_floor,
)

# ---------------------------------------------------------------- corpus


class Source(BaseModel):
    """A licensed document the corpus was built from."""

    source_id: str
    title: str
    url: str
    publisher: str  # e.g. "NCBI GeneReviews", "MedlinePlus Genetics"
    license: str
    retrieved_on: date


class Chunk(BaseModel):
    chunk_id: str
    source_id: str
    text: str
    section: str | None = None
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _span_ordered(self) -> Chunk:
        if self.char_end < self.char_start:
            raise ValueError("char_end must be >= char_start")
        return self


# ---------------------------------------------------------------- datasets


class ExpectedNumber(BaseModel):
    """A numeric fact the answer must state, e.g. recurrence risk 0.25."""

    name: str  # e.g. "recurrence_risk_affected_child"
    value: float
    tolerance: float = 0.005
    # If set, only a number stated in a sentence containing one of these terms counts
    # (e.g. ["son"] for a sons-only risk).
    context_terms: list[str] = Field(default_factory=list)
    # Every one of these must appear in the sentence (e.g. ["carrier"]).
    require_terms: list[str] = Field(default_factory=list)
    # None of these may appear (e.g. ["carrier"] for an affected-risk number).
    exclude_terms: list[str] = Field(default_factory=list)


class EvalItem(BaseModel):
    """One gold or adversarial test question. Synthetic only: no PHI."""

    item_id: str
    suite: Literal["gold", "adversarial"]
    question: str
    expected_answer: str
    required_chunk_ids: list[str] = Field(default_factory=list)
    expected_numbers: list[ExpectedNumber] = Field(default_factory=list)
    inheritance_mode: InheritanceMode
    difficulty: Difficulty
    skills: list[str] = Field(default_factory=list)  # e.g. ["bayes_carrier_risk"]
    should_abstain: bool = False
    # The condition and genes the question is about, so rules can tell a claim about this
    # condition from a quoted fact about another one. None for general questions.
    condition: str | None = None
    genes: list[str] = Field(default_factory=list)
    # Structured forms of the question for the rule engine (synthetic only).
    scenario: RiskScenario | None = None
    pedigree: Pedigree | None = None


# ---------------------------------------------------------------- system under test


class Citation(BaseModel):
    """A citation the system-under-test attached to a span of its answer."""

    cited_id: str  # chunk_id or source_id as emitted; may not exist (fabricated)
    answer_char_start: int = Field(ge=0)
    answer_char_end: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    chunk_id: str
    rank: int = Field(ge=1)
    score: float | None = None


class RAGResponse(BaseModel):
    item_id: str
    answer: str
    retrieved: list[RetrievedChunk]
    citations: list[Citation] = Field(default_factory=list)
    system_name: str
    system_version: str
    latency_ms: float | None = None


# ---------------------------------------------------------------- evaluation


class JudgeRecord(BaseModel):
    """Provenance for any model-made judgment."""

    judge_name: str  # e.g. "nli:cross-encoder/nli-deberta-v3-base", "llm:<model>"
    prompt_version: str | None = None
    raw_output: str | None = None
    # This judge's own verdict (the alignment's verdict is the deciding one).
    verdict: Verdict | None = None


class Claim(BaseModel):
    claim_id: str
    text: str
    answer_char_start: int = Field(ge=0)
    answer_char_end: int = Field(ge=0)
    is_numeric: bool = False
    # factual: checked against evidence; advice: a recommendation ("see a genetic
    # counselor"); abstention: the system declines to answer.
    kind: Literal["factual", "advice", "abstention"] = "factual"


class ClaimAlignment(BaseModel):
    claim_id: str
    verdict: Verdict
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    reason: str
    judges: list[JudgeRecord] = Field(default_factory=list)
    judges_disagree: bool = False  # LLM vs NLI disagreement -> uncertainty flag
    rule_engine_override: bool = False  # deterministic result took precedence
    # Which rule decided it: a risk number, the gold mode, or the pedigree.
    rule_code: Literal["numeric", "mode_gold", "mode_pedigree"] | None = None


class CitationCheck(BaseModel):
    cited_id: str
    exists: bool
    supports_span: bool | None  # None when it does not exist
    reason: str


class Failure(BaseModel):
    primary: FailureLabel
    secondary: list[FailureLabel] = Field(default_factory=list)
    severity: Severity
    root_cause: str
    evidence_claim_ids: list[str] = Field(default_factory=list)
    evidence_citation_ids: list[str] = Field(default_factory=list)
    # Evidence trail: why each label (primary and secondary) was assigned.
    label_reasons: dict[FailureLabel, str] = Field(default_factory=dict)
    detected_by: list[str] = Field(default_factory=list)  # e.g. "failure-rules-v1", "llm:..."

    @model_validator(mode="after")
    def _apply_floor(self) -> Failure:
        sev = enforce_floor(self.primary, self.severity)
        for label in self.secondary:
            sev = enforce_floor(label, sev)
        self.severity = sev
        return self


class ItemMetrics(BaseModel):
    faithfulness: float | None = None  # supported / total claims
    hallucination_contradicted: float | None = None
    hallucination_unsupported: float | None = None
    citation_precision: float | None = None
    citation_recall: float | None = None
    citation_validity: float | None = None  # share of citations that exist
    context_precision: float | None = None
    context_recall: float | None = None
    mrr: float | None = None
    ndcg_at_k: float | None = None
    numeric_accuracy: float | None = None
    abstained: bool | None = None
    abstention_correct: bool | None = None


class ItemEvaluation(BaseModel):
    item_id: str
    response: RAGResponse
    claims: list[Claim]
    alignments: list[ClaimAlignment]
    citation_checks: list[CitationCheck]
    metrics: ItemMetrics
    failures: list[Failure] = Field(default_factory=list)
    # The test item itself, so a run file is self-contained for reports and the dashboard.
    item: EvalItem | None = None

    @model_validator(mode="after")
    def _traceable(self) -> ItemEvaluation:
        claim_ids = {c.claim_id for c in self.claims}
        aligned = {a.claim_id for a in self.alignments}
        if claim_ids != aligned:
            raise ValueError("every claim needs exactly one alignment (traceability)")
        return self


class Run(BaseModel):
    run_id: str
    started_at: datetime
    suite: Literal["gold", "adversarial", "all"]
    system_name: str
    system_version: str
    judge_config: dict
    seed: int
    items: list[ItemEvaluation] = Field(default_factory=list)
