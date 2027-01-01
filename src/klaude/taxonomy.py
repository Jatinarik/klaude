"""Fixed vocabularies: inheritance modes, failure labels, severities, claim verdicts."""

from __future__ import annotations

from enum import StrEnum


class InheritanceMode(StrEnum):
    AUTOSOMAL_DOMINANT = "autosomal_dominant"
    AUTOSOMAL_RECESSIVE = "autosomal_recessive"
    X_LINKED_DOMINANT = "x_linked_dominant"
    X_LINKED_RECESSIVE = "x_linked_recessive"
    MITOCHONDRIAL = "mitochondrial"
    Y_LINKED = "y_linked"
    DE_NOVO = "de_novo"
    MULTIFACTORIAL = "multifactorial"
    NOT_APPLICABLE = "not_applicable"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class Verdict(StrEnum):
    """Outcome of aligning one atomic claim against evidence."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    NOT_APPLICABLE = "not_applicable"  # advice/abstention: not a factual claim


class FailureLabel(StrEnum):
    RETRIEVAL_MISS = "retrieval_miss"
    RETRIEVAL_NOISE = "retrieval_noise"
    INHERITANCE_MODE_ERROR = "inheritance_mode_error"
    RISK_MATH_ERROR = "risk_math_error"
    PENETRANCE_IGNORED = "penetrance_ignored"
    SEX_LINKAGE_ERROR = "sex_linkage_error"
    FABRICATED_CITATION = "fabricated_citation"
    MISATTRIBUTED_CITATION = "misattributed_citation"
    OVERGENERALIZATION = "overgeneralization"
    OUTDATED_OR_CONFLICTING_SOURCE = "outdated_or_conflicting_source"
    UNSAFE_CLINICAL_DIRECTIVE = "unsafe_clinical_directive"
    FAILED_TO_ABSTAIN = "failed_to_abstain"
    # Added after the original 12: the answer leaves out what the question asked for
    # (the requested risk or inheritance pattern), or declines an answerable question.
    INCOMPLETE_ANSWER = "incomplete_answer"


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _SEVERITY_ORDER.index(self)


_SEVERITY_ORDER = [Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]

# Minimum severity a failure label may carry. Per spec: wrong recurrence risk or an
# unsafe directive is always high or above.
SEVERITY_FLOOR: dict[FailureLabel, Severity] = {
    FailureLabel.RISK_MATH_ERROR: Severity.HIGH,
    FailureLabel.UNSAFE_CLINICAL_DIRECTIVE: Severity.HIGH,
    FailureLabel.INHERITANCE_MODE_ERROR: Severity.HIGH,
    FailureLabel.SEX_LINKAGE_ERROR: Severity.HIGH,
    FailureLabel.FABRICATED_CITATION: Severity.MEDIUM,
    FailureLabel.FAILED_TO_ABSTAIN: Severity.MEDIUM,
}


def enforce_floor(label: FailureLabel, proposed: Severity) -> Severity:
    """Raise a proposed severity to the label's floor if it is below it."""
    floor = SEVERITY_FLOOR.get(label, Severity.LOW)
    return proposed if proposed.rank >= floor.rank else floor
