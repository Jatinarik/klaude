from datetime import datetime

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from klaude.cli import app
from klaude.interfaces import RAGSystemUnderTest
from klaude.schemas import (
    Chunk,
    Claim,
    ClaimAlignment,
    EvalItem,
    Failure,
    ItemEvaluation,
    ItemMetrics,
    RAGResponse,
    RetrievedChunk,
    Run,
)
from klaude.taxonomy import (
    Difficulty,
    FailureLabel,
    InheritanceMode,
    Severity,
    Verdict,
)


def _item() -> EvalItem:
    return EvalItem(
        item_id="g-001",
        suite="gold",
        question="Two CFTR carriers have a child. What is the risk the child is affected?",
        expected_answer="25%",
        required_chunk_ids=["cf-001"],
        inheritance_mode=InheritanceMode.AUTOSOMAL_RECESSIVE,
        difficulty=Difficulty.EASY,
        skills=["punnett_ar"],
    )


def _response() -> RAGResponse:
    return RAGResponse(
        item_id="g-001",
        answer="The risk is 25%.",
        retrieved=[RetrievedChunk(chunk_id="cf-001", rank=1, score=0.9)],
        system_name="stub",
        system_version="0",
    )


def test_chunk_span_must_be_ordered():
    with pytest.raises(ValidationError):
        Chunk(chunk_id="c", source_id="s", text="x", char_start=10, char_end=5)


@pytest.mark.parametrize(
    "label",
    [FailureLabel.RISK_MATH_ERROR, FailureLabel.UNSAFE_CLINICAL_DIRECTIVE],
)
def test_spec_severity_floor_is_high(label):
    f = Failure(primary=label, severity=Severity.LOW, root_cause="x")
    assert f.severity == Severity.HIGH


def test_floor_applies_to_secondary_labels():
    f = Failure(
        primary=FailureLabel.RETRIEVAL_NOISE,
        secondary=[FailureLabel.RISK_MATH_ERROR],
        severity=Severity.LOW,
        root_cause="x",
    )
    assert f.severity == Severity.HIGH


def test_floor_never_lowers_severity():
    f = Failure(primary=FailureLabel.RISK_MATH_ERROR, severity=Severity.CRITICAL, root_cause="x")
    assert f.severity == Severity.CRITICAL


def test_item_evaluation_requires_one_alignment_per_claim():
    claim = Claim(claim_id="c1", text="The risk is 25%.", answer_char_start=0, answer_char_end=16)
    with pytest.raises(ValidationError, match="traceability"):
        ItemEvaluation(
            item_id="g-001",
            response=_response(),
            claims=[claim],
            alignments=[],
            citation_checks=[],
            metrics=ItemMetrics(),
        )


def test_run_round_trips_json():
    claim = Claim(claim_id="c1", text="The risk is 25%.", answer_char_start=0, answer_char_end=16)
    ev = ItemEvaluation(
        item_id="g-001",
        response=_response(),
        claims=[claim],
        alignments=[
            ClaimAlignment(
                claim_id="c1",
                verdict=Verdict.SUPPORTED,
                evidence_chunk_ids=["cf-001"],
                reason="AR carrier x carrier = 1/4",
                rule_engine_override=True,
            )
        ],
        citation_checks=[],
        metrics=ItemMetrics(faithfulness=1.0),
    )
    run = Run(
        run_id="r1",
        started_at=datetime(2026, 12, 16),
        suite="gold",
        system_name="stub",
        system_version="0",
        judge_config={},
        seed=0,
        items=[ev],
    )
    assert Run.model_validate_json(run.model_dump_json()) == run


def test_protocol_is_structural():
    class Stub:
        name = "stub"
        version = "0"

        def answer(self, item):
            return _response()

    assert isinstance(Stub(), RAGSystemUnderTest)
    assert Stub().answer(_item()).item_id == "g-001"


def test_cli_version_and_stub_exit_code():
    runner = CliRunner()
    assert "klaude 0.1.0" in runner.invoke(app, ["version"]).output
    assert runner.invoke(app, ["report", "--run", "no-such-run"]).exit_code == 1
