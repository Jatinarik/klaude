"""Evaluate one answer, or a whole suite, and persist runs."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from klaude.align import Aligner, RuleContext
from klaude.claims import RuleClaimExtractor
from klaude.corpus.store import CorpusStore
from klaude.failures import FailureClassifier
from klaude.genetics.numeric import verify_numbers
from klaude.interfaces import ClaimExtractor, RAGSystemUnderTest
from klaude.metrics import check_citations, item_metrics, retrieval_metrics
from klaude.schemas import EvalItem, ItemEvaluation, ItemMetrics, RAGResponse, Run


class Evaluator:
    def __init__(
        self,
        store: CorpusStore,
        aligner: Aligner,
        extractor: ClaimExtractor | None = None,
        retrieval_k: int | None = None,
        classifier: FailureClassifier | None = None,
    ) -> None:
        self.store = store
        self.aligner = aligner
        self.extractor = extractor or RuleClaimExtractor()
        self.retrieval_k = retrieval_k
        self.classifier = classifier or FailureClassifier(
            {s.source_id: s.title for s in store.sources()}, get_chunk=store.chunk
        )

    @property
    def config(self) -> dict:
        return {
            **self.aligner.config,
            "claim_extractor": getattr(self.extractor, "name", type(self.extractor).__name__),
            "retrieval_k": self.retrieval_k,
            "failure_classifier": self.classifier.name,
        }

    def evaluate(self, item: EvalItem, response: RAGResponse) -> ItemEvaluation:
        claims = self.extractor.extract(response.answer)
        ranked = sorted(response.retrieved, key=lambda r: r.rank)
        evidence = [c for r in ranked if (c := self.store.chunk(r.chunk_id)) is not None]
        ctx = RuleContext.from_item(item)
        alignments = [self.aligner.align(c, evidence, ctx) for c in claims]

        checks, backed = check_citations(
            response.citations,
            claims,
            self.store.chunk,
            self.aligner.judge,
            {r.chunk_id for r in response.retrieved},
        )
        numeric = verify_numbers(response.answer, ctx.asked).accuracy if ctx.asked else None
        metrics = item_metrics(
            response.answer,
            claims,
            alignments,
            checks,
            backed,
            retrieval_metrics(response.retrieved, item.required_chunk_ids, self.retrieval_k),
            numeric,
            item.should_abstain,
        )
        ev = ItemEvaluation(
            item_id=item.item_id,
            response=response,
            claims=claims,
            alignments=alignments,
            citation_checks=checks,
            metrics=metrics,
            item=item,
        )
        return ev.model_copy(update={"failures": self.classifier.classify(item, ev)})


def run_suite(
    items: list[EvalItem],
    system: RAGSystemUnderTest,
    evaluator: Evaluator,
    suite: str,
    seed: int = 0,
) -> Run:
    started = datetime.now(UTC)
    run = Run(
        run_id=f"{started:%Y%m%d-%H%M%S}-{system.name.replace(':', '_').replace('/', '_')}",
        started_at=started,
        suite=suite if suite in ("gold", "adversarial") else "all",
        system_name=system.name,
        system_version=system.version,
        judge_config=evaluator.config,
        seed=seed,
    )
    for item in items:
        run.items.append(evaluator.evaluate(item, system.answer(item)))
    return run


def load_items(path: Path) -> list[EvalItem]:
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip() and not line.lstrip().startswith("//"):
            try:
                items.append(EvalItem.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"{path}:{n}: {e}") from e
    return items


def save_run(run: Run, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run.run_id}.json"
    path.write_text(run.model_dump_json(indent=1), encoding="utf-8")
    return path


def load_run(path: Path) -> Run:
    return Run.model_validate_json(path.read_text(encoding="utf-8"))


def summarize(run: Run) -> dict[str, float | None]:
    """Mean of every metric over the items where it is defined."""
    out: dict[str, float | None] = {}
    for field in ItemMetrics.model_fields:
        vals = [getattr(i.metrics, field) for i in run.items]
        vals = [float(v) for v in vals if v is not None]
        out[field] = statistics.fmean(vals) if vals else None
    out["judge_disagreement"] = _share(
        [a.judges_disagree for i in run.items for a in i.alignments if a.judges]
    )
    out["rule_engine_overrides"] = _share(
        [a.rule_engine_override for i in run.items for a in i.alignments]
    )
    out["failure_rate"] = _share([bool(i.failures) for i in run.items])
    return out


def failure_counts(run: Run) -> dict[str, dict[str, int]]:
    """How often each label is primary, appears at all, and each severity occurs."""
    failures = [f for i in run.items for f in i.failures]
    return {
        "primary": dict(Counter(str(f.primary) for f in failures).most_common()),
        "any_label": dict(
            Counter(str(lab) for f in failures for lab in [f.primary, *f.secondary]).most_common()
        ),
        "severity": dict(Counter(str(f.severity) for f in failures).most_common()),
    }


def _share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def summary_json(run: Run) -> str:
    return json.dumps(summarize(run), indent=1)
