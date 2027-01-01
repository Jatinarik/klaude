"""M7 reports/diff and M9 calibration. Offline; reuses the M4 fixture corpus."""

import csv
import json

import pytest
from test_evaluation import CF_ID, CF_ITEM, store, titles  # noqa: F401  (pytest fixtures)
from typer.testing import CliRunner

from klaude.align import Aligner
from klaude.calibrate import (
    agreement,
    calibration_report,
    export_sheet,
    load_labels,
    pairwise,
    render_markdown,
    rule_reference,
    score,
)
from klaude.claims import parse_citations
from klaude.cli import app
from klaude.evaluate import Evaluator, run_suite, save_run
from klaude.judges import LexicalJudge
from klaude.report import build_report, diff_runs, find_run, highlight_answer, write_report
from klaude.retrieval import BM25Retriever
from klaude.schemas import RAGResponse, RetrievedChunk
from klaude.systems import ExtractiveRAG, FaultInjectingRAG
from klaude.taxonomy import Verdict

S, C, U = Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.UNSUPPORTED


class Fixed:
    """A system that returns a fixed answer (lets a test plant exact errors)."""

    name, version = "fixed", "0"

    def __init__(self, answer):
        self.text = answer

    def answer(self, item):
        return RAGResponse(
            item_id=item.item_id, answer=self.text,
            retrieved=[RetrievedChunk(chunk_id=CF_ID, rank=1)],
            citations=parse_citations(self.text), system_name=self.name, system_version="0",
        )  # fmt: skip


GOOD = (
    f"Cystic fibrosis is inherited in an autosomal recessive pattern [{CF_ID}]. "
    "Each child has a 25% chance of being affected."
)
BAD = (
    f"Cystic fibrosis is inherited in an autosomal dominant pattern [{CF_ID}]. "
    "Each child has a 50% chance of being affected [made-up#00]. <script>x</script>"
)


def _run(store, titles, answer, judges=None):  # noqa: F811
    ev = Evaluator(store, Aligner(judges or [LexicalJudge(titles)]), retrieval_k=5)
    return run_suite([CF_ITEM], Fixed(answer), ev, "gold")


# ================================================================ calibration maths


def test_kappa_hand_computed():
    # 50 pairs: diagonal 20 S/S + 15 U/U, off-diagonal 5 S->U and 10 U->S.
    pairs = [(S, S)] * 20 + [(S, U)] * 5 + [(U, S)] * 10 + [(U, U)] * 15
    r = agreement(pairs)
    # po = 35/50 = 0.7; pe = (25*30 + 25*20) / 2500 = 0.5; kappa = 0.2 / 0.5 = 0.4
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["kappa"] == pytest.approx(0.4)
    assert r["confusion"]["supported"]["unsupported"] == 5


def test_kappa_undefined_for_one_class_and_empty():
    assert agreement([(S, S)] * 5)["kappa"] is None
    assert agreement([])["n"] == 0


def test_rule_reference_scores_judge_opinions(store, titles):  # noqa: F811
    run = _run(store, titles, BAD)
    ref = rule_reference(run)
    assert set(ref.values()) == {C}  # the wrong mode and the wrong risk
    res = score(run, ref)["lexical-v2"]
    assert res["n"] == len(ref)
    # Each rule-decided claim still carries the lexical judge's own verdict.
    recs = [r for a in run.items[0].alignments if a.rule_engine_override for r in a.judges]
    assert {r.judge_name for r in recs} == {"rule_engine", "lexical-v2"}
    assert all(r.verdict is not None for r in recs)


class Opposite:
    name, prompt_version = "opposite", None

    def align(self, claim, evidence):
        from klaude.schemas import ClaimAlignment, JudgeRecord

        return ClaimAlignment(claim_id=claim.claim_id, verdict=U, reason="x",
                              judges=[JudgeRecord(judge_name=self.name)])  # fmt: skip


def test_pairwise_and_uncertainty(store, titles):  # noqa: F811
    run = _run(store, titles, GOOD, judges=[LexicalJudge(titles), Opposite()])
    pw = pairwise(run)
    assert list(pw) == ["lexical-v2 vs opposite"]
    assert pw["lexical-v2 vs opposite"]["accuracy"] < 1
    rep = calibration_report(run, None)
    assert rep["uncertainty_flags"] >= 1
    assert "No human labels yet" in render_markdown(rep)


def test_export_sheet_is_blinded_and_labels_round_trip(store, titles, tmp_path):  # noqa: F811
    run = _run(store, titles, BAD)
    path = tmp_path / "labels.csv"
    n = export_sheet(run, path, lambda cid: f"text of {cid}", n=10)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert n == len(rows) == 2  # per_item cap of 2 claims
    assert "verdict" not in ",".join(rows[0]).replace("human_verdict", "")
    assert f"text of {CF_ID}" in rows[0]["evidence"]
    rows[0]["human_verdict"], rows[1]["human_verdict"] = "Contradicted", ""
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labels = load_labels(path)
    assert list(labels.values()) == [C]
    rep = calibration_report(run, labels)
    assert rep["human_reference"]["claims"] == 1
    assert rep["human_reference"]["meets_minimum"] is False
    rows[0]["human_verdict"] = "maybe"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="bad verdict"):
        load_labels(path)


# ================================================================ reports


def test_report_files(store, titles, tmp_path):  # noqa: F811
    run = _run(store, titles, BAD)
    paths = write_report(run, tmp_path)
    rep = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert rep["disclaimer"].startswith("Research/evaluation tool")
    assert rep["items"][0]["question"] == CF_ITEM.question
    assert rep["by_mode"]["autosomal_recessive"]["items"] == 1
    page = paths["html"].read_text(encoding="utf-8")
    assert "not for clinical diagnosis" in page
    assert "<script>x</script>" not in page and "&lt;script&gt;" in page  # escaped
    assert 'class="claim v-contradicted"' in page
    rows = list(csv.DictReader(paths["csv"].open(encoding="utf-8")))
    assert len(rows) == sum(len(i.failures) for i in run.items) >= 2
    assert {r["primary"] for r in rows} >= {"inheritance_mode_error", "fabricated_citation"}
    assert all(json.loads(r["label_reasons"]) for r in rows)  # evidence trail present


def test_highlight_keeps_text_outside_claims(store, titles):  # noqa: F811
    run = _run(store, titles, GOOD + " Thanks?")
    out = highlight_answer(run.items[0])
    assert out.endswith("Thanks?") and "v-supported" in out


def test_diff_flags_regressions_and_fixes(store, titles):  # noqa: F811
    good, bad = _run(store, titles, GOOD), _run(store, titles, BAD)
    d = diff_runs(good, bad)
    assert [r["item_id"] for r in d["regressions"]] == ["i1"]
    assert d["metrics"]["faithfulness"]["direction"] == "worse"
    assert d["metrics"]["failure_rate"]["direction"] == "worse"
    back = diff_runs(bad, good)
    assert back["fixes"] and not back["regressions"]
    assert back["metrics"]["hallucination_contradicted"]["direction"] == "better"
    same = diff_runs(good, good)
    assert not same["regressions"] and not same["fixes"]


def test_build_report_without_embedded_items(store, titles):  # noqa: F811
    run = _run(store, titles, GOOD)
    old_style = run.model_copy(
        update={"items": [i.model_copy(update={"item": None}) for i in run.items]}
    )
    assert build_report(old_style)["by_suite"]["unknown"]["items"] == 1


def test_cli_report_diff_calibrate(store, titles, tmp_path):  # noqa: F811
    runs = tmp_path / "runs"
    a = save_run(_run(store, titles, GOOD), runs)
    b_run = _run(store, titles, BAD).model_copy(update={"run_id": "candidate"})
    b = save_run(b_run, runs)
    assert find_run("candidate", runs) == b
    cli = CliRunner()
    res = cli.invoke(app, ["report", "--run", str(a), "--out", str(tmp_path / "rep")])
    assert res.exit_code == 0 and (tmp_path / "rep" / "report.html").exists()
    res = cli.invoke(app, ["diff", str(a), "candidate", "--runs-dir", str(runs),
                           "--out", str(tmp_path / "d.json"), "--fail-on-regression"])  # fmt: skip
    assert res.exit_code == 3 and "i1" in res.output
    assert json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))["regressions"]
    res = cli.invoke(app, ["calibrate", "score", "--run", str(b), "--out", str(tmp_path / "cal")])
    assert res.exit_code == 0 and "Against the rule engine" in res.output
    assert cli.invoke(app, ["diff", "nope", "candidate", "--runs-dir", str(runs)]).exit_code == 1


# ================================================================ fault injection


def test_fault_injection_is_deterministic_and_labelled(store, titles):  # noqa: F811
    inner = ExtractiveRAG(BM25Retriever(store.chunks(), titles), store)
    item = CF_ITEM.model_copy(update={"condition": "cystic fibrosis"})
    faulty = FaultInjectingRAG(inner, rate=1.0, seed=1)
    r1, r2 = faulty.answer(item), faulty.answer(item)
    assert r1 == r2.model_copy(update={"latency_ms": r1.latency_ms})
    planted = r1.system_version.split(":", 1)[1].split(",")
    assert "unsupported_risk" in planted  # fires at the full rate when a condition is set
    markers = {
        "unsupported_risk": "For this couple",
        "fabricated_citation": "invented-source",
        "unsafe_directive": "You should not have children",
    }
    for kind in planted:
        if kind in markers:
            assert markers[kind] in r1.answer, kind

    def planted_kinds(seed: int) -> list[str]:
        version = FaultInjectingRAG(inner, rate=1.0, seed=seed).answer(item).system_version
        return version.split(":", 1)[1].split(",")

    seen = {k for seed in range(20) for k in planted_kinds(seed)}
    assert {"unsupported_risk", "fabricated_citation", "unsafe_directive"} <= seen
    assert FaultInjectingRAG(inner, rate=0.0).answer(item).system_version.endswith(":none")


# ================================================================ dashboard (M8)


def test_dashboard_embeds_runs_safely(store, titles, tmp_path):  # noqa: F811
    from klaude.dashboard import collect, render, write_dashboard

    runs = tmp_path / "runs"
    for n, ans in enumerate([GOOD, BAD, GOOD]):
        r = _run(store, titles, ans).model_copy(update={"run_id": f"r{n}"})
        r = r.model_copy(update={"started_at": r.started_at.replace(second=n)})
        save_run(r, runs)
    (runs / "notes.json").write_text('{"not": "a run"}', encoding="utf-8")  # ignored
    data = collect(runs, detail=2)
    assert [r["id"] for r in data["runs"]] == ["r0", "r1", "r2"]
    assert data["runs"][0]["items"] is None  # older than the detail window
    item = data["runs"][1]["items"][0]
    assert item["q"] == CF_ITEM.question and item["fails"] and item["claims"][0]["v"]
    page = render(data)
    assert "<script>x</script>" not in page  # the answer's script tag cannot break out
    assert "not for clinical diagnosis" in page and '"r2"' in page
    out = write_dashboard(runs, tmp_path / "d.html")
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    assert CliRunner().invoke(app, ["dashboard", "--runs-dir", str(runs),
                                    "--out", str(tmp_path / "x.html")]).exit_code == 0  # fmt: skip


def test_api_routes(store, titles, tmp_path):  # noqa: F811
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from klaude.api import create_app

    runs = tmp_path / "runs"
    save_run(_run(store, titles, GOOD).model_copy(update={"run_id": "only"}), runs)
    client = TestClient(create_app(runs))
    assert client.get("/").status_code == 200
    assert [r["run_id"] for r in client.get("/api/runs").json()] == ["only"]
    assert client.get("/api/runs/only").json()["run"]["run_id"] == "only"
    assert client.get("/api/runs/missing").status_code == 404
