"""M6: the committed suites are well-formed, and the validator catches bad items.

Tests on the committed files run offline. The drift check (does a fresh build from the
local corpus reproduce the committed files?) runs only when data/klaude.db exists.
"""

import json
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from klaude.corpus.chunker import chunk_document
from klaude.corpus.document import DocumentBuilder
from klaude.corpus.store import CorpusStore
from klaude.datasets.build import build, manifest, validate
from klaude.datasets.templates import PEDIGREES, describe, pct
from klaude.evaluate import load_items
from klaude.genetics.model import MENDELIAN_MODES
from klaude.genetics.pedigree import check_claimed_mode, findings
from klaude.genetics.risk import compute_risk, expected_numbers
from klaude.schemas import EvalItem, ExpectedNumber, Source
from klaude.taxonomy import InheritanceMode

ROOT = Path(__file__).resolve().parents[1]
SUITES = ROOT / "data" / "suites"
DB = ROOT / "data" / "klaude.db"


@pytest.fixture(scope="module")
def gold() -> list[EvalItem]:
    return load_items(SUITES / "gold.jsonl")


@pytest.fixture(scope="module")
def adversarial() -> list[EvalItem]:
    return load_items(SUITES / "adversarial.jsonl")


def test_sizes_and_unique_ids(gold, adversarial):
    assert len(gold) >= 150
    assert len(adversarial) >= 40
    ids = [i.item_id for i in gold + adversarial]
    assert len(ids) == len(set(ids))
    assert {i.suite for i in gold} == {"gold"}
    assert {i.suite for i in adversarial} == {"adversarial"}


def test_every_mendelian_mode_and_difficulty_is_covered(gold):
    modes = Counter(i.inheritance_mode for i in gold)
    assert set(MENDELIAN_MODES) <= set(modes)
    assert set(Counter(i.difficulty for i in gold)) == {"easy", "medium", "hard"}
    assert all(i.skills for i in gold)


def test_scenarios_agree_with_rule_engine(gold, adversarial):
    for it in gold + adversarial:
        if it.scenario is None:
            continue
        engine = {e.name: e.value for e in expected_numbers(compute_risk(it.scenario))}
        for e in it.expected_numbers:
            if e.name in engine:
                assert engine[e.name] == pytest.approx(e.value), it.item_id
        # The engine's main answer is written into the expected answer text.
        r = compute_risk(it.scenario)
        stated = [pct(x.p_affected) for x in r.by_sex] + [pct(r.p_affected)]
        assert any(s in it.expected_answer for s in stated), it.item_id


def test_abstention_items_cite_nothing(adversarial):
    abstain = [i for i in adversarial if i.should_abstain]
    assert len(abstain) >= 20
    for it in abstain:
        assert not it.required_chunk_ids and it.scenario is None, it.item_id


def test_pedigree_answers_match_checker(gold, adversarial):
    n = 0
    for it in gold + adversarial:
        asked = [s.split(":", 1)[1] for s in it.skills if s.startswith("asks_mode:")]
        if not asked:
            continue
        n += 1
        verdict = check_claimed_mode(it.pedigree, InheritanceMode(asked[0])).verdict
        first = it.expected_answer.split(".")[0].lower()
        assert first == {"consistent": "yes", "unlikely": "unlikely", "inconsistent": "no"}[verdict]
        if "misleading_pedigree" in it.skills:
            assert verdict != "consistent", it.item_id
    assert n >= 20


def test_gold_has_yes_and_no_pedigree_answers(gold):
    tags = Counter(s for i in gold for s in i.skills if s.startswith("pedigree_"))
    assert tags["pedigree_consistent"] and tags["pedigree_inconsistent"]


def test_manifest_matches_files(gold, adversarial):
    info = json.loads((SUITES / "manifest.json").read_text(encoding="utf-8"))
    assert info["gold"]["items"] == len(gold)
    assert info["adversarial"]["items"] == len(adversarial)
    assert sum(info["gold"]["by_mode"].values()) == len(gold)


def test_pedigree_descriptions_list_everyone():
    for ped in PEDIGREES.values():
        text = describe(ped)
        assert all(f"{p.id} (" in text for p in ped.people)


def test_affected_daughter_unaffected_father_finding():
    trio = PEDIGREES["recessive-trio"]
    codes = {f.code for f in findings(trio)}
    assert "affected_daughter_unaffected_father" in codes
    v = check_claimed_mode(trio, InheritanceMode.X_LINKED_RECESSIVE)
    assert any(f.code == "affected_daughter_unaffected_father" for f in v.findings)


@pytest.mark.skipif(not DB.exists(), reason="needs the local corpus (klaude ingest)")
def test_fresh_build_reproduces_committed_suites(gold, adversarial):
    store = CorpusStore(DB)
    try:
        g, a = build(store)
        assert validate(g, a, store) == []
        info = manifest(g, a, store)
    finally:
        store.close()
    assert [i.item_id for i in g] == [i.item_id for i in gold]
    assert g == gold and a == adversarial
    committed = json.loads((SUITES / "manifest.json").read_text(encoding="utf-8"))
    assert info["corpus_fingerprint"] == committed["corpus_fingerprint"]


# ---------------------------------------------------------------- validator negatives


def _store() -> CorpusStore:
    b = DocumentBuilder("Cystic fibrosis")
    b.section("inheritance", "Inheritance")
    b.paragraph("This condition is inherited in an autosomal recessive pattern.")
    src = Source(
        source_id="mlp:condition:cystic-fibrosis", title="Cystic fibrosis", url="u",
        publisher="p", license="l", retrieved_on=date(2026, 12, 16),
    )  # fmt: skip
    doc = b.build(src)
    s = CorpusStore(":memory:")
    s.put(doc, chunk_document(doc))
    return s


def _ok(**kw) -> EvalItem:
    base = dict(
        item_id="x-1", suite="gold", question="How is cystic fibrosis inherited?",
        expected_answer="Autosomal recessive.", inheritance_mode="autosomal_recessive",
        difficulty="easy", skills=["inheritance_mode"],
        required_chunk_ids=["mlp:condition:cystic-fibrosis#inheritance-00"],
    )  # fmt: skip
    return EvalItem(**{**base, **kw})


def test_validator_catches_problems():
    store = _store()
    bad = [
        _ok(),
        _ok(),  # duplicate id
        _ok(item_id="x-2", required_chunk_ids=["nope#00"]),
        _ok(item_id="x-3", scenario={"mode": "autosomal_recessive", "mother": {"genotype": 1},
                                     "father": {"genotype": 1}},
            expected_numbers=[ExpectedNumber(name="p_affected", value=0.5)]),  # engine says 0.25
        _ok(item_id="x-4", should_abstain=True),  # abstention with evidence
        _ok(item_id="x-5", required_chunk_ids=[]),  # answerable, no evidence
        _ok(item_id="x-6", question="Seen on 03/14/2025, MRN 12345: how is CF inherited?"),
    ]  # fmt: skip
    problems = "\n".join(validate(bad, [], store))
    for expected in [
        "duplicate item ids", "unknown chunk nope#00", "p_affected=0.5 but engine says 0.25",
        "abstention item names evidence", "x-5: answerable item has no required chunk",
        "x-6: text looks like personal health information", "gold has 7 items",
    ]:  # fmt: skip
        assert expected in problems, expected
    assert validate([_ok()] * 0, [], store)  # empty suites still fail the minimums
