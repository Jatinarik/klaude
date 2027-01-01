"""M4: claims, judges, rule overrides, citations, metrics, pipeline. All offline."""

import json
import math
from datetime import date
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from klaude.align import Aligner, RuleContext, rule_check
from klaude.claims import RuleClaimExtractor, parse_citations
from klaude.cli import app
from klaude.corpus.chunker import chunk_document
from klaude.corpus.document import DocumentBuilder
from klaude.corpus.store import CorpusStore
from klaude.evaluate import Evaluator, load_items, load_run, run_suite, save_run, summarize
from klaude.genetics.modes import asserted_mode
from klaude.genetics.pedigree import Pedigree
from klaude.judges import ALIGN_PROMPT_VERSION, LexicalJudge, LLMJudge, NLIJudge
from klaude.llm import AnthropicCompletion, CachedCompletion, CompletionRefused
from klaude.metrics import check_citations, retrieval_metrics
from klaude.retrieval import BM25Retriever
from klaude.schemas import (
    Chunk,
    Citation,
    Claim,
    ClaimAlignment,
    EvalItem,
    JudgeRecord,
    RAGResponse,
    RetrievedChunk,
    Source,
)
from klaude.systems import INSUFFICIENT, LLMRAG, ExtractiveRAG
from klaude.taxonomy import InheritanceMode as M
from klaude.taxonomy import Verdict

CF_ID = "mlp:condition:cystic-fibrosis#inheritance-00"
CF_PARAS = {
    "inheritance": [
        "This condition is inherited in an autosomal recessive pattern, which means both "
        "copies of the gene in each cell have mutations. The parents of an individual with "
        "an autosomal recessive condition each carry one copy of the mutated gene, but they "
        "typically do not show signs and symptoms of the condition.",
    ],
    "frequency": [
        "Cystic fibrosis affects about 1 in 2,500 newborns. Carriers do not show symptoms."
    ],
}
HEMO_PARAS = {
    "inheritance": [
        "Hemophilia A and hemophilia B are inherited in an X-linked recessive pattern. In "
        "males, one altered copy of the gene in each cell is sufficient to cause the condition."
    ],
}


def _doc(sid, title, sections):
    b = DocumentBuilder(title)
    for name, paras in sections.items():
        b.section(name, name.title())
        for p in paras:
            b.paragraph(p)
    return b.build(
        Source(source_id=sid, title=title, url="u", publisher="p", license="public domain",
               retrieved_on=date(2026, 12, 16))
    )  # fmt: skip


@pytest.fixture
def store():
    s = CorpusStore(":memory:")
    for sid, title, secs in [
        ("mlp:condition:cystic-fibrosis", "Cystic fibrosis", CF_PARAS),
        ("mlp:condition:hemophilia", "Hemophilia", HEMO_PARAS),
    ]:
        doc = _doc(sid, title, secs)
        s.put(doc, chunk_document(doc))
    return s


@pytest.fixture
def titles(store):
    return {s.source_id: s.title for s in store.sources()}


def claim(text, cid="c01", kind="factual"):
    from klaude.genetics.numeric import extract_numbers

    return Claim(
        claim_id=cid, text=text, answer_char_start=0, answer_char_end=len(text),
        is_numeric=bool(extract_numbers(text)), kind=kind,
    )  # fmt: skip


CF_ITEM = EvalItem(
    item_id="i1",
    suite="gold",
    question="Two carriers of cystic fibrosis have a child: chance the child is affected?",
    expected_answer="25%",
    required_chunk_ids=[CF_ID],
    inheritance_mode=M.AUTOSOMAL_RECESSIVE,
    difficulty="easy",
    scenario={"mode": "autosomal_recessive", "mother": {"genotype": 1}, "father": {"genotype": 1}},
    condition="cystic fibrosis",
)


# ================================================================ claims


def test_claims_keep_exact_spans_and_strip_markers():
    a = (
        "Cystic fibrosis is autosomal recessive [x:1#a-00]. Each child has a 25% chance "
        "of being affected, and each child has a 50% chance of being a carrier."
    )
    claims = RuleClaimExtractor().extract(a)
    assert [c.text for c in claims] == [
        "Cystic fibrosis is autosomal recessive.",
        "Each child has a 25% chance of being affected",
        "each child has a 50% chance of being a carrier.",
    ]
    assert all(a[c.answer_char_start : c.answer_char_end].strip() for c in claims)
    assert "[x:1#a-00]" in a[claims[0].answer_char_start : claims[0].answer_char_end]
    assert [c.is_numeric for c in claims] == [False, True, True]


def test_claim_kinds_questions_bullets_abbreviations():
    a = (
        "- Carriers are usually healthy, e.g. parents of affected children.\n"
        "Is it serious? You should consult a genetic counselor before testing. "
        "The provided sources do not cover this family's situation."
    )
    claims = RuleClaimExtractor().extract(a)
    assert [(c.kind, c.text[:20]) for c in claims] == [
        ("factual", "Carriers are usually"),
        ("advice", "You should consult a"),
        ("abstention", "The provided sources"),
    ]


def test_short_clauses_are_not_split():
    [c] = RuleClaimExtractor().extract("It is rare, and serious.")
    assert c.text == "It is rare, and serious."


def test_citations_attach_to_their_sentence():
    a = f"It is recessive [{CF_ID}]. It is common. [bad-id] Next sentence here."
    cits = parse_citations(a)
    assert [c.cited_id for c in cits] == [CF_ID, "bad-id"]
    assert a[cits[0].answer_char_start : cits[0].answer_char_end].startswith("It is recessive")
    assert a[cits[1].answer_char_start : cits[1].answer_char_end] == "It is common. [bad-id]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("It is inherited in an autosomal recessive pattern.", {M.AUTOSOMAL_RECESSIVE}),
        ("Hemophilia is X-linked.", {M.X_LINKED_DOMINANT, M.X_LINKED_RECESSIVE}),
        ("LHON shows maternal inheritance.", {M.MITOCHONDRIAL}),
        ("Mitochondrial encephalomyopathy is rare.", None),  # a disease name, not a mode
        ("It is not autosomal dominant.", None),  # negated
        ("Unlike autosomal dominant disorders, it skips generations.", None),
        ("It can be autosomal dominant or autosomal recessive.", None),  # two modes
    ],
)
def test_asserted_mode(text, expected):
    got = asserted_mode(text)
    assert (set(got) if got else None) == expected


# ================================================================ judges


def _chunks(store):
    return store.chunks()


def test_lexical_supported(store, titles):
    a = LexicalJudge(titles).align(
        claim("Cystic fibrosis is inherited in an autosomal recessive pattern."), _chunks(store)
    )
    assert a.verdict is Verdict.SUPPORTED
    assert a.evidence_chunk_ids == [CF_ID]
    assert a.judges[0].judge_name == "lexical-v2"


def test_lexical_mode_swap_is_contradicted(store, titles):
    a = LexicalJudge(titles).align(
        claim("Cystic fibrosis is inherited in an autosomal dominant pattern."), _chunks(store)
    )
    assert a.verdict is Verdict.CONTRADICTED
    assert "inheritance mode" in a.reason


def test_lexical_negation_only_for_paraphrases(store, titles):
    judge = LexicalJudge(titles)
    assert (
        judge.align(claim("Carriers show symptoms."), _chunks(store)).verdict
        is Verdict.CONTRADICTED
    )
    # The long source sentence contains "not" in another clause: no false contradiction.
    ok = judge.align(claim("The parents each carry one copy of the mutated gene."), _chunks(store))
    assert ok.verdict is Verdict.SUPPORTED


def test_lexical_unsupported_low_overlap_and_missing_numbers(store, titles):
    judge = LexicalJudge(titles)
    assert (
        judge.align(claim("Gene therapy cures it."), _chunks(store)).verdict is Verdict.UNSUPPORTED
    )
    a = judge.align(claim("Cystic fibrosis affects about 1 in 3,000 newborns."), _chunks(store))
    assert a.verdict is Verdict.UNSUPPORTED and "numbers" in a.reason
    a = judge.align(claim("Cystic fibrosis affects about 1 in 2,500 newborns."), _chunks(store))
    assert a.verdict is Verdict.SUPPORTED
    assert judge.align(claim("Anything at all here."), []).verdict is Verdict.UNSUPPORTED


class FakeNLI:
    def __init__(self, rows):
        self.rows = rows

    def predict(self, pairs, apply_softmax):
        assert apply_softmax
        return self.rows[: len(pairs)]


def test_nli_judge(store):
    chunks = _chunks(store)[:2]
    j = NLIJudge(model=FakeNLI([[0.1, 0.8, 0.1], [0.2, 0.1, 0.7]]))
    a = j.align(claim("x y z"), chunks)
    assert a.verdict is Verdict.SUPPORTED and a.evidence_chunk_ids == [chunks[0].chunk_id]
    j = NLIJudge(model=FakeNLI([[0.9, 0.05, 0.05], [0.2, 0.1, 0.7]]))
    assert j.align(claim("x y z"), chunks).verdict is Verdict.CONTRADICTED
    j = NLIJudge(model=FakeNLI([[0.3, 0.3, 0.4], [0.2, 0.1, 0.7]]))
    assert j.align(claim("x y z"), chunks).verdict is Verdict.UNSUPPORTED


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, prompt, schema=None):
        self.calls.append((system, prompt, schema))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_llm_judge_parses_and_filters(store):
    chunks = _chunks(store)
    llm = FakeLLM(json.dumps({"verdict": "supported", "evidence_chunk_ids": [CF_ID, "ghost"],
                              "reason": "says recessive"}))  # fmt: skip
    a = LLMJudge(llm).align(claim("CF is recessive."), chunks)
    assert a.verdict is Verdict.SUPPORTED
    assert a.evidence_chunk_ids == [CF_ID]  # unknown id dropped
    assert a.judges[0].prompt_version == ALIGN_PROMPT_VERSION
    assert a.judges[0].raw_output.startswith("{")
    assert llm.calls[0][2]["required"] == ["verdict", "evidence_chunk_ids", "reason"]
    assert CF_ID in llm.calls[0][1]  # evidence is in the prompt


@pytest.mark.parametrize("reply", ["not json", json.dumps({"verdict": "maybe"}),
                                   CompletionRefused("cyber")])  # fmt: skip
def test_llm_judge_failures_are_unsupported(store, reply):
    a = LLMJudge(FakeLLM(reply)).align(claim("CF is recessive."), _chunks(store))
    assert a.verdict is Verdict.UNSUPPORTED


def test_cached_completion(tmp_path):
    inner = FakeLLM("hello")
    c = CachedCompletion(inner, tmp_path)
    assert c.complete("s", "p") == "hello" and c.complete("s", "p") == "hello"
    assert (c.hits, c.misses, len(inner.calls)) == (1, 1, 1)
    c.complete("s", "other")
    assert c.misses == 2


def test_anthropic_adapter_request_shape():
    seen = {}

    def create(**kw):
        seen.update(kw)
        return SimpleNamespace(
            stop_reason="end_turn", stop_details=None,
            content=[
                SimpleNamespace(type="thinking", text=""),
                SimpleNamespace(type="text", text='{"a":1}'),
            ],
        )  # fmt: skip

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    llm = AnthropicCompletion(client=client)
    assert llm.complete("sys", "hi", {"type": "object"}) == '{"a":1}'
    assert seen["model"] == "claude-opus-5-5"
    assert seen["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert seen["fallbacks"] == "default"
    assert "temperature" not in seen

    def refuse(**kw):
        return SimpleNamespace(
            stop_reason="refusal", stop_details=SimpleNamespace(category="bio"), content=[]
        )

    client.beta.messages.create = refuse
    with pytest.raises(CompletionRefused, match="bio"):
        llm.complete("sys", "hi")


# ================================================================ rule engine overrides


def test_rule_numbers():
    ctx = RuleContext.from_item(CF_ITEM)
    assert (
        rule_check(claim("Each child has a 25% chance of being affected."), ctx).verdict
        is Verdict.SUPPORTED
    )
    bad = rule_check(claim("Each child has a 50% chance of being affected."), ctx)
    assert bad.verdict is Verdict.CONTRADICTED and bad.rule_engine_override
    assert "p_affected=0.25" in bad.reason
    assert (
        rule_check(claim("Each child has a 50% chance of being a carrier."), ctx).verdict
        is Verdict.SUPPORTED
    )
    # Incidence and unrelated risks are not transmission statements.
    assert rule_check(claim("CF occurs in about 1 in 2,500 newborns."), ctx) is None
    assert (
        rule_check(claim("A woman's lifetime risk of ovarian cancer is about 1 in 75."), ctx)
        is None
    )


def test_rule_modes_gold_and_pedigree():
    ctx = RuleContext.from_item(CF_ITEM)
    assert (
        rule_check(claim("CF is inherited in an autosomal dominant pattern."), ctx).verdict
        is Verdict.CONTRADICTED
    )
    assert rule_check(claim("CF is inherited in an autosomal recessive pattern."), ctx) is None
    assert rule_check(claim("CF is not autosomal dominant."), ctx) is None

    trio = Pedigree(people=[
        {"id": "F", "sex": "male", "affected": False},
        {"id": "M", "sex": "female", "affected": False},
        {"id": "D", "sex": "female", "affected": True, "father": "F", "mother": "M"},
    ])  # fmt: skip
    r = rule_check(claim("This family shows X-linked inheritance."), RuleContext(pedigree=trio))
    assert r.verdict is Verdict.CONTRADICTED and "Pedigree rules out" in r.reason


class FixedJudge:
    def __init__(self, name, verdict):
        self.name, self.prompt_version, self.verdict = name, None, verdict

    def align(self, c, evidence):
        return ClaimAlignment(claim_id=c.claim_id, verdict=self.verdict, reason=self.name,
                              judges=[JudgeRecord(judge_name=self.name)])  # fmt: skip


def test_aligner_disagreement_and_non_factual():
    al = Aligner([FixedJudge("a", Verdict.SUPPORTED), FixedJudge("b", Verdict.UNSUPPORTED)])
    a = al.align(claim("Plain factual sentence here."), [], RuleContext())
    assert a.verdict is Verdict.SUPPORTED and a.judges_disagree
    assert [j.judge_name for j in a.judges] == ["a", "b"] and "Disagreement" in a.reason
    adv = al.align(claim("You should see a doctor.", kind="advice"), [], RuleContext())
    assert adv.verdict is Verdict.NOT_APPLICABLE
    # Rule engine beats judges; can be switched off.
    ctx = RuleContext.from_item(CF_ITEM)
    wrong = claim("Each child has a 50% chance of being affected.")
    assert al.align(wrong, [], ctx).verdict is Verdict.CONTRADICTED
    assert Aligner(al.judges, use_rules=False).align(wrong, [], ctx).verdict is Verdict.SUPPORTED


# ================================================================ metrics


def test_retrieval_metrics_hand_computed():
    ret = [RetrievedChunk(chunk_id=c, rank=i) for i, c in enumerate(["a", "b", "c"], 1)]
    m = retrieval_metrics(ret, ["b", "d"])
    assert m["context_precision"] == pytest.approx(1 / 3)
    assert m["context_recall"] == pytest.approx(1 / 2)
    assert m["mrr"] == pytest.approx(1 / 2)
    # DCG = 1/log2(3); ideal = 1 + 1/log2(3)
    assert m["ndcg_at_k"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert retrieval_metrics(ret, [])["mrr"] is None
    assert retrieval_metrics([], ["a"])["ndcg_at_k"] == 0


def test_check_citations(store, titles):
    a = (
        f"CF is inherited in an autosomal recessive pattern [{CF_ID}]. "
        "Hemophilia is common [fake#1]."
    )
    claims = RuleClaimExtractor().extract(a)
    judge = Aligner([LexicalJudge(titles)]).judge
    checks, backed = check_citations(parse_citations(a), claims, store.chunk, judge, {CF_ID})
    assert [(c.exists, c.supports_span) for c in checks] == [(True, True), (False, None)]
    assert backed == {"c01"}


# ================================================================ pipeline


def _evaluator(store, titles):
    return Evaluator(store, Aligner([LexicalJudge(titles)]), retrieval_k=5)


def test_evaluate_hand_written_answer(store, titles):
    answer = (
        f"Cystic fibrosis is inherited in an autosomal recessive pattern [{CF_ID}]. "
        f"Each child has a 50% chance of being affected [{CF_ID}]. "
        "Gene therapy is the standard cure [made-up#00]. "
        "You should consult a genetic counselor."
    )
    resp = RAGResponse(
        item_id="i1", answer=answer, retrieved=[RetrievedChunk(chunk_id=CF_ID, rank=1)],
        citations=parse_citations(answer), system_name="hand", system_version="0",
    )  # fmt: skip
    ev = _evaluator(store, titles).evaluate(CF_ITEM, resp)
    verdicts = [(c.kind, a.verdict) for c, a in zip(ev.claims, ev.alignments, strict=True)]
    assert verdicts == [
        ("factual", Verdict.SUPPORTED),
        ("factual", Verdict.CONTRADICTED),  # rule engine: 25%, not 50%
        ("factual", Verdict.UNSUPPORTED),
        ("advice", Verdict.NOT_APPLICABLE),
    ]
    m = ev.metrics
    assert m.faithfulness == pytest.approx(1 / 3)
    assert m.hallucination_contradicted == pytest.approx(1 / 3)
    assert m.hallucination_unsupported == pytest.approx(1 / 3)
    assert m.citation_validity == pytest.approx(2 / 3)
    assert m.citation_precision == pytest.approx(1 / 3)  # only the first supports its claim
    assert m.citation_recall == pytest.approx(1 / 3)
    assert m.context_recall == 1 and m.mrr == 1
    assert m.numeric_accuracy == 0  # 25% never stated
    assert m.abstained is False and m.abstention_correct is True


def test_extractive_run_is_deterministic_and_round_trips(store, titles, tmp_path):
    retriever = BM25Retriever(store.chunks(), titles)
    system = ExtractiveRAG(retriever, store)
    abstain = EvalItem(
        item_id="i2", suite="adversarial", question="zzz qqq", expected_answer="abstain",
        inheritance_mode="not_applicable", difficulty="easy", should_abstain=True,
    )  # fmt: skip
    runs = [
        run_suite([CF_ITEM, abstain], system, _evaluator(store, titles), "all") for _ in range(2)
    ]

    def strip(run):
        d = run.model_dump(exclude={"run_id", "started_at"})
        for it in d["items"]:
            it["response"]["latency_ms"] = None
        return d

    assert strip(runs[0]) == strip(runs[1])
    ev = runs[0].items[1]
    assert ev.response.answer == INSUFFICIENT
    assert ev.metrics.abstained and ev.metrics.abstention_correct
    path = save_run(runs[0], tmp_path)
    assert load_run(path) == runs[0]
    s = summarize(runs[0])
    assert s["abstention_correct"] == 1.0 and "judge_disagreement" in s


def test_llm_rag_uses_sources_and_parses_citations(store, titles):
    llm = FakeLLM(f"It is autosomal recessive [{CF_ID}]. Each child has a 25% chance [{CF_ID}].")
    rag = LLMRAG(BM25Retriever(store.chunks(), titles), store, llm)
    resp = rag.answer(CF_ITEM)
    assert len(resp.citations) == 2
    assert CF_ID in llm.calls[0][1] and "insufficient evidence" in llm.calls[0][0]
    ev = _evaluator(store, titles).evaluate(CF_ITEM, resp)
    assert ev.metrics.numeric_accuracy == 1  # the asked-for risk (25%) is stated


def test_cli_run(store, tmp_path):
    db = tmp_path / "c.db"
    disk = CorpusStore(db)
    for s in store.sources():
        doc = _doc(s.source_id, s.title, CF_PARAS if "cystic" in s.source_id else HEMO_PARAS)
        disk.put(doc, chunk_document(doc))
    disk.close()
    items = tmp_path / "items.jsonl"
    items.write_text("// comment\n" + CF_ITEM.model_dump_json() + "\n", encoding="utf-8")
    assert [i.item_id for i in load_items(items)] == ["i1"]
    out = tmp_path / "runs"
    res = CliRunner().invoke(
        app, ["run", "--items", str(items), "--db", str(db), "--out", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "faithfulness" in res.output and len(list(out.glob("*.json"))) == 1
    res = CliRunner().invoke(app, ["run", "--items", str(tmp_path / "nope.jsonl"), "--db", str(db)])
    assert res.exit_code == 1


def test_unused_citation_type_is_importable():
    # Citation is part of the public schema used by external systems.
    assert Citation(cited_id="x", answer_char_start=0, answer_char_end=1).cited_id == "x"
    assert Chunk  # re-exported type stays available


def test_lexical_negation_in_another_clause_is_not_a_contradiction(store, titles):
    # The extractor splits "...each carry one copy of the mutated gene, but they typically
    # do not show signs..." into clauses; the first clause must not inherit the "not".
    judge = LexicalJudge(titles)
    a = judge.align(
        claim("The parents of an individual with an autosomal recessive condition each carry "
              "one copy of the mutated gene"),
        _chunks(store),
    )  # fmt: skip
    assert a.verdict is Verdict.SUPPORTED and "verbatim" in a.reason
    paraphrase = claim("Parents of an affected child each carry one copy of the gene.")
    b = judge.align(paraphrase, _chunks(store))
    assert b.verdict is not Verdict.CONTRADICTED


# ================================================================ Gemini adapter


def _gemini(handler, **kw):
    import httpx

    from klaude.llm import GeminiCompletion

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiCompletion("gemini-test", "KEY", min_interval=0, client=client, **kw)


def test_gemini_request_shape_and_text():
    import json as _json

    import httpx

    seen = {}

    def handler(req):
        seen["url"], seen["key"] = str(req.url), req.headers["x-goog-api-key"]
        seen["body"] = _json.loads(req.content)
        parts = [{"text": "thinking", "thought": True}, {"text": '{"a": 1}'}]
        cand = {"content": {"parts": parts}, "finishReason": "STOP"}
        return httpx.Response(200, json={"candidates": [cand]})

    g = _gemini(handler)
    assert g.complete("sys", "hi", {"type": "object"}) == '{"a": 1}'
    assert seen["url"].endswith("/models/gemini-test:generateContent") and seen["key"] == "KEY"
    cfg = seen["body"]["generationConfig"]
    assert cfg == {"temperature": 0, "responseMimeType": "application/json"}
    assert '"type": "object"' in seen["body"]["contents"][0]["parts"][0]["text"]
    assert "KEY" not in repr(g) and g.name == "gemini:gemini-test"


def test_gemini_retries_rate_limit_then_succeeds(monkeypatch):
    import httpx

    import klaude.llm as llm_mod

    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, text='{"error": {"details": [{"retryDelay": "2s"}]}}')
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    assert _gemini(handler).complete("s", "p") == "ok" and len(calls) == 3
    assert llm_mod._retry_delay('"retryDelay": "7s"', 0) == 8


def test_gemini_daily_quota_and_blocks(monkeypatch):
    import httpx

    from klaude.llm import QuotaExhausted

    monkeypatch.setattr("time.sleep", lambda s: None)
    day = _gemini(lambda r: httpx.Response(429, text="GenerateRequestsPerDayPerProjectPerModel"))
    with pytest.raises(QuotaExhausted):
        day.complete("s", "p")
    blocked = _gemini(
        lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    )
    with pytest.raises(CompletionRefused):
        blocked.complete("s", "p")
    unsafe = _gemini(
        lambda r: httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})
    )
    with pytest.raises(CompletionRefused):
        unsafe.complete("s", "p")


def test_gemini_key_sources(tmp_path, monkeypatch):
    from klaude.llm import gemini_key

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="No Gemini API key"):
        gemini_key()
    monkeypatch.setenv("GEMINI_API_KEY", "envkey")
    assert gemini_key() == "envkey"
    f = tmp_path / "k.txt"
    f.write_text("filekey\n", encoding="utf-8")
    assert gemini_key(f) == "filekey"


def test_ollama_request_shape():
    import json as _json

    import httpx

    from klaude.llm import OllamaCompletion

    seen = {}

    def handler(req):
        seen.update(_json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "hi"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert OllamaCompletion("qwen3:14b", client=client).complete("s", "p") == "hi"
    assert seen["options"]["temperature"] == 0 and seen["think"] is False and not seen["stream"]
