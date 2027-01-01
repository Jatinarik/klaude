"""Offline tests for M2: parsing, chunking, storage, ingest, BM25. No network access."""

from datetime import date

import httpx
import pytest

from klaude.corpus.chunker import chunk_document
from klaude.corpus.document import DocumentBuilder
from klaude.corpus.ingest import ingest
from klaude.corpus.sources import (
    CacheMiss,
    Fetcher,
    NotFound,
    clinvar_gene,
    medlineplus_condition,
    medlineplus_gene,
)
from klaude.corpus.store import CorpusStore
from klaude.retrieval import BM25Retriever, tokenize
from klaude.schemas import Source

CONDITION_HTML = """<html><body><h1>Cystic fibrosis</h1>
<div data-bookmark="description"><h2>Description</h2><section><div class="mp-content">
<p>Cystic fibrosis is an inherited disease characterized by the buildup of
<a href="#">thick, sticky mucus</a> that can damage many organs.</p>
<p>Most people with cystic fibrosis also have digestive problems.</p></div></section></div>
<div data-bookmark="causes"><h2>Causes</h2><section><div class="mp-content">
<p>Mutations in the <i>CFTR</i> gene cause cystic fibrosis.</p></div>
<h3>Learn more about the gene associated with Cystic fibrosis</h3>
<ul class="relatedmp"><li><a href="#">CFTR</a></li></ul></section></div>
<div data-bookmark="inheritance"><h2>Inheritance</h2><section><div class="mp-content">
<p>This condition is inherited in an <a data-alt="Both parents carry one copy"
href="#">autosomal recessive pattern<img alt="camera"/></a>, which means both copies of
the gene in each cell have mutations.</p></div></section></div>
<div data-bookmark="synonyms"><h2>Other Names</h2><ul><li>CF</li></ul></div>
</body></html>"""

GENE_HTML = """<html><body><h1>CFTR gene</h1>
<div data-bookmark="function"><h2>Normal Function</h2><section>
<p>The CFTR gene provides instructions for making a chloride channel.</p></section></div>
<div data-bookmark="conditions"><h2>Health Conditions Related to Genetic Changes</h2>
<section><div class="mp-content"><h3>Cystic fibrosis</h3>
<p>More than 1,000 mutations in the <i>CFTR</i> gene have been identified.</p>
<a class="more-info-link" href="#">More About This Health Condition</a></div></section>
</div></body></html>"""

ESEARCH = {"esearchresult": {"idlist": ["2", "1"]}}
ESUMMARY = {
    "result": {
        "uids": ["2", "1"],
        "1": {
            "accession": "VCV000000007",
            "title": "NM_000492.4(CFTR):c.1521_1523del (p.Phe508del)",
            "germline_classification": {
                "description": "Pathogenic",
                "review_status": "reviewed by expert panel",
                "trait_set": [{"trait_name": "Cystic fibrosis"}, {"trait_name": "not provided"}],
            },
        },
        "2": {
            "accession": "VCV000000002",
            "title": "NM_000492.4(CFTR):c.1A>G",
            "germline_classification": {
                "description": "Pathogenic",
                "review_status": "criteria provided, single submitter",
                "trait_set": [{"trait_name": "Cystic fibrosis"}],
            },
        },
    }
}


def _handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "condition/cystic-fibrosis" in url:
        return httpx.Response(200, text=CONDITION_HTML)
    if "gene/cftr" in url:
        return httpx.Response(200, text=GENE_HTML)
    if "esearch" in url and "CFTR" in url:
        return httpx.Response(200, json=ESEARCH)
    if "esummary" in url:
        return httpx.Response(200, json=ESUMMARY)
    return httpx.Response(404)


@pytest.fixture
def fetcher(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(_handler))
    return Fetcher(tmp_path / "raw", client=client, min_interval={})


def _source(sid="s") -> Source:
    return Source(
        source_id=sid, title="T", url="u", publisher="p", license="l",
        retrieved_on=date(2026, 12, 16),
    )  # fmt: skip


# ---------------------------------------------------------------- parsing


def test_condition_page_keeps_sections_and_drops_navigation(fetcher):
    doc = medlineplus_condition(fetcher, "cystic-fibrosis")
    assert doc.source.title == "Cystic fibrosis"
    assert [s.name for s in doc.sections] == ["description", "causes", "inheritance"]
    assert "Learn more" not in doc.text
    assert "CF\n" not in doc.text  # synonyms block not requested
    assert "autosomal recessive pattern, which means" in doc.text  # link text joined cleanly
    assert "camera" not in doc.text and "Both parents carry" not in doc.text  # no alt text
    assert "Public domain" in doc.source.license


def test_gene_page_splits_conditions_into_subsections(fetcher):
    doc = medlineplus_gene(fetcher, "CFTR")
    names = [s.name for s in doc.sections]
    assert names == ["function", "conditions/cystic-fibrosis"]
    assert "More About This Health Condition" not in doc.text


def test_clinvar_orders_by_review_status_and_filters_traits(fetcher):
    doc = clinvar_gene(fetcher, "CFTR", limit=1)
    assert "VCV000000007" in doc.text  # expert panel beats single submitter
    assert "VCV000000002" not in doc.text
    assert "not provided" not in doc.text


def test_missing_page_raises_not_found_and_is_cached(fetcher, tmp_path):
    with pytest.raises(NotFound):
        medlineplus_condition(fetcher, "no-such-condition")
    offline = Fetcher(tmp_path / "raw", offline=True)
    with pytest.raises(NotFound):  # remembered, no network needed
        medlineplus_condition(offline, "no-such-condition")


def test_offline_uses_cache_and_misses_cleanly(fetcher, tmp_path):
    online = medlineplus_condition(fetcher, "cystic-fibrosis")
    offline = Fetcher(tmp_path / "raw", offline=True)
    assert medlineplus_condition(offline, "cystic-fibrosis") == online
    with pytest.raises(CacheMiss):
        medlineplus_gene(offline, "HBB")


# ---------------------------------------------------------------- chunking


def _doc_with(paragraphs: list[str]):
    b = DocumentBuilder("Title")
    b.section("sec", "Sec")
    for p in paragraphs:
        b.paragraph(p)
    return b.build(_source())


def test_chunks_are_exact_slices_of_document(fetcher):
    doc = medlineplus_condition(fetcher, "cystic-fibrosis")
    chunks = chunk_document(doc)
    assert chunks
    for c in chunks:
        assert doc.text[c.char_start : c.char_end] == c.text


def test_chunks_never_cross_sections(fetcher):
    doc = medlineplus_condition(fetcher, "cystic-fibrosis")
    chunks = chunk_document(doc, max_words=10_000)
    assert len(chunks) == len(doc.sections)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_long_paragraph_splits_on_sentences():
    sentence = "Word " * 29 + "end."
    doc = _doc_with([" ".join([sentence] * 6)])  # 6 sentences x 30 words
    chunks = chunk_document(doc, max_words=70, min_words=10)
    assert [len(c.text.split()) for c in chunks] == [60, 60, 60]
    assert all(c.text.endswith("end.") for c in chunks)


def test_small_trailing_chunk_merges_back():
    doc = _doc_with(["a " * 50, "b " * 50, "tail words"])
    chunks = chunk_document(doc, max_words=60, min_words=5)
    assert len(chunks) == 2
    assert chunks[-1].text.endswith("tail words")


# ---------------------------------------------------------------- store + ingest


def test_store_round_trip_and_rejects_bad_offsets(fetcher):
    store = CorpusStore(":memory:")
    doc = medlineplus_condition(fetcher, "cystic-fibrosis")
    chunks = chunk_document(doc)
    store.put(doc, chunks)
    store.put(doc, chunks)  # idempotent re-ingest
    assert store.stats() == {"sources": 1, "chunks": len(chunks)}
    assert store.chunks() == chunks
    assert store.source(doc.source.source_id) == doc.source
    bad = chunks[0].model_copy(update={"text": "tampered"})
    with pytest.raises(ValueError):
        store.put(doc, [bad])


def test_ingest_reports_skips_without_aborting(fetcher):
    store = CorpusStore(":memory:")
    report = ingest(store, fetcher, conditions=["cystic-fibrosis", "nope"], genes=["CFTR", "XYZ"])
    assert report.documents == 3  # CF condition, CFTR gene, CFTR ClinVar
    assert len(report.skipped) == 3  # nope, gene XYZ, clinvar XYZ
    assert store.stats()["sources"] == 3


# ---------------------------------------------------------------- BM25


def test_tokenize_folds_plurals_and_drops_stopwords():
    assert tokenize("What are the carriers of CFTR?") == ["carrier", "cftr"]


def test_bm25_ranks_relevant_chunk_first_and_is_deterministic(fetcher):
    store = CorpusStore(":memory:")
    ingest(store, fetcher, conditions=["cystic-fibrosis"], genes=["CFTR"])
    titles = {s.source_id: s.title for s in store.sources()}
    r = BM25Retriever(store.chunks(), titles)
    hits = r.retrieve("how is cystic fibrosis inherited autosomal recessive", k=3)
    assert hits[0].chunk_id == "mlp:condition:cystic-fibrosis#inheritance-00"
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits == r.retrieve("how is cystic fibrosis inherited autosomal recessive", k=3)
    assert r.retrieve("zzzz unrelated", k=3) == []


def test_bm25_empty_corpus():
    assert BM25Retriever([]).retrieve("anything") == []
