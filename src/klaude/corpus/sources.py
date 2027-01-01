"""Fetch and parse the two licensed sources: MedlinePlus Genetics and ClinVar.

Both are U.S. government works (NLM / NCBI) and in the public domain. Every raw response
is cached on disk with its retrieval date, so a corpus can be rebuilt offline and stays
reproducible.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlparse

import httpx
from bs4 import BeautifulSoup, Tag

from klaude.corpus.document import Document, DocumentBuilder
from klaude.schemas import Source

USER_AGENT = "klaude-corpus-builder/0.1 (research RAG evaluation; non-commercial)"

MEDLINEPLUS_PUBLISHER = "MedlinePlus Genetics, U.S. National Library of Medicine"
MEDLINEPLUS_LICENSE = (
    "Public domain (U.S. Government work); credit: Courtesy of MedlinePlus from the "
    "National Library of Medicine. https://medlineplus.gov/about/using/usingcontent/"
)
CLINVAR_PUBLISHER = "ClinVar, National Center for Biotechnology Information"
CLINVAR_LICENSE = "Public domain (NCBI); https://www.ncbi.nlm.nih.gov/home/about/policies/"

# Seconds between requests per host. NCBI allows 3/s without a key; NLM asks <=85/min.
MIN_INTERVAL = {"medlineplus.gov": 0.8, "eutils.ncbi.nlm.nih.gov": 0.4}

CONDITION_SECTIONS = ["description", "frequency", "causes", "inheritance"]
GENE_SECTIONS = ["function", "conditions"]


class NotFound(Exception):
    pass


class CacheMiss(Exception):
    pass


@dataclass
class Fetched:
    text: str
    retrieved_on: date


class Fetcher:
    """HTTP GET with an on-disk cache and per-host rate limiting."""

    def __init__(
        self,
        cache_dir: Path,
        offline: bool = False,
        client: httpx.Client | None = None,
        min_interval: dict[str, float] | None = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.offline = offline
        self.client = client or httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
        )
        self.min_interval = MIN_INTERVAL if min_interval is None else min_interval
        self._last: dict[str, float] = {}

    def _paths(self, key: str) -> tuple[Path, Path]:
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", key)
        return self.cache_dir / safe, self.cache_dir / f"{safe}.meta.json"

    def get(self, url: str, key: str) -> Fetched:
        body_path, meta_path = self._paths(key)
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") == 404:
                raise NotFound(url)
            return Fetched(
                body_path.read_text(encoding="utf-8"),
                date.fromisoformat(meta["retrieved_on"]),
            )
        if self.offline:
            raise CacheMiss(url)

        host = urlparse(url).hostname or ""
        wait = self.min_interval.get(host, 0) - (time.monotonic() - self._last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        resp = self.client.get(url)
        self._last[host] = time.monotonic()

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        today = date.today()
        meta = {"url": url, "status": resp.status_code, "retrieved_on": today.isoformat()}
        if resp.status_code == 404:
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            raise NotFound(url)
        resp.raise_for_status()
        body_path.write_text(resp.text, encoding="utf-8")
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        return Fetched(resp.text, today)


# ---------------------------------------------------------------- MedlinePlus


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def parse_medlineplus(html: str, bookmarks: list[str]) -> tuple[str, DocumentBuilder]:
    """Turn a MedlinePlus Genetics page into a DocumentBuilder.

    Each `data-bookmark` block becomes a section; an <h3> inside a block starts a
    subsection (gene pages list one per related condition). Navigation lists
    ("Learn more about the gene...") are dropped.
    """
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    if h1 is None:
        raise ValueError("page has no <h1>")
    title = _clean(h1.get_text())
    builder = DocumentBuilder(title)

    for key in bookmarks:
        block = soup.find(attrs={"data-bookmark": key})
        if not isinstance(block, Tag):
            continue
        h2 = block.find("h2")
        heading = _clean(h2.get_text()) if h2 else key.title()
        open_section: str | None = None
        for el in block.find_all(["h3", "p", "li"]):
            if el.find_parent(class_="relatedmp") or el.find_parent(["p", "li"]):
                continue
            text = _clean(el.get_text())
            if not text:
                continue
            if el.name == "h3":
                if text.lower().startswith("learn more"):
                    continue
                open_section = f"{key}/{_slug(text)}"
                builder.section(open_section, f"{heading}: {text}")
                continue
            if open_section is None:
                open_section = key
                builder.section(key, heading)
            builder.paragraph(text)
    return title, builder


def medlineplus_condition(fetcher: Fetcher, slug: str) -> Document:
    url = f"https://medlineplus.gov/genetics/condition/{slug}/"
    got = fetcher.get(url, f"mlp-condition-{slug}.html")
    title, builder = parse_medlineplus(got.text, CONDITION_SECTIONS)
    return builder.build(
        Source(
            source_id=f"mlp:condition:{slug}",
            title=title,
            url=url,
            publisher=MEDLINEPLUS_PUBLISHER,
            license=MEDLINEPLUS_LICENSE,
            retrieved_on=got.retrieved_on,
        )
    )


def medlineplus_gene(fetcher: Fetcher, symbol: str) -> Document:
    url = f"https://medlineplus.gov/genetics/gene/{symbol.lower()}/"
    got = fetcher.get(url, f"mlp-gene-{symbol}.html")
    title, builder = parse_medlineplus(got.text, GENE_SECTIONS)
    return builder.build(
        Source(
            source_id=f"mlp:gene:{symbol}",
            title=f"{symbol} gene: {title}" if symbol not in title else title,
            url=url,
            publisher=MEDLINEPLUS_PUBLISHER,
            license=MEDLINEPLUS_LICENSE,
            retrieved_on=got.retrieved_on,
        )
    )


# ---------------------------------------------------------------- ClinVar

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PATHOGENIC = {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
REVIEW_RANK = {
    "practice guideline": 4,
    "reviewed by expert panel": 3,
    "criteria provided, multiple submitters, no conflicts": 2,
    "criteria provided, single submitter": 1,
}


# ESearch returns newest records first, so ask for the strongest review tiers first.
REVIEW_TIERS = [
    ("expert", '("practice guideline"[rvst] OR "reviewed by expert panel"[rvst])'),
    ("multi", '"criteria provided, multiple submitters, no conflicts"[rvst]'),
    ("any", None),
]


def clinvar_gene(fetcher: Fetcher, gene: str, limit: int) -> Document:
    """The best-reviewed pathogenic single-gene variants for `gene`, one paragraph each.

    ClinVar records are structured, so the paragraph text is rendered from fields
    (accession, classification, review status, traits) rather than copied prose.
    """
    base = f"{gene}[gene] AND clinsig_pathogenic[prop] AND single_gene[prop]"
    want = limit * 2  # headroom for records dropped below (e.g. conflicting)
    ids: list[str] = []
    for tier, extra in REVIEW_TIERS:
        if len(ids) >= want:
            break
        term = f"{base} AND {extra}" if extra else base
        search = fetcher.get(
            f"{EUTILS}/esearch.fcgi?db=clinvar&retmode=json&retmax={want}&term={quote(term)}",
            f"clinvar-esearch-{gene}-{tier}.json",
        )
        for uid in json.loads(search.text)["esearchresult"]["idlist"]:
            if uid not in ids:
                ids.append(uid)
    if not ids:
        raise NotFound(f"no pathogenic ClinVar variants for {gene}")
    summary = fetcher.get(
        f"{EUTILS}/esummary.fcgi?db=clinvar&retmode=json&id={','.join(ids)}",
        f"clinvar-esummary-{gene}.json",
    )
    result = json.loads(summary.text)["result"]

    records = []
    for uid in result.get("uids", []):
        rec = result[uid]
        cls = rec.get("germline_classification") or {}
        if cls.get("description") not in PATHOGENIC:
            continue
        traits = sorted(
            {
                t["trait_name"]
                for t in cls.get("trait_set", [])
                if t.get("trait_name") and t["trait_name"].lower() != "not provided"
            }
        )
        status = cls.get("review_status", "")
        records.append((REVIEW_RANK.get(status, 0), rec["accession"], rec, cls, traits))
    records.sort(key=lambda r: (-r[0], r[1]))

    builder = DocumentBuilder(f"ClinVar pathogenic variants in {gene}")
    builder.section("variants", f"Pathogenic {gene} variants (ClinVar)")
    for _, accession, rec, cls, traits in records[:limit]:
        builder.paragraph(
            f"ClinVar variation {accession} ({rec['title']}) in the {gene} gene has a "
            f"germline classification of {cls['description']} "
            f"(review status: {cls.get('review_status') or 'not stated'}). "
            f"Associated condition(s): {'; '.join(traits) or 'not specified'}."
        )
    doc = builder.build(
        Source(
            source_id=f"clinvar:gene:{gene}",
            title=f"ClinVar pathogenic variants in {gene}",
            url=f"https://www.ncbi.nlm.nih.gov/clinvar/?term={quote(gene + '[gene]')}",
            publisher=CLINVAR_PUBLISHER,
            license=CLINVAR_LICENSE,
            retrieved_on=summary.retrieved_on,
        )
    )
    if not doc.sections:
        raise NotFound(f"no usable pathogenic ClinVar records for {gene}")
    return doc
