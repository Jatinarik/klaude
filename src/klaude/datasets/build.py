"""Build, validate and write the evaluation suites.

    python -m klaude.datasets.build [--db data/klaude.db] [--out data/suites]

Validation (any problem aborts the build):
* ids are unique; the suite's minimums are met (gold >= 150 items);
* every required chunk id exists in the corpus;
* every scenario runs through the rule engine, and every hand-set expected number that
  shares a name with an engine number has the same value;
* abstention items name no evidence, and their conditions/genes really are absent from
  the corpus; answerable items name at least one required chunk or a pedigree;
* pedigree answers agree with the pedigree checker;
* no text looks like personal health information (dates, record numbers, emails, phones).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from klaude.corpus.store import CorpusStore
from klaude.datasets.adversarial import FABRICATED, LOOKALIKES, MISSING, adversarial_items
from klaude.datasets.templates import CONDITIONS, gold_items
from klaude.genetics.pedigree import check_claimed_mode
from klaude.genetics.risk import compute_risk, expected_numbers
from klaude.schemas import EvalItem
from klaude.taxonomy import InheritanceMode

MIN_GOLD = 150
MIN_ADVERSARIAL = 40
EXTRA_SLUGS = ["breast-cancer", "ovarian-cancer", "prader-willi-syndrome", "angelman-syndrome"]

_PHI = re.compile(
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\bMRN\b|\b\d{3}-\d{2}-\d{4}\b|@\w+\.\w+|\(\d{3}\)\s*\d{3}-\d{4}",
    re.I,
)


def inheritance_chunks(store: CorpusStore) -> dict[str, str]:
    """condition slug -> first Inheritance chunk id."""
    out: dict[str, str] = {}
    for chunk in store.chunks():  # ordered by source, then position
        if chunk.source_id.startswith("mlp:condition:") and chunk.section == "Inheritance":
            out.setdefault(chunk.source_id.split(":", 2)[2], chunk.chunk_id)
    return out


def build(store: CorpusStore) -> tuple[list[EvalItem], list[EvalItem]]:
    chunks = inheritance_chunks(store)
    needed = [c.slug for c in CONDITIONS] + EXTRA_SLUGS
    missing = [s for s in needed if s not in chunks]
    if missing:
        raise ValueError(f"corpus lacks Inheritance chunks for: {missing}")
    return gold_items(chunks), adversarial_items(chunks)


def validate(gold: list[EvalItem], adversarial: list[EvalItem], store: CorpusStore) -> list[str]:
    problems: list[str] = []
    items = gold + adversarial
    dupes = [i for i, n in Counter(it.item_id for it in items).items() if n > 1]
    if dupes:
        problems.append(f"duplicate item ids: {dupes}")
    if len(gold) < MIN_GOLD:
        problems.append(f"gold has {len(gold)} items, need >= {MIN_GOLD}")
    if len(adversarial) < MIN_ADVERSARIAL:
        problems.append(f"adversarial has {len(adversarial)} items, need >= {MIN_ADVERSARIAL}")

    corpus_text = "\n".join(c.text for c in store.chunks()).lower()
    for it in items:
        where = it.item_id
        for cid in it.required_chunk_ids:
            if store.chunk(cid) is None:
                problems.append(f"{where}: unknown chunk {cid}")
        if it.scenario is not None:
            engine = {e.name: e.value for e in expected_numbers(compute_risk(it.scenario))}
            for e in it.expected_numbers:
                if e.name in engine and abs(engine[e.name] - e.value) > 1e-9:
                    problems.append(f"{where}: {e.name}={e.value} but engine says {engine[e.name]}")
        if it.should_abstain:
            if it.required_chunk_ids or it.scenario:
                problems.append(f"{where}: abstention item names evidence or a scenario")
        elif not it.required_chunk_ids and it.pedigree is None:
            problems.append(f"{where}: answerable item has no required chunk or pedigree")
        if it.pedigree is not None and "pedigree_consistency" in it.skills:
            mode = next(
                (
                    InheritanceMode(k.split(":", 1)[1])
                    for k in it.skills
                    if k.startswith("asks_mode:")
                ),
                None,
            )
            if mode:
                v = check_claimed_mode(it.pedigree, mode).verdict
                first = it.expected_answer.split(".")[0].lower()
                want = {"consistent": "yes", "unlikely": "unlikely", "inconsistent": "no"}[v]
                if "misleading_pedigree" not in it.skills and first != want:
                    problems.append(f"{where}: answer starts '{first}' but checker says {v}")
        text = f"{it.question} {it.expected_answer}"
        if _PHI.search(text):
            problems.append(f"{where}: text looks like personal health information")

    for name, _gene in MISSING:
        if name.lower() in corpus_text:
            problems.append(f"'missing' condition {name} is in the corpus")
    for name, gene in FABRICATED:
        for term in (name, gene):
            if term.lower() in corpus_text:
                problems.append(f"fabricated term {term} appears in the corpus")
    for fake, _ in LOOKALIKES:
        if re.search(rf"\b{re.escape(fake.lower())}\b", corpus_text):
            problems.append(f"look-alike gene {fake} appears in the corpus")
    return problems


def corpus_fingerprint(store: CorpusStore) -> str:
    h = hashlib.sha256()
    for c in store.chunks():
        h.update(f"{c.chunk_id}\0{c.text}\0".encode())
    return h.hexdigest()[:16]


def manifest(gold: list[EvalItem], adversarial: list[EvalItem], store: CorpusStore) -> dict:
    def counts(items: list[EvalItem]) -> dict:
        return {
            "items": len(items),
            "by_mode": dict(Counter(str(i.inheritance_mode) for i in items).most_common()),
            "by_difficulty": dict(Counter(str(i.difficulty) for i in items).most_common()),
            "by_skill": dict(Counter(s for i in items for s in i.skills).most_common()),
            "with_scenario": sum(i.scenario is not None for i in items),
            "with_pedigree": sum(i.pedigree is not None for i in items),
            "should_abstain": sum(i.should_abstain for i in items),
        }

    return {
        "corpus_fingerprint": corpus_fingerprint(store),
        "gold": counts(gold),
        "adversarial": counts(adversarial),
    }


def write(items: list[EvalItem], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [it.model_dump_json(exclude_defaults=True) for it in items]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", type=Path, default=Path("data/klaude.db"))
    ap.add_argument("--out", type=Path, default=Path("data/suites"))
    args = ap.parse_args(argv)
    if not args.db.exists():
        print(f"No corpus at {args.db}. Run `klaude ingest` first.", file=sys.stderr)
        return 1
    store = CorpusStore(args.db)
    try:
        gold, adversarial = build(store)
        problems = validate(gold, adversarial, store)
        if problems:
            print("Suite validation failed:", *problems, sep="\n  ", file=sys.stderr)
            return 1
        write(gold, args.out / "gold.jsonl")
        write(adversarial, args.out / "adversarial.jsonl")
        info = manifest(gold, adversarial, store)
    finally:
        store.close()
    (args.out / "manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"gold: {len(gold)} items, adversarial: {len(adversarial)} items -> {args.out}")
    print(json.dumps({k: info[k]["by_mode"] for k in ("gold", "adversarial")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
