"""Judge calibration: how often does each judge agree with a trusted reference?

References:
* human: verdicts a person filled into a blinded labelling sheet (`export_sheet`);
* rule_engine: claims the deterministic rule engine decided (risk numbers, inheritance
  modes, pedigrees). The aligner records every judge's opinion on those claims, so each
  judge can be scored against ground truth without any labelling.

Reported per judge: n, accuracy, Cohen's kappa and the confusion matrix. Pairwise
agreement between judges is reported too (it measures consistency, not correctness).
"""

from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from typing import Any

from klaude import DISCLAIMER
from klaude.schemas import Run
from klaude.taxonomy import Verdict

LABELS = [Verdict.SUPPORTED, Verdict.CONTRADICTED, Verdict.UNSUPPORTED]
SHEET_FIELDS = [
    "label_id", "item_id", "claim_id", "question", "claim", "evidence",
    "human_verdict", "labeler", "notes",
]  # fmt: skip


# ---------------------------------------------------------------- agreement


def agreement(pairs: list[tuple[Verdict, Verdict]]) -> dict[str, Any]:
    """Reference-vs-judge agreement: accuracy, Cohen's kappa, 3x3 confusion matrix
    (rows = reference, columns = judge)."""
    n = len(pairs)
    matrix = {r.value: {c.value: 0 for c in LABELS} for r in LABELS}
    for ref, got in pairs:
        if ref in LABELS and got in LABELS:
            matrix[ref.value][got.value] += 1
    if n == 0:
        return {"n": 0, "accuracy": None, "kappa": None, "confusion": matrix}
    po = sum(matrix[k.value][k.value] for k in LABELS) / n
    rows = {k.value: sum(matrix[k.value].values()) for k in LABELS}
    cols = {k.value: sum(matrix[r.value][k.value] for r in LABELS) for k in LABELS}
    pe = sum(rows[k.value] * cols[k.value] for k in LABELS) / (n * n)
    # Undefined when both sides use a single class (chance agreement is 1).
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "accuracy": po, "kappa": kappa, "confusion": matrix}


def _judge_verdicts(run: Run) -> dict[tuple[str, str], dict[str, Verdict]]:
    """(item_id, claim_id) -> {judge_name: that judge's verdict} (rule engine excluded)."""
    out: dict[tuple[str, str], dict[str, Verdict]] = defaultdict(dict)
    for it in run.items:
        for a in it.alignments:
            for rec in a.judges:
                if rec.judge_name != "rule_engine" and rec.verdict in LABELS:
                    out[(it.item_id, a.claim_id)].setdefault(rec.judge_name, rec.verdict)
    return out


def rule_reference(run: Run) -> dict[tuple[str, str], Verdict]:
    return {
        (it.item_id, a.claim_id): a.verdict
        for it in run.items
        for a in it.alignments
        if a.rule_engine_override and a.verdict in LABELS
    }


def score(run: Run, reference: dict[tuple[str, str], Verdict]) -> dict[str, Any]:
    judged = _judge_verdicts(run)
    per_judge: dict[str, list[tuple[Verdict, Verdict]]] = defaultdict(list)
    for key, ref in reference.items():
        for judge, got in judged.get(key, {}).items():
            per_judge[judge].append((ref, got))
    return {j: agreement(p) for j, p in sorted(per_judge.items())}


def pairwise(run: Run) -> dict[str, Any]:
    judged = _judge_verdicts(run)
    names = sorted({j for v in judged.values() for j in v})
    out = {}
    for a, b in combinations(names, 2):
        pairs = [(v[a], v[b]) for v in judged.values() if a in v and b in v]
        out[f"{a} vs {b}"] = agreement(pairs)
    return out


# ---------------------------------------------------------------- human labelling


def export_sheet(
    run: Run,
    path: Path,
    chunk_text: Callable[[str], str | None],
    n: int = 60,
    seed: int = 0,
    per_item: int = 2,
) -> int:
    """Write a blinded CSV of factual claims to label. Judge verdicts are not included.

    Sampling spreads across items (at most `per_item` claims each) and over-samples
    claims the judges did not call supported, so disagreements are well represented.
    """
    rng = random.Random(seed)
    verdicts = {(it.item_id, a.claim_id): a.verdict for it in run.items for a in it.alignments}
    pool = []
    for it in run.items:
        claims = [c for c in it.claims if c.kind == "factual"]
        rng.shuffle(claims)
        pool += [(it, c) for c in claims[:per_item]]
    rng.shuffle(pool)
    pool.sort(key=lambda p: verdicts[(p[0].item_id, p[1].claim_id)] is Verdict.SUPPORTED)
    picked = pool[:n]
    rng.shuffle(picked)  # do not leak the ordering

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHEET_FIELDS)
        w.writeheader()
        for i, (it, c) in enumerate(picked, 1):
            ranked = sorted(it.response.retrieved, key=lambda r: r.rank)
            evidence = "\n\n".join(
                f"[{r.chunk_id}] {text}" for r in ranked if (text := chunk_text(r.chunk_id))
            )
            w.writerow({
                "label_id": f"L{i:03d}", "item_id": it.item_id, "claim_id": c.claim_id,
                "question": it.item.question if it.item else "", "claim": c.text,
                "evidence": evidence, "human_verdict": "", "labeler": "", "notes": "",
            })  # fmt: skip
    return len(picked)


def load_labels(path: Path) -> dict[tuple[str, str], Verdict]:
    """Filled-in sheet -> reference verdicts. Blank rows are skipped; anything other than
    supported / contradicted / unsupported is an error."""
    out = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("human_verdict") or "").strip().lower()
            if not v:
                continue
            try:
                verdict = Verdict(v)
            except ValueError:
                raise ValueError(f"{row.get('label_id')}: bad verdict {v!r}") from None
            if verdict not in LABELS:
                raise ValueError(f"{row.get('label_id')}: verdict must be one of {LABELS}")
            out[(row["item_id"], row["claim_id"])] = verdict
    return out


# ---------------------------------------------------------------- report


def calibration_report(run: Run, human: dict[tuple[str, str], Verdict] | None) -> dict[str, Any]:
    ref_rule = rule_reference(run)
    return {
        "disclaimer": DISCLAIMER,
        "run_id": run.run_id,
        "judges": run.judge_config.get("judges", []),
        "rule_engine_reference": {"claims": len(ref_rule), "per_judge": score(run, ref_rule)},
        "human_reference": (
            {
                "claims": len(human),
                "per_judge": score(run, human),
                "meets_minimum": len({k[0] for k in human}) >= 50,
            }
            if human is not None
            else None
        ),  # fmt: skip
        "judge_vs_judge": pairwise(run),
        "uncertainty_flags": sum(a.judges_disagree for it in run.items for a in it.alignments),
    }


def _fmt(v: Any) -> str:
    return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _table(results: dict[str, Any]) -> list[str]:
    if not results:
        return ["_No judge has verdicts on these claims._", ""]
    lines = ["| judge | n | accuracy | kappa |", "|---|---|---|---|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['n']} | {_fmt(r['accuracy'])} | {_fmt(r['kappa'])} |")
    lines.append("")
    for name, r in results.items():
        lines += [f"Confusion for {name} (rows: reference, columns: judge):", "",
                  "| | " + " | ".join(lab.value for lab in LABELS) + " |",
                  "|---|" + "---|" * len(LABELS)]  # fmt: skip
        for ref in LABELS:
            row = r["confusion"][ref.value]
            lines.append(f"| {ref.value} | " + " | ".join(str(row[c.value]) for c in LABELS) + " |")
        lines.append("")
    return lines


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# Judge calibration: run {rep['run_id']}", "", f"> {rep['disclaimer']}", "",
        f"Judges: {', '.join(rep['judges'])}. Claims where judges disagreed (uncertainty "
        f"flags): {rep['uncertainty_flags']}.", "",
        f"## Against the rule engine ({rep['rule_engine_reference']['claims']} claims)", "",
        "Ground truth for risk numbers, inheritance modes and pedigrees only; it says nothing "
        "about how judges do on other claim types.", "",
    ]  # fmt: skip
    lines += _table(rep["rule_engine_reference"]["per_judge"])
    hum = rep["human_reference"]
    lines += ["## Against human labels", ""]
    if hum is None:
        lines += ["No human labels yet. Export a sheet with `klaude calibrate export`, have a "
                  "person with genetics training fill in `human_verdict` for at least 50 "
                  "items, then run `klaude calibrate score --labels <file>`.", ""]  # fmt: skip
    else:
        lines += [f"{hum['claims']} labelled claims; minimum of 50 items "
                  f"{'met' if hum['meets_minimum'] else 'NOT met'}.", ""]  # fmt: skip
        lines += _table(hum["per_judge"])
    lines += [
        "## Judge vs judge",
        "",
        "Agreement between judges (consistency, not correctness).",
        "",
    ]
    pw = rep["judge_vs_judge"]
    if pw:
        lines += ["| pair | n | agreement | kappa |", "|---|---|---|---|"]
        lines += [
            f"| {k} | {v['n']} | {_fmt(v['accuracy'])} | {_fmt(v['kappa'])} |"
            for k, v in pw.items()
        ]
    else:
        lines.append("_Only one judge was used in this run._")
    return "\n".join(lines) + "\n"


def write_calibration(rep: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"json": out_dir / "calibration.json", "md": out_dir / "calibration.md"}
    paths["json"].write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    paths["md"].write_text(render_markdown(rep), encoding="utf-8")
    return paths
