"""Run reports (JSON, self-contained HTML, failures CSV) and run-to-run diffs."""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

from klaude import DISCLAIMER
from klaude.evaluate import failure_counts, load_run, summarize
from klaude.schemas import ItemEvaluation, Run
from klaude.taxonomy import Severity

# Metrics where a lower value is better; all others are better when higher.
LOWER_IS_BETTER = {
    "hallucination_contradicted",
    "hallucination_unsupported",
    "judge_disagreement",
    "failure_rate",
}
HEADLINE = [
    "faithfulness",
    "hallucination_contradicted",
    "hallucination_unsupported",
    "citation_precision",
    "citation_recall",
    "citation_validity",
    "context_recall",
    "mrr",
    "ndcg_at_k",
    "numeric_accuracy",
    "abstention_correct",
    "failure_rate",
]


def find_run(ref: str, runs_dir: Path = Path("data/runs")) -> Path:
    """A run file from a path or a run id (searched recursively under `runs_dir`)."""
    p = Path(ref)
    if p.is_file():
        return p
    hits = sorted(runs_dir.rglob(f"{ref}.json")) if runs_dir.exists() else []
    if not hits:
        raise FileNotFoundError(f"no run {ref!r} (looked for a file and in {runs_dir})")
    return hits[-1]


def _suite(it: ItemEvaluation) -> str:
    return it.item.suite if it.item else "unknown"


def _sub(run: Run, items: list[ItemEvaluation]) -> Run:
    return run.model_copy(update={"items": items})


def _max_severity(it: ItemEvaluation) -> Severity | None:
    return max((f.severity for f in it.failures), key=lambda s: s.rank, default=None)


def breakdown(run: Run, key) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[ItemEvaluation]] = {}
    for it in run.items:
        groups.setdefault(str(key(it)), []).append(it)
    out = {}
    for name, items in sorted(groups.items()):
        s = summarize(_sub(run, items))
        out[name] = {"items": len(items), **{m: s.get(m) for m in HEADLINE}}
    return out


def item_record(it: ItemEvaluation) -> dict[str, Any]:
    sev = _max_severity(it)
    return {
        "item_id": it.item_id,
        "suite": _suite(it),
        "inheritance_mode": str(it.item.inheritance_mode) if it.item else None,
        "difficulty": str(it.item.difficulty) if it.item else None,
        "question": it.item.question if it.item else None,
        "expected_answer": it.item.expected_answer if it.item else None,
        "answer": it.response.answer,
        "metrics": it.metrics.model_dump(),
        "failures": [f.model_dump(mode="json") for f in it.failures],
        "max_severity": str(sev) if sev else None,
    }


def build_report(run: Run) -> dict[str, Any]:
    return {
        "disclaimer": DISCLAIMER,
        "run": {
            "run_id": run.run_id,
            "started_at": run.started_at.isoformat(),
            "suite": run.suite,
            "system": f"{run.system_name} {run.system_version}",
            "judge_config": run.judge_config,
            "seed": run.seed,
            "items": len(run.items),
        },
        "summary": summarize(run),
        "by_suite": breakdown(run, _suite),
        "by_mode": breakdown(run, lambda i: i.item.inheritance_mode if i.item else "unknown"),
        "by_difficulty": breakdown(run, lambda i: i.item.difficulty if i.item else "unknown"),
        "failures": failure_counts(run),
        "items": [item_record(it) for it in run.items],
    }


CSV_FIELDS = [
    "run_id", "item_id", "suite", "failure_index", "primary", "secondary", "severity",
    "root_cause", "evidence_claim_ids", "evidence_citation_ids", "detected_by", "label_reasons",
]  # fmt: skip


def write_failures_csv(run: Run, path: Path) -> int:
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for it in run.items:
            for n, f in enumerate(it.failures):
                w.writerow({
                    "run_id": run.run_id, "item_id": it.item_id, "suite": _suite(it),
                    "failure_index": n, "primary": str(f.primary),
                    "secondary": ";".join(str(s) for s in f.secondary),
                    "severity": str(f.severity), "root_cause": f.root_cause,
                    "evidence_claim_ids": ";".join(f.evidence_claim_ids),
                    "evidence_citation_ids": ";".join(f.evidence_citation_ids),
                    "detected_by": ";".join(f.detected_by),
                    "label_reasons": json.dumps({str(k): v for k, v in f.label_reasons.items()}),
                })  # fmt: skip
                rows += 1
    return rows


# ---------------------------------------------------------------- HTML

_CSS = """
:root{--fg:#1d2330;--muted:#5b6474;--line:#dde1e8;--bg:#fff;--soft:#f5f6f8;
--ok:#1a7f4b;--okbg:#e6f4ec;--bad:#b42318;--badbg:#fdecea;--warn:#8a5a00;--warnbg:#fff4dc;
--na:#5b6474;--nabg:#eef0f3}
*{box-sizing:border-box}body{font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
color:var(--fg);background:var(--bg);margin:0;padding:0 24px 48px;max-width:1180px;margin:auto}
.banner{background:#fff4dc;border:1px solid #f0d48a;color:#6b4700;padding:8px 14px;
border-radius:6px;margin:16px 0;font-weight:600}
h1{font-size:24px;margin:8px 0 2px}h2{font-size:18px;margin:32px 0 8px}
.meta{color:var(--muted);font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:6px 0}
th,td{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{background:var(--soft);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}
.card{border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.card .v{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums}
.card .k{font-size:12px;color:var(--muted)}
details{border:1px solid var(--line);border-radius:8px;margin:6px 0;padding:6px 10px}
summary{cursor:pointer;font-weight:600}
.pill{display:inline-block;border-radius:10px;padding:0 8px;font-size:12px;margin-left:6px}
.sev-critical{background:#b42318;color:#fff}.sev-high{background:var(--badbg);color:var(--bad)}
.sev-medium{background:var(--warnbg);color:var(--warn)}.sev-low{background:var(--nabg);color:var(--na)}
.claim{border-radius:3px;padding:1px 2px}.v-supported{background:var(--okbg)}
.v-contradicted{background:var(--badbg);text-decoration:underline wavy var(--bad)}
.v-unsupported{background:var(--warnbg)}.v-not_applicable{background:var(--nabg)}
.small{font-size:12.5px;color:var(--muted)}pre{white-space:pre-wrap;margin:0}
"""


def _f(v: Any) -> str:
    return "–" if v is None else f"{v:.3f}" if isinstance(v, float) else html.escape(str(v))


def _metric_table(rows: dict[str, dict[str, Any]], cols: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in ["group", "items", *cols])
    body = "".join(
        "<tr><td>"
        + html.escape(name)
        + f"</td><td class=num>{r['items']}</td>"
        + "".join(f"<td class=num>{_f(r.get(c))}</td>" for c in cols)
        + "</tr>"
        for name, r in rows.items()
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def highlight_answer(it: ItemEvaluation) -> str:
    """The answer with each claim wrapped in a span coloured by its verdict."""
    text = it.response.answer
    verdicts = {a.claim_id: a for a in it.alignments}
    out, pos = [], 0
    for c in sorted(it.claims, key=lambda c: c.answer_char_start):
        if c.answer_char_start < pos:
            continue
        a = verdicts[c.claim_id]
        out.append(html.escape(text[pos : c.answer_char_start]))
        tip = html.escape(f"{c.claim_id} {a.verdict}: {a.reason}")
        out.append(
            f'<span class="claim v-{a.verdict.value}" title="{tip}">'
            f"{html.escape(text[c.answer_char_start : c.answer_char_end])}</span>"
        )
        pos = c.answer_char_end
    out.append(html.escape(text[pos:]))
    return "".join(out)


def _item_html(it: ItemEvaluation) -> str:
    sev = _max_severity(it)
    pill = f'<span class="pill sev-{sev.value}">{sev.value}</span>' if sev else ""
    q = html.escape(it.item.question) if it.item else ""
    claims = "".join(
        f"<tr><td>{c.claim_id}</td><td>{c.kind}</td><td>{a.verdict.value}"
        f"{' (rule)' if a.rule_engine_override else ''}</td><td>{html.escape(c.text)}</td>"
        f"<td class=small>{html.escape(a.reason)}<br>{html.escape(', '.join(a.evidence_chunk_ids))}</td></tr>"
        for c, a in zip(it.claims, it.alignments, strict=True)
    )
    cites = "".join(
        f"<tr><td>{html.escape(c.cited_id)}</td><td>{'yes' if c.exists else 'no'}</td>"
        f"<td>{_f(c.supports_span)}</td><td class=small>{html.escape(c.reason)}</td></tr>"
        for c in it.citation_checks
    )
    fails = "".join(
        f"<tr><td><span class='pill sev-{f.severity.value}'>{f.severity.value}</span></td>"
        f"<td>{f.primary.value}</td><td>{html.escape(', '.join(s.value for s in f.secondary))}</td>"
        f"<td class=small>{'<br>'.join(html.escape(f'{k.value}: {v}') for k, v in f.label_reasons.items())}</td></tr>"
        for f in it.failures
    )
    exp = html.escape(it.item.expected_answer) if it.item else ""
    return (
        f"<details><summary>{html.escape(it.item_id)}{pill}</summary>"
        f"<p><b>Question.</b> {q}</p><p><b>Expected.</b> {exp}</p>"
        f"<p><b>Answer.</b> {highlight_answer(it)}</p>"
        f"<table><tr><th>claim</th><th>kind</th><th>verdict</th><th>text</th><th>reason / evidence</th></tr>{claims}</table>"
        + (f"<table><tr><th>citation</th><th>exists</th><th>supports</th><th>reason</th></tr>{cites}</table>" if cites else "")
        + (f"<table><tr><th>severity</th><th>primary</th><th>secondary</th><th>evidence trail</th></tr>{fails}</table>" if fails else "")
        + "</details>"
    )  # fmt: skip


def render_html(run: Run, rep: dict[str, Any]) -> str:
    s = rep["summary"]
    cards = "".join(
        f"<div class=card><div class=v>{_f(s.get(m))}</div><div class=k>{m}</div></div>"
        for m in HEADLINE
    )
    fc = rep["failures"]
    fail_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td class=num>{v}</td>"
        f"<td class=num>{fc['any_label'].get(k, 0)}</td></tr>"
        for k, v in fc["primary"].items()
    )
    sev_rows = "".join(
        f"<tr><td>{k}</td><td class=num>{v}</td></tr>" for k, v in fc["severity"].items()
    )
    order = {"critical": 0, "high": 1, "medium": 2, "low": 3, None: 4}

    def rank(i: ItemEvaluation) -> tuple[int, str]:
        sev = _max_severity(i)
        return (order[sev.value if sev else None], i.item_id)

    items = sorted(run.items, key=rank)
    cols = [
        "faithfulness",
        "hallucination_contradicted",
        "numeric_accuracy",
        "abstention_correct",
        "failure_rate",
    ]
    r = rep["run"]
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Klaude report {html.escape(r['run_id'])}</title><style>{_CSS}</style></head><body>
<div class=banner>{html.escape(DISCLAIMER)}</div>
<h1>Klaude run {html.escape(r['run_id'])}</h1>
<div class=meta>{html.escape(r['system'])} · {r['items']} items · suite {r['suite']} · seed {r['seed']} ·
judges {html.escape(', '.join(r['judge_config'].get('judges', [])))} · {html.escape(r['started_at'])}</div>
<h2>Summary</h2><div class=cards>{cards}</div>
<h2>By suite</h2>{_metric_table(rep['by_suite'], cols)}
<h2>By inheritance mode</h2>{_metric_table(rep['by_mode'], cols)}
<h2>By difficulty</h2>{_metric_table(rep['by_difficulty'], cols)}
<h2>Failures</h2>
<table><tr><th>label</th><th>as primary</th><th>any role</th></tr>{fail_rows}</table>
<table><tr><th>severity</th><th>failures</th></tr>{sev_rows}</table>
<h2>Items</h2><p class=small>Most severe first. Claim colours: green supported, red
contradicted, amber unsupported, grey advice/abstention. Hover a claim for its reason.</p>
{''.join(_item_html(i) for i in items)}
</body></html>"""  # fmt: skip


def write_report(run: Run, out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = build_report(run)
    paths = {
        "json": out_dir / "report.json",
        "html": out_dir / "report.html",
        "csv": out_dir / "failures.csv",
    }
    paths["json"].write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    paths["html"].write_text(render_html(run, rep), encoding="utf-8")
    write_failures_csv(run, paths["csv"])
    return paths


# ---------------------------------------------------------------- diff


def _better(metric: str, delta: float) -> bool:
    return delta < 0 if metric in LOWER_IS_BETTER else delta > 0


def diff_runs(a: Run, b: Run, faith_drop: float = 0.1) -> dict[str, Any]:
    """What changed from run `a` (baseline) to run `b` (candidate)."""
    sa, sb = summarize(a), summarize(b)
    metrics = {}
    for m in HEADLINE:
        va, vb = sa.get(m), sb.get(m)
        delta = None if va is None or vb is None else vb - va
        metrics[m] = {
            "a": va, "b": vb, "delta": delta,
            "direction": None if not delta else ("better" if _better(m, delta) else "worse"),
        }  # fmt: skip

    ia = {i.item_id: i for i in a.items}
    ib = {i.item_id: i for i in b.items}
    regressions, fixes = [], []
    for item_id in sorted(ia.keys() & ib.keys()):
        x, y = ia[item_id], ib[item_id]
        lx = {str(lab) for f in x.failures for lab in [f.primary, *f.secondary]}
        ly = {str(lab) for f in y.failures for lab in [f.primary, *f.secondary]}
        rx = _max_severity(x).rank if x.failures else -1
        ry = _max_severity(y).rank if y.failures else -1
        fx, fy = x.metrics.faithfulness, y.metrics.faithfulness
        reasons = []
        if ly - lx:
            reasons.append(f"new labels: {', '.join(sorted(ly - lx))}")
        if ry > rx:
            reasons.append(f"severity up to {_max_severity(y).value}")
        if fx is not None and fy is not None and fx - fy >= faith_drop:
            reasons.append(f"faithfulness {fx:.2f} -> {fy:.2f}")
        if reasons:
            regressions.append({"item_id": item_id, "reasons": reasons})
        elif lx - ly or ry < rx:
            fixes.append({"item_id": item_id, "resolved": sorted(lx - ly)})

    ca, cb = Counter(), Counter()
    for run, c in ((a, ca), (b, cb)):
        for it in run.items:
            for f in it.failures:
                c[str(f.primary)] += 1
    labels = {k: {"a": ca[k], "b": cb[k], "delta": cb[k] - ca[k]} for k in sorted(ca | cb)}
    return {
        "a": {"run_id": a.run_id, "system": f"{a.system_name} {a.system_version}"},
        "b": {"run_id": b.run_id, "system": f"{b.system_name} {b.system_version}"},
        "items_compared": len(ia.keys() & ib.keys()),
        "only_in_a": sorted(ia.keys() - ib.keys()),
        "only_in_b": sorted(ib.keys() - ia.keys()),
        "metrics": metrics,
        "primary_labels": labels,
        "regressions": regressions,
        "fixes": fixes,
    }


def format_diff(d: dict[str, Any]) -> str:
    lines = [
        f"A: {d['a']['run_id']} ({d['a']['system']})",
        f"B: {d['b']['run_id']} ({d['b']['system']})",
        f"{d['items_compared']} items compared; {len(d['regressions'])} regressed, "
        f"{len(d['fixes'])} improved.",
        "",
        f"{'metric':28} {'A':>8} {'B':>8} {'delta':>8}",
    ]
    for m, v in d["metrics"].items():
        mark = {"better": "  +", "worse": "  -", None: ""}[v["direction"]]
        lines.append(f"{m:28} {_f(v['a']):>8} {_f(v['b']):>8} {_f(v['delta']):>8}{mark}")
    if d["regressions"]:
        lines += ["", "Regressions:"]
        lines += [f"  {r['item_id']}: {'; '.join(r['reasons'])}" for r in d["regressions"][:50]]
    return "\n".join(lines)


def load_for_diff(ref_a: str, ref_b: str, runs_dir: Path) -> tuple[Run, Run]:
    return load_run(find_run(ref_a, runs_dir)), load_run(find_run(ref_b, runs_dir))
