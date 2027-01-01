"""Dashboard: one self-contained HTML file over every saved run (no server, no CDN).

    klaude dashboard            # writes data/dashboard.html
    klaude serve                # optional: FastAPI app that rebuilds it per request

Views: run overview (metric tiles + trend across runs), failure taxonomy (bars with
drill-down to items), per-item view (question -> retrieved chunks -> answer with every
claim marked by verdict -> citations -> rule-engine verdicts -> failures), and a
run-vs-run comparison. Every chart has a table view.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from klaude import DISCLAIMER
from klaude.evaluate import failure_counts, load_run, summarize
from klaude.schemas import ItemEvaluation, Run

TREND = ["faithfulness", "failure_rate", "numeric_accuracy", "context_recall"]
TILES = [
    ("faithfulness", "Grounded claims", True),
    ("hallucination_contradicted", "Contradicted claims", False),
    ("numeric_accuracy", "Numeric accuracy", True),
    ("context_recall", "Context recall", True),
    ("abstention_correct", "Correct abstention", True),
    ("failure_rate", "Items with a failure", False),
]


def _item(it: ItemEvaluation) -> dict[str, Any]:
    al = {a.claim_id: a for a in it.alignments}
    return {
        "id": it.item_id,
        "suite": it.item.suite if it.item else "unknown",
        "mode": str(it.item.inheritance_mode) if it.item else "unknown",
        "diff": str(it.item.difficulty) if it.item else "unknown",
        "q": it.item.question if it.item else "",
        "exp": it.item.expected_answer if it.item else "",
        "ans": it.response.answer,
        "ret": [r.chunk_id for r in sorted(it.response.retrieved, key=lambda r: r.rank)],
        "m": {
            k: getattr(it.metrics, k)
            for k in ("faithfulness", "numeric_accuracy", "context_recall", "abstained")
        },
        "claims": [
            {
                "id": c.claim_id, "s": c.answer_char_start, "e": c.answer_char_end,
                "k": c.kind, "t": c.text, "v": al[c.claim_id].verdict.value,
                "r": al[c.claim_id].reason[:400],
                "ev": al[c.claim_id].evidence_chunk_ids,
                "rule": al[c.claim_id].rule_code,
                "dis": al[c.claim_id].judges_disagree,
            }
            for c in it.claims
        ],
        "cites": [
            {"id": c.cited_id, "ex": c.exists, "sup": c.supports_span, "r": c.reason}
            for c in it.citation_checks
        ],
        "fails": [
            {
                "p": f.primary.value, "sec": [s.value for s in f.secondary],
                "sev": f.severity.value, "rc": f.root_cause,
                "lr": {k.value: v for k, v in f.label_reasons.items()},
                "by": f.detected_by,
            }
            for f in it.failures
        ],
    }  # fmt: skip


def collect(runs_dir: Path, detail: int = 8) -> dict[str, Any]:
    """Summaries for every run; item detail for the `detail` most recent ones."""
    runs: list[Run] = []
    for p in sorted(runs_dir.rglob("*.json")):
        try:
            runs.append(load_run(p))
        except (ValueError, OSError):
            continue  # not a run file (e.g. a diff written next to runs)
    runs.sort(key=lambda r: r.started_at)
    detailed = {r.run_id for r in runs[-detail:]}
    out = []
    for r in runs:
        entry = {
            "id": r.run_id,
            "at": r.started_at.isoformat(timespec="seconds"),
            "system": f"{r.system_name} {r.system_version}",
            "judges": r.judge_config.get("judges", []),
            "n": len(r.items),
            "summary": summarize(r),
            "failures": failure_counts(r),
            "items": [_item(i) for i in r.items] if r.run_id in detailed else None,
        }
        out.append(entry)
    return {"disclaimer": DISCLAIMER, "runs": out, "trend": TREND, "tiles": TILES}


def render(data: dict[str, Any]) -> str:
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    return _TEMPLATE.replace("__DATA__", payload).replace("__DISCLAIMER__", data["disclaimer"])


def write_dashboard(runs_dir: Path, out: Path, detail: int = 8) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(collect(runs_dir, detail)), encoding="utf-8")
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Klaude dashboard</title>
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--ink:#191919;--ink-2:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--ring:rgba(11,11,11,.10);
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;
--good:#0aac23;--good-text:#006c10;--warning:#fbb315;--serious:#f18a59;--critical:#dc3c3d;
--good-bg:#e7f6ea;--crit-bg:#fdeaea;--warn-bg:#fff4d6;--na-bg:#efefef}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
.viz-root{max-width:1200px;margin:0 auto;padding:0 20px 48px}
.banner{margin:16px 0 8px;padding:8px 12px;border-radius:8px;background:var(--warn-bg);
border:1px solid #efd38a;font-weight:600;color:#5c4300}
header h1{font-size:22px;margin:10px 0 0}header .sub{color:var(--ink-2);font-size:13px}
.filters{display:flex;flex-wrap:wrap;gap:12px;align-items:end;margin:14px 0;padding:10px 12px;
background:var(--surface-1);border:1px solid var(--ring);border-radius:10px}
.filters label{display:flex;flex-direction:column;font-size:12px;color:var(--ink-2);gap:2px}
select,input[type=search]{font:inherit;padding:5px 8px;border:1px solid var(--axis);border-radius:6px;background:#fff;color:var(--ink);min-width:150px}
nav{display:flex;gap:4px;margin:6px 0 12px;border-bottom:1px solid var(--grid)}
nav button{font:inherit;border:0;background:none;padding:8px 12px;color:var(--ink-2);cursor:pointer;border-bottom:2px solid transparent}
nav button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--ink);font-weight:600}
nav button:focus-visible,.bar:focus-visible,.row:focus-visible{outline:2px solid var(--series-1);outline-offset:2px}
.card{background:var(--surface-1);border:1px solid var(--ring);border-radius:10px;padding:14px 16px;margin-bottom:14px}
.card h2{font-size:15px;margin:0 0 2px}.card .note{color:var(--ink-2);font-size:12.5px;margin:0 0 8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin-bottom:14px}
.tile{background:var(--surface-1);border:1px solid var(--ring);border-radius:10px;padding:12px 14px}
.tile .k{font-size:12.5px;color:var(--ink-2)}.tile .v{font-size:26px;font-weight:650;margin-top:2px}
.tile .d{font-size:12px;margin-top:2px;color:var(--ink-2)}.d.up{color:var(--good-text)}.d.down{color:var(--critical)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:var(--ink-2);margin:4px 0}
.legend i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:5px;border-radius:1px}
svg text{font:11.5px system-ui,-apple-system,"Segoe UI",sans-serif;fill:var(--ink-2)}
svg .lbl{fill:var(--ink)}
.tip{position:fixed;pointer-events:none;background:#fff;border:1px solid var(--ring);border-radius:8px;
padding:6px 9px;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.10);display:none;z-index:9;max-width:340px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--ink-2);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}
details.tv{margin-top:6px}details.tv summary{cursor:pointer;color:var(--ink-2);font-size:12.5px}
.grid2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}
@media (max-width:860px){.grid2{grid-template-columns:1fr}}
.status{display:inline-flex;align-items:center;gap:6px}.dot{width:9px;height:9px;border-radius:50%}
.list{max-height:520px;overflow:auto;border:1px solid var(--grid);border-radius:8px}
.row{display:flex;justify-content:space-between;gap:8px;padding:7px 10px;border-bottom:1px solid var(--grid);cursor:pointer}
.row:hover,.row[aria-selected=true],tr.link:hover{background:#f3f7fd}tr.link{cursor:pointer}tr.link:focus-visible{outline:2px solid var(--series-1)}.row .id{font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
.sev{font-size:11.5px;border-radius:9px;padding:0 7px;white-space:nowrap}
.sev-critical{background:var(--critical);color:#fff}.sev-high{background:var(--crit-bg);color:#9b1c1c}
.sev-medium{background:var(--warn-bg);color:#6b4b00}.sev-low{background:var(--na-bg);color:var(--ink-2)}
.items{display:grid;grid-template-columns:320px minmax(0,1fr);gap:14px}
@media (max-width:860px){.items{grid-template-columns:1fr}}
.ans{line-height:1.8}.c{border-radius:3px;padding:1px 2px;cursor:help}
.c.supported{background:var(--good-bg)}.c.contradicted{background:var(--crit-bg);text-decoration:underline wavy var(--critical)}
.c.unsupported{background:var(--warn-bg)}.c.not_applicable{background:var(--na-bg)}
.c sup{font-size:10px;font-weight:700;margin-left:1px}
.c.supported sup{color:var(--good-text)}.c.contradicted sup{color:var(--critical)}.c.unsupported sup{color:#8a5a00}
.kv{display:grid;grid-template-columns:120px 1fr;gap:4px 10px;font-size:13px;margin:6px 0}
.kv b{color:var(--ink-2);font-weight:600}.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px}
.empty{color:var(--ink-2);padding:12px}.better{color:var(--good-text)}.worse{color:var(--critical)}
</style></head>
<body><div class="viz-root">
<div class="banner" role="note">__DISCLAIMER__</div>
<header><h1>Klaude: RAG evaluation for hereditary disease Q&amp;A</h1>
<div class="sub" id="sub"></div></header>
<div class="filters" role="group" aria-label="Filters">
 <label>Run<select id="run"></select></label>
 <label id="cmpWrap">Compare with<select id="cmp"></select></label>
 <label>Suite<select id="suite"><option value="">All</option><option>gold</option><option>adversarial</option></select></label>
</div>
<nav role="tablist">
 <button role="tab" data-tab="overview" aria-selected="true">Overview</button>
 <button role="tab" data-tab="failures" aria-selected="false">Failures</button>
 <button role="tab" data-tab="items" aria-selected="false">Items</button>
 <button role="tab" data-tab="compare" aria-selected="false">Compare runs</button>
</nav>
<main id="view"></main>
</div>
<div class="tip" id="tip" role="tooltip"></div>
<script type="application/json" id="data">__DATA__</script>
<script>
(() => {
const D = JSON.parse(document.getElementById('data').textContent);
const RUNS = D.runs;
const SERIES = ['var(--series-1)','var(--series-2)','var(--series-3)','var(--series-4)'];
const NICE = {faithfulness:'Grounded claims',failure_rate:'Items with a failure',numeric_accuracy:'Numeric accuracy',
  context_recall:'Context recall',hallucination_contradicted:'Contradicted claims',hallucination_unsupported:'Unsupported claims',
  citation_precision:'Citation precision',citation_recall:'Citation recall',citation_validity:'Citation validity',
  mrr:'MRR',ndcg_at_k:'nDCG@k',abstention_correct:'Correct abstention',context_precision:'Context precision'};
const LOWER = new Set(['hallucination_contradicted','hallucination_unsupported','failure_rate','judge_disagreement']);
const SEV = {critical:'var(--critical)',high:'var(--serious)',medium:'var(--warning)',low:'#9c9c9c'};
const SEVORDER = ['critical','high','medium','low'];
const VMARK = {supported:'✓',contradicted:'✗',unsupported:'?',not_applicable:'–'};
const st = {tab:'overview', run:RUNS.length-1, cmp:Math.max(0,RUNS.length-2), suite:'', label:null, item:null, q:''};
const $ = (s, el=document) => el.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = v => v == null ? '–' : (v*100).toFixed(1).replace(/\.0$/,'') + '%';
const num = v => v == null ? '–' : (+v).toFixed(3);
const tip = $('#tip');
function showTip(html, x, y){ tip.innerHTML = html; tip.style.display='block';
  const r = tip.getBoundingClientRect(); tip.style.left = Math.min(x+14, innerWidth-r.width-8)+'px'; tip.style.top = Math.max(8, y-r.height-10)+'px'; }
function hideTip(){ tip.style.display='none'; }

function itemsOf(run){ const its = RUNS[run].items || []; return st.suite ? its.filter(i => i.suite === st.suite) : its; }
function mean(xs){ const n = xs.filter(x => typeof x === 'number'); return n.length ? n.reduce((a,b)=>a+b,0)/n.length : null; }
function suiteSummary(run){
  // Whole-run summary from Python; with a suite filter, recompute what the item detail allows.
  const r = RUNS[run]; if (!st.suite || !r.items) return r.summary;
  const its = itemsOf(run), s = {};
  s.faithfulness = mean(its.map(i => i.m.faithfulness));
  s.numeric_accuracy = mean(its.map(i => i.m.numeric_accuracy));
  s.context_recall = mean(its.map(i => i.m.context_recall));
  s.failure_rate = its.length ? its.filter(i => i.fails.length).length / its.length : null;
  const fact = its.flatMap(i => i.claims.filter(c => c.k === 'factual'));
  s.hallucination_contradicted = fact.length ? fact.filter(c => c.v === 'contradicted').length / fact.length : null;
  s.abstention_correct = null; return s;
}

function setupFilters(){
  const opts = RUNS.map((r,i) => `<option value="${i}">${esc(r.id)} · ${esc(r.system)}${r.items ? '' : ' (summary only)'}</option>`).join('');
  $('#run').innerHTML = opts; $('#cmp').innerHTML = opts;
  $('#run').value = st.run; $('#cmp').value = st.cmp;
  $('#run').onchange = e => { st.run = +e.target.value; st.item = null; draw(); };
  $('#cmp').onchange = e => { st.cmp = +e.target.value; draw(); };
  $('#suite').onchange = e => { st.suite = e.target.value; st.item = null; draw(); };
  document.querySelectorAll('nav button').forEach(b => b.onclick = () => { st.tab = b.dataset.tab; draw(); });
}

// ---------------------------------------------------------------- overview
function tiles(){
  const s = suiteSummary(st.run), prev = st.run > 0 ? suiteSummary(st.run-1) : null;
  return '<div class="tiles">' + D.tiles.map(([k, label, up]) => {
    const v = s[k]; let d = '';
    if (prev && prev[k] != null && v != null){
      const delta = v - prev[k]; const good = up ? delta > 0 : delta < 0;
      d = Math.abs(delta) < 0.0005 ? '<div class="d">no change vs previous run</div>' :
        `<div class="d ${good?'up':'down'}">${delta>0?'▲':'▼'} ${pct(Math.abs(delta))} vs previous run (${good?'better':'worse'})</div>`;
    }
    return `<div class="tile"><div class="k">${esc(label)}</div><div class="v">${pct(v)}</div>${d}</div>`;
  }).join('') + '</div>';
}
function trendChart(){
  const W = 760, H = 260, L = 44, R = 150, T = 12, B = 34, n = RUNS.length;
  const x = i => n === 1 ? L + (W-L-R)/2 : L + i*(W-L-R)/(n-1), y = v => T + (1-v)*(H-T-B);
  let g = '';
  for (const t of [0,.25,.5,.75,1]) g += `<line x1="${L}" x2="${W-R}" y1="${y(t)}" y2="${y(t)}" stroke="var(--grid)"/><text x="${L-6}" y="${y(t)+4}" text-anchor="end">${t*100}%</text>`;
  g += `<line x1="${L}" x2="${W-R}" y1="${y(0)}" y2="${y(0)}" stroke="var(--axis)"/>`;
  RUNS.forEach((r,i) => { if (n <= 12 || i % Math.ceil(n/12) === 0) g += `<text x="${x(i)}" y="${H-B+16}" text-anchor="middle">${i+1}</text>`; });
  g += `<text x="${(L+W-R)/2}" y="${H-4}" text-anchor="middle">run (oldest → newest)</text>`;
  const ends = [];
  D.trend.forEach((m, k) => {
    const pts = RUNS.map((r,i) => [i, r.summary[m]]).filter(p => p[1] != null);
    if (pts.length > 1) g += `<path d="${pts.map((p,j)=>(j?'L':'M')+x(p[0])+' '+y(p[1])).join(' ')}" fill="none" stroke="${SERIES[k]}" stroke-width="2" stroke-linejoin="round"/>`;
    pts.forEach(p => g += `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="4" fill="${SERIES[k]}" stroke="#fff" stroke-width="2"/>`);
    if (pts.length) ends.push({m, k, y: y(pts[pts.length-1][1]), x: x(pts[pts.length-1][0])});
  });
  ends.sort((a,b) => a.y - b.y); for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i-1].y < 14) ends[i].y = ends[i-1].y + 14;
  ends.forEach(e => g += `<text class="lbl" x="${e.x+10}" y="${e.y+4}">${esc(NICE[e.m])}</text>`);
  g += `<line id="xh" y1="${T}" y2="${H-B}" stroke="var(--axis)" visibility="hidden"/>`;
  const band = n === 1 ? (W-L-R) : (W-L-R)/(n-1);
  RUNS.forEach((r,i) => g += `<rect class="hit" data-i="${i}" x="${x(i)-band/2}" y="${T}" width="${band}" height="${H-T-B}" fill="transparent"/>`);
  const legend = '<div class="legend">' + D.trend.map((m,k) => `<span><i style="background:${SERIES[k]}"></i>${esc(NICE[m])}</span>`).join('') + '</div>';
  const table = `<details class="tv"><summary>Table view</summary><table><tr><th>#</th><th>run</th>${D.trend.map(m=>`<th>${esc(NICE[m])}</th>`).join('')}</tr>` +
    RUNS.map((r,i) => `<tr><td class="n">${i+1}</td><td class="mono">${esc(r.id)}</td>${D.trend.map(m=>`<td class="n">${pct(r.summary[m])}</td>`).join('')}</tr>`).join('') + '</table></details>';
  return `<div class="card"><h2>Metrics across runs</h2><p class="note">All runs, whole suite. Hover a run for its values.</p>${legend}
    <svg id="trend" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Line chart of four metrics across ${n} runs">${g}</svg>${table}</div>`;
}
function wireTrend(){
  const svg = $('#trend'); if (!svg) return; const xh = $('#xh', svg);
  svg.querySelectorAll('.hit').forEach(h => {
    h.onmousemove = e => { const i = +h.dataset.i, r = RUNS[i], cx = +h.getAttribute('x') + +h.getAttribute('width')/2;
      xh.setAttribute('x1', cx); xh.setAttribute('x2', cx); xh.setAttribute('visibility','visible');
      showTip(`<b>Run ${i+1}</b> <span class="mono">${esc(r.id)}</span><br>${esc(r.system)}<br>` +
        D.trend.map((m,k)=>`<span class="status"><span class="dot" style="background:${SERIES[k]}"></span>${esc(NICE[m])}: <b>${pct(r.summary[m])}</b></span>`).join('<br>'), e.clientX, e.clientY); };
    h.onmouseleave = () => { xh.setAttribute('visibility','hidden'); hideTip(); };
    h.onclick = () => { st.run = +h.dataset.i; $('#run').value = st.run; draw(); };
  });
}
function overview(){
  const r = RUNS[st.run], s = suiteSummary(st.run);
  const rows = Object.keys(NICE).map(k => `<tr><td>${esc(NICE[k])}</td><td class="n">${num(s[k])}</td></tr>`).join('');
  return tiles() + trendChart() + `<div class="card"><h2>All metrics: ${esc(r.id)}</h2>
    <p class="note">${esc(r.system)} · ${r.n} items · judges: ${esc(r.judges.join(', '))}${st.suite ? ' · suite '+esc(st.suite)+' (recomputed from item detail; some metrics need the whole run)' : ''}</p>
    <table><tr><th>metric</th><th>value</th></tr>${rows}</table></div>`;
}

// ---------------------------------------------------------------- failures
function labelCounts(){
  const its = itemsOf(st.run), c = {}, sev = {};
  its.forEach(i => i.fails.forEach(f => { c[f.p] = (c[f.p]||0)+1; sev[f.sev] = (sev[f.sev]||0)+1; }));
  return {c, sev, n: its.length};
}
function failures(){
  if (!RUNS[st.run].items) return '<div class="card empty">This run has summary data only. Pick one of the recent runs.</div>';
  const {c, sev, n} = labelCounts(); const rows = Object.entries(c).sort((a,b)=>b[1]-a[1]);
  if (!rows.length) return '<div class="card empty">No failures in this selection.</div>';
  const W = 760, rowH = 26, L = 210, R = 60, H = rows.length*rowH + 8, max = Math.max(...rows.map(r=>r[1]));
  const xw = v => (W-L-R) * v / max;
  let g = '';
  rows.forEach(([lab, v], i) => {
    const y = 4 + i*rowH, w = Math.max(2, xw(v)), h = 14, yy = y + (rowH-h)/2, rr = Math.min(4, w);
    const sel = st.label === lab;
    g += `<text class="lbl" x="${L-8}" y="${yy+11}" text-anchor="end">${esc(lab.replaceAll('_',' '))}</text>`;
    g += `<path class="bar" tabindex="0" role="button" aria-label="${esc(lab)}: ${v} failures" data-l="${esc(lab)}" data-v="${v}"
      d="M${L} ${yy} h${w-rr} a${rr} ${rr} 0 0 1 ${rr} ${rr} v${h-2*rr} a${rr} ${rr} 0 0 1 -${rr} ${rr} h-${w-rr} Z"
      fill="var(--series-1)" opacity="${st.label && !sel ? .35 : 1}" style="cursor:pointer"/>`;
    g += `<text class="lbl" x="${L+w+6}" y="${yy+11}">${v}</text>`;
  });
  const sevRows = SEVORDER.filter(s => sev[s]).map(s => `<tr><td><span class="status"><span class="dot" style="background:${SEV[s]}"></span>${s}</span></td><td class="n">${sev[s]}</td></tr>`).join('');
  const drill = st.label ? drillList(st.label) : '<p class="note">Select a bar to list the items whose primary failure has that label.</p>';
  return `<div class="card"><h2>Primary failure labels</h2><p class="note">${n} items in this selection. Counts are failures by root-cause label.</p>
    <svg id="bars" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Bar chart of failure counts by label">${g}</svg>
    <details class="tv"><summary>Table view</summary><table><tr><th>label</th><th>failures</th></tr>${rows.map(([l,v])=>`<tr><td>${esc(l)}</td><td class="n">${v}</td></tr>`).join('')}</table></details></div>
    <div class="card"><h2>Severity</h2><p class="note">Highest severity per failure. Wrong recurrence risk and unsafe directives are never below high.</p>
    <table style="max-width:360px"><tr><th>severity</th><th>failures</th></tr>${sevRows}</table></div>
    <div class="card"><h2>${st.label ? 'Items with primary label: '+esc(st.label) : 'Drill-down'}</h2>${drill}</div>`;
}
function drillList(label){
  const its = itemsOf(st.run).filter(i => i.fails.some(f => f.p === label));
  return '<table><tr><th>item</th><th>severity</th><th>root cause</th></tr>' + its.map(i => {
    const f = i.fails.find(f => f.p === label);
    return `<tr class="link" tabindex="0" data-item="${esc(i.id)}"><td class="mono">${esc(i.id)}</td><td><span class="sev sev-${f.sev}">${f.sev}</span></td><td>${esc(f.rc)}</td></tr>`;
  }).join('') + '</table>';
}
function wireFailures(){
  document.querySelectorAll('#bars .bar').forEach(b => {
    const show = e => { const r = b.getBoundingClientRect(); showTip(`<b>${esc(b.dataset.l)}</b><br>${b.dataset.v} failures (primary)`, e.clientX ?? r.right, e.clientY ?? r.top); };
    b.onmousemove = show; b.onfocus = show; b.onmouseleave = hideTip; b.onblur = hideTip;
    const pick = () => { st.label = st.label === b.dataset.l ? null : b.dataset.l; hideTip(); draw(); };
    b.onclick = pick; b.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } };
  });
  wireRows();
}
function wireRows(){
  document.querySelectorAll('tr.link').forEach(r => {
    const go = () => { st.item = r.dataset.item; st.tab = 'items'; draw(); window.scrollTo(0, 0); };
    r.onclick = go; r.onkeydown = e => { if (e.key === 'Enter') go(); };
  });
}

// ---------------------------------------------------------------- items
function maxSev(i){ for (const s of SEVORDER) if (i.fails.some(f => f.sev === s)) return s; return null; }
function answerHtml(i){
  let out = '', pos = 0;
  [...i.claims].sort((a,b)=>a.s-b.s).forEach(c => {
    if (c.s < pos) return;
    out += esc(i.ans.slice(pos, c.s));
    out += `<span class="c ${c.v}" title="${esc(c.id+' · '+c.v+(c.rule?' (rule engine: '+c.rule+')':'')+' · '+c.r)}">${esc(i.ans.slice(c.s, c.e))}<sup>${VMARK[c.v]}</sup></span>`;
    pos = c.e;
  });
  return out + esc(i.ans.slice(pos));
}
function itemDetail(i){
  const claims = i.claims.map(c => `<tr><td class="mono">${c.id}</td><td>${c.k}</td><td>${VMARK[c.v]} ${c.v}${c.rule ? ' <span class="note">(rule: '+c.rule+')</span>' : ''}${c.dis ? ' <span class="note">judges disagree</span>' : ''}</td><td>${esc(c.t)}</td><td class="note">${esc(c.r)}${c.ev.length ? '<br><span class="mono">'+c.ev.map(esc).join('<br>')+'</span>' : ''}</td></tr>`).join('');
  const cites = i.cites.map(c => `<tr><td class="mono">${esc(c.id)}</td><td>${c.ex ? 'yes' : '<b class="worse">no</b>'}</td><td>${c.sup == null ? '–' : c.sup ? 'yes' : '<b class="worse">no</b>'}</td><td class="note">${esc(c.r)}</td></tr>`).join('');
  const fails = i.fails.map(f => `<tr><td><span class="sev sev-${f.sev}">${f.sev}</span></td><td>${esc(f.p)}${f.sec.length ? '<br><span class="note">also: '+f.sec.map(esc).join(', ')+'</span>' : ''}</td><td class="note">${Object.entries(f.lr).map(([k,v]) => '<b>'+esc(k)+'</b>: '+esc(v)).join('<br>')}<br><span class="mono">${esc(f.by.join(', '))}</span></td></tr>`).join('');
  return `<div class="card"><h2 class="mono">${esc(i.id)}</h2>
    <div class="kv"><b>Suite</b><span>${esc(i.suite)} · ${esc(i.mode)} · ${esc(i.diff)}</span>
    <b>Question</b><span>${esc(i.q)}</span><b>Expected</b><span>${esc(i.exp)}</span>
    <b>Retrieved</b><span class="mono">${i.ret.map((r,k)=>(k+1)+'. '+esc(r)).join('<br>')}</span></div>
    <h2 style="margin-top:12px">Answer</h2><p class="note">✓ supported · ✗ contradicted · ? unsupported · – advice/abstention. Hover a claim for its reason.</p>
    <div class="ans">${answerHtml(i)}</div>
    <h2 style="margin-top:12px">Claims</h2><table><tr><th>id</th><th>kind</th><th>verdict</th><th>claim</th><th>reason · evidence</th></tr>${claims}</table>
    ${cites ? '<h2 style="margin-top:12px">Citations</h2><table><tr><th>cited id</th><th>exists</th><th>supports</th><th>reason</th></tr>'+cites+'</table>' : ''}
    <h2 style="margin-top:12px">Failures</h2>${fails ? '<table><tr><th>severity</th><th>label</th><th>evidence trail</th></tr>'+fails+'</table>' : '<p class="note">None.</p>'}</div>`;
}
function items(){
  if (!RUNS[st.run].items) return '<div class="card empty">This run has summary data only. Pick one of the recent runs.</div>';
  const q = st.q.toLowerCase();
  const its = itemsOf(st.run).filter(i => !q || i.id.toLowerCase().includes(q) || i.q.toLowerCase().includes(q));
  const ord = s => s ? SEVORDER.indexOf(s) : 9;
  its.sort((a,b) => ord(maxSev(a)) - ord(maxSev(b)) || a.id.localeCompare(b.id));
  const sel = its.find(i => i.id === st.item) || its[0];
  const list = its.map(i => { const s = maxSev(i); return `<div class="row" tabindex="0" role="option" aria-selected="${sel && i.id===sel.id}" data-item="${esc(i.id)}"><span class="id">${esc(i.id)}</span>${s ? `<span class="sev sev-${s}">${s}</span>` : '<span class="note">ok</span>'}</div>`; }).join('');
  return `<div class="items"><div><input type="search" id="q" placeholder="Search id or question" value="${esc(st.q)}" style="width:100%;margin-bottom:8px">
    <div class="list" role="listbox" aria-label="Items">${list || '<div class="empty">No items.</div>'}</div></div>
    <div>${sel ? itemDetail(sel) : ''}</div></div>`;
}
function wireItems(){
  const q = $('#q'); if (q) q.oninput = e => { st.q = e.target.value; const p = e.target.selectionStart; draw(); const n = $('#q'); n.focus(); n.setSelectionRange(p, p); };
  document.querySelectorAll('.list .row').forEach(r => { const go = () => { st.item = r.dataset.item; draw(); }; r.onclick = go; r.onkeydown = e => { if (e.key === 'Enter') go(); }; });
}

// ---------------------------------------------------------------- compare
function compare(){
  const a = RUNS[st.cmp], b = RUNS[st.run];
  const rows = Object.keys(NICE).map(k => {
    const va = a.summary[k], vb = b.summary[k]; let cls = '', word = '';
    if (va != null && vb != null && Math.abs(vb-va) >= 0.0005){ const better = LOWER.has(k) ? vb < va : vb > va; cls = better ? 'better' : 'worse'; word = better ? '▲ better' : '▼ worse'; }
    return `<tr><td>${esc(NICE[k])}</td><td class="n">${num(va)}</td><td class="n">${num(vb)}</td><td class="n ${cls}">${va!=null&&vb!=null ? (vb-va>=0?'+':'')+(vb-va).toFixed(3) : '–'}</td><td class="${cls}">${word}</td></tr>`;
  }).join('');
  let regs = '';
  if (a.items && b.items){
    const ia = Object.fromEntries(a.items.map(i => [i.id, i]));
    const out = [];
    b.items.forEach(y => { const x = ia[y.id]; if (!x) return;
      const lx = new Set(x.fails.flatMap(f => [f.p, ...f.sec])), ly = new Set(y.fails.flatMap(f => [f.p, ...f.sec]));
      const added = [...ly].filter(l => !lx.has(l)), gone = [...lx].filter(l => !ly.has(l));
      if (added.length || gone.length) out.push({id: y.id, added, gone});
    });
    regs = out.length ? '<table><tr><th>item</th><th>new labels (in the selected run)</th><th>resolved labels</th></tr>' + out.map(r =>
      `<tr class="link" tabindex="0" data-item="${esc(r.id)}"><td class="mono">${esc(r.id)}</td><td class="worse">${r.added.map(esc).join(', ')}</td><td class="better">${r.gone.map(esc).join(', ')}</td></tr>`).join('') + '</table>'
      : '<p class="note">No item changed its failure labels.</p>';
  } else regs = '<p class="note">Item-level comparison needs both runs to have item detail.</p>';
  return `<div class="card"><h2>Compare: ${esc(a.id)} → ${esc(b.id)}</h2><p class="note">Baseline is “Compare with”, candidate is “Run”. Whole-suite metrics.</p>
    <table><tr><th>metric</th><th>baseline</th><th>candidate</th><th>change</th><th></th></tr>${rows}</table></div>
    <div class="card"><h2>Items whose failure labels changed</h2>${regs}</div>`;
}

function draw(){
  document.querySelectorAll('nav button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === st.tab));
  $('#cmpWrap').style.display = st.tab === 'compare' ? '' : 'none';
  const r = RUNS[st.run];
  $('#sub').textContent = RUNS.length ? `${RUNS.length} runs · showing ${r.id} (${r.system}, ${r.n} items)` : 'No runs yet. Run `klaude run` first.';
  if (!RUNS.length){ $('#view').innerHTML = ''; return; }
  const view = {overview, failures, items, compare}[st.tab]();
  $('#view').innerHTML = view;
  if (st.tab === 'overview') wireTrend();
  if (st.tab === 'failures') wireFailures();
  if (st.tab === 'items') wireItems();
  if (st.tab === 'compare') wireRows();
}
if (RUNS.length) setupFilters();
draw();
})();
</script></body></html>"""
