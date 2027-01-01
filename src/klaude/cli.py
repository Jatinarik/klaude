"""Command-line entry point. Commands for later milestones are stubs."""

from __future__ import annotations

from pathlib import Path

import typer

from klaude import DISCLAIMER, __version__

app = typer.Typer(help=f"Klaude RAG evaluation harness. {DISCLAIMER}", no_args_is_help=True)

DEFAULT_DB = Path("data/klaude.db")
DEFAULT_RAW = Path("data/raw")


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo(f"klaude {__version__}")


@app.command()
def ingest(
    db: Path = typer.Option(DEFAULT_DB, help="SQLite corpus file"),
    raw_dir: Path = typer.Option(DEFAULT_RAW, help="Cache of raw downloaded pages"),
    offline: bool = typer.Option(False, help="Use only cached pages; never hit the network"),
    max_words: int = typer.Option(160, help="Maximum words per chunk"),
) -> None:
    """Fetch MedlinePlus Genetics + ClinVar, chunk, and store the corpus."""
    from klaude.corpus.ingest import ingest as run_ingest
    from klaude.corpus.sources import Fetcher
    from klaude.corpus.store import CorpusStore

    store = CorpusStore(db)
    try:
        report = run_ingest(
            store,
            Fetcher(raw_dir, offline=offline),
            max_words=max_words,
            on_progress=lambda msg: typer.echo(f"  {msg}"),
        )
        stats = store.stats()
    finally:
        store.close()
    typer.echo(
        f"Ingested {report.documents} documents, {report.chunks} chunks "
        f"(store now: {stats['sources']} sources, {stats['chunks']} chunks)."
    )
    for s in report.skipped:
        typer.echo(f"  skipped {s}", err=True)


@app.command()
def search(
    query: str,
    k: int = typer.Option(5, "-k", help="Number of chunks to return"),
    db: Path = typer.Option(DEFAULT_DB, help="SQLite corpus file"),
) -> None:
    """Query the corpus with the baseline BM25 retriever."""
    from klaude.corpus.store import CorpusStore
    from klaude.retrieval import BM25Retriever

    if not db.exists():
        typer.echo(f"No corpus at {db}. Run `klaude ingest` first.", err=True)
        raise typer.Exit(code=1)
    store = CorpusStore(db)
    try:
        titles = {s.source_id: s.title for s in store.sources()}
        retriever = BM25Retriever(store.chunks(), titles)
        for hit in retriever.retrieve(query, k):
            chunk = store.chunk(hit.chunk_id)
            assert chunk is not None
            snippet = chunk.text[:160].replace("\n", " ")
            typer.echo(f"{hit.rank}. [{hit.score:.2f}] {hit.chunk_id}\n   {snippet}...")
    finally:
        store.close()


DEFAULT_SUITES = Path("data/suites")
DEFAULT_RUNS = Path("data/runs")
DEFAULT_LLM_CACHE = Path("data/llm_cache")


@app.command()
def run(
    suite: str = typer.Option("gold", help=f"gold | adversarial | all (reads {DEFAULT_SUITES})"),
    items: Path | None = typer.Option(None, help="JSONL items file; overrides --suite"),
    system: str = typer.Option("extractive", help="extractive | llm | faulty (planted errors)"),
    judges: str = typer.Option(
        "lexical", help="Comma list, primary first: lexical, nli, llm (e.g. llm,nli)"
    ),
    provider: str = typer.Option("anthropic", help="anthropic | gemini | ollama (local)"),
    model: str | None = typer.Option(
        None,
        help="Model for --system llm / --judges llm (anthropic default: claude-opus-5-5; "
        "gemini: required, see `klaude llm-models`)",
    ),
    gemini_key_file: Path | None = typer.Option(
        None, help="File containing only a Gemini API key (else GEMINI_API_KEY)"
    ),
    k: int = typer.Option(5, help="Chunks retrieved per question"),
    seed: int = typer.Option(0, help="Recorded with the run"),
    db: Path = typer.Option(DEFAULT_DB, help="SQLite corpus file"),
    out: Path = typer.Option(DEFAULT_RUNS, help="Directory for run JSON"),
    llm_cache: Path = typer.Option(DEFAULT_LLM_CACHE, help="Cache of LLM responses"),
    llm_failures: bool = typer.Option(
        False, help="Also ask the LLM for overgeneralization / unsafe / conflicting-source labels"
    ),
) -> None:
    """Answer every item with the system under test, then score it."""
    from klaude.align import Aligner
    from klaude.corpus.store import CorpusStore
    from klaude.evaluate import (
        Evaluator,
        failure_counts,
        load_items,
        run_suite,
        save_run,
        summarize,
    )
    from klaude.failures import FailureClassifier, LLMFailureAugmenter
    from klaude.judges import LexicalJudge, LLMJudge, NLIJudge
    from klaude.llm import AnthropicCompletion, CachedCompletion
    from klaude.retrieval import BM25Retriever
    from klaude.systems import LLMRAG, ExtractiveRAG, FaultInjectingRAG

    if not db.exists():
        typer.echo(f"No corpus at {db}. Run `klaude ingest` first.", err=True)
        raise typer.Exit(code=1)
    if items is None:
        names = ["gold", "adversarial"] if suite == "all" else [suite]
        paths = [DEFAULT_SUITES / f"{n}.jsonl" for n in names]
    else:
        paths = [items]
    missing = [p for p in paths if not p.exists()]
    if missing:
        typer.echo(f"Items file not found: {', '.join(map(str, missing))}", err=True)
        raise typer.Exit(code=1)
    eval_items = [it for p in paths for it in load_items(p)]

    llm = None

    def get_llm():
        nonlocal llm
        if llm is None:
            if provider == "gemini":
                from klaude.llm import GeminiCompletion, gemini_key

                if not model:
                    raise typer.BadParameter(
                        "choose one with `klaude llm-models`", param_hint="--model"
                    )
                inner = GeminiCompletion(model, gemini_key(gemini_key_file))
            elif provider == "ollama":
                from klaude.llm import OllamaCompletion

                if not model:
                    raise typer.BadParameter(
                        "name a local model, e.g. qwen3:14b", param_hint="--model"
                    )
                inner = OllamaCompletion(model)
            elif provider == "anthropic":
                inner = AnthropicCompletion(model=model or "claude-opus-5-5")
            else:
                raise typer.BadParameter(f"unknown provider {provider!r}", param_hint="--provider")
            llm = CachedCompletion(inner, llm_cache)
        return llm

    store = CorpusStore(db)
    try:
        titles = {s.source_id: s.title for s in store.sources()}
        retriever = BM25Retriever(store.chunks(), titles)
        judge_objs = []
        for name in [j.strip() for j in judges.split(",") if j.strip()]:
            if name == "lexical":
                judge_objs.append(LexicalJudge(titles))
            elif name == "nli":
                judge_objs.append(NLIJudge())
            elif name == "llm":
                judge_objs.append(LLMJudge(get_llm()))
            else:
                raise typer.BadParameter(f"unknown judge {name!r}", param_hint="--judges")
        if system == "extractive":
            sut = ExtractiveRAG(retriever, store, k=k)
        elif system == "faulty":
            sut = FaultInjectingRAG(ExtractiveRAG(retriever, store, k=k), seed=seed)
        elif system == "llm":
            sut = LLMRAG(retriever, store, get_llm(), k=k)
        else:
            raise typer.BadParameter(f"unknown system {system!r}", param_hint="--system")

        augmenters = [LLMFailureAugmenter(get_llm())] if llm_failures else []
        evaluator = Evaluator(
            store,
            Aligner(judge_objs),
            retrieval_k=k,
            classifier=FailureClassifier(titles, augmenters, get_chunk=store.chunk),
        )
        from klaude.llm import QuotaExhausted

        try:
            result = run_suite(eval_items, sut, evaluator, suite if items is None else "all", seed)
        except QuotaExhausted as e:
            done = f" ({llm.misses} new calls cached)" if llm is not None else ""
            typer.echo(f"Stopped: {e}{done}. Rerun the same command later; cached calls "
                       "are reused, so it resumes where it stopped.", err=True)  # fmt: skip
            raise typer.Exit(code=4) from None
        path = save_run(result, out)
    finally:
        store.close()

    typer.echo(f"{DISCLAIMER}\nRun {result.run_id}: {len(result.items)} items -> {path}")
    for key, val in summarize(result).items():
        typer.echo(f"  {key:28} {'-' if val is None else f'{val:.3f}'}")
    counts = failure_counts(result)
    if counts["primary"]:
        typer.echo("Failures (primary label):")
        for label, n in counts["primary"].items():
            typer.echo(f"  {label:32} {n}")
        typer.echo("  by severity: " + ", ".join(f"{k} {v}" for k, v in counts["severity"].items()))
        for it in result.items:
            for f in it.failures:
                typer.echo(f"  [{f.severity}] {it.item_id}: {f.root_cause[:160]}")
    if llm is not None:
        typer.echo(f"  LLM cache: {llm.hits} hits, {llm.misses} new calls")


@app.command("llm-models")
def llm_models(
    provider: str = typer.Option("gemini", help="Only gemini is listed this way"),
    gemini_key_file: Path | None = typer.Option(None),
    contains: str = typer.Option("", help="Only show names containing this text"),
) -> None:
    """List the models your Gemini key can use (a free metadata call)."""
    from klaude.llm import gemini_key, gemini_models

    if provider != "gemini":
        typer.echo("For Anthropic, use the model ids in the README.", err=True)
        raise typer.Exit(code=1)
    for name in gemini_models(gemini_key(gemini_key_file)):
        if contains in name:
            typer.echo(name)


@app.command()
def report(
    run_ref: str = typer.Option(..., "--run", help="Run id or path to a run JSON file"),
    out: Path | None = typer.Option(None, help="Output directory (default: data/reports/<run>)"),
    runs_dir: Path = typer.Option(DEFAULT_RUNS, help="Where to look up run ids"),
) -> None:
    """Write report.json, report.html and failures.csv for a run."""
    from klaude.evaluate import load_run
    from klaude.report import find_run, write_report

    try:
        path = find_run(run_ref, runs_dir)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    run_obj = load_run(path)
    paths = write_report(run_obj, out or Path("data/reports") / run_obj.run_id)
    for kind, p in paths.items():
        typer.echo(f"{kind:5} {p}")


@app.command()
def diff(
    run_a: str = typer.Argument(..., help="Baseline run id or path"),
    run_b: str = typer.Argument(..., help="Candidate run id or path"),
    out: Path | None = typer.Option(None, help="Also write the diff as JSON here"),
    runs_dir: Path = typer.Option(DEFAULT_RUNS, help="Where to look up run ids"),
    fail_on_regression: bool = typer.Option(
        False, help="Exit with code 3 if any item regressed (for CI)"
    ),
) -> None:
    """Compare two runs: metric deltas, regressed items, resolved failures."""
    import json

    from klaude.report import diff_runs, format_diff, load_for_diff

    try:
        a, b = load_for_diff(run_a, run_b, runs_dir)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    d = diff_runs(a, b)
    typer.echo(format_diff(d))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")
        typer.echo(f"\nWrote {out}")
    if fail_on_regression and d["regressions"]:
        raise typer.Exit(code=3)


@app.command()
def dashboard(
    runs_dir: Path = typer.Option(DEFAULT_RUNS, help="Directory of run JSON files"),
    out: Path = typer.Option(Path("data/dashboard.html")),
    detail: int = typer.Option(8, help="Most recent runs to include with item detail"),
) -> None:
    """Write a self-contained HTML dashboard over every saved run."""
    from klaude.dashboard import write_dashboard

    path = write_dashboard(runs_dir, out, detail)
    typer.echo(f"Wrote {path} ({path.stat().st_size // 1024} KB). Open it in a browser.")


@app.command()
def serve(
    runs_dir: Path = typer.Option(DEFAULT_RUNS),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Serve the dashboard and a small JSON API (needs: pip install -e ".[api]")."""
    try:
        import uvicorn

        from klaude.api import create_app
    except ImportError:
        typer.echo('Install the API extra first: uv pip install -e ".[api]"', err=True)
        raise typer.Exit(code=1) from None
    uvicorn.run(create_app(runs_dir), host=host, port=port)


calibrate_app = typer.Typer(help="Judge calibration against the rule engine or human labels.")
app.add_typer(calibrate_app, name="calibrate")


@calibrate_app.command("export")
def calibrate_export(
    run_ref: str = typer.Option(..., "--run", help="Run id or path"),
    n: int = typer.Option(60, help="Claims to sample (spec minimum: 50 items)"),
    seed: int = typer.Option(0),
    out: Path = typer.Option(Path("data/calibration/labels.csv")),
    db: Path = typer.Option(DEFAULT_DB, help="Corpus, for the evidence text"),
    runs_dir: Path = typer.Option(DEFAULT_RUNS),
) -> None:
    """Write a blinded labelling sheet (no judge verdicts) for a person to fill in."""
    from klaude.calibrate import export_sheet
    from klaude.corpus.store import CorpusStore
    from klaude.evaluate import load_run
    from klaude.report import find_run

    run_obj = load_run(find_run(run_ref, runs_dir))
    store = CorpusStore(db)
    try:
        count = export_sheet(
            run_obj, out, lambda cid: c.text if (c := store.chunk(cid)) else None, n, seed
        )
    finally:
        store.close()
    typer.echo(f"Wrote {count} claims to {out}. Fill in human_verdict "
               "(supported / contradicted / unsupported) for each row.")  # fmt: skip


@calibrate_app.command("score")
def calibrate_score(
    run_ref: str = typer.Option(..., "--run", help="Run id or path"),
    labels: Path | None = typer.Option(None, help="Filled-in labelling sheet"),
    out: Path | None = typer.Option(None, help="Default: data/calibration/<run>"),
    runs_dir: Path = typer.Option(DEFAULT_RUNS),
) -> None:
    """Score each judge against the rule engine and, if given, human labels."""
    from klaude.calibrate import calibration_report, load_labels, write_calibration
    from klaude.evaluate import load_run
    from klaude.report import find_run

    run_obj = load_run(find_run(run_ref, runs_dir))
    human = load_labels(labels) if labels else None
    rep = calibration_report(run_obj, human)
    paths = write_calibration(rep, out or Path("data/calibration") / run_obj.run_id)
    typer.echo(paths["md"].read_text(encoding="utf-8"))
    typer.echo(f"Wrote {paths['md']} and {paths['json']}")


if __name__ == "__main__":
    app()
