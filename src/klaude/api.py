"""Optional FastAPI app: the dashboard (rebuilt per request) and read-only JSON views of
runs. Install with `pip install -e ".[api]"`, start with `klaude serve`."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from klaude import DISCLAIMER, __version__
from klaude.dashboard import collect, render
from klaude.evaluate import load_run, summarize
from klaude.report import build_report, find_run


def create_app(runs_dir: Path) -> FastAPI:
    app = FastAPI(title="Klaude", version=__version__, description=DISCLAIMER)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return render(collect(runs_dir))

    @app.get("/api/runs")
    def runs() -> list[dict]:
        out = []
        for p in sorted(runs_dir.rglob("*.json")):
            try:
                r = load_run(p)
            except (ValueError, OSError):
                continue
            out.append({"run_id": r.run_id, "started_at": r.started_at, "system": r.system_name,
                        "items": len(r.items), "summary": summarize(r)})  # fmt: skip
        return out

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> dict:
        try:
            return build_report(load_run(find_run(run_id, runs_dir)))
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from None

    return app
