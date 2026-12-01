"""Optional read-only FastAPI service for a built LoopScope snapshot."""

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


def create_app(snapshot: Path, site: Path | None = None) -> FastAPI:
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    app = FastAPI(title="LoopScope", version="1.0")
    benchmarks = set(manifest["benchmarks"])
    splits = set(manifest["splits"])

    def asset(*parts: str) -> FileResponse:
        path = snapshot.joinpath(*parts)
        if not path.is_file():
            raise HTTPException(404, "Snapshot asset is missing")
        return FileResponse(path, media_type="application/json")

    def benchmark_exists(name: str) -> None:
        if name not in benchmarks:
            raise HTTPException(404, "Unknown benchmark")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "provenance": manifest["provenance"]}

    @app.get("/api/data/manifest.json")
    def get_manifest() -> FileResponse:
        return asset("manifest.json")

    @app.get("/api/data/benchmarks/{name}.json")
    def get_benchmark(name: str) -> FileResponse:
        benchmark_exists(name)
        return asset("benchmarks", f"{name}.json")

    @app.get("/api/data/cases/{name}/{split}.json")
    def get_cases(name: str, split: str) -> FileResponse:
        benchmark_exists(name)
        if split not in splits:
            raise HTTPException(404, "Unknown split")
        return asset("cases", name, f"{split}.json")

    @app.get("/api/data/activations/{name}.json")
    def get_activations(name: str) -> FileResponse:
        benchmark_exists(name)
        return asset("activations", f"{name}.json")

    if site is not None and (site / "index.html").is_file():
        app.mount("/", StaticFiles(directory=site, html=True), name="loopscope")
    return app


def from_environment() -> FastAPI:
    snapshot = Path(os.environ.get("LOOPSCOPE_DATA", "frontend/public/data"))
    site = Path(os.environ.get("LOOPSCOPE_DIST", "frontend/dist"))
    return create_app(snapshot, site)
