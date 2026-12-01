import asyncio
import json
from pathlib import Path

import pytest

from looplab.snapshot import build_projection, build_snapshot, validation_rule

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "results" / "phase2-m5"
SNAPSHOT = REPO / "frontend" / "public" / "data"


def test_pca_centers_states_and_reports_explained_variance() -> None:
    rows = [
        {"seed": 42, "sample_id": "case", "application": depth, "query_state": vector}
        for depth, vector in enumerate(([-2, 1], [0, 1], [2, 1]), 1)
    ]
    result = build_projection(rows)
    assert result["explained_variance_ratio"] == [1, 0]
    assert [point["x"] for point in result["points"]] == [-2, 0, 2]
    assert [point["y"] for point in result["points"]] == [0, 0, 0]
    assert build_projection(rows[:1])["points"][0]["x"] == 0


def test_rule_chooses_the_shallowest_depth_within_tolerance_using_validation() -> None:
    rows = [
        {
            "model": "looped",
            "split": split,
            "difficulty": 2,
            "applications": depth,
            "correct": correct,
            "count": 100,
        }
        for split, depth, correct in (
            ("validation", 1, 48),
            ("validation", 2, 50),
            ("test_id", 1, 0),
            ("test_id", 2, 100),
        )
    ]
    assert validation_rule(rows, [1, 2])[0]["applications"] == 1


def test_snapshot_preserves_the_measured_predictions_and_policy_fallback() -> None:
    bundle = build_snapshot(SOURCE)
    manifest = bundle["manifest.json"]
    assert manifest["provenance"] == "measured"
    assert manifest["tables"]["predictions.parquet"] == sum(
        len(data["cases"]) * len(data["columns"])
        for path, data in bundle.items()
        if path.startswith("cases/")
    )
    for name in manifest["benchmarks"]:
        bench = bundle[f"benchmarks/{name}.json"]
        projection = bundle[f"activations/{name}.json"]
        assert sum(projection["explained_variance_ratio"]) <= 1.00000001
        held_out = next(
            row
            for row in bench["policies"]["results"]
            if row["policy"] == "validation_rule"
            and row["seed"] is None
            and row["split"] == "test_difficulty"
        )
        assert held_out["mean_applications"] == bench["policies"]["fallback"]
    # JSON normalizes tuples and integer keys to their browser representations.
    assert json.loads((SNAPSHOT / "manifest.json").read_text()) == manifest
    assert json.loads(
        (SNAPSHOT / "benchmarks/arithmetic_chain.json").read_text()
    ) == json.loads(json.dumps(bundle["benchmarks/arithmetic_chain.json"]))


def test_fastapi_serves_the_same_snapshot_and_rejects_unknown_filters() -> None:
    pytest.importorskip("fastapi")
    httpx = pytest.importorskip("httpx")

    from looplab.api import create_app

    async def verify() -> None:
        transport = httpx.ASGITransport(app=create_app(SNAPSHOT))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            assert (await client.get("/api/health")).json() == {
                "status": "ok",
                "provenance": "measured",
            }
            assert (await client.get("/api/data/manifest.json")).json() == json.loads(
                (SNAPSHOT / "manifest.json").read_text()
            )
            for path in (
                "/api/data/benchmarks/arithmetic_chain.json",
                "/api/data/cases/arithmetic_chain/test_id.json",
                "/api/data/activations/arithmetic_chain.json",
            ):
                assert (await client.get(path)).status_code == 200
            for path in (
                "/api/data/cases/arithmetic_chain/unknown.json",
                "/api/data/benchmarks/unknown.json",
            ):
                assert (await client.get(path)).status_code == 404

    asyncio.run(verify())
