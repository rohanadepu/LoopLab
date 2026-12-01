import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from looplab.benchmarks import (
    BENCHMARKS,
    MARKER,
    ONE,
    ZERO,
    benchmark_splits,
    solve_sequence,
)
from looplab.model import ModelConfig, TransformerClassifier, estimated_forward_flops
from looplab.phase2 import paired_interval

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", BENCHMARKS)
def test_splits_are_reproducible_and_group_disjoint(name: str) -> None:
    task = BENCHMARKS[name]
    splits = benchmark_splits(task, 12, 8, 4242)
    assert splits == benchmark_splits(task, 12, 8, 4242)
    seen = set()
    for split, cases in splits.items():
        counts = Counter(case.difficulty for case in cases)
        expected = (4, 5) if split == "test_difficulty" else (1, 2, 3)
        assert counts == {
            difficulty: 12 if split == "train" else 8 for difficulty in expected
        }
        new = {case.group_id for case in cases}
        assert len(new) == len(cases) and new.isdisjoint(seen)
        seen.update(new)
        body_length = task.long_length if split == "test_length" else task.train_length
        assert all(len(case.tokens) == body_length + 4 for case in cases)
        assert all(
            solve_sequence(task, case.tokens) == (case.target, case.shortcut)
            for case in cases
        )
        if name == "graph_reachability":
            assert Counter(case.target for case in cases) == {
                0: len(cases) // 2,
                1: len(cases) // 2,
            }


def test_symbolic_answers_on_small_known_inputs() -> None:
    bits = ((ZERO, MARKER), (ONE, MARKER), (ZERO, MARKER))
    edges = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3))
    assert solve_sequence(
        BENCHMARKS["cycle_traversal"], (*edges, *bits, (0, MARKER))
    ) == (2, 1)
    assert solve_sequence(
        BENCHMARKS["graph_reachability"], (*edges, *bits, (0, 2))
    ) == (1, 0)
    assert solve_sequence(
        BENCHMARKS["graph_reachability"], (*edges, *bits, (0, 5))
    ) == (0, 0)
    assert solve_sequence(
        BENCHMARKS["arithmetic_chain"], ((5, 1), (6, 3), *bits, (3, MARKER))
    ) == (2, 4)
    values = ((6, MARKER), (1, MARKER), (4, MARKER))
    assert solve_sequence(
        BENCHMARKS["sequence_selection"], (*values, *bits, (MARKER, MARKER))
    ) == (4, 1)


def test_sinusoidal_model_changes_length_without_learning_new_positions() -> None:
    config = ModelConfig(23, 22, 20, 16, 2, 32, "sinusoidal")
    model = TransformerClassifier(config, depth=2, shared=True)
    assert "position" not in dict(model.named_parameters())
    torch.testing.assert_close(model.position[0, 0::2], torch.zeros(8))
    torch.testing.assert_close(model.position[0, 1::2], torch.ones(8))
    for length in (16, 22):
        result = model(torch.zeros(2, length, 2, dtype=torch.long), capture=True)
        assert result.logits.shape == (2, 20)
        assert result.states[-1].shape == (2, length, 16)
    assert estimated_forward_flops(config, 2, seq_len=16) < estimated_forward_flops(
        config, 2
    )


def test_paired_bootstrap_preserves_matching() -> None:
    hits = np.asarray([[True, False, True], [False, True, False]])
    assert paired_interval(hits, hits, [1, 1, 2], 100, 42) == {
        "difference": 0.0,
        "ci95_low": 0.0,
        "ci95_high": 0.0,
    }
    assert paired_interval(
        np.ones_like(hits), np.zeros_like(hits), [1, 1, 2], 100, 42
    ) == {
        "difference": 1.0,
        "ci95_low": 1.0,
        "ci95_high": 1.0,
    }


def test_phase2_cli_exports_joinable_and_consistent_results(tmp_path: Path) -> None:
    out = tmp_path / "phase2"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "looplab.phase2",
            "--device",
            "cpu",
            "--config",
            str(REPO / "configs/phase2-smoke.toml"),
            "--output",
            str(out),
        ],
        cwd=REPO,
        check=True,
        timeout=90,
    )
    summary = json.loads((out / "summary.json").read_text())
    cases = pq.read_table(out / "cases.parquet")
    predictions = pq.read_table(out / "predictions.parquet")
    activations = pq.read_table(out / "activations.parquet")
    assert summary["schema_version"] == 1 and summary["provenance"] == "measured"
    assert cases.schema.metadata[b"looplab_schema_version"] == b"1"
    assert summary["tables"] == {
        "cases.parquet": len(cases),
        "predictions.parquet": len(predictions),
        "activations.parquet": len(activations),
    }
    expected = {row["sample_id"]: row["target"] for row in cases.to_pylist()}
    tally = defaultdict(lambda: [0, 0])
    fields = ("benchmark", "seed", "model", "applications", "split", "difficulty")
    for row in predictions.to_pylist():
        assert row["target"] == expected[row["sample_id"]]
        assert row["correct"] == (row["prediction"] == row["target"])
        entry = tally[tuple(row[name] for name in fields)]
        entry[0] += row["correct"]
        entry[1] += 1
    assert len(tally) == len(summary["accuracy"])
    for row in summary["accuracy"]:
        assert tally[tuple(row[name] for name in fields)] == [
            row["correct"],
            row["count"],
        ]
    assert all(
        row["sample_id"] in expected and len(row["query_state"]) == 16
        for row in activations.to_pylist()
    )
    assert {row["batch_size"] for row in summary["profiling"]} == {1, 4}
    assert all(
        row["median_ms"] > 0
        and row["cuda_peak_allocated_bytes"] is None
        and row["mps_live_tensor_bytes_after"] is None
        for row in summary["profiling"]
    )
