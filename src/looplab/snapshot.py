"""Build the LoopScope static data bundle from a measured Phase 2 export."""

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SNAPSHOT_VERSION = 1
POLICY_TOLERANCE = 0.02


def build_projection(rows: list[dict]) -> dict:
    """Fit one centered PCA for all seeds and applications in a benchmark."""
    if not rows:
        return {"explained_variance_ratio": [0, 0], "points": []}
    values = np.asarray([row["query_state"] for row in rows], dtype=np.float64)
    centered = values - values.mean(axis=0)
    _, singular_values, vectors = np.linalg.svd(centered, full_matrices=False)
    axes = vectors[:2].copy()
    # Orient each axis consistently so regenerated snapshots have stable signs.
    for axis in axes:
        dominant = np.argmax(np.abs(axis))
        if axis[dominant] < 0:
            axis *= -1
    variance = singular_values**2
    explained = variance[:2] / variance.sum() if variance.sum() else np.zeros(2)
    projection = centered @ axes.T
    if projection.shape[1] == 1:
        projection = np.pad(projection, [(0, 0), (0, 1)])
        explained = np.pad(explained, (0, 2 - len(explained)))
    return {
        "explained_variance_ratio": explained.tolist(),
        "points": [
            {
                "seed": row["seed"],
                "sample_id": row["sample_id"],
                "application": row["application"],
                "x": round(float(coords[0]), 6),
                "y": round(float(coords[1]), 6),
            }
            for row, coords in zip(rows, projection, strict=True)
        ],
    }


def validation_rule(accuracy: list[dict], trained_depths: list[int]) -> list[dict]:
    """Choose the cheapest trained depth near the best validation score per difficulty."""
    counts: dict[int, dict[int, list[int]]] = defaultdict(
        lambda: defaultdict(lambda: [0, 0])
    )
    for row in accuracy:
        if (
            row["split"] == "validation"
            and row["model"] == "looped"
            and row["applications"] in trained_depths
        ):
            totals = counts[row["difficulty"]][row["applications"]]
            totals[0] += row["correct"]
            totals[1] += row["count"]
    rule = []
    for difficulty, by_depth in sorted(counts.items()):
        rates = {depth: correct / count for depth, (correct, count) in by_depth.items()}
        best = max(rates.values())
        depth = min(
            key
            for key, rate in rates.items()
            if best - rate <= POLICY_TOLERANCE + 1e-12
        )
        rule.append(
            {
                "difficulty": difficulty,
                "applications": depth,
                "validation_accuracy": rates[depth],
                "best_validation_accuracy": best,
                "validation_count": by_depth[depth][1],
            }
        )
    return rule


def replay_policies(
    parts: dict[str, dict],
    accuracy: list[dict],
    profiling: list[dict],
    seeds: list[int],
    trained_depths: list[int],
) -> dict:
    rule = validation_rule(accuracy, trained_depths)
    choice = {row["difficulty"]: row["applications"] for row in rule}
    fallback = max(trained_depths)
    costs = {
        (row["sequence_length"], row["applications"]): row[
            "forward_flops_per_example_estimate"
        ]
        for row in profiling
        if row["model"] == "looped" and row["batch_size"] == 1
    }
    results = []
    for split, part in parts.items():
        by_seed = {
            seed: [
                (index, depth)
                for index, (model, row_seed, depth) in enumerate(part["columns"])
                if model == "looped" and row_seed == seed
            ]
            for seed in seeds
        }
        depths = sorted(depth for _, depth in by_seed[seeds[0]])
        for selection in [None, *seeds]:
            selected_seeds = seeds if selection is None else [selection]
            observations = [
                (
                    case,
                    dict(
                        (depth, case["predictions"][index])
                        for index, depth in by_seed[seed]
                    ),
                )
                for case in part["cases"]
                for seed in selected_seeds
            ]
            for fixed in [*depths, None]:
                correct = total_depth = total_flops = 0
                used: dict[int, int] = defaultdict(int)
                for case, predictions in observations:
                    depth = (
                        fixed
                        if fixed is not None
                        else choice.get(case["difficulty"], fallback)
                    )
                    correct += predictions[depth] == case["target"]
                    total_depth += depth
                    total_flops += costs[case["sequence_length"], depth]
                    used[depth] += 1
                count = len(observations)
                results.append(
                    {
                        "split": split,
                        "seed": selection,
                        "policy": "validation_rule"
                        if fixed is None
                        else f"fixed_{fixed}",
                        "fixed_depth": fixed,
                        "correct": correct,
                        "count": count,
                        "mean_applications": total_depth / count,
                        "mean_flops": total_flops / count,
                        "depth_counts": dict(sorted(used.items())),
                    }
                )
    return {
        "tolerance": POLICY_TOLERANCE,
        "fallback": fallback,
        "rule": rule,
        "results": results,
    }


def build_snapshot(source: Path) -> dict[str, dict]:
    report = json.loads((source / "summary.json").read_text())
    if report["schema_version"] != 1 or report["provenance"] != "measured":
        raise ValueError("Expected a measured Phase 2 schema-version-1 run")
    case_rows = pq.read_table(source / "cases.parquet").to_pylist()
    pred_rows = pq.read_table(source / "predictions.parquet").to_pylist()
    activations = (
        pq.read_table(source / "activations.parquet").to_pylist()
        if (source / "activations.parquet").is_file()
        else []
    )
    for name, rows in (
        ("cases.parquet", case_rows),
        ("predictions.parquet", pred_rows),
        ("activations.parquet", activations),
    ):
        if len(rows) != report["tables"].get(name, 0):
            raise ValueError(f"Row count mismatch for {name}")
    by_case: dict[str, dict[tuple[str, int, int], int]] = defaultdict(dict)
    by_model: dict[str, set[tuple[str, int, int]]] = defaultdict(set)
    known_cases = {row["sample_id"]: row for row in case_rows}
    if len(known_cases) != len(case_rows):
        raise ValueError("Duplicate evaluation case IDs")
    for row in pred_rows:
        sample_id = row["sample_id"]
        columns = by_case[sample_id]
        key = (row["model"], row["seed"], row["applications"])
        case = known_cases[sample_id]
        if key in columns or any(
            row[field] != case[field] for field in ("split", "benchmark", "target")
        ):
            raise ValueError(f"Invalid prediction for {sample_id}")
        columns[key] = row["prediction"]
        by_model[row["benchmark"]].add(key)

    snapshots: dict[str, dict] = {}
    seeds = report["config"]["seeds"]
    splits = list(dict.fromkeys(row["split"] for row in case_rows))
    for benchmark in report["config"]["benchmarks"]:
        columns = sorted(by_model[benchmark])
        parts = {split: {"columns": columns, "cases": []} for split in splits}
        for row in case_rows:
            if row["benchmark"] != benchmark:
                continue
            predictions = by_case[row["sample_id"]]
            if predictions.keys() != by_model[benchmark]:
                raise ValueError(f"Incomplete prediction grid for {row['sample_id']}")
            parts[row["split"]]["cases"].append(
                {
                    "sample_id": row["sample_id"],
                    "difficulty": row["difficulty"],
                    "sequence_length": row["sequence_length"],
                    "tokens": row["tokens"],
                    "target": row["target"],
                    "shortcut_prediction": row["shortcut_prediction"],
                    "predictions": [predictions[column] for column in columns],
                }
            )
        for split, part in parts.items():
            snapshots[f"cases/{benchmark}/{split}.json"] = part
        accuracy = [row for row in report["accuracy"] if row["benchmark"] == benchmark]
        profiling = [
            row for row in report["profiling"] if row["benchmark"] == benchmark
        ]
        snapshots[f"benchmarks/{benchmark}.json"] = {
            "accuracy": accuracy,
            "profiling": profiling,
            "shortcuts": [
                row
                for row in report["shortcut_accuracy"]
                if row["benchmark"] == benchmark
            ],
            "comparisons": [
                row
                for row in report["paired_comparisons"]
                if row["benchmark"] == benchmark
            ],
            "policies": replay_policies(
                parts, accuracy, profiling, seeds, report["config"]["train_depths"]
            ),
        }
        projection = build_projection(
            [row for row in activations if row["benchmark"] == benchmark]
        )
        for point in projection["points"]:
            point["difficulty"] = known_cases[point["sample_id"]]["difficulty"]
        snapshots[f"activations/{benchmark}.json"] = projection

    snapshots["manifest.json"] = {
        "schema_version": SNAPSHOT_VERSION,
        "provenance": report["provenance"],
        "created_at_utc": report["created_at_utc"],
        "environment": report["environment"],
        "benchmarks": report["config"]["benchmarks"],
        "splits": splits,
        "seeds": seeds,
        "models": list(dict.fromkeys(row["model"] for row in report["models"])),
        "profile_batch_sizes": report["config"]["profile_batch_sizes"],
        "eval_depths": report["config"]["eval_depths"],
        "tables": report["tables"],
        "checkpoint_count": len(report["models"]),
    }
    return snapshots


def export_snapshot(source: Path, output: Path) -> None:
    snapshots = build_snapshot(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)
        for name, payload in snapshots.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n",
                encoding="utf-8",
            )
        # Publish assets before the manifest and leave unrelated files alone.
        for name in snapshots:
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    export_snapshot(args.source, args.output)


if __name__ == "__main__":
    main()
