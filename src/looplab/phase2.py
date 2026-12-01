"""Train and evaluate paired multi-seed reasoning benchmarks."""

import argparse
import hashlib
import json
import math
import platform
import tempfile
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .benchmarks import (
    BENCHMARK_VERSION,
    BENCHMARKS,
    VOCAB_SIZE,
    Benchmark,
    Case,
    benchmark_splits,
)
from .device import select_device
from .experiment import build_training_arms, train_model
from .model import ModelConfig, TransformerClassifier, estimated_forward_flops
from .profiling import profile_forward

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SuiteConfig:
    benchmarks: tuple[str, ...]
    seeds: tuple[int, ...]
    data_seed: int
    train_per_difficulty: int
    eval_per_difficulty: int
    width: int
    heads: int
    ff_width: int
    train_depths: tuple[int, ...]
    eval_depths: tuple[int, ...]
    steps: int
    batch_size: int
    learning_rate: float
    profile_batch_sizes: tuple[int, ...]
    profile_warmup: int
    profile_repeats: int
    bootstrap_draws: int
    activation_cases: int

    def __post_init__(self) -> None:
        if not self.benchmarks or set(self.benchmarks) - BENCHMARKS.keys():
            raise ValueError("Choose registered benchmarks")
        if len(set(self.benchmarks)) != len(self.benchmarks):
            raise ValueError("Benchmark names must be unique")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or min(self.seeds) < 0
        ):
            raise ValueError("Choose distinct nonnegative training seeds")
        if (
            len(self.train_depths) < 2
            or self.train_depths[0] != 1
            or tuple(sorted(set(self.train_depths))) != self.train_depths
            or not set(self.train_depths) <= set(self.eval_depths)
            or tuple(sorted(set(self.eval_depths))) != self.eval_depths
            or min(self.eval_depths) < 1
        ):
            raise ValueError(
                "Train depths must start at one and be included in increasing eval depths"
            )
        if (
            min(self.train_per_difficulty, self.eval_per_difficulty, self.batch_size)
            < 1
            or self.steps < len(self.train_depths)
            or self.batch_size > 3 * self.train_per_difficulty
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("Invalid training budget or learning rate")
        if (
            not self.profile_batch_sizes
            or min(self.profile_batch_sizes) < 1
            or len(set(self.profile_batch_sizes)) != len(self.profile_batch_sizes)
            or min(self.profile_warmup, self.profile_repeats, self.bootstrap_draws) < 1
            or not 0 <= self.activation_cases <= 3 * self.eval_per_difficulty
        ):
            raise ValueError("Invalid profiling, uncertainty, or capture settings")

    @classmethod
    def load(cls, path: Path) -> "SuiteConfig":
        with path.open("rb") as source:
            config = tomllib.load(source)["phase2"]
        for key in (
            "benchmarks",
            "seeds",
            "train_depths",
            "eval_depths",
            "profile_batch_sizes",
        ):
            config[key] = tuple(config[key])
        return cls(**config)


def tensors(
    cases: list[Case], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor([case.tokens for case in cases], device=device),
        torch.tensor([case.target for case in cases], device=device),
    )


def accuracy_rows(
    cases: list[Case], labels: list[int], **fields: str | int
) -> list[dict]:
    hits: dict[int, list[bool]] = defaultdict(list)
    for case, label in zip(cases, labels, strict=True):
        hits[case.difficulty].append(label == case.target)
    return [
        {
            **fields,
            "difficulty": difficulty,
            "sequence_length": len(cases[0].tokens),
            "correct": sum(correct),
            "count": len(correct),
        }
        for difficulty, correct in sorted(hits.items())
    ]


@torch.inference_mode()
def predict(
    model: TransformerClassifier, tokens: torch.Tensor, depth: int, batch_size: int
) -> list[int]:
    loops = depth if model.shared else None
    labels = [
        model(batch, loops=loops).logits.argmax(-1)
        for batch in tokens.split(batch_size)
    ]
    return torch.cat(labels).cpu().tolist()


def paired_interval(
    candidate: np.ndarray,
    reference: np.ndarray,
    difficulties: list[int],
    draws: int,
    seed: int,
) -> dict[str, float]:
    """Resample the matched training seeds and cases, stratifying by difficulty."""
    delta = candidate.astype(np.int8) - reference.astype(np.int8)
    rng = np.random.default_rng(seed)
    seed_indices = rng.integers(delta.shape[0], size=(draws, delta.shape[0]))
    strata = np.asarray(difficulties)
    case_indices = np.concatenate(
        [
            rng.choice(indices, size=(draws, len(indices)), replace=True)
            for difficulty in np.unique(strata)
            if len(indices := np.flatnonzero(strata == difficulty))
        ],
        axis=1,
    )
    bootstrap = delta[seed_indices[:, :, None], case_indices[:, None, :]].mean(
        axis=(1, 2)
    )
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "difference": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


@dataclass
class SuiteResults:
    cases: list[dict]
    predictions: list[dict]
    activations: list[dict]
    models: list[dict]
    accuracy: list[dict]
    shortcuts: list[dict]
    profiles: list[dict]
    comparisons: list[dict]


def run_benchmark(
    task: Benchmark, config: SuiteConfig, device: torch.device, result: SuiteResults
) -> None:
    splits = benchmark_splits(
        task, config.train_per_difficulty, config.eval_per_difficulty, config.data_seed
    )
    training = splits.pop("train")
    train_tokens, train_targets = tensors(training, device)
    evaluation = {split: tensors(cases, device)[0] for split, cases in splits.items()}
    model_config = ModelConfig(
        VOCAB_SIZE,
        max(t.shape[1] for t in evaluation.values()),
        task.classes,
        config.width,
        config.heads,
        config.ff_width,
        "sinusoidal",
    )
    hits: dict[tuple[str, int, str], list[list[bool]]] = defaultdict(list)
    counts: dict[int, Counter] = defaultdict(Counter)
    for case in training:
        counts[case.difficulty][case.target] += 1
    majority_by_difficulty = {
        difficulty: min(count, key=lambda label: (-count[label], label))
        for difficulty, count in counts.items()
    }
    global_counts = Counter(case.target for case in training)
    global_majority = min(
        global_counts, key=lambda label: (-global_counts[label], label)
    )
    for split, cases in splits.items():
        for case in cases:
            result.cases.append(
                {
                    "benchmark": task.name,
                    "split": split,
                    "sample_id": case.sample_id,
                    "group_id": case.group_id,
                    "difficulty": case.difficulty,
                    "sequence_length": len(case.tokens),
                    "tokens": case.tokens,
                    "target": case.target,
                    "shortcut_prediction": case.shortcut,
                }
            )
        for baseline, labels in (
            (task.shortcut_name, [case.shortcut for case in cases]),
            (
                "train_majority",
                [
                    majority_by_difficulty.get(case.difficulty, global_majority)
                    for case in cases
                ],
            ),
        ):
            result.shortcuts.extend(
                accuracy_rows(
                    cases, labels, benchmark=task.name, split=split, baseline=baseline
                )
            )

    max_depth = config.train_depths[-1]
    for seed in config.seeds:
        arms = build_training_arms(
            model_config,
            config.train_depths,
            config.steps,
            seed,
            train_length=train_tokens.shape[1],
            include_fixed_shared=True,
        )
        for arm in arms:
            checkpoint_id = f"{task.name}:{seed}:{arm.name}"
            print(
                f"{checkpoint_id}: training {len(arm.schedule)} steps on {device}",
                flush=True,
            )
            torch.manual_seed(seed)
            model = TransformerClassifier(
                model_config, depth=arm.depth, shared=arm.shared
            ).to(device)
            loss = train_model(
                model,
                arm,
                train_tokens,
                train_targets,
                batch_size=config.batch_size,
                seed=seed,
                learning_rate=config.learning_rate,
            )
            model.eval()
            result.models.append(
                {
                    "benchmark": task.name,
                    "seed": seed,
                    "model": arm.name,
                    "checkpoint_id": checkpoint_id,
                    "architecture": asdict(model_config),
                    "stored_parameters": sum(
                        parameter.numel() for parameter in model.parameters()
                    ),
                    "stored_blocks": len(model.blocks),
                    "optimizer_steps": len(arm.schedule),
                    "examples_seen": len(arm.schedule) * config.batch_size,
                    "training_steps_by_depth": {
                        str(key): value
                        for key, value in sorted(Counter(arm.schedule).items())
                    },
                    "training_forward_flops_estimate": config.batch_size
                    * sum(
                        estimated_forward_flops(
                            model_config, depth, seq_len=train_tokens.shape[1]
                        )
                        for depth in arm.schedule
                    ),
                    "last_batch_loss": loss,
                }
            )
            for depth in config.eval_depths if arm.shared else (arm.depth,):
                common = {
                    "benchmark": task.name,
                    "seed": seed,
                    "model": arm.name,
                    "checkpoint_id": checkpoint_id,
                    "applications": depth,
                }
                for split, cases in splits.items():
                    labels = predict(model, evaluation[split], depth, config.batch_size)
                    hits[arm.name, depth, split].append(
                        [
                            case.target == label
                            for case, label in zip(cases, labels, strict=True)
                        ]
                    )
                    result.accuracy.extend(
                        accuracy_rows(cases, labels, split=split, **common)
                    )
                    result.predictions.extend(
                        {
                            **common,
                            "split": split,
                            "sample_id": case.sample_id,
                            "difficulty": case.difficulty,
                            "sequence_length": len(case.tokens),
                            "target": case.target,
                            "prediction": label,
                            "correct": case.target == label,
                        }
                        for case, label in zip(cases, labels, strict=True)
                    )
                for split in ("test_id", "test_length"):
                    candidates = evaluation[split]
                    for size in config.profile_batch_sizes:
                        indices = torch.arange(size, device=device) % len(candidates)
                        stats = profile_forward(
                            model,
                            candidates[indices],
                            depth,
                            config.profile_warmup,
                            config.profile_repeats,
                        )
                        result.profiles.append({**common, "split": split, **stats})
            if arm.name == "looped" and config.activation_cases:
                capture_activations(
                    model,
                    task,
                    seed,
                    checkpoint_id,
                    max_depth,
                    evaluation["test_id"],
                    splits["test_id"],
                    config.activation_cases,
                    result,
                )
            del model
    for split, cases in splits.items():
        for label, candidate, reference in (
            ("mixed_max_vs_one", ("looped", max_depth), ("looped", 1)),
            (
                "mixed_max_vs_previous",
                ("looped", max_depth),
                ("looped", config.train_depths[-2]),
            ),
            (
                "mixed_extra_vs_max",
                ("looped", config.eval_depths[-1]),
                ("looped", max_depth),
            ),
            (
                "mixed_vs_fixed_training",
                ("looped", max_depth),
                ("looped_fixed_train", max_depth),
            ),
            (
                "mixed_vs_untied_equal_depth",
                ("looped", max_depth),
                ("untied_depth_match", max_depth),
            ),
            (
                "mixed_vs_untied_equal_training_compute",
                ("looped", max_depth),
                ("untied_train_compute_match", max_depth),
            ),
        ):
            if candidate == reference:
                continue
            result.comparisons.append(
                {
                    "benchmark": task.name,
                    "split": split,
                    "contrast": label,
                    "candidate_model": candidate[0],
                    "candidate_applications": candidate[1],
                    "reference_model": reference[0],
                    "reference_applications": reference[1],
                    "case_count": len(cases),
                    "seed_count": len(config.seeds),
                    **paired_interval(
                        np.asarray(hits[*candidate, split]),
                        np.asarray(hits[*reference, split]),
                        [case.difficulty for case in cases],
                        config.bootstrap_draws,
                        config.data_seed,
                    ),
                }
            )


@torch.inference_mode()
def capture_activations(
    model: TransformerClassifier,
    task: Benchmark,
    seed: int,
    checkpoint: str,
    depth: int,
    tokens: torch.Tensor,
    cases: list[Case],
    count: int,
    result: SuiteResults,
) -> None:
    indices = np.linspace(0, len(cases) - 1, count, dtype=int).tolist()
    states = model(tokens[indices], loops=depth, capture=True).states
    for pass_number, state in enumerate(states, 1):
        for index, vector in zip(indices, state[:, -1].cpu().tolist(), strict=True):
            result.activations.append(
                {
                    "benchmark": task.name,
                    "seed": seed,
                    "checkpoint_id": checkpoint,
                    "split": "test_id",
                    "sample_id": cases[index].sample_id,
                    "application": pass_number,
                    "query_state": vector,
                }
            )


def write_parquet(path: Path, rows: list[dict]) -> None:
    table = pa.Table.from_pylist(rows)
    table = table.replace_schema_metadata(
        {b"looplab_schema_version": str(SCHEMA_VERSION).encode()}
    )
    pq.write_table(table, path, compression="zstd")


def run_suite(config: SuiteConfig, device: torch.device, out: Path) -> None:
    state = SuiteResults([], [], [], [], [], [], [], [])
    for name in config.benchmarks:
        run_benchmark(BENCHMARKS[name], config, device, state)
    tables = {"cases.parquet": state.cases, "predictions.parquet": state.predictions}
    if state.activations:
        tables["activations.parquet"] = state.activations
    for file, rows in tables.items():
        write_parquet(out / file, rows)
    source = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        source.update(path.name.encode())
        source.update(path.read_bytes())
    summary = {
        "schema_version": SCHEMA_VERSION,
        "benchmark_version": BENCHMARK_VERSION,
        "provenance": "measured",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "device": str(device),
            "torch": str(torch.__version__),
            "pyarrow": pa.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "source_sha256": source.hexdigest(),
        },
        "config": asdict(config),
        "tables": {name: len(rows) for name, rows in tables.items()},
        "uniform_guess_expected": {
            name: 1 / BENCHMARKS[name].classes for name in config.benchmarks
        },
        "models": state.models,
        "accuracy": state.accuracy,
        "shortcut_accuracy": state.shortcuts,
        "profiling": state.profiles,
        "paired_comparisons": state.comparisons,
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for result artifacts"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use at least one CPU thread and a new output directory")
    try:
        config = SuiteConfig.load(args.config)
        device = select_device(args.device)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    torch.set_num_threads(args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
        staged = Path(directory) / "result"
        staged.mkdir()
        run_suite(config, device, staged)
        staged.rename(args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
