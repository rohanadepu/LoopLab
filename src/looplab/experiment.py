"""Train the Phase 1 comparison arms and export measured results."""

import hashlib
import math
import platform
import random
import tomllib
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .graph import GRAPH_VERSION, GraphBatch, GraphTask, generate_examples, solve_tokens
from .model import ModelConfig, TransformerClassifier, estimated_forward_flops


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    n_nodes: int
    train_hops: tuple[int, ...]
    ood_hops: tuple[int, ...]
    train_per_hop: int
    eval_per_hop: int
    width: int
    heads: int
    ff_width: int
    loop_depths: tuple[int, ...]
    batch_size: int
    steps: int
    learning_rate: float

    def __post_init__(self) -> None:
        GraphTask(self.n_nodes)
        if not self.train_hops or not self.ood_hops:
            raise ValueError("Both in-range and OOD hop lists must be nonempty")
        hops = self.train_hops + self.ood_hops
        if len(set(hops)) != len(hops) or not all(
            1 <= hop < self.n_nodes for hop in hops
        ):
            raise ValueError("Hop counts must be distinct and within the cycle length")
        if min(self.ood_hops) <= max(self.train_hops):
            raise ValueError("OOD hops must all exceed training hops")
        if (
            len(self.loop_depths) < 2
            or self.loop_depths != tuple(sorted(set(self.loop_depths)))
            or self.loop_depths[0] != 1
        ):
            raise ValueError(
                "Provide at least two unique increasing loop depths starting at 1"
            )
        if min(self.train_per_hop, self.eval_per_hop, self.batch_size) < 1:
            raise ValueError("Sample counts and batch size must be positive")
        if self.batch_size > self.train_per_hop * len(self.train_hops):
            raise ValueError("Training requires at least one full batch")
        if self.steps < len(self.loop_depths):
            raise ValueError("Train for at least one step at each depth")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= self.seed <= 2**63 - 5:
            raise ValueError("seed must be in [0, 2**63 - 5]")

    @classmethod
    def load(cls, path: Path) -> "ExperimentConfig":
        with path.open("rb") as file:
            config = tomllib.load(file)["experiment"]
        for key in ("train_hops", "ood_hops", "loop_depths"):
            config[key] = tuple(config[key])
        return cls(**config)

    def model_config(self) -> ModelConfig:
        task = GraphTask(self.n_nodes)
        return ModelConfig(
            task.vocab_size,
            task.seq_len,
            task.n_nodes,
            self.width,
            self.heads,
            self.ff_width,
        )


@dataclass(frozen=True)
class TrainingArm:
    name: str
    shared: bool
    depth: int
    schedule: tuple[int, ...]


def training_arms(config: ExperimentConfig) -> tuple[TrainingArm, ...]:
    return build_training_arms(
        config.model_config(), config.loop_depths, config.steps, config.seed
    )


def build_training_arms(
    model_config: ModelConfig,
    loop_depths: tuple[int, ...],
    steps: int,
    seed: int,
    *,
    train_length: int | None = None,
    include_fixed_shared: bool = False,
) -> tuple[TrainingArm, ...]:
    """Build the equal-step arms and the deep arm on the shared FLOP budget."""
    rng = random.Random(seed)
    depths = list(loop_depths)
    schedule: list[int] = []
    while len(schedule) < steps:
        rng.shuffle(depths)
        schedule.extend(depths)
    shared_schedule = tuple(schedule[:steps])
    max_depth = loop_depths[-1]
    shared_cost = sum(
        estimated_forward_flops(model_config, depth, seq_len=train_length)
        for depth in shared_schedule
    )
    deep_cost = estimated_forward_flops(model_config, max_depth, seq_len=train_length)
    budget_steps = shared_cost // deep_cost
    arms = (
        TrainingArm("looped", True, max_depth, shared_schedule),
        TrainingArm("untied_param_match", False, 1, (1,) * steps),
        TrainingArm("untied_depth_match", False, max_depth, (max_depth,) * steps),
        TrainingArm(
            "untied_train_compute_match", False, max_depth, (max_depth,) * budget_steps
        ),
    )
    if include_fixed_shared:
        arms += (
            TrainingArm("looped_fixed_train", True, max_depth, (max_depth,) * steps),
        )
    return arms


def batch_indices(
    size: int, batch_size: int, seed: int, device: torch.device
) -> Iterator[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    full_batches = size // batch_size
    while True:
        order = torch.randperm(size, generator=generator)
        for indices in order[: full_batches * batch_size].split(batch_size):
            yield indices.to(device)


def train(
    model: TransformerClassifier,
    arm: TrainingArm,
    data: GraphBatch,
    config: ExperimentConfig,
) -> float:
    return train_model(
        model,
        arm,
        data.tokens,
        data.targets,
        batch_size=config.batch_size,
        seed=config.seed,
        learning_rate=config.learning_rate,
    )


def train_model(
    model: TransformerClassifier,
    arm: TrainingArm,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    *,
    batch_size: int,
    seed: int,
    learning_rate: float,
) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, foreach=False)
    batches = batch_indices(len(targets), batch_size, seed, tokens.device)
    for depth in arm.schedule:
        indices = next(batches)
        optimizer.zero_grad(set_to_none=True)
        output = model(tokens[indices], loops=depth if arm.shared else None)
        loss = F.cross_entropy(output.logits, targets[indices])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, foreach=False)
        optimizer.step()
    final_loss = loss.detach().item()
    if not math.isfinite(final_loss):
        raise RuntimeError(f"Training diverged for {arm.name}")
    return final_loss


@torch.inference_mode()
def evaluate(
    model: TransformerClassifier,
    data: GraphBatch,
    depth: int,
    batch_size: int,
) -> list[dict[str, int | float]]:
    model.eval()
    correct_batches = []
    for tokens, targets in zip(
        data.tokens.split(batch_size), data.targets.split(batch_size), strict=True
    ):
        logits = model(tokens, loops=depth if model.shared else None).logits
        correct_batches.append(logits.argmax(dim=-1) == targets)
    correct = torch.cat(correct_batches).cpu().tolist()
    by_hop: dict[int, list[bool]] = {}
    for hops, hit in zip(data.hops.cpu().tolist(), correct, strict=True):
        by_hop.setdefault(hops, []).append(hit)
    return [
        {
            "hops": hops,
            "correct": sum(hits),
            "count": len(hits),
            "accuracy": sum(hits) / len(hits),
        }
        for hops, hits in sorted(by_hop.items())
    ]


def run_experiment(
    config: ExperimentConfig,
    device: torch.device,
    *,
    checkpoints: Path | None = None,
    validation_only: bool = False,
) -> dict[str, object]:
    task = GraphTask(config.n_nodes)
    model_config = config.model_config()
    train_examples = generate_examples(
        task, "train", config.train_hops, config.train_per_hop, config.seed
    )
    validation = generate_examples(
        task, "validation", config.train_hops, config.eval_per_hop, config.seed + 1
    )
    eval_examples = {"validation": validation}
    if not validation_only:
        test = generate_examples(
            task, "test", config.train_hops, config.eval_per_hop, config.seed + 2
        )
        eval_examples["test"] = test
        eval_examples["test_ood"] = generate_examples(
            task,
            "test",
            config.ood_hops,
            config.eval_per_hop,
            config.seed + 3,
            exclude=test,
        )
    for examples in eval_examples.values():
        if any(
            solve_tokens(task, example.tokens) != example.target for example in examples
        ):
            raise RuntimeError("The graph generator disagrees with the symbolic solver")
    train_data = GraphBatch.from_examples(train_examples, device)
    eval_data = {
        name: GraphBatch.from_examples(examples, device)
        for name, examples in eval_examples.items()
    }

    runs = []
    scores = []
    for arm in training_arms(config):
        torch.manual_seed(config.seed)
        model = TransformerClassifier(
            model_config, depth=arm.depth, shared=arm.shared
        ).to(device)
        print(
            f"Training {arm.name} for {len(arm.schedule)} steps on {device}", flush=True
        )
        final_loss = train(model, arm, train_data, config)
        application_counts = {
            str(depth): arm.schedule.count(depth) for depth in sorted(set(arm.schedule))
        }
        runs.append(
            {
                "model": arm.name,
                "shared": arm.shared,
                "stored_parameters": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
                "stored_blocks": len(model.blocks),
                "default_depth": arm.depth,
                "optimizer_steps": len(arm.schedule),
                "examples_seen": len(arm.schedule) * config.batch_size,
                "training_steps_by_depth": application_counts,
                "training_forward_flops_estimate": config.batch_size
                * sum(
                    estimated_forward_flops(model_config, depth)
                    for depth in arm.schedule
                ),
                "last_batch_loss": final_loss,
            }
        )
        for depth in config.loop_depths if arm.shared else (arm.depth,):
            for split, data in eval_data.items():
                for row in evaluate(model, data, depth, config.batch_size):
                    scores.append(
                        {
                            "model": arm.name,
                            "split": split,
                            "applications": depth,
                            "forward_flops_per_example_estimate": estimated_forward_flops(
                                model_config, depth
                            ),
                            **row,
                        }
                    )
        if checkpoints is not None:
            checkpoints.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_config": asdict(model_config),
                    "depth": arm.depth,
                    "shared": arm.shared,
                    "weights": {
                        key: tensor.cpu() for key, tensor in model.state_dict().items()
                    },
                },
                checkpoints / f"{arm.name}.pt",
            )

    source = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("*.py")):
        source.update(file.name.encode())
        source.update(file.read_bytes())
    return {
        "schema_version": 1,
        "provenance": "measured",
        "benchmark": "directed_cycle_traversal",
        "benchmark_version": GRAPH_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "device": str(device),
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
            "source_sha256": source.hexdigest(),
        },
        "config": asdict(config),
        "dataset_sizes": {
            "train": len(train_examples),
            **{split: len(examples) for split, examples in eval_examples.items()},
        },
        "reference_accuracy": {
            "symbolic_on_all_evaluation_cases": 1.0,
            "uniform_all_nodes_expected": 1 / task.n_nodes,
            "uniform_non_start_nodes_expected": 1 / (task.n_nodes - 1),
        },
        "models": runs,
        "accuracy_by_hop": scores,
    }
