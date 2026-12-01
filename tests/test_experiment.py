import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import torch

from looplab.experiment import ExperimentConfig, training_arms
from looplab.graph import GraphTask, generate_examples
from looplab.model import ModelConfig, TransformerClassifier, estimated_forward_flops

REPO = Path(__file__).resolve().parents[1]
SMOKE_CONFIG = REPO / "configs" / "smoke.toml"


def test_comparison_arms_match_their_declared_budgets() -> None:
    config = ExperimentConfig.load(SMOKE_CONFIG)
    looped, shallow, deep, budget = training_arms(config)
    assert Counter(looped.schedule) == {1: 2, 2: 2, 3: 2}
    for start in range(0, config.steps, len(config.loop_depths)):
        assert sorted(looped.schedule[start : start + len(config.loop_depths)]) == [
            1,
            2,
            3,
        ]
    assert shallow.depth == 1
    assert len(looped.schedule) == len(shallow.schedule) == len(deep.schedule)
    assert looped.depth == deep.depth == budget.depth
    assert len(budget.schedule) < len(deep.schedule)
    model = config.model_config()
    shared_cost = sum(
        estimated_forward_flops(model, depth) for depth in looped.schedule
    )
    deep_cost = estimated_forward_flops(model, budget.depth)
    assert 0 <= shared_cost - len(budget.schedule) * deep_cost < deep_cost


def test_cli_trains_exports_and_restores_a_checkpoint(tmp_path: Path) -> None:
    result = tmp_path / "run.json"
    checkpoints = tmp_path / "weights"
    args = [
        sys.executable,
        "-m",
        "looplab",
        "--config",
        str(SMOKE_CONFIG),
        "--device",
        "cpu",
        "--output",
        str(result),
        "--checkpoints",
        str(checkpoints),
    ]
    subprocess.run(args, cwd=REPO, check=True, timeout=60)
    data = json.loads(result.read_text())
    assert data["schema_version"] == 1 and data["provenance"] == "measured"
    assert data["environment"]["device"] == "cpu"
    models = {model["model"]: model for model in data["models"]}
    assert (
        models["looped"]["stored_parameters"]
        == models["untied_param_match"]["stored_parameters"]
    )
    assert (
        models["untied_depth_match"]["stored_parameters"]
        > models["looped"]["stored_parameters"]
    )
    rows = data["accuracy_by_hop"]
    assert len(rows) == 6 * 5
    assert all(
        r["accuracy"] == r["correct"] / r["count"] and r["count"] == 8 for r in rows
    )
    assert {r["applications"] for r in rows if r["model"] == "looped"} == {1, 2, 3}
    assert {r["hops"] for r in rows if r["split"] == "test_ood"} == {3}
    assert data["reference_accuracy"]["symbolic_on_all_evaluation_cases"] == 1.0
    assert len(list(checkpoints.glob("*.pt"))) == 4

    saved = torch.load(checkpoints / "looped.pt", map_location="cpu", weights_only=True)
    model = TransformerClassifier(
        ModelConfig(**saved["model_config"]),
        depth=saved["depth"],
        shared=saved["shared"],
    ).eval()
    model.load_state_dict(saved["weights"])
    task = GraphTask(12)
    cases = generate_examples(task, "test", (1, 2), 8, 44)
    tokens = torch.tensor([case.tokens for case in cases])
    with torch.inference_mode():
        outputs = model(tokens, loops=2, capture=True)
    measured_correct = sum(
        r["correct"]
        for r in rows
        if r["model"] == "looped" and r["split"] == "test" and r["applications"] == 2
    )
    assert (
        outputs.logits.argmax(dim=-1) == torch.tensor([case.target for case in cases])
    ).sum().item() == measured_correct
    assert len(outputs.states) == 2

    validation_path = tmp_path / "validation.json"
    subprocess.run(
        [*args, "--output", str(validation_path), "--validation-only"],
        cwd=REPO,
        check=True,
        timeout=60,
    )
    validation = json.loads(validation_path.read_text())
    assert set(validation["dataset_sizes"]) == {"train", "validation"}
    assert validation["accuracy_by_hop"] == [
        r for r in rows if r["split"] == "validation"
    ]
