import runpy
from collections import Counter
from pathlib import Path

import pytest

from looplab.experiment import ExperimentConfig
from looplab.graph import GraphTask, generate_examples

REPO = Path(__file__).resolve().parents[1]
INKLING = runpy.run_path(str(REPO / "scripts" / "benchmark_inkling.py"))


@pytest.mark.parametrize(
    ("content", "finish", "status", "truncated", "correct"),
    [
        ("B", "stop", "valid", False, True),
        ("Final answer: b.", "stop", "valid", False, True),
        ("D", "stop", "valid", False, False),
        ("", "length", "empty", True, False),
        ("B", "length", "valid", True, False),
        ("B or D", "stop", "malformed", False, False),
        (" ", "stop", "empty", False, False),
    ],
)
def test_scoring_uses_the_completed_visible_answer(
    content: str, finish: str, status: str, truncated: bool, correct: bool
) -> None:
    row = INKLING["score_response"](
        {
            "finish_reason": finish,
            "message": {"content": content, "reasoning_content": "B"},
        },
        "B",
    )
    assert row["answer_status"] == status
    assert row["truncated"] == truncated
    assert row["correct"] == correct


def test_corrected_sets_are_balanced_reproducible_and_graph_disjoint() -> None:
    config = ExperimentConfig.load(REPO / "configs" / "pilot.toml")
    task = GraphTask(config.n_nodes)
    legacy_test = generate_examples(
        task, "test", config.train_hops, config.eval_per_hop, config.seed + 2
    )
    legacy_ood = generate_examples(
        task,
        "test",
        config.ood_hops,
        config.eval_per_hop,
        config.seed + 3,
        exclude=legacy_test,
    )
    make_cases = INKLING["make_cases"]
    validation = make_cases(config, 2, 20261123, validation=True)
    test = make_cases(config, 2, 20261123, validation=False)
    assert Counter(case.hops for _, case in validation) == Counter(
        {i: 2 for i in range(1, 7)}
    )
    assert Counter(case.hops for _, case in test) == Counter(
        {i: 2 for i in range(1, 7)}
    )
    test_graphs = {case.successors for _, case in test}
    assert test_graphs.isdisjoint(case.successors for _, case in validation)
    assert test_graphs.isdisjoint(case.successors for case in legacy_test + legacy_ood)
    assert test == make_cases(config, 2, 20261123, validation=False)
