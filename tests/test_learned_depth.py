import numpy as np

from looplab.learned_depth import (
    BASELINE,
    Action,
    Outcome,
    choose,
    feature_vector,
    identity,
    shorten,
)


def graph():
    return {
        "hops": 1,
        "start": "A",
        "target": "B",
        "edges": [["B", "C"], ["C", "A"], ["A", "B"]],
    }


def test_lower_budget_requires_completion_and_charges_truncated_tokens():
    completed = {"prompt": 100, "generated": 125, "correct": True, "completed": True}
    assert shorten(**completed, cap=96) == Outcome(False, 100, 96)
    assert shorten(**completed, cap=125) == Outcome(True, 100, 125)
    assert shorten(**{**completed, "completed": False}, cap=125) == Outcome(
        False, 100, 125
    )
    assert shorten(**completed, cap=192).work(Action(3, 192)) == 48 * 225


def test_features_use_prompt_only_and_canonical_identity_ignores_edge_order():
    case = graph()
    np.testing.assert_equal(
        feature_vector(case), feature_vector({**case, "target": "C"})
    )
    reversed_rows = {**case, "edges": case["edges"][::-1]}
    assert identity(case) == identity(reversed_rows)
    assert feature_vector(case)[-1] != feature_vector(reversed_rows)[-1]


def test_controller_prefers_lower_work_only_above_threshold():
    def constant(bias):
        return [bias, 0, 0, 0]

    models = [
        {
            "depth": 1,
            "cap": 96,
            "success_weights": constant(0),
            "work_weights": constant(4),
        },
        {
            "depth": 1,
            "cap": 160,
            "success_weights": constant(3),
            "work_weights": constant(6),
        },
        {
            "depth": 2,
            "cap": 128,
            "success_weights": constant(4),
            "work_weights": constant(10),
        },
    ]
    assert choose(graph(), {"estimates": models, "threshold": 0.9}) == Action(1, 160)
    assert choose(graph(), {"estimates": models, "threshold": 1}) == BASELINE
