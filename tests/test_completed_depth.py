import io
import re
from contextlib import redirect_stdout

from looplab.completed_depth import evaluate, freeze, random_fixed, rescues, select
from looplab.completed_tasks import FAMILIES, SPLITS, dataset


def test_case_labels_match_python_and_exhaustive_routes():
    cases = [case for split in SPLITS for case in dataset(split, FAMILIES, 8)]
    assert cases == [case for split in SPLITS for case in dataset(split, FAMILIES, 8)]
    assert len({case["prompt"] for case in cases}) == len(cases)
    for case in cases:
        if case["family"] in ("routes", "route_ties"):
            edges = re.findall(r"([A-Z])->([A-Z]) costs ([0-9]+)", case["prompt"])

            def walk(node: str) -> list[int]:
                if node == "T":
                    return [0]
                return [
                    int(cost) + suffix
                    for a, b, cost in edges
                    if a == node
                    for suffix in walk(b)
                ]

            costs = walk("S")
            expected = (
                costs.count(min(costs))
                if case["family"] == "route_ties"
                else min(costs)
            )
            assert expected == case["target"]
        else:
            program = case["prompt"].split("```python\n")[1].split("\n```")[0]
            stream = io.StringIO()
            with redirect_stdout(stream):
                exec(program, {})
            assert int(stream.getvalue()) == case["target"]


def test_rescues_separate_completed_errors_from_capped_and_malformed_answers():
    predictions = {
        "wrong": (True, 4),
        "budget": (False, None),
        "format": (True, None),
    }
    cases = [{"id": key, "family": "floor", "target": 1} for key in predictions]
    measured = {
        (key, depth): {
            "eos": finished if depth == 1 else True,
            "correct": depth > 1,
            "prediction": prediction if depth == 1 else 1,
            "generated_tokens": 12,
        }
        for key, (finished, prediction) in predictions.items()
        for depth in (1, 2, 3)
    }
    tagged = {row["id"]: row["shallow_status"] for row in rescues(cases, measured)}
    assert tagged == {
        "wrong": "wrong_integer",
        "budget": "capped",
        "format": "malformed",
    }


def test_compute_matched_random_uses_best_fixed_mixture_at_the_target_cost():
    grid = [
        {"action": [1, 2000], "mean_work": 10, "solved": 1},
        {"action": [2, 2000], "mean_work": 20, "solved": 2},
        {"action": [3, 2000], "mean_work": 30, "solved": 5},
    ]
    assert random_fixed(grid, 20) == {
        "expected_solves": 3.0,
        "mean_work": 20,
        "depth_probabilities": {1: 0.5, 3: 0.5},
    }
    assert random_fixed(grid, 9) is None


def test_frozen_lookup_routes_a_held_out_fixture_without_losing_solves():
    families = ("fold", "route_ties")

    def measurements(cases):
        answers = []
        for case in cases:
            for depth in (1, 2, 3):
                correct = depth > 1 or case["family"] == "fold"
                answers.append(
                    {
                        "id": case["id"],
                        "requested_depth": depth,
                        "cap": 2048,
                        "prediction": case["target"] + int(not correct),
                        "correct": correct,
                        "eos": True,
                        "generated_tokens": 200,
                        "prompt_tokens": 100,
                        "wall_seconds": 1,
                    }
                )
        return {
            "settings": {"cap": 2048, "depths": [1, 2, 3], "cases": cases},
            "answers": answers,
        }

    plan = select(measurements(dataset("pilot", families, 2)))
    assert plan["families"] == list(families)
    frozen = freeze(
        plan,
        measurements(
            dataset("train", families, 4) + dataset("validation", families, 4)
        ),
    )
    evaluated = evaluate(frozen, measurements(dataset("test", families, 8)))
    lookup = evaluated["policies"]["family_lookup"]
    assert lookup["solved"] == evaluated["best_fixed_on_test"]["solved"] == 16
    assert lookup["against_best_fixed"]["work_savings_on_shared_solves"] > 0
    assert len(evaluated["deeper_rescues"]) == 8
