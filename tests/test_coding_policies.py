import json

import pytest

from looplab.coding_challenges import challenges
from looplab.coding_eval import validate
from looplab.coding_policies import (
    Case,
    fit_threshold,
    matched_random,
    public_retry,
    self_forecast,
)


def test_challenges_are_reproducible_with_disjoint_examples():
    first = challenges()
    assert first == challenges()
    assert sum(case.split == "calibration" for case in first.values()) == 3
    assert sum(case.split == "test" for case in first.values()) == 5
    for case in first.values():
        public = {json.dumps(args) for args, _ in case.public}
        hidden = {json.dumps(args) for args, _ in case.task.tests}
        assert not public & hidden
        assert len(hidden) == len(case.task.tests)
        assert len(hidden) >= 20


def test_new_grading_allows_literal_constants_without_module_actions():
    source = "MOD = 17\ndef solve(n): return n % MOD"
    validate(source, allow_literal_initializers=True)
    validate("def solve(n): return n % (10 ** 18)", allow_literal_initializers=True)
    with pytest.raises(ValueError):
        validate("def solve(n): return 10 ** n", allow_literal_initializers=True)
    with pytest.raises(ValueError):
        validate(source)
    with pytest.raises(ValueError):
        validate(
            "MOD = len([])\ndef solve(n): return n", allow_literal_initializers=True
        )
    with pytest.raises(ValueError):
        validate("import sys\ndef solve(n): return n", allow_literal_initializers=True)


def response(depth, correct=True, failed=(), prompt=100, completion=250):
    return {
        "passes": depth,
        "correct": correct,
        "public_failed": failed,
        "public_seconds": 0.12,
        "seconds": 4.0,
        "layer_tokens": depth * 100,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "finish_reason": "stop",
    }


def test_verifier_only_routes_on_public_and_charges_each_attempt():
    shallow = response(1, correct=False, failed=(0,))
    medium = response(2)
    deep = response(3)
    repair = response(3, correct=False)
    forecast = {**response(1), "selected_passes": 3}
    case = Case("a", {1: shallow, 2: medium, 3: deep}, forecast, repair)
    ladder = public_retry(case, (1, 2, 3))
    assert ladder.calls == (shallow, medium)
    assert ladder.public_time == 0.24
    assert public_retry(case, (1, 3), feedback=True).calls == (shallow, repair)
    assert self_forecast(case).calls == (forecast, deep)
    shallow["public_failed"] = ()
    assert public_retry(case, (1, 3)).calls == (shallow,)


def test_calibration_prefers_no_threshold_if_fixed_one_already_wins():
    easy = Case("early", {1: response(1), 2: response(2), 3: response(3)}, {}, None)
    fitted = fit_threshold([easy], after_generation=False)
    assert fitted["chosen_threshold"] is None


def test_work_matching_can_skip_a_dominated_depth():
    rows = {
        depth: {
            "tasks": 2,
            "solved": accuracy * 2,
            "accuracy": accuracy,
            "mean_layer_tokens": cost,
            "mean_seconds": 10,
            "mean_model_calls": 1,
            "mean_passes_spent": depth,
        }
        for depth, accuracy, cost in ((1, 0.5, 100), (2, 0.0, 200), (3, 1.0, 300))
    }
    result = matched_random(rows, 200)
    assert result["probabilities"] == {1: 0.5, 3: 0.5}
    assert result["accuracy"] == 0.75
    assert matched_random(rows, 301) is None
