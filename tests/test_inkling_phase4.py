import platform

import pytest

from looplab.coding_eval import grade, tasks, validate, verify_worker
from looplab.inkling_policies import Observation, Pair, compare, fit_router


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef solve(x): return x",
        "def solve(x): return open(x)",
        "def solve(x): return x.__class__",
        "def solve(x): return x.read()",
        "@sorted\ndef solve(x): return x",
        "answer = 42",
    ],
)
def test_coding_gate_rejects_unsupported_programs(source):
    with pytest.raises(ValueError):
        validate(source)


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS isolation backend")
def test_coding_eval_scores_hidden_cases_in_the_sandbox():
    verify_worker()
    task = tasks()["merge-intervals"]
    code = """```python
def solve(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
```"""
    assert grade(code, task) == {
        "status": "passed",
        "tests_passed": len(task.tests),
        "tests_total": len(task.tests),
    }
    assert grade("def solve(x): return []", task)["status"] == "failed"
    assert grade("def solve(x): return open(x)", task)["status"] == "restricted"


def observation(correct, work, complete=True):
    return Observation(
        correct, tokens=4, layer_tokens=work, seconds=work / 10, complete=complete
    )


def test_retry_charges_both_calls_and_does_not_use_correctness_as_trigger():
    rows = [
        Pair("a", 1, observation(False, 10, complete=False), observation(True, 20)),
        Pair("b", 1, observation(False, 10), observation(True, 20)),
    ]
    policies = compare(rows, {1: 1})
    retry = policies["retry_if_incomplete_or_malformed"]
    assert retry["correct"] == 1
    assert retry["mean_calls"] == 1.5
    assert retry["mean_depth_sum"] == 2.5
    assert retry["mean_layer_tokens"] == 20
    assert policies["random_work_matched_to_retry"]["probability_of_three"] == 1
    assert policies["oracle_cheapest_correct"]["correct"] == 2


def test_router_learns_hop_dependency_without_heldout_outcomes():
    history = [
        Pair(f"{hop}-{i}", hop, observation(hop == 1, 10), observation(True, 20))
        for hop in (1, 6)
        for i in range(12)
    ]
    fitted = fit_router(history)
    assert fitted["selected"]["depth_by_hops"] == {1: 1, 6: 3}
    assert fitted["train_cases"] + fitted["calibration_cases"] == len(history)
