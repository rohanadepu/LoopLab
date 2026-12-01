from looplab.learned_depth import Action, Outcome
from looplab.mixed_depth import (
    measurement_digest,
    oracle_frontier,
    outcomes,
    same_case_oracle,
)


def test_oracle_frontier_accounts_for_failures_and_checks_accuracy_constraint():
    cheap, deep = Action(1, 96), Action(3, 192)
    cases = [{"id": "a"}, {"id": "b"}]
    observed = {
        "a": {cheap: Outcome(False, 10, 5), deep: Outcome(True, 10, 10)},
        "b": {cheap: Outcome(True, 10, 5), deep: Outcome(False, 10, 10)},
    }
    assert oracle_frontier(cases, observed) == {0: 1320, 1: 720, 2: 1320}
    assert same_case_oracle(cases, observed, deep) == 660


def test_paired_replay_charges_the_cap_and_requires_a_completed_answer():
    report = {
        "settings": {"cap": 512, "depths": [1, 2, 3], "cases": [{"id": "a"}]},
        "answers": [
            {
                "id": "a",
                "requested_depth": depth,
                "cap": 512,
                "prompt_tokens": 100,
                "generated_tokens": tokens,
                "correct": eos,
                "eos": eos,
            }
            for depth, tokens, eos in [(1, 300, True), (2, 512, False), (3, 192, True)]
        ],
    }
    points = outcomes(report)["a"]
    assert points[Action(1, 256)] == Outcome(False, 100, 256)
    assert points[Action(1, 320)] == Outcome(True, 100, 300)
    assert points[Action(2, 512)] == Outcome(False, 100, 512)
    assert points[Action(3, 192)] == Outcome(True, 100, 192)
    assert measurement_digest(report) == measurement_digest(
        {**report, "confirmation": {}}
    )
