"""Learn and evaluate depth routing on a heterogeneous, paired graph benchmark."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from looplab.inkling_runtime import read_report, save_report
from looplab.learned_depth import (
    MIXED_FEATURES,
    Action,
    Outcome,
    choose,
    fit,
    identity,
    score,
    shorten,
)

CAPS = (192, 256, 320, 384, 512)
ACTIONS = tuple(Action(depth, cap) for depth in (1, 2, 3) for cap in CAPS)
THRESHOLDS = (0.4, 0.5, 0.6, 0.7, 0.8, 0.87, 0.93, 0.97, 1.0)
REWARDS = (0, 0.035, 0.075, 0.15, 0.3, 0.6, 1.2)
Record = dict[str, dict[Action, Outcome]]


def measurement_digest(raw: dict) -> str:
    data = {key: raw[key] for key in ("settings", "answers")}
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def combine(first: dict, additional: dict) -> dict:
    shared = (
        "context",
        "cap",
        "cpu_expert_layers",
        "model_sha256",
        "binary_sha256",
        "depths",
    )
    if any(first["settings"][k] != additional["settings"][k] for k in shared):
        raise ValueError(
            "Measurements must use the same model, runtime and decoding limits"
        )
    cases = first["settings"]["cases"] + additional["settings"]["cases"]
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique across sources")
    return {
        "settings": {**first["settings"], "cases": cases},
        "answers": first["answers"] + additional["answers"],
    }


def outcomes(raw: dict) -> Record:
    if raw["settings"]["cap"] != CAPS[-1] or raw["settings"]["depths"] != [1, 2, 3]:
        raise ValueError(
            "Expected native measurements of three depths at a 512-token cap"
        )
    out: Record = {case["id"]: {} for case in raw["settings"]["cases"]}
    for row in raw["answers"]:
        for cap in CAPS:
            action = Action(row["requested_depth"], cap)
            point = out[row["id"]]
            if action not in ACTIONS or action in point or row["cap"] != CAPS[-1]:
                raise ValueError("Unexpected or duplicate recorded action")
            point[action] = shorten(
                prompt=row["prompt_tokens"],
                generated=row["generated_tokens"],
                correct=row["correct"],
                completed=row["eos"],
                cap=cap,
            )
    if any(set(point) != set(ACTIONS) for point in out.values()):
        raise ValueError("Finish all three depth measurements per case before analysis")
    return out


def run_policy(case: dict, policy: dict) -> Action:
    if "by_stratum" in policy:
        return Action(*policy["by_stratum"].get(case["stratum"], policy["fallback"]))
    return choose(case, policy)


def fixed_grid(cases: list[dict], observed: Record) -> list[dict]:
    return [
        {"action": list(action), **score([action] * len(cases), cases, observed)}
        for action in ACTIONS
    ]


def best(rows: list[dict]) -> dict:
    return min(rows, key=lambda row: (-row["solved"], row["mean_work"]))


def train_policies(train: list[dict], validation: list[dict], observed: Record) -> dict:
    baseline = best(fixed_grid(validation, observed))
    fitted = fit(train, observed, actions=ACTIONS, mixed=True)
    fallback = baseline["action"]
    models = [
        {
            "mixed": True,
            "features": list(MIXED_FEATURES),
            "estimates": fitted,
            "threshold": threshold,
            "fallback": fallback,
        }
        for threshold in THRESHOLDS
    ]
    strata = sorted({case["stratum"] for case in train})
    tables = {
        stratum: fixed_grid(
            [case for case in train if case["stratum"] == stratum], observed
        )
        for stratum in strata
    }
    lookup = [
        {
            "cost_weight": penalty,
            "fallback": fallback,
            "by_stratum": {
                key: min(
                    rows,
                    key=lambda row: (
                        -(
                            row["solved"] / row["n"]
                            - penalty * row["mean_work"] / 20000
                        ),
                        row["mean_work"],
                    ),
                )["action"]
                for key, rows in tables.items()
            },
        }
        for penalty in REWARDS
    ]
    lookup.append(
        {
            "by_stratum": {key: fallback for key in strata},
            "cost_weight": None,
            "fallback": fallback,
        }
    )

    def calibrate(options: list[dict]) -> dict:
        scored = [
            {
                "model": option,
                **score(
                    [run_policy(case, option) for case in validation],
                    validation,
                    observed,
                ),
            }
            for option in options
        ]
        eligible = [row for row in scored if row["solved"] >= baseline["solved"]]
        selected = min(eligible, key=lambda row: (row["mean_work"], -row["solved"]))
        return {
            "model": selected["model"],
            "calibration_score": {k: v for k, v in selected.items() if k != "model"},
        }

    return {
        "fixed": baseline,
        "regression": calibrate(models),
        "stratum_lookup": calibrate(lookup),
    }


def oracle_frontier(cases: list[dict], observed: Record) -> dict[int, int]:
    """Minimum total work for each attainable correct-answer count, with hindsight."""
    frontier = {0: 0}
    for case in cases:
        updated: dict[int, int] = {}
        for correct, total in frontier.items():
            for action, row in observed[case["id"]].items():
                solved = correct + int(row.correct)
                work = total + row.work(action)
                updated[solved] = min(updated.get(solved, work), work)
        frontier = updated
    return frontier


def same_case_oracle(cases: list[dict], observed: Record, reference: Action) -> float:
    total = 0
    for case in cases:
        rows = observed[case["id"]]
        target = rows[reference].correct
        total += min(row.work(a) for a, row in rows.items() if row.correct >= target)
    return total / len(cases)


def comparison(
    cases: list[dict], observed: Record, choices: list[Action], reference: Action
) -> dict:
    targets = [observed[case["id"]] for case in cases]
    actual = np.array(
        [
            rows[choice].work(choice)
            for rows, choice in zip(targets, choices, strict=True)
        ]
    )
    fixed = np.array([rows[reference].work(reference) for rows in targets])
    solved = np.array(
        [rows[choice].correct for rows, choice in zip(targets, choices, strict=True)]
    )
    fixed_solved = np.array([rows[reference].correct for rows in targets])
    both_solved = solved & fixed_solved
    both_failed = ~solved & ~fixed_solved
    delta = solved.astype(int) - fixed_solved
    rng = np.random.default_rng(656133)
    groups = [
        [i for i, case in enumerate(cases) if case["stratum"] == stratum]
        for stratum in sorted({c["stratum"] for c in cases})
    ]
    idx = np.concatenate(
        [rng.choice(group, size=(5000, len(group))) for group in groups], axis=1
    )
    return {
        "accuracy_change": float(delta.mean()),
        "accuracy_ci": np.quantile(delta[idx].mean(axis=1), (0.025, 0.975)).tolist(),
        "work_savings": float(1 - actual.sum() / fixed.sum()),
        "work_savings_ci": np.quantile(
            1 - actual[idx].sum(axis=1) / fixed[idx].sum(axis=1), (0.025, 0.975)
        ).tolist(),
        "new_solves": int((delta == 1).sum()),
        "lost_solves": int((delta == -1).sum()),
        "shared_solves": int(both_solved.sum()),
        "work_savings_on_shared_solves": float(
            1 - actual[both_solved].sum() / fixed[both_solved].sum()
        )
        if both_solved.any()
        else None,
        "work_saved_on_joint_failures": int((fixed - actual)[both_failed].sum()),
    }


def full_cap_summary(cases: list[dict], rows: dict[tuple[str, int], dict]) -> dict:
    groups = {stratum: [] for stratum in sorted({c["stratum"] for c in cases})}
    for case in cases:
        groups[case["stratum"]].append(case["id"])
    result = {}
    for stratum, ids in groups.items():
        result[stratum] = {}
        for depth in (1, 2, 3):
            measured = [rows[case_id, depth] for case_id in ids]
            result[stratum][str(depth)] = {
                "solved": sum(row["correct"] for row in measured),
                "n": len(measured),
                "capped": sum(not row["eos"] for row in measured),
                "malformed_completed": sum(
                    row["eos"] and row["prediction"] is None for row in measured
                ),
                "mean_generated_tokens": float(
                    np.mean([row["generated_tokens"] for row in measured])
                ),
                "median_wall_seconds": float(
                    np.median([row["wall_seconds"] for row in measured])
                ),
            }
    return result


def evaluate(raw: dict) -> dict:
    cases = raw["settings"]["cases"]
    if len({identity(case) for case in cases}) != len(cases):
        raise ValueError("Each split must contain different graphs")
    obs = outcomes(raw)
    splits = {
        name: [c for c in cases if c["split"] == name]
        for name in ("train", "validation", "test")
    }
    policies = train_policies(splits["train"], splits["validation"], obs)
    test = splits["test"]
    grid = fixed_grid(test, obs)
    strongest = best(grid)
    frontier = oracle_frontier(test, obs)
    target = strongest["solved"]
    oracle_work = min(work for k, work in frontier.items() if k >= target) / len(test)
    oracle_strict = same_case_oracle(test, obs, Action(*strongest["action"]))
    cheapest_correct = {
        case["id"]: min(
            (
                row.work(action)
                for action, row in obs[case["id"]].items()
                if row.correct
            ),
            default=None,
        )
        for case in test
    }
    evaluated = {}
    for name in ("regression", "stratum_lookup"):
        selected = [run_policy(case, policies[name]["model"]) for case in test]
        metrics = score(selected, test, obs)
        matched = [row for row in grid if row["solved"] >= metrics["solved"]]
        selections = []
        for case, action in zip(test, selected, strict=True):
            case_id = case["id"]
            outcome = obs[case_id][action]
            work = outcome.work(action)
            selections.append(
                {
                    "id": case_id,
                    "action": list(action),
                    "correct": outcome.correct,
                    "work": work,
                    "cheapest_correct_work": cheapest_correct[case_id],
                    "matched_cheapest_correct_work": outcome.correct
                    and work == cheapest_correct[case_id],
                }
            )
        evaluated[name] = {
            **metrics,
            "minimum_cost_solves": sum(
                s["matched_cheapest_correct_work"] for s in selections
            ),
            "selection_counts": [
                {"action": list(a), "n": n}
                for a, n in sorted(Counter(selected).items())
            ],
            "against_validation_fixed": comparison(
                test, obs, selected, Action(*policies["fixed"]["action"])
            ),
            "against_strongest_test_fixed": comparison(
                test, obs, selected, Action(*strongest["action"])
            ),
            "cheapest_fixed_matching_its_accuracy": min(
                matched, key=lambda r: (r["mean_work"], -r["solved"])
            )
            if matched
            else None,
            "selections": selections,
        }
    rows = {(row["id"], row["requested_depth"]): row for row in raw["answers"]}
    witnesses = []
    for case in test:
        shallow = rows[case["id"], 1]
        deep = [d for d in (2, 3) if rows[case["id"], d]["correct"]]
        if not shallow["correct"] and deep:
            shallow_status = "capped"
            if shallow["eos"]:
                shallow_status = (
                    "unparseable_completed"
                    if shallow["prediction"] is None
                    else "incorrect_completed"
                )
            witnesses.append(
                {
                    "id": case["id"],
                    "shallow_status": shallow_status,
                    "successful_deeper": deep,
                    "shallow_prediction": shallow["prediction"],
                    "target": case["target"],
                }
            )
    return {
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "policies": policies,
        "test_grid": grid,
        "strongest_test_fixed": strongest,
        "validation_fixed_test_score": score(
            [Action(*policies["fixed"]["action"])] * len(test), test, obs
        ),
        "learned_test": evaluated,
        "by_stratum_at_full_cap": full_cap_summary(test, rows),
        "all_samples_by_stratum_at_full_cap": full_cap_summary(cases, rows),
        "deeper_rescues_at_full_cap": witnesses,
        "hindsight": {
            "target_solved": target,
            "maximum_attainable_solves": sum(
                w is not None for w in cheapest_correct.values()
            ),
            "oracle_mean_work": oracle_work,
            "oracle_work_savings": 1 - oracle_work / strongest["mean_work"],
            "oracle_preserving_fixed_correct_cases_mean_work": oracle_strict,
            "oracle_preserving_fixed_correct_cases_savings": 1
            - oracle_strict / strongest["mean_work"],
            "oracle_frontier_total_work": frontier,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--additional", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = read_report(args.live)
    sources = {args.live.name: measurement_digest(raw)}
    if args.additional:
        additional = read_report(args.additional)
        sources[args.additional.name] = measurement_digest(additional)
        raw = combine(raw, additional)
    result = evaluate(raw)
    result["source_sha256"] = sources
    save_report(args.output, result)


if __name__ == "__main__":
    main()
