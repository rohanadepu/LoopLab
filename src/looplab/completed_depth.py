"""Select informative pilot families, freeze routers, and score fresh paired data."""

import argparse
import hashlib
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from looplab.completed_tasks import FAMILIES, dataset
from looplab.inkling_runtime import read_report, save_report
from looplab.learned_depth import Action, Outcome, choose, fit, score
from looplab.mixed_depth import (
    Record,
    best,
    comparison,
    measurement_digest,
    oracle_frontier,
)

COUNTS = {"train": 4, "validation": 4, "test": 8}
THRESHOLDS = (0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
PENALTIES = (0, 0.04, 0.10, 0.25, 0.5, 1.0)


def collect(report: dict) -> tuple[list[dict], tuple[Action, ...], dict, Record]:
    settings = report["settings"]
    cases = settings["cases"]
    by_id = {case["id"]: case for case in cases}
    if len(by_id) != len(cases) or len({case["prompt"] for case in cases}) != len(
        cases
    ):
        raise ValueError("Case IDs and prompts must be unique")
    if settings["depths"] != [1, 2, 3]:
        raise ValueError("Expected all three depths")
    actions = tuple(Action(depth, settings["cap"]) for depth in settings["depths"])
    rows = {}
    observed: Record = {case["id"]: {} for case in cases}
    for row in report["answers"]:
        case_id = row["id"]
        action = Action(row["requested_depth"], row["cap"])
        key = (case_id, action.depth)
        correct = row["eos"] and row["prediction"] == by_id[case_id]["target"]
        if (
            action not in actions
            or key in rows
            or correct != row["correct"]
            or not 0 < row["generated_tokens"] <= action.cap
            or (not row["eos"] and row["generated_tokens"] != action.cap)
        ):
            raise ValueError(f"Invalid measurement for {case_id} at {action}")
        rows[key] = row
        observed[case_id][action] = Outcome(
            correct, row["prompt_tokens"], row["generated_tokens"]
        )
    if any(set(points) != set(actions) for points in observed.values()):
        raise ValueError("Collect a complete paired sweep before analysis")
    if any(
        len({row.prompt_tokens for row in points.values()}) != 1
        for points in observed.values()
    ):
        raise ValueError("Paired depths must process the same number of prompt tokens")
    return cases, actions, rows, observed


def status(row: dict) -> str:
    if not row["eos"]:
        return "capped"
    if row["correct"]:
        return "correct"
    return "malformed" if row["prediction"] is None else "wrong_integer"


def rescues(cases: list[dict], rows: dict) -> list[dict]:
    result = []
    for case in cases:
        case_id = case["id"]
        first = rows[case_id, 1]
        deep = [depth for depth in (2, 3) if rows[case_id, depth]["correct"]]
        if not first["correct"] and deep:
            result.append(
                {
                    "id": case_id,
                    "family": case["family"],
                    "target": case["target"],
                    "shallow_status": status(first),
                    "shallow_prediction": first["prediction"],
                    "shallow_generated_tokens": first["generated_tokens"],
                    "successful_deeper": {
                        str(depth): rows[case_id, depth]["generated_tokens"]
                        for depth in deep
                    },
                }
            )
    return result


def summarize(cases: list[dict], rows: dict) -> dict:
    result = {}
    for family in sorted({case["family"] for case in cases}):
        group = [case for case in cases if case["family"] == family]
        result[family] = {}
        for depth in (1, 2, 3):
            paired = [rows[case["id"], depth] for case in group]
            counts = Counter(status(row) for row in paired)
            result[family][str(depth)] = {
                label: counts[label]
                for label in ("correct", "wrong_integer", "capped", "malformed")
            } | {
                "median_seconds": float(
                    np.median([row["wall_seconds"] for row in paired])
                )
            }
    return result


def protocol(report: dict) -> dict:
    return {k: v for k, v in report["settings"].items() if k != "cases"}


def merge_pilots(first: dict, second: dict) -> dict:
    if protocol(first) != protocol(second):
        raise ValueError("Pilot protocols must match before combining")
    return {
        "settings": {
            **protocol(first),
            "cases": first["settings"]["cases"] + second["settings"]["cases"],
        },
        "answers": first["answers"] + second["answers"],
    }


def select(pilot: dict) -> dict:
    cases, _, rows, _ = collect(pilot)
    if any(case["split"] != "pilot" for case in cases):
        raise ValueError("Family selection uses pilot cases only")
    summaries = summarize(cases, rows)
    evidence = rescues(cases, rows)
    qualified = []
    for family, depths in summaries.items():
        if family == "fold":
            continue
        correct = sum(row["correct"] for row in depths.values())
        wrong = sum(row["wrong_integer"] for row in depths.values())
        total = 3 * sum(case["family"] == family for case in cases)
        if 3 * (correct + wrong) >= 2 * total:
            complete_rescues = sum(
                row["family"] == family and row["shallow_status"] == "wrong_integer"
                for row in evidence
            )
            if complete_rescues:
                qualified.append((complete_rescues, wrong, family))
    ranked = sorted(qualified, reverse=True)
    families = ["fold", *(row[2] for row in ranked[:2])]
    return {
        "families": families,
        "qualified_stress_families": [row[2] for row in ranked],
        "counts_per_family": COUNTS,
        "protocol": protocol(pilot),
        "pilot_sha256": measurement_digest(pilot),
        "pilot_summary": summaries,
        "pilot_rescues": evidence,
        "pilot_prompts": [case["prompt"] for case in cases],
    }


def validate(report: dict, plan: dict, splits: tuple[str, ...]) -> tuple:
    cases, actions, rows, observed = collect(report)
    expected = [
        case
        for split in splits
        for case in dataset(
            split, tuple(plan["families"]), plan["counts_per_family"][split]
        )
    ]
    if protocol(report) != plan["protocol"] or cases != expected:
        raise ValueError("Measurements differ from the frozen study plan")
    if {case["prompt"] for case in cases}.intersection(plan["pilot_prompts"]):
        raise ValueError("Pilot prompt leaked into a later split")
    return cases, actions, rows, observed


def features(case: dict) -> NDArray[np.float64]:
    return np.array(
        [1, case["difficulty"], *(case["family"] == name for name in FAMILIES)],
        dtype=float,
    )


def policy_action(case: dict, model: dict) -> Action:
    if "by_family" in model:
        return Action(*model["by_family"].get(case["family"], model["fallback"]))
    return choose(case, model, features=features)


def fixed_grid(
    cases: list[dict], actions: tuple[Action, ...], observed: Record
) -> list[dict]:
    return [
        {"action": list(action), **score([action] * len(cases), cases, observed)}
        for action in actions
    ]


def freeze(plan: dict, report: dict) -> dict:
    cases, actions, _, observed = validate(report, plan, ("train", "validation"))
    train = [case for case in cases if case["split"] == "train"]
    calibration = [case for case in cases if case["split"] == "validation"]
    baseline = best(fixed_grid(calibration, actions, observed))
    fallback = baseline["action"]
    estimates = fit(train, observed, actions=actions, features=features)
    regression = [
        {"threshold": threshold, "estimates": estimates, "fallback": fallback}
        for threshold in THRESHOLDS
    ]
    tables = {
        family: fixed_grid(
            [case for case in train if case["family"] == family], actions, observed
        )
        for family in plan["families"]
    }
    lookup = [
        {
            "penalty": penalty,
            "fallback": fallback,
            "by_family": {
                family: min(
                    table,
                    key=lambda row: (
                        -row["solved"] / row["n"] + penalty * row["mean_work"] / 20000,
                        row["mean_work"],
                    ),
                )["action"]
                for family, table in tables.items()
            },
        }
        for penalty in PENALTIES
    ]
    lookup.append(
        {
            "penalty": None,
            "fallback": fallback,
            "by_family": {family: fallback for family in tables},
        }
    )

    def calibrate(models: list[dict]) -> dict:
        rows = [
            {
                "model": model,
                "validation": score(
                    [policy_action(case, model) for case in calibration],
                    calibration,
                    observed,
                ),
            }
            for model in models
        ]
        return min(
            (row for row in rows if row["validation"]["solved"] >= baseline["solved"]),
            key=lambda row: (
                row["validation"]["mean_work"],
                -row["validation"]["solved"],
            ),
        )

    return {
        "plan": plan,
        "calibration_fixed": baseline,
        "training_sha256": measurement_digest(report),
        "training_prompts": [case["prompt"] for case in cases],
        "feature_names": ["bias", "within_family_difficulty", *FAMILIES],
        "policies": {
            "regression": calibrate(regression),
            "family_lookup": calibrate(lookup),
        },
    }


def random_fixed(grid: list[dict], target: float) -> dict | None:
    rows = sorted(grid, key=lambda row: row["mean_work"])
    mixtures = [
        (row["solved"], {row["action"][0]: 1.0})
        for row in rows
        if row["mean_work"] == target
    ]
    for low, high in combinations(rows, 2):
        if low["mean_work"] < target < high["mean_work"]:
            p = (target - low["mean_work"]) / (high["mean_work"] - low["mean_work"])
            mixtures.append(
                (
                    (1 - p) * low["solved"] + p * high["solved"],
                    {low["action"][0]: 1 - p, high["action"][0]: p},
                )
            )
    if not mixtures:
        return None
    solves, probabilities = max(mixtures, key=lambda item: item[0])
    return {
        "expected_solves": solves,
        "mean_work": target,
        "depth_probabilities": probabilities,
    }


def evaluate(frozen: dict, report: dict) -> dict:
    cases, actions, rows, observed = validate(report, frozen["plan"], ("test",))
    if {case["prompt"] for case in cases}.intersection(frozen["training_prompts"]):
        raise ValueError("Training or validation prompt leaked into the test split")

    def measured_time(choices: list[Action]) -> dict:
        timings = [
            rows[case["id"], action.depth]["wall_seconds"]
            for case, action in zip(cases, choices, strict=True)
        ]
        return {
            "mean_native_seconds": float(np.mean(timings)),
            "median_native_seconds": float(np.median(timings)),
        }

    grid = fixed_grid(cases, actions, observed)
    for row in grid:
        row.update(measured_time([Action(*row["action"])] * len(cases)))
    strongest = best(grid)
    fixed = Action(*strongest["action"])
    calibration = Action(*frozen["calibration_fixed"]["action"])
    groups = [{**case, "stratum": case["family"]} for case in cases]
    paired = {case["id"]: observed[case["id"]] for case in cases}
    minima = {
        case_id: min(
            (row.work(action) for action, row in outcomes.items() if row.correct),
            default=None,
        )
        for case_id, outcomes in paired.items()
    }
    one = actions[0]
    cheap_shallow = [
        case_id
        for case_id, outcomes in paired.items()
        if outcomes[one].correct
        and any(outcomes[a].correct for a in actions[1:])
        and all(
            outcomes[one].work(one) < outcomes[a].work(a)
            for a in actions[1:]
            if outcomes[a].correct
        )
    ]
    evaluated = {}
    for name, fitted in frozen["policies"].items():
        choices = [policy_action(case, fitted["model"]) for case in cases]
        aggregate = score(choices, cases, observed)
        compatible_fixed = [row for row in grid if row["solved"] >= aggregate["solved"]]
        selections = [
            {
                "id": case["id"],
                "depth": action.depth,
                "correct": paired[case["id"]][action].correct,
                "work": paired[case["id"]][action].work(action),
                "cheapest_correct_work": minima[case["id"]],
            }
            for case, action in zip(cases, choices, strict=True)
        ]
        evaluated[name] = {
            **aggregate,
            **measured_time(choices),
            "minimum_cost_solves": sum(
                row["correct"] and row["work"] == row["cheapest_correct_work"]
                for row in selections
            ),
            "against_best_fixed": comparison(groups, observed, choices, fixed),
            "against_calibration_fixed": comparison(
                groups, observed, choices, calibration
            ),
            "cheapest_fixed_matching_accuracy": min(
                compatible_fixed,
                key=lambda row: (row["mean_work"], -row["solved"]),
                default=None,
            ),
            "compute_matched_random": random_fixed(grid, aggregate["mean_work"]),
            "selections": selections,
        }
    frontier = oracle_frontier(cases, observed)
    oracle_cost = min(
        work for solved, work in frontier.items() if solved >= strongest["solved"]
    ) / len(cases)
    fixed_correct_work = sum(
        outcomes[fixed].work(fixed)
        for outcomes in paired.values()
        if outcomes[fixed].correct
    )
    oracle_correct_work = sum(
        minima[case_id]
        for case_id, outcomes in paired.items()
        if outcomes[fixed].correct
    )
    return {
        "families": frozen["plan"]["families"],
        "n": len(cases),
        "test_sha256": measurement_digest(report),
        "fixed": grid,
        "best_fixed_on_test": strongest,
        "calibration_fixed_on_test": {
            "action": list(calibration),
            **score([calibration] * len(cases), cases, observed),
        },
        "policies": evaluated,
        "by_family": summarize(cases, rows),
        "deeper_rescues": rescues(cases, rows),
        "one_pass_strictly_cheaper_when_both_correct": cheap_shallow,
        "oracle": {
            "max_solves": max(frontier),
            "min_mean_work_at_fixed_accuracy": oracle_cost,
            "work_savings_at_fixed_accuracy": 1 - oracle_cost / strongest["mean_work"],
            "savings_on_best_fixed_correct_cases": 1
            - oracle_correct_work / fixed_correct_work
            if fixed_correct_work
            else None,
            "frontier": frontier,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "freeze", "evaluate"))
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--using", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measured = read_report(args.measured)
    if args.mode == "select":
        additional = read_report(args.using) if args.using else None
        result = select(merge_pilots(measured, additional) if additional else measured)
        result["pilot_sources"] = {args.measured.name: measurement_digest(measured)}
        if additional:
            result["pilot_sources"][args.using.name] = measurement_digest(additional)
    else:
        if args.using is None:
            parser.error("--using is required for freeze and evaluate")
        previous_bytes = args.using.read_bytes()
        previous = read_report(args.using)
        result = (freeze if args.mode == "freeze" else evaluate)(previous, measured)
        source = "plan" if args.mode == "freeze" else "frozen"
        result[f"{source}_sha256"] = hashlib.sha256(previous_bytes).hexdigest()
    save_report(args.output, result)


if __name__ == "__main__":
    main()
