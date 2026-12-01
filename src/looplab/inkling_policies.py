"""Fit and replay Inkling depth policies against paired, measured responses."""

import argparse
import json
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

TRAIN_SEED = 53781
LOW, HIGH = 1, 3
MARGINS = (-1.01, 0.0, 0.05, 0.10, 0.15, 0.25, 1.0)


@dataclass(frozen=True)
class Observation:
    correct: bool
    tokens: int
    layer_tokens: int
    seconds: float
    complete: bool


@dataclass(frozen=True)
class Pair:
    case_id: str
    hops: int
    low: Observation
    high: Observation

    def at(self, depth: int) -> Observation:
        return {LOW: self.low, HIGH: self.high}[depth]


Run = tuple[int, ...]
Policy = Callable[[Pair], Run]


def load_history(path: Path) -> list[Pair]:
    old = json.loads(path.read_text())
    runs = {
        run["passes"]: {row["case"]: row for row in run["answers"]}
        for run in old["inkling"]
        if run["passes"] in (LOW, HIGH)
    }

    def observation(depth: int, case_id: str) -> Observation:
        row = runs[depth][case_id]
        tokens = row["tokens"]
        return Observation(
            row["correct"],
            tokens["completion_tokens"],
            (12 + 12 * depth) * (tokens["prompt_tokens"] + tokens["completion_tokens"]),
            row["wall_seconds"],
            row["finish_reason"] == "stop" and row["answer_status"] == "valid",
        )

    return [
        Pair(
            case["id"],
            case["hops"],
            observation(LOW, case["id"]),
            observation(HIGH, case["id"]),
        )
        for case in old["cases"]
    ]


def replay(cases: list[Pair], policy: Policy) -> dict:
    runs = [(case, policy(case)) for case in cases]
    return {
        "cases": len(runs),
        "correct": sum(case.at(depths[-1]).correct for case, depths in runs),
        "accuracy": mean(case.at(depths[-1]).correct for case, depths in runs),
        "mean_depth_sum": mean(sum(depths) for _, depths in runs),
        "mean_calls": mean(len(depths) for _, depths in runs),
        "mean_completion_tokens": mean(
            sum(case.at(depth).tokens for depth in depths) for case, depths in runs
        ),
        "mean_layer_tokens": mean(
            sum(case.at(depth).layer_tokens for depth in depths)
            for case, depths in runs
        ),
        "mean_spent_generation_seconds": mean(
            sum(case.at(depth).seconds for depth in depths) for case, depths in runs
        ),
    }


def shortlist(cases: list[Pair]) -> tuple[list[Pair], list[Pair]]:
    rng = random.Random(TRAIN_SEED)
    train, calibration = [], []
    for hops in sorted({case.hops for case in cases}):
        group = sorted(
            (case for case in cases if case.hops == hops), key=lambda case: case.case_id
        )
        if len(group) < 3:
            raise ValueError(f"Too few historical cases at {hops} hops")
        rng.shuffle(group)
        cut = 2 * len(group) // 3
        train.extend(group[:cut])
        calibration.extend(group[cut:])
    return train, calibration


def fit_router(historical: list[Pair]) -> dict:
    """Choose a one-feature policy using a separate historical calibration split."""
    train, calibration = shortlist(historical)
    gains = {
        hops: mean(
            int(case.high.correct) - int(case.low.correct)
            for case in train
            if case.hops == hops
        )
        for hops in sorted({case.hops for case in train})
    }
    best_fixed = replay(calibration, lambda _: (HIGH,))
    budget = best_fixed["correct"] - 1
    candidates = []
    for margin in MARGINS:
        depths = {hops: HIGH if gain > margin else LOW for hops, gain in gains.items()}
        metrics = replay(calibration, lambda case: (depths[case.hops],))
        candidates.append(
            {"margin": margin, "depth_by_hops": depths, "calibration": metrics}
        )
    picked = min(
        (row for row in candidates if row["calibration"]["correct"] >= budget),
        key=lambda row: (
            row["calibration"]["mean_layer_tokens"],
            -row["calibration"]["correct"],
        ),
    )
    return {
        "seed": TRAIN_SEED,
        "train_cases": len(train),
        "calibration_cases": len(calibration),
        "maximum_calibration_loss_in_cases": 1,
        "fixed_three_calibration_correct": best_fixed["correct"],
        "training_accuracy_gain_for_three": gains,
        "selected": picked,
        "candidates": candidates,
    }


def random_mix(low: dict, high: dict, probability: float) -> dict:
    """Expected performance of choosing depth independently of the prompt."""
    fields = (
        "correct",
        "accuracy",
        "mean_depth_sum",
        "mean_calls",
        "mean_completion_tokens",
        "mean_layer_tokens",
        "mean_spent_generation_seconds",
    )
    return {
        "cases": low["cases"],
        "probability_of_three": probability,
        **{
            field: (1 - probability) * low[field] + probability * high[field]
            for field in fields
        },
    }


def compare(cases: list[Pair], router: dict[int, int]) -> dict:
    def oracle(case: Pair) -> Run:
        return (
            min(
                (LOW, HIGH),
                key=lambda depth: (
                    not case.at(depth).correct,
                    case.at(depth).layer_tokens,
                ),
            ),
        )

    fixed_one = replay(cases, lambda _: (LOW,))
    fixed_three = replay(cases, lambda _: (HIGH,))
    direct = replay(cases, lambda case: (router[case.hops],))
    retry = replay(cases, lambda case: (LOW,) if case.low.complete else (LOW, HIGH))
    policies = {
        "fixed_one": fixed_one,
        "fixed_three": fixed_three,
        "hop_router": direct,
        "retry_if_incomplete_or_malformed": retry,
        "oracle_cheapest_correct": replay(cases, oracle),
    }
    floor, ceiling = fixed_one["mean_layer_tokens"], fixed_three["mean_layer_tokens"]
    delta = ceiling - floor
    for name, policy in (("hop_router", direct), ("retry", retry)):
        probability = (policy["mean_layer_tokens"] - floor) / delta if delta else None
        policies[f"random_work_matched_to_{name}"] = (
            random_mix(fixed_one, fixed_three, probability)
            if probability is not None and 0 <= probability <= 1
            else None
        )
    return policies


def pair_heldout(report: dict, *, variant: str) -> list[Pair]:
    runs = {
        (row["id"], row["passes"]): row
        for row in report["answers"]
        if row["group"] == "graph" and row["variant"] == variant
    }

    def observation(row: dict) -> Observation:
        return Observation(
            row["correct"],
            row["completion_tokens"],
            row["layer_tokens"],
            row["seconds"],
            row["finish_reason"] == "stop" and row["status"] == "valid",
        )

    cases = [
        case
        for case in report["settings"]["cases"]
        if case["group"] == "graph" and case["variant"] == variant
    ]
    missing = [
        (case["id"], depth)
        for case in cases
        for depth in (LOW, HIGH)
        if (case["id"], depth) not in runs
    ]
    if missing or not cases:
        raise ValueError(f"Incomplete {variant} graph arm: {missing}")
    return [
        Pair(
            case["id"],
            case["hops"],
            observation(runs[case["id"], LOW]),
            observation(runs[case["id"], HIGH]),
        )
        for case in cases
    ]


def aggregates(rows: list[dict]) -> dict:
    return {
        "cases": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "cap_hits": sum(row["finish_reason"] == "length" for row in rows),
        "median_completion_tokens": median(row["completion_tokens"] for row in rows),
        "median_seconds": median(row["seconds"] for row in rows),
    }


def summarize(report: dict, historical: Iterable[Pair]) -> dict:
    expected = {
        (case["group"], case["id"], case["variant"], depth)
        for case in report["settings"]["cases"]
        for depth in case["depths"]
    }
    rows = report["answers"]
    observed = {
        (row["group"], row["id"], row["variant"], row["passes"]) for row in rows
    }
    if observed != expected or len(observed) != len(rows):
        raise ValueError(
            "Measured report must contain exactly one answer per planned request"
        )
    fitted = fit_router(list(historical))
    original = pair_heldout(report, variant="original")
    shuffled = pair_heldout(report, variant="reshuffled")
    paired_original = {case.case_id: case for case in original}
    order = {}
    fixed = {}
    for depth in (LOW, HIGH):
        by_order = {
            (row["id"], row["variant"]): row
            for row in rows
            if row["group"] == "graph" and row["passes"] == depth
        }
        pairs = [
            (by_order[case.case_id, "original"], by_order[case.case_id, "reshuffled"])
            for case in shuffled
        ]
        order[depth] = {
            "pairs": len(pairs),
            "original_correct": sum(
                paired_original[case.case_id].at(depth).correct for case in shuffled
            ),
            "reshuffled_correct": sum(case.at(depth).correct for case in shuffled),
            "prediction_changed": sum(
                a["prediction"] != b["prediction"] for a, b in pairs
            ),
            "correctness_changed": sum(a["correct"] != b["correct"] for a, b in pairs),
            "mean_reshuffle_token_change": mean(
                b["completion_tokens"] - a["completion_tokens"] for a, b in pairs
            ),
        }
        fixed[depth] = {
            group: aggregates(
                [
                    row
                    for row in rows
                    if row["passes"] == depth
                    and row["group"] == group
                    and row["variant"] == "original"
                ]
            )
            for group in ("graph", "arithmetic", "coding")
        }
    budget = [row for row in rows if row["group"] == "budget"]
    return {
        "router_training": fitted,
        "heldout_fixed": fixed,
        "heldout_graph_policies": compare(
            original, fitted["selected"]["depth_by_hops"]
        ),
        "paired_edge_order": order,
        "historical_cap_rescue": aggregates(budget) if budget else None,
        "coding": [
            {
                "task": row["id"],
                "passes": row["passes"],
                "status": row["status"],
                "tests_passed": row["tests_passed"],
                "tests_total": row["tests_total"],
                "completion_tokens": row["completion_tokens"],
            }
            for row in rows
            if row["group"] == "coding"
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(
        json.loads(args.measured.read_text()), load_history(args.historical)
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
