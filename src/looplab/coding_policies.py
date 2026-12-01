"""Replay coding depth policies while charging all measured model calls."""

import argparse
import json
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class Trial:
    calls: tuple[dict, ...]
    public_time: float = 0.0

    @property
    def result(self) -> dict:
        return self.calls[-1]


@dataclass(frozen=True)
class Case:
    slug: str
    fixed: dict[int, dict]
    forecast: dict
    repair: dict | None


def metrics(trials: list[Trial]) -> dict:
    return {
        "tasks": len(trials),
        "solved": sum(trial.result["correct"] for trial in trials),
        "accuracy": mean(trial.result["correct"] for trial in trials),
        "mean_layer_tokens": mean(
            sum(row["layer_tokens"] for row in trial.calls) for trial in trials
        ),
        "mean_seconds": mean(
            sum(row["seconds"] for row in trial.calls) + trial.public_time
            for trial in trials
        ),
        "mean_model_calls": mean(len(trial.calls) for trial in trials),
        "mean_passes_spent": mean(
            sum(row["passes"] for row in trial.calls) for trial in trials
        ),
    }


def fixed(case: Case, depth: int) -> Trial:
    return Trial((case.fixed[depth],))


def self_forecast(case: Case) -> Trial:
    depth = case.forecast["selected_passes"] or 3
    return Trial((case.forecast, case.fixed[depth]))


def public_retry(
    case: Case, depths: tuple[int, ...], *, feedback: bool = False
) -> Trial:
    calls = []
    elapsed = 0.0
    for depth in depths[:-1]:
        row = case.fixed[depth]
        calls.append(row)
        elapsed += row["public_seconds"]
        if not row["public_failed"]:
            return Trial(tuple(calls), elapsed)
    last = (case.repair if feedback else None) or case.fixed[depths[-1]]
    return Trial((*calls, last), elapsed)


def prompt_rule(case: Case, threshold: int | None) -> Trial:
    use_deep = threshold is not None and case.fixed[1]["prompt_tokens"] >= threshold
    return fixed(case, 3 if use_deep else 1)


def generation_rule(case: Case, threshold: int | None) -> Trial:
    shallow = case.fixed[1]
    retry = shallow["finish_reason"] != "stop" or (
        threshold is not None and shallow["completion_tokens"] >= threshold
    )
    return Trial((shallow, case.fixed[3]) if retry else (shallow,))


def oracle(case: Case) -> Trial:
    depth = min(
        case.fixed,
        key=lambda depth: (
            not case.fixed[depth]["correct"],
            case.fixed[depth]["layer_tokens"],
        ),
    )
    return fixed(case, depth)


def fit_threshold(cases: list[Case], *, after_generation: bool) -> dict:
    rule = generation_rule if after_generation else prompt_rule
    field = "completion_tokens" if after_generation else "prompt_tokens"
    thresholds = [None, 0, *sorted({case.fixed[1][field] + 1 for case in cases})]
    candidates = [
        {"threshold": t, **metrics([rule(case, t) for case in cases])}
        for t in thresholds
    ]
    chosen = min(candidates, key=lambda row: (-row["solved"], row["mean_layer_tokens"]))
    return {
        "chosen_threshold": chosen["threshold"],
        "calibration": chosen,
        "candidates": candidates,
    }


def matched_random(fixed_rows: dict[int, dict], target: float) -> dict | None:
    rows = sorted(fixed_rows.items(), key=lambda pair: pair[1]["mean_layer_tokens"])
    candidates = [
        {"probabilities": {depth: 1.0}, **row}
        for depth, row in rows
        if row["mean_layer_tokens"] == target
    ]
    for (cheap_depth, cheap), (costly_depth, costly) in combinations(rows, 2):
        floor, ceiling = cheap["mean_layer_tokens"], costly["mean_layer_tokens"]
        if floor < target < ceiling:
            p = (target - floor) / (ceiling - floor)
            fields = (
                "solved",
                "accuracy",
                "mean_layer_tokens",
                "mean_seconds",
                "mean_model_calls",
                "mean_passes_spent",
            )
            candidates.append(
                {
                    "tasks": cheap["tasks"],
                    "probabilities": {cheap_depth: 1 - p, costly_depth: p},
                    **{
                        field: (1 - p) * cheap[field] + p * costly[field]
                        for field in fields
                    },
                }
            )
    return max(candidates, key=lambda row: row["accuracy"], default=None)


def build_cases(report: dict) -> dict[str, list[Case]]:
    rows = {}
    for row in report["answers"]:
        key = row["mode"], row["id"], row["passes"]
        if key in rows:
            raise ValueError(f"Duplicate measurement {key}")
        rows[key] = row
    groups: dict[str, list[Case]] = {"calibration": [], "test": []}
    for definition in report["settings"]["cases"]:
        slug = definition["id"]
        depths = (1, 2, 3) if definition["split"] == "test" else (1, 3)
        observed = {depth: rows["fixed", slug, depth] for depth in depths}
        repair = rows.get(("repair", slug, 3))
        if (
            observed[1]["public_failed"]
            and observed[1]["visible_answer"].strip()
            and repair is None
        ):
            raise ValueError(f"Missing feedback repair response for {slug}")
        groups[definition["split"]].append(
            Case(slug, observed, rows["forecast", slug, 1], repair)
        )
    return groups


def summarize(report: dict, probe: dict | None = None) -> dict:
    groups = build_cases(report)
    prompt_cal = fit_threshold(groups["calibration"], after_generation=False)
    generation_cal = fit_threshold(groups["calibration"], after_generation=True)
    test = groups["test"]

    trials = {
        "fixed_one": [fixed(case, 1) for case in test],
        "fixed_two": [fixed(case, 2) for case in test],
        "fixed_three": [fixed(case, 3) for case in test],
        "prompt_size_router": [
            prompt_rule(case, prompt_cal["chosen_threshold"]) for case in test
        ],
        "model_forecast": [self_forecast(case) for case in test],
        "generation_length_retry": [
            generation_rule(case, generation_cal["chosen_threshold"]) for case in test
        ],
        "public_test_retry": [public_retry(case, (1, 3)) for case in test],
        "public_test_two_to_three": [public_retry(case, (2, 3)) for case in test],
        "public_test_ladder": [public_retry(case, (1, 2, 3)) for case in test],
        "public_feedback_repair": [
            public_retry(case, (1, 3), feedback=True) for case in test
        ],
        "oracle_cheapest_correct": [oracle(case) for case in test],
    }
    constrained = None
    if probe is not None:
        rows = probe["constrained_forecasts"]
        constrained = {row["id"]: row for row in rows}
        expected = {case.slug for split in groups.values() for case in split}
        if constrained.keys() != expected or len(rows) != len(expected):
            raise ValueError("Expected one constrained forecast per benchmark case")
        trials["constrained_model_forecast"] = [
            self_forecast(replace(case, forecast=constrained[case.slug]))
            for case in test
        ]
    compared = {name: metrics(choices) for name, choices in trials.items()}
    fixed_rows = dict(
        zip(
            (1, 2, 3),
            (compared["fixed_one"], compared["fixed_two"], compared["fixed_three"]),
        )
    )
    return {
        "calibration": {"prompt_size": prompt_cal, "generation_length": generation_cal},
        "heldout": compared,
        "work_matched_random": {
            name: matched_random(fixed_rows, compared[name]["mean_layer_tokens"])
            for name in trials
            if name
            not in {"fixed_one", "fixed_two", "fixed_three", "oracle_cheapest_correct"}
        },
        "heldout_diagnostics": {
            "cap_hits": {
                depth: sum(
                    case.fixed[depth]["finish_reason"] == "length" for case in test
                )
                for depth in (1, 2, 3)
            },
            "valid_model_forecasts": sum(
                case.forecast["selected_passes"] is not None for case in test
            ),
            "no_depth_solved": sum(
                not any(row["correct"] for row in case.fixed.values()) for case in test
            ),
            "shallow_failures_passing_public": sum(
                not case.fixed[1]["correct"] and not case.fixed[1]["public_failed"]
                for case in test
            ),
            "per_case": [
                {
                    "id": case.slug,
                    "fixed": {
                        depth: {
                            key: row[key]
                            for key in (
                                "correct",
                                "status",
                                "tests_passed",
                                "tests_total",
                                "public_failed",
                                "completion_tokens",
                                "seconds",
                            )
                        }
                        for depth, row in case.fixed.items()
                    },
                    "forecast": case.forecast["selected_passes"],
                    **(
                        {
                            "constrained_forecast": constrained[case.slug][
                                "selected_passes"
                            ]
                        }
                        if constrained is not None
                        else {}
                    ),
                    "repair_solved": case.repair["correct"] if case.repair else None,
                    "policy_calls": {
                        name: [[row["mode"], row["passes"]] for row in choices[i].calls]
                        for name, choices in trials.items()
                    },
                }
                for i, case in enumerate(test)
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--request-probe", type=Path)
    args = parser.parse_args()
    probe = json.loads(args.request_probe.read_text()) if args.request_probe else None
    summary = summarize(json.loads(args.measured.read_text()), probe)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
