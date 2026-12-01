"""Budgeted prompt-only routing with separate learning, calibration, and evaluation."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from looplab.inkling_runtime import read_report, save_report

SEED = 916231
CAPS = (96, 128, 160, 192)
FEATURES = ("bias", "centered_hops", "centered_hops_squared", "first_edge_position")
MIXED_FEATURES = (*FEATURES[:3], "centered_edge_count", FEATURES[3], "weighted_task")


class Action(NamedTuple):
    depth: int
    cap: int


ACTIONS = tuple(Action(depth, cap) for depth in (1, 2, 3) for cap in CAPS)
BASELINE = Action(3, 192)
LONG_SHALLOW = Action(1, 320)
FeatureExtractor = Callable[[dict], NDArray[np.float64]]


@dataclass(frozen=True)
class Outcome:
    correct: bool
    prompt_tokens: int
    generated_tokens: int

    def work(self, action: Action) -> int:
        return (12 + 12 * action.depth) * (self.prompt_tokens + self.generated_tokens)


def identity(case: dict) -> str:
    return json.dumps(sorted(case["edges"]), separators=(",", ":"))


def feature_vector(case: dict) -> NDArray[np.float64]:
    """Use prompt difficulty and serialization, with no traversal or answer lookup."""
    hop = (case["hops"] - 3.5) / 2.5
    edges = case["edges"]
    first = next(i for i, edge in enumerate(edges) if edge[0] == case["start"])
    return np.array([1.0, hop, hop * hop, 2 * first / (len(edges) - 1) - 1])


def mixed_features(case: dict) -> NDArray[np.float64]:
    hop = (case["hops"] - 9) / 8
    order = feature_vector(case)[-1]
    return np.array(
        [
            1.0,
            hop,
            hop * hop,
            (len(case["edges"]) - 16) / 8,
            order,
            case["stratum"] == "weighted",
        ]
    )


def shorten(
    *, prompt: int, generated: int, correct: bool, completed: bool, cap: int
) -> Outcome:
    return Outcome(
        correct and completed and generated <= cap, prompt, min(cap, generated)
    )


def recorded_outcomes(raw: dict, *, live: bool) -> dict[str, dict[Action, Outcome]]:
    points: dict[str, dict[Action, Outcome]] = defaultdict(dict)
    case_rows = raw["settings"]["cases"] if live else raw["cases"]
    cases = {case["id"]: case for case in case_rows}
    rows = (
        [(row["requested_depth"], row) for row in raw["answers"]]
        if live
        else [(run["passes"], row) for run in raw["inkling"] for row in run["answers"]]
    )
    for depth, row in rows:
        if depth not in (1, 2, 3):
            continue
        case_id = row["id"] if live else row["case"]
        prompt = row["prompt_tokens"] if live else row["tokens"]["prompt_tokens"]
        generated = (
            row["generated_tokens"] if live else row["tokens"]["completion_tokens"]
        )
        completed = row["eos"] if live else row["finish_reason"] == "stop"
        correct = (
            row["prediction"] == cases[case_id]["target"] if live else row["correct"]
        )
        caps = (*CAPS, 320) if live else CAPS
        for cap in caps:
            action = Action(depth, cap)
            if action in points[case_id]:
                raise ValueError(f"Duplicate measurement for {case_id} at {action}")
            points[case_id][action] = shorten(
                prompt=prompt,
                generated=generated,
                correct=correct,
                completed=completed,
                cap=cap,
            )
    return points


def split(cases: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    if len({identity(case) for case in cases}) != len(cases):
        raise ValueError("Graph identities must be unique before splitting")
    rng = random.Random(SEED)
    train, calibration, test = [], [], []
    for hops in range(1, 7):
        group = sorted(
            (case for case in cases if case["hops"] == hops), key=lambda c: c["id"]
        )
        if len(group) != 30:
            raise ValueError("Expected 30 historical graphs per hop")
        rng.shuffle(group)
        train.extend(group[:15])
        calibration.extend(group[15:22])
        test.extend(group[22:])
    return train, calibration, test


def sigmoid(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -35.0, 35.0)))


def fit(
    cases: list[dict],
    outcomes: dict[str, dict[Action, Outcome]],
    *,
    actions: tuple[Action, ...] = ACTIONS,
    mixed: bool = False,
    features: FeatureExtractor | None = None,
) -> list[dict]:
    extract = features or (mixed_features if mixed else feature_vector)
    x = np.stack([extract(case) for case in cases])
    # Ridge keeps fits finite for actions that almost always fail or succeed.
    penalty = np.diag([0.2] + [2.0] * (x.shape[1] - 1))
    estimates = []
    for action in actions:
        rows = [outcomes[case["id"]][action] for case in cases]
        y = np.array([row.correct for row in rows], dtype=float)
        w = np.zeros(x.shape[1])
        for _ in range(40):
            p = sigmoid(x @ w)
            hessian = x.T @ (x * (p * (1 - p))[:, None]) + penalty
            step = np.linalg.solve(hessian, x.T @ (p - y) + penalty @ w)
            w -= step
            if np.linalg.norm(step) < 1e-8:
                break
        work = np.array([row.work(action) for row in rows], dtype=float)
        cost = np.linalg.solve(
            x.T @ x + np.diag([0] + [2] * (x.shape[1] - 1)), x.T @ work
        )
        estimates.append(
            {
                "depth": action.depth,
                "cap": action.cap,
                "success_weights": w.tolist(),
                "work_weights": cost.tolist(),
            }
        )
    return estimates


def choose(
    case: dict, model: dict, *, features: FeatureExtractor | None = None
) -> Action:
    extract = features or (mixed_features if model.get("mixed") else feature_vector)
    x = extract(case)
    candidates = []
    for item in model["estimates"]:
        probability = float(sigmoid(np.asarray(x @ item["success_weights"])))
        if probability >= model["threshold"]:
            candidates.append(
                (
                    float(x @ item["work_weights"]),
                    -probability,
                    Action(item["depth"], item["cap"]),
                )
            )
    if not candidates:
        return Action(*model.get("fallback", BASELINE))
    return min(candidates)[2]


def score(
    actions: list[Action], cases: list[dict], outcomes: dict[str, dict[Action, Outcome]]
) -> dict:
    rows = [
        outcomes[case["id"]][action]
        for case, action in zip(cases, actions, strict=True)
    ]
    return {
        "solved": sum(row.correct for row in rows),
        "n": len(rows),
        "mean_work": float(
            np.mean(
                [row.work(action) for row, action in zip(rows, actions, strict=True)]
            )
        ),
    }


def calibrate(
    estimates: list[dict], cases: list[dict], outcomes: dict[str, dict[Action, Outcome]]
) -> tuple[dict, list[dict]]:
    goal = score([BASELINE] * len(cases), cases, outcomes)["solved"]
    trials = []
    for threshold in (0.50, 0.65, 0.75, 0.82, 0.87, 0.90, 0.93, 0.95, 0.97, 0.99, 1.0):
        model = {"estimates": estimates, "threshold": threshold}
        trials.append(
            {
                "threshold": threshold,
                **score([choose(c, model) for c in cases], cases, outcomes),
            }
        )
    selected = min(
        (row for row in trials if row["solved"] >= goal),
        key=lambda row: (row["mean_work"], -row["solved"], row["threshold"]),
    )
    return {
        "estimates": estimates,
        "threshold": selected["threshold"],
        "features": list(FEATURES),
    }, trials


def paired_difference(
    actions: list[Action],
    fixed: Action,
    cases: list[dict],
    outcomes: dict[str, dict[Action, Outcome]],
) -> dict:
    rows = [
        (outcomes[c["id"]][a], a, outcomes[c["id"]][fixed])
        for a, c in zip(actions, cases, strict=True)
    ]
    accuracy = np.array([int(a.correct) - int(b.correct) for a, _, b in rows])
    adaptive_work = np.array([a.work(setting) for a, setting, _ in rows])
    fixed_work = np.array([b.work(fixed) for _, _, b in rows])
    strata = [
        [i for i, case in enumerate(cases) if case["hops"] == h]
        for h in sorted({c["hops"] for c in cases})
    ]
    rng = np.random.default_rng(SEED)
    inds = np.concatenate(
        [rng.choice(group, size=(5000, len(group))) for group in strata], axis=1
    )
    accuracy_ci = np.quantile(accuracy[inds].mean(axis=1), (0.025, 0.975))
    saving_ci = np.quantile(
        1 - adaptive_work[inds].sum(axis=1) / fixed_work[inds].sum(axis=1),
        (0.025, 0.975),
    )
    return {
        "accuracy_difference": float(accuracy.mean()),
        "accuracy_difference_ci": accuracy_ci.tolist(),
        "work_savings": float(1 - adaptive_work.sum() / fixed_work.sum()),
        "work_savings_ci": saving_ci.tolist(),
        "controller_only": int(np.count_nonzero(accuracy == 1)),
        "baseline_only": int(np.count_nonzero(accuracy == -1)),
    }


def evaluate(
    cases: list[dict],
    outcomes: dict[str, dict[Action, Outcome]],
    model: dict,
    *,
    extended: bool,
) -> dict:
    actions = list(ACTIONS)
    if extended:
        actions.extend(Action(d, 320) for d in (1, 2, 3))
    selected = [choose(case, model) for case in cases]
    hop_rule = [Action(1, 192) if case["hops"] <= 4 else BASELINE for case in cases]
    oracle = [
        min(
            actions,
            key=lambda a: (
                not outcomes[c["id"]][a].correct,
                outcomes[c["id"]][a].work(a),
                a,
            ),
        )
        for c in cases
    ]
    fixed = [
        {"action": list(a), **score([a] * len(cases), cases, outcomes)} for a in actions
    ]
    learned = score(selected, cases, outcomes)
    result = {
        "learned": learned,
        "hop_rule": score(hop_rule, cases, outcomes),
        "hindsight_oracle": score(oracle, cases, outcomes),
        "fixed": fixed,
        "selection_counts": [
            {"action": list(action), "count": count}
            for action, count in sorted(Counter(selected).items())
        ],
        "against_fixed_three_192": paired_difference(
            selected, BASELINE, cases, outcomes
        ),
        "selections": [
            {
                "id": c["id"],
                "hops": c["hops"],
                "action": list(a),
                "correct": outcomes[c["id"]][a].correct,
                "oracle_action": list(o),
                "oracle_correct": outcomes[c["id"]][o].correct,
                "matched_cheapest_correct_work": outcomes[c["id"]][a].correct
                and outcomes[c["id"]][a].work(a) == outcomes[c["id"]][o].work(o),
                "outcome": asdict(outcomes[c["id"]][a]),
            }
            for c, a, o in zip(cases, selected, oracle, strict=True)
        ],
    }
    viable = [row for row in fixed if row["solved"] >= learned["solved"]]
    if viable:
        result["observed_cheapest_fixed_matching_learned_accuracy"] = min(
            viable, key=lambda row: (row["mean_work"], -row["solved"])
        )
    if extended:
        result["against_fixed_one_320"] = paired_difference(
            selected, LONG_SHALLOW, cases, outcomes
        )
    return result


def historical_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ablations(
    estimates: list[dict],
    calibration: list[dict],
    historical: dict[str, dict[Action, Outcome]],
    evaluate_cases: list[dict],
    outcomes: dict[str, dict[Action, Outcome]],
) -> dict:
    restrictions = {
        "depth_only_at_192": [
            item for item in estimates if item["cap"] == BASELINE.cap
        ],
        "budget_only_at_three": [
            item for item in estimates if item["depth"] == BASELINE.depth
        ],
    }
    results = {}
    for name, subset in restrictions.items():
        model, _ = calibrate(subset, calibration, historical)
        actions = [choose(case, model) for case in evaluate_cases]
        results[name] = {
            "threshold": model["threshold"],
            **score(actions, evaluate_cases, outcomes),
            "selection_counts": [
                {"action": list(action), "count": count}
                for action, count in sorted(Counter(actions).items())
            ],
        }
    return results


def train(historical: Path) -> dict:
    data = read_report(historical)
    outcomes = recorded_outcomes(data, live=False)
    train_cases, calib, test = split(data["cases"])
    model, trials = calibrate(fit(train_cases, outcomes), calib, outcomes)
    return {
        "provenance": "trained and calibrated from previously measured paired responses",
        "historical_sha256": historical_digest(historical),
        "seed": SEED,
        "reference": list(BASELINE),
        "splits": {
            name: [c["id"] for c in cases]
            for name, cases in (
                ("train", train_cases),
                ("calibration", calib),
                ("historical_test", test),
            )
        },
        "model": model,
        "calibration_trials": trials,
        "historical_test": evaluate(test, outcomes, model, extended=False),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--frozen", type=Path, help="Evaluate an already fitted controller"
    )
    parser.add_argument(
        "--live", type=Path, help="Paired native measurements for fresh cases"
    )
    args = parser.parse_args()
    if not args.live:
        save_report(args.output, train(args.historical))
        return
    if not args.frozen:
        parser.error("Fresh evaluation requires the frozen controller")
    frozen = read_report(args.frozen)
    if frozen["historical_sha256"] != historical_digest(args.historical):
        raise ValueError("Frozen controller belongs to another historical recording")
    old = read_report(args.historical)
    live = read_report(args.live)
    cases = live["settings"]["cases"]
    if {identity(c) for c in cases} & {identity(c) for c in old["cases"]}:
        raise ValueError("Historical and prospective graphs overlap")
    observed = recorded_outcomes(live, live=True)
    if len(observed) != len(cases) or any(
        len(rows) != 15 for rows in observed.values()
    ):
        raise ValueError("Need all three prospective measurements for every graph")
    result = evaluate(cases, observed, frozen["model"], extended=True)
    _, calibration, _ = split(old["cases"])
    result["ablations"] = ablations(
        frozen["model"]["estimates"],
        calibration,
        recorded_outcomes(old, live=False),
        cases,
        observed,
    )
    result["frozen_sha256"] = hashlib.sha256(args.frozen.read_bytes()).hexdigest()
    save_report(args.output, result)


if __name__ == "__main__":
    main()
