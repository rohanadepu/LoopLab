"""Collect paired, same-budget Inkling answers for the completed-error study."""

import argparse
import random
import re
from pathlib import Path

from benchmark_inkling_controller import TEMPLATE, open_native
from benchmark_inkling_mixed_depth import sha

from looplab.completed_tasks import FAMILIES, PILOT_FAMILIES, SEED, SPLITS, dataset
from looplab.inkling_runtime import MODEL_SHA256, read_report, save_report, swap_mib

DEPTHS = (1, 2, 3)
CAP = 2048
CONTEXT = 2560
INTEGER = re.compile(r"(?:Final(?: answer)?:\s*)?([+-]?[0-9]+)[.!]?", re.IGNORECASE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["pilot"])
    parser.add_argument(
        "--families", nargs="+", choices=FAMILIES, default=PILOT_FAMILIES
    )
    parser.add_argument("--per-family", type=int, default=2)
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Splits must be unique")
    if sha(args.model) != MODEL_SHA256:
        raise ValueError("Expected the pinned research GGUF")
    cases = [
        case
        for split in args.splits
        for case in dataset(split, tuple(args.families), args.per_family)
    ]
    if len({case["prompt"] for case in cases}) != len(cases):
        raise ValueError("Duplicate benchmark prompt")
    settings = {
        "cap": CAP,
        "context": CONTEXT,
        "cpu_expert_layers": 3,
        "seed": SEED,
        "template": TEMPLATE,
        "model_sha256": MODEL_SHA256,
        "binary_sha256": sha(args.binary),
        "depths": list(DEPTHS),
        "cases": cases,
    }
    report = (
        read_report(args.output)
        if args.output.exists()
        else {
            "provenance": "measured",
            "settings": settings,
            "answers": [],
            "sessions": [],
        }
    )
    if report["settings"] != settings:
        raise ValueError("Output belongs to another benchmark configuration")

    done = {(row["id"], row["requested_depth"]) for row in report["answers"]}
    pending = []
    for case in cases:
        order = random.Random(f"{SEED}:{case['id']}:depth").sample(DEPTHS, len(DEPTHS))
        pending.extend(
            (case, depth) for depth in order if (case["id"], depth) not in done
        )
    if not pending:
        return

    log = args.logs / f"completed-{len(report['sessions']) + 1}.log"
    print(
        f"{len(pending)} requests pending. Starting swap {swap_mib()[1]:.0f} MiB.",
        flush=True,
    )
    with open_native(args.binary, args.model, log, context=CONTEXT) as (native, ready):
        report["sessions"].append(ready)
        save_report(args.output, report)
        for index, (case, depth) in enumerate(pending, 1):
            row = native.request(
                case["prompt"], depth, CAP, answer_pattern=INTEGER, timeout=300
            )
            prediction = (
                int(row["prediction"]) if row["prediction"] is not None else None
            )
            correct = row["eos"] and prediction == case["target"]
            report["answers"].append(
                {**row, "id": case["id"], "prediction": prediction, "correct": correct}
            )
            save_report(args.output, report)
            print(
                f"{index}/{len(pending)} {case['id']} depth={depth} tokens={row['generated_tokens']} eos={row['eos']} answer={prediction} expected={case['target']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
