"""Measure three paired depths on cycle traces or weighted shortest paths."""

import argparse
import hashlib
import random
import re
from pathlib import Path

from benchmark_inkling_controller import Native, open_native, prompt_for

from looplab.inkling_runtime import MODEL_SHA256, read_report, save_report, swap_mib

SEED = 527016
WEIGHTED_SEED = 489357
CONTEXT = 1024
CAP = 512
ANSWER = re.compile(r"(?:Final(?: answer)?:\s*)?([A-T])[.!]?", re.IGNORECASE)
WEIGHTED_ANSWER = re.compile(
    r"(?:Final(?: answer)?:\s*)?([0-9]+\s*,\s*[0-9]+)[.!]?", re.IGNORECASE
)
STRATA = {
    "short": (12, (2, 3, 4, 5, 6)),
    "long": (12, (8, 9, 10)),
    "large": (20, (12, 13, 14, 15, 16, 17)),
}
HISTORY = (
    "inkling-corrected-m5-sweep.json",
    "inkling-corrected-validation.json",
    "inkling-research-m5-pilot.json",
    "inkling-phase4-m5.json",
    "inkling-learned-controller-live.json",
)


def dataset(results: Path) -> list[dict]:
    seen = set()
    for name in HISTORY:
        report = read_report(results / name)
        for case in report.get("cases") or report["settings"]["cases"]:
            if "edges" in case:
                seen.add(tuple(sorted(map(tuple, case["edges"]))))
    rng = random.Random(SEED)
    cases = []
    for stratum, (nodes, hop_choices) in STRATA.items():
        hops = [hop_choices[index % len(hop_choices)] for index in range(10)]
        rng.shuffle(hops)
        for index, hop_count in enumerate(hops):
            while True:
                cycle = rng.sample("ABCDEFGHIJKLMNOPQRST"[:nodes], nodes)
                edges = list(zip(cycle, cycle[1:] + cycle[:1]))
                key = tuple(sorted(edges))
                if key not in seen:
                    seen.add(key)
                    break
            start = rng.randrange(nodes)
            rng.shuffle(edges)
            cases.append(
                {
                    "id": f"{stratum}-{index + 1:02d}",
                    "stratum": stratum,
                    "split": "train"
                    if index < 4
                    else "validation"
                    if index < 6
                    else "test",
                    "hops": hop_count,
                    "edges": [list(edge) for edge in edges],
                    "start": cycle[start],
                    "target": cycle[(start + hop_count) % nodes],
                }
            )
    rng.shuffle(cases)
    return cases


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def weighted_dataset() -> list[dict]:
    rng = random.Random(WEIGHTED_SEED)
    cases = []
    for split in ("train", "validation", "test"):
        for widths in ((1, 2, 3, 2, 1), (1, 3, 3, 3, 1)) * 2:
            pool = iter(rng.sample("ABCDEFGHIJKLMNOPQRST", sum(widths)))
            layers = [[next(pool) for _ in range(width)] for width in widths]
            start, finish = layers[0][0], layers[-1][0]
            best = {start: (0, 1)}
            edges = []
            for prev, current in zip(layers, layers[1:]):
                for b in current:
                    incoming = []
                    for a in prev:
                        weight = rng.randint(1, 5)
                        edges.append([a, b, weight])
                        distance, count = best[a]
                        incoming.append((distance + weight, count))
                    distance = min(d for d, _ in incoming)
                    best[b] = distance, sum(n for d, n in incoming if d == distance)
            rng.shuffle(edges)
            distance, count = best[finish]
            cases.append(
                {
                    "id": f"weighted-{len(cases) + 1:02d}",
                    "stratum": "weighted",
                    "split": split,
                    "hops": len(widths) - 1,
                    "edges": edges,
                    "start": start,
                    "finish": finish,
                    "target": f"{distance},{count}",
                }
            )
    rng.shuffle(cases)
    return cases


def request_case(native: Native, case: dict, depth: int, cap: int) -> dict:
    if case["stratum"] != "weighted":
        return native.request(prompt_for(case), depth, cap, answer_pattern=ANSWER)
    edges = ", ".join(f"{a}->{b}:{weight}" for a, b, weight in case["edges"])
    prompt = (
        f"A directed graph has {case['hops'] + 1} layers. Each edge is shown as "
        f"source->destination:weight. From {case['start']} to {case['finish']}, "
        "find the minimum sum of edge weights and the number of distinct paths "
        "with that sum. In your final answer, give only two integers separated "
        f"by a comma: minimum weight,number of paths.\nEdges: {edges}"
    )
    result = native.request(
        prompt, depth, cap, answer_pattern=WEIGHTED_ANSWER, timeout=300
    )
    if result["prediction"] is not None:
        result["prediction"] = "".join(result["prediction"].split())
    return result


def confirm(args: argparse.Namespace, report: dict) -> None:
    from looplab.learned_depth import shorten
    from looplab.mixed_depth import measurement_digest, outcomes, run_policy

    analysis = read_report(args.confirm)
    if measurement_digest(report) not in analysis["source_sha256"].values():
        raise ValueError("Analysis does not include these native measurements")
    cases = [case for case in report["settings"]["cases"] if case["split"] == "test"]
    by_id = {case["id"]: case for case in cases}
    expected = outcomes(report)
    test = [
        min(
            (case for case in cases if case["stratum"] == tag),
            key=lambda case: case["id"],
        )
        for tag in sorted({case["stratum"] for case in cases})
    ]
    routes = {
        (case["id"], run_policy(case, analysis["policies"][name]["model"])): case
        for name in ("regression", "stratum_lookup")
        for case in test
    }
    result = report.setdefault(
        "confirmation",
        {"analysis_sha256": sha(args.confirm), "witnesses": [], "sessions": []},
    )
    if result["analysis_sha256"] != sha(args.confirm):
        raise ValueError("Confirmation belongs to another analysis")
    done = {
        (row["id"], row["requested_depth"], row["cap"]) for row in result["witnesses"]
    }
    pending = [
        (case, action)
        for (case_id, action), case in routes.items()
        if (case_id, *action) not in done
    ]
    capped = next(
        (
            row
            for row in analysis["deeper_rescues_at_full_cap"]
            if row["shallow_status"] == "capped" and row["id"] in by_id
        ),
        None,
    )
    if capped is None and args.weighted:
        capped = min(
            (
                row
                for row in report["answers"]
                if row["requested_depth"] == 1 and not row["eos"] and row["id"] in by_id
            ),
            default=None,
            key=lambda row: row["id"],
        )
    done_diagnostic = {
        row["requested_depth"] for row in result.get("extended_cap_deeper", [])
    }
    if "extended_cap" in result:
        done_diagnostic.add(1)
    diagnostic_depths = (1, 2, 3) if args.weighted else (1,)
    pending_diagnostic = [
        depth for depth in diagnostic_depths if capped and depth not in done_diagnostic
    ]
    if not pending and not pending_diagnostic:
        return
    log = args.logs / f"confirm-{len(result['sessions']) + 1}.log"
    with open_native(args.binary, args.model, log, context=CONTEXT) as (native, ready):
        result["sessions"].append(ready)
        save_report(args.output, report)
        for case, action in pending:
            row = request_case(native, case, *action)
            observed = shorten(
                prompt=row["prompt_tokens"],
                generated=row["generated_tokens"],
                correct=row["prediction"] == case["target"],
                completed=row["eos"],
                cap=action.cap,
            )
            matched = observed == expected[case["id"]][action]
            result["witnesses"].append(
                {
                    "id": case["id"],
                    "correct": observed.correct,
                    "matches_replay": matched,
                    **row,
                }
            )
            save_report(args.output, report)
            print(
                f"{case['id']} selected {action.depth}/{action.cap}, correct={observed.correct}, matches_replay={matched}",
                flush=True,
            )
        if pending_diagnostic:
            case = by_id[capped["id"]]
            prompt_tokens = next(
                row["prompt_tokens"]
                for row in report["answers"]
                if row["id"] == case["id"] and row["requested_depth"] == 1
            )
            extended_cap = CONTEXT - prompt_tokens
            for depth in pending_diagnostic:
                row = request_case(native, case, depth, extended_cap)
                measured = {
                    "id": case["id"],
                    "correct": row["eos"] and row["prediction"] == case["target"],
                    **row,
                }
                if depth == 1:
                    result["extended_cap"] = measured
                else:
                    result.setdefault("extended_cap_deeper", []).append(measured)
                save_report(args.output, report)
                print(
                    f"{extended_cap}-token diagnostic {case['id']} depth={depth}, "
                    f"tokens={row['generated_tokens']} eos={row['eos']} correct={measured['correct']}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=Path("results"))
    parser.add_argument("--weighted", action="store_true")
    parser.add_argument(
        "--confirm", type=Path, help="Check the learned policy's chosen actions live"
    )
    args = parser.parse_args()
    if sha(args.model) != MODEL_SHA256:
        raise ValueError("Expected the pinned research GGUF")
    cases = weighted_dataset() if args.weighted else dataset(args.historical)
    settings = {
        "seed": WEIGHTED_SEED if args.weighted else SEED,
        "cases": cases,
        "context": CONTEXT,
        "cap": CAP,
        "cpu_expert_layers": 3,
        "model_sha256": MODEL_SHA256,
        "binary_sha256": sha(args.binary),
        "depths": [1, 2, 3],
    }
    report = (
        read_report(args.output)
        if args.output.exists()
        else {
            "provenance": "measured",
            "settings": settings,
            "sessions": [],
            "answers": [],
        }
    )
    if report["settings"] != settings:
        raise ValueError("Output belongs to a different benchmark")
    if args.confirm:
        confirm(args, report)
        return
    seen = {(row["id"], row["requested_depth"]) for row in report["answers"]}
    pending = [
        (case, depth)
        for case in cases
        for depth in (1, 2, 3)
        if (case["id"], depth) not in seen
    ]
    if not pending:
        return
    log = args.logs / f"mixed-{len(report['sessions']) + 1}.log"
    print(
        f"{len(pending)} requests pending, starting swap={swap_mib()[1]:.0f} MiB",
        flush=True,
    )
    with open_native(args.binary, args.model, log, context=CONTEXT) as (native, ready):
        report["sessions"].append(ready)
        save_report(args.output, report)
        for i, (case, depth) in enumerate(pending, 1):
            row = request_case(native, case, depth, CAP)
            correct = row["eos"] and row["prediction"] == case["target"]
            report["answers"].append({"id": case["id"], "correct": correct, **row})
            save_report(args.output, report)
            print(
                f"{i}/{len(pending)} {case['id']} depth={depth} tokens={row['generated_tokens']} eos={row['eos']} correct={correct}",
                flush=True,
            )


if __name__ == "__main__":
    main()
