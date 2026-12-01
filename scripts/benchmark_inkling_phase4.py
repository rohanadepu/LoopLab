"""Rerun cap hits and measure Inkling graph, arithmetic, and Python cases."""

import argparse
import hashlib
import platform
import random
import re
import subprocess
from pathlib import Path

from benchmark_inkling import FINAL_LETTER, INSTRUCTION, NODE_LETTERS

from looplab.coding_eval import grade, tasks, verify_worker
from looplab.graph import GraphExample, GraphTask, generate_examples
from looplab.inkling_runtime import MODEL_SHA256, serve
from looplab.inkling_runtime import read_report as read
from looplab.inkling_runtime import save_report as save

SEED = 20261123
FRESH_SEED = 720401
DEPTHS = (1, 3, 2, 4)
MAIN = "inkling-corrected-m5-sweep.json"
FOUR = "inkling-corrected-m5-four-pass.json"


def graph_case(
    case_id: str, edges: list[list[str]], start: str, hops: int, answer: str
) -> dict:
    successors = dict(edges)
    target = start
    for _ in range(hops):
        target = successors[target]
    if len(successors) != 12 or target != answer:
        raise ValueError(f"Invalid graph for {case_id}")
    edge_text = ", ".join(f"{a}->{b}" for a, b in edges)
    return {
        "id": case_id,
        "hops": hops,
        "expected": answer,
        "edges": edges,
        "prompt": f"{INSTRUCTION}\nEdges: {edge_text}\nStart: {start}\nHops: {hops}",
    }


def fresh_graphs(results: Path) -> list[dict]:
    previous = [
        case
        for path in results.glob("inkling-*.json")
        if path.name
        in {
            MAIN,
            FOUR,
            "inkling-corrected-validation.json",
            "inkling-research-m5-pilot.json",
        }
        for case in read(path)["cases"]
    ]
    exclusions = []
    for case in previous:
        edges = dict(case["edges"])
        graph = tuple(NODE_LETTERS.index(edges[node]) for node in NODE_LETTERS)
        exclusions.append(GraphExample((), 0, 0, 0, graph))
    corpus = generate_examples(
        GraphTask(12), "test", range(1, 7), 2, FRESH_SEED, exclude=exclusions
    )
    variants = []
    for i, example in enumerate(corpus):
        case_id = f"heldout-h{example.hops}-{i // 6 + 1}"
        edges = [[NODE_LETTERS[a], NODE_LETTERS[b]] for a, b in example.tokens[:12]]
        start = NODE_LETTERS[example.start]
        answer = NODE_LETTERS[example.target]
        original = graph_case(case_id, edges, start, example.hops, answer)
        variants.append(
            {**original, "group": "graph", "variant": "original", "depths": [1, 3]}
        )
        if i < 6:
            shuffled = random.Random(f"{FRESH_SEED}:{case_id}").sample(
                edges, len(edges)
            )
            if shuffled == edges:
                shuffled = shuffled[1:] + shuffled[:1]
            variant = graph_case(case_id, shuffled, start, example.hops, answer)
            variants.append(
                {**variant, "group": "graph", "variant": "reshuffled", "depths": [1, 3]}
            )
    return variants


def historical_cases(results: Path) -> list[dict]:
    main = read(results / MAIN)
    four = read(results / FOUR)
    if main["cases"] != four["cases"]:
        raise ValueError("Historical runs do not use the same graph cases")
    cases = {case["id"]: case for case in main["cases"]}
    repeats = []
    for run in main["inkling"] + four["inkling"]:
        depth = run["passes"]
        hits = sorted(
            (row for row in run["answers"] if row["truncated"]),
            key=lambda row: row["case"],
        )
        for row in hits[:2]:
            case = cases[row["case"]]
            graph = graph_case(
                case["id"], case["edges"], case["start"], case["hops"], case["target"]
            )
            repeats.append(
                {
                    **graph,
                    "group": "budget",
                    "variant": "historical_cap_hit",
                    "depths": [depth],
                    "prior_max_tokens": 192,
                    "prior_correct": row["correct"],
                    "prior_generated_tokens": row["tokens"]["completion_tokens"],
                }
            )
    return repeats


def arithmetic() -> list[dict]:
    prompts = [
        (13, [("+", 8), ("*", 3), ("-", 5), ("//", 2)]),
        (-9, [("*", 7), ("+", 4), ("//", 5), ("-", 6), ("*", -2), ("+", 17)]),
        (
            23,
            [
                ("*", 7),
                ("-", 5),
                ("%", 19),
                ("*", -4),
                ("+", 13),
                ("//", 3),
                ("-", 8),
                ("*", 7),
                ("%", 11),
            ],
        ),
    ]
    operators = {
        "+": (int.__add__, "add"),
        "-": (int.__sub__, "subtract"),
        "*": (int.__mul__, "multiply by"),
        "//": (int.__floordiv__, "floor-divide by"),
        "%": (int.__mod__, "take the remainder modulo"),
    }
    out = []
    for i, (initial, steps) in enumerate(prompts, 1):
        value = initial
        instructions = []
        for symbol, operand in steps:
            operation, text = operators[symbol]
            value = operation(value, operand)
            instructions.append(f"{text} {operand}")
        out.append(
            {
                "id": f"arithmetic-chain-{i}",
                "group": "arithmetic",
                "variant": "original",
                "depths": [1, 3],
                "steps": len(steps),
                "expected": str(value),
                "prompt": "Apply each integer operation to the current value in order. Floor division rounds down. Remainder uses a positive modulus. In your final answer, reply with just the final integer.\n"
                f"Start: {initial}\n"
                + "\n".join(f"{n}. {text}" for n, text in enumerate(instructions, 1)),
            }
        )
    return out


def planned_cases(results: Path) -> list[dict]:
    coding = [
        {
            "id": task.slug,
            "group": "coding",
            "variant": "original",
            "depths": [1, 3],
            "prompt": task.prompt,
        }
        for task in tasks().values()
    ]
    return coding + arithmetic() + fresh_graphs(results) + historical_cases(results)


def score(case: dict, response: dict) -> dict:
    content = response["visible_answer"].strip()
    if case["group"] == "coding":
        task = tasks()[case["id"]]
        if response["finish_reason"] != "stop":
            return {
                "correct": False,
                "status": "truncated"
                if response["finish_reason"] == "length"
                else "unfinished",
                "tests_passed": 0,
                "tests_total": len(task.tests),
            }
        grading = grade(content, task)
        return {"correct": grading["status"] == "passed", **grading}
    pattern = r"[+-]?\d+" if case["group"] == "arithmetic" else FINAL_LETTER
    match = re.fullmatch(pattern, content)
    prediction = (
        (str(int(content)) if case["group"] == "arithmetic" else match[1].upper())
        if match
        else None
    )
    status = "valid" if match else "malformed" if content else "empty"
    return {
        "prediction": prediction,
        "status": status,
        "correct": response["finish_reason"] == "stop"
        and prediction == case["expected"],
    }


def key(case: dict, depth: int) -> tuple[str, str, str, int]:
    return case["group"], case["id"], case["variant"], depth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    args = parser.parse_args()
    if not set(args.depths) <= set(DEPTHS) or args.context < 512:
        parser.error("Pass counts must be in 1–4 and context must be at least 512")
    plan = planned_cases(args.results)
    verify_worker()
    with args.model.open("rb") as stream:
        actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual_hash != MODEL_SHA256:
        raise ValueError("Model hash differs from the pinned IQ4_NL quantization")
    settings = {
        "schema_version": 1,
        "model": "ggml-org/TML-d24-varloop-research-GGUF",
        "model_revision": "7af7f5e17b57395455bd8a37d8cfefa98824ca6e",
        "quantization": "IQ4_NL",
        "gguf_sha256": actual_hash,
        "llama_cpp": subprocess.run(
            [str(args.server.resolve()), "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stderr.strip(),
        "seed": SEED,
        "fresh_graph_seed": FRESH_SEED,
        "platform": platform.platform(),
        "context_per_slot": args.context,
        "parallel": 1,
        "temperature": 0,
        "reasoning_effort": "low",
        "max_tokens_rule": "context minus rendered prompt tokens minus 16",
        "historical_selection": "Up to two old cap hits per pass count, sorted by historical case ID.",
        "cases": plan,
    }
    report = (
        read(args.output)
        if args.output.exists()
        else {"provenance": "measured", "settings": settings, "runs": [], "answers": []}
    )
    if report["settings"] != settings:
        raise ValueError(
            "Output settings differ; choose another output file to avoid mixing runs"
        )
    complete = {key(row, row["passes"]) for row in report["answers"]}
    save(args.output, report)
    for depth in args.depths:
        pending = [
            case
            for case in plan
            if depth in case["depths"] and key(case, depth) not in complete
        ]
        if not pending:
            continue
        log = args.logs / f"passes-{depth}-{len(report['runs']) + 1}.log"
        with serve(args.server, args.model, depth, args.context, log) as runtime:
            run = {
                "passes": depth,
                "layer_applications": 12 + 12 * depth,
                "startup_seconds": runtime.startup_seconds,
                "swap_start_mib": runtime.swap_start_mib,
            }
            report["runs"].append(run)
            print(
                f"{depth} pass(es), {len(pending)} requests, server ready in {runtime.startup_seconds:.1f}s",
                flush=True,
            )
            for case in pending:
                response = runtime.generate(
                    case["prompt"], effort="low", limit=None, seed=SEED
                )
                response.pop("logprobs")
                metrics = score(case, response)
                report["answers"].append(
                    {
                        **{field: case[field] for field in ("id", "group", "variant")},
                        **response,
                        **metrics,
                        "passes": depth,
                        "layer_tokens": run["layer_applications"]
                        * (response["prompt_tokens"] + response["completion_tokens"]),
                    }
                )
                run["peak_sampled_swap_growth_mib"] = round(
                    max(runtime.swap_samples_mib) - runtime.swap_start_mib, 2
                )
                save(args.output, report)
                print(
                    f"  {case['group']}/{case['id']}/{case['variant']}: {metrics['status']}, correct={metrics['correct']}, {response['completion_tokens']}/{response['max_tokens']} tokens, {response['seconds']:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
