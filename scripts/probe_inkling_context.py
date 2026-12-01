"""Probe larger Inkling slots and check a low versus high coding cap in one slot."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmark_inkling_phase4 import SEED, historical_cases, score

from looplab.coding_eval import tasks, verify_worker
from looplab.inkling_runtime import MODEL_SHA256, serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192, 16384, 32768])
    args = parser.parse_args()
    if args.contexts != sorted(set(args.contexts)) or min(args.contexts) < 4096:
        parser.error("Supply distinct, increasing contexts of at least 4096 tokens")
    with args.model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Unexpected model checksum")
    verify_worker()
    depth = 3
    control = "Reply in your final answer with just the capital letter H."
    task = tasks()["merge-intervals"]
    coding = {"group": "coding", "id": task.slug, "prompt": task.prompt}
    graph = next(
        case for case in historical_cases(args.results) if depth in case["depths"]
    )
    report = {
        "provenance": "measured",
        "gguf_sha256": MODEL_SHA256,
        "passes": depth,
        "parallel": 1,
        "seed": SEED,
        "probes": [],
    }
    ready = None
    for context in args.contexts:
        started = time.perf_counter()
        attempt = {"context": context}
        log = args.logs / f"higher-{context}.log"
        try:
            with serve(args.server, args.model, depth, context, log) as runtime:
                result = runtime.generate(control, effort="low", limit=None, seed=SEED)
                result.pop("logprobs")
                passed = (
                    result["visible_answer"].strip() == "H"
                    and result["finish_reason"] == "stop"
                )
                attempt.update(
                    result,
                    status="passed" if passed else "failed",
                    startup_seconds=runtime.startup_seconds,
                    swap_growth_mib=round(
                        max(runtime.swap_samples_mib) - runtime.swap_start_mib, 2
                    ),
                )
        except (TimeoutError, OSError, RuntimeError) as error:
            attempt.update(status="failed", description=str(error).split(". See ")[0])
            if (
                log.exists()
                and "kIOGPUCommandBufferCallbackErrorOutOfMemory"
                in log.read_text(errors="replace")
            ):
                attempt["metal_out_of_memory"] = True
        attempt["test_seconds"] = time.perf_counter() - started
        report["probes"].append(attempt)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(context, attempt["status"], attempt.get("description", ""), flush=True)
        if attempt["status"] != "passed":
            break
        ready = context

    context = ready or 4096
    report["budget_controls"] = {"context": context, "cases": []}
    with serve(
        args.server, args.model, depth, context, args.logs / "controlled-budget.log"
    ) as runtime:
        for case in (coding, graph):
            for cap in (192, None):
                response = runtime.generate(
                    case["prompt"], effort="low", limit=cap, seed=SEED
                )
                response.pop("logprobs")
                row = {
                    "id": case["id"],
                    "group": case["group"],
                    **response,
                    **score(case, response),
                }
                report["budget_controls"]["cases"].append(row)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print(
                    case["group"],
                    "cap",
                    row["max_tokens"],
                    row["finish_reason"],
                    row["correct"],
                    row["completion_tokens"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
