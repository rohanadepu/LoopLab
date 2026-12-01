"""Test request-local Inkling loop counts against independently loaded fixed depths."""

import argparse
import hashlib
import json
import platform
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from looplab.inkling_runtime import MODEL_SHA256, save_report, swap_mib

REVISION = "f5e6915c28f10330885fcb9243a93ae98d3115ab"
PROMPTS = {
    "graph": (
        "Follow the directed edges for exactly five hops from E. Reply with the final node. "
        "Edges: K->G, A->F, B->C, C->K, J->I, I->H, D->B, F->E, G->L, E->J, H->D, L->A"
    ),
    "coding": (
        "Write a Python function solve(nums) that returns the first index where the sum "
        "of elements to its left equals the sum of elements to its right. Return -1 "
        "for an empty list or if no index works. The list can include negative numbers."
    ),
}
DYNAMIC_DEPTHS = (3, 1, 2, 3, 4, 1, 2, 3, 1)
DYNAMIC_CASES = (
    "graph",
    "graph",
    "graph",
    "graph",
    "graph",
    "coding",
    "coding",
    "coding",
    "graph",
)


class Request(NamedTuple):
    case: str
    depth: int


def run_process(
    binary: Path,
    model: Path,
    loaded_depth: int,
    requests: Sequence[Request],
    *,
    max_tokens: int,
    context: int,
    cpu_expert_layers: int,
    log: Path,
) -> dict:
    payload = "".join(
        f"{request.depth}\t{max_tokens}\t{PROMPTS[request.case].encode().hex()}\n"
        for request in requests
    )
    log.parent.mkdir(parents=True, exist_ok=True)
    _, baseline_swap = swap_mib()
    samples = [baseline_swap]
    stop = threading.Event()
    stopped_for_memory = threading.Event()
    started = perf_counter()
    with (
        log.open("w") as stream,
        subprocess.Popen(
            [
                str(binary.resolve()),
                str(model.resolve()),
                str(loaded_depth),
                str(cpu_expert_layers),
                str(context),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stream,
            text=True,
        ) as process,
    ):

        def watch() -> None:
            while not stop.wait(1):
                if process.poll() is not None:
                    return
                pressure, swap = swap_mib()
                samples.append(swap)
                growth = swap - baseline_swap
                if growth > 4096 or (pressure >= 4 and growth > 1536):
                    stopped_for_memory.set()
                    process.kill()
                    return

        guard = threading.Thread(target=watch, daemon=True)
        guard.start()
        try:
            stdout, _ = process.communicate(payload, timeout=240)
        except subprocess.TimeoutExpired as error:
            process.kill()
            process.communicate()
            raise RuntimeError(f"Native depth probe timed out. See {log}") from error
        finally:
            stop.set()
            guard.join(timeout=2)
    if process.returncode:
        reason = (
            "Memory guard stopped the process"
            if stopped_for_memory.is_set()
            else f"Native process exited {process.returncode}"
        )
        raise RuntimeError(f"{reason}. See {log}")
    rows = [json.loads(line) for line in stdout.splitlines() if line]
    if len(rows) != len(requests) + 1 or rows[0]["status"] != "ready":
        raise ValueError(
            f"Expected one model load and {len(requests)} responses. See {log}"
        )
    if rows[0]["loaded_layer_slots"] != 12 + 12 * loaded_depth:
        raise ValueError(
            "Loaded graph capacity does not match the requested reference depth"
        )
    loads = log.read_text().count("load_tensors: loading model tensors")
    if loads != 1:
        raise ValueError(f"Expected one tensor load. Observed {loads}. See {log}")
    return {
        "model": rows[0],
        "tensor_loads": loads,
        "swap_growth_mib": round(max(samples) - baseline_swap, 2),
        "wall_seconds": perf_counter() - started,
        "responses": [
            {"case": req.case, "request_depth": req.depth, **response}
            for req, response in zip(requests, rows[1:], strict=True)
        ],
    }


def compare(dynamic: dict, fixed: dict) -> list[dict]:
    references = {
        (int(depth), row["case"]): row
        for depth, run in fixed.items()
        for row in run["responses"]
    }
    results = []
    for row in dynamic["responses"]:
        depth, case = row["request_depth"], row["case"]
        if depth == 4:
            results.append(
                {
                    "depth": depth,
                    "case": case,
                    "rejected": row["status"] == "error"
                    and row["reason"] == "context_rejected",
                }
            )
            continue
        baseline = references[depth, case]
        if baseline["status"] != "ok" or row["status"] != "ok":
            raise ValueError(f"Missing inference results for {case} at depth {depth}")
        actual = row["trace"]
        reference = baseline["trace"]
        same_length = len(actual) == len(reference)
        results.append(
            {
                "depth": depth,
                "case": case,
                "generated_tokens": len(actual),
                "identical_token_ids": same_length
                and all(a["token"] == b["token"] for a, b in zip(actual, reference)),
                "identical_full_logit_fingerprints": same_length
                and all(
                    a["logits_hash"] == b["logits_hash"]
                    for a, b in zip(actual, reference)
                ),
                "largest_top_logit_delta": max(
                    abs(a["top_logit"] - b["top_logit"])
                    for a, b in zip(actual, reference)
                ),
                "identical_cache_bytes": row["cache_bytes"] == baseline["cache_bytes"],
                "cache_bytes": row["cache_bytes"],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument(
        "--context", type=int, default=512, choices=(512, 1024, 2048, 4096)
    )
    parser.add_argument("--cpu-expert-layers", type=int, default=3, choices=range(7))
    parser.add_argument("--tokens", type=int, default=24, choices=range(1, 129))
    args = parser.parse_args()
    with args.model.open("rb") as src:
        sha = hashlib.file_digest(src, "sha256").hexdigest()
    if sha != MODEL_SHA256:
        raise ValueError("Model differs from the pinned IQ4_NL research GGUF")
    settings = {
        "gguf_sha256": sha,
        "llama_cpp_revision": REVISION,
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "platform": platform.platform(),
        "context": args.context,
        "cpu_expert_layers": args.cpu_expert_layers,
        "max_generated_tokens": args.tokens,
        "prompts": PROMPTS,
    }
    if args.output.exists():
        report = json.loads(args.output.read_text())
        if report["settings"] != settings:
            raise ValueError(
                "Choose a new output file for different benchmark settings"
            )
    else:
        report = {"provenance": "measured", "settings": settings, "fixed": {}}

    def measure(label: str, depth: int, requests: Sequence[Request]) -> dict:
        print(f"Running {label}", flush=True)
        result = run_process(
            args.binary,
            args.model,
            depth,
            requests,
            max_tokens=args.tokens,
            context=args.context,
            cpu_expert_layers=args.cpu_expert_layers,
            log=args.logs / f"{label}.log",
        )
        print(
            f"{label} loaded in {result['model']['load_ms'] / 1000:.2f}s, finished in {result['wall_seconds']:.2f}s",
            flush=True,
        )
        return result

    if "shared" not in report:
        requests = [
            Request(case, depth)
            for case, depth in zip(DYNAMIC_CASES, DYNAMIC_DEPTHS, strict=True)
        ]
        report["shared"] = measure("shared", 3, requests)
        save_report(args.output, report)
    for depth in (1, 2, 3):
        key = str(depth)
        if key not in report["fixed"]:
            report["fixed"][key] = measure(
                f"fixed-{key}", depth, [Request(case, 0) for case in PROMPTS]
            )
            save_report(args.output, report)
    checks = compare(report["shared"], report["fixed"])
    report["checks"] = checks
    save_report(args.output, report)
    if not all(
        row.get("rejected", False)
        if row["depth"] == 4
        else row["identical_token_ids"]
        and row["identical_full_logit_fingerprints"]
        and row["identical_cache_bytes"]
        for row in checks
    ):
        raise SystemExit("At least one runtime equivalence check failed")
    if not any(
        a["trace"][0]["logits_hash"] != b["trace"][0]["logits_hash"]
        for a, b in zip(
            report["fixed"]["1"]["responses"],
            report["fixed"]["3"]["responses"],
            strict=True,
        )
    ):
        raise SystemExit("The fixed-depth controls did not detect a depth effect")
    print(
        "Verified alternating depths, invalid-depth recovery, logits, token IDs, and cache allocation",
        flush=True,
    )


if __name__ == "__main__":
    main()
