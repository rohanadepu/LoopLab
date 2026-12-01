"""Compare request depth fields with a real startup pass-count override."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from benchmark_inkling_coding import GENERATION_SEED, forecast_prompt, judge

from looplab.coding_challenges import Challenge, challenges
from looplab.coding_eval import verify_worker
from looplab.inkling_runtime import (
    LOOP_KEY,
    MODEL_SHA256,
    Runtime,
    api,
    read_report,
    save_report,
    serve,
)

CONTROL = {
    "messages": [
        {
            "role": "user",
            "content": "Start at 12, double it, subtract 7, and add 9. Reply with only the final integer.",
        }
    ],
    "reasoning_effort": "low",
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_format": "deepseek",
    "temperature": 0,
    "cache_prompt": False,
    "seed": 471087,
    "max_tokens": 128,
    "logprobs": True,
    "top_logprobs": 1,
}
GRAPH_CONTROL = {
    **CONTROL,
    "messages": [
        {
            "role": "user",
            "content": (
                "Follow the directed edges for exactly the given number of hops. "
                "In your final answer, reply with just the final node letter.\n"
                "Edges: K->G, A->F, B->C, C->K, J->I, I->H, D->B, F->E, G->L, E->J, H->D, L->A\n"
                "Start: E\nHops: 5"
            ),
        }
    ],
    "max_tokens": 256,
}
ATTEMPTED = ({}, {"loop_num_passes": 3}, {"loop_count": 3}, {LOOP_KEY: 3})


def fingerprints(base: str, fields: dict, control: dict) -> dict:
    reply = api(base, "/v1/chat/completions", {**control, **fields}, timeout=90)
    choice = reply["choices"][0]
    tokens = [token["id"] for token in choice["logprobs"]["content"]]
    if len(tokens) < 2:
        raise ValueError("No usable token trace from the runtime")
    return {
        "visible_answer": (choice["message"].get("content") or "").strip(),
        "completion_tokens": reply["usage"]["completion_tokens"],
        "finish_reason": choice["finish_reason"],
        "token_id_trace_sha256": hashlib.sha256(
            json.dumps(tokens).encode()
        ).hexdigest(),
    }


def try_depth_fields(runtime: Runtime, control: dict) -> list[dict]:
    rows = []
    for fields in ATTEMPTED:
        try:
            row = fingerprints(runtime.url, fields, control)
        except OSError as error:
            row = {"request_error": str(error)}
        rows.append({"fields": fields, "verified_startup_depth": runtime.passes, **row})
    return rows


def constrained_forecast(runtime: Runtime, task: Challenge) -> dict:
    """Ask for a depth decision with exactly one visible token and no thinking channel."""
    started = time.perf_counter()
    prompt = api(
        runtime.url,
        "/apply-template",
        {
            "messages": [{"role": "user", "content": forecast_prompt(task)}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )["prompt"]
    if not prompt.endswith("<|content_text|>"):
        prompt += "<|content_text|>"
    result = api(
        runtime.url,
        "/completion",
        {
            "prompt": prompt,
            "grammar": "root ::= [123]",
            "n_predict": 1,
            "seed": GENERATION_SEED,
            "temperature": 0,
            "cache_prompt": False,
        },
        timeout=90,
    )
    text = result["content"].strip()
    prompt_tokens = result["tokens_evaluated"]
    generated_tokens = result["tokens_predicted"]
    return {
        "id": task.task.slug,
        "mode": "constrained_forecast",
        "passes": runtime.passes,
        "selected_passes": int(text) if text in {"1", "2", "3"} else None,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": generated_tokens,
        "seconds": time.perf_counter() - started,
        "layer_tokens": (12 + 12 * runtime.passes) * (prompt_tokens + generated_tokens),
    }


def rescue_first_capped_task(runtime: Runtime, benchmark: dict) -> dict | None:
    split = {case["id"]: case["split"] for case in benchmark["settings"]["cases"]}
    capped = [
        row
        for row in benchmark["answers"]
        if row["mode"] == "fixed"
        and row["passes"] == runtime.passes
        and row["finish_reason"] == "length"
    ]
    if not capped:
        return None
    prior = min(capped, key=lambda row: (split[row["id"]] != "test", row["id"]))
    task = challenges()[prior["id"]]
    reply = runtime.generate(
        task.prompt, effort="low", limit=None, seed=GENERATION_SEED
    )
    reply.pop("logprobs")
    return {
        "id": task.task.slug,
        "split": task.split,
        "passes": runtime.passes,
        "baseline_max_tokens": prior["max_tokens"],
        "baseline_completion_tokens": prior["completion_tokens"],
        "larger_budget": {**reply, **judge(task, reply)},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--cpu-moe-layers", type=int, choices=range(7), default=0)
    p.add_argument(
        "--graph-only",
        action="store_true",
        help="Append the five-hop control to an existing report",
    )
    p.add_argument(
        "--coding-results",
        type=Path,
        help="Retry one capped one-pass coding case at the context budget",
    )
    args = p.parse_args()
    with args.model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("The model differs from the pinned research checkpoint")
    report = {
        "provenance": "measured",
        "gguf_sha256": MODEL_SHA256,
        "context": 4096,
        "cpu_moe_layers": args.cpu_moe_layers,
        "request_attempts": [],
    }
    if args.graph_only:
        existing = read_report(args.output)
        for key in ("gguf_sha256", "context", "cpu_moe_layers"):
            if existing[key] != report[key]:
                raise ValueError(f"Existing report differs on {key}")
        report = existing
    if args.coding_results and not args.graph_only:
        verify_worker()
    report["graph_control"] = {}
    with serve(
        args.server,
        args.model,
        1,
        4096,
        args.logs / "depth-request-one.log",
        cpu_moe_layers=args.cpu_moe_layers,
    ) as runtime:
        report["graph_control"]["request_attempts"] = try_depth_fields(
            runtime, GRAPH_CONTROL
        )
        if not args.graph_only:
            report["request_attempts"] = try_depth_fields(runtime, CONTROL)
        save_report(args.output, report)
        if args.coding_results and not args.graph_only:
            report["constrained_forecasts"] = []
            for task in challenges().values():
                row = constrained_forecast(runtime, task)
                report["constrained_forecasts"].append(row)
                save_report(args.output, report)
                print(
                    "constrained forecast",
                    row["id"],
                    row["selected_passes"],
                    flush=True,
                )
            report["coding_cap_retry"] = rescue_first_capped_task(
                runtime, read_report(args.coding_results)
            )
            save_report(args.output, report)
    with serve(
        args.server,
        args.model,
        3,
        4096,
        args.logs / "depth-request-three.log",
        cpu_moe_layers=args.cpu_moe_layers,
    ) as runtime:
        report["graph_control"]["startup_control"] = {
            "verified_startup_depth": 3,
            **fingerprints(runtime.url, {}, GRAPH_CONTROL),
        }
        if not args.graph_only:
            report["startup_control"] = {
                "verified_startup_depth": 3,
                **fingerprints(runtime.url, {}, CONTROL),
            }
    save_report(args.output, report)


if __name__ == "__main__":
    main()
