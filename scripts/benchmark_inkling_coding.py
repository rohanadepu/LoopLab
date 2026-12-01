"""Measure fixed depths, model-selected depth, and a public-test repair branch."""

import argparse
import hashlib
import platform
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from looplab.coding_challenges import SEED, Challenge, challenges
from looplab.coding_eval import CodingTask, grade, verify_worker
from looplab.inkling_runtime import MODEL_SHA256, read_report, save_report, serve

DEPTHS = (1, 3, 2)
GENERATION_SEED = 471087
FORECAST_CAP = 192
GRADER_VERSION = 3


def judge(challenge: Challenge, response: dict) -> dict:
    source = response["visible_answer"]
    if response["finish_reason"] != "stop":
        return {
            "status": "truncated"
            if response["finish_reason"] == "length"
            else "unfinished",
            "tests_passed": 0,
            "tests_total": len(challenge.task.tests),
            "correct": False,
            "public_failed": list(range(len(challenge.public))),
            "public_seconds": 0.0,
        }
    start = time.perf_counter()
    failed = [
        i
        for i, case in enumerate(challenge.public)
        if grade(
            source,
            CodingTask(challenge.task.slug, "", [case]),
            allow_literal_initializers=True,
        )["status"]
        != "passed"
    ]
    public_seconds = time.perf_counter() - start
    result = grade(source, challenge.task, allow_literal_initializers=True)
    return {
        **result,
        "correct": result["status"] == "passed",
        "public_failed": failed,
        "public_seconds": public_seconds,
    }


def forecast_prompt(challenge: Challenge) -> str:
    return (
        "A Python solver can use 1, 2, or 3 internal passes. Pick the smallest "
        "pass count you expect will reliably solve this task including edge cases. "
        "Use 1 for a straightforward implementation, 2 for moderate reasoning, "
        "and 3 for difficult correctness or performance tradeoffs. "
        "Do not solve it or write code. Give only the single digit 1, 2, or 3 in your final answer.\n\n"
        + challenge.task.problem
    )


def repair_prompt(challenge: Challenge, first: dict) -> str:
    feedback = []
    for i in first["public_failed"]:
        args, expected = challenge.public[i]
        supplied = ", ".join(repr(arg) for arg in args)
        feedback.append(
            f"The submission did not pass public example solve({supplied}) -> {expected!r}."
        )
    return (
        challenge.prompt
        + "\n\nA prior attempt did not pass the checks below. Produce a complete corrected Python function.\n"
        + "\n".join(feedback)
        + "\n\nPrior attempt:\n"
        + (first["visible_answer"][:5000] or "[No final code was returned.]")
    )


def plan_depth(
    cases: dict[str, Challenge], answers: list[dict], depth: int
) -> list[tuple[str, Challenge, str]]:
    plan = [
        ("fixed", challenge, challenge.prompt)
        for challenge in cases.values()
        if depth != 2 or challenge.split == "test"
    ]
    if depth == 1:
        plan.extend(
            ("forecast", challenge, forecast_prompt(challenge))
            for challenge in cases.values()
        )
    if depth == 3:
        first = {
            row["id"]: row
            for row in answers
            if row["mode"] == "fixed" and row["passes"] == 1
        }
        if set(first) != set(cases):
            raise ValueError("Complete the one-pass benchmark before measuring repair")
        plan.extend(
            ("repair", challenge, repair_prompt(challenge, first[slug]))
            for slug, challenge in cases.items()
            if first[slug]["public_failed"] and first[slug]["visible_answer"].strip()
        )
    complete = {(row["mode"], row["id"], row["passes"]) for row in answers}
    return [
        (mode, task, prompt)
        for mode, task, prompt in plan
        if (mode, task.task.slug, depth) not in complete
    ]


def score_forecast(response: dict) -> dict:
    match = re.fullmatch(r"[123]", response["visible_answer"].strip())
    return {
        "selected_passes": int(match[0])
        if match and response["finish_reason"] == "stop"
        else None,
    }


def upgrade_grades(report: dict, cases: dict[str, Challenge]) -> None:
    if report.get("grader_version") == GRADER_VERSION:
        return
    for row in report["answers"]:
        if row["mode"] == "forecast":
            continue
        row.pop("detail", None)
        row.update(judge(cases[row["id"]], row))
    report["grader_version"] = GRADER_VERSION


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--logs", type=Path, required=True)
    p.add_argument("--depths", type=int, nargs="+", default=DEPTHS)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--parallel", type=int, choices=(1, 2), default=1)
    p.add_argument("--cpu-moe-layers", type=int, choices=range(7), default=0)
    args = p.parse_args()
    if (
        not set(args.depths) <= set(DEPTHS)
        or args.context < 1024
        or args.max_tokens < 256
    ):
        p.error(
            "Expected depths in 1–3, at least 1024 context tokens, and a cap of at least 256"
        )
    verify_worker()
    with args.model.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != MODEL_SHA256:
        raise ValueError("The model differs from the pinned research IQ4_NL checkpoint")
    cases = challenges()
    settings = {
        "model": "ggml-org/TML-d24-varloop-research-GGUF",
        "model_revision": "7af7f5e17b57395455bd8a37d8cfefa98824ca6e",
        "gguf_sha256": sha,
        "llama_cpp": subprocess.run(
            [str(args.server.resolve()), "--version"],
            capture_output=True,
            text=True,
            check=True,
        ).stderr.strip(),
        "platform": platform.platform(),
        "case_seed": SEED,
        "generation_seed": GENERATION_SEED,
        "context": args.context,
        "max_tokens": args.max_tokens,
        "forecast_max_tokens": FORECAST_CAP,
        "forecast_effort": "minimal",
        "generation_effort": "low",
        "temperature": 0,
        "cases": [
            {
                "id": challenge.task.slug,
                "split": challenge.split,
                "prompt": challenge.prompt,
                "public_tests": len(challenge.public),
                "hidden_tests": len(challenge.task.tests),
            }
            for challenge in cases.values()
        ],
    }
    report = (
        read_report(args.output)
        if args.output.exists()
        else {"provenance": "measured", "settings": settings, "runs": [], "answers": []}
    )
    if "parallel" in report["settings"]:
        previous_parallel = report["settings"].pop("parallel")
        for run in report["runs"]:
            run["parallel"] = previous_parallel
        for row in report["answers"]:
            row["parallel"] = previous_parallel
    if report["settings"] != settings:
        raise ValueError("Output settings differ. Choose another output file")
    upgrade_grades(report, cases)
    save_report(args.output, report)
    for depth in args.depths:
        pending = plan_depth(cases, report["answers"], depth)
        if not pending:
            continue
        log = args.logs / f"coding-passes-{depth}-{len(report['runs']) + 1}.log"
        with (
            serve(
                args.server,
                args.model,
                depth,
                args.context,
                log,
                parallel=args.parallel,
                cpu_moe_layers=args.cpu_moe_layers,
            ) as runtime,
            ThreadPoolExecutor(max_workers=args.parallel) as executor,
        ):
            run = {
                "passes": depth,
                "parallel": args.parallel,
                "cpu_moe_layers": args.cpu_moe_layers,
                "startup_seconds": runtime.startup_seconds,
                "swap_start_mib": runtime.swap_start_mib,
            }
            report["runs"].append(run)
            print(
                f"{depth} passes, {len(pending)} requests, {args.parallel} slots, server ready in {runtime.startup_seconds:.1f}s",
                flush=True,
            )

            def generate(request: tuple[str, Challenge, str]) -> dict:
                mode, _, prompt = request
                forecast = mode == "forecast"
                return runtime.generate(
                    prompt,
                    effort="minimal" if forecast else "low",
                    limit=FORECAST_CAP if forecast else args.max_tokens,
                    seed=GENERATION_SEED,
                )

            futures = {
                executor.submit(generate, request): request for request in pending
            }
            for future in as_completed(futures):
                mode, challenge, prompt = futures[future]
                response = future.result()
                forecast = mode == "forecast"
                response.pop("logprobs")
                metrics = (
                    score_forecast(response) if forecast else judge(challenge, response)
                )
                report["answers"].append(
                    {
                        "id": challenge.task.slug,
                        "mode": mode,
                        "passes": depth,
                        "parallel": args.parallel,
                        "cpu_moe_layers": args.cpu_moe_layers,
                        **response,
                        **metrics,
                        "layer_tokens": (12 + 12 * depth)
                        * (response["prompt_tokens"] + response["completion_tokens"]),
                        **({"repair_prompt": prompt} if mode == "repair" else {}),
                    }
                )
                run["peak_sampled_swap_growth_mib"] = round(
                    max(runtime.swap_samples_mib) - runtime.swap_start_mib, 2
                )
                save_report(args.output, report)
                print(
                    mode,
                    challenge.task.slug,
                    metrics.get("status", metrics.get("selected_passes")),
                    f"public_fail={len(metrics.get('public_failed', []))}, hidden={metrics.get('tests_passed')}",
                    f"{response['completion_tokens']} tokens, {response['seconds']:.1f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
