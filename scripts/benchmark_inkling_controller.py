"""Collect paired graph outcomes with the native request-local Inkling runtime."""

import argparse
import hashlib
import json
import random
import re
import selectors
import string
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from looplab.inkling_runtime import MODEL_SHA256, read_report, save_report, swap_mib

SEED = 746103
MAX_BUDGET = 320
CONTEXT = 512
LETTERS = string.ascii_uppercase[:12]
ANSWER = re.compile(r"(?:Final(?: answer)?:\s*)?([A-L])[.!]?", re.IGNORECASE)
INSTRUCTION = (
    "Follow the directed edges for exactly the given number of hops. "
    "In your final answer, reply with just the final node letter."
)
TEMPLATE = (
    "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
    "<|message_user|><|content_text|>{prompt}<|end_message|>"
)


def fresh_cases(results: Path, per_hop: int) -> list[dict]:
    history = []
    for name in (
        "inkling-corrected-m5-sweep.json",
        "inkling-corrected-validation.json",
        "inkling-research-m5-pilot.json",
        "inkling-phase4-m5.json",
    ):
        recorded = read_report(results / name)
        history.extend(recorded.get("cases") or recorded["settings"]["cases"])
    seen = {
        tuple(sorted(map(tuple, case["edges"]))) for case in history if "edges" in case
    }
    rng = random.Random(SEED)
    cases = []
    for hops in range(1, 7):
        for i in range(per_hop):
            while True:
                cycle = rng.sample(LETTERS, len(LETTERS))
                edges = list(zip(cycle, cycle[1:] + cycle[:1]))
                identity = tuple(sorted(edges))
                if identity not in seen:
                    seen.add(identity)
                    break
            rng.shuffle(edges)
            start = rng.randrange(len(cycle))
            expected = cycle[(start + hops) % len(cycle)]
            cases.append(
                {
                    "id": f"fresh-h{hops}-{i + 1:02d}",
                    "hops": hops,
                    "edges": [list(edge) for edge in edges],
                    "start": cycle[start],
                    "target": expected,
                }
            )
    rng.shuffle(cases)
    return cases


def prompt_for(case: dict) -> str:
    edges = ", ".join(f"{a}->{b}" for a, b in case["edges"])
    return (
        f"{INSTRUCTION}\nEdges: {edges}\nStart: {case['start']}\nHops: {case['hops']}"
    )


class Native:
    def __init__(
        self, process: subprocess.Popen, selector: selectors.BaseSelector, log: Path
    ):
        self.process, self.selector, self.log = process, selector, log

    def read(self, timeout: int = 120) -> dict:
        if not self.selector.select(timeout=timeout):
            raise RuntimeError(f"Response timed out. See {self.log}")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Native process ended. See {self.log}")
        return json.loads(line)

    def request(
        self,
        prompt: str,
        depth: int,
        cap: int,
        *,
        answer_pattern: re.Pattern[str] = ANSWER,
        timeout: int = 120,
    ) -> dict:
        body = TEMPLATE.format(prompt=prompt).encode().hex()
        start = perf_counter()
        self.process.stdin.write(f"{depth}\t{cap}\t{body}\n".encode())
        self.process.stdin.flush()
        response = self.read(timeout)
        elapsed = perf_counter() - start
        if response["status"] != "ok" or response["requested_depth"] != depth:
            raise RuntimeError(f"Native request failed: {response}")
        visible = (
            bytes.fromhex(response.pop("visible_hex")).decode(errors="replace").strip()
        )
        matched = answer_pattern.fullmatch(visible)
        return {
            **response,
            "prediction": matched[1].upper() if matched else None,
            "visible_status": "parsed"
            if matched
            else "malformed"
            if visible
            else "empty",
            "wall_seconds": elapsed,
            "cap": cap,
        }


@contextmanager
def open_native(
    binary: Path, model: Path, log: Path, *, context: int = CONTEXT
) -> Iterator[tuple[Native, dict]]:
    log.parent.mkdir(parents=True, exist_ok=True)
    _, baseline = swap_mib()
    stop = threading.Event()
    with (
        log.open("w") as stream,
        subprocess.Popen(
            [
                str(binary.resolve()),
                str(model.resolve()),
                "3",
                "3",
                str(context),
                "--answers",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stream,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        selector.register(process.stdout, selectors.EVENT_READ)

        def monitor() -> None:
            while not stop.wait(1):
                if process.poll() is not None:
                    return
                pressure, swap = swap_mib()
                growth = swap - baseline
                if growth > 4096 or (pressure >= 4 and growth > 1536):
                    print(
                        f"LoopLab memory guard stopped the runtime at pressure "
                        f"{pressure} after swap grew by {growth:.0f} MiB.",
                        file=stream,
                        flush=True,
                    )
                    process.kill()
                    return

        guard = threading.Thread(target=monitor, daemon=True)
        guard.start()
        try:
            native = Native(process, selector, log)
            ready = native.read()
            if ready["status"] != "ready" or ready["loaded_layer_slots"] != 48:
                raise ValueError("Expected a single load with a three-pass capacity")
            yield native, ready
            process.stdin.close()
            if process.wait(timeout=15):
                raise RuntimeError(f"Native process ended unsuccessfully. See {log}")
        finally:
            stop.set()
            if process.poll() is None:
                process.kill()
            guard.join(timeout=2)


def confirm_policy(args: argparse.Namespace, report: dict) -> None:
    from dataclasses import asdict

    from looplab.learned_depth import Action, choose, recorded_outcomes, shorten

    frozen = read_report(args.confirm_policy)
    policy_digest = hashlib.sha256(args.confirm_policy.read_bytes()).hexdigest()
    cases = report["settings"]["cases"]
    observations = recorded_outcomes(report, live=True)
    if len(observations) != len(cases) or any(
        len(rows) != 15 for rows in observations.values()
    ):
        raise ValueError(
            "Complete the paired benchmark before confirming live requests"
        )
    # One witness per stratum, selected by ID independently of outcomes.
    witnesses = [
        min((c for c in cases if c["hops"] == h), key=lambda c: c["id"])
        for h in range(1, 7)
    ]
    confirmation = report.setdefault(
        "confirmation", {"frozen_sha256": policy_digest, "sessions": [], "answers": []}
    )
    if confirmation["frozen_sha256"] != policy_digest:
        raise ValueError("Confirmation belongs to a different frozen controller")
    completed = {row["id"] for row in confirmation["answers"]}
    pending = [case for case in witnesses if case["id"] not in completed]
    # Select the budget diagnostic after the paired run, separately from the witnesses.
    diagnostic = None
    if "budget_diagnostic" not in confirmation:
        diagnostic = next(
            (
                case
                for case in sorted(cases, key=lambda c: c["id"])
                if observations[case["id"]][Action(1, MAX_BUDGET)].correct
                and not observations[case["id"]][Action(1, 192)].correct
            ),
            None,
        )
    if not pending and diagnostic is None:
        return
    with open_native(
        args.binary,
        args.model,
        args.logs / f"confirm-{len(confirmation['sessions']) + 1}.log",
    ) as (native, ready):
        confirmation["sessions"].append(ready)
        save_report(args.output, report)
        for case in pending:
            started = perf_counter()
            action = choose(case, frozen["model"])
            routing_seconds = perf_counter() - started
            row = native.request(prompt_for(case), *action)
            observed = shorten(
                prompt=row["prompt_tokens"],
                generated=row["generated_tokens"],
                correct=row["prediction"] == case["target"],
                completed=row["eos"],
                cap=action.cap,
            )
            expected = observations[case["id"]][action]
            confirmation["answers"].append(
                {
                    "id": case["id"],
                    "routing_seconds": routing_seconds,
                    **row,
                    "observed": asdict(observed),
                    "replay": asdict(expected),
                    "matches_replay": observed == expected,
                }
            )
            save_report(args.output, report)
            print(
                f"{case['id']} selected {action.depth}/{action.cap} correct={observed.correct} matches_replay={observed == expected}",
                flush=True,
            )
        if diagnostic is not None:
            rows = [
                native.request(prompt_for(diagnostic), 1, cap)
                for cap in (192, MAX_BUDGET)
            ]
            confirmation["budget_diagnostic"] = {
                "id": diagnostic["id"],
                "target": diagnostic["target"],
                "answers": rows,
            }
            save_report(args.output, report)
            print(
                f"Budget diagnostic {diagnostic['id']}: {[(r['cap'], r['generated_tokens'], r['prediction']) for r in rows]}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--historical", type=Path, default=Path("results"))
    parser.add_argument("--per-hop", type=int, choices=range(1, 21), default=5)
    parser.add_argument("--confirm-policy", type=Path)
    args = parser.parse_args()
    with args.model.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError("Expected the pinned IQ4_NL research checkpoint")
    cases = fresh_cases(args.historical, args.per_hop)
    settings = {
        "model_sha256": digest,
        "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        "seed": SEED,
        "max_budget": MAX_BUDGET,
        "context": CONTEXT,
        "cpu_expert_layers": 3,
        "template": TEMPLATE,
        "instruction": INSTRUCTION,
        "per_hop": args.per_hop,
        "cases": cases,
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
        raise ValueError("Existing settings differ. Choose a new output file")
    if args.confirm_policy:
        confirm_policy(args, report)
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
    with open_native(
        args.binary,
        args.model,
        args.logs / f"collector-{len(report['sessions']) + 1}.log",
    ) as (native, ready):
        report["sessions"].append(ready)
        save_report(args.output, report)
        for i, (case, depth) in enumerate(pending, 1):
            row = native.request(prompt_for(case), depth, MAX_BUDGET)
            report["answers"].append({"id": case["id"], **row})
            save_report(args.output, report)
            print(
                f"{i}/{len(pending)} {case['id']} depth={depth} tokens={row['generated_tokens']} answer={row['prediction']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
