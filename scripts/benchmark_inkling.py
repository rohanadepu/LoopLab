"""Benchmark the optional Inkling research GGUF with a local llama.cpp server."""

import argparse
import hashlib
import json
import platform
import random
import re
import socket
import statistics
import subprocess
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import torch

from looplab.experiment import ExperimentConfig
from looplab.graph import GraphExample, GraphTask, generate_examples, solve_tokens
from looplab.model import ModelConfig, TransformerClassifier

MODEL_ID = "ggml-org/TML-d24-varloop-research-GGUF"
MODEL_REVISION = "7af7f5e17b57395455bd8a37d8cfefa98824ca6e"
MODEL_SHA256 = "e9f70a167e54794bebce2d456b2118730b74fa7c35e23cb1abd4378f66b17bb2"
NODE_LETTERS = "ABCDEFGHIJKL"
INSTRUCTION = (
    "Follow the directed edges for exactly the given number of hops. "
    "In your final answer, reply with just the final node letter."
)
FINAL_LETTER = re.compile(r"(?:Final(?: answer)?:\s*)?([A-L])[.!]?", re.IGNORECASE)
CONTEXT_PER_SLOT = 512
CONTROLS = (
    ("Reply with just the capital letter H.", "H"),
    ("Which letter follows C in the list D, C, F, B? Reply with just the letter.", "F"),
    (f"{INSTRUCTION}\nEdges: A->B, B->C, C->A\nStart: A\nHops: 1", "B"),
)


def api(
    base: str, path: str, payload: dict | None = None, *, timeout: float = 3
) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        base + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def make_cases(
    config: ExperimentConfig, per_hop: int, seed: int, *, validation: bool
) -> list[tuple[str, GraphExample]]:
    task = GraphTask(config.n_nodes)
    hops = config.train_hops + config.ood_hops
    split = "validation" if validation else "test"
    previously_measured = []
    if not validation:
        test = generate_examples(
            task, "test", config.train_hops, config.eval_per_hop, config.seed + 2
        )
        ood = generate_examples(
            task,
            "test",
            config.ood_hops,
            config.eval_per_hop,
            config.seed + 3,
            exclude=test,
        )
        previously_measured = test + ood
    corpus = generate_examples(
        task, split, hops, per_hop, seed, exclude=previously_measured
    )
    cases = []
    for hop in hops:
        selected = [case for case in corpus if case.hops == hop]
        for i, case in enumerate(selected, 1):
            if solve_tokens(task, case.tokens) != case.target:
                raise RuntimeError("Serialized case disagrees with the symbolic solver")
            cases.append((f"{split}-h{hop}-{i:02d}", case))
    random.Random(seed + 1).shuffle(cases)
    return cases


def swap_mib() -> tuple[int, float]:
    if platform.system() != "Darwin":
        return 0, 0.0
    values = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"],
        text=True,
    ).splitlines()
    match = re.search(r"used = ([\d.]+)M", values[1])
    if match is None:
        raise RuntimeError("Unexpected macOS swap usage format")
    return int(values[0]), float(match.group(1))


def graph_prompt(case: GraphExample) -> str:
    letters = NODE_LETTERS
    edges = ", ".join(
        f"{letters[src]}->{letters[dst]}" for src, dst in case.tokens[: len(letters)]
    )
    return f"{INSTRUCTION}\nEdges: {edges}\nStart: {letters[case.start]}\nHops: {case.hops}"


def score_response(choice: dict, target: str) -> dict:
    message = choice["message"]
    text = (message.get("content") or "").strip()
    match = FINAL_LETTER.fullmatch(text)
    prediction = match[1].upper() if match else None
    finish_reason = choice.get("finish_reason")
    truncated = finish_reason == "length"
    return {
        "content": text,
        "prediction": prediction,
        "answer_status": "valid" if prediction else "malformed" if text else "empty",
        "finish_reason": finish_reason,
        "truncated": truncated,
        "correct": finish_reason == "stop" and prediction == target,
        "reasoning_chars": len(message.get("reasoning_content") or ""),
    }


def predict(base: str, prompt: str, target: str, args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    reply = api(
        base,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
            "reasoning_format": "deepseek",
            "chat_template_kwargs": {
                "enable_thinking": args.reasoning_effort != "none"
            },
            "cache_prompt": False,
            "seed": args.case_seed,
        },
        timeout=180,
    )
    elapsed = time.perf_counter() - started
    return {
        **score_response(reply["choices"][0], target),
        "wall_seconds": elapsed,
        "server_timings": reply.get("timings") or {},
        "tokens": reply["usage"],
    }


def run_passes(
    args: argparse.Namespace,
    passes: int,
    cases: list[tuple[str, GraphExample]],
) -> dict:
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        port = port_probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(args.server.resolve()),
        "-m",
        str(args.model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(CONTEXT_PER_SLOT * args.parallel),
        "--batch-size",
        "256",
        "--ubatch-size",
        "128",
        "--parallel",
        str(args.parallel),
        "--no-mmproj",
        "--no-warmup",
        "--no-webui",
        "--cache-ram",
        "0",
        "--ctx-checkpoints",
        "0",
        "--no-context-shift",
        "--fit",
        "off",
        "--log-verbosity",
        "4",
        "--gpu-layers",
        args.gpu_layers,
        "--reasoning",
        "auto",
        "--override-kv",
        f"inkling2_loop.loop.count=int:{passes}",
    ]
    _, baseline_swap = swap_mib()
    with tempfile.TemporaryDirectory(prefix="looplab-inkling-") as directory:
        logfile = Path(directory) / "llama.log"
        with (
            logfile.open("w") as log,
            subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as server,
        ):
            stop = threading.Event()
            samples: list[tuple[float, float]] = []
            failure: list[str] = []

            def monitor() -> None:
                while not stop.wait(0.5):
                    if server.poll() is not None:
                        return
                    try:
                        resident = subprocess.check_output(
                            ["ps", "-p", str(server.pid), "-o", "rss="], text=True
                        ).strip()
                        pressure, current_swap = swap_mib()
                        if resident:
                            samples.append((int(resident) / 1024, current_swap))
                        growth = current_swap - baseline_swap
                        if growth > 4096 or (pressure >= 4 and growth > 1536):
                            failure.append(
                                f"Memory pressure stopped the run after {growth:.0f} MiB of swap growth"
                            )
                            server.terminate()
                            return
                    except subprocess.CalledProcessError:
                        if server.poll() is None:
                            raise

            watcher = threading.Thread(target=monitor, daemon=True)
            watcher.start()
            try:
                started = time.perf_counter()
                deadline = started + 180
                while time.perf_counter() < deadline:
                    if server.poll() is not None:
                        raise RuntimeError(
                            f"llama-server exited with status {server.returncode}"
                        )
                    try:
                        if api(url, "/health")["status"] == "ok":
                            break
                    except URLError:
                        time.sleep(0.25)
                else:
                    raise TimeoutError("llama-server startup timed out")
                startup = time.perf_counter() - started

                log_text = logfile.read_text(errors="replace")
                layers = re.search(r"\bn_layer\s*= (\d+)", log_text)
                expected_layers = 12 + 12 * passes
                if not layers or int(layers[1]) != expected_layers:
                    evidence = "\n".join(
                        line
                        for line in log_text.splitlines()
                        if "loop.count" in line
                        or "n_layer " in line
                        or "offloaded" in line
                    )
                    raise RuntimeError(
                        f"Could not verify {expected_layers} effective layers for {passes} passes.\n"
                        f"{evidence}"
                    )
                offloaded = re.findall(r"offloaded (\d+/\d+) layers", log_text)
                slots = re.search(r"n_slots = (\d+), n_ctx_slot = (\d+)", log_text)
                if not slots or (int(slots[1]), int(slots[2])) != (
                    args.parallel,
                    CONTEXT_PER_SLOT,
                ):
                    raise RuntimeError(
                        "llama-server slot count or context differs from the requested settings"
                    )
                print(
                    f"{passes} passes verified ({expected_layers} layers)", flush=True
                )

                def run_case(item: tuple[str, GraphExample]) -> dict:
                    case_id, case = item
                    response = predict(
                        url, graph_prompt(case), NODE_LETTERS[case.target], args
                    )
                    return {"case": case_id, "hops": case.hops, **response}

                controls = []
                rows = []
                with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                    controls = list(
                        pool.map(
                            predict,
                            repeat(url),
                            (prompt for prompt, _ in CONTROLS),
                            (target for _, target in CONTROLS),
                            repeat(args),
                        )
                    )
                    if args.validation:
                        print(
                            f"Sanity controls: {sum(row['correct'] for row in controls)}/{len(controls)} correct",
                            flush=True,
                        )
                    benchmark_start = time.perf_counter()
                    for i, row in enumerate(pool.map(run_case, cases), 1):
                        rows.append(row)
                        if i % 15 == 0 or i == len(cases):
                            print(
                                f"{passes} passes: {i}/{len(cases)} cases", flush=True
                            )
                    benchmark_seconds = time.perf_counter() - benchmark_start
            except (RuntimeError, TimeoutError, URLError) as error:
                detail = failure[0] if failure else str(error)
                tail = "\n".join(logfile.read_text(errors="replace").splitlines()[-16:])
                raise RuntimeError(f"{detail}\n{tail}") from error
            finally:
                stop.set()
                watcher.join(timeout=3)
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        server.kill()
            return {
                "passes": passes,
                "verified_layer_applications": expected_layers,
                "gpu_offloaded_layers": offloaded[-1] if offloaded else None,
                "startup_seconds": startup,
                "peak_sampled_rss_mib": max((rss for rss, _ in samples), default=None),
                "swap_start_mib": baseline_swap,
                "swap_peak_mib": max([baseline_swap, *(swap for _, swap in samples)]),
                "median_answer_seconds": statistics.median(
                    row["wall_seconds"] for row in rows
                ),
                "benchmark_seconds": benchmark_seconds,
                "median_generated_tokens": statistics.median(
                    row["tokens"]["completion_tokens"] for row in rows
                ),
                "answer_status_counts": dict(
                    Counter(row["answer_status"] for row in rows)
                ),
                "truncated": sum(row["truncated"] for row in rows),
                "correct": sum(row["correct"] for row in rows),
                "count": len(rows),
                "controls": [
                    {"prompt": prompt, "target": target, **row}
                    for (prompt, target), row in zip(CONTROLS, controls, strict=True)
                ],
                "answers": rows,
            }


def looplab_scores(
    checkpoint: Path,
    cases: list[tuple[str, GraphExample]],
    loop_depths: tuple[int, ...],
) -> list[dict]:
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = TransformerClassifier(
        ModelConfig(**saved["model_config"]),
        depth=saved["depth"],
        shared=saved["shared"],
    ).eval()
    model.load_state_dict(saved["weights"])
    tokens = torch.tensor([case.tokens for _, case in cases])
    rows = []
    with torch.inference_mode():
        for depth in loop_depths:
            logits = model(tokens, loops=depth).logits
            labels = logits.argmax(-1).tolist()
            rows.append(
                {
                    "passes": depth,
                    "correct": sum(
                        label == case.target
                        for label, (_, case) in zip(labels, cases, strict=True)
                    ),
                    "count": len(cases),
                    "predictions": dict(
                        zip(
                            (case_id for case_id, _ in cases),
                            (NODE_LETTERS[label] for label in labels),
                            strict=True,
                        )
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server", type=Path, required=True, help="Path to llama-server"
    )
    parser.add_argument(
        "--model", type=Path, required=True, help="Path to the ggml-org IQ4_NL GGUF"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/pilot.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-layers", default="auto")
    parser.add_argument(
        "--passes", type=int, choices=range(1, 7), nargs="+", default=[1, 2, 3, 4]
    )
    parser.add_argument("--per-hop", type=int, default=30)
    parser.add_argument("--case-seed", type=int, default=20261123)
    parser.add_argument(
        "--parallel", type=int, default=1, help="Concurrent server slots"
    )
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium"),
        default="low",
    )
    parser.add_argument(
        "--validation",
        action="store_true",
        help="Use fresh validation graphs at three passes",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed arms from the output file",
    )
    parser.add_argument(
        "--looplab-checkpoint", type=Path, help="Optional Phase 1 looped.pt"
    )
    args = parser.parse_args()
    config = ExperimentConfig.load(args.config)
    if (
        config.n_nodes != len(NODE_LETTERS)
        or not 1 <= args.per_hop <= config.eval_per_hop
    ):
        parser.error(
            "Use a 12-node config and a positive per-hop count within the test-set size"
        )
    if len(set(args.passes)) != len(args.passes):
        parser.error("Loop pass counts must be distinct")
    if args.validation and args.passes != [3]:
        parser.error("Validation uses three passes. Add --passes 3")
    if args.case_seed < 0 or not 1 <= args.parallel or not 8 <= args.max_tokens <= 384:
        parser.error(
            "Use a nonnegative case seed, positive slot count, and 8–384 output tokens"
        )
    with args.model.open("rb") as weights:
        sha = hashlib.file_digest(weights, "sha256").hexdigest()
    if sha != MODEL_SHA256:
        parser.error(
            f"The GGUF SHA-256 does not match the pinned research model: {sha}"
        )
    version = subprocess.check_output(
        [str(args.server.resolve()), "--version"], stderr=subprocess.STDOUT, text=True
    ).strip()
    cases = make_cases(config, args.per_hop, args.case_seed, validation=args.validation)
    record = {
        "schema_version": 2,
        "provenance": "measured",
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization": "IQ4_NL",
        "gguf_sha256": sha,
        "llama_cpp": version,
        "platform": platform.platform(),
        "benchmark": "directed_cycle_traversal",
        "data_seed": args.case_seed,
        "split": "validation" if args.validation else "test",
        "phase1_data_seed": config.seed,
        "per_hop": args.per_hop,
        "requested_passes": args.passes,
        "context_per_slot": CONTEXT_PER_SLOT,
        "parallel": args.parallel,
        "requested_gpu_layers": args.gpu_layers,
        "reasoning_effort": args.reasoning_effort,
        "reasoning_format": "deepseek",
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "prompt_cache": False,
        "prompt_instruction": INSTRUCTION,
        "answer_grammar": None,
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": [
            {
                "id": case_id,
                "hops": case.hops,
                "edges": [
                    [NODE_LETTERS[src], NODE_LETTERS[dst]]
                    for src, dst in case.tokens[: config.n_nodes]
                ],
                "start": NODE_LETTERS[case.start],
                "target": NODE_LETTERS[case.target],
            }
            for case_id, case in cases
        ],
        "looplab_cpu": looplab_scores(
            args.looplab_checkpoint, cases, config.loop_depths
        )
        if args.looplab_checkpoint
        else None,
        "inkling": [],
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text())
        completed = previous.pop("inkling")
        if previous != {
            key: value for key, value in record.items() if key != "inkling"
        }:
            parser.error("Existing results do not match the requested run")
        record["inkling"] = completed
    for passes in args.passes:
        if any(row["passes"] == passes for row in record["inkling"]):
            continue
        result = run_passes(args, passes, cases)
        record["inkling"].append(result)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as directory:
            path = Path(directory) / args.output.name
            path.write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            path.replace(args.output)
        print(
            f"{passes} passes: {result['correct']}/{result['count']} correct"
            f", {result['truncated']} truncated, {result['median_answer_seconds']:.2f} s median latency"
            f", {result['benchmark_seconds']:.1f} s elapsed",
            flush=True,
        )


if __name__ == "__main__":
    main()
