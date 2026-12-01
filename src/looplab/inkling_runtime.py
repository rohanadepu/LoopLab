"""Launch a single local Inkling process with verified context and pass count."""

import contextlib
import json
import platform
import re
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

MODEL_SHA256 = "e9f70a167e54794bebce2d456b2118730b74fa7c35e23cb1abd4378f66b17bb2"
LOOP_KEY = "inkling2_loop.loop.count"


def read_report(path: Path) -> dict:
    return json.loads(path.read_text())


def save_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def api(url: str, path: str, payload: dict | None = None, timeout: float = 5) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    request = Request(
        url + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urlopen(request, timeout=timeout) as result:
        return json.load(result)


def swap_mib() -> tuple[int, float]:
    if platform.system() != "Darwin":
        return 0, 0.0
    lines = subprocess.check_output(
        ["sysctl", "-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"],
        text=True,
    ).splitlines()
    used = re.search(r"used = ([\d.]+)M", lines[1])
    if used is None:
        raise RuntimeError("Unexpected macOS swap reporting format")
    return int(lines[0]), float(used[1])


@dataclass(frozen=True)
class Runtime:
    url: str
    passes: int
    context: int
    startup_seconds: float
    swap_start_mib: float
    swap_samples_mib: list[float]

    def generate(
        self,
        prompt: str,
        *,
        effort: str,
        limit: int | None,
        seed: int,
        logprobs: bool = False,
    ) -> dict:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": effort,
            "reasoning_format": "deepseek",
            "chat_template_kwargs": {"enable_thinking": True},
        }
        # The small reserve covers template and end-token accounting differences.
        prompt_text = api(self.url, "/apply-template", payload)["prompt"]
        tokens = api(
            self.url, "/tokenize", {"content": prompt_text, "add_special": True}
        )["tokens"]
        available = self.context - len(tokens) - 16
        cap = available if limit is None else min(available, limit)
        if cap <= 0:
            raise ValueError("Prompt exceeds the available context")
        started = time.perf_counter()
        response = api(
            self.url,
            "/v1/chat/completions",
            {
                **payload,
                "temperature": 0,
                "max_tokens": cap,
                "cache_prompt": False,
                "seed": seed,
                **({"logprobs": True, "top_logprobs": 1} if logprobs else {}),
            },
            timeout=420,
        )
        elapsed = time.perf_counter() - started
        choice = response["choices"][0]
        return {
            "visible_answer": choice["message"].get("content") or "",
            "finish_reason": choice["finish_reason"],
            "timings": response.get("timings", {}),
            "prompt_tokens": response["usage"]["prompt_tokens"],
            "completion_tokens": response["usage"]["completion_tokens"],
            "max_tokens": cap,
            "seconds": elapsed,
            "logprobs": (choice.get("logprobs") or {}).get("content") or [],
        }


@contextlib.contextmanager
def serve(
    server: Path,
    model: Path,
    passes: int,
    context: int,
    log: Path,
    *,
    parallel: int = 1,
    cpu_moe_layers: int = 0,
) -> Iterator[Runtime]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [
        str(server.resolve()),
        "-m",
        str(model.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        str(context * parallel),
        "--parallel",
        str(parallel),
        "--batch-size",
        "128",
        "--ubatch-size",
        "64",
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
        "--gpu-layers",
        "all",
        *(["--n-cpu-moe", str(cpu_moe_layers)] if cpu_moe_layers else []),
        "--log-verbosity",
        "4",
        "--reasoning",
        "auto",
        "--override-kv",
        f"{LOOP_KEY}=int:{passes}",
    ]
    stop = threading.Event()
    stopped_for_memory = threading.Event()
    _, baseline = swap_mib()
    swap_samples = [baseline]
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with (
        log.open("w") as stream,
        subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT) as process,
    ):

        def monitor() -> None:
            while not stop.wait(1):
                if process.poll() is not None:
                    return
                pressure, current = swap_mib()
                swap_samples.append(current)
                growth = current - baseline
                if growth > 4096 or (pressure >= 4 and growth > 1536):
                    stopped_for_memory.set()
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    return

        watch = threading.Thread(target=monitor, daemon=True)
        watch.start()
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("llama-server stopped during startup")
                try:
                    if api(url, "/health", timeout=1)["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise TimeoutError("llama-server startup timed out")
            logs = log.read_text(errors="replace")
            layer_match = re.search(r"\bn_layer\s*=\s*(\d+)", logs)
            slots_match = re.search(r"n_slots = (\d+), n_ctx_slot = (\d+)", logs)
            if not layer_match or int(layer_match[1]) != 12 + 12 * passes:
                raise RuntimeError("Could not verify the requested Inkling pass count")
            if not slots_match or tuple(map(int, slots_match.groups())) != (
                parallel,
                context,
            ):
                raise RuntimeError("Could not verify the requested context per slot")
            yield Runtime(
                url,
                passes,
                context,
                time.perf_counter() - started,
                baseline,
                swap_samples,
            )
        except (RuntimeError, OSError) as error:
            reason = (
                f"Memory guard stopped the process after {max(swap_samples) - baseline:.0f} MiB additional swap"
                if stopped_for_memory.is_set()
                else str(error)
            )
            raise RuntimeError(f"{reason}. See {log}") from error
        finally:
            stop.set()
            watch.join(timeout=3)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
