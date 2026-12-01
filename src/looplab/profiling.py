"""Synchronized forward-pass latency and device allocator measurements."""

import statistics
import time

import numpy as np
import torch

from .model import TransformerClassifier, estimated_forward_flops


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def profile_forward(
    model: TransformerClassifier,
    tokens: torch.Tensor,
    depth: int,
    warmup: int,
    repeats: int,
) -> dict[str, int | float | None]:
    device = tokens.device
    loops = depth if model.shared else None
    for _ in range(warmup):
        model(tokens, loops=loops)
    synchronize(device)
    baseline = None
    if device.type == "cuda":
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    samples = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        model(tokens, loops=loops)
        synchronize(device)
        samples.append((time.perf_counter_ns() - started) / 1_000_000)

    median_ms = statistics.median(samples)
    peak = torch.cuda.max_memory_allocated(device) if baseline is not None else None
    batch_size, length, _ = tokens.shape
    return {
        "sequence_length": length,
        "batch_size": batch_size,
        "repeats": repeats,
        "median_ms": median_ms,
        "p95_ms": float(np.quantile(samples, 0.95)),
        "examples_per_second": 1000 * batch_size / median_ms,
        "forward_flops_per_example_estimate": estimated_forward_flops(
            model.config, depth, seq_len=length
        ),
        "cuda_peak_allocated_bytes": peak,
        "cuda_forward_extra_peak_bytes": peak - baseline
        if peak is not None and baseline is not None
        else None,
        "mps_live_tensor_bytes_after": torch.mps.current_allocated_memory()
        if device.type == "mps"
        else None,
        "mps_driver_bytes_after": torch.mps.driver_allocated_memory()
        if device.type == "mps"
        else None,
    }
