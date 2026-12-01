"""Runtime selection for laptops and optional notebook accelerators."""

import torch


def select_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError(f"Unknown device {requested!r}")
    if requested == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment")
    return torch.device(requested)
