"""Command line entry point for the Phase 1 runner."""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from .device import select_device
from .experiment import ExperimentConfig, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Experiment TOML")
    parser.add_argument(
        "--output", type=Path, required=True, help="Measured JSON results path"
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "mps", "cuda"), default="auto"
    )
    parser.add_argument(
        "--threads", type=int, default=2, help="Number of PyTorch CPU threads"
    )
    parser.add_argument(
        "--checkpoints", type=Path, help="Optional directory for trained weights"
    )
    parser.add_argument(
        "--validation-only", action="store_true", help="Do not generate test cases"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        device = select_device(args.device)
        config = ExperimentConfig.load(args.config)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(args.threads)
    result = run_experiment(
        config,
        device,
        checkpoints=args.checkpoints,
        validation_only=args.validation_only,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp_dir:
        temp_path = Path(temp_dir) / args.output.name
        temp_path.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temp_path.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
