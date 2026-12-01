#!/usr/bin/env bash
# Run from a Colab or Kaggle notebook with %cd pointed at a LoopLab checkout.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

module=looplab
default_config=configs/pilot.toml
default_output=runs/notebook.json
if [[ "${1:-}" == "--phase2" ]]; then
  shift
  module=looplab.phase2
  default_config=configs/phase2.toml
  default_output=runs/phase2-notebook
fi

python -m pip install -e .
python -m "$module" \
  --config "${1:-$default_config}" \
  --output "${2:-$default_output}" \
  --device "${LOOPLAB_DEVICE:-auto}"
