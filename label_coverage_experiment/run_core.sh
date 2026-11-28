#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${LABEL_COVERAGE_PYTHON:-python}"
"$PYTHON_BIN" -c 'import sys; from pathlib import Path; assert Path(sys.prefix).name == "label-coverage", "Activate the independent label-coverage conda environment"; import torch; assert torch.cuda.is_available(), "CUDA is required"; print(sys.executable, torch.cuda.get_device_name(0), flush=True)'
mkdir -p results
exec 9>results/core.lock
flock -n 9 || { echo 'A core grid is already running.' >&2; exit 1; }
"$PYTHON_BIN" -m flsim check-inputs
"$PYTHON_BIN" -m flsim sweep --preset core --skip-completed --restart-incomplete "$@"
