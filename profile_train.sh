#!/bin/bash
# Record MLX-LM's native output and the macOS kernel's training-process footprint.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs results
clang -Wall -Wextra -O2 footprint.c -o runs/footprint
mlx_lm.lora --config train.yaml > runs/training.raw.log 2>&1 &
trainer=$!
runs/footprint "$trainer" > results/training-footprint.csv &
monitor=$!
if wait "$trainer"; then
    exit_status=0
else
    exit_status=$?
fi
wait "$monitor"
python - <<'PY'
from pathlib import Path
import re
raw = Path("runs/training.raw.log").read_text()
log = re.sub(r"\x1b\[[0-9;]*m", "", raw)
Path("results/training.log").write_text(log)
print(log, end="")
PY
exit "$exit_status"
