#!/bin/bash
# Run in the prepared Python environment on an Apple Silicon Mac.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 NO_COLOR=1 TOKENIZERS_PARALLELISM=false
mkdir -p results adapter
python prepare.py
python - <<'PY'
import hashlib
from pathlib import Path
from transformers import AutoTokenizer
from prepare import WEIGHT_SHA256, canonical, messages
with Path(".models/qwen/model.safetensors").open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == WEIGHT_SHA256
tok = AutoTokenizer.from_pretrained(".models/qwen", local_files_only=True)
lengths = [len(tok.apply_chat_template(messages(r), return_dict=False)) for r in canonical("train")]
assert max(lengths) <= 4096
print(f"Training sequences: {len(lengths)}, longest: {max(lengths)} tokens")
PY
./profile_train.sh
cp runs/adapter/{adapter_config.json,adapters.safetensors} adapter/
python evaluate.py controls
python evaluate.py model --model .models/qwen --label base
python evaluate.py model --model .models/qwen --adapter adapter --label tuned
python bounded_check.py controls
python bounded_check.py results/evaluation-base.json
python bounded_check.py results/evaluation-tuned.json
python phase_check.py controls
python phase_check.py results/evaluation-base.json
python phase_check.py results/evaluation-tuned.json
python benchmark.py --adapter adapter
python working_set.py --model .models/qwen --adapter adapter
