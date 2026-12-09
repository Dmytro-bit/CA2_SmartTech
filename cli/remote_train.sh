#!/usr/bin/env bash
set -euo pipefail
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
if ! command -v uv >/dev/null; then
    python3 -m venv .bootstrap
    .bootstrap/bin/python -m pip install uv
    export PATH="$PWD/.bootstrap/bin:$PATH"
fi
uv sync --locked --python 3.13
tf_version=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("tensorflow"))')
uv pip install --python .venv/bin/python "tensorflow[and-cuda]==$tf_version"
.venv/bin/python - <<'PY'
import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    raise SystemExit("TensorFlow cannot see a GPU. Check the Vast.ai image and NVIDIA driver.")
print("Training GPU:", gpus, flush=True)
PY
.venv/bin/python src/main.py

