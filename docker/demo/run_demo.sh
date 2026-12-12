#!/bin/bash
# Headless SoftSlidingGym RopeFollow demo: random + scripted rollouts, prints "[demo] RESULT: PASS|FAIL".
set -o pipefail
cd /workspace/softslidinggym
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/[demo] GPU: /' || echo "[demo] WARNING: no nvidia-smi (run with --gpus all)"
python3 -c "import pyflex; print('[demo] pyflex imported from', pyflex.__file__)" || { echo "[demo] RESULT: FAIL"; exit 1; }
exec timeout "${DEMO_TIMEOUT:-1200}" python3 docker/demo/rope_follow_demo.py \
  --episodes "${DEMO_EPISODES:-4}" --seed "${DEMO_SEED:-0}" --img_size "${DEMO_IMG:-256}" --out "${DEMO_OUT:-/out}" "$@"
