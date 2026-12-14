#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace:/workspace/jcube:/workspace/jcube/experiments/sedenion_mixed${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p /workspace/scratch/sed15/mlp-logs
pids=()
for worker in 0 1 2 3; do
  python -u experiments/sedenion_mixed/mlp_extra.py --worker "$worker" --total 4 > "/workspace/scratch/sed15/mlp-logs/worker-${worker}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done
python -u experiments/sedenion_mixed/mlp_extra.py --select
python -u experiments/sedenion_mixed/mlp_evaluate.py
python -u experiments/sedenion_mixed/mlp_audit.py
