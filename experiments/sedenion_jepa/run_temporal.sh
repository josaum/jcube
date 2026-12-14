#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace:/workspace/jcube${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for seed in 0 1 2; do
    python -u experiments/sedenion_jepa/temporal_train.py --seed "$seed" \
        > "/workspace/scratch/sed14/temporal-$seed.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
    tail -n 30 /workspace/scratch/sed14/temporal-*.log
    exit 1
fi
