#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace:/workspace/jcube:/workspace/jcube/experiments/sedenion_mixed${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u experiments/sedenion_mixed/data.py
workers="${WORKERS:-4}"
pids=()
for ((worker=0; worker<workers; worker++)); do
    python -u experiments/sedenion_mixed/train.py --worker "$worker" --total "$workers" \
        > "/workspace/scratch/sed15/train-$worker.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then
    tail -n 30 /workspace/scratch/sed15/train-*.log
    exit 1
fi
python -u experiments/sedenion_mixed/train.py --select
