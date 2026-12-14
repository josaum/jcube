#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/workspace:/workspace/jcube:/workspace/jcube/experiments/sedenion_mixed${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash experiments/sedenion_mixed/evaluate.sh
python -u experiments/sedenion_mixed/language.py
python -u experiments/sedenion_mixed/generate.py
python -u experiments/sedenion_mixed/results.py
bash experiments/sedenion_mixed/mlp_run.sh
python -u experiments/sedenion_mixed/plot.py
python -u experiments/sedenion_mixed/witness.py
python -u experiments/sedenion_mixed/arrow_demo.py
python -u experiments/sedenion_mixed/arrow_train_check.py
python -u experiments/sedenion_mixed/audit.py
