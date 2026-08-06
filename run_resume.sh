#!/usr/bin/env bash
# Finish the overnight batch: Hopper + Walker2d clip-range sweep.
set -e
TIMESTEPS="${1:-1000000}"
PARALLEL="${2:-9}"
PYTHON="${PYTHON:-python3}"
export MUJOCO_GL="${MUJOCO_GL:-glfw}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG_DIR="runs"
for env in Hopper-v5 Walker2d-v5; do
  for eps in 0.1 0.2 0.3; do
    for seed in 1 2 3; do
      echo ">>> ${env} | clip | seed ${seed} | eps${eps}"
      "${PYTHON}" ppo_continuous.py --env-id "${env}" --mode clip --seed "${seed}" \
        --total-timesteps "${TIMESTEPS}" --clip-coef "${eps}" --tag "eps${eps}" \
        --log-dir "${LOG_DIR}" >> runs.progress 2>&1 &
      while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do sleep 5; done
    done
  done
done
wait
echo "=== resume batch complete ==="
