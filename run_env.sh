#!/usr/bin/env bash
# run_env.sh
# Runs one environment across the full mode x seed grid (3 modes x 3 seeds = 9 runs).
# Use this to claim a single env without re-running the whole shared grid.
#
# Usage:
#   bash run_env.sh InvertedDoublePendulum-v5              # 1M steps each
#   bash run_env.sh InvertedDoublePendulum-v5 200000       # quick smoke test
#   bash run_env.sh InvertedDoublePendulum-v5 1000000 4    # 4 runs at a time

set -e

ENV_ID="${1:?usage: bash run_env.sh <env-id> [timesteps] [parallel]}"
TIMESTEPS="${2:-1000000}"
PARALLEL="${3:-1}"

# Override if your interpreter is named something else: PYTHON=python ./run_env.sh ...
PYTHON="${PYTHON:-python3}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"

if [ -d /workspace ]; then
  LOG_DIR="/workspace/runs"
else
  LOG_DIR="runs"
fi

MODES=("clip" "noclip" "kl")
SEEDS=(1 2 3)

echo "=== ${ENV_ID} ==="
echo "timesteps: ${TIMESTEPS}   parallel: ${PARALLEL}   log dir: ${LOG_DIR}"
echo "runs: $(( ${#MODES[@]} * ${#SEEDS[@]} ))"
echo "=================="

for mode in "${MODES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    echo ">>> ${ENV_ID} | ${mode} | seed ${seed}"
    "${PYTHON}" ppo_continuous.py \
      --env-id "${ENV_ID}" \
      --mode "${mode}" \
      --seed "${seed}" \
      --total-timesteps "${TIMESTEPS}" \
      --log-dir "${LOG_DIR}" &

    # Throttle to PARALLEL concurrent runs.
    # Polling rather than `wait -n` -- macOS ships bash 3.2, which lacks it.
    while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do
      sleep 5
    done
  done
done

wait
echo "=== ${ENV_ID} complete ==="
