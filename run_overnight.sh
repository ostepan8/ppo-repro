#!/usr/bin/env bash
# run_overnight.sh
# Two batches in one go:
#
#   A. Base grid (clip/noclip/kl x 3 seeds) for the envs still outstanding.
#   B. Clip-range sweep, eps in {0.1, 0.2, 0.3}, reproducing the comparison in
#      Table 1 of Schulman et al. Envs that already have an eps=0.2 clip run
#      from batch A only need 0.1 and 0.3; the heavier envs need all three.
#
# Usage:
#   bash run_overnight.sh                    # 1M steps, 9 at a time
#   bash run_overnight.sh 20000 4            # smoke test
set -e

TIMESTEPS="${1:-1000000}"
PARALLEL="${2:-9}"
PYTHON="${PYTHON:-python3}"

export MUJOCO_GL="${MUJOCO_GL:-glfw}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

if [ -d /workspace ]; then LOG_DIR="/workspace/runs"; else LOG_DIR="runs"; fi

SEEDS=(1 2 3)

# Envs whose base grid still needs running.
BASE_ENVS=("Reacher-v5" "Swimmer-v5")

# Light envs that will already have eps=0.2 from a base grid (or from the
# InvertedDoublePendulum runs done earlier) -- only the off-default eps needed.
SWEEP_LIGHT=("InvertedDoublePendulum-v5" "Reacher-v5" "Swimmer-v5")
SWEEP_LIGHT_EPS=(0.1 0.3)

# Heavier envs with no 1M baseline yet -- need all three eps values.
SWEEP_HEAVY=("HalfCheetah-v5" "Hopper-v5" "Walker2d-v5")
SWEEP_HEAVY_EPS=(0.1 0.2 0.3)

throttle() {
  while [ "$(jobs -rp | wc -l)" -ge "${PARALLEL}" ]; do
    sleep 5
  done
}

launch() {  # env mode seed clip_coef tag
  local extra=""
  [ -n "$5" ] && extra="--clip-coef $4 --tag $5"
  echo ">>> $1 | $2 | seed $3 ${5:+| $5}"
  # shellcheck disable=SC2086
  "${PYTHON}" ppo_continuous.py \
    --env-id "$1" --mode "$2" --seed "$3" \
    --total-timesteps "${TIMESTEPS}" --log-dir "${LOG_DIR}" ${extra} \
    >> "${LOG_DIR}.progress" 2>&1 &
  throttle
}

mkdir -p "${LOG_DIR}"
echo "=== overnight batch: ${TIMESTEPS} steps, ${PARALLEL} concurrent ==="
date

echo "--- batch A: base grids ---"
for env in "${BASE_ENVS[@]}"; do
  for mode in clip noclip kl; do
    for seed in "${SEEDS[@]}"; do
      launch "$env" "$mode" "$seed" "" ""
    done
  done
done

echo "--- batch B: clip-range sweep ---"
for env in "${SWEEP_LIGHT[@]}"; do
  for eps in "${SWEEP_LIGHT_EPS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      launch "$env" clip "$seed" "$eps" "eps${eps}"
    done
  done
done

for env in "${SWEEP_HEAVY[@]}"; do
  for eps in "${SWEEP_HEAVY_EPS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      launch "$env" clip "$seed" "$eps" "eps${eps}"
    done
  done
done

wait
echo "=== all runs complete ==="
date
"${PYTHON}" plot_results.py --log-dir "${LOG_DIR}" --out figures
