# ppo_repro

Reproduction of Schulman et al. (2017), *Proximal Policy Optimization Algorithms*,
on continuous-control MuJoCo tasks. CS5180 capstone.

We compare the paper's clipped surrogate objective against two ablations:

| `--mode` | Objective | |
|---|---|---|
| `clip` | L^CLIP | the paper's main method |
| `noclip` | L^CPI | no clipping, no penalty |
| `kl` | L^KLPEN | adaptive KL penalty |

## Setup

```bash
pip install -r requirements.txt
# or, with conda:
conda env create -f environment.yml && conda activate ppo-repro
```

## Running

Single run:

```bash
python ppo_continuous.py --env-id HalfCheetah-v5 --mode clip --seed 1
```

Full grid (4 envs x 3 modes x 3 seeds = 36 runs, 1M steps each):

```bash
bash run_experiments.sh
bash run_experiments.sh 200000   # quick smoke test
```

Results land in `runs/` (or `/workspace/runs` on RunPod). Figures:

```bash
python plot_results.py --log-dir runs --out figures
```

## Envs

HalfCheetah-v5, Hopper-v5, Walker2d-v5, InvertedPendulum-v5.
