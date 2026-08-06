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

HalfCheetah-v5, Hopper-v5, Walker2d-v5, InvertedPendulum-v5,
InvertedDoublePendulum-v5, Reacher-v5, Swimmer-v5.

## Results so far

72 runs at 1M steps, 3 seeds each. Full numbers in `results_summary.csv`,
plots in `figures/`. Raw per-run CSVs are gitignored (~47M) — regenerate with
the run scripts if you need them.

Objective ablation, eps = 0.2:

| env | clip | noclip | kl |
|---|---:|---:|---:|
| InvertedDoublePendulum | 5609 ± 215 | 258 ± 115 | 5829 ± 63 |
| Reacher | −5 ± 0 | −55 ± 26 | −6 ± 1 |
| Swimmer | 57 ± 8 | 24 ± 14 | 71 ± 10 |

Clip-range sweep (clip mode), reproducing the comparison in Table 1:

| env | eps=0.1 | eps=0.2 | eps=0.3 |
|---|---:|---:|---:|
| HalfCheetah | 1405 ± 92 | **1469 ± 54** | 1439 ± 49 |
| Hopper | 1987 ± 205 | **2475 ± 115** | 2112 ± 265 |
| InvertedDoublePendulum | 5102 ± 91 | 5609 ± 215 | **6425 ± 92** |
| Reacher | −6 ± 1 | −5 ± 0 | **−5 ± 0** |
| Swimmer | 59 ± 1 | 57 ± 8 | **60 ± 14** |
| Walker2d | 1701 ± 796 | 3027 ± 414 | **3258 ± 72** |

Notes:

- `noclip` is worst on every env we ran it on — the paper's main claim holds.
- The paper reports eps = 0.2 as best. We get 0.2 on two envs and 0.3 on four,
  though Reacher and Swimmer are within noise. Read it as 0.2 and 0.3 being
  about equivalent, with 0.1 consistently worst.
- Walker2d at eps = 0.1 has a std of 796 against a mean of 1701 — tight clipping
  destabilised training across seeds rather than just slowing it down.
- Adaptive KL matched or beat clipping on all three ablation envs, which is
  contrary to the paper and worth a closer look.
