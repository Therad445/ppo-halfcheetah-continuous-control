
# PPO for HalfCheetah Continuous Control

PyTorch implementation and analysis of Proximal Policy Optimization with Generalized Advantage Estimation for continuous-control reinforcement learning in Gymnasium MuJoCo `HalfCheetah-v5`.

This repository is based on a reinforcement learning coursework assignment and was cleaned up for portfolio presentation.

## What is inside

* theoretical derivation of GAE bias and variance;
* PPO implementation for continuous actions;
* actor-critic training loop;
* observation normalization;
* deterministic and stochastic evaluation;
* hyperparameter tuning;
* training diagnostics;
* checkpoints, metrics, plots and videos;
* notebook and HTML report.

## Repository structure

```text
.
├── notebooks/
│   └── ppo_halfcheetah_continuous_control.ipynb
├── reports/
│   └── ppo_halfcheetah_report.html
├── src/
│   ├── gae.py
│   └── README.md
├── configs/
│   └── smooth_conservative_seed11.yaml
├── assets/
│   └── plots/
├── artifacts/
│   ├── results/
│   ├── checkpoints/
│   └── videos/
├── scripts/
├── requirements.txt
├── PROJECT_SUMMARY.md
├── .gitignore
└── README.md
```

## Main result

Final selected configuration: `smooth_conservative_seed11_final`.

| Metric                               |  Value |
| ------------------------------------ | -----: |
| Mean deterministic evaluation reward | ≈ 4464 |
| Best deterministic seed reward       | ≈ 4624 |
| Mean stochastic evaluation reward    | ≈ 3865 |
| Last training reward                 | ≈ 3554 |
| Best observed training reward        | ≈ 3841 |

## Previous attempts

| Run                        |                           Result | Comment                                    |
| -------------------------- | -------------------------------: | ------------------------------------------ |
| initial_ppo                | mean deterministic reward ≈ 1475 | Passed the target but gait was less stable |
| tuned_single               | mean deterministic reward ≈ 4074 | Strong single run with stable reward curve |
| stable_score_seed7         |            best eval mean ≈ 3879 | Good peaks, unstable final evaluation      |
| high_score_long_seed17     |           final eval mean ≈ 2812 | Longer aggressive run was weaker           |
| smooth_conservative_seed11 | mean deterministic reward ≈ 4464 | Final selected run                         |

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook:

```bash
jupyter notebook notebooks/ppo_halfcheetah_continuous_control.ipynb
```

For Colab, the original notebook contains environment setup cells for MuJoCo and virtual display rendering.

## Artifacts

The repository includes exported experiment artifacts:

* `assets/plots/` — reward curves and training diagnostics;
* `artifacts/results/` — CSV/JSON/NPZ metrics;
* `artifacts/checkpoints/` — saved model checkpoints;
* `artifacts/videos/` — deterministic and best-seed policy videos.

## Notes

The notebook is the main artifact. The `src/` directory contains reusable pieces gradually extracted from the notebook. A future version can refactor the full implementation into standalone Python modules with config-based experiment runs.

## Future work

* refactor the full PPO loop from notebook into Python modules;
* add SAC and TD3 baselines;
* run multiple seeds and report confidence intervals;
* add robustness experiments with observation noise;
* add experiment tracking through MLflow or Weights & Biases.
  EOF

echo "Creating scripts/check_project.py..."

cat > "${PROJECT_DIR}/scripts/check_project.py" <<'EOF'
from pathlib import Path
import py_compile

root = Path(**file**).resolve().parents[1]

required = [
"README.md",
"PROJECT_SUMMARY.md",
"requirements.txt",
"notebooks/ppo_halfcheetah_continuous_control.ipynb",
"reports/ppo_halfcheetah_report.html",
"src/gae.py",
"configs/smooth_conservative_seed11.yaml",
"assets/plots/01_raw_episode_reward.png",
"artifacts/results/final_summary.json",
"artifacts/results/seed_results.csv",
]

missing = [path for path in required if not (root / path).exists()]

if missing:
print("Missing required files:")
for path in missing:
print(f"  - {path}")
raise SystemExit(1)

py_compile.compile(str(root / "src/gae.py"), doraise=True)

print("Project check passed.")
