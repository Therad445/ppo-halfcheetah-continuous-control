
# Source code notes

The original project is notebook-first because it was developed as a reinforcement learning coursework assignment.

The main implementation remains in:

`notebooks/ppo_halfcheetah_continuous_control.ipynb`

This folder contains reusable pieces gradually extracted from the notebook.

Future refactoring path:

* `actor_critic.py` — policy and value networks
* `runner.py` — rollout collection
* `gae.py` — advantage estimation
* `ppo.py` — PPO update
* `evaluate.py` — deterministic evaluation
  EOF

echo "Creating PROJECT_SUMMARY.md..."

cat > "${PROJECT_DIR}/PROJECT_SUMMARY.md" <<'EOF'

# Project Summary

This project implements and analyzes Proximal Policy Optimization for continuous-control reinforcement learning.

## Core idea

The project combines a theoretical derivation of Generalized Advantage Estimation with a practical PPO implementation for the Gymnasium MuJoCo `HalfCheetah-v5` environment.

## Implemented components

* GAE bias and variance derivation
* PPO clipped objective
* Actor-critic neural network training
* Continuous-control environment setup
* Observation normalization
* Deterministic and stochastic evaluation
* Hyperparameter tuning
* Checkpoint and metric saving
* Video generation for trained policy behavior

## Main result

Final selected configuration: `smooth_conservative_seed11_final`.

Reported performance:

* mean deterministic evaluation reward: approximately 4464
* best deterministic seed reward: approximately 4624
* mean stochastic evaluation reward: approximately 3865

## Portfolio angle

This project demonstrates a transition from tabular RL foundations to neural policy optimization, continuous control, training diagnostics, and reproducible experiment packaging.
