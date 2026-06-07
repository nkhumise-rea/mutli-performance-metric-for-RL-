# Multi-faceted Performance Metrics for Reinforcement Learning

[![PhD Thesis](https://img.shields.io/badge/PhD%20Thesis-University%20of%20Sheffield%2C%202026-1f4e79.svg)](https://etheses.whiterose.ac.uk/id/eprint/38454/)

Research code accompanying my PhD thesis, **"Multi-faceted Performance Metrics for Reinforcement Learning"** (Reabetswe M. Nkhumise, University of Sheffield, 2026; supervised by Tony Prescott and Aditya Gilra) — [White Rose eTheses](https://etheses.whiterose.ac.uk/id/eprint/38454/).

## Motivation

Deep reinforcement learning (DRL) is a promising route to fully autonomous robotic agents, but it lacks a comprehensive theory and, empirically, suffers from **inconsistent reward-based performance across benchmarks**. Cumulative reward — the field's default yardstick — collapses many distinct aspects of an agent's behaviour into a single scalar, obscuring *how* and *why* algorithms differ.

This thesis develops a **systematic, multi-dimensional evaluation methodology** that characterises DRL algorithms along several complementary facets rather than reward alone, yielding a more faithful picture of algorithmic behaviour on robotic-manipulation tasks.

## The four facets

| Facet | What it measures | Instruments |
|---|---|---|
| **Exploration** | How directly and productively an algorithm traverses policy space | *Effort of Sequential Learning* (ESL) and *Optimal Movement Ratio* (OMR), via optimal transport over occupancy measures |
| **Robustness** | Resilience to perturbation and its relationship to generalisation | Reliability metrics across training and evaluation |
| **Task Complexity** | How task difficulty shapes learning, curricula, and generalisability | Cross-task hardness analysis |
| **Long-term Consequences** | Cumulative reward and observed agent behaviour during policy execution | Rollout-based behavioural evaluation |

> The **exploration** facet (ESL / OMR) is published separately in *Transactions on Machine Learning Research*: *"Studying Exploration in RL: An Optimal Transport Analysis of Occupancy Measure Trajectories"* — [OpenReview](https://openreview.net/forum?id=pdC092Nn8N). See also the companion repository [`analysis_of_occupancy_measure_trajectory`](https://github.com/nkhumise-rea/analysis_of_occupancy_measure_trajectory).

## Methods

- **Optimal-transport policy geometry** — successive policies are compared in the manifold of state–action occupancy measures using a **nested (hierarchical) Wasserstein distance** (an Optimal Transport Dataset Distance): an inner Wasserstein distance over conditional action distributions feeds an outer Wasserstein distance over states. From the resulting policy trajectory we compute ESL and OMR (see `eval.py`: `OTDD`, `inner_wasserstein`, `outer_wasserstein`, `temporal_OMR`).
- **Learned state–action representations** — autoencoders compress high-dimensional state–action data into a latent space in which occupancy measures are estimated tractably (`algos_tasks/train_autoencoder.py`, `train_AE_state_action.py`). Alternative density models (cVAE, MAF, GMM, normalising flows) are explored as comparators in the `test_*.py` scripts.
- **Reliability analysis** — integrates Google's [`rl_reliability_metrics`](rl_reliability) for established robustness/reliability measures, used alongside the custom metrics.
- **Statistical comparison** — significance testing of metric differences across algorithms (`sign_Test.py`).

## Algorithms & tasks

- **Algorithms:** SAC, DDPG, TD3, PPO.
- **Tasks:** Fetch `Reach`, `Push`, and `Slide` from [Gymnasium-Robotics](https://robotics.farama.org/), in both **sparse** and **dense** reward variants — exercising the spectrum from easy, dense-reward control to hard, sparse-reward, long-horizon manipulation.

## Repository structure

```
.
├── algos_tasks/              # Per-algorithm training scripts (sac_Reach.py, td3_Reach.py, ddpg_Reach.py,
│                             #   ppo_Reach.py, sac_Slide.py, push.py) and autoencoder training
├── generation*.py            # Policy-sequence rollout & occupancy-measure generation
│                             #   (generation_sac.py, generation_td3.py, generation_ddpg.py, generation_sliced.py)
├── eval.py                   # ESL/OMR computation, OTDD, and visualisation
├── hyperparameters_*.py      # Per-algorithm hyperparameters (sac, td3, ddpg)
├── hyperparams_eval.py       # Evaluation-time hyperparameters
├── test_*.py                 # Density-/generative-model studies (cVAE, MAF, GMM, flows)
├── sign_Test.py              # Statistical significance testing
├── rl_reliability/           # Google's RL Reliability Metrics library (vendored)
├── run_*.sh                  # Batch training / evaluation drivers
└── FetchTask - Final_Chapter_Thesis.xlsx   # Aggregated thesis results
```

## Installation

```bash
git clone https://github.com/nkhumise-rea/mutli-dimensional_performance_metric_for_RL.git
cd mutli-dimensional_performance_metric_for_RL
python -m venv .venv && source .venv/bin/activate
pip install torch gymnasium gymnasium-robotics pot numpy pandas matplotlib seaborn
```

The reliability-metrics component has its own dependencies — see [`rl_reliability/requirements.txt`](rl_reliability/requirements.txt).

**Core dependencies:** PyTorch, [Gymnasium](https://gymnasium.farama.org/) + [Gymnasium-Robotics](https://robotics.farama.org/), [POT (Python Optimal Transport)](https://pythonot.github.io/), NumPy, pandas, Matplotlib, seaborn.

## Usage

The workflow mirrors the metric pipeline: **train → generate → evaluate**.

**1. Train a sequence of policies** (example — TD3 on FetchReach, run index 1):

```bash
python algos_tasks/td3_Reach.py --n_iteration 1
```

Batch training across algorithms and seeds is automated, e.g.:

```bash
bash run_combo.sh         # iterate DDPG / TD3 (SAC optional) over several runs
```

**2. Generate occupancy-measure trajectories** from the checkpointed policies:

```bash
bash run_generations.sh
```

**3. Evaluate** the multi-dimensional metrics and produce figures:

```bash
python eval.py
```

## Citation

```bibtex
@phdthesis{nkhumise2026multifaceted,
  title  = {Multi-faceted Performance Metrics for Reinforcement Learning},
  author = {Nkhumise, Reabetswe Michael},
  school = {University of Sheffield},
  year   = {2026},
  url    = {https://etheses.whiterose.ac.uk/id/eprint/38454/}
}
```

## License

See [`LICENSE`](LICENSE). The vendored [`rl_reliability/`](rl_reliability) directory retains its original license.

## Notes

The repository name contains a typo (`mutli-`); consider renaming the GitHub repository to `multi-dimensional_performance_metric_for_RL` (old URLs auto-redirect).
