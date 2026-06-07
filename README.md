# Multi-Dimensional Performance Metric for Reinforcement Learning

Research code for a **multi-dimensional performance metric** for reinforcement-learning (RL) algorithms, developed during my PhD. Rather than summarising an RL agent by reward alone, this work characterises performance across several complementary dimensions and provides tooling to train agents, generate evaluation data, and compute the metric.

> 📄 This work forms part of my PhD thesis: **"Multi-faceted Performance Metrics for Reinforcement Learning"**, Reabetswe M. Nkhumise, University of Sheffield, 2026 — [White Rose eTheses](https://etheses.whiterose.ac.uk/id/eprint/38454/).

## Overview

The codebase trains continuous-control agents on robotic-manipulation tasks and evaluates them with both standard reliability metrics and a custom multi-dimensional metric built on optimal transport (via [POT](https://pythonot.github.io/)).

- **Algorithms:** SAC, DDPG, TD3, PPO
- **Tasks:** Fetch `Reach`, `Push`, and `Slide` (sparse and dense reward variants)
- **Representation learning:** state–action autoencoders (and comparisons across cVAE, MAF, GMM, and normalising-flow density models)
- **Reliability analysis:** integrates Google's [`rl_reliability_metrics`](rl_reliability) library

## Repository structure

| Path | Description |
|---|---|
| [`algos_tasks/`](algos_tasks) | Training scripts per algorithm/task (`sac_Reach.py`, `td3_Reach.py`, `ddpg_Reach.py`, `ppo_Reach.py`, `sac_Slide.py`, `push.py`) and autoencoder training |
| `generation*.py` | Trajectory / rollout generation (`generation_sac.py`, `generation_td3.py`, `generation_ddpg.py`, `generation_sliced.py`) |
| `eval.py` | Computes and visualises the multi-dimensional performance metric |
| `hyperparameters_*.py`, `hyperparams_eval.py` | Hyperparameter definitions per algorithm |
| `test_*.py` | Density-model / generative-model experiments (cVAE, MAF, GMM, flows) |
| `sign_Test.py` | Statistical significance testing |
| [`rl_reliability/`](rl_reliability) | Google's RL reliability metrics library (vendored) |
| `run_*.sh` | Convenience scripts to launch training / evaluation runs |
| `FetchTask - Final_Chapter_Thesis.xlsx` | Aggregated thesis results |

## Requirements

- Python 3
- PyTorch, Gym, NumPy, pandas, Matplotlib, seaborn
- [POT (Python Optimal Transport)](https://pythonot.github.io/) — `pip install pot`
- See [`rl_reliability/requirements.txt`](rl_reliability/requirements.txt) for the reliability-metrics dependencies

## Usage

Train an agent (example — TD3 on FetchReach, run index 1):

```bash
python algos_tasks/td3_Reach.py --n_iteration 1
```

Batch training across algorithms is automated in the shell scripts, e.g.:

```bash
bash run_combo.sh        # iterates DDPG / TD3 (SAC commented) over several runs
bash run_generations.sh  # generate rollouts for evaluation
```

Evaluate and produce the multi-dimensional metric / figures:

```bash
python eval.py
```

## Notes

- The vendored [`rl_reliability/`](rl_reliability) directory is Google's RL Reliability Metrics library and retains its own license.
- The repository name contains a typo (`mutli-`); consider renaming the GitHub repository to `multi-dimensional_performance_metric_for_RL` for clarity.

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

See [`LICENSE`](LICENSE).
