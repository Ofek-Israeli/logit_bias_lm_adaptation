<div align="center">

# Frustratingly Simple Black-Box Adaptation of Language Models via Logit Bias

**Adapt a frozen LLM to your task by learning a single logit-bias vector — no weight updates, no gradients, no model access.**

[![Paper](https://img.shields.io/badge/Paper-arXiv%3AXXXX.XXXXX-b31b1b?style=for-the-badge)](https://arxiv.org/abs/XXXX.XXXXX)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Built on lm-eval-harness](https://img.shields.io/badge/built%20on-lm--evaluation--harness-8A2BE2?style=for-the-badge)](README_upstream.md)
[![License](https://img.shields.io/badge/License-TBD-lightgrey?style=for-the-badge)](#license)

[Motivation](#motivation) · [Method](#method) · [Install](#installation) · [Pipeline](#the-pipeline) · [Reproducing results](#reproducing-results) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/method.png" alt="Logit-bias steering: a fixed vector delta is added to the frozen LM's logits at every decoding step, before softmax and sampling." width="760">
</p>

---

## TL;DR

We adapt a frozen language model by adding a single, context-independent **logit-bias vector $\delta$** to its logits at every decoding step. The vector is learned in **closed form** from rollouts, rewards, and token probabilities — no fine-tuning, no gradients, and only API-level access to the model. On mathematical and reasoning benchmarks this simple decoding-time intervention improves over the base model while using far fewer trainable parameters than conventional fine-tuning.

## Motivation

Many organizations want to adapt language models for internal, domain-specific use — both to improve task performance and to keep sensitive data private. In practice the usual routes are painful: fine-tuning open-source models is operationally challenging, and prompt optimization is ad hoc. We study what is achievable with a **minimal, API-level control**: the ability to bias the model's logits with a user-defined vector.

## Method

Starting from a KL-regularized reinforcement-learning objective, we characterize when a *fixed* logit-bias vector can approximate the optimal prefix-dependent correction, and derive a closed-form inverse-propensity estimator from rollouts, rewards, and token probabilities. At decode time the policy is simply:

$$q(y \mid x, y_{<t}) \;\propto\; \mathrm{softmax}\big(\ell_t + \delta\big)$$

where $\ell_t$ are the base model's logits and $\delta$ is the learned bias (see the diagram above). The vector is constructed once, offline, and reused for every input; the model's weights never change.

## Repository layout

This repository is a fork of [EleutherAI's lm-evaluation-harness](README_upstream.md) with a self-contained research stack for learning logit biases:

| Path | Role |
|------|------|
| [`learning_bias/`](learning_bias/) | Build, learn, and evaluate logit-bias vectors (Kconfig + Make). **Start here.** |
| [`lm_eval/`](lm_eval/) | The upstream harness (tasks, models, CLI), used for generation and grading. |
| [`README_upstream.md`](README_upstream.md) | The original lm-evaluation-harness README. |

## Installation

**Platform:** Linux with NVIDIA CUDA. From the repository root:

```bash
bash learning_bias/install_requirements.sh
cd learning_bias
```

This installs `lm_eval` (editable) with the `[hf,math,ifeval]` extras plus `learning_bias/requirements.txt`. If your default `python3` is older than 3.10, pin 3.11: `PYTHON=python3.11 bash learning_bias/install_requirements.sh`.

## The pipeline

The closed-form vector is built from confirmatory rollouts and applied at decode time:

```mermaid
flowchart LR
  A["confirmatory-dataset<br/>rollouts + rewards"] --> B["ips_matrix<br/>token-mass M"]
  A --> C["exp-r-vector<br/>row reward v"]
  B --> D["log-bias<br/>delta = ln(K + v^(1/tau) . M)"]
  C --> D
  D --> E["evaluate<br/>benchmark with delta"]
```

```bash
make confirmatory-dataset LB_CONFIG_FILE=configs/targets/confirmatory_dataset.cfg
make ips_matrix           LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg
make exp-r-vector         LB_CONFIG_FILE=configs/targets/math_exp_r_vector.cfg
make log-bias             LB_CONFIG_FILE=configs/targets/log_bias.cfg
make evaluate             LB_CONFIG_FILE=configs/targets/evaluate.cfg
```

> [!NOTE]
> This is the short tour. The full operator reference — every `make` target, reward modes, Laplacian smoothing, log-prob shift, checkpoint evaluation, model backends, and troubleshooting — lives in **[`learning_bias/README.md`](learning_bias/README.md)**.

## Reproducing results

The method is evaluated on mathematical and reasoning benchmarks (MATH / `minerva_math`, GPQA, GSM8K, AIME). Train/valid/test splits are defined under [`learning_bias/dataset_splits/`](learning_bias/dataset_splits/); use the same split YAML when chaining the matrix and vector steps so the row sets match, and reserve the `valid` split for `make evaluate`.

<!-- Optional: add a results plot here, e.g. <img src="assets/results.png" width="640"> -->

## Citation

If you use this work, please cite:

```bibtex
@misc{cohen2026logitbias,
  title         = {Frustratingly Simple Black-Box Adaptation of Language Models via Logit Bias},
  author        = {Cohen, Ofek I. and Shani, Lior and Rosenberg, Aviv and Samanta, Ankur and Wagner, Tal and Efroni, Yonathan},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

## Acknowledgments

Built on top of [EleutherAI's lm-evaluation-harness](README_upstream.md); see that README for general backend, task, and CLI usage.

## License

License to be determined. The upstream lm-evaluation-harness is MIT-licensed.
