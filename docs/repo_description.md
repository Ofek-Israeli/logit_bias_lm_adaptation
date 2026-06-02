# Repository Description: LM Evaluation Harness and Learning-Bias Workflow

This document gives a thorough description of the **ofek-lm-evaluation-harness** repository: its purpose, layout, and how the core evaluation harness and the learning-bias (delta-learning) workflow fit together.

---

## 1. Overview

The repository combines two main layers:

1. **LM Evaluation Harness** — A framework for evaluating autoregressive language models on many benchmarks (zero-shot, few-shot, generative and discriminative tasks). It provides a unified CLI, YAML-based task configs, and pluggable model backends (HuggingFace, vLLM, API-based, etc.).

2. **Learning-bias workflow** — An extension under `learning_bias/` that learns **decode-time logit biases** (deltas) to improve model behavior on a target task (e.g. MATH/minerva_math) without changing model weights. The primary path is a **closed-form confirmatory pipeline** (confirmatory rollouts → IPS matrix / row vectors → bias transforms → evaluate). Optional **GRPO LoRA** training (`train-lora`) and **cluster-based** bias tying are also supported. Configuration is driven by Kconfig (e.g. `make menuconfig`).

Checkpoints produced by the learning-bias scripts are evaluated with the same prompt and grading, with learned deltas applied via a logits processor at inference time. The harness’s minerva_math task and utilities are used for reward computation and grading.

---

## 2. Repository Layout (High Level)

- **`lm_eval/`** — Core evaluation library: tasks, models, API, evaluator.
- **`learning_bias/`** — Delta-learning workflow: `Kconfig`, `configs/` (preset `.cfg` files under `configs/targets/` and `configs/lora_configs/`), `delta/` (Python scripts for confirmatory dataset generation, matrix/vector math, bias transforms, clustering, LoRA training, evaluation), `eval/` (utilities such as `dataset_index_manifest.py`), `scripts/` (e.g. `verify_config_propagation.py`). Make targets are in `learning_bias/Makefile`.
- **`docs/`** — User-facing documentation (CLI, config files, API, new task/model guides, derivations, repo description).
- **`templates/`** — Templates for new tasks and other boilerplate.
- **`scripts/`** — Utility scripts (e.g. dataset manifests, cleaning).
- **`tests/`** — Test suite for the harness. **`learning_bias/tests/`** — Tests for the delta-learning workflow.

**Learning-bias Make targets** (from `learning_bias/`): **Configuration** — `make menuconfig`, `make defconfig`, `make olddefconfig`, `make print-config`, `make verify-config`. **Closed-form pipeline** — `make confirmatory-dataset`, `make ips_matrix`, `make sample-counts`, `make exp-r-vector`, `make calculate_bias_with_combined_reward_vector`, `make log-bias`, `make laplacian-smoothed-log-bias`, `make transform-bias-by-cluster-visits`. **Training** — `make train-lora`. **Clustering** — `make build-clusters`, `make build-vocab-embedding-clusters`. **Checkpoints & test** — `make evaluate`, `make test`. See `learning_bias/README.md` for operator details.

---

## 3. LM Evaluation Harness (Core)

### 3.1 Purpose

The harness evaluates LMs by:

- **Loglikelihood** — \(\log p(\text{target} \mid \text{context})\) for discriminative/MCQ tasks.
- **Loglikelihood rolling** — Perplexity over a sequence given a preceding context.
- **Generate-until** — Sampling text until stopping conditions (used for open-ended and MATH-style tasks).

Tasks are defined in YAML under `lm_eval/tasks/` (dataset, splits, metrics, prompt templates). The main entrypoint is the `lm-eval` CLI with subcommands such as `run`, `ls`, and `validate`.

### 3.2 Interfaces

- **CLI**: `lm-eval run --model <backend> --model_args <args> --tasks <tasks> [options]`. See [docs/interface.md](interface.md).
- **YAML config**: Evaluation parameters can be specified in a config file and overridden by CLI. See [docs/config_files.md](config_files.md).
- **Python API**: Programmatic use via the evaluator and config types; see [docs/API_guide.md](API_guide.md).

### 3.3 Models and Backends

Models implement the `lm_eval.api.model.LM` interface (e.g. `loglikelihood`, `loglikelihood_rolling`, `generate_until`). Backends include HuggingFace (`hf`), vLLM (`vllm`), and API-based models. Adding a new backend is described in [docs/model_guide.md](model_guide.md). Task creation is described in [docs/new_task_guide.md](new_task_guide.md).

### 3.4 MATH / minerva_math

The learning-bias workflow targets mathematical reasoning; the primary task is **minerva_math** (MATH dataset). It uses 4-shot plain-text prompts (via `minerva_prompt.build_prompt()`, matching lm_eval’s minerva_math plain-text format), step-by-step generation, and SymPy-based exact-match equivalence for grading. The same prompt format is used for confirmatory dataset generation, validation, checkpoint evaluation, and test. The harness’s minerva_math task and utilities are used for reward computation and for grading in `evaluate` and `test`.

---

## 4. Learning-Bias Workflow

The goal is to learn a **bias vector** \(\delta \in \mathbb{R}^V\) (or a parameterization thereof) so that at decode time the model uses logits \(z(h_t) + \delta\) instead of \(z(h_t)\). The model weights stay fixed; only the additive bias is learned (or computed in closed form).

### 4.1 Setup and Configuration

All workflow options are controlled by **Kconfig** in `learning_bias/Kconfig`. From `learning_bias/`:

- **`make defconfig`** — Create a default `.config` from `configs/default.config` (if it doesn’t exist).
- **`make menuconfig`** — Interactive configuration (or set `LB_CONFIG_FILE=path/to.cfg`).
- **`make olddefconfig`** — Apply defaults for any new Kconfig options.
- **`make print-config`** — Print the current config as seen by Python.
- **`make verify-config`** — Run `scripts/verify_config_propagation.py` to verify that config values propagate correctly.

Config is loaded by scripts via `learning_bias/delta/config_loader.py` (kconfiglib). The config file can be the default `.config` or any path set with `LB_CONFIG_FILE` or `CONFIG`. Template configs live under `learning_bias/configs/targets/` and `learning_bias/configs/lora_configs/`. Use `GPU=N` to force device `cuda:N`.

### 4.2 Closed-Form Confirmatory Pipeline

The main learning-bias path:

1. **`make confirmatory-dataset`** — Generate model rollouts with correctness labels (confirmatory JSONL).
2. **`make ips_matrix`** — Build sparse row-token mass matrix \(M[i,y]\) from confirmatory JSONL (optionally multi-GPU).
3. **`make exp-r-vector`** — Compute per-row reward vector \(v[i]\) from confirmatory JSONL.
4. **`make log-bias`** — Transform vector + matrix into vocabulary bias \(\delta = \ln(K + v^{1/\tau} @ M)\).
5. **`make evaluate`** / **`make test`** — Evaluate the resulting checkpoint on valid/test splits.

Alternatives and optional steps:

- **`calculate_bias_with_combined_reward_vector`** — One-step closed-form bias (skips separate exp-r-vector + log-bias).
- **`sample-counts`** — Per-row IPS sample counts JSON.
- **`laplacian-smoothed-log-bias`** — Graph-smoothed bias instead of or after log-bias.
- **`transform-bias-by-cluster-visits`** — Cluster aggregation of a bias vector using token visit counts and a token-to-cluster map.

### 4.3 GRPO LoRA Training

**Script**: `learning_bias/delta/train_lora.py` (invoked as `make train-lora`).

Fine-tunes LoRA adapters with TRL GRPO on train/valid/test YAML splits. Auto-launches multi-GPU `torchrun` when multiple CUDA devices are configured. Checkpoints can be evaluated with `make evaluate`.

### 4.4 Clustering

**Script**: `learning_bias/delta/build_clusters.py` (invoked as `make build-clusters`).

Builds a token-to-cluster map from answer-token corpus statistics on the YAML `cluster` subset. Output includes `token_to_cluster.npy`. Used by `transform-bias-by-cluster-visits` and documented in [cluster-tied-vector.md](cluster-tied-vector.md).

**Script**: `learning_bias/delta/build_vocab_clusters.py` (invoked as `make build-vocab-embedding-clusters`).

Clusters model token embeddings directly (optional PCA / K-sweep).

### 4.5 Checkpoint Evaluation and Test

- **`make evaluate`** — Evaluates one checkpoint (`.pt` bias vector, cluster-transformed bias, or LoRA adapter directory) on a configured split. Supports zero-bias baseline via `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO`.
- **`make test`** — Evaluates the best checkpoint on the configured test subset.

Learned deltas are applied at inference via a logits processor (HuggingFace or vLLM). Validation and test use the same task and reward conventions as confirmatory dataset generation (e.g. SymPy equivalence for MATH).

### 4.6 Splits and Indices

Train/valid/test (and optionally a “cluster” split for building clusters) are defined in a **split YAML** under `learning_bias/dataset_splits/`. Scripts load problems via `learning_bias/delta/dataset_subset.py` and the configured `SPLIT_YAML_PATH`. All indices are 0-based and refer to the deterministic dataset order.

---

## 5. Documentation Index

| Document | Description |
|----------|-------------|
| [interface.md](interface.md) | CLI reference: `lm-eval run`, `ls`, `validate`, and options. |
| [config_files.md](config_files.md) | YAML configuration for lm-eval runs. |
| [API_guide.md](API_guide.md) | TemplateAPI and API-based model integration. |
| [model_guide.md](model_guide.md) | Implementing a new `LM` backend. |
| [new_task_guide.md](new_task_guide.md) | Creating a new evaluation task (YAML + metrics). |
| [deriv_proof.md](deriv_proof.md) | Derivation of the REINFORCE gradient for logit-bias policy. |
| [cluster-tied-vector.md](cluster-tied-vector.md) | Cluster map building and cluster-based bias in the closed-form pipeline. |
| [repo_description.md](repo_description.md) | This file — repository overview and learning-bias design. |

The learning-bias operator guide lives in **`learning_bias/README.md`** (workflows, Make target reference, reward modes, checkpoint eval, troubleshooting).

---

## 6. Summary

- **ofek-lm-evaluation-harness** = LM Evaluation Harness (tasks, models, CLI, config) + **learning-bias** workflow for learning decode-time logit deltas.
- **Learning-bias** is configured via Kconfig; the active config is `.config` or the file set by `CONFIG`/`LB_CONFIG_FILE`.
- The **closed-form confirmatory pipeline** (confirmatory-dataset → ips_matrix / exp-r-vector → log-bias → evaluate) is the primary bias-learning path.
- **train-lora** provides GRPO LoRA fine-tuning; **build-clusters** and **transform-bias-by-cluster-visits** support cluster-based bias aggregation.
- Checkpoints are evaluated with **`make evaluate`** and **`make test`**; deltas are applied via a logits processor using the same harness task (e.g. minerva_math) for validation and test.
