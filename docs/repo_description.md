# Repository Description: LM Evaluation Harness and Learning-Bias Workflow

This document gives a thorough description of the **ofek-lm-evaluation-harness** repository: its purpose, layout, and how the core evaluation harness and the learning-bias (delta-learning) workflow fit together.

---

## 1. Overview

The repository combines two main layers:

1. **LM Evaluation Harness** — A framework for evaluating autoregressive language models on many benchmarks (zero-shot, few-shot, generative and discriminative tasks). It provides a unified CLI, YAML-based task configs, and pluggable model backends (HuggingFace, vLLM, API-based, etc.).

2. **Learning-bias workflow** — An extension under `learning_bias/` that learns **decode-time logit biases** (deltas) to improve model behavior on a target task (e.g. MATH/minerva_math) without changing model weights. It supports two training methods—**learn-deltas** (Monte Carlo estimation) and **reinforce-deltas** (REINFORCE policy gradient)—and three **deltas model classes**: raw per-token vector, FFN (PCA + feedforward), and cluster-tied vector. Configuration is driven by Kconfig (e.g. `make menuconfig`).

Baseline is run by `run_baseline.py` (HuggingFace generate); checkpoints produced by the learning-bias scripts are evaluated with the same prompt and grading, with learned deltas applied via a logits processor at inference time. The lm-eval harness is used by the `lm-eval-*` Make targets and for grading/reward utilities.

---

## 2. Repository Layout (High Level)

- **`lm_eval/`** — Core evaluation library: tasks, models, API, evaluator.
- **`learning_bias/`** — Delta-learning workflow: `Kconfig`, `configs/` (preset .cfg files such as `corr_deltas.cfg`, `corr_reinforce.cfg`, `corr_len_deltas.cfg`, `corr_len_reinforce.cfg`, and `default.config`; config file selected via `CONFIG` or `LB_CONFIG_FILE`), `delta/` (Python scripts: learn_deltas.py, reinforce_deltas.py, build_clusters.py, eval_checkpoints.py, test_best_checkpoint.py, run_baseline.py, and supporting modules such as reward.py, val_evaluator.py, vllm_delta_processor.py, checkpoint_utils.py, minerva_prompt.py, etc.), `eval/` (harness integration: load_kconfig.sh, run_lm_eval.sh, summarize_results.py, inspect_prompts.sh, dataset_index_manifest.py), `scripts/` (e.g. verify_config_propagation.py). Make targets are in `learning_bias/Makefile` (see below).
- **`docs/`** — User-facing documentation (CLI, config files, API, new task/model guides, derivations, repo description).
- **`templates/`** — Templates for new tasks and other boilerplate.
- **`scripts/`** — Utility scripts (e.g. dataset manifests, cleaning).
- **`tests/`** — Test suite for the harness. **`learning_bias/tests/`** — Tests for the delta-learning workflow (e.g. test_logz_estimator.py).

**Learning-bias Make targets** (from `learning_bias/`): **Configuration** — `make menuconfig`, `make defconfig`, `make olddefconfig`, `make print-config`, `make verify-config`. **LM Eval** — `make lm-eval-smoke`, `make lm-eval-run`, `make lm-eval-inspect-prompts`, `make lm-eval-summarize`. **Baseline & learning** — `make baseline`, `make learn-deltas`, `make reinforce-deltas`, `make build-answer-token-clusters` (alias `make build-clusters`), `make build-vocab-embedding-clusters` (alias `make build-vocab-clusters`). **Checkpoints & test** — `make eval-closed-form-cp`, `make eval-reinforce-cp`, `make test`. The learning-bias subsystem is self-contained: **`make baseline`** runs `run_baseline.py` (unmodified model on the configured test subset, using `minerva_prompt.build_prompt()` and HuggingFace `AutoModelForCausalLM.generate()` directly — no lm_eval for generation); **`make learn-deltas`** and **`make reinforce-deltas`** run the delta-training scripts in `delta/`; **`make build-answer-token-clusters`** builds answer-token clusters and token-to-cluster maps; **`make build-vocab-embedding-clusters`** clusters the LLM vocab embedding matrix; **`make eval-closed-form-cp`** / **`make eval-reinforce-cp`** and **`make test`** run checkpoint evaluation and test. All pipeline stages (baseline, training, validation, checkpoint eval, and test) use the same 4-shot plain-text prompt via `minerva_prompt.build_prompt()` (which matches lm_eval’s minerva_math plain-text format), ensuring identical prompt formatting across comparisons. The `lm-eval-*` targets run the harness directly with Kconfig-derived settings (see `learning_bias/eval/README.md`).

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

The learning-bias workflow targets mathematical reasoning; the primary task is **minerva_math** (MATH dataset). It uses 4-shot plain-text prompts (via `minerva_prompt.build_prompt()`, matching lm_eval’s minerva_math plain-text format), step-by-step generation, and SymPy-based exact-match equivalence for grading. The same prompt format is used for baseline, training, validation, checkpoint evaluation, and test. The harness’s minerva_math task and utilities are used for reward computation and for grading (SymPy equivalence) in validation, checkpoint eval, and test.

---

## 4. Learning-Bias Workflow

The goal is to learn a **bias vector** \(\delta \in \mathbb{R}^V\) (or a parameterization thereof) so that at decode time the model uses logits \(z(h_t) + \delta\) instead of \(z(h_t)\). The model weights stay fixed; only the additive bias is learned.

### 4.1 Setup and Configuration

All workflow options are controlled by **Kconfig** in `learning_bias/Kconfig`. From `learning_bias/`:

- **`make defconfig`** — Create a default `.config` from `configs/default.config` (if it doesn’t exist).
- **`make menuconfig`** — Interactive configuration (or set `LB_CONFIG_FILE=path/to.cfg`).
- **`make olddefconfig`** — Apply defaults for any new Kconfig options.
- **`make print-config`** — Print the current config as seen by Python.
- **`make verify-config`** — Run `scripts/verify_config_propagation.py` to verify that config values propagate correctly to Python and shell.

Config is loaded by scripts via `learning_bias/delta/config_loader.py` (kconfiglib). The config file can be the default `.config` or any path set with `LB_CONFIG_FILE` or `CONFIG` (e.g. `make reinforce-deltas LB_CONFIG_FILE=configs/corr_reinforce.cfg`). Preset configs in `learning_bias/configs/` include `default.config` (template for `make defconfig`), `corr_deltas.cfg`, `corr_reinforce.cfg`, `corr_len_deltas.cfg`, and `corr_len_reinforce.cfg` (correctness-only vs correctness-with-length-penalty for each method). There is no master "enable workflow" switch — running any learning-bias Make target uses the selected config. Use `GPU=N` to force device `cuda:N` (e.g. `make learn-deltas GPU=1`). Keys in the loaded dict are the Kconfig symbol names as in the schema (e.g. `REINFORCE_NUM_EPOCHS`, `DELTA_TAU`, `ENCODER_ENABLE`).

### 4.2 Deltas Training (Learning Method)

Under **Deltas Training** in menuconfig you choose one learning method and configure it.

- **Learning method (choice)**  
  - **learn-deltas** — Monte Carlo estimation of the per-token delta (run `make learn-deltas`).  
  - **reinforce-deltas** — REINFORCE gradient ascent on the same logit bias (run `make reinforce-deltas`).

- **Shared Options** — Reward mode and reward parameters used by both methods:
  - **Reward mode**: correctness only, or correctness minus length penalty (length/max_length).
  - **Lambda** terms for correctness and length when using the length-penalized reward.

- **learn-deltas** (nested menu) — Options used only by `learn_deltas.py`: e.g. `DELTA_TAU`, `DELTA_NUM_SAMPLED_POSITIONS`, `DELTA_NUM_CANDIDATE_TOKENS`, `DELTA_NUM_CONTINUATIONS`, `DELTA_MAX_LENGTH`, `DELTA_SEED`, `DELTA_NUM_EPOCHS`, `DELTA_RESUME_PATH`, and `DELTA_LOGZ_ENABLE` (optional second bias estimator using the same rollouts).

- **reinforce-deltas** (nested menu) — Options used only by `reinforce_deltas.py`: e.g. `REINFORCE_NUM_TRAJECTORIES`, `REINFORCE_LR`, `REINFORCE_BATCH_SIZE`, `REINFORCE_NUM_EPOCHS`, `REINFORCE_MAX_GEN_TOKENS`, sampling (temperature, top_p, top_k), seed, delta init, and plot settings (`REINFORCE_PLOT_ENABLE`, `REINFORCE_PLOT_DIR`, `REINFORCE_PDFLATEX_BIN`).

So: one learning method (learn-deltas **xor** reinforce-deltas), shared reward config, and method-specific options nested under Deltas Training. A separate **Validation & Checkpoints** menu controls checkpoint count (`VAL_NUM_CHECKPOINTS` — the total number of periodic checkpoints to produce; the system computes the upper bound on total reward evaluations and distributes checkpoints evenly across the run), best-checkpoint saving (`VAL_SAVE_BEST`), checkpoint evaluation (`CP_EVAL_*`, including `CP_EVAL_GLOB`), and test evaluation (`TEST_*`).

### 4.3 Deltas Model Class (Parameterization)

Independently of the learning method, you configure **Deltas Model Class** with up to three independent toggles:

- **Raw vector** (`RAW_VECTOR_ENABLE`) — One scalar \(\delta_a\) per token \(a\); \(\delta \in \mathbb{R}^V\). When enabled, raw deltas are checkpointed and validated.
- **FFN (PCA + FFN)** (`ENCODER_ENABLE`) — A PCA-reduced embedding of each token is passed through a feedforward network that outputs the delta for that token. When enabled, the FFN is trained at each checkpoint on the current delta (raw or cluster-expanded) and FFN-delta validation metrics are logged.
- **Cluster-tied vector (beta[K])** (`CLUSTER_TIED`) — A fixed mapping from token id to cluster id; learn a vector \(\beta \in \mathbb{R}^K\) and set \(\delta_a = \beta_{c(a)}\). Reduces parameters and can improve generalization. Requires a precomputed cluster map from `make build-clusters`.

These can be enabled in any combination. In **reinforce-deltas**, when both raw and cluster-tied are enabled, the run trains **two** parameter sets from the same REINFORCE gradient: the cluster-tied \(\beta\) (updated via scatter-add) and a separate per-token raw vector \(\delta_{\mathrm{raw}}\) (updated with the full gradient). Both are validated and checkpointed alongside the FFN (if enabled). Nested under Deltas Model Class:

- **Encoder (FFN)** — Shown when `ENCODER_ENABLE=y`: PCA options, FFN architecture, optimizer, learning rate, convergence threshold, max epochs, etc.
- **Clustering** — Shown when `CLUSTER_TIED=y`: cluster map path, embedding model, number of clusters K, normalization, batch sizes, max samples for building clusters.

### 4.4 Learn-Deltas (Monte Carlo Estimation)

**Script**: `learning_bias/delta/learn_deltas.py` (invoked as `make learn-deltas`).

For each prompt \(i\), the script generates a **trajectory** (one full sequence) with the base model. At selected positions \(t\) along the trajectory it considers candidate tokens \(a\); for each \((i,t,a)\) it forces token \(a\), samples \(M\) continuations, and averages the reward \(r\) of the resulting completions. The Monte Carlo estimate for the delta at token \(a\) is

\[
\hat{\delta}_a = \frac{1}{\tau \cdot \sum_i T_i} \sum_i \sum_{t=1}^{T_i} \frac{1}{M} \sum_{m=1}^{M} r(h_{i,t}, a, y_{>t}^{i,t,m}).
\]

Here \(T_i\) is the length of trajectory \(i\), \(\tau\) is a temperature scaling parameter, and \(r\) is the chosen reward (e.g. correctness or correctness minus length penalty). Positions and/or vocabulary can be subsampled for efficiency, with importance weighting to keep the estimator unbiased. The training loop is epoch-based (`DELTA_NUM_EPOCHS`); each epoch processes all N problems in shuffled order. `VAL_NUM_CHECKPOINTS` evenly-spaced checkpoints are distributed across the run's upper-bound total reward evaluations, and optional validation fires at each checkpoint. When `ENCODER_ENABLE=y`, a PCA+FFN is trained on the current deltas at each checkpoint and both raw/cluster and FFN-delta validation metrics are logged.

When `DELTA_LOGZ_ENABLE=y`, the same M continuations are also used to compute a direct logZ estimator: \(\delta^{(\log Z)}_a = \mathbb{E}_h[\log(\frac{1}{M}\sum_m e^{r_m/\tau})]\). This is **not** the same as the Q/tau estimator because \(\log \mathbb{E}[e^{r/\tau}] \geq \frac{1}{\tau}\mathbb{E}[r]\) by Jensen's inequality. Both bias vectors are saved in every checkpoint and can be independently validated, producing up to 6 curves on the same axes (raw, cluster, FFN) \(\times\) (Q/tau, logZ).

### 4.5 Reinforce-Deltas (Policy Gradient)

**Script**: `learning_bias/delta/reinforce_deltas.py` (invoked as `make reinforce-deltas`).

The policy is the softmax over biased logits:

\[
\pi_\delta(a \mid h_t) = \frac{\exp(z_a(h_t) + \delta_a)}{\sum_{a'=1}^{V} \exp(z_{a'}(h_t) + \delta_{a'})}.
\]

The objective is \(J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}[R(y)]\). The REINFORCE gradient is

\[
\nabla_\delta J(\delta) = \mathbb{E}_{y \sim \pi_\delta(\cdot \mid x)}\!\left[R(y) \sum_{t=1}^{T} \bigl(e_{y_t} - \pi_\delta(\cdot \mid h_t)\bigr)\right],
\]

where \(e_{y_t}\) is the one-hot at the sampled token \(y_t\). Given \(B\) prompts and \(N\) trajectories per prompt, the code uses the Monte Carlo average of \(R(y) \sum_t (e_{y_t} - \pi_\delta(\cdot \mid h_t))\) and performs gradient ascent \(\delta \leftarrow \delta + \eta \cdot \widehat{\nabla_\delta J}\). A full derivation and correspondence to the implementation are in [docs/deriv_proof.md](deriv_proof.md).

Training is **epoch-based**: the number of epochs is set by `REINFORCE_NUM_EPOCHS`. Each epoch iterates over the full training set in batches of size \(B\), with the problem order **shuffled** at the start of the epoch. The system computes the upper bound on total reward evaluations (`num_epochs * len(problems) * N_traj`) and distributes `VAL_NUM_CHECKPOINTS` evenly-spaced checkpoints across that range; FFN training (if enabled) and validation fire at each checkpoint. Periodic checkpoints are named `checkpoint_evals_NNNNNNNN.pt` (and `_beta.pt`, `_raw.pt`, `_ffn.pt` when applicable). When `VAL_SAVE_BEST=y`, the best checkpoint by validation correctness is saved as `checkpoint_best.pt`, plus `checkpoint_best_beta.pt` and `checkpoint_best_raw.pt` when cluster-tied and raw are enabled. Both `learn-deltas` and `reinforce-deltas` use the same naming convention; the default `CP_EVAL_GLOB` is `checkpoint_evals_*`.

When the deltas model class is **cluster-tied**, the learned parameters are \(\beta \in \mathbb{R}^K\); \(\delta\) is recovered as \(\delta_a = \beta_{c(a)}\). Gradients from the REINFORCE estimator are summed into \(\beta\) (via scatter-add over token indices into cluster indices), and gradient ascent is applied in the reduced space. When **both** raw and cluster-tied are enabled, a separate per-token vector \(\delta_{\mathrm{raw}}\) is also updated with the full gradient each step, so that raw and cluster models are trained in parallel and validated separately (alongside the FFN if enabled).

### 4.6 Clustering (Cluster-Tied Model Class)

**Script**: `learning_bias/delta/build_clusters.py` (invoked as `make build-clusters`).

To use the cluster-tied model class, a mapping from token id to cluster id must be built once:

1. Generate answers for a subset of problems (e.g. from the “cluster” split in the split YAML).
2. Build a corpus of unique whitespace-split strings from those answers; embed the corpus with a sentence-transformers model and run KMeans with \(K\) clusters to obtain \(K\) centroids; then embed each LLM tokenizer token (decode each vocab id to string) and assign it to the nearest centroid.
3. Save `token_to_cluster.npy` (length \(V\)) and optionally other artifacts (e.g. `kmeans_model.pkl`, `cluster_corpus.json`).

Output is written under `OUTPUT_DIR/clusters/clusters_<timestamp>/`. The path to `token_to_cluster.npy` is set in menuconfig under Deltas Model Class → Clustering (`CLUSTER_MAP_PATH`). This map is then used by both learn-deltas and reinforce-deltas when the cluster-tied model class is selected.

### 4.7 Checkpoint Evaluation and Test

- **`make eval-cp`** — Discovers **main** checkpoints under the configured checkpoint root using the glob pattern `CP_EVAL_GLOB` (default `checkpoint_evals_*`). Only primary `.pt` checkpoints per step are discovered; variant files (`_beta.pt`, `_raw.pt`, `_ffn.pt`, etc.) are excluded so each step is evaluated once. Loads each checkpoint (delta, or beta + cluster map, or raw), builds a logits processor, verifies it, and evaluates on the validation subset (e.g. minerva_math). Writes summaries, resolved validation indices, and a `best_checkpoint.txt`. **Pruning** (when `VAL_KEEP_LAST` > 0) keeps the last N **checkpoint groups** (all files sharing the same evals number); legacy names `checkpoint_step_*`, `checkpoint_epoch_*` are also supported.
- **`make test`** — Evaluates the best checkpoint (from `best_checkpoint.txt` or an explicitly configured path) on the test subset.

Learned deltas are applied at inference via a logits processor (HuggingFace or vLLM). Checkpoint evaluation and test use a **version-pinned vLLM** path (`VLLM_VERSION_PIN` in Kconfig); changing the pinned version requires re-validating the processor adapter. The script `delta/verify_vllm_delta_processor.py` verifies that the delta logits processor is correctly applied in the pinned environment. Validation and test use the same task and reward conventions as during training (e.g. SymPy equivalence for MATH).

### 4.8 Splits and Indices

Train/valid/test (and optionally a “cluster” split for building clusters) are defined in a **split YAML** (e.g. `learning_bias/train_valid_test.yaml`). Each entry specifies a subset name (train, valid, test, cluster) and a dataset split plus index range or list (e.g. `train:0-7499`, `test:0-2499`, `test:2500-4999`). Scripts load problems via `learning_bias/delta/dataset_subset.py` and the configured `SPLIT_YAML_PATH`. Checkpoint evaluation loads the subset named by `CP_EVAL_SPLIT` (default `"valid"`) from the split YAML. Test evaluation loads the subset named by `TEST_SPLIT` (default `"test"`) from the YAML or, when no split YAML is set, uses comma-separated `TEST_INDICES`. Baseline uses the **test** subset from the YAML or `BASELINE_INDICES` as fallback. All indices are 0-based and refer to the deterministic dataset order.

---

## 5. Documentation Index

| Document | Description |
|----------|-------------|
| [interface.md](interface.md) | CLI reference: `lm-eval run`, `ls`, `validate`, and options. |
| [config_files.md](config_files.md) | YAML configuration for lm-eval runs. |
| [API_guide.md](API_guide.md) | TemplateAPI and API-based model integration. |
| [model_guide.md](model_guide.md) | Implementing a new `LM` backend. |
| [new_task_guide.md](new_task_guide.md) | Creating a new evaluation task (YAML + metrics). |
| [deriv_proof.md](deriv_proof.md) | Derivation of the REINFORCE gradient for logit-bias policy and its use in code. |
| [repo_description.md](repo_description.md) | This file — repository overview and learning-bias design. |

Other docs in **`docs/`** include [task_guide.md](task_guide.md), [python-api.md](python-api.md), [README.md](README.md), [CONTRIBUTING.md](CONTRIBUTING.md), and topic-specific guides (e.g. footguns, decontamination, chat templates). The learning-bias operator guide lives in **`learning_bias/delta/README.md`** (quick start, learn-deltas vs reinforce-deltas, reward modes, checkpoint eval, index conventions); **`learning_bias/eval/README.md`** describes the harness integration (lm-eval-* targets, output layout, prompt inspection).

---

## 6. Summary

- **ofek-lm-evaluation-harness** = LM Evaluation Harness (tasks, models, CLI, config) + **learning-bias** workflow for learning decode-time logit deltas.
- **Learning-bias** is configured via Kconfig; the active config is `.config` or the file set by `CONFIG`/`LB_CONFIG_FILE` (e.g. preset configs in `learning_bias/configs/`: `corr_deltas.cfg`, `corr_reinforce.cfg`, `corr_len_*.cfg`, `default.config`). There is no master workflow-enable switch — running a Make target runs the workflow with the selected config.
- **Deltas Training** (learn-deltas xor reinforce-deltas; shared reward; method-specific options) and **Deltas Model Class** (raw, FFN, and cluster-tied can be enabled in any combination; class-specific options nested under each).
- **learn-deltas** implements an MC estimator for per-token deltas with epoch-based training (`DELTA_NUM_EPOCHS`). **reinforce-deltas** implements REINFORCE gradient ascent with epoch-based training (`REINFORCE_NUM_EPOCHS`). Both scripts distribute `VAL_NUM_CHECKPOINTS` evenly-spaced checkpoints across the run's total reward evaluations. When both raw and cluster-tied are enabled in reinforce-deltas, both parameter sets are trained in the same run and validated separately (alongside FFN if enabled).
- Checkpoints are evaluated with `make eval-cp` using the glob `CP_EVAL_GLOB` (default `checkpoint_evals_*`). Deltas are applied via a logits processor; the same harness and task (e.g. minerva_math) are used for validation and test. This document ties together the harness, the learning-bias config layout, and the math behind both delta-learning methods.
