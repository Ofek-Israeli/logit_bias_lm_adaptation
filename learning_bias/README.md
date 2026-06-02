# learning_bias

Operator guide for learning and evaluating **decode-time token bias vectors** for LLMs, built on top of [lm-evaluation-harness](../README.md).

Supported approaches:

- **Closed-form** bias from confirmatory rollouts (matrix/vector math + optional smoothing)
- **Monte Carlo** full-vocabulary estimation (`learn-deltas`, including paper z-first mode)
- **REINFORCE** policy-gradient optimization (`reinforce-deltas`)
- **Cluster-based** bias tying and aggregation
- **Checkpoint evaluation** on validation/test splits

Benchmarks include minerva_math, hendrycks_math, GSM8K, GPQA, AIME, IFEval, and HumanEval.

## Project layout

| Path | Role |
|------|------|
| `Kconfig` | All configurable options (designation-gated) |
| `Makefile` | Main entry points (`make <target>`) |
| `delta/` | Dataset building, bias computation, learning, evaluation scripts |
| `eval/` | lm-evaluation-harness integration (`lm-eval-*` targets) |
| `configs/targets/` | Ready-to-run target config templates |
| `configs/lora_configs/` | LoRA/GRPO training configs |
| `dataset_splits/` | Train/valid/test YAML split definitions |
| `answer_token_clusters/` | Precomputed token-to-cluster maps |
| `scripts/` | Utilities (config verification, GPU sweep, etc.) |

Run all `make` commands from this directory (`cd learning_bias`).

---

## Installation

From the repository root:

```bash
# Linux / NVIDIA CUDA
bash learning_bias/install_requirements.sh

# Apple Silicon macOS
bash learning_bias/install_macos_apple_silicon.sh
```

If your default `python3` is older than 3.10, pin Python 3.11 for install and `make`:

```bash
PYTHON=python3.11 bash learning_bias/install_macos_apple_silicon.sh
cd learning_bias
PYTHON=python3.11 make print-config
```

Notes:

- Both install scripts install `lm_eval` editable with `[hf,math,ifeval]` and then `learning_bias/requirements.txt`.
- `requirements-macos-apple-silicon.txt` excludes CUDA/RAPIDS/vLLM packages not used on typical macOS setups.
- `jsonlines`, `pyyaml`, and `kconfiglib` are required for confirmatory targets.

---

## Configuration

This project uses **Kconfig** for run configuration. The `Makefile` connects targets to a config file via `LB_CONFIG_FILE`.

Core pattern:

1. Choose a template under `configs/targets/`.
2. Edit it interactively with `menuconfig`.
3. Run the target with the same `LB_CONFIG_FILE`.

```bash
make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg menuconfig
make eval-closed-form-cp LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg
```

`menuconfig` launches the Kconfig TUI, writes resolved values into `LB_CONFIG_FILE`, and shows only options relevant to the selected **designation** (target mode).

Many targets also accept command-line overrides (`make ... KEY=VALUE`).

Run `make help` for a quick target summary.

### Configuration targets

| Target | Description |
|--------|-------------|
| `make defconfig` | Create `.config` from `configs/default.config` if missing |
| `make menuconfig` | Interactive Kconfig editor (use with `LB_CONFIG_FILE=...`) |
| `make olddefconfig` | Apply defaults to unset symbols in an existing config |
| `make print-config` | Print all resolved config values |
| `make verify-config` | Validate config propagation |

---

## Workflows

### A. Closed-form confirmatory pipeline

Generate rollouts, build row-level statistics, transform into a vocabulary bias vector, evaluate.

```bash
make build_confirmatory_dataset LB_CONFIG_FILE=configs/targets/build_confirmatory_dataset.cfg
make ips_matrix LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg
make calculate_exp_r_vector LB_CONFIG_FILE=configs/targets/math_calculate_exp_r_vector.cfg
make transform_vector_matrix_with_tau VECTOR_PT=... MATRIX_PT=... TAU=0.35 OUTPUT_PT=...
make eval-closed-form-cp LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg
```

Optional post-processing: `transform_laplacian_smoothing`, `cluster-bias-from-visits`.

Example model-specific configs exist under `configs/targets/` (e.g. Mistral-7B, Qwen3, Gemma, GPQA, GSM8K).

### B. Monte Carlo / paper z-first pipeline

```bash
make defconfig
make LB_CONFIG_FILE=configs/targets/build_counterfactual_dataset.cfg menuconfig
make build_counterfactual_dataset LB_CONFIG_FILE=configs/targets/build_counterfactual_dataset.cfg
make learn-deltas LB_CONFIG_FILE=configs/targets/learn_deltas.cfg
make eval-closed-form-cp LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg
make test LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg
```

When paper z-first mode is enabled, `learn-deltas` auto-runs `build_counterfactual_dataset` first.

### C. REINFORCE pipeline

```bash
make reinforce-deltas LB_CONFIG_FILE=configs/targets/reinforce_deltas.cfg
make eval-reinforce-cp LB_CONFIG_FILE=configs/targets/eval_reinforce_cp.cfg
make test LB_CONFIG_FILE=configs/targets/eval_reinforce_cp.cfg
```

### D. Baseline (zero bias)

The standalone `baseline` Make target was removed. Run the unmodified model via `eval-closed-form-cp` with `CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=y`:

- `y` + non-empty checkpoint path: run checkpoint-0 (zero bias) first, then evaluate the checkpoint
- `y` + empty path: run only checkpoint-0
- `n` + path: evaluate only the provided checkpoint

### E. Standalone lm-eval

For harness-only sanity checks without bias learning:

```bash
make defconfig
make lm-eval-smoke
make lm-eval-run
```

---

## Make target reference

Targets are grouped to match the [Makefile](Makefile) layout. Unless noted, pass `LB_CONFIG_FILE=configs/targets/<target>.cfg`.

### LM Eval

| Target | Description |
|--------|-------------|
| `make lm-eval-smoke` | Quick sanity check (`--limit 10`) |
| `make lm-eval-run` | Full evaluation with configured settings |
| `make lm-eval-inspect-prompts` | Dump first 5 prompts to `eval/prompt_dumps/` |
| `make lm-eval-summarize` | Summarize most recent eval results |

Output layout:

```
eval/outputs/<model_slug>/<task>/<timestamp>/
  command.sh      # Exact command used
  run.log         # stdout/stderr
  metadata.json   # Config snapshot
  results.json    # lm-eval results
  samples_*.jsonl # Per-task samples (if --log_samples)
```

For instruct models, configure chat-template handling in Kconfig when the task expects chat formatting.

### Learning — datasets

#### `make build_confirmatory_dataset`

Generates confirmatory JSONL rows with model outputs and correctness fields.

- **Aliases:** `build-q-dataset`, `build_q_dataset`
- **Uses model:** yes
- **Output:** confirmatory JSONL + metadata/manifests

#### `make build_counterfactual_dataset`

Materializes counterfactual tuples for MC / logZ estimation (paper z-first or legacy mode).

- **Alias:** `build-logz-dataset`
- **Uses model:** yes
- **Output:** `counterfactual_dataset/examples.jsonl` (paper mode)

#### `make train-lora-split`

GRPO LoRA train/eval on train/valid/test YAML splits.

- Auto-uses multi-GPU `torchrun` when `DEVICE` resolves to multiple CUDA devices
- Token caps: `LORA_GRPO_MAX_COMPLETION_LENGTH` (train), `LORA_EVAL_MAX_NEW_TOKENS` (valid/test)

```bash
make train-lora-split TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg
make train-lora-split NO_TORCHRUN=1 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg
```

### Learning — confirmatory matrix/vector math

These targets read confirmatory JSONL and do **not** use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`. Rows mapped to the YAML `valid` split are always excluded (filter by problem key).

#### `make ips_matrix`

Computes sparse row-token mass matrix `M[i,y]` from confirmatory JSONL.

- Requires `IPS_MATRIX_SPLIT_YAML_PATH`
- **Outputs:** `IPS_MATRIX_OUTPUT_PT_PATH` (`.pt`, sparse CSR), `<output_stem>.token_visit_counts.npz`, `.metadata.json`
- Prints `sum_sampled_positions` (`Sigma_n |S_n|`) to stdout

**Paper note:** `Sigma_n |S_n|` is the `N * P` normalization factor. The target computes `Sigma_n |S_n| * M` to reduce underflow; this is an additive constant in log-space. When tuning smoothing `k`, tune `Sigma_n |S_n| * k`.

#### `make calculate_sample_counts`

Computes per-row effective IPS sample counts `|S_n| = min(P, len_in_tokens(rollout_n))`.

- Requires `SAMPLE_COUNTS_SPLIT_YAML_PATH`
- **Output:** `SAMPLE_COUNTS_OUTPUT_JSON_PATH` with `p_n`, `p_total`, `num_rows_matrix_n`

#### `make calculate_exp_r_vector`

Computes per-row vector `v[i] = exp(r_i)` via `compute_row_length_vector_from_confirmatory_dataset.py` (no separate Make target for that script).

Reward modes for `r_i`:

- `ln(T - LenInTokens(y_i))`
- `ln(corr(y_i) + LAMBDA * (T - LenInTokens(y_i)))`
- `ln(T / LenInTokens(y_i))`
- `corr(y_i)` (binary `{0, 1}`)
- `reward` = `ln(corr(y_i))` (0 when incorrect)

- Requires `ROW_LEN_SPLIT_YAML_PATH`
- **Output:** `ROW_LEN_OUTPUT_PT_PATH` (`.pt`) + `.metadata.json`

#### `make calculate_bias_with_combined_reward_vector`

Closed-form bias on YAML `train` (excluding `valid`):

- `z_i = accuracy(y_i) * (T / LenInTokens(y_i))^omega`
- `delta = ln(K + z @ M)` (component-wise)

Requires `COMBINED_BIAS_INPUT_JSONL_PATH`, `COMBINED_BIAS_SPLIT_YAML_PATH`, `COMBINED_BIAS_MATRIX_PT_PATH`. Matrix `M` must be built with the same row filter. Output `.pt` is accepted directly by `eval-closed-form-cp`.

#### `make cluster-bias-from-visits`

Aggregates token bias into cluster-level statistics using token visit counts and token-to-cluster mapping.

- **Inputs:** token visit counts NPZ, token-to-cluster NPY, input bias `.pt`
- **Optional outputs:** `OUTPUT_BIAS_PT=...`, `OUTPUT_JSON=...`, `OUTPUT_CSV=...`
- Always prints JSON summary to stdout

### Learning — transforms

These targets do **not** use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.

#### `make transform_vector_matrix_with_tau`

```
scaled  = vector^(1/tau)     (component-wise)
product = scaled @ matrix
output  = ln(K + product)
```

Supports dense or sparse CSR matrices; multi-GPU when `DEVICES` is set.

```bash
make transform_vector_matrix_with_tau \
  VECTOR_PT=... MATRIX_PT=... TAU=0.7 K=0.0 OUTPUT_PT=... \
  DEVICES=cuda:0,cuda:1 DTYPE=float32 CHUNK_COLS=0
```

**Output:** `OUTPUT_PT` (`.pt` vector) + `.metadata.json`

#### `make transform_laplacian_smoothing`

Laplacian-smoothed bias from row-level vector `v` and token-incidence matrix `M`:

1. `z = v^(1/tau) @ M`
2. `delta_raw = log(eps + z)`, center
3. Build token graph `W = M^T M` (symmetrized), Laplacian `L = D - W`
4. Solve `(C + lambda * L) * delta = C * delta_raw`
5. Center final `delta`

- `C_MODE=all_ones` or `sqrt_token_count`
- `TOP_R>0` sparsifies the graph (top-r neighbors per token)
- Multi-GPU conjugate gradient when multiple CUDA devices are provided

```bash
make transform_laplacian_smoothing \
  VECTOR_PT=... MATRIX_PT=... TAU=0.7 LAMBDA=0.1 \
  C_MODE=sqrt_token_count TOP_R=128 OUTPUT_PT=...
```

**Output:** `OUTPUT_PT` (`.pt` smoothed bias vector) + `.metadata.json`

### Learning — Monte Carlo and REINFORCE

#### `make learn-deltas`

Full-vocabulary Monte Carlo token bias estimation:

```
estimate[a] = (1/tau) * (1/N) * sum_i( (1/M) * sum_m( r(h_{i,m}, a, y_>^{i,m}) ) )
```

- `tau` = `CONFIG_DELTA_TAU`
- `N` = number of examples from configured indices
- Sampled positions = `CONFIG_DELTA_NUM_SAMPLED_POSITIONS` (0 = all)
- `M` = `CONFIG_DELTA_NUM_CONTINUATIONS`
- `max_length` = `CONFIG_DELTA_MAX_LENGTH` (generation cap and reward denominator)
- Contexts advance by appending the token the model would sample (not oracle forcing)
- Multi-GPU worker pool when `DEVICE` lists multiple CUDA devices

**Direct logZ estimator** (`CONFIG_DELTA_LOGZ_ENABLE=y`):

```
logZ[a] = (1/N) * sum_i log( (1/M) * sum_m exp(r_m / tau) )
```

Optional bias correction (`CONFIG_DELTA_LOGZ_BIAS_CORRECTION=y`) applies a delta-method correction to the inner per-row logZ estimate.

**Paper z-first pipeline** (`CONFIG_DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST=y`):

- Stage A: `build_counterfactual_dataset` persists tuple rows in `counterfactual_dataset/examples.jsonl`
- Stages B–E: aggregate `sum_z`/`count_z`, materialize `Z_raw`, optional cluster/FFN, `Z -> logZ -> centered delta`
- Unseen tokens (`C(y)=0`) get `delta(y)=0` (paper-faithful `zero_delta`)
- Requires `CONFIG_DELTA_NUM_CANDIDATE_TOKENS > 0` in paper mode

#### `make learn-deltas-from-dataset`

Same as `learn-deltas` but skips the auto `build_counterfactual_dataset` pre-step (expects dataset already built).

#### `make reinforce-deltas`

REINFORCE gradient ascent on a global logit-bias vector:

- Policy: `p_delta(y_t|h_t) = softmax(logits(h_t) + delta)[y_t]`
- Update: `delta <- delta + eta * grad_hat`
- Training plots (TeX + PDF) maintained during training

When `CONFIG_ENCODER_ENABLE=y`, both `learn-deltas` and `reinforce-deltas` train a PCA+FFN encoder at each checkpoint; raw-delta and FFN-delta validation metrics are plotted together.

### Learning — advanced targets

These exist in the Makefile but are not listed in `make help`. Configure via Kconfig designation or pass `INPUT`/`OUTPUT_PT`/etc. on the command line.

| Target | Purpose |
|--------|---------|
| `calculate_log_z_from_dataset` | LogZ estimation from a pre-built counterfactual dataset |
| `calculate_iwre_from_confirmatory_dataset` | Importance-weighted reward estimate from confirmatory JSONL |
| `calculate_A_B_from_confirmatory_dataset` | Compute A/B matrix artifacts from confirmatory JSONL |
| `calculate_c_d` | Compute c/d vector artifacts from confirmatory JSONL |
| `calculate_log_zhat_from_confirmatory_dataset` | Compute zhat from confirmatory artifacts |
| `transform_iwre_with_tau` | Apply tau transform to IWRE output |
| `transform_A_B_with_tau` | Apply tau transform to A/B output |
| `transform_c_d` | Apply tau transform to c/d output |
| `transform_A_B_multi_k_with_tau` | Multi-k tau transform on A/B artifacts |
| `transform_A_B_multi_k_with_tau_no_ln` | Same without ln step |

### Cluster builders

#### `make build-answer-token-clusters`

Builds answer-token clusters from corpus statistics on the YAML `cluster` subset.

- Generates answers, builds unique answer-token corpus, embeds strings, fits KMeans, assigns all vocab tokens to nearest centroid
- **Outputs:** `token_to_cluster.npy`, cluster metadata/metrics, run artifacts

#### `make build-vocab-embedding-clusters`

Clusters model token embeddings directly (optional PCA / K-sweep).

### Checkpoint evaluation

#### `make eval-closed-form-cp`

Evaluates one checkpoint on a configured split. Accepted inputs:

- `.pt` vector from `transform_vector_matrix_with_tau` or `transform_laplacian_smoothing`
- `.pt` output from `cluster-bias-from-visits`
- LoRA adapter checkpoint directory

Runtime overrides: `CHECKPOINT=...`, `SPLIT=...`, `BATCH_SIZE=...`, `WORKER_CHUNK_SIZE=...`

Performance tuning (multi-GPU):

1. Increase `BATCH_SIZE` until VRAM limits
2. Keep `WORKER_CHUNK_SIZE=0` (auto), then try multiples of `BATCH_SIZE`

Automated sweep:

```bash
python scripts/sweep_eval_closed_form_gpu.py \
  --config-file configs/targets/eval_closed_form_cp.cfg \
  --batch-sizes 8,12,16,24 --chunk-sizes 0,1,2,4
```

**Outputs:** eval run dir with `train_log.jsonl`, `summary.csv`, `summary.json`, `metadata.json`, `best_checkpoint.txt`, optional prediction JSONL

#### `make eval-closed-form-cp-dym-ol-opt`

Variant closed-form evaluation with dynamic online optimization.

#### `make eval-reinforce-cp`

Evaluates comma-separated checkpoints from `CONFIG_EVAL_RF_CHECKPOINT_PATHS`; updates plots online.

Can compile learned deltas into a vLLM logits processor. Each run writes `vllm_processor_verification.json`; verification failure aborts the run.

#### `make test`

Evaluates the best checkpoint on the configured test subset.

### Utilities

| Target | Description |
|--------|-------------|
| `make kill-gpu-processes` | Kill all NVIDIA GPU compute processes (system-wide) |
| `make kill-gpu` | Alias for `kill-gpu-processes` |

---

## Shared concepts

### Benchmarks and splits

Split YAML files live under `dataset_splits/`:

- `hendrycks_math_train_valid_test.yaml`
- `gsm8k_train_valid_test.yaml`
- `gpqa_train_valid_test.yaml` (gated on HuggingFace — accept terms and `huggingface-cli login`)

AIME is supported via split YAML with multi-variant entries (`aime`, `aime24`, `aime25`); set `CONFIG_SPLIT_YAML_PATH` in menuconfig. AIME prompting and scoring use lm-eval built-in task templates and `lm_eval.tasks.aime.utils.process_results`.

All indices are **0-based** into the deterministic dataset manifest. Build the manifest to inspect problem-to-index mapping:

```bash
python3 eval/dataset_index_manifest.py --task minerva_math --split test
```

Index lists (`CONFIG_CP_EVAL_VAL_INDICES`, `CONFIG_TEST_INDICES`) are comma-separated (e.g. `"0,3,7,18,22,41"`). Negative, duplicate, and out-of-range indices are rejected.

GPQA requires accepting dataset terms on HF and logging in before running jobs.

### Reward modes

Configured via "Reward mode" in menuconfig:

1. **`correctness`** — binary 0/1. All supported benchmarks route through lm-eval built-ins (`minerva_math`, `hendrycks_math`, `gpqa`, `gsm8k`, `aime`, `ifeval`, `humaneval*`). Hendrycks-MATH extraction is centralized in `delta/reward.py`: apply stop-string behavior, take the last non-nested `$...$` span, compare with lm-eval normalization.
2. **`correctness - length/max_length`** — correctness minus `generated_tokens / max_length`

`max_length` = `CONFIG_DELTA_MAX_LENGTH`, used as both generation cap and reward denominator.

### Model backends

- `CONFIG_MODEL_BACKEND="transformers"` (default)
- `CONFIG_MODEL_BACKEND="vllm"` — set `CONFIG_VLLM_BASE_URL`, optional `CONFIG_VLLM_SERVED_MODEL_NAME` and `CONFIG_VLLM_API_KEY`

Generation uses the vLLM endpoint where supported; forward-logits paths fall back to transformers transparently.

Recommended for `mistralai/Mistral-7B-Instruct-v0.3`: transformers backend, `CONFIG_TRUST_REMOTE_CODE=n`.

### Reproducibility

- Config and split YAML snapshots saved automatically with every run
- Resolved index lists saved in run metadata
- Pin the lm-eval harness commit and record model revision when using HuggingFace
- Keep task/split/indexing logic stable across comparisons

### Typical run artifacts

- `config_used.cfg` / `split_used.yaml` snapshots
- `metadata.json`
- `train_log.jsonl`
- `checkpoints/` (learning runs)
- `.metadata.json` sidecars next to `.pt` outputs
- Validation/test predictions and plots (depending on target)

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `lm-eval: command not found` | Install parent repo: `pip install -e ".[hf,math]"` from repo root |
| All scores = 0 | Enable chat template in Kconfig for instruct models (`--apply_chat_template`) |
| `.config` not found | Run `make defconfig` |
| GPQA / gated model access errors | Accept HF terms and `huggingface-cli login` |
| No progress logs for a long time (learn-deltas) | Often startup validation on a large validation split |
| Very slow learn-deltas epoch | Reduce sampled positions/tokens, continuations `M`, or `DELTA_MAX_LENGTH` |
| OOM | Lower batch size, continuation count, or max generation length |
| Mixed/strange log behavior | Ensure only one active `learn_deltas.py` run writes to a log |
| Prompt format issues | Run `make lm-eval-inspect-prompts`; verify "Solution:" suffix and few-shot examples for minerva_math |

Useful commands:

```bash
make help
make print-config
make verify-config
make kill-gpu-processes
```

For general lm-evaluation-harness usage (backends, tasks, CLI), see the [repository README](../README.md).
