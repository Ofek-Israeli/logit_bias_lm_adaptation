# learning_bias

Unified operator guide for the `learning_bias` workflows in this directory.

This README consolidates:

- `learning_bias/delta/README.md`
- `learning_bias/eval/README.md`
- `learning_bias/laplacian_smoothed_bias.md`

and focuses on the `Makefile` commands shown in the `help` section (configuration, learning, cluster builders, checkpoint evaluation).

## Installation

Linux/NVIDIA CUDA setup from the repository root:

```bash
bash learning_bias/install_requirements.sh
```

Apple Silicon macOS setup from the repository root:

```bash
bash learning_bias/install_macos_apple_silicon.sh
```

If your default `python3` is older than 3.10, install Python 3.11 and use the same interpreter for install and `make`:

```bash
PYTHON=python3.11 bash learning_bias/install_macos_apple_silicon.sh
cd learning_bias
PYTHON=python3.11 make calculate_p_ns_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/pns_calculate_p_ns_from_confirmatory_dataset.cfg
```

Notes:

- Both install scripts install `lm_eval` editable with `[hf,math,ifeval]` and then learning_bias requirements.
- `jsonlines`, `pyyaml`, and `kconfiglib` are required for confirmatory/Pn targets (`dataset_subset`, `config_loader`).
- `requirements.txt` already includes CUDA wheel indexes used by this project.
- `requirements-macos-apple-silicon.txt` excludes CUDA/RAPIDS/vLLM packages that are not normal local macOS dependencies.
- `lm_eval` and math task dependencies are required by evaluation and correctness logic.

## Makefile + Kconfig configuration workflow

This project uses Kconfig for run configuration. The `Makefile` connects target commands to a selected config file through `LB_CONFIG_FILE`.

Core pattern:

1. Choose a target config template under `configs/targets/`.
2. Open interactive Kconfig for that config file.
3. Run the target with the same `LB_CONFIG_FILE`.

Example:

```bash
make LB_CONFIG_FILE=configs/targets/train_lora_split.cfg menuconfig
make train-lora-split LB_CONFIG_FILE=configs/targets/train_lora_split.cfg
```

What `menuconfig` does:

- Launches the Kconfig TUI (`Kconfig` in this directory).
- Writes resolved values into the file passed as `LB_CONFIG_FILE`.
- Shows options relevant to the selected designation (target mode) in Kconfig.

How values are resolved at runtime:

- Most targets read defaults from `LB_CONFIG_FILE`.
- Many arguments can still be overridden on the command line (`make ... KEY=VALUE`).

## Target reference (Makefile help targets)

### Configuration

#### `make LB_CONFIG_FILE=configs/targets/<target>.cfg menuconfig`

Interactive editing for that target-specific config file.

---

### Learning

#### `make train-lora-split LB_CONFIG_FILE=configs/targets/train_lora_split.cfg`

GRPO LoRA train/eval flow using train/valid/test splits from YAML.

- Auto-uses multi-GPU `torchrun` when `DEVICE` resolves to multiple CUDA devices.
- Writes run artifacts under `OUTPUT_DIR` (checkpoints, logs, summaries, config snapshots).
- Token caps:
  - train: `LORA_GRPO_MAX_COMPLETION_LENGTH`
  - valid/test: `LORA_EVAL_MAX_NEW_TOKENS`

Common variants:

```bash
make train-lora-split TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg
make train-lora-split NO_TORCHRUN=1 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg
```

#### `make build_confirmatory_dataset LB_CONFIG_FILE=configs/targets/build_confirmatory_dataset.cfg`

Builds confirmatory dataset rows with generated outputs and correctness-related fields.

- Output: confirmatory JSONL rows plus metadata/manifests in configured output path.

#### `make calculate_row_token_mass_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/gsm8k_calculate_row_token_mass_from_confirmatory_dataset.cfg`

Computes sparse row-token mass matrix `M[i,y]` from confirmatory JSONL.

- Requires `ROW_MASS_SPLIT_YAML_PATH`.
- Explicitly excludes rows mapped to the YAML `valid` split (code-level filter by problem key).

- Outputs:
  - `ROW_MASS_OUTPUT_PT_PATH` (`.pt`, sparse CSR matrix)
  - companion token visit counts NPZ (`<output_stem>.token_visit_counts.npz`)
  - sidecar metadata JSON (`.metadata.json`)
- Also prints `sum_sampled_positions` to stdout (logged as `Sigma_n |S_n|`), where:
  - `S_n` is the set of sampled token positions for row `n`
  - `|S_n|` is the number of sampled positions in that row
  - `Sigma_n |S_n|` is the total sampled positions across all retained rows

**Paper note:** In the paper, `Sigma_n |S_n|` is the `N * P` normalization factor for the mass matrix.
**Numerical note:** To reduce underflow risk, this target computes `Sigma_n |S_n| * M` (equivalently `N * P * M`). This scaling is harmless for softmax-based use because it becomes an additive constant in log-space and is absorbed by softmax; however, when tuning additive-smoothing `k`, you should tune `Sigma_n |S_n| * k` (that is, `N * P * k`). For this reason, `Sigma_n |S_n|` is printed after the run.

#### `make calculate_p_ns_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/pns_calculate_p_ns_from_confirmatory_dataset.cfg`

Computes per-row `P_n = min(S, len_in_tokens(rollout_n))` from confirmatory JSONL.

- Requires `PNS_SPLIT_YAML_PATH`.
- Explicitly excludes rows mapped to the YAML `valid` split (same filtering rule used by row-mass target).
- Output: `PNS_OUTPUT_JSON_PATH` containing:
  - `p_n`: per-row list in retained-row order
  - `p_total`: `Sigma_n P_n`
  - `num_rows_matrix_n` (`N`) and filtering counters.


#### `make calculate_row_length_vector_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/math_calculate_row_length_vector_from_confirmatory_dataset.cfg`

Computes per-row vector `v[i]` from confirmatory JSONL.
This calculation excludes the validation split defined in the provided YAML file.

Modes:

***Interpretation: Please bear in mind that these formulas define `v[i]` in transformed space (equivalently, `v[i] = exp(r_i)` for a corresponding reward `r_i`).***

- `v[i] = T - LenInTokens(y_i)` corresponds to `r_i = ln(T - LenInTokens(y_i))`
- `v[i] = corr(y_i) + LAMBDA * (T - LenInTokens(y_i))` corresponds to `r_i = ln(corr(y_i) + LAMBDA * (T - LenInTokens(y_i)))`
- `v[i] = T / LenInTokens(y_i)` corresponds to `r_i = ln(T / LenInTokens(y_i))`
- `v[i] = exp(corr(y_i))` corresponds to `r_i = corr(y_i) = is_correct(y_i) in {0, 1}`
- `v[i] = corr(y_i)` corresponds to `r_i = ln(is_correct(y_i)) in {-infinity, 0}`


Details:

- Requires `ROW_LEN_SPLIT_YAML_PATH`.
- Explicitly excludes rows mapped to the YAML `valid` split (code-level filter by problem key).
- Does not use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.
- Outputs: `ROW_LEN_OUTPUT_PT_PATH` (`.pt`) + `.metadata.json`.

#### `make calculate_bias_with_combined_reward_vector LB_CONFIG_FILE=configs/targets/calculate_bias_with_combined_reward_vector.cfg`

Computes a closed-form bias vector from a confirmatory dataset and a row-token mass matrix `M`, on YAML `train` with explicit exclusion of YAML `valid`.

For each retained train row `i`:

- `base_i = 1 + (T / (length_i * lambda)) * 1[correct_i]`
- `z_i = base_i ** (1 / tau)` (component-wise)

Final output:

- `delta = ln(K + z @ M)` (component-wise)

Details:

- Requires `COMBINED_BIAS_INPUT_JSONL_PATH`, `COMBINED_BIAS_SPLIT_YAML_PATH`, `COMBINED_BIAS_MATRIX_PT_PATH`, and `COMBINED_BIAS_OUTPUT_PT_PATH`.
- Row filter: only rows whose problem key maps to YAML `train` and not YAML `valid` are retained. The input matrix `M` must be built with the same filter so that `len(z) == M.shape[0]`.
- Supports dense and sparse-CSR `.pt` matrices and multi-GPU row sharding via `COMBINED_BIAS_DEVICES`.
- Does not use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.
- Output: `COMBINED_BIAS_OUTPUT_PT_PATH` (`.pt` 1D vector of shape `[V]`) + sidecar `.metadata.json`.
- The output `.pt` is directly accepted by `eval-closed-form-cp` as the checkpoint vector.

#### `make cluster-bias-from-visits LB_CONFIG_FILE=configs/targets/cluster_bias_from_visits.cfg`

Aggregates token bias into cluster-level statistics using token visits and token-to-cluster mapping.

- Required inputs:
  - token visit counts NPZ
  - token-to-cluster NPY
  - input bias `.pt`
- Optional outputs: `OUTPUT_BIAS_PT=...`, `OUTPUT_JSON=...`, `OUTPUT_CSV=...`
- Always prints JSON summary to stdout (clusters + diagnostics), even without output files.

#### `make transform_vector_matrix_with_tau VECTOR_PT=... MATRIX_PT=... TAU=... [K=0.0] [OUTPUT_PT=...] [DEVICES=cuda:0,cuda:1] [DTYPE=float32] [CHUNK_COLS=0] [EPS=1e-12]`

Computes:

- `scaled = vector^(1/tau)` (component-wise)
- `product = scaled @ matrix`
- `output = ln(K + product)`

Supports dense or sparse CSR matrices, and can run multi-GPU when devices are provided.

- Does not use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.
- Output: `OUTPUT_PT` (`.pt` vector) + `.metadata.json`.

#### `make transform_laplacian_smoothing VECTOR_PT=... MATRIX_PT=... TAU=... LAMBDA=... [C_MODE=all_ones|sqrt_token_count] [TOP_R=0] [EPS=1e-8] [MAX_ITERS=500] [RTOL=1e-6] [ATOL=1e-8] [DEVICES=cuda:0,cuda:1] [DTYPE=float64] [OUTPUT_PT=...]`

Laplacian-smooths token bias from row-level vector and token-incidence matrix.

High-level algorithm:

1. `z = v^(1/tau) @ M`
2. `delta_raw = log(eps + z)`, then center
3. Build token graph `W = M^T M` (symmetrized)
4. Build Laplacian `L = D - W`
5. Solve `(C + lambda * L) * delta = C * delta_raw`
6. Center final `delta`

Notes:

- `C_MODE=all_ones` uses uniform confidence.
- `C_MODE=sqrt_token_count` uses count-based confidence weights.
- `TOP_R>0` keeps top-r neighbors per token in graph sparsification.
- Multi-GPU conjugate-gradient is used when multiple CUDA devices are provided.
- Output: `OUTPUT_PT` (`.pt` smoothed bias vector) + `.metadata.json`.

---

### Cluster builders

#### `make build-answer-token-clusters LB_CONFIG_FILE=configs/targets/build_clusters.cfg`

Builds answer-token clusters from corpus statistics.
This target does not explicitly exclude YAML `valid`; it uses the YAML `cluster` subset (or `CLUSTER_INPUT_JSONL_PATH` when provided), so inclusion/exclusion depends on your split definition.

- Outputs include:
  - `token_to_cluster.npy`
  - cluster metadata/metrics
  - run artifacts in configured output directory

---

### Checkpoint evaluation

#### `make eval-closed-form-cp LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg [CHECKPOINT=/path/to/checkpoint_or_vector.pt] [SPLIT=valid] [BATCH_SIZE=8] [WORKER_CHUNK_SIZE=0]`

Runs closed-form validation for one supported checkpoint input:

- `.pt` vector from `transform_vector_matrix_with_tau`
- `.pt` vector from `transform_laplacian_smoothing`
- `.pt` output from `cluster-bias-from-visits` (delta payload)
- LoRA adapter checkpoint directory

Checkpoint-zero behavior is controlled by Kconfig:

- `CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=y` + non-empty `CONFIG_EVAL_CF_CHECKPOINT_PATH`:
  - runs checkpoint-0 (zero bias) first
  - then loads and evaluates the configured checkpoint path
- `CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=y` + empty path:
  - runs only checkpoint-0 (zero bias)
- `CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=n` + path:
  - loads and evaluates only the provided checkpoint path

Optional runtime overrides pass through to `delta/eval_closed_form_cp.py`:

- `CHECKPOINT=...`
- `SPLIT=...`
- `BATCH_SIZE=...`
- `WORKER_CHUNK_SIZE=...`

Outputs:

- eval run directory with:
  - `train_log.jsonl`
  - `summary.csv`, `summary.json`
  - `metadata.json`
  - `best_checkpoint.txt`
  - optional prediction JSONL files
