# learning_bias

Operator guide for learning and evaluating **decode-time token bias vectors** for LLMs, built on top of [lm-evaluation-harness](../README.md).

Supported approaches:

- **Closed-form** bias from confirmatory rollouts (matrix/vector math + optional smoothing)
- **Cluster-based** bias tying and aggregation
- **GRPO LoRA** fine-tuning (`train-lora`)
- **Checkpoint evaluation** on validation/test splits

Benchmarks include minerva_math, hendrycks_math, GSM8K, GPQA, AIME, IFEval, and HumanEval.

## Project layout

| Path | Role |
|------|------|
| `Kconfig` | All configurable options (designation-gated) |
| `Makefile` | Main entry points (`make <target>`) |
| `delta/` | Dataset building, bias computation, learning, evaluation scripts |
| `eval/` | Standalone utilities (e.g. dataset index manifest) |
| `configs/targets/` | Ready-to-run target config templates |
| `configs/lora_configs/` | LoRA/GRPO training configs |
| `dataset_splits/` | Train/valid/test YAML split definitions |
| `answer_token_clusters/` | Precomputed token-to-cluster maps |
| `scripts/` | Utilities (config verification, GPU sweep, etc.) |

Run all `make` commands from this directory (`cd learning_bias`).

---

## Installation

**Platform:** Linux with NVIDIA CUDA only.

From the repository root:

```bash
bash learning_bias/install_requirements.sh
```

If your default `python3` is older than 3.10, pin Python 3.11 for install and `make`:

```bash
PYTHON=python3.11 bash learning_bias/install_requirements.sh
cd learning_bias
PYTHON=python3.11 make print-config
```

Notes:

- The install script installs `lm_eval` editable with `[hf,math,ifeval]` and then `learning_bias/requirements.txt`.
- `jsonlines`, `pyyaml`, and `kconfiglib` are required for confirmatory targets.

---

## Configuration

This project uses **Kconfig** for run configuration. The `Makefile` connects targets to a config file via `LB_CONFIG_FILE`.

Core pattern:

1. Choose a template under `configs/targets/`.
2. Edit it interactively with `menuconfig`.
3. Run the target with the same `LB_CONFIG_FILE`.

```bash
make LB_CONFIG_FILE=configs/targets/evaluate.cfg menuconfig
make evaluate LB_CONFIG_FILE=configs/targets/evaluate.cfg
```

`menuconfig` launches the Kconfig TUI, writes resolved values into `LB_CONFIG_FILE`, and shows only options relevant to the selected **designation** (target mode).

The default designation is **`train-lora`**. `make defconfig` seeds `.config` from [`configs/default.config`](configs/default.config), which sets `CONFIG_DESIGNATION="train-lora"`. For any other target, start from a matching template under `configs/targets/` (or `configs/lora_configs/` for LoRA runs) rather than editing the default in place.

Many targets also accept command-line overrides (`make ... KEY=VALUE`).

Run `make help` for a quick target summary.

**Legacy config files:** `configs/targets/baseline.cfg` and `configs/targets/mass_matrix.cfg` are not wired to any Make target (`baseline` was removed; `mass_matrix.cfg` is an empty placeholder). For zero-bias evaluation, use [`configs/targets/evaluate.cfg`](configs/targets/evaluate.cfg) with `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y` (see [Baseline](#b-baseline-zero-bias) below). The standalone script `delta/run_baseline.py` is likewise unmaintained — prefer `make evaluate`.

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
make confirmatory-dataset LB_CONFIG_FILE=configs/targets/confirmatory_dataset.cfg
make ips_matrix          LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg
make exp-r-vector        LB_CONFIG_FILE=configs/targets/math_exp_r_vector.cfg
make log-bias            LB_CONFIG_FILE=configs/targets/log_bias.cfg
make evaluate LB_CONFIG_FILE=configs/targets/evaluate.cfg
make test LB_CONFIG_FILE=configs/targets/evaluate.cfg
```

**Alternative:** `calculate_bias_with_combined_reward_vector` computes closed-form bias in one step (skips separate `exp-r-vector` + `log-bias`); its `.pt` output works with `evaluate`.

**Optional utilities:** `sample-counts` (per-row IPS counts JSON), `laplacian-smoothed-log-bias` (graph-smoothed bias instead of or after `log-bias`), `transform-bias-by-cluster-visits` (cluster aggregation of a bias vector).

Model- and benchmark-specific templates live under `configs/targets/` (e.g. `math_*`, `qwen3_*`, `gemma_*`, `gpqa_*`, `gsm8k_*`).

### B. Baseline (zero bias)

The standalone `baseline` Make target and `baseline.cfg` designation were removed. Run the unmodified model via `evaluate` with `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y`:

- `y` + non-empty checkpoint path: run checkpoint-0 (zero bias) first, then evaluate the checkpoint
- `y` + empty path: run only checkpoint-0
- `n` + path: evaluate only the provided checkpoint

---

## Make target reference

Targets are grouped to match the [Makefile](Makefile) layout. Pass `LB_CONFIG_FILE=...` pointing at a template under `configs/targets/` (names often include the benchmark or model, e.g. `math_exp_r_vector.cfg`).

### Learning — datasets

#### `make confirmatory-dataset`

Generates confirmatory JSONL rows with model outputs and correctness fields.

- **Uses model:** yes
- **Output:** confirmatory JSONL + metadata/manifests

#### `make train-lora`

GRPO LoRA train/eval on train/valid/test YAML splits.

- Auto-uses multi-GPU `torchrun` when `DEVICE` resolves to multiple CUDA devices
- Token caps: `LORA_GRPO_MAX_COMPLETION_LENGTH` (train), `LORA_EVAL_MAX_NEW_TOKENS` (valid/test)

```bash
make train-lora TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/lora_configs/train_lora.cfg
make train-lora NO_TORCHRUN=1 LB_CONFIG_FILE=configs/lora_configs/math_lora.cfg
```

### Learning — confirmatory matrix/vector math

These targets read confirmatory JSONL and do **not** use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.

> **Validation masking (mandatory):** Every target in this section ignores rows whose problem key maps to the YAML `valid` split — the exclusion is not optional and cannot be disabled. `ips_matrix`, `sample-counts`, and `exp-r-vector` drop all `valid` rows; `calculate_bias_with_combined_reward_vector` keeps only `train` rows with `valid` explicitly subtracted (`train` minus `valid`). This keeps the validation set held out so it can be used cleanly by `evaluate`. Each target requires a split YAML path (`*_SPLIT_YAML_PATH`) and records the number of dropped rows (`rows_filtered_by_valid_split`) and the valid-key count in its `.metadata.json`. When chaining these targets, build `M` and the row vector from the **same** split YAML so their row filters match.

#### `make ips_matrix`

Computes sparse row-token mass matrix `M[i,y]` from confirmatory JSONL.

- Requires `IPS_MATRIX_SPLIT_YAML_PATH` (used to mask the `valid` split — rows in `valid` are always dropped)
- **Outputs:** `IPS_MATRIX_OUTPUT_PT_PATH` (`.pt`, sparse CSR), `<output_stem>.token_visit_counts.npz`, `.metadata.json`
- Prints `sum_sampled_positions` (`Σ_n |S_n|`) to stdout, with

  ```
  |S_n| = min(P, LenInTokens(rollout_n)),   Σ_n |S_n| = Σ_{n=1}^{N} |S_n|
  ```

  (`P` = sampled-positions cap from config; `N` = retained rows after valid-split exclusion.)

**Paper note:** `Σ_n |S_n|` generalizes the paper's `N · P` normalization. This target writes the unnormalized matrix M (it does not divide by `Σ_n |S_n|`). Dividing by `Σ_n |S_n|` is equivalent in log-space up to an additive constant; when tuning smoothing `k` from the paper, scale it as `Σ_n |S_n| · k`.

#### `make sample-counts`

Computes per-row effective IPS sample counts `|S_n| = min(P, len_in_tokens(rollout_n))`.

- Requires `SAMPLE_COUNTS_SPLIT_YAML_PATH` (used to mask the `valid` split — rows in `valid` are always dropped)
- **Output:** `SAMPLE_COUNTS_OUTPUT_JSON_PATH` with `p_n`, `p_total`, `num_rows_matrix_n`
- **Note:** `ips_matrix` also prints aggregate `sum_sampled_positions` (`Σ_n |S_n|`). Use `sample-counts` when you need the full per-row `p_n` array.

#### `make exp-r-vector`

Computes per-row vector `v[i]` from confirmatory JSONL (`delta/exp_r_vector.py`). Select one formula in Kconfig under **Reward mode**; the `.pt` output stores row values directly (for log-form modes, `v[i] = exp(r_i)`).

| Kconfig mode | Row value `v[i]` |
|--------------|------------------|
| `length_gap` | `T - LenInTokens(y_i)` |
| `tcorr_plus_lambda_length_gap` | `corr(y_i) + λ · (T - LenInTokens(y_i))` |
| `t_over_length` | `T / LenInTokens(y_i)` |
| `exp_corr` | `exp(corr(y_i))` with binary corr ∈ {0, 1} |
| `corr_binary` | `corr(y_i)` (binary 0/1) |

- Requires `ROW_LEN_SPLIT_YAML_PATH` (used to mask the `valid` split — rows in `valid` are always dropped)
- **Output:** `ROW_LEN_OUTPUT_PT_PATH` (`.pt`) + `.metadata.json`

#### `make calculate_bias_with_combined_reward_vector`

Single-step closed-form bias on the YAML `train` subset with the `valid` split masked out (keeps `train` minus `valid`); alternative to `exp-r-vector` → `log-bias`:

- `z_i = accuracy(y_i) · (T / LenInTokens(y_i))^ω`
- `delta = ln(K + z @ M)` (component-wise)

Requires `COMBINED_BIAS_INPUT_JSONL_PATH`, `COMBINED_BIAS_SPLIT_YAML_PATH` (defining both `train` and `valid`), `COMBINED_BIAS_MATRIX_PT_PATH`. Matrix `M` must be built with the same row filter (same split YAML), so its rows also exclude `valid`. Output `.pt` is accepted directly by `evaluate`.

### Learning — transforms

These targets do **not** use `MODEL_NAME_OR_PATH` or `MODEL_BACKEND`.

#### `make log-bias`

```
scaled  = vector^(1/tau)     (component-wise)
product = scaled @ matrix
output  = ln(K + product)
```

Typical inputs: row vector from `exp-r-vector`, IPS matrix from `ips_matrix`. Supports dense or sparse CSR matrices; multi-GPU when `DEVICES` is set.

```bash
make log-bias LB_CONFIG_FILE=configs/targets/log_bias.cfg
make log-bias VECTOR_PT=... MATRIX_PT=... TAU=0.7 K=0.0 OUTPUT_PT=... DEVICES=cuda:0,cuda:1 DTYPE=float32 CHUNK_COLS=0
```

**Output:** `OUTPUT_PT` (`.pt` vector) + `.metadata.json`

#### `make laplacian-smoothed-log-bias`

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
make laplacian-smoothed-log-bias \
  LB_CONFIG_FILE=configs/targets/laplacian_smoothed_log_bias.cfg
make laplacian-smoothed-log-bias \
  VECTOR_PT=... MATRIX_PT=... TAU=0.7 LAMBDA=0.1 \
  C_MODE=sqrt_token_count TOP_R=128 OUTPUT_PT=...
```

**Output:** `OUTPUT_PT` (`.pt` smoothed bias vector) + `.metadata.json`

#### `make transform-bias-by-cluster-visits`

Optional post-processing: aggregates a token bias vector into cluster-level statistics using token visit counts and token-to-cluster mapping.

- **Inputs:** token visit counts NPZ (from `ips_matrix`), token-to-cluster NPY, input bias `.pt`
- **Optional outputs:** `OUTPUT_BIAS_PT=...`, `OUTPUT_JSON=...`, `OUTPUT_CSV=...`
- Always prints JSON summary to stdout; output `.pt` is accepted by `evaluate`

### Cluster builders

#### `make build-clusters`

Builds answer-token clusters from corpus statistics on the YAML `cluster` subset.

- Generates answers, builds unique answer-token corpus, embeds strings, fits KMeans, assigns all vocab tokens to nearest centroid
- **Outputs:** `token_to_cluster.npy`, cluster metadata/metrics, run artifacts

#### `make build-vocab-embedding-clusters`

Clusters model token embeddings directly (optional PCA / K-sweep).

### Checkpoint evaluation

#### `make evaluate`

Evaluates one checkpoint on a configured split. Accepted `.pt` inputs:

- `log-bias` or `laplacian-smoothed-log-bias` output
- `calculate_bias_with_combined_reward_vector` output
- `transform-bias-by-cluster-visits` output
- LoRA adapter checkpoint directory

Runtime overrides: `CHECKPOINT=...`, `SPLIT=...`, `BATCH_SIZE=...`, `WORKER_CHUNK_SIZE=...`

Performance tuning (multi-GPU):

1. Increase `BATCH_SIZE` until VRAM limits
2. Keep `WORKER_CHUNK_SIZE=0` (auto), then try multiples of `BATCH_SIZE`

Automated sweep:

```bash
python scripts/sweep_evaluate_gpu.py \
  --config-file configs/targets/evaluate.cfg \
  --batch-sizes 8,12,16,24 --chunk-sizes 0,1,2,4
```

**Outputs:** eval run dir with `train_log.jsonl`, `summary.csv`, `summary.json`, `metadata.json`, `best_checkpoint.txt`, optional prediction JSONL

#### `make test`

Evaluates the best checkpoint on the configured test subset.

---

## Shared concepts

### Benchmarks and splits

Split YAML files live under `dataset_splits/`:

- `hendrycks_math_train_valid_test.yaml`
- `gsm8k_train_valid_test.yaml`
- `gpqa_train_valid_test.yaml`

GPQA and some models are gated on HuggingFace — accept dataset terms and run `huggingface-cli login` before jobs that need them.

AIME is supported via split YAML with multi-variant entries (`aime`, `aime24`, `aime25`); set `CONFIG_SPLIT_YAML_PATH` in menuconfig. AIME prompting and scoring use lm-eval built-in task templates and `lm_eval.tasks.aime.utils.process_results`.

All indices are **0-based** into the deterministic dataset manifest. Build the manifest to inspect problem-to-index mapping:

```bash
python3 eval/dataset_index_manifest.py --task minerva_math --split test
```

Index lists (`CONFIG_CP_EVAL_VAL_INDICES`, `CONFIG_TEST_INDICES`) are comma-separated (e.g. `"0,3,7,18,22,41"`). Negative, duplicate, and out-of-range indices are rejected.

**Validation set is held out during bias construction.** The closed-form math targets — `ips_matrix`, `sample-counts`, `exp-r-vector`, and `calculate_bias_with_combined_reward_vector` — always mask rows belonging to the YAML `valid` split (by problem key) and cannot be configured to include them. This guarantees the bias vector is never fit on validation data, so the held-out `valid` split stays clean for `evaluate`. See [Learning — confirmatory matrix/vector math](#learning--confirmatory-matrixvector-math) for per-target details.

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
| OOM | Lower batch size or max generation length |

Useful commands:

```bash
make help
make print-config
make verify-config
```

For general lm-evaluation-harness usage (backends, tasks, CLI), see the [repository README](../README.md).
