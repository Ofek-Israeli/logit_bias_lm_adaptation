# delta/ -- Delta Learning, Encoder Learning, REINFORCE, and Evaluation

Operator guide for learning decode-time token biases and evaluating checkpoints.

## Quick Start

```bash
cd learning_bias
make defconfig
make menuconfig       # Configure model, indices, reward mode, etc.
make print-config     # Verify configuration
make build_counterfactual_dataset # Materialize counterfactual tuples (paper z-first mode)
make learn-deltas     # Learn delta vector via MC estimation
make eval-closed-form-cp # Evaluate one checkpoint on validation subset
make test             # Test best checkpoint on test subset
```

## GPQA Benchmark

`learning_bias` now supports GPQA via split YAML. A ready-to-use split file is:

- `learning_bias/gpqa_train_valid_test.yaml`

Use it by setting:

```bash
make LB_CONFIG_FILE=configs/targets/learn_deltas.cfg menuconfig
# Set:
#   CONFIG_SPLIT_YAML_PATH="gpqa_train_valid_test.yaml"
```

Important: GPQA is a gated HF dataset (`Idavidrein/gpqa`).
Accept terms on HF and login (`huggingface-cli login`) before running GPQA jobs.

## AIME Benchmark

`learning_bias` now supports AIME via split YAML with multi-variant entries. A ready-to-use
split file is:

- `learning_bias/aime_train_valid_test.yaml`

Use it by setting:

```bash
make LB_CONFIG_FILE=configs/targets/learn_deltas.cfg menuconfig
# Set:
#   CONFIG_SPLIT_YAML_PATH="aime_train_valid_test.yaml"
```

Supported AIME variants in YAML:

- `aime` (`gneubig/aime-1983-2024`)
- `aime24` (`Maxwell-Jia/AIME_2024`)
- `aime25` (`math-ai/aime25`)

For AIME, prompting and stop strings use lm-eval built-in task templates
(`lm_eval/tasks/aime/*.yaml`) and correctness uses lm-eval built-in
`lm_eval.tasks.aime.utils.process_results`.

## Learning Targets

### `make learn-deltas`

Computes a full-vocabulary token-wise Monte Carlo estimate:

```
estimate[a] = (1/tau) * (1/N) * sum_i( (1/M) * sum_m( r(h_{i,m}, a, y_>^{i,m}) ) )
```

for **every token** `a` in `{0, ..., |V|-1}`, where:

- `tau` = `CONFIG_DELTA_TAU`
- `N` = number of examples from `CONFIG_TEST_INDICES` (not independently configurable)
- Sampled positions per trajectory = `CONFIG_DELTA_NUM_SAMPLED_POSITIONS` (0 = all)
- `r(...)` uses the Reward mode choice (CONFIG_REWARD_MODE_CORRECTNESS / CONFIG_REWARD_MODE_CORRECTNESS_LENGTH)
- `max_length` = `CONFIG_DELTA_MAX_LENGTH` (generation cap AND reward denominator)

Contexts are advanced by appending the token the model would have sampled
under the active decoding settings (not by oracle or forced token).

`CONFIG_VAL_NUM_CHECKPOINTS` evenly-spaced checkpoints are distributed across the run's upper-bound total reward evaluations.

#### Direct logZ estimator (`CONFIG_DELTA_LOGZ_ENABLE=y`)

When enabled, the same M continuations used for the Q/tau estimator are also
used to compute a second bias via:

```
logZ[a] = (1/N) * sum_i log( (1/M) * sum_m exp(r_m / tau) )
```

The reward-to-Z mapping is fixed as `z = exp(r/tau)` throughout the codebase
(`tau` remains configurable via `CONFIG_DELTA_TAU`); there is no separate
formula toggle.

Optional **bias correction** for the inner per-row logZ estimate (`CONFIG_DELTA_LOGZ_BIAS_CORRECTION`):

- `n` (default): inner arithmetic `log(mean(exp(r/tau)))`.
- `y`: applies the delta-method correction to the same inner estimate:

```
ell_bc = log(Wbar) + s^2 / (2 * M * Wbar^2)
W_m = exp(r_m / tau), Wbar = mean(W), s^2 = sample_variance(W)
```

For numerical stability, the corrected mode is computed from stabilized
quantities equivalent to `W` (without changing the estimator definition).
If `M < 2`, corrected mode falls back to the original stabilized quantity
for that row.

This differs from the standard `(1/tau) * mean(r)` because
`log E[exp(r/tau)] >= (1/tau) E[r]` by Jensen's inequality. Checkpoints
persist all three representations when available (`z`, `logz`, and
`delta`; with `delta_logz` kept for compatibility), and validation can
compare heads side-by-side without additional rollouts.

#### Paper z-first pipeline (`CONFIG_DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST=y`)

`build_counterfactual_dataset` sampling behavior is pipeline-mode-gated:

- Legacy (`CONFIG_DELTA_LOGZ_PIPELINE_MODE_LEGACY=y`): keeps historical
  behavior with random fixed-token candidates and greedy prefix/continuation
  generation.
- Paper z-first (`CONFIG_DELTA_LOGZ_PIPELINE_MODE_PAPER_Z_FIRST=y`): enables
  temperature-controlled sampling with:
  - `CONFIG_DELTA_PAPER_TRAJECTORY_TEMPERATURE` (default `0.7`) for trajectory
    generation (which defines prefixes),
  - `CONFIG_DELTA_PAPER_CONTINUATION_TEMPERATURE` (default `0.7`) for
    continuation generation,
  - `CONFIG_DELTA_PAPER_FIXED_TOKEN_TEMPERATURE` (default `1.0`) for sampling
    fixed middle tokens from model next-token probabilities (without
    replacement).
  In this paper mode, `CONFIG_DELTA_NUM_CANDIDATE_TOKENS` must be `> 0`.

When paper z-first mode is enabled:

- Stage A (`make build_counterfactual_dataset`): persist tuple rows in
  `counterfactual_dataset/examples.jsonl` with required fields
  (`prompt_text`, `prompt_token_ids`, `prefix_text`, `prefix_token_ids`,
  `sampled_token_text`, `sampled_token_id`, `suffix_text`, `suffix_token_ids`,
  `corrected`, `length`, `reward`, and reward component fields).
  This JSONL schema is fixed (no save-text/save-token-id format toggles).
  Dataset generation auto-enables per-GPU worker parallelism when `DEVICE`
  lists more than one effective CUDA device.
- Stage B/C: aggregate raw `sum_z` and `count_z` from saved tuples, then
  materialize `Z_raw(y)=S(y)/C(y)` for observed tokens.
- Stage D/E: optional cluster/FFN paths and explicit `Z -> logZ -> centered delta`
  postprocessing.
- Unseen-token handling is paper-faithful (`zero_delta`): tokens with `C(y)=0`
  are excluded from centering and forced to `delta(y)=0`.

When cluster-tied is also active, both Q/tau and logZ are independently
cluster-aggregated, yielding up to 4 curves on the same validation plot
(raw-Q, raw-logZ, cluster-Q, cluster-logZ), or 5 with FFN-Q.

### `make reinforce-deltas`

REINFORCE gradient ascent for a global logit-bias vector delta:
- Policy: `p_delta(y_t|h_t) = softmax(logits(h_t) + delta)[y_t]`
- Gradient: exact REINFORCE estimator over B prompts x N trajectories
- Update: `delta <- delta + eta * grad_hat`
- Training plots maintained during training (TeX + PDF)

### Encoder (FFN) integration

When `CONFIG_ENCODER_ENABLE=y`, both `learn-deltas` and `reinforce-deltas`
automatically train a PCA+FFN encoder at each checkpoint. The FFN is trained
to convergence on the current raw delta vector. Both raw-delta and FFN-delta
validation metrics are plotted on the same diagram.

## Checkpoint Evaluation

### `make eval-closed-form-cp`

Evaluates the checkpoint selected by `CONFIG_EVAL_CF_CHECKPOINT_PATH`, unless
`CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=y` with a non-empty path: then only the
zero-bias (checkpoint-0) validation pass runs and the path is not loaded.
Supports Q/log(z) head selection plus raw/cluster/FFN modes.

Performance knobs for multi-GPU evaluation:
- `CONFIG_EVAL_CF_BATCH_SIZE` (default `8`): per-GPU generation batch size.
- `CONFIG_EVAL_CF_WORKER_CHUNK_SIZE` (default `0`): number of problems per worker task (`0` = auto).

Runtime overrides from Make:
```bash
make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg \
  eval-closed-form-cp BATCH_SIZE=16 WORKER_CHUNK_SIZE=0
```

Recommended tuning order:
1. Increase `BATCH_SIZE` until you approach VRAM limits.
2. Keep `WORKER_CHUNK_SIZE=0` first (auto), then try `BATCH_SIZE*1`, `BATCH_SIZE*2`, `BATCH_SIZE*4`.

Automated sweep:
```bash
python scripts/sweep_eval_closed_form_gpu.py \
  --config-file configs/targets/eval_closed_form_cp.cfg \
  --batch-sizes 8,12,16,24 \
  --chunk-sizes 0,1,2,4
```
The script stores `examples/sec` and `tokens/sec` in a CSV and prints the best setting.

### `make transform_vector_matrix_with_tau`

Computes:
- `scaled = vector ** (1 / tau)` (component-wise)
- `product = scaled @ matrix` (left matmul)
- `output = ln(k + product)` (component-wise, with `k` defaulting to `0.0`)

Expected shapes:
- `vector`: `[N]`
- `matrix`: `[N, M]` (dense or sparse CSR)
- `output`: `[M]`

Example with GSM8K row-length vector and row-token-mass matrix:
```bash
make transform_vector_matrix_with_tau \
  VECTOR_PT=/workspace/ofek-lm-evaluation-harness/learning_bias/outputs/row_lengths/gsm8k/gsm8k_row_length_vector_t512.pt \
  MATRIX_PT=/workspace/ofek-lm-evaluation-harness/learning_bias/outputs/row_token_mass/gsm8k/gsm8k_row_token_mass_256_sampled.pt \
  TAU=0.7 \
  K=0.0 \
  DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
  DTYPE=float32 \
  CHUNK_COLS=0
```

Notes:
- If `DEVICES` is omitted, the script defaults to all visible CUDA devices.
- For dense matrices, `CHUNK_COLS` can reduce peak memory by processing output columns in blocks.
- A sibling metadata file is written next to output (`*.metadata.json`).

### `make transform_laplacian_smoothing`

Computes Laplacian-smoothed bias from a vector `v` and token-incidence matrix `M`:

- `scaled = v ** (1 / tau)`
- `z = scaled @ M`
- `delta_raw = ln(eps + z)`, then center: `delta_raw -= mean(delta_raw)`
- `W = M^T M`, symmetrized as `(W + W^T)/2`
- Solve `(C + lambda * L) delta = C * delta_raw` where `L = D - W`
- Center final output: `delta -= mean(delta)`

Confidence modes (`C = diag(c)`):
- `all_ones`: `c[y] = 1`
- `sqrt_token_count`: `c[y] = sqrt(N(y))` using non-zero column incidence count from `M`

Optional graph sparsification:
- `TOP_R=0` keeps all neighbors.
- `TOP_R>0` keeps top-`r` neighbors per token row in `W` by absolute weight.

Example:
```bash
make transform_laplacian_smoothing \
  VECTOR_PT=/workspace/ofek-lm-evaluation-harness/learning_bias/outputs/row_lengths/gsm8k/gsm8k_row_length_vector_t512.pt \
  MATRIX_PT=/workspace/ofek-lm-evaluation-harness/learning_bias/outputs/row_token_mass/gsm8k/gsm8k_row_token_mass_256_sampled.pt \
  TAU=0.7 \
  LAMBDA=0.1 \
  C_MODE=sqrt_token_count \
  TOP_R=128 \
  EPS=1e-8 \
  MAX_ITERS=500 \
  RTOL=1e-6 \
  ATOL=1e-8 \
  DEVICES=cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7 \
  DTYPE=float64
```

Notes:
- Dense or sparse CSR `M` is supported.
- Solver is conjugate gradient; when `DEVICES` lists multiple CUDA devices, CG matvec is row-sharded across devices.
- Metadata includes convergence stats plus per-device participation/timing for multi-GPU runs.
- A sibling metadata file is written next to output (`*.metadata.json`).

### `make eval-reinforce-cp`

Evaluates a comma-separated list of checkpoints from
`CONFIG_EVAL_RF_CHECKPOINT_PATHS`, writes per-checkpoint metrics,
and updates plots online during the run.

### `make test`

Evaluates the best checkpoint on the configured test subset.

## Index Conventions

- All indices are **0-based** into the deterministic dataset manifest
- `CONFIG_CP_EVAL_VAL_INDICES` and `CONFIG_TEST_INDICES` are **comma-separated**
- Example: `"0,3,7,18,22,41"` selects those 6 problems
- Negative indices are rejected
- Duplicate indices are rejected
- Out-of-range indices fail with a clear error

Build the manifest to inspect which problems correspond to which indices:

```bash
python3 eval/dataset_index_manifest.py --task minerva_math --split test
```

## Reward Modes

Two modes, configured via the "Reward mode" choice in menuconfig:

1. `correctness` -- binary 0/1
   - All supported benchmarks route through lm-eval built-ins (task filters/metrics and normalization helpers), including `minerva_math`, `hendrycks_math`, `gpqa`, `gsm8k`, `aime`, `ifeval`, and `humaneval*`.
   - Hendrycks-MATH extraction policy is centralized in `reward.py`: apply lm-eval stop-string behavior (`until: ["Problem:"]`), take the **last non-nested `$...$`** span from model output as final answer (fallback: full text if none), then compare with lm-eval Hendrycks normalization/equivalence (`is_equiv`/`strip_string`) against the gold final boxed answer.
   - Unknown/missing benchmark labels fail fast instead of silently falling back.
2. `correctness - length/max_length` -- correctness minus generated tokens / max_length

`length` = number of generated output tokens.
`max_length` = `CONFIG_DELTA_MAX_LENGTH`, used both as generation cap and reward denominator.

## vLLM Processor Path

`make eval-reinforce-cp` and `make test` can compile learned deltas into a logits processor when applicable.
Each run writes a `vllm_processor_verification.json` proving the processor is
active and numerically correct. If verification fails, the run aborts.

Changing the vLLM version (`CONFIG_VLLM_VERSION_PIN`) requires re-validating
the processor adapter.

## vLLM Backend (Generation)

Model loading now supports a backend selector:

- `CONFIG_MODEL_BACKEND="transformers"` (default)
- `CONFIG_MODEL_BACKEND="vllm"`

When `vllm` is selected, configure:

- `CONFIG_VLLM_BASE_URL` (for example `http://127.0.0.1:8000/v1`)
- `CONFIG_VLLM_SERVED_MODEL_NAME` (optional; defaults to `MODEL_NAME_OR_PATH`)
- `CONFIG_VLLM_API_KEY` (optional)

Generation runs will use the vLLM endpoint where supported, while forward-logits
paths and unsupported generation options transparently fall back to transformers.
For an example target config, see:
`learning_bias/configs/targets/ministral3_3b_build_confirmatory_dataset.cfg`.

## Mistral-7B Runtime (Transformers Primary)

Recommended default for `mistralai/Mistral-7B-Instruct-v0.3` is:

- `CONFIG_MODEL_BACKEND="transformers"`
- `CONFIG_TRUST_REMOTE_CODE=n` (enable only if your local stack requires it)

Suggested Hendrycks-MATH closed-form flow:

1. Build confirmatory dataset:
   `make build_confirmatory_dataset LB_CONFIG_FILE=configs/targets/mistral7b_build_confirmatory_dataset.cfg`
2. Build row token mass:
   `make calculate_row_token_mass_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/mistral7b_calculate_row_token_mass_from_confirmatory_dataset.cfg`
3. Build row length vector:
   `make calculate_row_length_vector_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/mistral7b_calculate_row_length_vector_from_confirmatory_dataset.cfg`
4. Transform with tau (vector+matrix):
   `make transform_vector_matrix_with_tau VECTOR_PT=... MATRIX_PT=... TAU=0.35 OUTPUT_PT=...`
5. Evaluate closed-form checkpoint:
   `make eval_closed_form_cp LB_CONFIG_FILE=configs/targets/mistral7b_eval_closed_form_cp.cfg`

## Reproducibility

- Save `.config` snapshots with every run (automatic)
- Save resolved index lists in run metadata (automatic)
- Pin the lm-eval harness commit
- Record model revision if using HuggingFace
- Keep task/split/indexing logic stable across comparisons
