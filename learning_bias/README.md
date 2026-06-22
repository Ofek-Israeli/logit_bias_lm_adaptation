# learning_bias

Operator guide for learning and evaluating **decode-time token bias vectors** for LLMs, built on top of [lm-evaluation-harness](../README.md).
## Project layout

| Path | Role |
|------|------|
| `Kconfig` | All configurable options (designation-gated) |
| `Makefile` | Main entry points (`make <target>`) |
| `delta/` | Dataset building, bias computation, learning, evaluation scripts |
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

**Legacy config files:** `configs/targets/baseline.cfg` and `configs/targets/mass_matrix.cfg` are not wired to any Make target (`baseline` was removed; `mass_matrix.cfg` is an empty placeholder). For zero-bias evaluation, use [`configs/targets/evaluate.cfg`](configs/targets/evaluate.cfg) with `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y` (see **evaluate** below). The standalone script `delta/run_baseline.py` is likewise unmaintained — prefer `make evaluate`.

| Target | Description |
|--------|-------------|
| `make defconfig` | Create `.config` from `configs/default.config` if missing |
| `make menuconfig` | Interactive Kconfig editor (use with `LB_CONFIG_FILE=...`) |
| `make olddefconfig` | Apply defaults to unset symbols in an existing config |
| `make print-config` | Print all resolved config values |
| `make verify-config` | Validate config propagation |

---

## Make targets

Pass `LB_CONFIG_FILE=configs/targets/<name>.cfg` (e.g. `math_exp_r_vector.cfg`; variants include `math_*`, `qwen3_*`, `gemma_*`, `gpqa_*`, `gsm8k_*`). Example confirmatory pipeline:

```bash
make confirmatory-dataset LB_CONFIG_FILE=configs/targets/confirmatory_dataset.cfg
make ips_matrix          LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg
make exp-r-vector        LB_CONFIG_FILE=configs/targets/math_exp_r_vector.cfg
make log-bias            LB_CONFIG_FILE=configs/targets/log_bias.cfg
make evaluate            LB_CONFIG_FILE=configs/targets/evaluate.cfg
make test                LB_CONFIG_FILE=configs/targets/evaluate.cfg
```

### `make confirmatory-dataset`

Generates confirmatory JSONL rows with model outputs and correctness fields.

- **Uses model:** yes
- **Output:** confirmatory JSONL + metadata/manifests
- **Optional decode-time bias:** set `CONFIRMATORY_DATASET_BIAS_PT_PATH` to a 1D `.pt` vector (plain tensor or a dict with a `delta`/`bias` key) to generate from a biased policy. The vector is added to the model logits at each decode step; shorter vectors are zero-padded to vocab size. Leave empty for unbiased generation (default). The metadata records `bias_pt_path` and `biased_generation`.

### `make ips_matrix`

Computes sparse row-token mass matrix `M[i,y]` from confirmatory JSONL.

- Requires `IPS_MATRIX_SPLIT_YAML_PATH`
- **Outputs:** `IPS_MATRIX_OUTPUT_PT_PATH` (`.pt`, sparse CSR), `<output_stem>.token_visit_counts.npz`, `.metadata.json`
- Prints `sum_sampled_positions` (`Σ_n |S_n|`) to stdout, with

  ```
  |S_n| = min(P, LenInTokens(rollout_n)),   Σ_n |S_n| = Σ_{n=1}^{N} |S_n|
  ```

  (`P` = sampled-positions cap from config; `N` = retained rows.)

**Paper note:** `Σ_n |S_n|` generalizes the paper's `N · P` normalization. This target writes the unnormalized matrix M (it does not divide by `Σ_n |S_n|`). Dividing by `Σ_n |S_n|` is equivalent in log-space up to an additive constant; when tuning smoothing `k` from the paper, scale it as `Σ_n |S_n| · k`.

### `make exp-r-vector`

Computes per-row vector `v[i]` from confirmatory JSONL (`delta/exp_r_vector.py`). Select one formula in Kconfig under **Reward mode**; the `.pt` output stores row values directly (for log-form modes, `v[i] = exp(r_i)`).

| Kconfig mode    | Row value `v[i]`                           |
|-----------------|--------------------------------------------|
| `length_gap`    | `T - LenInTokens(y_i)`                     |
| `t_over_length` | `T / LenInTokens(y_i)`                     |
| `exp_corr`      | `exp(corr(y_i))` with binary corr ∈ {0, 1} |
| `corr_binary`   | `corr(y_i)` (binary 0/1)                   |

- Requires `ROW_LEN_SPLIT_YAML_PATH`
- **Output:** `ROW_LEN_OUTPUT_PT_PATH` (`.pt`) + `.metadata.json`


### `make log-bias`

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

### `make laplacian-smoothed-log-bias`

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

### `make logprob-shift`

Computes a per-token **bias-induced log-probability shift** vector from a confirmatory JSONL and a bias vector (`delta/logprob_shift.py`). For each retained rollout `k` it samples `|T_k| = min(len(rollout_k), P)` positions. At each sampled position `t` it looks only at the **realized token** `y_t` that actually occupies that position and measures how the bias changes its next-token log-probability:

```
Delta_{k,t} = log q_b(y_t | h_{k,t}) − log p_0(y_t | h_{k,t})
```

where `q_b = softmax(z + bias)`, `p_0 = softmax(z)`, and `z` are the base-model logits at history `h_{k,t}`. The output is a per-token mean over occurrences:

```
S_hat[a] = mean of Delta_{k,t} over all sampled positions where y_t == a
```

Tokens never realized at a sampled position are left at `0`. (The per-token log-probability still uses the full-vocabulary `log_softmax`, so the partition term is included; only the realized token's entry is kept.)

- Requires `LOGPROB_SHIFT_SPLIT_YAML_PATH`; rows mapped to the YAML `valid` subset are always excluded.
- Bias input accepts a 1D tensor or a dict with a `delta`/`bias` key; vectors shorter than the model vocab are zero-padded, longer vectors are rejected.
- Multi-GPU when `DEVICES` (or `LOGPROB_SHIFT_DEVICES`) lists several CUDA devices; emits per-worker progress logs. `POSITION_CHUNK>0` bounds peak memory by slicing the full-vocab log-softmax over sampled positions.

```bash
make logprob-shift LB_CONFIG_FILE=configs/targets/math_logprob_shift.cfg
make logprob-shift INPUT=... BIAS_PT=... OUTPUT_PT=... S=128 DEVICES=cuda:0,cuda:1 BATCH_SIZE=4 DTYPE=float16
```

**Output:** `LOGPROB_SHIFT_OUTPUT_PT_PATH` (`.pt`, 1D `[vocab_size]` float32 vector) + `.metadata.json`.

### `make bias-advantage`

Computes a per-token **bias advantage** vector `R(y)` from a confirmatory JSONL and a bias vector `delta_hat` (`delta/bias_advantage.py`). For each retained rollout it samples `|T_k| = min(len(rollout_k), P)` positions. At each sampled position with history `h` and realized token `y_t`, the per-context scalar is the expected bias under the **base** policy:

```
m(h) = < softmax(z(h)), delta_hat >
```

(the bias is NOT added to the logits). Averaging `m(h)` over the contexts where token `y` is the realized next token gives `bar_m(y)`, and:

```
R(y) = delta_hat(y) - bar_m(y)     (tokens realized at >= 1 sampled position)
R(y) = delta_hat(y)                (tokens never realized; no centering term)
```

- Requires `BIAS_ADVANTAGE_SPLIT_YAML_PATH`; rows mapped to the YAML `valid` subset are always excluded.
- Bias input accepts a 1D tensor or a dict with a `delta`/`bias` key; vectors shorter than the model vocab are zero-padded, longer vectors are rejected.
- Multi-GPU when `DEVICES` (or `BIAS_ADVANTAGE_DEVICES`) lists several CUDA devices; emits per-worker progress logs. `POSITION_CHUNK>0` bounds peak memory by slicing the full-vocab softmax over sampled positions.

```bash
make bias-advantage LB_CONFIG_FILE=configs/targets/math_bias_advantage.cfg
make bias-advantage INPUT=... BIAS_PT=... OUTPUT_PT=... S=128 DEVICES=cuda:0,cuda:1 BATCH_SIZE=8 DTYPE=float16
```

**Output:** `BIAS_ADVANTAGE_OUTPUT_PT_PATH` (`.pt`, 1D `[vocab_size]` float32 vector) + `.metadata.json`.

### `make relative-intervention-score`

Computes a per-token **relative intervention score** vector via a configurable pairwise `phi` over the approximate pairwise advantage `delta_hat[y] - delta_hat[a]` (`delta/relative_intervention_score.py`):

```
S_phi[y] = E_{contexts, A ~ nu}[ phi(delta_hat[y] - delta_hat[A]) ]
         = sum_a ref_weight[a] * phi(delta_hat[y] - delta_hat[a])
```

where `ref_weight` is the averaged **base-policy** competitor distribution over the sampled confirmatory contexts:

```
ref_weight[a] = (1 / sum_i |T_i|) * sum_{i,t} nu_{i,t}(a)
```

The pairwise advantage `delta_hat[y] - delta_hat[a]` comes from the fixed-bias approximation of the KL-regularized optimum, where the per-context normalizer cancels.

**phi modes** (`PHI_FUNCTION`, default `identity`):

- `identity`: `phi(u) = u`. Reduces to the original score `S[y] = delta_hat[y] - c_rel` with `c_rel = <ref_weight, delta_hat>` (backward-compatible).
- `sign`: `phi(u) = sign(u)`. Rank-style relative promotion `P(delta_hat[y] > delta_hat[A]) - P(delta_hat[y] < delta_hat[A])`; ties contribute zero.
- `tanh`: `phi(u) = tanh(u / gamma)`. Smooth rank-style promotion; `gamma = PHI_GAMMA` (default `0.01`, must be `> 0`).

For each retained rollout it samples `|T_i| = min(len(rollout_i), P)` positions and runs the base model to get next-token logits `z` at each context `h`.

- The confirmatory dataset only **supplies contexts**; it may have been generated under `pi_0` or `pi_delta` (the target does not assume which).
- The reference set `K_h` and weights `nu_h` are always computed from the **base-model logits** `z`:
  - `full_vocab`: `K_h` = full vocab, `nu_h = softmax(z)`.
  - `top_k`: `K_h` = top-k tokens under `softmax(z)`, renormalized on that set.
  - `nucleus`: `K_h` = smallest highest-probability set with cumulative base probability `>= top_p`, renormalized.
- Every vocabulary coordinate is filled (`[vocab_size]` output) for all phi modes.
- Requires `REL_INTERVENTION_SCORE_SPLIT_YAML_PATH`; rows mapped to the YAML `valid` subset are always excluded.
- Bias input accepts a 1D tensor or a dict with a `delta`/`bias` key; vectors shorter than the model vocab are zero-padded, longer vectors are rejected.
- Multi-GPU when `DEVICES` (or `REL_INTERVENTION_SCORE_DEVICES`) lists several CUDA devices; emits per-worker progress logs. `POSITION_CHUNK>0` bounds peak memory by slicing the reference-set softmax over sampled positions (and the `tanh` vocabulary chunk).

```bash
make relative-intervention-score LB_CONFIG_FILE=configs/targets/math_relative_intervention_score.cfg
make relative-intervention-score INPUT=... BIAS_PT=... OUTPUT_PT=... S=128 PHI_FUNCTION=sign REFERENCE_SET_MODE=top_k TOP_K=50 SPLIT_YAML=... DEVICES=cuda:0,cuda:1 BATCH_SIZE=8 DTYPE=float16
make relative-intervention-score ... PHI_FUNCTION=tanh PHI_GAMMA=0.01
```

**Output:** `REL_INTERVENTION_SCORE_OUTPUT_PT_PATH` (`.pt`, 1D `[vocab_size]` float32 vector) + `.metadata.json` (includes `phi_function`, `phi_gamma`, `c_rel` (null for `sign`/`tanh`), `reference_weight_sum`, `num_nonzero_reference_tokens`, `score_min/max/mean`, `score_num_positive/negative/zero`, `reference_set_mode`, `top_k`, `top_p`, `total_sampled_positions`).

### `make win-intervention-score`

Computes a per-token **one-sided win-mass** intervention score (`delta/win_intervention_score.py`) measuring how often the KL-derived pairwise advantage `delta_hat[y] - delta_hat[A]` is positive against plausible competitors `A` drawn from the averaged base-policy reference distribution:

```
indicator: S_win[y]     = E_{contexts, A~nu}[ 1{delta_hat[y] > delta_hat[A]} ]
sigmoid:   S_softwin[y] = E_{contexts, A~nu}[ sigmoid((delta_hat[y] - delta_hat[A]) / gamma) ]
```

with the averaged competitor distribution `ref_weight[a] = (1 / total_sampled_positions) * sum_{i,t} nu_{i,t}(a)`.

**KL derivation.** From KL-regularized RL, `pi_tau^*(y | x, y_<t) prop pi_0(y | x, y_<t) * Z(x, y_<t, y)`, so the KL-optimal pairwise log-odds improvement of `y` over `a` is `log Z(x, y_<t, y) - log Z(x, y_<t, a)`. Under the fixed-bias approximation `log Z(x, y_<t, y) ~ delta_hat[y] + c(x, y_<t)`, the context constant cancels, giving `pairwise_advantage(y, a) ~ delta_hat[y] - delta_hat[a]`. The win score is the competitor mass for which this advantage is positive.

- This is **one-sided win mass** (it does NOT subtract losses); values are in `[0, 1]`. Indicator ties contribute `0`; sigmoid ties contribute `0.5`.
- The confirmatory dataset only **supplies contexts**; it may have been generated under `pi_0` or `pi_delta`.
- The reference set `K_h` and weights `nu_h` are always computed from the **base-model logits** `z`: `full_vocab` (`nu_h = softmax(z)`), `top_k`, or `nucleus` (each restricted and renormalized).
- `WIN_FUNCTION`: `indicator` or `sigmoid` (`SIGMOID_GAMMA`). The indicator score uses sorted cumulative reference weights (no `[V, V]` matrix); the sigmoid score is computed in vocabulary chunks of `SCORE_CHUNK_SIZE`.
- Requires `WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH`; rows mapped to the YAML `valid` subset are always excluded.
- Bias input accepts a 1D tensor or a dict with a `delta`/`bias` key; vectors shorter than the model vocab are zero-padded, longer vectors are rejected.
- Multi-GPU when `DEVICES` (or `WIN_INTERVENTION_SCORE_DEVICES`) lists several CUDA devices; emits per-worker progress logs. `POSITION_CHUNK>0` bounds peak memory by slicing the reference-set softmax over sampled positions.

```bash
make win-intervention-score LB_CONFIG_FILE=configs/targets/math_win_intervention_score.cfg
make win-intervention-score INPUT=... BIAS_PT=... OUTPUT_PT=... S=128 WIN_FUNCTION=indicator REFERENCE_SET_MODE=top_k TOP_K=50 SPLIT_YAML=... DEVICES=cuda:0,cuda:1 BATCH_SIZE=8 DTYPE=float16
make win-intervention-score ... WIN_FUNCTION=sigmoid SIGMOID_GAMMA=0.001 SCORE_CHUNK_SIZE=256
```

**Output:** `WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH` (`.pt`, 1D `[vocab_size]` float32 vector) + `.metadata.json` (includes `win_function`, `sigmoid_gamma`, `score_chunk_size`, `reference_weight_sum`, `num_nonzero_reference_tokens`, `score_min/max/mean`, `score_num_gt_zero/eq_zero/lt_zero`, `score_num_above_half`, `reference_set_mode`, `top_k`, `top_p`, `total_sampled_positions`). Sigmoid scores are positive by construction, so `score_num_above_half` is the useful promotion count.

### `make evaluate`

Evaluates one checkpoint on a configured split. Accepted `.pt` inputs:

- `log-bias` or `laplacian-smoothed-log-bias` output
- `calculate_bias_with_combined_reward_vector` output
- `transform-bias-by-cluster-visits` output
- LoRA adapter checkpoint directory

Runtime overrides: `CHECKPOINT=...`, `SPLIT=...`, `BATCH_SIZE=...`, `WORKER_CHUNK_SIZE=...`

Performance tuning (multi-GPU): raise `BATCH_SIZE` to the VRAM limit, then try `WORKER_CHUNK_SIZE` as multiples of `BATCH_SIZE` (`0` = auto).

Zero-bias baseline via `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y`: `y` + checkpoint path → zero-bias run then checkpoint; `y` + empty path → zero-bias only; `n` + path → checkpoint only.

**Outputs:** eval run dir with `train_log.jsonl`, `summary.csv`, `summary.json`, `metadata.json`, `best_checkpoint.txt`, optional prediction JSONL

## Shared concepts

### Benchmarks and splits

Split YAML files live under `dataset_splits/`:

- `hendrycks_math_train_valid_test.yaml`
- `gsm8k_train_valid_test.yaml`
- `gpqa_train_valid_test.yaml`

GPQA and some models are gated on HuggingFace — accept dataset terms and run `huggingface-cli login` before jobs that need them.

**Valid-split holdout (bias construction):** Targets `ips_matrix`, `sample-counts`, `exp-r-vector`, `calculate_bias_with_combined_reward_vector`, `logprob-shift`, and `bias-advantage` each take a split YAML (`*_SPLIT_YAML_PATH`) and never use confirmatory rows whose problem key is listed under `valid` in that file—the exclusion is mandatory. `ips_matrix`, `sample-counts`, `exp-r-vector`, `logprob-shift`, and `bias-advantage` drop those rows; `calculate_bias_with_combined_reward_vector` uses YAML `train` minus `valid`. Sidecar `.metadata.json` records `rows_filtered_by_valid_split` and valid-key counts. Use the same split YAML when chaining matrix and vector steps so row sets match; reserve `valid` for `evaluate`.



### Model backends

- `CONFIG_MODEL_BACKEND="transformers"` (default)
- `CONFIG_MODEL_BACKEND="vllm"` — set `CONFIG_VLLM_BASE_URL`, optional `CONFIG_VLLM_SERVED_MODEL_NAME` and `CONFIG_VLLM_API_KEY`

Generation uses the vLLM endpoint where supported; forward-logits paths fall back to transformers transparently.

Recommended for `mistralai/Mistral-7B-Instruct-v0.3`: transformers backend, `CONFIG_TRUST_REMOTE_CODE=n`.


## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `lm-eval: command not found` | Install parent repo: `pip install -e ".[hf,math]"` from repo root |
| All scores = 0 | Enable chat template in Kconfig for instruct models (`--apply_chat_template`) |
| `.config` not found | Run `make defconfig` |
| GPQA / gated model access errors | Accept HF terms and `huggingface-cli login` |
| OOM | Lower batch size or max generation length |



For general lm-evaluation-harness usage (backends, tasks, CLI), see the [repository README](../README.md).
