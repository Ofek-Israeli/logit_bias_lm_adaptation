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

**Zero-bias baseline:** the standalone `baseline` target/config and `delta/run_baseline.py` have been removed. For an unmodified-model (zero logit bias) pass, use [`configs/targets/evaluate.cfg`](configs/targets/evaluate.cfg) with `CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y` (see **evaluate** below).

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

Produces a bias vector like `log-bias`, but **denoised**: the raw closed-form bias is unreliable for rarely-seen tokens (few observations means high-variance estimates), which can add noise at decode time. This target regularizes the bias so that tokens which behave similarly receive similar bias values, trading a little fidelity to the raw estimate for lower variance and a smoother, more robust vector.

**Idea.** Two tokens are treated as "related" when they tend to appear in the same rollouts/rows of the incidence matrix `M`. The target builds a graph over tokens from these co-occurrences and then solves for a bias that (a) stays close to the raw per-token estimate and (b) does not vary sharply between related tokens. Rare tokens are effectively pulled toward the values of the well-observed tokens they co-occur with, instead of being left with noisy estimates.

Concretely, from a row-level vector `v` and token-incidence matrix `M`:

1. `z = v^(1/tau) @ M` — aggregate row rewards onto tokens (same starting point as `log-bias`)
2. `delta_raw = log(eps + z)`, then center — the raw, unsmoothed per-token bias
3. `W = M^T M` (symmetrized) is the token co-occurrence graph; `L = D - W` is its Laplacian, which measures how much the bias changes between connected tokens
4. Solve `(C + lambda * L) * delta = C * delta_raw` — the smoothed bias `delta` that balances staying near `delta_raw` against penalizing sharp differences across the graph
5. Center final `delta`

Parameters that shape the result:

- **`LAMBDA`** — smoothing strength. `0` reproduces the raw bias; larger values smooth more aggressively (bias values of related tokens are pulled closer together).
- **`C_MODE`** — per-token confidence `C`, i.e. how strongly each token trusts its own raw estimate versus its neighbors. `all_ones` treats every token equally; `sqrt_token_count` gives frequently-observed tokens more confidence (they are smoothed less), so smoothing is concentrated on rare, noisy tokens.
- **`TOP_R`** — keep only each token's top-`r` strongest neighbors when building the graph (`0` = keep all). This sparsifies `W` for tractability and memory on large vocabularies.
- **`TAU`** — same temperature as `log-bias`, applied to `v` before aggregation.
- Multi-GPU conjugate gradient is used when multiple CUDA devices are provided (the solve in step 4 is iterative).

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

**Valid-split holdout (bias construction):** Targets `ips_matrix`, `sample-counts`, `exp-r-vector`, `calculate_bias_with_combined_reward_vector`, and `logprob-shift` each take a split YAML (`*_SPLIT_YAML_PATH`) and never use confirmatory rows whose problem key is listed under `valid` in that file—the exclusion is mandatory. `ips_matrix`, `sample-counts`, `exp-r-vector`, and `logprob-shift` drop those rows; `calculate_bias_with_combined_reward_vector` uses YAML `train` minus `valid`. Sidecar `.metadata.json` records `rows_filtered_by_valid_split` and valid-key counts. Use the same split YAML when chaining matrix and vector steps so row sets match; reserve `valid` for `evaluate`.



### Model backends

- `CONFIG_MODEL_BACKEND="transformers"` (default)
- `CONFIG_MODEL_BACKEND="vllm"` — set `CONFIG_VLLM_BASE_URL`, optional `CONFIG_VLLM_SERVED_MODEL_NAME` and `CONFIG_VLLM_API_KEY`

Generation uses the vLLM endpoint where supported; forward-logits paths fall back to transformers transparently. The vLLM prompt is sent as exact token ids (no decode/re-tokenize round-trip), so the server conditions on the identical prefix the caller built.

**Confirmatory datasets for the scoring pipeline must be generated with the transformers backend.** The vLLM endpoint returns completions as text, which are then re-encoded, so the stored `output_token_ids` are not guaranteed to be the tokens actually sampled. Each confirmatory row records `exact_token_ids`, and the propensity/log-prob passes (`ips_matrix`, `logprob-shift`) reject rows with `exact_token_ids=false` — because \( \pi_0 \) must be estimated for the tokens that were actually sampled. Bias-conditioned generation still runs on transformers even under the vLLM backend (it uses an HF logits processor), so those rollouts remain exact.

Recommended for `mistralai/Mistral-7B-Instruct-v0.3`: transformers backend, `CONFIG_TRUST_REMOTE_CODE=n`.


### Chat template (instruct models)

`CONFIG_APPLY_CHAT_TEMPLATE` (General → shared core, default `n`) wraps every generative prompt as a single user turn and renders it through the tokenizer's native chat template (`apply_chat_template(add_generation_prompt=True)`) before tokenization. This evaluates instruct models (for example `meta-llama/Meta-Llama-3.1-8B-Instruct`) in the format they were trained for; leaving it off preserves the plain-prompt behavior byte-for-byte.

The flag is honored everywhere a prompt is built or re-scored — generation (`confirmatory-dataset`), evaluation (`evaluate`, `test`), the propensity/scoring passes (`ips_matrix`, `logprob-shift`), and the LoRA-GRPO baseline (`train-lora`) — by threading it from Kconfig through the shared encoder in [`delta/prompt_encoding.py`](delta/prompt_encoding.py).

The setting **must match between generation and scoring**. A rendered template already carries the model's BOS and role headers, so it is tokenized with `add_special_tokens=False` to avoid a doubled BOS, whereas a plain prompt keeps `add_special_tokens=True`. Each confirmatory row records its `apply_chat_template` flag next to `prompt_num_tokens`, and the scoring passes raise if a row's recorded flag or token count disagrees with the current run, so a template mismatch fails loudly instead of silently distorting the IPS weights. Requires a tokenizer that defines a `chat_template`. Under the template, generation also halts on the model's turn-end token (for example `<|eot_id|>`) rather than only the harness stop strings.

Ready-to-run templates with the option enabled:

- [`configs/targets/evaluate_chat_template.cfg`](configs/targets/evaluate_chat_template.cfg) — base vs `+bias` MATH accuracy under the template
- [`configs/targets/confirmatory_dataset_chat_template.cfg`](configs/targets/confirmatory_dataset_chat_template.cfg) — rollout generation under the template
- [`configs/targets/math_ips_matrix_chat_template.cfg`](configs/targets/math_ips_matrix_chat_template.cfg) — propensity scoring (consume a dataset generated with the template)
- [`configs/lora_configs/train_lora_chat_template.cfg`](configs/lora_configs/train_lora_chat_template.cfg) — LoRA-GRPO baseline trained and evaluated under the template

### MATH answer extraction

lm-eval's MATH scorers are coupled to the prompts they ship with. The `hendrycks_math` task slices the prediction from the *first* `$` to the *last* `$` — written for a terse `Answer: $X$` completion — and `minerva_math` regexes for its own 4-shot `"The final answer is ..."` phrasing. Free-form chain-of-thought satisfies neither: the answer arrives as a trailing equation (`$a+b=-3+3=0$`) or as prose (`The answer is 0`), and a correct answer is then scored wrong purely on format. This bites hardest under `CONFIG_APPLY_CHAT_TEMPLATE`, which moves the model out of MATH-corpus imitation (where it copies the dataset's own `\boxed{}` habit) and into assistant prose.

`CONFIG_MATH_SCORER_FLEX` (General → shared core, default `n`) switches MATH scoring to extraction that also reads a trailing equation's right-hand side and an explicit prose answer cue. Gold extraction and equivalence still come from lm-eval, and the candidate set is a superset of the default scorer's, so enabling it can only move a row from incorrect to correct — never the reverse. The selected variant is recorded as `math_scorer` in each confirmatory row and in the output `metadata.json`.

Enable it for internal comparisons and ablations, where a format-driven false negative is pure label noise on the reward vector. Leave it off when reporting numbers meant to line up with published lm-eval results, since a widened extractor is no longer harness-comparable.

Changing the scorer does not require regenerating: rollout rows already store `generated_text_full` and `solution`, so [`tools/rescore_confirmatory.py`](tools/rescore_confirmatory.py) relabels an existing dataset in place.

```bash
python tools/rescore_confirmatory.py IN.jsonl OUT.jsonl --scorer flex --workers 64
python tools/rescore_confirmatory.py IN.jsonl --dry-run   # stats only
```

The rewritten rows set both `correct` and `correctness` to the new labels (the confirmatory loader raises if the two disagree) and keep the previous labels under `correct_lm_eval`.


## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `lm-eval: command not found` | Install parent repo: `pip install -e ".[hf,math]"` from repo root |
| All scores = 0 (instruct model) | Set `CONFIG_APPLY_CHAT_TEMPLATE=y` to evaluate in the model's chat format (see [Chat template](#chat-template-instruct-models)) |
| MATH accuracy far below published numbers | The model is likely answering correctly in an unextractable format; see [MATH answer extraction](#math-answer-extraction) |
| `.config` not found | Run `make defconfig` |
| GPQA / gated model access errors | Accept HF terms and `huggingface-cli login` |
| OOM | Lower batch size or max generation length |



For general lm-evaluation-harness usage (backends, tasks, CLI), see the [repository README](../README.md).
