# Implement local `lm-evaluation-harness` evaluation for `hendrycks_math` on a single RTX 4090, with Kconfig-based configuration, full-vocabulary delta learning, PCA+FFN encoder learning, configurable reward shaping, REINFORCE-based learning of token biases, checkpointing, checkpoint evaluation, and best-checkpoint test evaluation

Please implement a clean, reproducible local workflow for:

1. running `EleutherAI/lm-evaluation-harness` on `hendrycks_math` with a Hugging Face causal LM on one NVIDIA RTX 4090
2. learning a decode-time delta vector `\delta` via a dedicated training workflow triggered by:

```bash
make learn-deltas
```

   where `make learn-deltas` must compute, for every token, a token-wise Monte Carlo estimate with:

   - `τ` configurable from `.config`
   - `N` equal to the number of resolved examples in the configured test-set index list from `.config`
   - `M` equal to a configurable number of token positions randomly sampled per example

   and where contexts are advanced autoregressively by appending the token the model itself would have sampled under the active decoding settings.

3. learning an alternative token-score model via:

```bash
make learn-encoder
```

   where `make learn-encoder` must:

   - first extract the target LLM's token embedding matrix in canonical vocabulary order
   - run PCA on those token embeddings down to a configurable dimension `k`
   - compute the same empirical full-vocabulary Monte Carlo target value required for `make learn-deltas`, namely

     \[
     \frac{1}{\tau}\cdot \frac{1}{N}\sum_{i=1}^{N}\left(\frac{1}{M}\sum_{m=1}^{M} r\left(h_i,a,y_{>}^{(i,m)}\right)\right)
     \]

     for every token `a` in the vocabulary
   - train a configurable short FFN encoder/regressor that maps each token's PCA-reduced embedding to that empirical scalar target
   - save periodic checkpoints during encoder learning

4. learning a global logit-bias vector `\delta` via REINFORCE / policy gradient triggered by:

```bash
make reinforce-deltas
```

5. learning a PCA+FFN token-bias model via REINFORCE / policy gradient triggered by:

```bash
make reinforce-encoder
```

6. saving checkpoints periodically during delta learning and REINFORCE learning
7. evaluating **all** saved checkpoints on a validation subset triggered by:

```bash
make eval-cp
```

8. running the **best** checkpoint on a configured test subset triggered by:

```bash
make test
```

9. defining the validation and test subsets as **comma-separated lists of Hendrycks MATH question indices in the configuration file**

This plan supersedes the previous one. The previous revision added Kconfig and `menuconfig`, but it still did **not** include the requested `learn-deltas` / checkpoint / `eval-cp` workflow. This revised plan must add that.

## UX clarification

- `make menuconfig` normally opens an **interactive ncurses TUI** in the terminal, not a native desktop GUI window.
- If this repo already has Kconfig support, integrate into its existing conventions.
- The user-facing entrypoints required by this plan are:
  - `make menuconfig`
  - `make learn-deltas`
  - `make learn-encoder`
  - `make reinforce-deltas`
  - `make reinforce-encoder`
  - `make eval-cp`
  - `make eval-pc` (alias of `make eval-cp`)
  - `make test`
- The existing evaluation targets may remain, but these new targets are required.

---

## Goal

Build a compact, reproducible package in this repo that:

1. uses **Kconfig** as the configuration source of truth
2. allows editing config via `make menuconfig`
3. supports local `lm-eval` smoke tests and full runs
4. supports learning decode-time deltas via `make learn-deltas`
5. supports learning a PCA+FFN token-score encoder via `make learn-encoder`
6. supports learning a global logit-bias vector via REINFORCE through `make reinforce-deltas`
7. supports learning a PCA+FFN token-bias model via REINFORCE through `make reinforce-encoder`
8. requires `make learn-deltas` to compute a full-vocabulary token-wise Monte Carlo estimate for **every token** `a` in the model vocabulary, with:

   - `τ` configurable from `.config`
   - `N` defined as the number of resolved examples in the configured test-set index list
   - `M` defined as the configurable number of token positions randomly sampled per example
   - contexts advanced by appending the token the model itself would have sampled under the active decoding settings

   and not just for sampled actions or top-`k` candidates
9. requires `make learn-encoder` to use the same full-vocabulary Monte Carlo target as `make learn-deltas`, but instead of storing a free scalar per token, it must:
   - PCA-reduce the token embeddings of the target LLM to a configurable dimension `k`
   - train a configurable short FFN encoder/regressor from reduced embedding to the empirical scalar token score
   - materialize a full token-aligned delta vector from the encoder whenever checkpoints are evaluated or tested
10. periodically saves checkpoints while learning deltas, REINFORCE parameters, or encoder parameters
11. supports evaluating **all** discovered checkpoints via `make eval-cp`
12. also supports `make eval-pc` as an alias of `make eval-cp`
13. supports running the **best** checkpoint on a configured test subset via `make test`
14. ensures that during `make eval-cp` / `make eval-pc` and `make test`, learned deltas or encoder-predicted token scores are compiled and applied correctly as a vLLM logits processor
15. defines the validation and test subsets using **comma-separated index lists** in `.config`
16. treats those subset indices as **explicit 0-based indices** into a deterministic dataset manifest
17. makes the reward used inside `Q(h,a):=\mathbb{E}[r(y_{1:T})\mid h,a]` configurable
18. supports exactly two reward modes:
    - `correctness`
    - `correctness - length/max_length`
19. uses a configurable `max_length` both:
    - as the denominator in `length/max_length`
    - and as the LLM's maximum allowed number of generated output tokens
20. measures `length` by **number of generated output tokens**
21. during checkpoint evaluation and final test, compiles checkpoint deltas or encoder-materialized token scores into a version-pinned vLLM logits processor and verifies that the processor is actually applied
22. saves machine-readable artifacts, logs, config snapshots, and delta-processor verification artifacts
23. is simple enough to operate with a small number of scripts

Do **not** over-engineer this. Prefer a few clear files with a consistent artifact layout.

---

## What to create

Create a structure along these lines:

```text
eval/
  README.md
  requirements-lm-eval.txt
  load_kconfig.sh
  run_hendrycks_math.sh
  inspect_hendrycks_math_prompt.sh
  summarize_results.py
  dataset_index_manifest.py
  prompt_dumps/
    .gitkeep
  outputs/
    .gitkeep

delta/
  README.md
  learn_deltas.py
  learn_encoder.py
  reinforce_deltas.py
  reinforce_encoder.py
  reinforce_common.py
  training_metrics.py
  tex_plot_writer.py
  encoder_model.py
  pca_token_embeddings.py
  eval_checkpoints.py
  test_best_checkpoint.py
  checkpoint_utils.py
  dataset_subset.py
  vllm_delta_processor.py
  verify_vllm_delta_processor.py
  outputs/
    .gitkeep

configs/
  default.config

Kconfig
Makefile
.config                 # generated by menuconfig; gitignored
```

If the repo already has a top-level `Kconfig`, `Makefile`, or config helper infrastructure, integrate into the existing files rather than duplicating it.

---

## Core requirement: Kconfig-based configuration

The implementation **must** use Kconfig so that:

```bash
make menuconfig
```

opens the interactive configuration editor and writes `.config`.

Do **not** use a plain `.env` file as the primary configuration mechanism.

The source of truth should be:
- `Kconfig`
- generated `.config`
- optional checked-in baseline config such as `configs/default.config`

Shell and Python entrypoints should read from `.config` through one shared normalization layer.

---

## Required Make targets

Add at least these targets:

```make
menuconfig
olddefconfig
defconfig
print-config
lm-eval-smoke
lm-eval-run
lm-eval-inspect-prompts
lm-eval-summarize
learn-deltas
learn-encoder
reinforce-deltas
reinforce-encoder
eval-cp
eval-pc
test
```

### Expected behavior

#### `make menuconfig`
- launches the Kconfig interactive editor
- writes `.config`

#### `make defconfig`
- creates `.config` from `configs/default.config` if missing
- or restores defaults for this workflow

#### `make olddefconfig`
- updates an existing `.config` with new defaults while preserving current values where possible

#### `make print-config`
- prints the resolved values that will actually be used by scripts
- useful for debugging `.config` parsing and validation-index parsing

#### `make lm-eval-smoke`
- runs a small smoke test, such as a temporary limit of 10
- may temporarily override the configured limit without mutating `.config`

#### `make lm-eval-run`
- runs the full configured `lm_eval` evaluation

#### `make lm-eval-inspect-prompts`
- dumps the actual prompts used for the configured task/model

#### `make lm-eval-summarize`
- summarizes one run directory or the most recent run

#### `make learn-deltas`
- starts delta learning using the current `.config`
- saves periodic checkpoints during learning
- saves a final checkpoint
- logs training metrics and checkpoint metadata

#### `make learn-encoder`
- starts PCA+FFN encoder learning using the current `.config`
- computes the same empirical full-vocabulary token target used by `make learn-deltas`
- first PCA-reduces the target LLM token embeddings to configured dimension `k`
- then trains a configurable short FFN encoder/regressor from reduced embedding to the empirical scalar token score
- saves the PCA artifact, encoder checkpoints, optimizer state if applicable, and metadata needed to materialize a full token-aligned delta vector later

#### `make reinforce-deltas`
- runs REINFORCE / policy-gradient learning of a global decode-time bias vector `δ`
- samples prompts from the configured `hendrycks_math` split
- samples the configured number of full trajectories per prompt from the current biased policy
- computes sequence rewards on completed trajectories using the configured reward mode
- accumulates the exact Monte Carlo REINFORCE gradient estimator required by this plan
- performs gradient ascent on `δ`
- periodically saves checkpoints, logs reward/update statistics, and can call the existing checkpoint-evaluation path
- saves final deltas in a format loadable by `make eval-cp`, `make eval-pc`, and `make test`

#### `make reinforce-encoder`
- runs REINFORCE / policy-gradient learning of an encoder-induced decode-time bias model
- extracts the LLM token embedding matrix, fits PCA to configurable target dimension `k`, and precomputes reduced token embeddings
- defines a shared FFN that maps reduced token embeddings to scalar token-bias values
- uses the FFN-produced full-vocabulary bias vector inside the softmax policy during trajectory sampling
- computes sequence rewards on completed trajectories using the configured reward mode
- accumulates the exact Monte Carlo REINFORCE gradient estimator required by this plan
- performs gradient ascent on `θ`
- periodically saves PCA artifacts, FFN checkpoints, exported bias vectors when useful, and can call the existing checkpoint-evaluation path

#### `make eval-cp`
- finds all checkpoints for the configured run or checkpoint root
- evaluates **all** checkpoints on the configured validation subset
- writes a comparison summary and a ranked results file
- writes `best_checkpoint.txt` that points to the top-ranked checkpoint on the configured validation subset
- must compile each checkpoint's delta payload into the configured vLLM logits processor path before evaluation
- must save a processor-verification artifact proving that the delta was loaded, shape-checked, and applied

#### `make eval-pc`
- required alias of `make eval-cp`
- must resolve to the exact same implementation path and outputs, not a divergent copy

#### `make test`
- loads the best checkpoint selected by `make eval-cp`
- evaluates that checkpoint on the configured test subset
- writes a dedicated test-run artifact directory with metrics, raw predictions if enabled, the resolved test indices, and the exact checkpoint path used
- must compile the selected checkpoint's delta payload into the configured vLLM logits processor path before test-time generation
- must save a processor-verification artifact proving that the delta was loaded, shape-checked, and applied

These target names are required exactly as written for `learn-deltas`, `eval-cp`, `eval-pc`, and `test`.

---

## Kconfig requirements

Add a dedicated Kconfig menu for this workflow.

A suggested organization is:

```text
Evaluation / Delta Learning  --->
  General  --->
  LM Eval  --->
  Delta Learning  --->
  Checkpoint Evaluation  --->
```

### General / shared config symbols

Add symbols like:

- `CONFIG_WORKFLOW_ENABLE` (bool)
- `CONFIG_MODEL_NAME_OR_PATH` (string)
- `CONFIG_MODEL_BACKEND` (string, default `hf`)
- `CONFIG_DEVICE` (string, default `cuda:0`)
- `CONFIG_TRUST_REMOTE_CODE` (bool)
- `CONFIG_APPLY_CHAT_TEMPLATE` (bool)
- `CONFIG_MODEL_ARGS_EXTRA` (string)
- `CONFIG_OUTPUT_ROOT` (string)
- `CONFIG_RUN_NAME` (string)
- `CONFIG_VLLM_VERSION_PIN` (string; must pin the tested vLLM version used for checkpoint eval / test)
- `CONFIG_VLLM_ENABLE_DELTA_PROCESSOR` (bool)
- `CONFIG_VLLM_DELTA_PROCESSOR_MODE` (string or choice; implementation should support one clearly documented path for the pinned vLLM version)
- `CONFIG_VLLM_GPU_MEMORY_UTILIZATION` (string or float-like string)
- `CONFIG_VLLM_MAX_MODEL_LEN` (int; optional override if vLLM needs it separately from generation cap)
- `CONFIG_VLLM_EXTRA_ARGS` (string)

### lm-eval config symbols

Add symbols like:

- `CONFIG_LM_EVAL_TASK` (string, default `hendrycks_math`)
- `CONFIG_LM_EVAL_BATCH_SIZE` (int)
- `CONFIG_LM_EVAL_NUM_FEWSHOT` (int)
- `CONFIG_LM_EVAL_LIMIT` (string or int-like string; empty means full run)
- `CONFIG_LM_EVAL_LOG_SAMPLES` (bool)

### Delta-learning config symbols

Add symbols like:

- `CONFIG_DELTA_ENABLE` (bool)
- `CONFIG_DELTA_METHOD` (string; for example `spsa`, `random_direction_2pt`, `cma_es`, etc.)
- `CONFIG_DELTA_TASK` (string, default `hendrycks_math`)
- `CONFIG_DELTA_SPLIT` (string; e.g. `train` / `test` / custom loader split)
- `CONFIG_DELTA_MAX_STEPS` (int)
- `CONFIG_DELTA_SEED` (int)
- `CONFIG_DELTA_LR` (string or float-like string, if relevant to the chosen optimizer)
- `CONFIG_DELTA_INIT_VALUE` (string or float-like string)
- `CONFIG_DELTA_REWARD_MODE` (choice or string-backed enum; must support exactly:
  - `correctness`
  - `correctness - length/max_length`)
- `CONFIG_DELTA_TAU` (string or float-like string; the `τ` in the `1/τ` scaling)
- `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE` (int; the `M` token positions randomly sampled per example for delta estimation)
- `CONFIG_DELTA_MAX_LENGTH` (int; shared max generated output length, and also the `max_length` used in the reward)
- `CONFIG_DELTA_RESUME_PATH` (string)
- `CONFIG_DELTA_OUTPUT_DIR` (string, default under `delta/outputs`)
- `CONFIG_DELTA_CHECKPOINT_EVERY` (int; save every N steps / iterations)
- `CONFIG_DELTA_SAVE_BEST` (bool)
- `CONFIG_DELTA_KEEP_LAST` (int; how many recent checkpoints to keep if pruning is desired)
- `CONFIG_DELTA_TRAIN_LIMIT` (string or int-like string; optional for debugging)

### Encoder-learning config symbols

Add symbols like:

- `CONFIG_ENCODER_ENABLE` (bool)
- `CONFIG_ENCODER_TASK` (string, default `hendrycks_math`)
- `CONFIG_ENCODER_SPLIT` (string; e.g. `train` / `test` / custom loader split)
- `CONFIG_ENCODER_USE_MODEL_EMBEDDINGS` (bool; if true, extract token embeddings directly from the target LLM)
- `CONFIG_ENCODER_PCA_DIM` (int; the configurable PCA dimension `k`)
- `CONFIG_ENCODER_PCA_WHITEN` (bool)
- `CONFIG_ENCODER_PCA_RANDOM_STATE` (int)
- `CONFIG_ENCODER_FFN_HIDDEN_DIMS` (string; comma-separated hidden sizes, e.g. `256,64`)
- `CONFIG_ENCODER_FFN_ACTIVATION` (string; e.g. `relu`, `gelu`, `silu`)
- `CONFIG_ENCODER_FFN_DROPOUT` (string or float-like string)
- `CONFIG_ENCODER_FFN_USE_LAYERNORM` (bool)
- `CONFIG_ENCODER_OPTIMIZER` (string)
- `CONFIG_ENCODER_LR` (string or float-like string)
- `CONFIG_ENCODER_WEIGHT_DECAY` (string or float-like string)
- `CONFIG_ENCODER_BATCH_SIZE` (int)
- `CONFIG_ENCODER_MAX_EPOCHS` (int)
- `CONFIG_ENCODER_SEED` (int)
- `CONFIG_ENCODER_RESUME_PATH` (string)
- `CONFIG_ENCODER_OUTPUT_DIR` (string, default under `delta/outputs`)
- `CONFIG_ENCODER_CHECKPOINT_EVERY` (int)
- `CONFIG_ENCODER_KEEP_LAST` (int)
- `CONFIG_ENCODER_SAVE_BEST` (bool)
- `CONFIG_ENCODER_TRAIN_LIMIT` (string or int-like string; optional for debugging)

The semantics of `make learn-encoder` are: 
- build the same empirical scalar target for every token `a` that `make learn-deltas` would estimate
- extract the target model's token embedding matrix in canonical vocabulary order
- fit PCA to reduce those embeddings to `k` dimensions
- train the configurable FFN encoder/regressor to map reduced embeddings to the empirical scalar target
- when exporting or evaluating a checkpoint, run the encoder on **all tokens** to materialize a full token-aligned delta vector

The FFN architecture must be configurable from Kconfig, not hardcoded. At minimum the hidden-layer widths and activation must be configurable.

### REINFORCE config symbols

Add a dedicated REINFORCE submenu with three parts: shared settings, `reinforce-deltas`, and `reinforce-encoder`.

#### Shared REINFORCE settings

Add symbols like:

- `CONFIG_REINFORCE_ENABLE` (bool)
- `CONFIG_REINFORCE_NUM_TRAJECTORIES` (int; the number of sampled trajectories `N` per prompt in the REINFORCE estimators below)
- `CONFIG_REINFORCE_LR` (string or float-like string)
- `CONFIG_REINFORCE_BATCH_SIZE` (int; the prompt batch size `B` in the REINFORCE estimators below)
- `CONFIG_REINFORCE_NUM_STEPS` or `CONFIG_REINFORCE_NUM_EPOCHS` (int)
- `CONFIG_REINFORCE_MAX_GEN_TOKENS` (int)
- `CONFIG_REINFORCE_TEMPERATURE` (string or float-like string)
- `CONFIG_REINFORCE_TOP_P` (string or float-like string)
- `CONFIG_REINFORCE_TOP_K` (int)
- `CONFIG_REINFORCE_SEED` (int)
- `CONFIG_REINFORCE_REWARD_FN` (string or choice; use the same reward semantics as the rest of the plan)
- `CONFIG_REINFORCE_SAVE_EVERY` (int)
- `CONFIG_REINFORCE_EVAL_EVERY` (int)
- `CONFIG_REINFORCE_PLOT_ENABLE` (bool)
- `CONFIG_REINFORCE_PLOT_TEX_EVERY` (int; how often to rewrite the TeX plot source during training)
- `CONFIG_REINFORCE_PLOT_PDF_EVERY` (int; how often to compile the TeX plots to PDF during training)
- `CONFIG_REINFORCE_PLOT_DIR` (string)
- `CONFIG_REINFORCE_PDFLATEX_BIN` (string; path to `pdflatex`)

#### `reinforce-deltas`

Add symbols like:

- `CONFIG_REINFORCE_DELTAS_INIT` (string; `zeros` / `from_file` / `random_small_init`)
- `CONFIG_REINFORCE_DELTAS_OUTPUT_PATH` (string)
- `CONFIG_REINFORCE_DELTAS_CHECKPOINT_DIR` (string)

#### `reinforce-encoder`

Add symbols like:

- `CONFIG_REINFORCE_ENCODER_PCA_DIM` (int; the PCA target dimension `k`)
- `CONFIG_REINFORCE_ENCODER_PCA_FIT_SAMPLE_SIZE` (int)
- `CONFIG_REINFORCE_ENCODER_EMBEDDING_SOURCE` (string; `input_embedding` / `lm_head` / `tied_weights`)
- `CONFIG_REINFORCE_ENCODER_HIDDEN_DIMS` (string; comma-separated, for example `256,128`, or empty for linear)
- `CONFIG_REINFORCE_ENCODER_ACTIVATION` (string)
- `CONFIG_REINFORCE_ENCODER_DROPOUT` (string or float-like string)
- `CONFIG_REINFORCE_ENCODER_OUTPUT_PATH` (string)
- `CONFIG_REINFORCE_ENCODER_CHECKPOINT_DIR` (string)

### Validation-subset / checkpoint-eval / test config symbols

These are required for `make eval-cp` and `make test`:

- `CONFIG_CP_EVAL_ENABLE` (bool)
- `CONFIG_CP_EVAL_TASK` (string, default `hendrycks_math`)
- `CONFIG_CP_EVAL_SPLIT` (string)
- `CONFIG_CP_EVAL_BATCH_SIZE` (int)
- `CONFIG_CP_EVAL_NUM_FEWSHOT` (int)
- `CONFIG_CP_EVAL_LOG_SAMPLES` (bool)
- `CONFIG_CP_EVAL_CHECKPOINT_ROOT` (string)
- `CONFIG_CP_EVAL_GLOB` (string, default something like `checkpoint_step_*`)
- `CONFIG_CP_EVAL_VAL_INDICES` (string)

`CONFIG_CP_EVAL_VAL_INDICES` is the key requirement here. It must hold a comma-separated list of Hendrycks MATH question indices, for example:

```text
0,3,7,18,22,41
```

Add test-evaluation symbols like:

- `CONFIG_TEST_ENABLE` (bool)
- `CONFIG_TEST_TASK` (string, default `hendrycks_math`)
- `CONFIG_TEST_SPLIT` (string)
- `CONFIG_TEST_BATCH_SIZE` (int)
- `CONFIG_TEST_NUM_FEWSHOT` (int)
- `CONFIG_TEST_LOG_SAMPLES` (bool)
- `CONFIG_TEST_BEST_CHECKPOINT_FILE` (string; path to `best_checkpoint.txt` produced by `make eval-cp`)
- `CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH` (string; optional override if the user wants to bypass `best_checkpoint.txt`)
- `CONFIG_TEST_INDICES` (string)

`CONFIG_TEST_INDICES` must hold a comma-separated list of Hendrycks MATH question indices for the test subset, for example:

```text
2,5,8,13,21
```

Default behavior should be:
- `make test` reads the checkpoint path from `CONFIG_TEST_BEST_CHECKPOINT_FILE`
- if `CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH` is non-empty, it overrides `CONFIG_TEST_BEST_CHECKPOINT_FILE`
- if neither resolves to a valid checkpoint, fail with a clear error rather than guessing

### Subset-index parsing requirements

The validation and test subset parsers must:

- interpret indices as **0-based indices**
- accept optional whitespace around commas
- reject malformed tokens clearly
- reject duplicate indices unless the implementation explicitly de-duplicates and logs that it did so
- reject negative indices
- reject out-of-range indices with a clear error message
- preserve the configured order, unless the underlying evaluator requires a different order

Also save the resolved validation indices and resolved test indices into run metadata so the exact subsets used are always recoverable.

### Helpful Kconfig help text

Add short help text for each field. In particular, explain that:

- `CONFIG_DELTA_REWARD_MODE` controls the reward inside `Q(h,a):=\mathbb{E}[r(y_{1:T})\mid h,a]`
- the only supported reward modes are exactly:
  - `correctness`
  - `correctness - length/max_length`
- `CONFIG_DELTA_TAU` is the `τ` in the required token-wise estimate
- `N` is not independently configurable; it is derived as the number of resolved examples in `CONFIG_TEST_INDICES`
- `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE` is the `M` in the required token-wise estimate, i.e. the number of token positions randomly sampled per example
- `make learn-encoder` uses the exact same empirical scalar target as `make learn-deltas`, but regresses that target from PCA-reduced token embeddings instead of storing one free scalar parameter per token
- `CONFIG_ENCODER_PCA_DIM` is the PCA dimension `k` used to reduce the LLM token embeddings before the FFN encoder
- `CONFIG_ENCODER_FFN_HIDDEN_DIMS` and related encoder config symbols define the FFN architecture and must be configurable
- `CONFIG_REINFORCE_NUM_TRAJECTORIES` is the `N` used in the REINFORCE Monte Carlo estimators for `make reinforce-deltas` and `make reinforce-encoder`
- `CONFIG_REINFORCE_BATCH_SIZE` is the prompt batch size `B` used in those estimators
- `CONFIG_REINFORCE_LR` is the gradient-ascent step size `η`
- `CONFIG_REINFORCE_MAX_GEN_TOKENS` is the generation cap used during REINFORCE trajectory sampling
- `CONFIG_REINFORCE_ENCODER_PCA_DIM` is the PCA target dimension `k` for `make reinforce-encoder`
- `CONFIG_REINFORCE_ENCODER_HIDDEN_DIMS`, `CONFIG_REINFORCE_ENCODER_ACTIVATION`, and `CONFIG_REINFORCE_ENCODER_DROPOUT` define the FFN architecture for `make reinforce-encoder`
- `CONFIG_REINFORCE_DELTAS_INIT` controls how the REINFORCE delta vector is initialized
- `CONFIG_DELTA_MAX_LENGTH` is used both:
  - as the reward normalizer's `max_length`
  - and as the generation cap passed to the LLM as maximum output length
- `length` means the number of **generated output tokens**
- `CONFIG_CP_EVAL_VAL_INDICES` is a comma-separated 0-based index list
- `CONFIG_TEST_INDICES` is a comma-separated 0-based index list
- both index lists refer to the deterministic indexed dataset manifest used by checkpoint evaluation / test evaluation
- the manifest index starts at 0 and is the only supported indexing convention for these subset lists
- `CONFIG_VLLM_VERSION_PIN` is required because the vLLM logits-processor API is version-sensitive and must not be left implicit
- checkpoint evaluation and final test must use the pinned vLLM implementation path when compiling deltas into a logits processor
- `CONFIG_REINFORCE_PLOT_ENABLE` enables training-metric collection and TeX/PDF plot generation during `make reinforce-deltas` and `make reinforce-encoder`
- `CONFIG_REINFORCE_PLOT_TEX_EVERY` controls how often the TeX source is refreshed during training
- `CONFIG_REINFORCE_PLOT_PDF_EVERY` controls how often the maintained TeX source is compiled to PDF during training
- `CONFIG_REINFORCE_PDFLATEX_BIN` points to the LaTeX compiler used for the periodic PDF refresh
- the plots must at minimum include reward, length rate, and correctness rate over training
- `length rate` means mean generated-length ratio, i.e. generated output token count divided by the configured generation cap for that run
- `correctness rate` means the batch mean of the correctness component used by the reward, so it remains well-defined whether correctness is binary or fractional
- changing task/split/indexing logic can change what the indices mean

---

## Important indexing requirement

Because the user wants validation subsets defined by question indices, the implementation **must** make indexing explicit and deterministic.

Create `eval/dataset_index_manifest.py` that can build a manifest for the relevant Hendrycks MATH task/split.

The manifest should contain one record per example with fields such as:

- `index` must start at `0` for the first example and increment by 1

- `index`
- `task`
- `split`
- `subject` if available
- `level` if available
- a stable identifier if one exists
- a short hash of the problem text if helpful

Save this manifest next to relevant run artifacts, for example:

```text
eval/outputs/manifests/hendrycks_math/<split>/manifest.jsonl
```

and/or inside checkpoint-eval outputs.

This is critical so that config values like:

```text
CONFIG_CP_EVAL_VAL_INDICES="0,3,7,18,22,41"
CONFIG_TEST_INDICES="2,5,8,13,21"
```

have a concrete, inspectable meaning.

This plan explicitly assumes and requires **0-based indexing** into that manifest. So if the Hendrycks MATH task is handled as a 0-based indexed dataset in practice, that is the intended and supported behavior here.

If the learning and checkpoint-evaluation pipeline uses a different loader than `lm_eval`, document and save the exact indexing logic in metadata.

---

## Core requirement: vLLM delta compilation for `make eval-cp` / `make eval-pc` and `make test`

Checkpoint evaluation and final test must not apply deltas with an ad hoc Python-side postprocessing step. Instead, they must compile the learned delta vector into a **vLLM logits processor** and run generation through that processor path. This must work for both direct-delta checkpoints from `make learn-deltas` and encoder checkpoints from `make learn-encoder` after materializing a full token-aligned delta vector.

This requirement exists because the vLLM documentation explicitly documents custom logits processors, while also warning that logits-processor APIs are still evolving. The implementation therefore must pin the tested vLLM version and implement one documented processor path for that pinned version.

### Required files

Create:

- `delta/vllm_delta_processor.py`
- `delta/verify_vllm_delta_processor.py`

These may be renamed to fit existing repo conventions, but the plan must include:
- one module that loads a checkpoint delta and exposes it as the pinned vLLM logits processor interface
- one verification utility that proves the processor is active and numerically applying the intended bias

### Checkpoint format requirements

Each checkpoint used by `make eval-cp` / `make eval-pc` / `make test` must save enough metadata to compile the processor safely.

For direct-delta checkpoints, save at least:

- delta tensor / array values in canonical vocabulary order
- tokenizer / vocab identifier
- vocabulary size
- model name or checkpoint family
- `tau` if the stored delta semantics depend on it
- reward mode
- max generation length
- training step / global step

For encoder checkpoints, save at least:

- PCA artifact or a pointer to the exact saved PCA artifact
- encoder weights
- encoder architecture config
- evidence of canonical token ordering used during embedding extraction
- enough metadata to re-materialize a full vocabulary-aligned delta vector deterministically before vLLM evaluation

### Processor-compilation requirements

When `make eval-cp`, `make eval-pc`, or `make test` runs, the implementation must:

1. load the selected checkpoint
2. if it is an encoder checkpoint, materialize the full token-aligned delta vector by running the saved PCA transform and FFN encoder over the target model's token embeddings in canonical vocabulary order
3. validate that the resulting checkpoint vocabulary size matches the target model vocabulary size
4. validate that the tokenizer / vocab mapping is compatible
5. compile or wrap the delta into the pinned vLLM logits processor interface
6. pass that processor through the documented vLLM generation path used by the pinned version
7. fail loudly on any mismatch instead of silently continuing without a processor

The processor should implement the intended decode-time transformation by adding the learned delta bias in canonical token order before sampling.

### Verification requirements

`make eval-cp`, `make eval-pc`, and `make test` must each emit a verification artifact, for example `vllm_processor_verification.json`, that records at least:

- vLLM version
- checkpoint path
- model name
- vocabulary size from checkpoint
- vocabulary size from runtime tokenizer
- whether the processor was successfully instantiated
- whether a numerical sanity check passed
- the exact processor mode / class used

The numerical sanity check should be simple and deterministic. For example, for one or more fixed prefixes, compare logits before vs. after processor application and verify that the post-processor logits differ by the expected per-token delta values up to a documented tolerance.

### Safety requirement

If the processor cannot be attached, if vLLM falls back to a path that ignores the processor, or if the numerical sanity check fails, the run must terminate with a clear error. It must never silently evaluate or test without the intended delta processor.

### Make/README requirement

Document clearly in the README that:
- `make eval-cp` and `make eval-pc` evaluate checkpoints through the pinned vLLM logits processor path
- `make test` evaluates the best checkpoint through the pinned vLLM logits processor path
- changing the vLLM version requires re-validating the processor adapter and the sanity check

## Core requirement: `make learn-encoder`

`make learn-encoder` is an alternative to `make learn-deltas`. It must not learn one free scalar parameter per token directly. Instead it must:

1. extract the target LLM token embedding matrix in canonical vocabulary order
2. run PCA over those token embeddings to a configurable dimension `k`
3. compute the empirical scalar target

   \[
   \frac{1}{\tau}\cdot\frac{1}{N}\sum_{i=1}^{N}\left(\frac{1}{M}\sum_{m=1}^{M} r\left(h_i,a,y_{>}^{(i,m)}\right)\right)
   \]

   for every token `a` in the vocabulary, using the same reward, `\tau`, `N`, `M`, and context-progression semantics required for `make learn-deltas`
4. train a configurable short FFN encoder/regressor from the PCA-reduced embedding of token `a` to that empirical scalar target
5. checkpoint the PCA artifact, encoder weights, optimizer state if relevant, and metadata needed to reconstruct the token-aligned delta vector

The FFN output is a single scalar per token. At evaluation/test time, that scalar output over all tokens becomes the token-aligned delta vector that is compiled into the vLLM logits processor.

### Required artifacts for `make learn-encoder`

Save artifacts like:

```text
delta/outputs/<run_name>/encoder/<timestamp>/
  config_snapshot.json
  pca.joblib
  token_embedding_manifest.json
  targets_full_vocab.npy
  encoder_step_*.pt
  encoder_best.pt
  train_log.jsonl
  metadata.json
```

### Required correctness details

- PCA must be fit on the token embeddings of the target LLM used in this workflow
- embeddings must be aligned to canonical tokenizer vocabulary order
- the target scalar for token `a` must use the same empirical Monte Carlo estimator semantics already required for `make learn-deltas`
- `make learn-encoder` must not silently switch to a different target, different indexing order, or a reduced candidate-token subset
- unless explicitly configured otherwise in a clearly documented future extension, it must cover the **full vocabulary**

## Core requirement: REINFORCE-based learning targets

Add a new section to the implementation for REINFORCE / policy-gradient learning of decode-time token biases. This section extends the existing `hendrycks_math` workflow; it does not replace the earlier Monte Carlo target-estimation paths.

### Notation note

In the REINFORCE section below, `N` denotes the number of sampled trajectories per prompt and `B` denotes the batch size in prompts. This is separate from the earlier token-wise target-estimation section, where `N` denoted the number of examples resolved from the configured index list.

### Required modules

Add or modify at least:

- `delta/reinforce_deltas.py`
- `delta/reinforce_encoder.py`
- `delta/reinforce_common.py`
- `delta/training_metrics.py`
- `delta/tex_plot_writer.py`
- `delta/checkpoint_utils.py`
- `delta/vllm_delta_processor.py`
- `Makefile`
- `Kconfig`
- `eval/README.md`

`reinforce_common.py` should centralize shared logic such as prompt batching, sequence rollout, reward computation, gradient-stat logging, checkpoint metadata, and export of token-aligned bias vectors for evaluation.

`training_metrics.py` and `tex_plot_writer.py` should own the training-stat schema, incremental metrics logging, TeX/PGFPlots generation, and periodic PDF compilation so both REINFORCE targets use the same plotting pipeline and artifact layout.

### `make reinforce-deltas`

Purpose: learn a **global logit-bias vector** `δ` by REINFORCE / policy gradient and save it in a format that the existing vLLM-logits-processor evaluation path can consume.

Use the autoregressive policy

\[
p_\delta(y_t \mid h_t)
=
\operatorname{softmax}(\ell(h_t)+\delta)_{y_t},
\qquad
h_t=(x,y_{<t}).
\]

The sequence-level objective is

\[
J(\delta)
=
\mathbb{E}_{y_{1:T}\sim p_\delta(\cdot\mid x)}[r(y_{1:T})].
\]

The exact REINFORCE gradient is

\[
\nabla_\delta J(\delta)
=
\mathbb{E}_{y_{1:T}\sim p_\delta}
\left[
r(y_{1:T})
\sum_{t=1}^{T}
\left(
 e_{y_t}-p_\delta(\cdot\mid y_{<t},x)
\right)
\right].
\]

For training, if we sample `N` trajectories per prompt and use a batch of `B` prompts, the unbiased Monte Carlo gradient estimator is

\[
\widehat{\nabla_\delta J}
=
\frac{1}{BN}
\sum_{i=1}^{B}
\sum_{m=1}^{N}
r\!\left(y^{(i,m)}_{1:T_{i,m}}\right)
\sum_{t=1}^{T_{i,m}}
\left(
 e_{y^{(i,m)}_t}
 -
 p_\delta(\cdot\mid y^{(i,m)}_{<t},x_i)
\right),
\]

where

\[
y^{(i,m)}_{1:T_{i,m}} \sim p_\delta(\cdot\mid x_i).
\]

The gradient-ascent update is

\[
\delta \leftarrow \delta + \eta \,\widehat{\nabla_\delta J}.
\]

Also state and implement the coordinate-wise form:

\[
\delta_j
\leftarrow
\delta_j
+
\eta\,
\frac{1}{BN}
\sum_{i=1}^{B}
\sum_{m=1}^{N}
r\!\left(y^{(i,m)}_{1:T_{i,m}}\right)
\sum_{t=1}^{T_{i,m}}
\left(
\mathbf{1}\{y^{(i,m)}_t=j\}
-
p_\delta(j\mid y^{(i,m)}_{<t},x_i)
\right).
\]

#### Required implementation details for `make reinforce-deltas`

- sample prompts from the configured split of `hendrycks_math`
- use the same dataset-index manifest conventions already required elsewhere in the plan when filtering or saving subsets
- for each prompt, sample `N = CONFIG_REINFORCE_NUM_TRAJECTORIES` full trajectories from the current biased policy
- compute reward on each completed trajectory using the configured reward function and generation cap
- accumulate the REINFORCE gradient estimator above exactly
- perform **gradient ascent** on `δ` using `CONFIG_REINFORCE_LR`
- checkpoint according to `CONFIG_REINFORCE_SAVE_EVERY`
- periodically evaluate through the existing `make eval-cp` / `make eval-pc` path or the same underlying evaluation module according to `CONFIG_REINFORCE_EVAL_EVERY`
- save learned deltas to disk in canonical tokenizer vocabulary order so they can later be consumed by `make eval-pc`, `make test`, or the vLLM logits-processor path
- log reward, average trajectory length in tokens, gradient norm, update norm, and delta-summary statistics such as mean / std / max-abs
- collect and persist, at minimum, the following step-level statistics: mean reward, reward std, correctness rate, length rate, mean generated length in tokens, fraction of trajectories that hit the generation cap, mean token log-probability, policy entropy, gradient norm, update norm, parameter norm, max absolute parameter value, fraction of finite gradient entries, and periodic validation score when evaluation is triggered
- define `length rate` as the mean generated output token count divided by `CONFIG_REINFORCE_MAX_GEN_TOKENS` for the current training step
- define `correctness rate` as the batch mean of the correctness component used by the reward function before any length penalty is applied
- maintain a TeX plot source during training, update it every `CONFIG_REINFORCE_PLOT_TEX_EVERY` steps, and compile it to PDF every `CONFIG_REINFORCE_PLOT_PDF_EVERY` steps using `CONFIG_REINFORCE_PDFLATEX_BIN`
- the TeX plots must include at least reward, length rate, and correctness rate as functions of training step, and should also include the additional diagnostics above when enabled

#### Suggested artifacts for `make reinforce-deltas`

Save artifacts like:

```text
delta/outputs/<run_name>/reinforce_deltas/<timestamp>/
  config_snapshot.json
  metadata.json
  train_log.jsonl
  metrics_history.jsonl
  plots/
    training_curves.tex
    training_curves.pdf
    training_curves_step_*.pdf
  checkpoint_step_*.pt
  checkpoint_best.pt
  delta_final.npy
  optimizer_state_*.pt
  eval_history.jsonl
```

Each checkpoint should include enough metadata to verify tokenizer / vocab alignment, model name, vocab size, reward mode, generation settings, and the exact config used.

#### Engineering notes for `make reinforce-deltas`

- keep GPU memory reasonable on RTX 4090 by avoiding storage of a full `[B, N, T, |V|]` tensor when not necessary
- accumulate the score-function terms online or in microbatches rather than retaining every large logits tensor
- keep tokenizer / vocab index alignment explicit at all times; the same canonical token order must be used for embeddings, logits, saved deltas, and the vLLM processor
- if a baseline / variance-reduction term is introduced later, document it explicitly; the implementation requested here should still preserve the exact estimator above unless a mathematically equivalent transformation is documented
- keep the TeX plotting path incremental: append metrics to JSONL first, regenerate a single stable `training_curves.tex`, and only run LaTeX periodically so plotting does not dominate wall-clock time

### `make reinforce-encoder`

Purpose: first do **PCA over the LLM token embeddings**, then learn a shared FFN that maps reduced token embeddings to token bias values, and use those values inside the policy during REINFORCE training.

Let:
- `E_a \in \mathbb{R}^{d}` be the original embedding of token `a`
- `P(E_a) \in \mathbb{R}^{k}` be the PCA-reduced embedding
- `b_\theta(a) := \mathrm{FFN}_\theta(P(E_a)) \in \mathbb{R}`

Then define the policy

\[
p_\theta(y_t \mid h_t)
=
\operatorname{softmax}(\ell(h_t)+b_\theta(\cdot))_{y_t},
\]

where the bias vector is given by the FFN outputs over the vocabulary.

The sequence objective is

\[
J(\theta)
=
\mathbb{E}_{y_{1:T}\sim p_\theta(\cdot\mid x)}[r(y_{1:T})].
\]

The log-policy gradient is

\[
\nabla_\theta \log p_\theta(a\mid h)
=
\nabla_\theta b_\theta(a)
-
\sum_{b}
p_\theta(b\mid h)\,\nabla_\theta b_\theta(b).
\]

Therefore, the exact REINFORCE gradient is

\[
\nabla_\theta J(\theta)
=
\mathbb{E}_{y_{1:T}\sim p_\theta}
\left[
r(y_{1:T})
\sum_{t=1}^{T}
\left(
\nabla_\theta b_\theta(y_t)
-
\sum_{b}
p_\theta(b\mid y_{<t},x)\,\nabla_\theta b_\theta(b)
\right)
\right].
\]

For `B` prompts and `N` sampled trajectories per prompt, the unbiased Monte Carlo estimator is

\[
\widehat{\nabla_\theta J}
=
\frac{1}{BN}
\sum_{i=1}^{B}
\sum_{m=1}^{N}
r\!\left(y^{(i,m)}_{1:T_{i,m}}\right)
\sum_{t=1}^{T_{i,m}}
\left(
\nabla_\theta b_\theta(y^{(i,m)}_t)
-
\sum_{b}
p_\theta(b\mid y^{(i,m)}_{<t},x_i)\,\nabla_\theta b_\theta(b)
\right),
\]

with

\[
b_\theta(a)=\mathrm{FFN}_\theta(P(E_a)).
\]

The gradient-ascent update is

\[
\theta \leftarrow \theta + \eta \,\widehat{\nabla_\theta J}.
\]

#### Required implementation details for `make reinforce-encoder`

- extract the LLM token embedding matrix from the configured source in canonical vocabulary order
- fit PCA once, or according to config if later extended, to reduce token embeddings to dimension `k = CONFIG_REINFORCE_ENCODER_PCA_DIM`
- precompute reduced embeddings for all vocabulary tokens and save the PCA artifact
- define an FFN `b_\theta(a)=\mathrm{FFN}_\theta(P(E_a))` whose architecture is fully Kconfig-driven
- during training, compute the vocabulary bias vector from the FFN outputs and use that vector inside the softmax policy
- sample `N = CONFIG_REINFORCE_NUM_TRAJECTORIES` trajectories per prompt, compute rewards, and apply the REINFORCE **gradient-ascent** update for `θ`
- periodically evaluate and save:
  - PCA artifact
  - FFN checkpoint
  - exported bias vector when useful for inference/evaluation compatibility
- ensure the exported bias vector is directly reusable by the existing vLLM logits-processor path for `make eval-cp`, `make eval-pc`, and `make test`
- collect and persist, at minimum, the following step-level statistics: mean reward, reward std, correctness rate, length rate, mean generated length in tokens, fraction of trajectories that hit the generation cap, mean token log-probability, policy entropy, gradient norm, update norm, FFN parameter norm, FFN max absolute weight, exported-bias mean / std / max-abs, fraction of finite gradient entries, and periodic validation score when evaluation is triggered
- define `length rate` as the mean generated output token count divided by `CONFIG_REINFORCE_MAX_GEN_TOKENS` for the current training step
- define `correctness rate` as the batch mean of the correctness component used by the reward function before any length penalty is applied
- maintain a TeX plot source during training, update it every `CONFIG_REINFORCE_PLOT_TEX_EVERY` steps, and compile it to PDF every `CONFIG_REINFORCE_PLOT_PDF_EVERY` steps using `CONFIG_REINFORCE_PDFLATEX_BIN`
- the TeX plots must include at least reward, length rate, and correctness rate as functions of training step, and should also include the additional diagnostics above when enabled

#### Suggested artifacts for `make reinforce-encoder`

Save artifacts like:

```text
delta/outputs/<run_name>/reinforce_encoder/<timestamp>/
  config_snapshot.json
  metadata.json
  pca.joblib
  token_embedding_manifest.json
  reduced_embeddings.npy
  train_log.jsonl
  metrics_history.jsonl
  plots/
    training_curves.tex
    training_curves.pdf
    training_curves_step_*.pdf
  checkpoint_step_*.pt
  checkpoint_best.pt
  exported_bias_step_*.npy
  eval_history.jsonl
```

Each checkpoint should include the PCA config, FFN architecture config, tokenizer / vocab identifiers, embedding source, and enough metadata to re-materialize the full token-aligned bias vector deterministically.

#### Performance and memory note for `make reinforce-encoder`

`reinforce-encoder` may require computing the softmax-normalization expectation over the **full vocabulary** at every decoding step. The implementation should therefore be designed carefully for performance and memory on RTX 4090, including reuse of precomputed reduced embeddings, efficient FFN evaluation over the vocabulary, microbatching where needed, and avoiding unnecessary copies of `[|V|, hidden_dim]` activations.

### Validation steps for the new REINFORCE targets

The updated plan should require validation steps such as:

- verify that the configured number of trajectories per prompt is actually sampled and logged
- verify that rewards are computed on completed trajectories, not partial prefixes
- verify that checkpoint deltas or encoder-exported biases load cleanly into the existing evaluation / test path
- verify tokenizer / vocab alignment between training, saved artifacts, and vLLM evaluation
- verify that gradient / update tensors are finite and have the expected shapes
- verify that the training metrics JSONL grows during training and includes reward, length rate, and correctness rate
- verify that the maintained TeX plot source stays syntactically valid throughout training
- verify that PDF plot refreshes happen periodically during training rather than only at the end
- verify that `make reinforce-encoder` can export a full token-aligned bias vector without changing token order

## REINFORCE metric plotting requirement

For both `make reinforce-deltas` and `make reinforce-encoder`, the implementation must maintain training curves as TeX artifacts during training rather than generating them only after the run ends.

Use a TeX-first plotting pipeline, for example standalone `pgfplots` / TikZ documents, so that the canonical plot source is human-readable and versionable. The training loop should:

- append step-level metrics to a machine-readable history file such as `metrics_history.jsonl`
- regenerate a stable `training_curves.tex` from the accumulated history every `CONFIG_REINFORCE_PLOT_TEX_EVERY` steps
- compile that TeX file to PDF every `CONFIG_REINFORCE_PLOT_PDF_EVERY` steps
- keep the TeX source and the latest PDF under the run artifact directory
- fail loudly, or at minimum emit a clear warning in the run log, if TeX generation or PDF compilation stops working

At minimum, each training plot bundle must include:

1. reward vs. training step
2. correctness rate vs. training step
3. length rate vs. training step

It should also include additional diagnostics that materially help debug REINFORCE stability on RTX 4090, such as:

4. mean generated length in tokens vs. step
5. policy entropy vs. step
6. mean token log-probability vs. step
7. gradient norm vs. step
8. update norm vs. step
9. fraction of trajectories hitting the generation cap vs. step
10. validation score vs. evaluation step
11. parameter-magnitude summaries (`δ` stats for `reinforce-deltas`, FFN/exported-bias stats for `reinforce-encoder`)

The plot writer should avoid creating one TeX file per step. Maintain one canonical `training_curves.tex` plus periodic PDF refreshes, with optional checkpoint-tagged PDF snapshots at save/eval boundaries when useful.

## Shared config loader requirement

Create `eval/load_kconfig.sh` as the shell normalization layer.

It should:
- fail clearly if `.config` is missing
- source `.config` safely
- normalize booleans
- map Kconfig symbols to convenient shell variables
- validate required fields
- parse and normalize relevant values before invoking scripts

At minimum, it should expose values like:

- `MODEL_NAME_OR_PATH`
- `MODEL_BACKEND`
- `DEVICE`
- `TRUST_REMOTE_CODE`
- `APPLY_CHAT_TEMPLATE`
- `MODEL_ARGS_EXTRA`
- `OUTPUT_ROOT`
- `RUN_NAME`
- `LM_EVAL_TASK`
- `LM_EVAL_BATCH_SIZE`
- `LM_EVAL_NUM_FEWSHOT`
- `LM_EVAL_LIMIT`
- `LM_EVAL_LOG_SAMPLES`
- `DELTA_METHOD`
- `DELTA_TASK`
- `DELTA_SPLIT`
- `DELTA_MAX_STEPS`
- `DELTA_SEED`
- `DELTA_LR`
- `DELTA_INIT_VALUE`
- `DELTA_REWARD_MODE`
- `DELTA_TAU`
- `DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE`
- `DELTA_MAX_LENGTH`
- `DELTA_RESUME_PATH`
- `DELTA_OUTPUT_DIR`
- `DELTA_CHECKPOINT_EVERY`
- `DELTA_SAVE_BEST`
- `DELTA_KEEP_LAST`
- `DELTA_TRAIN_LIMIT`
- `CP_EVAL_TASK`
- `CP_EVAL_SPLIT`
- `CP_EVAL_BATCH_SIZE`
- `CP_EVAL_NUM_FEWSHOT`
- `CP_EVAL_LOG_SAMPLES`
- `CP_EVAL_CHECKPOINT_ROOT`
- `CP_EVAL_GLOB`
- `CP_EVAL_VAL_INDICES`
- `TEST_TASK`
- `TEST_SPLIT`
- `TEST_BATCH_SIZE`
- `TEST_NUM_FEWSHOT`
- `TEST_LOG_SAMPLES`
- `TEST_BEST_CHECKPOINT_FILE`
- `TEST_EXPLICIT_CHECKPOINT_PATH`
- `TEST_INDICES`
- `REINFORCE_NUM_TRAJECTORIES`
- `REINFORCE_LR`
- `REINFORCE_BATCH_SIZE`
- `REINFORCE_NUM_STEPS`
- `REINFORCE_NUM_EPOCHS`
- `REINFORCE_MAX_GEN_TOKENS`
- `REINFORCE_TEMPERATURE`
- `REINFORCE_TOP_P`
- `REINFORCE_TOP_K`
- `REINFORCE_SEED`
- `REINFORCE_REWARD_FN`
- `REINFORCE_SAVE_EVERY`
- `REINFORCE_EVAL_EVERY`
- `REINFORCE_DELTAS_INIT`
- `REINFORCE_DELTAS_OUTPUT_PATH`
- `REINFORCE_DELTAS_CHECKPOINT_DIR`
- `REINFORCE_ENCODER_PCA_DIM`
- `REINFORCE_ENCODER_PCA_FIT_SAMPLE_SIZE`
- `REINFORCE_ENCODER_EMBEDDING_SOURCE`
- `REINFORCE_ENCODER_HIDDEN_DIMS`
- `REINFORCE_ENCODER_ACTIVATION`
- `REINFORCE_ENCODER_DROPOUT`
- `REINFORCE_ENCODER_OUTPUT_PATH`
- `REINFORCE_ENCODER_CHECKPOINT_DIR`

Python entrypoints may read `.config` directly or consume a normalized env exported by `load_kconfig.sh`, but the normalization logic should be single-sourced rather than reimplemented in multiple places.

---

## Environment setup files

Create `eval/requirements-lm-eval.txt` with the minimal packages needed for:

- local Hugging Face `lm_eval` runs
- MATH answer checking
- the delta-learning scripts if they depend on standard Python packages beyond the stdlib
- the pinned vLLM package version required for checkpoint evaluation / test with a custom logits processor

In `eval/README.md`, document a setup flow like:

1. create and activate a fresh Python environment
2. clone `EleutherAI/lm-evaluation-harness`
3. install it in editable mode
4. install the HF backend extras
5. install any additional math-task dependencies
6. log in to Hugging Face if gated models are used

Do not assume the harness is already installed.

---

## Default config file

Create `configs/default.config` as a checked-in baseline config.

It should include reasonable defaults for:

- model name / path
- backend
- device
- lm-eval task and batch size
- delta-learning method and checkpoint cadence
- checkpoint root
- validation-index list

A sample shape would be:

```text
CONFIG_WORKFLOW_ENABLE=y
CONFIG_MODEL_NAME_OR_PATH="meta-llama/Meta-Llama-3-8B-Instruct"
CONFIG_MODEL_BACKEND="hf"
CONFIG_DEVICE="cuda:0"
CONFIG_APPLY_CHAT_TEMPLATE=y
CONFIG_MODEL_ARGS_EXTRA=""
CONFIG_OUTPUT_ROOT="eval/outputs"
CONFIG_RUN_NAME=""

CONFIG_LM_EVAL_TASK="hendrycks_math"
CONFIG_LM_EVAL_BATCH_SIZE=1
CONFIG_LM_EVAL_NUM_FEWSHOT=0
CONFIG_LM_EVAL_LIMIT=""
CONFIG_LM_EVAL_LOG_SAMPLES=y

CONFIG_DELTA_ENABLE=y
CONFIG_DELTA_METHOD="spsa"
CONFIG_DELTA_TASK="hendrycks_math"
CONFIG_DELTA_SPLIT="train"
CONFIG_DELTA_MAX_STEPS=1000
CONFIG_DELTA_SEED=42
CONFIG_DELTA_LR="0.01"
CONFIG_DELTA_INIT_VALUE="0.0"
CONFIG_DELTA_REWARD_MODE="correctness"
CONFIG_DELTA_TAU="1.0"
CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE=2
CONFIG_DELTA_MAX_LENGTH=512
CONFIG_DELTA_RESUME_PATH=""
CONFIG_DELTA_OUTPUT_DIR="delta/outputs"
CONFIG_DELTA_CHECKPOINT_EVERY=50
CONFIG_DELTA_SAVE_BEST=y
CONFIG_DELTA_KEEP_LAST=0
CONFIG_DELTA_TRAIN_LIMIT=""

CONFIG_CP_EVAL_ENABLE=y
CONFIG_CP_EVAL_TASK="hendrycks_math"
CONFIG_CP_EVAL_SPLIT="validation"
CONFIG_CP_EVAL_BATCH_SIZE=1
CONFIG_CP_EVAL_NUM_FEWSHOT=0
CONFIG_CP_EVAL_LOG_SAMPLES=y
CONFIG_CP_EVAL_CHECKPOINT_ROOT="delta/outputs"
CONFIG_CP_EVAL_GLOB="checkpoint_step_*"
CONFIG_CP_EVAL_VAL_INDICES="0,3,7,18,22,41"

CONFIG_TEST_ENABLE=y
CONFIG_TEST_TASK="hendrycks_math"
CONFIG_TEST_SPLIT="test"
CONFIG_TEST_BATCH_SIZE=1
CONFIG_TEST_NUM_FEWSHOT=0
CONFIG_TEST_LOG_SAMPLES=y
CONFIG_TEST_BEST_CHECKPOINT_FILE=""
CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH=""
CONFIG_TEST_INDICES="2,5,8,13,21"
```

If the actual split names differ in the implementation, adapt them consistently and document that choice.

Also extend the checked-in default config with reasonable REINFORCE defaults, for example:

```text
CONFIG_REINFORCE_ENABLE=n
CONFIG_REINFORCE_NUM_TRAJECTORIES=4
CONFIG_REINFORCE_LR="0.001"
CONFIG_REINFORCE_BATCH_SIZE=1
CONFIG_REINFORCE_NUM_STEPS=100
CONFIG_REINFORCE_MAX_GEN_TOKENS=256
CONFIG_REINFORCE_TEMPERATURE="1.0"
CONFIG_REINFORCE_TOP_P="1.0"
CONFIG_REINFORCE_TOP_K=0
CONFIG_REINFORCE_SEED=42
CONFIG_REINFORCE_REWARD_FN="correctness"
CONFIG_REINFORCE_SAVE_EVERY=10
CONFIG_REINFORCE_EVAL_EVERY=25
CONFIG_REINFORCE_DELTAS_INIT="zeros"
CONFIG_REINFORCE_DELTAS_OUTPUT_PATH="delta/outputs/reinforce_deltas"
CONFIG_REINFORCE_DELTAS_CHECKPOINT_DIR="delta/outputs/reinforce_deltas/checkpoints"
CONFIG_REINFORCE_ENCODER_PCA_DIM=128
CONFIG_REINFORCE_ENCODER_PCA_FIT_SAMPLE_SIZE=0
CONFIG_REINFORCE_ENCODER_EMBEDDING_SOURCE="input_embedding"
CONFIG_REINFORCE_ENCODER_HIDDEN_DIMS="256,128"
CONFIG_REINFORCE_ENCODER_ACTIVATION="gelu"
CONFIG_REINFORCE_ENCODER_DROPOUT="0.0"
CONFIG_REINFORCE_ENCODER_OUTPUT_PATH="delta/outputs/reinforce_encoder"
CONFIG_REINFORCE_ENCODER_CHECKPOINT_DIR="delta/outputs/reinforce_encoder/checkpoints"
```

---

## Main `lm_eval` run script

Create `eval/run_hendrycks_math.sh`.

This script should:
- use robust bash: `set -euo pipefail`
- source `eval/load_kconfig.sh`
- validate required vars
- create a timestamped output directory
- construct the `lm_eval` command cleanly
- print the final command before running it
- save stdout/stderr to a log file
- support both smoke-test mode and full mode
- always save outputs under the configured output root

Use documented harness flags such as:
- `--model hf`
- `--model_args ...`
- `--tasks ...`
- `--device ...`
- `--batch_size ...`
- `--output_path ...`
- `--log_samples`
- `--limit ...`

The output layout should look like:

```text
eval/outputs/<model_slug>/<task>/<timestamp>/
  command.sh
  run.log
  results.json
  samples_*.jsonl
  metadata.json
```

Metadata should include the relevant `.config` values or a config snapshot.

---

## Prompt inspection script

Create `eval/inspect_hendrycks_math_prompt.sh`.

It should:
- source the shared config loader
- inspect prompts for the configured task/model/few-shot settings
- dump prompt text files to a stable output directory

This is important because prompt formatting and answer style strongly affect MATH evaluation.

---

## Delta-learning implementation

Create `delta/learn_deltas.py`.

This script is the entrypoint behind:

```bash
make learn-deltas
```

### Required behavior

It should:
- load normalized configuration
- initialize the delta parameters
- run the configured optimization loop
- compute the required full-vocabulary token-wise estimate for every token `a`
- use the configured reward mode for `Q(h,a)` rollouts / estimates
- pass the configured `max_length` to the LLM as the generation max output length
- log per-step or per-iteration metrics
- periodically save checkpoints according to `CONFIG_DELTA_CHECKPOINT_EVERY`
- save a final checkpoint at the end
- optionally save a best checkpoint if `CONFIG_DELTA_SAVE_BEST=y`
- support resume from `CONFIG_DELTA_RESUME_PATH`
- save metadata needed to interpret and evaluate checkpoints later

### Required token-wise delta-estimation requirement

`make learn-deltas` must explicitly compute, for **every token** `a` in the model vocabulary, a full-vocabulary token-wise Monte Carlo estimate whose semantics are:

```text
estimate[a] = (1/τ) · (1/N) ∑_{i=1}^{N} ( (1/M) ∑_{m=1}^{M} r(h_{i,m}, a, y_>^{(i,m)}) )
```

where:
- `τ` comes from `CONFIG_DELTA_TAU`
- `N` is **not** a separate hyperparameter; it is the number of resolved examples in the configured test-set index list from `.config` (that is, `N = len(CONFIG_TEST_INDICES)` after parsing and validation)
- `M` comes from `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE`
- `h_{i,m}` is the `m`-th sampled context along the model's own autoregressive trajectory for example `i`
- `y_>^{(i,m)}` is the continuation obtained after forcing token `a` at sampled context `h_{i,m}` and then rolling out the rest of the answer under the active decoding settings
- `r(h_{i,m}, a, y_>^{(i,m)})` uses the configured reward mode from `.config`

This requirement is **not optional**. The implementation must evaluate this estimate for the **full vocabulary**, not just:
- sampled actions
- top-`k` actions
- top-`p` actions
- actions seen in logged trajectories
- a pruned candidate set

### Required context-sampling semantics

The contexts used by `make learn-deltas` must be generated as follows:
- resolve the example set from the configured **test-set** index list in `.config`
- for each selected example `i`, start from its prompt as the initial context
- autoregressively advance the context using the token that the model itself would have sampled under the active decoding settings
- sample exactly `M` token positions along that self-sampled trajectory for the example
- denote those sampled contexts by `h_{i,1}, ..., h_{i,M}`

When progressing from one context to the next along an example trajectory, do **not** choose the next token manually, by oracle, or from the forced token `a`. Instead, append the token the model itself would have sampled “by itself” under the configured decoding settings and current delta state.

The intended contract is:
- let the configured test-set index list define the `N` examples
- for each example `i`, sample `M` token positions along the model's own trajectory
- for each sampled context `h_{i,m}`
- for each token `a` in the full vocabulary
- force `a` as the next token
- roll out the remaining continuation under the configured decoding / generation settings
- score the resulting completed output with the configured reward
- average over the `M` sampled token positions for the example
- average over the `N` configured examples
- scale the final per-token estimate by `1/τ`

If the implementation stores a running delta estimate, that estimate should be derived from this token-wise quantity. Do **not** replace this with a different estimator unless the plan explicitly documents it as an additional exact reparameterization of the same quantity.

#### Required config binding

At minimum, the token-wise estimator must be controlled by:
- `CONFIG_DELTA_TAU`
- `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE`
- `CONFIG_DELTA_REWARD_MODE`
- `CONFIG_DELTA_MAX_LENGTH`
- `CONFIG_TEST_INDICES` (which determines the `N` examples used by `make learn-deltas`)

#### Full-vocabulary behavior

“for every token” means every token in the model vocabulary used by the selected model / tokenizer.

So if the tokenizer vocabulary size is `|V|`, each estimation round must conceptually produce one scalar estimate per token:

```text
estimate[a] = (1/τ) · (1/N) ∑_{i=1}^{N} ( (1/M) ∑_{m=1}^{M} r(h_{i,m}, a, y_>^{(i,m)}) )
```

for all `a in {0, ..., |V|-1}`.

If batching is used for efficiency, that is fine, but the semantics must remain exactly the same.

#### Logging / artifact requirements

For each `learn-deltas` run, save enough metadata to recover:
- `τ`
- `N` as the number of resolved examples from `CONFIG_TEST_INDICES`
- `M` as the configured number of sampled token positions per example
- vocabulary size
- whether the implementation completed the full-vocabulary pass
- the exact resolved test indices used for delta learning
- the context-sampling rule used to produce `h_{i,m}`
- the decoding / generation settings used both for self-sampling contexts and for forced-token continuations
- whether any batching or sharding was used internally

Training logs should also expose, where feasible:
- the current estimation round
- vocabulary size processed
- number of configured examples `N`
- number of sampled token positions per example `M`
- elapsed wall-clock time per estimation round
- checkpoint-save events

#### Failure behavior

Fail clearly if:
- `CONFIG_DELTA_TAU <= 0`
- `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE <= 0`
- `CONFIG_TEST_INDICES` resolves to an empty set for `make learn-deltas`
- the implementation is configured in a way that would skip part of the vocabulary
- the selected backend cannot carry out the required full-vocabulary forced-token rollout procedure

### Reward-function requirement

The reward used by the action-value target

```text
Q(h,a):=\mathbb{E}\left[r\left(y_{1:T}\right)\mid h,a\right]
```

must be configurable from `.config`.

#### Supported reward modes

Support exactly these two options:

1. `correctness`

```text
r(y_{1:T}) = correctness
```

2. `correctness - length/max_length`

```text
r(y_{1:T}) = correctness - length/max_length
```

where:
- `correctness` is the configured correctness score for the completed answer
- `length` is measured by the number of **generated output tokens**
- `max_length` is a configurable positive integer

#### Required config binding

The reward configuration must come from Kconfig / `.config`, not from hardcoded constants.

At minimum:
- `CONFIG_DELTA_REWARD_MODE`
- `CONFIG_DELTA_MAX_LENGTH`

#### Generation-length propagation requirement

`CONFIG_DELTA_MAX_LENGTH` must propagate to the LLM generation call as the maximum allowed number of generated output tokens.

That same exact `max_length` value must also be used in the reward when the selected mode is:

```text
correctness - length/max_length
```

So there must be a single source of truth for this value.

#### Evaluation/logging requirements

For every training run and checkpoint, save enough metadata to recover:
- which reward mode was used
- what `max_length` was
- whether the run was capped at that generation length

Training logs and checkpoint-eval summaries should also expose, where available:
- correctness
- generated token length
- reward under the selected reward mode

#### Failure behavior

Fail clearly if:
- `CONFIG_DELTA_REWARD_MODE` is not one of the two supported values
- `CONFIG_DELTA_MAX_LENGTH <= 0`
- the generation backend cannot honor the configured max output length without an explicit documented fallback

### Checkpoint requirements

Checkpoint files should be saved **once in a while**, concretely via the config field:

- `CONFIG_DELTA_CHECKPOINT_EVERY`

Use a layout like:

```text
delta/outputs/<run_name_or_timestamp>/
  metadata.json
  train.log
  config.snapshot
  checkpoints/
    checkpoint_step_000050.pt
    checkpoint_step_000100.pt
    checkpoint_step_000150.pt
    ...
    checkpoint_best.pt
    checkpoint_final.pt
```

Each checkpoint should contain enough information to evaluate it later without ambiguity, such as:

- step / iteration number
- delta tensor / vector values
- optimizer state if applicable
- method name
- seed
- model identifier
- task / split info
- any relevant scalar hyperparameters

Also save a lightweight machine-readable index, e.g.:

```text
delta/outputs/<run>/checkpoints/checkpoints.jsonl
```

with one entry per checkpoint.

### Logging requirements

Training logs should include at least:
- step
- objective estimate
- selected reward mode
- configured `τ`
- configured `N`
- configured `M`
- configured `max_length`
- correctness
- generated output token length
- reward under the selected reward mode
- elapsed time
- whether a checkpoint was saved

### Failure behavior

Fail clearly if:
- no model is configured
- checkpoint cadence is invalid
- resume path does not exist
- task / split configuration is inconsistent

---

## Checkpoint utility helpers

Create `delta/checkpoint_utils.py`.

This helper should centralize:
- checkpoint save / load logic
- checkpoint discovery using a glob pattern
- sorting checkpoints in step order
- extracting step numbers from filenames
- writing a checkpoint manifest

Do not duplicate checkpoint-discovery logic across scripts.

---

## Validation/test subset helper

Create `delta/dataset_subset.py`.

This helper should:
- parse the comma-separated validation-index string and test-index string
- validate the indices
- select the subset from the deterministic dataset manifest
- expose both the selected records and the resolved integer indices

This helper is required because the user explicitly wants the validation set and the test set defined as comma-separated lists of Hendrycks MATH question indices in the configuration file.

---

## Evaluate all checkpoints

Create `delta/eval_checkpoints.py`.

This script is the entrypoint behind:

```bash
make eval-cp
```

### Required behavior

It should:
- load the normalized configuration
- discover **all** checkpoints under `CONFIG_CP_EVAL_CHECKPOINT_ROOT` using `CONFIG_CP_EVAL_GLOB`
- build or load the deterministic dataset manifest for the configured task/split
- parse `CONFIG_CP_EVAL_VAL_INDICES`
- select the validation subset corresponding to those indices
- evaluate every checkpoint on that exact subset
- save per-checkpoint metrics and a ranked summary

### Important behavior details

`make eval-cp` should evaluate **all** checkpoints, not just the latest one.

It must be easy to answer:
- which checkpoint performed best on the configured validation subset
- how performance changed over training
- which exact validation indices were used

### Output layout

Use a structure like:

```text
delta/outputs/<run>/checkpoint_eval/<timestamp>/
  metadata.json
  validation_manifest.jsonl
  resolved_val_indices.json
  per_checkpoint_metrics.jsonl
  summary.csv
  summary.json
  best_checkpoint.txt
  logs/
```

### Per-checkpoint outputs

For each checkpoint, save:
- checkpoint path
- parsed step number
- validation metrics
- number of validation examples
- config snapshot or a reference to it

If sample logging is enabled, also save raw generations / predictions for each checkpoint, but keep them organized to avoid collisions.

### Ranking behavior

The summary should rank checkpoints by a primary validation metric, and include step number for easy model selection.

If the delta-learning workflow used `CONFIG_DELTA_REWARD_MODE="correctness - length/max_length"`, the checkpoint-eval summary should include both:
- plain correctness metrics
- the reward-consistent validation score using that same reward mode and `max_length`

Make the ranking metric explicit in metadata and in the printed summary.

Also include a simple plot-friendly table format, even if you do not generate plots in this implementation.

### Failure behavior

Fail clearly if:
- no checkpoints are found
- the validation-index list is empty or malformed
- a validation index is out of range
- the dataset manifest cannot be constructed

---

## Test the best checkpoint

Create `delta/test_best_checkpoint.py`.

This script is the entrypoint behind:

```bash
make test
```

### Required behavior

It should:
- load the normalized configuration
- resolve the checkpoint to test:
  - first from `CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH` if provided
  - otherwise from `CONFIG_TEST_BEST_CHECKPOINT_FILE`
- fail clearly if the resolved checkpoint path does not exist
- build or load the deterministic dataset manifest for the configured test task/split
- parse `CONFIG_TEST_INDICES`
- select the exact test subset corresponding to those indices
- evaluate the chosen checkpoint on that exact subset
- save metrics, metadata, resolved test indices, and raw predictions if enabled

### Important behavior details

`make test` should run the **best checkpoint** from validation on the configured test subset.

The implementation must make it easy to answer:
- which checkpoint was tested
- where that checkpoint came from
- which validation summary selected it
- which exact test indices were used

### Output layout

Use a structure like:

```text
delta/outputs/<run>/test_eval/<timestamp>/
  metadata.json
  test_manifest.jsonl
  resolved_test_indices.json
  checkpoint_used.txt
  metrics.json
  predictions.jsonl
  logs/
```

### Failure behavior

Fail clearly if:
- the best-checkpoint file is missing
- the best-checkpoint file points to a nonexistent checkpoint
- the test-index list is empty or malformed
- a test index is out of range
- the dataset manifest cannot be constructed

---

## Connection between `learn-deltas`, `eval-cp`, and `test`

The plan must make the relationship explicit:

- `make learn-deltas` produces checkpoints periodically
- `make eval-cp` consumes those checkpoints and evaluates all of them on the validation subset from config

This relationship should be documented in both READMEs and reflected in output layout.

A good default is:
- `learn-deltas` writes checkpoints under one run directory
- `eval-cp` either uses the configured checkpoint root or the most recent run directory if that is how the repo already works

But do **not** silently guess in ambiguous cases. If multiple checkpoint roots are possible, require an explicit config value or print a clear error.

---

## Results summarizer

Keep `eval/summarize_results.py` for `lm_eval` run summaries.

Also add checkpoint-eval summary support somewhere appropriate, either by:
- extending `eval/summarize_results.py`, or
- creating a separate `delta` summary script if that is cleaner

At minimum, the user should be able to inspect:
- the best checkpoint
- all checkpoint scores
- the validation subset used
- the checkpoint and test subset used for the final test run

---

## README requirements

### `eval/README.md`

Write it as an operator guide, not a research note.

It should include:

1. what the `eval/` folder does
2. supported MATH task variants
3. environment setup
4. `make defconfig`
5. `make menuconfig`
6. `make lm-eval-smoke`
7. `make lm-eval-run`
8. `make lm-eval-inspect-prompts`
9. `make lm-eval-summarize`
10. how prompt inspection helps debug MATH answer-format issues

### `delta/README.md`

Write a separate short operator guide for the delta-learning workflow.

It should include:

1. what `make learn-deltas` does
2. where checkpoints are saved
3. what `CONFIG_DELTA_CHECKPOINT_EVERY` means
4. how `CONFIG_DELTA_REWARD_MODE` works
5. how `CONFIG_DELTA_TAU`, `CONFIG_TEST_INDICES` (counted after parsing), and `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE` define the required estimate
6. that `make learn-deltas` must compute the estimate

   ```text
   (1/τ)·(1/N) ∑_(i=1)^N ( (1/M) ∑_(m=1)^M r(h_i, a, y_>^((i,m))) )
   ```

   for every token in the vocabulary
7. how `CONFIG_DELTA_MAX_LENGTH` affects both reward normalization and the LLM generation cap
8. that `length` means generated output token count
9. what `make eval-cp` does
10. how `CONFIG_CP_EVAL_VAL_INDICES` defines the validation subset
11. that indices are comma-separated and 0-based
12. how to read the checkpoint-eval summary and identify the best checkpoint
13. what `make test` does
14. how `CONFIG_TEST_INDICES` defines the test subset
15. that test indices are comma-separated and 0-based
16. how to resume from a checkpoint if supported

### Reproducibility checklist

Include in the documentation:
- pin the exact harness commit or release if possible
- record model revision if using HF
- save exact command lines
- save config snapshots with both train and eval runs
- save the resolved validation-index list and dataset manifest used for checkpoint evaluation
- keep task / split / indexing logic stable across comparisons

---

## Behavioral requirements

### Make the workflow easy to operate

The user should be able to do:

```bash
make defconfig
make menuconfig
make learn-deltas
make reinforce-deltas
make eval-cp
make test
```

with minimal extra manual work.

### Do not silently guess

If required configuration is missing or ambiguous, fail loudly with an actionable error.

### Keep failure messages actionable

Examples:
- if `.config` is missing: tell the user to run `make defconfig` and `make menuconfig`
- if no checkpoints are found: tell the user which directory and glob were checked
- if the validation index string is malformed: show the bad token
- if an index is out of range: print the valid range and offending index

### Keep code simple

Prefer shell + Python scripts over a larger framework.

---

## Acceptance criteria

The implementation is complete only if all of the following work:

1. `make menuconfig` opens the interactive Kconfig editor and writes `.config`
2. `make learn-deltas` starts training and periodically saves checkpoints
3. `make learn-deltas` writes enough metadata to evaluate checkpoints later
4. `make eval-cp` discovers **all** checkpoints and evaluates them on the configured validation subset
5. `make eval-cp` writes `best_checkpoint.txt` for the top-ranked validation checkpoint
6. `make test` runs that best checkpoint on the configured test subset
7. the reward used inside `Q(h,a):=\mathbb{E}[r(y_{1:T})\mid h,a]` is configurable from `.config`
8. the only supported reward modes are exactly `correctness` and `correctness - length/max_length`
9. `CONFIG_DELTA_MAX_LENGTH` is used both for reward normalization and as the LLM max generated output length cap
10. `length` is measured as generated output token count
11. the validation subset and the test subset are defined by comma-separated lists of Hendrycks MATH question indices in `.config`
12. both subset types are interpreted as **0-based** indices into the deterministic manifest
13. malformed or out-of-range validation/test indices fail with clear errors
14. checkpoint-eval and test-eval artifacts include the resolved indices and the dataset manifest or an equivalent index mapping
15. train / checkpoint / validation / test artifacts record the selected reward mode and `max_length`
16. the README files contain copy-pasteable commands for:
   - setup
   - config initialization
   - local lm-eval smoke test
   - local lm-eval full run
   - delta learning
   - checkpoint evaluation
17. `make print-config` shows the resolved values, including the parsed validation-index string, test-index string, reward mode, and `max_length`
18. the checkpoint-eval summary makes it easy to identify the best checkpoint
19. the test-run summary makes it easy to see which checkpoint was tested and on which exact 0-based test indices
20. `make reinforce-deltas` is wired through Kconfig, Make, checkpointing, and evaluation compatibility
21. `make reinforce-encoder` is wired through Kconfig, Make, checkpointing, and evaluation compatibility
22. both REINFORCE targets maintain TeX training plots during training and refresh PDF exports periodically, not only after training ends

---

## Additional acceptance criteria for REINFORCE targets

### `make reinforce-deltas`

The implementation is not complete unless all of the following are true:

1. `make reinforce-deltas` runs end-to-end from configured prompts on `hendrycks_math`.
2. It samples the configured number of trajectories per prompt.
3. It updates `δ` using the exact gradient-ascent rule above.
4. It saves checkpoints and final deltas.
5. The learned deltas can be loaded by the existing inference / eval path.
6. Training logs show reward and gradient / update statistics.
7. TeX/PDF plots are maintained during training and include reward, length rate, and correctness rate.

### `make reinforce-encoder`

The implementation is not complete unless all of the following are true:

1. PCA is fit and saved with configurable target dimension.
2. The FFN architecture is fully config-driven.
3. It updates `θ` using the exact gradient-ascent rule above.
4. It saves PCA + FFN checkpoints + any exported bias artifacts.
5. It can run evaluation using the learned encoder-induced bias.
6. Training logs show reward and model / update statistics.
7. TeX/PDF plots are maintained during training and include reward, length rate, and correctness rate.

## Suggested operator flow

After implementation, the workflow should look like:

```bash
make defconfig
make menuconfig
make print-config
make learn-deltas
make eval-cp
make test
```

Optional debugging flow:

```bash
make lm-eval-smoke
make lm-eval-inspect-prompts
make lm-eval-run
make lm-eval-summarize
make reinforce-deltas
make reinforce-encoder
```

---

## Final instruction

Please implement all files, not just describe them. After creating them, show me:

1. the file tree
2. the contents of each new or modified file
3. one example `make menuconfig` flow
4. one example `make learn-deltas` command
5. one example `make reinforce-deltas` command
6. one example `make reinforce-encoder` command
7. one example `make eval-cp` command
8. one example `make test` command
9. one example smoke-test command
10. one example full `lm_eval` command
11. one example checkpoint-output directory
12. one example checkpoint-eval summary output
13. one example test-eval output directory
14. a brief explanation of how `.config` values map into the scripts, how validation/test indices are interpreted as 0-based manifest indices, how reward mode / `max_length` propagate into training and generation, and how REINFORCE checkpoints become vLLM-compatible bias artifacts


## Additional acceptance criteria for vLLM delta application

The implementation is not complete unless all of the following are true:

1. `make eval-cp` runs every checkpoint through the pinned vLLM logits processor path.
2. `make eval-pc` behaves as an alias of `make eval-cp`.
3. `make test` runs the selected best checkpoint through the same pinned vLLM logits processor path.
4. Each of those runs writes a machine-readable processor-verification artifact.
5. A vocabulary mismatch, tokenizer mismatch, processor-attachment failure, or failed numerical sanity check causes the run to fail loudly.
