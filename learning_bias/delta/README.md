# delta/ -- Delta Learning, Encoder Learning, REINFORCE, and Evaluation

Operator guide for learning decode-time token biases and evaluating checkpoints.

## Quick Start

```bash
cd learning_bias
make defconfig
make menuconfig       # Configure model, indices, reward mode, etc.
make print-config     # Verify configuration
make learn-deltas     # Learn delta vector via MC estimation
make eval-cp          # Evaluate all checkpoints on validation subset
make test             # Test best checkpoint on test subset
```

## Learning Targets

### `make learn-deltas`

Computes a full-vocabulary token-wise Monte Carlo estimate:

```
estimate[a] = (1/tau) * (1/N) * sum_i( (1/M) * sum_m( r(h_{i,m}, a, y_>^{i,m}) ) )
```

for **every token** `a` in `{0, ..., |V|-1}`, where:

- `tau` = `CONFIG_DELTA_TAU`
- `N` = number of examples from `CONFIG_TEST_INDICES` (not independently configurable)
- `M` = `CONFIG_DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE`
- `r(...)` uses `CONFIG_DELTA_REWARD_MODE`
- `max_length` = `CONFIG_DELTA_MAX_LENGTH` (generation cap AND reward denominator)

Contexts are advanced by appending the token the model would have sampled
under the active decoding settings (not by oracle or forced token).

Checkpoints are saved every `CONFIG_DELTA_CHECKPOINT_EVERY` steps.

### `make learn-encoder`

Same MC target as `learn-deltas`, but trains a PCA+FFN encoder instead of
storing one scalar per token. When `CONFIG_ENCODER_PCA_ENABLE=y`, embeddings
are PCA-reduced to `CONFIG_ENCODER_PCA_DIM` dimensions before the FFN.
When disabled, the FFN receives raw embeddings.

### `make reinforce-deltas`

REINFORCE gradient ascent for a global logit-bias vector delta:
- Policy: `p_delta(y_t|h_t) = softmax(logits(h_t) + delta)[y_t]`
- Gradient: exact REINFORCE estimator over B prompts x N trajectories
- Update: `delta <- delta + eta * grad_hat`
- Training plots maintained during training (TeX + PDF)

### `make reinforce-encoder`

REINFORCE gradient ascent for a PCA+FFN encoder-induced bias:
- Policy: `p_theta(y_t|h_t) = softmax(logits(h_t) + b_theta(.))[y_t]`
- Where `b_theta(a) = FFN_theta(P(E_a))`
- PCA is optional (`CONFIG_REINFORCE_ENCODER_PCA_ENABLE`)
- Training plots maintained during training

## Checkpoint Evaluation

### `make eval-cp` (alias: `make eval-pc`)

Discovers ALL checkpoints, compiles each into a logits processor,
verifies it, and evaluates on `CONFIG_CP_EVAL_VAL_INDICES`.

Writes: `summary.csv`, `summary.json`, `best_checkpoint.txt`,
per-checkpoint verification artifacts.

### `make test`

Evaluates the best checkpoint (from `best_checkpoint.txt` or
`CONFIG_TEST_EXPLICIT_CHECKPOINT_PATH`) on `CONFIG_TEST_INDICES`.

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

Two modes, configured via `CONFIG_DELTA_REWARD_MODE` or `CONFIG_REINFORCE_REWARD_FN`:

1. `correctness` -- binary 0/1 via SymPy-based `is_equiv` from minerva_math
2. `correctness - length/max_length` -- correctness minus generated tokens / max_length

`length` = number of generated output tokens.
`max_length` = `CONFIG_DELTA_MAX_LENGTH`, used both as generation cap and reward denominator.

## vLLM Processor Path

`make eval-cp` and `make test` compile learned deltas into a logits processor.
Each run writes a `vllm_processor_verification.json` proving the processor is
active and numerically correct. If verification fails, the run aborts.

Changing the vLLM version (`CONFIG_VLLM_VERSION_PIN`) requires re-validating
the processor adapter.

## Reproducibility

- Save `.config` snapshots with every run (automatic)
- Save resolved index lists in run metadata (automatic)
- Pin the lm-eval harness commit
- Record model revision if using HuggingFace
- Keep task/split/indexing logic stable across comparisons
