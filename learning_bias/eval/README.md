# eval/ -- LM Evaluation Harness Integration

Operator guide for running `lm-eval` on `minerva_math` and GPQA with Kconfig-based configuration.

## Setup

```bash
# From the repo root
cd ..
pip install -e ".[hf,math]"

# Install learning_bias dependencies
cd learning_bias
pip install -r requirements.txt

# Create .config from defaults
make defconfig

# (Optional) Edit config interactively
make menuconfig
```

## Make Targets

### `make defconfig`
Creates `.config` from `configs/default.config` if it doesn't exist.

### `make menuconfig`
Opens the interactive Kconfig TUI editor. Writes `.config`.

### `make print-config`
Prints all resolved config values. Useful for debugging.

### `make lm-eval-smoke`
Runs `lm-eval` with `--limit 10` for a quick sanity check.

```bash
make lm-eval-smoke
```

Example with Mistral-7B-Instruct-v0.3 config:

```bash
make lm-eval-smoke LB_CONFIG_FILE=configs/targets/mistral7b_build_confirmatory_dataset.cfg
```

For instruct models, ensure chat-template handling is configured in Kconfig when
the selected task expects chat-style formatting.

### `make lm-eval-run`
Full evaluation run with all configured settings.

```bash
make lm-eval-run
```

### `make lm-eval-inspect-prompts`
Dumps the first 5 prompts for the configured task to `eval/prompt_dumps/`.
Important for debugging answer-format issues.

```bash
make lm-eval-inspect-prompts
```

### `make lm-eval-summarize`
Summarizes the most recent evaluation results.

```bash
make lm-eval-summarize
# Or specify a directory:
python3 eval/summarize_results.py --dir eval/outputs/path/to/run
```

## Output Layout

```
eval/outputs/<model_slug>/<task>/<timestamp>/
  command.sh      # Exact command used
  run.log         # stdout/stderr
  metadata.json   # Config snapshot
  results.json    # lm-eval results (if --output_path used)
  samples_*.jsonl # Per-task samples (if --log_samples)
```

## Prompt Inspection

Prompt formatting strongly affects MATH evaluation. Use `make lm-eval-inspect-prompts`
to see the exact prompts sent to the model. Check that:
- The prompt ends with "Solution:" (minerva_math) and includes 4 few-shot examples
- Chat template is applied if using an instruct model
- Few-shot examples (if any) are formatted correctly

## Troubleshooting

- **`lm-eval: command not found`**: Install the parent repo with `pip install -e ".[hf,math]"`
- **All scores = 0**: Add `--apply_chat_template` for instruct models (set in Kconfig)
- **`.config` not found**: Run `make defconfig` first
- **GPQA access errors**: GPQA is gated (`Idavidrein/gpqa`); accept dataset terms on HF and run `huggingface-cli login`
