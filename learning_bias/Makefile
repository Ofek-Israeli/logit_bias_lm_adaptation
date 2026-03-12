 SHELL := /bin/bash
BASE_DIR := $(shell pwd)
PYTHON   := python3

# Override with: make <target> CONFIG=path/to/my.config
CONFIG ?= .config
export LB_CONFIG_FILE := $(CONFIG)

.PHONY: menuconfig olddefconfig defconfig print-config verify-config \
        lm-eval-smoke lm-eval-run lm-eval-inspect-prompts lm-eval-summarize \
        baseline \
        learn-deltas learn-encoder reinforce-deltas reinforce-encoder \
        eval-cp eval-pc test

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

menuconfig:
	$(PYTHON) -m menuconfig Kconfig

olddefconfig:
	$(PYTHON) -m olddefconfig Kconfig

defconfig:
	@if [ ! -f $(CONFIG) ]; then \
		cp configs/default.config $(CONFIG); \
		echo "Created $(CONFIG) from configs/default.config"; \
	else \
		echo "$(CONFIG) already exists. Remove it first or run 'make menuconfig'."; \
	fi

print-config:
	@$(PYTHON) -c "import sys; sys.path.insert(0, 'delta'); from config_loader import load_config; cfg = load_config(); [print(f'  {k} = {cfg[k]}') for k in sorted(cfg)]"

verify-config:
	$(PYTHON) scripts/verify_config_propagation.py

# ---------------------------------------------------------------------------
# LM Eval
# ---------------------------------------------------------------------------

lm-eval-smoke:
	SMOKE=1 bash eval/run_lm_eval.sh

lm-eval-run:
	bash eval/run_lm_eval.sh

lm-eval-inspect-prompts:
	bash eval/inspect_prompts.sh

lm-eval-summarize:
	$(PYTHON) eval/summarize_results.py

# ---------------------------------------------------------------------------
# Baseline (unmodified model on test indices)
# ---------------------------------------------------------------------------

baseline:
	$(PYTHON) delta/run_baseline.py

# ---------------------------------------------------------------------------
# Delta / Encoder Learning
# ---------------------------------------------------------------------------

learn-deltas:
	$(PYTHON) delta/learn_deltas.py

learn-encoder:
	$(PYTHON) delta/learn_encoder.py

# ---------------------------------------------------------------------------
# REINFORCE
# ---------------------------------------------------------------------------

reinforce-deltas:
	$(PYTHON) delta/reinforce_deltas.py

reinforce-encoder:
	$(PYTHON) delta/reinforce_encoder.py

# ---------------------------------------------------------------------------
# Checkpoint Evaluation & Test
# ---------------------------------------------------------------------------

eval-cp:
	$(PYTHON) delta/eval_checkpoints.py

eval-pc: eval-cp

test:
	$(PYTHON) delta/test_best_checkpoint.py
