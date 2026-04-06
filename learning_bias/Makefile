 SHELL := /bin/bash
BASE_DIR := $(shell pwd)
PYTHON   := python3

# Override with: make <target> CONFIG=path/to/my.config GPU=1
# Or: make menuconfig LB_CONFIG_FILE=configs/foo.cfg
CONFIG ?= .config
LB_CONFIG_FILE ?= $(CONFIG)
export LB_CONFIG_FILE
GPU ?=
export LB_GPU := $(GPU)

.PHONY: help menuconfig olddefconfig defconfig print-config verify-config \
        lm-eval-smoke lm-eval-run lm-eval-inspect-prompts lm-eval-summarize \
        baseline \
        learn-deltas reinforce-deltas build-clusters build-vocab-clusters \
        eval-cp eval-cp-logz eval-single test

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------

help:
	@echo "Learning Bias - available targets:"
	@echo ""
	@echo "  Configuration:"
	@echo "    make help              - show this help"
	@echo "    make menuconfig        - interactive config (CONFIG= or LB_CONFIG_FILE=)"
	@echo "    make defconfig         - create .config from default"
	@echo "    make olddefconfig      - apply defaults for new options"
	@echo "    make print-config      - print current config"
	@echo "    make verify-config     - verify config propagation"
	@echo ""
	@echo "  LM Eval:"
	@echo "    make lm-eval-smoke     - quick smoke test"
	@echo "    make lm-eval-run       - full eval run"
	@echo "    make lm-eval-inspect-prompts  - inspect prompts"
	@echo "    make lm-eval-summarize - summarize results"
	@echo ""
	@echo "  Baseline & learning:"
	@echo "    make baseline          - unmodified model on test subset"
	@echo "    make learn-deltas      - Monte Carlo delta estimation (+ FFN if ENCODER_ENABLE=y)"
	@echo "    make reinforce-deltas  - REINFORCE delta (+ FFN if ENCODER_ENABLE=y)"
	@echo "    make build-clusters    - build token-to-cluster map for tied REINFORCE"
	@echo "    make build-vocab-clusters - KMeans on LLM vocab embeddings"
	@echo ""
	@echo "  Checkpoints & test:"
	@echo "    make eval-cp           - evaluate checkpoints on validation"
	@echo "    make eval-cp-logz RUN_DIR=... - evaluate stored checkpoint logZ heads"
	@echo "    make eval-single CHECKPOINT=path [SPLIT=valid] - evaluate one checkpoint"
	@echo "    make test              - evaluate best checkpoint on test"
	@echo ""
	@echo "  Overrides: CONFIG=path/to.config  GPU=N  (e.g. make learn-deltas GPU=1)"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

menuconfig:
	KCONFIG_CONFIG="$(LB_CONFIG_FILE)" $(PYTHON) -m menuconfig Kconfig

olddefconfig:
	KCONFIG_CONFIG="$(LB_CONFIG_FILE)" $(PYTHON) -m olddefconfig Kconfig

defconfig:
	@if [ ! -f $(LB_CONFIG_FILE) ]; then \
		cp configs/default.config $(LB_CONFIG_FILE); \
		echo "Created $(LB_CONFIG_FILE) from configs/default.config"; \
	else \
		echo "$(LB_CONFIG_FILE) already exists. Remove it first or run 'make menuconfig'."; \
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
# Delta Learning
# ---------------------------------------------------------------------------

learn-deltas:
	$(PYTHON) delta/learn_deltas.py

# ---------------------------------------------------------------------------
# REINFORCE
# ---------------------------------------------------------------------------

reinforce-deltas:
	$(PYTHON) delta/reinforce_deltas.py

# ---------------------------------------------------------------------------
# Clustering (for cluster-tied REINFORCE)
# ---------------------------------------------------------------------------

build-clusters:
	$(PYTHON) delta/build_clusters.py

build-vocab-clusters:
	$(PYTHON) delta/build_vocab_clusters.py

# ---------------------------------------------------------------------------
# Checkpoint Evaluation & Test
# ---------------------------------------------------------------------------

eval-cp:
	$(PYTHON) delta/eval_checkpoints.py

eval-cp-logz:
	CP_EVAL_RUN_DIR="$(RUN_DIR)" $(PYTHON) delta/eval_checkpoints.py --run-dir "$(RUN_DIR)" --logz-only

eval-single:
	$(PYTHON) delta/eval_single_checkpoint.py --checkpoint $(CHECKPOINT) --split $(or $(SPLIT),valid)

test:
	$(PYTHON) delta/test_best_checkpoint.py
