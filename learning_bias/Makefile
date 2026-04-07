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
        learn-deltas reinforce-deltas \
        build-answer-token-clusters build-vocab-embedding-clusters \
        build-clusters build-vocab-clusters \
        eval-closed-form-cp eval-closed-form-cp-dym-ol-opt eval-reinforce-cp test \
        kill-gpu-processes kill-gpu

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------

help:
	@echo "Learning Bias - available targets:"
	@echo ""
	@echo "  Configuration:"
	@echo "    make help              - show this help"
	@echo "    make menuconfig        - interactive config (designation-scoped)"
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
	@echo "    make baseline          - unmodified model on configured split"
	@echo "    make learn-deltas      - Monte Carlo closed-form bias estimation"
	@echo "    make reinforce-deltas  - REINFORCE bias optimization"
	@echo ""
	@echo "  Cluster builders:"
	@echo "    make build-answer-token-clusters      - corpus-answer token clustering"
	@echo "    make build-vocab-embedding-clusters   - vocab embedding KMeans clustering"
	@echo "    make build-clusters / build-vocab-clusters - deprecated aliases"
	@echo ""
	@echo "  Checkpoint evaluation:"
	@echo "    make eval-closed-form-cp - evaluate exactly one checkpoint (Q/log(z), raw/cluster/ffn)"
	@echo "    make eval-closed-form-cp-dym-ol-opt - evaluate checkpoint directory with warmstart FFN from cp to cp"
	@echo "    make eval-reinforce-cp   - evaluate multiple checkpoints with online plots"
	@echo "    make test                - evaluate best checkpoint on test"
	@echo ""
	@echo "  Maintenance:"
	@echo "    make kill-gpu-processes  - kill ALL NVIDIA GPU-using processes system-wide"
	@echo "    make kill-gpu            - alias for kill-gpu-processes"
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
# Baseline (unmodified model)
# ---------------------------------------------------------------------------

baseline:
	$(PYTHON) delta/run_baseline.py

# ---------------------------------------------------------------------------
# Delta learning
# ---------------------------------------------------------------------------

learn-deltas:
	$(PYTHON) delta/learn_deltas.py

# ---------------------------------------------------------------------------
# REINFORCE
# ---------------------------------------------------------------------------

reinforce-deltas:
	$(PYTHON) delta/reinforce_deltas.py

# ---------------------------------------------------------------------------
# Clustering builders
# ---------------------------------------------------------------------------

build-answer-token-clusters:
	$(PYTHON) delta/build_clusters.py

build-vocab-embedding-clusters:
	$(PYTHON) delta/build_vocab_clusters.py

build-clusters:
	@echo "DEPRECATED: use 'make build-answer-token-clusters' instead."
	$(MAKE) build-answer-token-clusters

build-vocab-clusters:
	@echo "DEPRECATED: use 'make build-vocab-embedding-clusters' instead."
	$(MAKE) build-vocab-embedding-clusters

# ---------------------------------------------------------------------------
# Checkpoint evaluation
# ---------------------------------------------------------------------------

eval-closed-form-cp:
	$(PYTHON) delta/eval_closed_form_cp.py

eval-closed-form-cp-dym-ol-opt:
	$(PYTHON) delta/eval_closed_form_cp_dym_ol_opt.py

eval-reinforce-cp:
	$(PYTHON) delta/eval_reinforce_cp.py

test:
	$(PYTHON) delta/test_best_checkpoint.py

kill-gpu-processes:
	@if ! command -v nvidia-smi >/dev/null 2>&1; then \
		echo "nvidia-smi not found; nothing to kill."; \
		exit 0; \
	fi
	@PASS=0; \
	while true; do \
		PASS=$$((PASS + 1)); \
		PIDS="$$( { nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null; nvidia-smi --query-accounted-apps=pid --format=csv,noheader,nounits 2>/dev/null; } | sed 's/[[:space:]]//g' | awk '/^[0-9]+$$/' | sort -u )"; \
		if [ -z "$$PIDS" ]; then \
			if [ "$$PASS" -eq 1 ]; then \
				echo "No NVIDIA GPU processes found."; \
			else \
				echo "GPU cleanup complete after $$((PASS - 1)) pass(es)."; \
			fi; \
			break; \
		fi; \
		echo "Pass $$PASS: killing NVIDIA GPU processes (system-wide): $$PIDS"; \
		for PID in $$PIDS; do kill -9 $$PID >/dev/null 2>&1 || true; done; \
		sleep 1; \
		if [ "$$PASS" -ge 10 ]; then \
			echo "Reached max cleanup passes (10). Some GPU processes may still be alive."; \
			break; \
		fi; \
	done

kill-gpu: kill-gpu-processes
