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
        train-lora-split \
        learn-deltas learn-deltas-from-dataset reinforce-deltas build_counterfactual_dataset build-logz-dataset \
        calculate_log_z_from_dataset calculate_iwre_from_confirmatory_dataset calculate_A_B_from_confirmatory_dataset transform_iwre_with_tau transform_A_B_with_tau tune-c-k-tau tune-tau \
        build_confirmatory_dataset build-q-dataset build_q_dataset \
        build-answer-token-clusters build-vocab-embedding-clusters \
        eval-closed-form-cp eval-closed-form-cp-dym-ol-opt eval-reinforce-cp test \
        kill-gpu-processes kill-gpu

# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------

help:
	@echo "Learning Bias - available targets:"
	@echo ""
	@echo "  Configuration:"
	@echo "    make LB_CONFIG_FILE=configs/targets/<target>.cfg menuconfig  - interactive config for that target"
	@echo ""
	@echo ""
	@echo "  Baseline & learning:"
	@echo "    make baseline LB_CONFIG_FILE=configs/targets/baseline.cfg:"
	@echo "        Unmodified model on configured split"
	@echo ""
	@echo "    make train-lora-split LB_CONFIG_FILE=configs/targets/train_lora_split.cfg:"
	@echo "        GRPO LoRA train/eval on train/valid/test YAML splits"
	@echo ""
	@echo "    make train-lora-split TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg:"
	@echo "        Same via torchrun (DDP on N GPUs; align DEVICE with each rank)"
	@echo ""
	@echo "    make build_counterfactual_dataset LB_CONFIG_FILE=configs/targets/build_counterfactual_dataset.cfg:"
	@echo "        Generate counterfactual dataset"
	@echo ""
	@echo "    make build_confirmatory_dataset LB_CONFIG_FILE=configs/targets/build_confirmatory_dataset.cfg:"
	@echo "        Generate dataset (outputs + correctness)"
	@echo ""
	@echo "    make calculate_log_z_from_dataset INPUT=... OUTPUT_PT=... TAU=... NUM_SAMPLED_POSITIONS=...:"
	@echo "        Auto-detect JSONL or CSV and build log(z) checkpoint"	
	@echo ""
	@echo "    make calculate_iwre_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/calculate_iwre_from_confirmatory_dataset.cfg:"
	@echo "        Calculate IWRE(y) from confirmatory JSONL (supports multi-GPU)"
	@echo "        IWRE = importance-weighted reward estimator"
	@echo "        Requires IWRE_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
#	@echo "        **Formula:**"
#	@echo "        - Per token **y**, average over sampled positions: reward **r** times indicator that the token is **y**, divided by reference policy mass **π₀(y | prefix)**."
#	@echo "        \`\`\`"
#	@echo "        IWRE_hat(y) = (1/N) * sum_rows sum_{t in sampled(row)}"
#	@echo "                      1{token_t = y} * r(row) / pi0(y | prefix_t)"
#	@echo ""
#	@echo "        (1/M) * sum_j sum_k sum_l"
#	@echo "          1{ Y_{j,k,t_{j,k,l}} = y } / pi0( y | X_j, Y_{j,k,1 : t_{j,k,l}-1} ) * r(Y_{j,k})"
#	@echo "        \`\`\`"
	@echo ""
	@echo "    make calculate_A_B_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/calculate_A_B_from_confirmatory_dataset.cfg:"
	@echo "        Calculate per-token A(y), B(y) from confirmatory JSONL (supports multi-GPU)"
	@echo "        Requires AB_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo ""
	@echo "    make transform_iwre_with_tau INPUT=... TAU=... [OUTPUT_PT=...]"
	@echo "        Exact componentwise tau transform for IWRE .pt vector"
#	@echo "        **Transformation:** same length vector; for each component **y** (scalar entry):"
#	@echo "        \`\`\`"
#	@echo "        out[y] = log( 1 + (exp(1/tau) - 1) * in[y] )"
#	@echo "        \`\`\`"
#	@echo "        (equivalently: **log1p( (exp(1/tau)-1) * in[y] )** with domain check **1 + (...) * in[y] > 0**)"
	@echo ""
	@echo "    make transform_A_B_with_tau INPUT=... TAU=... [OUTPUT_PT=...]"
	@echo "        Componentwise transform for A/B tensor: out=A+exp(1/tau)*B"
	@echo ""
	@echo "    make LB_CONFIG_FILE=configs/targets/tune_c_k_tau.cfg tune-c-k-tau"
	@echo "        Grid-search over c, k and tau; writes per-c matrices and best transformed .pt"
	@echo ""
	@echo "    make LB_CONFIG_FILE=configs/targets/tune_tau.cfg tune-tau"
	@echo "        Tune tau with configurable skopt GP-BO or Optuna TPE backend"
	@echo ""
	@echo ""
	@echo "  Cluster builders:"
	@echo "    make LB_CONFIG_FILE=configs/targets/build_clusters.cfg build-answer-token-clusters:"
	@echo "        Corpus-answer token clustering"
	@echo ""
	@echo "    make LB_CONFIG_FILE=configs/targets/build_vocab_clusters.cfg build-vocab-embedding-clusters:"
	@echo "        Vocab embedding KMeans"
	@echo ""
	@echo ""
	@echo "  Checkpoint evaluation:"
	@echo "    make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg eval-closed-form-cp [CHECKPOINT=/path/to/checkpoint_or_vector.pt] [SPLIT=valid]:"
	@echo "        One checkpoint (Q/log(z), raw/cluster/ffn)"
	@echo ""


# Deprecated targets intentionally hidden from `make help`:
# - make LB_CONFIG_FILE=configs/targets/learn_deltas.cfg learn-deltas
# - make LB_CONFIG_FILE=configs/targets/learn_deltas_from_dataset.cfg learn-deltas-from-dataset
# - make LB_CONFIG_FILE=configs/targets/reinforce_deltas.cfg reinforce-deltas
# - make LB_CONFIG_FILE=configs/targets/eval_closed_form_cp_dym_ol_opt.cfg eval-closed-form-cp-dym-ol-opt
# - make LB_CONFIG_FILE=configs/targets/eval_reinforce_cp.cfg eval-reinforce-cp
# - make LB_CONFIG_FILE=configs/targets/test.cfg test
#	@echo "    make defconfig         - create .config from default"
#	@echo "    make olddefconfig      - apply defaults for new options"
#	@echo "    make print-config      - print current config"
#	@echo "    make verify-config     - verify config propagation"
#	@echo "    make help              - show this help"
#	@echo "    make lm-eval-smoke     - quick smoke test"
#	@echo "    make lm-eval-run       - full eval run"
#	@echo "    make lm-eval-inspect-prompts  - inspect prompts"
#	@echo "    make lm-eval-summarize - summarize results"
#	@echo "  Maintenance:"
#	@echo "    make kill-gpu-processes  - kill ALL NVIDIA GPU-using processes system-wide"
#	@echo "    make kill-gpu            - alias for kill-gpu-processes"
#	@echo ""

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

train-lora-split:
	@if [ -n "$(TORCHRUN_NPROC)" ]; then \
		torchrun --standalone --nproc_per_node=$(TORCHRUN_NPROC) delta/train_lora_split.py; \
	else \
		$(PYTHON) delta/train_lora_split.py; \
	fi

# ---------------------------------------------------------------------------
# Delta learning
# ---------------------------------------------------------------------------

learn-deltas:
	@PIPELINE_MODE="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config, get_delta_logz_pipeline_mode; cfg=load_config(); print(get_delta_logz_pipeline_mode(cfg))" )"; \
	if [ "$$PIPELINE_MODE" = "paper_z_first" ]; then \
		$(PYTHON) delta/build_counterfactual_dataset.py; \
	fi
	$(PYTHON) delta/learn_deltas.py

learn-deltas-from-dataset:
	$(PYTHON) delta/learn_deltas.py

build_counterfactual_dataset:
	$(PYTHON) delta/build_counterfactual_dataset.py

build-logz-dataset: build_counterfactual_dataset

build_confirmatory_dataset:
	$(PYTHON) delta/build_confirmatory_dataset.py

build-q-dataset: build_confirmatory_dataset

build_q_dataset: build_confirmatory_dataset
INPUT ?= /workspace/ofek-lm-evaluation-harness/learning_bias/7500_examples_derived.jsonl
OUTPUT_PT ?= /workspace/ofek-lm-evaluation-harness/learning_bias/log_estimation_from_dataset.pt
NUM_SAMPLED_POSITIONS ?=
TAU ?=
S ?=
K_LIST ?=
MODEL_NAME ?=
SEED ?=
BATCH_SIZE ?=
MAX_ROWS ?=
DTYPE ?=
DEVICES ?=
C ?=
C_LIST ?=

calculate_log_z_from_dataset:
	@if [ -z "$(strip $(INPUT))" ]; then \
		echo "INPUT is required. Example: make calculate_log_z_from_dataset INPUT=/path/to/file.{jsonl,csv} OUTPUT_PT=... TAU=..."; \
		exit 1; \
	fi
	@if [ -z "$(strip $(TAU))" ]; then \
		echo "TAU is required. Example: make calculate_log_z_from_dataset INPUT=... OUTPUT_PT=... TAU=1.0"; \
		exit 1; \
	fi
	@if [ -n "$(strip $(NUM_SAMPLED_POSITIONS))" ]; then \
		$(PYTHON) delta/log_estimation_from_dataset.py --input "$(INPUT)" --output-pt "$(OUTPUT_PT)" --num-sampled-positions "$(NUM_SAMPLED_POSITIONS)" --tau "$(TAU)"; \
	else \
		$(PYTHON) delta/log_estimation_from_dataset.py --input "$(INPUT)" --output-pt "$(OUTPUT_PT)" --tau "$(TAU)"; \
	fi

# IWRE = importance-weighted reward estimator.
# IWRE formula:
# \frac{1}{M} \sum_{j=1}^m \sum_{k=1}^{n_j} \sum_{\ell=1}^{m_{j, k}}
# \frac{\mathbf{1}\left\{Y_{j, k, t_{j, k, \ell}}=y\right\}}
# {\pi_0\left(y \mid X_j, Y_{j, k, 1: t_{j, k, \ell}-1}\right)} r\left(Y_{j, k}\right)
calculate_iwre_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'IWRE_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set IWRE_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_iwre_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

calculate_A_B_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'AB_NUM_SAMPLED_POSITIONS',0))" )}"; \
	K_LIST_ARG="$${K_LIST:-}"; \
	C_LIST_ARG="$${C_LIST:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_C_LIST',''))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_OUTPUT_PT_PATH',''))" )}"; \
	C_ARG="$${C:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_C','0.0'))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set AB_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$K_LIST_ARG" | tr -d '[:space:]')" ]; then \
		if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
			echo "S is required and must be > 0 (or set AB_NUM_SAMPLED_POSITIONS in config), unless K_LIST is provided."; \
			exit 1; \
		fi; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set AB_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_A_B_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\" --c \"$$C_ARG\""; \
	if [ -n "$$(echo "$$C_LIST_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --c-list \"$$C_LIST_ARG\""; fi; \
	if [ -n "$$(echo "$$K_LIST_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k-list \"$$K_LIST_ARG\""; fi; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

transform_iwre_with_tau:
	@INPUT_ARG="$${INPUT:-}"; \
	TAU_ARG="$${TAU:-}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required. Example: make transform_iwre_with_tau INPUT=/path/to/input.pt TAU=1.0 [OUTPUT_PT=/path/to/output.pt]"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required. Example: make transform_iwre_with_tau INPUT=/path/to/input.pt TAU=1.0"; \
		exit 1; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	INPUT_DIR="$${INPUT_ARG%/*}"; \
	INPUT_FILE="$${INPUT_ARG##*/}"; \
	INPUT_STEM="$${INPUT_FILE%.pt}"; \
	if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_tau_"$$TAU_ARG"_transformed.pt; \
	fi; \
	$(PYTHON) delta/transform_iwre_with_tau.py --input-pt "$$INPUT_ARG" --tau "$$TAU_ARG" --output-pt "$$OUTPUT_ARG"

transform_A_B_with_tau:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_TRANSFORM_INPUT_PT_PATH',''))" )}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_TRANSFORM_TAU',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set AB_TRANSFORM_INPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required (or set AB_TRANSFORM_TAU in config)."; \
		exit 1; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		OUTPUT_ARG="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_TRANSFORM_OUTPUT_PT_PATH',''))" )"; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		INPUT_DIR="$${INPUT_ARG%/*}"; \
		INPUT_FILE="$${INPUT_ARG##*/}"; \
		INPUT_STEM="$${INPUT_FILE%.pt}"; \
		if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_tau_"$$TAU_ARG"_ab_transformed.pt; \
	fi; \
	$(PYTHON) delta/transform_A_B_with_tau.py --input-pt "$$INPUT_ARG" --tau "$$TAU_ARG" --output-pt "$$OUTPUT_ARG"

tune-c-k-tau:
	$(PYTHON) delta/tune_k_tau.py

tune-tau:
	$(PYTHON) delta/tune_tau.py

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

# ---------------------------------------------------------------------------
# Checkpoint evaluation
# ---------------------------------------------------------------------------

eval-closed-form-cp:
	@CMD="$(PYTHON) delta/eval_closed_form_cp.py"; \
	if [ -n "$(strip $(CHECKPOINT))" ]; then CMD="$$CMD --checkpoint \"$(CHECKPOINT)\""; fi; \
	if [ -n "$(strip $(SPLIT))" ]; then CMD="$$CMD --split \"$(SPLIT)\""; fi; \
	eval $$CMD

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
