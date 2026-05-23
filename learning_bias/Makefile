SHELL := /bin/bash
BASE_DIR := $(shell pwd)
# Prefer Miniforge RAPIDS env when installed (see docs / install script in CI images).
RAPIDS_PYTHON := /opt/miniforge3/envs/rapids/bin/python3
# Override with: make <target> PYTHON=python3.11
# Prefer Python 3.10+ (matches install_macos_apple_silicon.sh / install_requirements.sh).
PYTHON ?= $(shell \
	if [ -x $(RAPIDS_PYTHON) ]; then echo $(RAPIDS_PYTHON); \
	elif command -v python3.11 >/dev/null 2>&1 && python3.11 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then echo python3.11; \
	elif command -v python3.10 >/dev/null 2>&1 && python3.10 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then echo python3.10; \
	else echo python3; fi)
# CuPy/RAPIDS look up CUDA libraries via CONDA_PREFIX when using env python directly.
ifeq ($(PYTHON),$(RAPIDS_PYTHON))
export CONDA_PREFIX := /opt/miniforge3/envs/rapids
endif

# Override with: make <target> CONFIG=path/to/my.config GPU=1
# Or: make menuconfig LB_CONFIG_FILE=configs/foo.cfg
CONFIG ?= .config
LB_CONFIG_FILE ?= $(CONFIG)
export LB_CONFIG_FILE
GPU ?=
export LB_GPU := $(GPU)

.PHONY: help menuconfig olddefconfig defconfig print-config verify-config \
        lm-eval-smoke lm-eval-run lm-eval-inspect-prompts lm-eval-summarize \
        train-lora-split \
        learn-deltas learn-deltas-from-dataset reinforce-deltas build_counterfactual_dataset build-logz-dataset \
        calculate_log_z_from_dataset calculate_iwre_from_confirmatory_dataset calculate_A_B_from_confirmatory_dataset calculate_c_d calculate_row_token_mass_from_confirmatory_dataset calculate_p_ns_from_confirmatory_dataset calculate_row_length_vector_from_confirmatory_dataset calculate_log_zhat_from_confirmatory_dataset calculate_bias_with_combined_reward_vector calculate_confirmatory_k_biases cluster-bias-from-visits transform_iwre_with_tau transform_A_B_with_tau transform_c_d transform_vector_matrix_with_tau transform_laplacian_smoothing transform_A_B_multi_k_with_tau \
        build_confirmatory_dataset build-q-dataset build_q_dataset \
        build-answer-token-clusters build-vocab-embedding-clusters \
        eval-closed-form-cp eval-closed-form-cp-dym-ol-opt eval-reinforce-cp test \
        kill-gpu-processes kill-gpu

# ---------------------------------------------------------------------------
# Help
#
# The standalone `baseline` Make target was removed. To include an
# unmodified-model (zero logit bias) pass, use eval-closed-form-cp with
# CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO=y. When a checkpoint path is also set,
# eval-closed-form-cp runs checkpoint-0 first and then the configured checkpoint.
# ---------------------------------------------------------------------------

help:
	@echo "Learning Bias - available targets:"
	@echo ""
	@echo "  Configuration:"
	@echo "    make LB_CONFIG_FILE=configs/targets/<target>.cfg menuconfig  - interactive config for that target"
	@echo ""
	@echo ""
	@echo "  Learning:"
	@echo "    make train-lora-split LB_CONFIG_FILE=configs/targets/train_lora_split.cfg:"
	@echo "        GRPO LoRA train/eval on train/valid/test YAML splits."
	@echo "        Token caps: LORA_GRPO_MAX_COMPLETION_LENGTH (train) and LORA_EVAL_MAX_NEW_TOKENS (valid/test)."
	@echo "        If DEVICE has multiple GPUs, defaults to torchrun DDP across them."
	@echo "        Outputs: run dir under OUTPUT_DIR with checkpoints/, train_log.jsonl, summary files, and config snapshots."
	@echo ""
	@echo "    make train-lora-split TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg:"
	@echo "        Explicit DDP process count override."
	@echo ""
	@echo "    make train-lora-split NO_TORCHRUN=1 LB_CONFIG_FILE=configs/targets/train_lora_split.cfg:"
	@echo "        Force single-process debug run (disables auto-torchrun)."
	@echo ""
	@echo "    make build_confirmatory_dataset LB_CONFIG_FILE=configs/targets/build_confirmatory_dataset.cfg:"
	@echo "        Generate dataset (outputs + correctness)"
	@echo "        Outputs: confirmatory JSONL rows (with correctness fields) + metadata/manifests in the configured output path."
	@echo ""
	@echo "    make calculate_row_token_mass_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/gsm8k_calculate_row_token_mass_from_confirmatory_dataset.cfg:"
	@echo "        Calculate per-row token-mass sparse CSR matrix M[i,y] from confirmatory JSONL (supports multi-GPU)"
	@echo "        Requires ROW_MASS_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Outputs: ROW_MASS_OUTPUT_PT_PATH (.pt sparse CSR matrix), companion token-visit map"
	@echo "                 (<output_stem>.token_visit_counts.npz with token_ids + visit_counts), and sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make calculate_p_ns_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/pns_calculate_p_ns_from_confirmatory_dataset.cfg:"
	@echo "        Compute per-row P_n=min(S, len_in_tokens(rollout_n)) from confirmatory JSONL"
	@echo "        Requires PNS_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Outputs: PNS_OUTPUT_JSON_PATH with p_n array and p_total=Sigma_n P_n."
	@echo ""
	@echo "    make calculate_row_length_vector_from_confirmatory_dataset LB_CONFIG_FILE=configs/targets/math_calculate_row_length_vector_from_confirmatory_dataset.cfg:"
	@echo "        Calculate per-row vector from confirmatory JSONL"
	@echo "        Modes: v[i]=T-LenInTokens(y_i) OR v[i]=corr(y_i)+LAMBDA*(T-LenInTokens(y_i)) OR v[i]=T/LenInTokens(y_i) OR v[i]=exp(corr(y_i)) OR v[i]=corr(y_i)"
	@echo "        Requires ROW_LEN_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND"
	@echo "        Outputs: ROW_LEN_OUTPUT_PT_PATH (.pt vector) and sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make calculate_bias_with_combined_reward_vector LB_CONFIG_FILE=configs/targets/calculate_bias_with_combined_reward_vector.cfg:"
	@echo "        Compute closed-form bias vector ln(K + z @ M) on the YAML train subset, where"
	@echo "        z_i = (1 + T/(length_i*lambda) * 1[correct_i])^(1/tau)."
	@echo "        Requires COMBINED_BIAS_INPUT_JSONL_PATH, COMBINED_BIAS_SPLIT_YAML_PATH, COMBINED_BIAS_MATRIX_PT_PATH."
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND."
	@echo "        Output: COMBINED_BIAS_OUTPUT_PT_PATH (.pt 1D vector, accepted by eval-closed-form-cp) + sidecar metadata (.metadata.json)."
	@echo "    make calculate_confirmatory_k_biases LB_CONFIG_FILE=configs/targets/calculate_confirmatory_k_biases.cfg:"
	@echo "        Compute closed-form k-smoothed logit-bias vectors log(k1+zhat) and log(k2+zhat) from confirmatory artifacts."
	@echo "        Requires K_BIASES_P_NS_JSON_PATH, K_BIASES_TOKEN_MASS_PT_PATH, K_BIASES_ROW_VECTOR_PT_PATH,"
	@echo "                 K_BIASES_SPLIT_YAML_PATH, K_BIASES_CONFIRMATORY_JSONL_PATH, K_BIASES_WELL_SUPPORTED_N0,"
	@echo "                 K_BIASES_Z_EPSILON, K_BIASES_RATIO_DELTA, K_BIASES_OUTPUT_K1_BIAS_PT_PATH, K_BIASES_OUTPUT_K2_BIAS_PT_PATH."
	@echo "        Prints k1, ratio, k2 to stdout. Outputs two 1D float32 .pt bias tensors accepted by eval-closed-form-cp."
	@echo ""
	@echo "    make cluster-bias-from-visits LB_CONFIG_FILE=configs/targets/cluster_bias_from_visits.cfg:"
	@echo "        Compute cluster-weighted bias stats from token visit counts + token-to-cluster map."
	@echo "        Requires token-visit counts NPZ, token-to-cluster NPY, and input bias .pt."
	@echo "        Optional outputs: OUTPUT_BIAS_PT=..., OUTPUT_JSON=..., OUTPUT_CSV=..."
	@echo "        Always prints JSON summary to stdout (clusters + diagnostics), even when file outputs are omitted."
	@echo ""
	@echo "    make transform_vector_matrix_with_tau VECTOR_PT=... MATRIX_PT=... TAU=... [K=0.0] [OUTPUT_PT=...] [DEVICES=cuda:0,cuda:1] [DTYPE=float32] [CHUNK_COLS=0] [EPS=1e-12]"
	@echo "        Multi-GPU ln(K + (vector^(1/tau)) @ matrix) for dense or sparse CSR matrices"
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND"
	@echo "        Output: OUTPUT_PT (.pt vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make transform_laplacian_smoothing VECTOR_PT=... MATRIX_PT=... TAU=... LAMBDA=... [C_MODE=all_ones|sqrt_token_count] [TOP_R=0] [EPS=1e-8] [MAX_ITERS=500] [RTOL=1e-6] [ATOL=1e-8] [DEVICES=cuda:0,cuda:1] [DTYPE=float64] [OUTPUT_PT=...]"
	@echo "        Laplacian-smooth bias with row-sharded multi-GPU CG when multiple CUDA devices are provided"
	@echo "        Output: OUTPUT_PT (.pt smoothed bias vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo ""
	@echo "  Cluster builders:"
	@echo "    make build-answer-token-clusters LB_CONFIG_FILE=configs/targets/build_clusters.cfg:"
	@echo "        Corpus-answer token clustering"
	@echo "        Outputs: token_to_cluster.npy, cluster metadata/metrics, and run artifacts under configured output dir."
	@echo ""
	@echo ""
	@echo "  Checkpoint evaluation:"
	@echo "    make eval-closed-form-cp LB_CONFIG_FILE=configs/targets/eval_closed_form_cp.cfg  [CHECKPOINT=/path/to/checkpoint_or_vector.pt] [SPLIT=valid] [BATCH_SIZE=8] [WORKER_CHUNK_SIZE=0]:"
	@echo "        Closed-form validation for one supported checkpoint path:"
	@echo "          - .pt vector from transform_vector_matrix_with_tau"
	@echo "          - .pt vector from transform_laplacian_smoothing"
	@echo "          - .pt output from cluster-bias-from-visits (delta payload)"
	@echo "          - LoRA adapter checkpoint directory"
	@echo "        CONFIG_EVAL_CF_EVAL_CHECKPOINT_ZERO (menuconfig) with CONFIG_EVAL_CF_CHECKPOINT_PATH:"
	@echo "          - y + non-empty path: run checkpoint-0 (zero bias) FIRST, then load and evaluate that checkpoint path."
	@echo "          - y + empty path: run ONLY checkpoint-0 (zero bias)."
	@echo "          - n + path: load and evaluate ONLY that checkpoint path."
	@echo "        Optional make args: CHECKPOINT=... SPLIT=... BATCH_SIZE=... WORKER_CHUNK_SIZE=... (passed through to delta/eval_closed_form_cp.py)."
	@echo "        Outputs: eval run dir with train_log.jsonl, summary.{csv,json}, metadata.json, best_checkpoint.txt,"
	@echo "                 and optional prediction JSONL files."
	@echo ""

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
# Delta learning
# ---------------------------------------------------------------------------

train-lora-split:
	@AUTO_NPROC="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config, get_devices; cfg=load_config(); print(len(get_devices(cfg)))" )"; \
	CUDA_VISIBLE_LIST="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config, get_devices; cfg=load_config(); devs=[str(d).strip() for d in get_devices(cfg)]; ok=bool(devs) and all(d.startswith('cuda:') and d.split(':',1)[1].isdigit() for d in devs); print(','.join(d.split(':',1)[1] for d in devs) if ok else '')" )"; \
	NPROC="$(TORCHRUN_NPROC)"; \
	if [ -z "$$NPROC" ]; then NPROC="$$AUTO_NPROC"; fi; \
	if ! [[ "$$NPROC" =~ ^[0-9]+$$ ]]; then \
		echo "ERROR: resolved TORCHRUN_NPROC '$$NPROC' is not a positive integer." >&2; \
		exit 1; \
	fi; \
	if [ "$$NPROC" -gt 1 ] && [ "$(NO_TORCHRUN)" != "1" ]; then \
		echo "train-lora-split: auto-launching torchrun with nproc=$$NPROC"; \
		echo "train-lora-split: setting NCCL_NVLS_ENABLE=0 (workaround for nvls.cc invalid-argument init failure)"; \
		if [ -n "$$CUDA_VISIBLE_LIST" ]; then \
			echo "train-lora-split: honoring DEVICE via CUDA_VISIBLE_DEVICES=$$CUDA_VISIBLE_LIST"; \
			CUDA_VISIBLE_DEVICES="$$CUDA_VISIBLE_LIST" NCCL_NVLS_ENABLE=0 torchrun --standalone --nproc_per_node=$$NPROC delta/train_lora_split.py; \
		else \
			NCCL_NVLS_ENABLE=0 torchrun --standalone --nproc_per_node=$$NPROC delta/train_lora_split.py; \
		fi; \
	else \
		echo "train-lora-split: single-process launch (NO_TORCHRUN=$(NO_TORCHRUN), nproc=$$NPROC)"; \
		$(PYTHON) delta/train_lora_split.py; \
	fi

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
EPSILON ?=
FLOOR_FOR_UNSEEN_TOKENS ?=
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

calculate_c_d:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'CD_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set CD_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set CD_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set CD_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_c_d_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

calculate_row_token_mass_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'ROW_MASS_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'ROW_MASS_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'ROW_MASS_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set ROW_MASS_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set ROW_MASS_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set ROW_MASS_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_row_token_mass_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

calculate_p_ns_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'PNS_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'PNS_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_JSON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'PNS_OUTPUT_JSON_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set PNS_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set PNS_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_JSON is required (or set PNS_OUTPUT_JSON_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_p_ns_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-json \"$$OUTPUT_ARG\""; \
	eval $$CMD

calculate_row_length_vector_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'ROW_LEN_INPUT_JSONL_PATH',''))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'ROW_LEN_OUTPUT_PT_PATH',''))" )}"; \
	T_ARG="$${ROW_LEN_T:-$${T:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'ROW_LEN_T',0))" )}}"; \
	MODE_ARG="$${ROW_LEN_MODE:-$${MODE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'ROW_LEN_VALUE_MODE','length_gap'))" )}}"; \
	LAMBDA_ARG="$${ROW_LEN_LAMBDA:-$${LAMBDA:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'ROW_LEN_LAMBDA',1.0))" )}}"; \
	MAX_ROWS_ARG="$${MAX_ROWS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'ROW_LEN_MAX_ROWS',0))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set ROW_LEN_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set ROW_LEN_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_row_length_vector_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --output-pt \"$$OUTPUT_ARG\" --t-constant \"$$T_ARG\" --value-mode \"$$MODE_ARG\" --length-lambda \"$$LAMBDA_ARG\" --max-rows \"$$MAX_ROWS_ARG\""; \
	eval $$CMD

calculate_bias_with_combined_reward_vector:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_INPUT_JSONL_PATH',''))" )}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_SPLIT_YAML_PATH',''))" )}"; \
	MATRIX_ARG="$${MATRIX_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_MATRIX_PT_PATH',''))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_OUTPUT_PT_PATH',''))" )}"; \
	T_ARG="$${T:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'COMBINED_BIAS_T',0))" )}"; \
	LAMBDA_ARG="$${LAMBDA:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_LAMBDA','1.0'))" )}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_TAU','1.0'))" )}"; \
	K_ARG="$${K:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_K','0.0'))" )}"; \
	DEVICES_ARG="$${DEVICES:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_DEVICES',''))" )}"; \
	DTYPE_ARG="$${DTYPE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_DTYPE','float32'))" )}"; \
	CHUNK_COLS_ARG="$${CHUNK_COLS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'COMBINED_BIAS_CHUNK_COLS',0))" )}"; \
	EPS_ARG="$${EPS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_EPS','1e-12'))" )}"; \
	MAX_ROWS_ARG="$${MAX_ROWS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'COMBINED_BIAS_MAX_ROWS',0))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set COMBINED_BIAS_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then \
		echo "SPLIT_YAML is required (or set COMBINED_BIAS_SPLIT_YAML_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$MATRIX_ARG" | tr -d '[:space:]')" ]; then \
		echo "MATRIX_PT is required (or set COMBINED_BIAS_MATRIX_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set COMBINED_BIAS_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_bias_with_combined_reward_vector.py --input-jsonl \"$$INPUT_ARG\" --split-yaml-path \"$$SPLIT_YAML_ARG\" --matrix-pt \"$$MATRIX_ARG\" --output-pt \"$$OUTPUT_ARG\" --t-constant \"$$T_ARG\" --lambda \"$$LAMBDA_ARG\" --tau \"$$TAU_ARG\" --k \"$$K_ARG\" --dtype \"$$DTYPE_ARG\" --chunk-cols \"$$CHUNK_COLS_ARG\" --eps \"$$EPS_ARG\" --max-rows \"$$MAX_ROWS_ARG\""; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	eval $$CMD

calculate_log_zhat_from_confirmatory_dataset:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_ZHAT_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'LOG_ZHAT_NUM_SAMPLED_POSITIONS',0))" )}"; \
	K_LIST_ARG="$${K_LIST:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_ZHAT_K_LIST',''))" )}"; \
	C_LIST_ARG="$${C_LIST:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_ZHAT_C_LIST',''))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_ZHAT_OUTPUT_PT_PATH',''))" )}"; \
	C_ARG="$${C:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_ZHAT_C','0.0'))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set LOG_ZHAT_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$K_LIST_ARG" | tr -d '[:space:]')" ]; then \
		if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
			echo "S is required and must be > 0 (or set LOG_ZHAT_NUM_SAMPLED_POSITIONS in config), unless K_LIST is provided."; \
			exit 1; \
		fi; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set LOG_ZHAT_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/compute_log_zhat_from_confirmatory_dataset.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\" --c \"$$C_ARG\""; \
	if [ -n "$$(echo "$$C_LIST_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --c-list \"$$C_LIST_ARG\""; fi; \
	if [ -n "$$(echo "$$K_LIST_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k-list \"$$K_LIST_ARG\""; fi; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

calculate_confirmatory_k_biases:
	@P_NS_JSON_ARG="$${P_NS_JSON_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_P_NS_JSON_PATH',''))" )}"; \
	TOKEN_MASS_ARG="$${TOKEN_MASS_PT_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_TOKEN_MASS_PT_PATH',''))" )}"; \
	ROW_VECTOR_ARG="$${ROW_VECTOR_PT_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_ROW_VECTOR_PT_PATH',''))" )}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_SPLIT_YAML_PATH',''))" )}"; \
	CONFIRMATORY_JSONL_ARG="$${CONFIRMATORY_JSONL_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_CONFIRMATORY_JSONL_PATH',''))" )}"; \
	VALIDATION_SPLIT_KEY_ARG="$${VALIDATION_SPLIT_KEY:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_VALIDATION_SPLIT_KEY','valid'))" )}"; \
	N0_ARG="$${WELL_SUPPORTED_N0:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_WELL_SUPPORTED_N0',''))" )}"; \
	Z_EPSILON_ARG="$${Z_EPSILON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_Z_EPSILON',''))" )}"; \
	RATIO_DELTA_ARG="$${RATIO_DELTA:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_RATIO_DELTA',''))" )}"; \
	OUTPUT_K1_ARG="$${OUTPUT_K1_BIAS_PT_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_OUTPUT_K1_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_K2_ARG="$${OUTPUT_K2_BIAS_PT_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_OUTPUT_K2_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_METADATA_ARG="$${OUTPUT_METADATA_JSON_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_OUTPUT_METADATA_JSON_PATH',''))" )}"; \
	SEED_ARG="$${VALIDATION_SAMPLE_SEED:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_VALIDATION_SAMPLE_SEED',''))" )}"; \
	EXTRA_MASK_ARG="$${EXTRA_TOKEN_MASK_PT_PATH:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_EXTRA_TOKEN_MASK_PT_PATH',''))" )}"; \
	SAMPLED_POS_ARG="$${SAMPLED_POSITIONS_PER_ROLLOUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_SAMPLED_POSITIONS_PER_ROLLOUT',''))" )}"; \
	K2_TOL_ARG="$${K2_GOLDEN_TOL:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_K2_GOLDEN_TOL',''))" )}"; \
	K2_MAX_ITERS_ARG="$${K2_GOLDEN_MAX_ITERS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_K2_GOLDEN_MAX_ITERS',''))" )}"; \
	K2_INITIAL_UPPER_ARG="$${K2_INITIAL_UPPER:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_K2_INITIAL_UPPER',''))" )}"; \
	K2_BRACKET_EXP_ARG="$${K2_MAX_BRACKET_EXPANSIONS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_K2_MAX_BRACKET_EXPANSIONS',''))" )}"; \
	COMPUTE_DTYPE_ARG="$${COMPUTE_DTYPE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_COMPUTE_DTYPE','float64'))" )}"; \
	DEVICE_ARG="$${DEVICE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'K_BIASES_DEVICE','cpu'))" )}"; \
	DEBUG_VAR_SCALE_ARG="$${DEBUG_VARIANCE_SCALE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_bool; cfg=load_config(); print('true' if get_bool(cfg,'K_BIASES_DEBUG_VARIANCE_SCALE',False) else 'false')" )}"; \
	if [ -z "$$(echo "$$P_NS_JSON_ARG" | tr -d '[:space:]')" ]; then \
		echo "P_NS_JSON_PATH is required (or set K_BIASES_P_NS_JSON_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TOKEN_MASS_ARG" | tr -d '[:space:]')" ]; then \
		echo "TOKEN_MASS_PT_PATH is required (or set K_BIASES_TOKEN_MASS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$ROW_VECTOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "ROW_VECTOR_PT_PATH is required (or set K_BIASES_ROW_VECTOR_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then \
		echo "SPLIT_YAML_PATH is required (or set K_BIASES_SPLIT_YAML_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$CONFIRMATORY_JSONL_ARG" | tr -d '[:space:]')" ]; then \
		echo "CONFIRMATORY_JSONL_PATH is required (or set K_BIASES_CONFIRMATORY_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$N0_ARG" | tr -d '[:space:]')" ]; then \
		echo "WELL_SUPPORTED_N0 is required (or set K_BIASES_WELL_SUPPORTED_N0 in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$Z_EPSILON_ARG" | tr -d '[:space:]')" ]; then \
		echo "Z_EPSILON is required (or set K_BIASES_Z_EPSILON in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$RATIO_DELTA_ARG" | tr -d '[:space:]')" ]; then \
		echo "RATIO_DELTA is required (or set K_BIASES_RATIO_DELTA in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_K1_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_K1_BIAS_PT_PATH is required (or set K_BIASES_OUTPUT_K1_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_K2_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_K2_BIAS_PT_PATH is required (or set K_BIASES_OUTPUT_K2_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/calculate_confirmatory_k_biases.py --p-ns-json \"$$P_NS_JSON_ARG\" --token-mass-pt \"$$TOKEN_MASS_ARG\" --row-vector-pt \"$$ROW_VECTOR_ARG\" --split-yaml-path \"$$SPLIT_YAML_ARG\" --confirmatory-jsonl \"$$CONFIRMATORY_JSONL_ARG\" --validation-split-key \"$$VALIDATION_SPLIT_KEY_ARG\" --well-supported-n0 \"$$N0_ARG\" --z-epsilon \"$$Z_EPSILON_ARG\" --ratio-delta \"$$RATIO_DELTA_ARG\" --output-k1-bias-pt \"$$OUTPUT_K1_ARG\" --output-k2-bias-pt \"$$OUTPUT_K2_ARG\" --compute-dtype \"$$COMPUTE_DTYPE_ARG\" --device \"$$DEVICE_ARG\""; \
	if [ -n "$$(echo "$$OUTPUT_METADATA_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-metadata-json \"$$OUTPUT_METADATA_ARG\""; fi; \
	if [ -n "$$(echo "$$SEED_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --validation-sample-seed \"$$SEED_ARG\""; fi; \
	if [ -n "$$(echo "$$EXTRA_MASK_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --extra-token-mask-pt \"$$EXTRA_MASK_ARG\""; fi; \
	if [ -n "$$(echo "$$SAMPLED_POS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --sampled-positions-per-rollout \"$$SAMPLED_POS_ARG\""; fi; \
	if [ -n "$$(echo "$$K2_TOL_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k2-golden-tol \"$$K2_TOL_ARG\""; fi; \
	if [ -n "$$(echo "$$K2_MAX_ITERS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k2-golden-max-iters \"$$K2_MAX_ITERS_ARG\""; fi; \
	if [ -n "$$(echo "$$K2_INITIAL_UPPER_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k2-initial-upper \"$$K2_INITIAL_UPPER_ARG\""; fi; \
	if [ -n "$$(echo "$$K2_BRACKET_EXP_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k2-max-bracket-expansions \"$$K2_BRACKET_EXP_ARG\""; fi; \
	if [ -n "$$(echo "$$DEBUG_VAR_SCALE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --debug-variance-scale \"$$DEBUG_VAR_SCALE_ARG\""; fi; \
	eval $$CMD

cluster-bias-from-visits:
	@VISITS_ARG="$${TOKEN_VISIT_COUNTS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_TOKEN_VISIT_COUNTS_PATH',''))" )}"; \
	CLUSTER_MAP_ARG="$${TOKEN_TO_CLUSTER:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_TOKEN_TO_CLUSTER_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_INPUT_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_BIAS_ARG="$${OUTPUT_BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_OUTPUT_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_JSON_ARG="$${OUTPUT_JSON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_OUTPUT_JSON_PATH',''))" )}"; \
	OUTPUT_CSV_ARG="$${OUTPUT_CSV:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_OUTPUT_CSV_PATH',''))" )}"; \
	EMPTY_FILL_ARG="$${EMPTY_CLUSTER_FILL_VALUE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CLUSTER_BIAS_EMPTY_CLUSTER_FILL_VALUE','0.0'))" )}"; \
	OMIT_EMPTY_ARG="$${OMIT_EMPTY_CLUSTERS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_bool; cfg=load_config(); print('1' if get_bool(cfg,'CLUSTER_BIAS_OMIT_EMPTY_CLUSTERS',False) else '0')" )}"; \
	STRICT_ARG="$${STRICT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_bool; cfg=load_config(); print('1' if get_bool(cfg,'CLUSTER_BIAS_STRICT',False) else '0')" )}"; \
	if [ -z "$$(echo "$$VISITS_ARG" | tr -d '[:space:]')" ]; then \
		echo "TOKEN_VISIT_COUNTS is required (or set CLUSTER_BIAS_TOKEN_VISIT_COUNTS_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$CLUSTER_MAP_ARG" | tr -d '[:space:]')" ]; then \
		echo "TOKEN_TO_CLUSTER is required (or set CLUSTER_BIAS_TOKEN_TO_CLUSTER_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set CLUSTER_BIAS_INPUT_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/cluster_bias_from_visits.py --token-visit-counts \"$$VISITS_ARG\" --token-to-cluster \"$$CLUSTER_MAP_ARG\" --bias-pt \"$$BIAS_ARG\" --empty-cluster-fill-value \"$$EMPTY_FILL_ARG\""; \
	if [ -n "$$(echo "$$OUTPUT_BIAS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-bias-pt \"$$OUTPUT_BIAS_ARG\""; fi; \
	if [ -n "$$(echo "$$OUTPUT_JSON_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-json \"$$OUTPUT_JSON_ARG\""; fi; \
	if [ -n "$$(echo "$$OUTPUT_CSV_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-csv \"$$OUTPUT_CSV_ARG\""; fi; \
	if [ "$$OMIT_EMPTY_ARG" = "1" ] || [ "$$OMIT_EMPTY_ARG" = "y" ] || [ "$$OMIT_EMPTY_ARG" = "Y" ] || [ "$$OMIT_EMPTY_ARG" = "true" ] || [ "$$OMIT_EMPTY_ARG" = "TRUE" ]; then CMD="$$CMD --omit-empty-clusters"; fi; \
	if [ "$$STRICT_ARG" = "1" ] || [ "$$STRICT_ARG" = "y" ] || [ "$$STRICT_ARG" = "Y" ] || [ "$$STRICT_ARG" = "true" ] || [ "$$STRICT_ARG" = "TRUE" ]; then CMD="$$CMD --strict"; fi; \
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
		if [ -f ".config" ]; then \
			OUTPUT_ARG="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'AB_TRANSFORM_OUTPUT_PT_PATH',''))" )"; \
		else \
			OUTPUT_ARG=""; \
		fi; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		INPUT_DIR="$${INPUT_ARG%/*}"; \
		INPUT_FILE="$${INPUT_ARG##*/}"; \
		INPUT_STEM="$${INPUT_FILE%.pt}"; \
		if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_tau_"$$TAU_ARG"_ab_transformed.pt; \
	fi; \
	$(PYTHON) delta/transform_A_B_with_tau.py --input-pt "$$INPUT_ARG" --tau "$$TAU_ARG" --output-pt "$$OUTPUT_ARG"

transform_c_d:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_TRANSFORM_INPUT_PT_PATH',''))" )}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_TRANSFORM_TAU',''))" )}"; \
	EPSILON_ARG="$${EPSILON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_TRANSFORM_EPSILON',''))" )}"; \
	FLOOR_ARG="$${FLOOR_FOR_UNSEEN_TOKENS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_TRANSFORM_FLOOR_FOR_UNSEEN_TOKENS',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set CD_TRANSFORM_INPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required (or set CD_TRANSFORM_TAU in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$EPSILON_ARG" | tr -d '[:space:]')" ]; then \
		echo "EPSILON is required (or set CD_TRANSFORM_EPSILON in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$FLOOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "FLOOR_FOR_UNSEEN_TOKENS is required (or set CD_TRANSFORM_FLOOR_FOR_UNSEEN_TOKENS in config)."; \
		exit 1; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "epsilon=float('$$EPSILON_ARG'); import sys; sys.exit(0 if epsilon > 0 else 1)" || { \
		echo "EPSILON must be > 0, got '$$EPSILON_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "floor=float('$$FLOOR_ARG'); import sys; sys.exit(0 if floor > 0 else 1)" || { \
		echo "FLOOR_FOR_UNSEEN_TOKENS must be > 0, got '$$FLOOR_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		OUTPUT_ARG="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'CD_TRANSFORM_OUTPUT_PT_PATH',''))" )"; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		INPUT_DIR="$${INPUT_ARG%/*}"; \
		INPUT_FILE="$${INPUT_ARG##*/}"; \
		INPUT_STEM="$${INPUT_FILE%.pt}"; \
		if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_tau_"$$TAU_ARG"_eps_"$$EPSILON_ARG"_cd_transformed.pt; \
	fi; \
	$(PYTHON) delta/transform_c_d.py --input-pt "$$INPUT_ARG" --tau "$$TAU_ARG" --epsilon "$$EPSILON_ARG" --floor-for-unseen-tokens "$$FLOOR_ARG" --output-pt "$$OUTPUT_ARG"

transform_vector_matrix_with_tau:
	@VECTOR_ARG="$${VECTOR_PT:-}"; \
	MATRIX_ARG="$${MATRIX_PT:-}"; \
	TAU_ARG="$${TAU:-}"; \
	K_ARG="$${K:-$${k:-}}"; \
	DEVICES_ARG="$${DEVICES:-}"; \
	DTYPE_ARG="$${DTYPE:-}"; \
	CHUNK_COLS_ARG="$${CHUNK_COLS:-}"; \
	EPS_ARG="$${EPS:-}"; \
	if [ -z "$$(echo "$$VECTOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "VECTOR_PT is required. Example: make transform_vector_matrix_with_tau VECTOR_PT=/path/vector.pt MATRIX_PT=/path/matrix.pt TAU=0.7 [OUTPUT_PT=/path/out.pt]"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$MATRIX_ARG" | tr -d '[:space:]')" ]; then \
		echo "MATRIX_PT is required. Example: make transform_vector_matrix_with_tau VECTOR_PT=/path/vector.pt MATRIX_PT=/path/matrix.pt TAU=0.7 [OUTPUT_PT=/path/out.pt]"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required and must be > 0."; \
		exit 1; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		VECTOR_DIR="$${VECTOR_ARG%/*}"; \
		VECTOR_FILE="$${VECTOR_ARG##*/}"; \
		VECTOR_STEM="$${VECTOR_FILE%.pt}"; \
		MATRIX_FILE="$${MATRIX_ARG##*/}"; \
		MATRIX_STEM="$${MATRIX_FILE%.pt}"; \
		if [ "$$VECTOR_DIR" = "$$VECTOR_ARG" ]; then VECTOR_DIR="."; fi; \
		OUTPUT_ARG="$$VECTOR_DIR/$$VECTOR_STEM"_tau_"$$TAU_ARG"_x_"$$MATRIX_STEM"_log_matmul.pt; \
	fi; \
	CMD="$(PYTHON) delta/transform_vector_matrix_with_tau.py --vector-pt \"$$VECTOR_ARG\" --matrix-pt \"$$MATRIX_ARG\" --tau \"$$TAU_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$$(echo "$$K_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k \"$$K_ARG\""; fi; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	if [ -n "$$(echo "$$DTYPE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --dtype \"$$DTYPE_ARG\""; fi; \
	if [ -n "$$(echo "$$CHUNK_COLS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --chunk-cols \"$$CHUNK_COLS_ARG\""; fi; \
	if [ -n "$$(echo "$$EPS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --eps \"$$EPS_ARG\""; fi; \
	eval $$CMD

transform_laplacian_smoothing:
	@VECTOR_ARG="$${VECTOR_PT:-$${V_PT:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_VECTOR_PT_PATH',''))" )}}"; \
	MATRIX_ARG="$${MATRIX_PT:-$${M_PT:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_MATRIX_PT_PATH',''))" )}}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_float(cfg,'LAPLACE_TAU',0.0))" )}"; \
	LAMBDA_ARG="$${LAPLACE_LAMBDA:-$${LAMBDA:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_float(cfg,'LAPLACE_LAMBDA',0.0))" )}}"; \
	C_MODE_ARG="$${C_MODE:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_CONFIDENCE_MODE','all_ones'))" )}"; \
	TOP_R_ARG="$${TOP_R:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_int(cfg,'LAPLACE_TOP_R',0))" )}"; \
	EPS_ARG="$${EPS:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_float(cfg,'LAPLACE_EPS',1e-8))" )}"; \
	MAX_ITERS_ARG="$${MAX_ITERS:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_int(cfg,'LAPLACE_MAX_ITERS',500))" )}"; \
	RTOL_ARG="$${RTOL:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_float(cfg,'LAPLACE_RTOL',1e-6))" )}"; \
	ATOL_ARG="$${ATOL:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_float(cfg,'LAPLACE_ATOL',1e-8))" )}"; \
	DEVICES_ARG="$${DEVICES:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_DEVICES',''))" )}"; \
	DTYPE_ARG="$${DTYPE:-$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_DTYPE','float64'))" )}"; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		OUTPUT_ARG="$$( $(PYTHON) -c "import os,sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config() if os.path.isfile(os.environ.get('LB_CONFIG_FILE','.config')) else {}; print(get_str(cfg,'LAPLACE_OUTPUT_PT_PATH',''))" )"; \
	fi; \
	if [ -z "$$(echo "$$VECTOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "VECTOR_PT is required (or set LAPLACE_VECTOR_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$MATRIX_ARG" | tr -d '[:space:]')" ]; then \
		echo "MATRIX_PT is required (or set LAPLACE_MATRIX_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required and must be > 0."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$LAMBDA_ARG" | tr -d '[:space:]')" ]; then \
		echo "LAMBDA is required and must be >= 0."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		VECTOR_DIR="$${VECTOR_ARG%/*}"; \
		VECTOR_FILE="$${VECTOR_ARG##*/}"; \
		VECTOR_STEM="$${VECTOR_FILE%.pt}"; \
		MATRIX_FILE="$${MATRIX_ARG##*/}"; \
		MATRIX_STEM="$${MATRIX_FILE%.pt}"; \
		if [ "$$VECTOR_DIR" = "$$VECTOR_ARG" ]; then VECTOR_DIR="."; fi; \
		OUTPUT_ARG="$$VECTOR_DIR/$$VECTOR_STEM"_tau_"$$TAU_ARG"_lambda_"$$LAMBDA_ARG"_x_"$$MATRIX_STEM"_laplace.pt; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "lam=float('$$LAMBDA_ARG'); import sys; sys.exit(0 if lam >= 0 else 1)" || { \
		echo "LAMBDA must be >= 0, got '$$LAMBDA_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "top_r=int('$$TOP_R_ARG'); import sys; sys.exit(0 if top_r >= 0 else 1)" || { \
		echo "TOP_R must be >= 0, got '$$TOP_R_ARG'."; \
		exit 1; \
	}; \
	CMD="$(PYTHON) delta/transform_laplacian_smoothing.py --vector-pt \"$$VECTOR_ARG\" --matrix-pt \"$$MATRIX_ARG\" --tau \"$$TAU_ARG\" --lambda-smooth \"$$LAMBDA_ARG\" --confidence-mode \"$$C_MODE_ARG\" --top-r \"$$TOP_R_ARG\" --eps \"$$EPS_ARG\" --max-iters \"$$MAX_ITERS_ARG\" --rtol \"$$RTOL_ARG\" --atol \"$$ATOL_ARG\" --dtype \"$$DTYPE_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	eval $$CMD

transform_A_B_multi_k_with_tau:
	@INPUT_ARG="$${INPUT:-}"; \
	C_ARG="$${C:-}"; \
	K_ARG="$${K:-}"; \
	TAU_ARG="$${TAU:-}"; \
	INPUT_JSONL_ARG="$${INPUT_JSONL:-}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-}"; \
	MODEL_NAME_ARG="$${MODEL_NAME:-}"; \
	S_ARG="$${S:-}"; \
	DEVICES_ARG="$${DEVICES:-}"; \
	BATCH_SIZE_ARG="$${BATCH_SIZE:-}"; \
	DTYPE_ARG="$${DTYPE:-}"; \
	SEED_ARG="$${SEED:-}"; \
	MAX_ROWS_ARG="$${MAX_ROWS:-}"; \
	UNSEEN_FILL_MODE_ARG="$${UNSEEN_FILL_MODE:-}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required. Example: make transform_A_B_multi_k_with_tau INPUT=/path/to/ab_multi_k.pt C=0.2 K=256 TAU=0.025 [OUTPUT_PT=/path/to/output.pt]"; \
		exit 1; \
	fi; \
	if [ ! -f "$$INPUT_ARG" ]; then \
		echo "INPUT file not found: $$INPUT_ARG"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$C_ARG" | tr -d '[:space:]')" ]; then \
		echo "C is required. Example: C=0.2"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$K_ARG" | tr -d '[:space:]')" ]; then \
		echo "K is required. Example: K=256"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required. Example: TAU=0.025"; \
		exit 1; \
	fi; \
	$(PYTHON) -c "k=int('$$K_ARG'); import sys; sys.exit(0 if k > 0 else 1)" || { \
		echo "K must be a positive integer, got '$$K_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		INPUT_DIR="$${INPUT_ARG%/*}"; \
		INPUT_FILE="$${INPUT_ARG##*/}"; \
		INPUT_STEM="$${INPUT_FILE%.pt}"; \
		if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_c_"$$C_ARG"_k_"$$K_ARG"_tau_"$$TAU_ARG"_ab_transformed.pt; \
	fi; \
	CMD="$(PYTHON) delta/transform_ab_multi_k_with_tau.py --input-pt \"$$INPUT_ARG\" --c \"$$C_ARG\" --k \"$$K_ARG\" --tau \"$$TAU_ARG\" --output-pt \"$$OUTPUT_ARG\" --auto-add-missing-c"; \
	if [ -n "$$(echo "$$INPUT_JSONL_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --input-jsonl \"$$INPUT_JSONL_ARG\""; fi; \
	if [ -n "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --split-yaml-path \"$$SPLIT_YAML_ARG\""; fi; \
	if [ -n "$$(echo "$$MODEL_NAME_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --model-name \"$$MODEL_NAME_ARG\""; fi; \
	if [ -n "$$(echo "$$S_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --num-sampled-positions \"$$S_ARG\""; fi; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	if [ -n "$$(echo "$$BATCH_SIZE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --batch-size \"$$BATCH_SIZE_ARG\""; fi; \
	if [ -n "$$(echo "$$DTYPE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --dtype \"$$DTYPE_ARG\""; fi; \
	if [ -n "$$(echo "$$SEED_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --seed \"$$SEED_ARG\""; fi; \
	if [ -n "$$(echo "$$MAX_ROWS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --max-rows \"$$MAX_ROWS_ARG\""; fi; \
	if [ -n "$$(echo "$$UNSEEN_FILL_MODE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --unseen-fill-mode \"$$UNSEEN_FILL_MODE_ARG\""; fi; \
	eval $$CMD

transform_A_B_multi_k_with_tau_no_ln:
	@INPUT_ARG="$${INPUT:-}"; \
	C_ARG="$${C:-}"; \
	K_ARG="$${K:-}"; \
	TAU_ARG="$${TAU:-}"; \
	INPUT_JSONL_ARG="$${INPUT_JSONL:-}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-}"; \
	MODEL_NAME_ARG="$${MODEL_NAME:-}"; \
	S_ARG="$${S:-}"; \
	DEVICES_ARG="$${DEVICES:-}"; \
	BATCH_SIZE_ARG="$${BATCH_SIZE:-}"; \
	DTYPE_ARG="$${DTYPE:-}"; \
	SEED_ARG="$${SEED:-}"; \
	MAX_ROWS_ARG="$${MAX_ROWS:-}"; \
	UNSEEN_FILL_MODE_ARG="$${UNSEEN_FILL_MODE:-}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required. Example: make transform_A_B_multi_k_with_tau_no_ln INPUT=/path/to/ab_multi_k.pt C=0.2 K=256 TAU=0.025 [OUTPUT_PT=/path/to/output.pt]"; \
		exit 1; \
	fi; \
	if [ ! -f "$$INPUT_ARG" ]; then \
		echo "INPUT file not found: $$INPUT_ARG"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$C_ARG" | tr -d '[:space:]')" ]; then \
		echo "C is required. Example: C=0.2"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$K_ARG" | tr -d '[:space:]')" ]; then \
		echo "K is required. Example: K=256"; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required. Example: TAU=0.025"; \
		exit 1; \
	fi; \
	$(PYTHON) -c "k=int('$$K_ARG'); import sys; sys.exit(0 if k > 0 else 1)" || { \
		echo "K must be a positive integer, got '$$K_ARG'."; \
		exit 1; \
	}; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		INPUT_DIR="$${INPUT_ARG%/*}"; \
		INPUT_FILE="$${INPUT_ARG##*/}"; \
		INPUT_STEM="$${INPUT_FILE%.pt}"; \
		if [ "$$INPUT_DIR" = "$$INPUT_ARG" ]; then INPUT_DIR="."; fi; \
		OUTPUT_ARG="$$INPUT_DIR/$$INPUT_STEM"_c_"$$C_ARG"_k_"$$K_ARG"_tau_"$$TAU_ARG"_ab_transformed_linear.pt; \
	fi; \
	CMD="$(PYTHON) delta/transform_ab_multi_k_with_tau.py --input-pt \"$$INPUT_ARG\" --c \"$$C_ARG\" --k \"$$K_ARG\" --tau \"$$TAU_ARG\" --output-pt \"$$OUTPUT_ARG\" --auto-add-missing-c --skip-ln"; \
	if [ -n "$$(echo "$$INPUT_JSONL_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --input-jsonl \"$$INPUT_JSONL_ARG\""; fi; \
	if [ -n "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --split-yaml-path \"$$SPLIT_YAML_ARG\""; fi; \
	if [ -n "$$(echo "$$MODEL_NAME_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --model-name \"$$MODEL_NAME_ARG\""; fi; \
	if [ -n "$$(echo "$$S_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --num-sampled-positions \"$$S_ARG\""; fi; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	if [ -n "$$(echo "$$BATCH_SIZE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --batch-size \"$$BATCH_SIZE_ARG\""; fi; \
	if [ -n "$$(echo "$$DTYPE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --dtype \"$$DTYPE_ARG\""; fi; \
	if [ -n "$$(echo "$$SEED_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --seed \"$$SEED_ARG\""; fi; \
	if [ -n "$$(echo "$$MAX_ROWS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --max-rows \"$$MAX_ROWS_ARG\""; fi; \
	if [ -n "$$(echo "$$UNSEEN_FILL_MODE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --unseen-fill-mode \"$$UNSEEN_FILL_MODE_ARG\""; fi; \
	eval $$CMD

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
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(WORKER_CHUNK_SIZE))" ]; then CMD="$$CMD --worker-chunk-size \"$(WORKER_CHUNK_SIZE)\""; fi; \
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
