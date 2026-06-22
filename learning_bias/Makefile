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
        train-lora confirmatory-dataset \
        ips_matrix sample-counts exp-r-vector calculate_bias_with_combined_reward_vector \
        log-bias laplacian-smoothed-log-bias transform-bias-by-cluster-visits logprob-shift \
        bias-advantage relative-intervention-score win-intervention-score \
        build-clusters build-vocab-embedding-clusters \
        evaluate test

# ---------------------------------------------------------------------------
# Help
#
# The standalone `baseline` Make target was removed. To include an
# unmodified-model (zero logit bias) pass, use evaluate with
# CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO=y. When a checkpoint path is also set,
# evaluate runs checkpoint-0 first and then the configured checkpoint.
# ---------------------------------------------------------------------------

help:
	@echo "Learning Bias - available targets:"
	@echo ""
	@echo "    make menuconfig LB_CONFIG_FILE=configs/targets/<target>.cfg - interactive config for that target"
	@echo ""
	@echo "    make confirmatory-dataset LB_CONFIG_FILE=configs/targets/confirmatory_dataset.cfg:"
	@echo "        Generate dataset (outputs + correctness)"
	@echo "        Outputs: confirmatory JSONL rows (with correctness fields) + metadata/manifests in the configured output path."
	@echo ""
	@echo "    make ips_matrix LB_CONFIG_FILE=configs/targets/math_ips_matrix.cfg:"
	@echo "        Calculate per-row token-mass sparse CSR matrix M[i,y] from confirmatory JSONL (supports multi-GPU)"
	@echo "        Formula: M[i,y] = sum_{p in S_i} 1[tok_p=y] / pi_0(y | prefix_p)"
	@echo "        Requires IPS_MATRIX_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Outputs: IPS_MATRIX_OUTPUT_PT_PATH (.pt sparse CSR matrix), companion token-visit map"
	@echo "                 (<output_stem>.token_visit_counts.npz with token_ids + visit_counts), and sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make sample-counts LB_CONFIG_FILE=configs/targets/sample_counts.cfg:"
	@echo "        Per-row effective IPS sample counts |S_n| from confirmatory JSONL"
	@echo "        Formula: |S_n| = min(P, len_in_tokens(rollout_n));  P_total = sum_n |S_n|"
	@echo "        Requires SAMPLE_COUNTS_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Outputs: SAMPLE_COUNTS_OUTPUT_JSON_PATH with p_n array and p_total=Sigma_n |S_n|."
	@echo ""
	@echo "    make exp-r-vector LB_CONFIG_FILE=configs/targets/math_exp_r_vector.cfg:"
	@echo "        Calculate per-row vector v[i]=exp(r_i) from confirmatory JSONL"
	@echo "        Reward modes r_i: ln(T-LenInTokens(y)) OR ln(corr(y)+LAMBDA*(T-LenInTokens(y))) OR ln(T/LenInTokens(y)) OR corr(y) OR reward=ln(corr(y))"
	@echo "        Requires ROW_LEN_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded"
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND"
	@echo "        Outputs: ROW_LEN_OUTPUT_PT_PATH (.pt vector) and sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make calculate_bias_with_combined_reward_vector LB_CONFIG_FILE=configs/targets/calculate_bias_with_combined_reward_vector.cfg:"
	@echo "        Single-step closed-form bias: delta = ln(K + z @ M), z_i = accuracy(y_i)*(T/LenInTokens(y_i))^omega"
	@echo "        Requires COMBINED_BIAS_SPLIT_YAML_PATH (must define train and valid); keeps YAML train rows with the"
	@echo "        valid subset masked out (train minus valid), so M must be built from the SAME split YAML."
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND"
	@echo "        Output: COMBINED_BIAS_OUTPUT_PT_PATH (.pt vector, accepted by evaluate) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make log-bias LB_CONFIG_FILE=configs/targets/log_bias.cfg [VECTOR_PT=... MATRIX_PT=... TAU=... K=0.0 OUTPUT_PT=... DEVICES=cuda:0,cuda:1 DTYPE=float32 CHUNK_COLS=0 EPS=1e-12]"
	@echo "        Compute ln(K + (vector^(1/tau)) @ matrix) bias vector from row-reward vector + IPS matrix."
	@echo "        Env overrides beat LOG_BIAS_* keys in config."
	@echo "        Note: this target does not use MODEL_NAME_OR_PATH or MODEL_BACKEND"
	@echo "        Supports dense or sparse CSR matrices; multi-GPU when DEVICES is set."
	@echo "        Output: OUTPUT_PT (.pt vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make laplacian-smoothed-log-bias LB_CONFIG_FILE=configs/targets/laplacian_smoothed_log_bias.cfg [VECTOR_PT=... MATRIX_PT=... TAU=... LAMBDA=... C_MODE=all_ones|sqrt_token_count TOP_R=0 EPS=1e-8 MAX_ITERS=500 RTOL=1e-6 ATOL=1e-8 DEVICES=cuda:0,cuda:1 DTYPE=float64 OUTPUT_PT=...]"
	@echo "        Laplacian-smooth log bias from row-reward vector + IPS matrix."
	@echo "        Env overrides beat LAP_SMOOTH_* keys in config."
	@echo ""
	@echo "    make transform-bias-by-cluster-visits LB_CONFIG_FILE=configs/targets/transform_bias_by_cluster_visits.cfg:"
	@echo "        Compute cluster-weighted bias stats from token visit counts + token-to-cluster map."
	@echo "        Requires token-visit counts NPZ, token-to-cluster NPY, and input bias .pt."
	@echo "        Optional outputs: OUTPUT_BIAS_PT=..., OUTPUT_JSON=..., OUTPUT_CSV=..."
	@echo "        Always prints JSON summary to stdout (clusters + diagnostics), even when file outputs are omitted."
	@echo ""
	@echo "    make logprob-shift LB_CONFIG_FILE=configs/targets/math_logprob_shift.cfg [INPUT=... BIAS_PT=... OUTPUT_PT=... S=... MODEL_NAME=... SEED=... BATCH_SIZE=... MAX_ROWS=... DTYPE=... DEVICES=...]:"
	@echo "        Per-token realized-token bias-induced log-probability shift vector from confirmatory JSONL + a bias vector."
	@echo "        Per sampled position uses only the realized token y_t: Delta = log softmax(z+bias)[y_t] - log softmax(z)[y_t]."
	@echo "        Output S_hat[a] = mean of Delta over sampled positions where y_t==a (unvisited tokens = 0)."
	@echo "        Requires LOGPROB_SHIFT_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded (multi-GPU)."
	@echo "        Outputs: LOGPROB_SHIFT_OUTPUT_PT_PATH (.pt 1D [vocab_size] vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make bias-advantage LB_CONFIG_FILE=configs/targets/math_bias_advantage.cfg [INPUT=... BIAS_PT=... OUTPUT_PT=... S=... MODEL_NAME=... SEED=... BATCH_SIZE=... MAX_ROWS=... DTYPE=... DEVICES=...]:"
	@echo "        Per-token bias advantage R(y) from confirmatory JSONL + a bias vector delta_hat."
	@echo "        R(y) = delta_hat(y) - mean over sampled positions where y is realized of <softmax(z), delta_hat>."
	@echo "        Tokens never realized keep R(y) = delta_hat(y)."
	@echo "        Requires BIAS_ADVANTAGE_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded (multi-GPU)."
	@echo "        Outputs: BIAS_ADVANTAGE_OUTPUT_PT_PATH (.pt 1D [vocab_size] vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make relative-intervention-score LB_CONFIG_FILE=configs/targets/math_relative_intervention_score.cfg [INPUT=... BIAS_PT=... OUTPUT_PT=... S=... REFERENCE_SET_MODE=full_vocab|top_k|nucleus TOP_K=... TOP_P=... PHI_FUNCTION=identity|sign|tanh PHI_GAMMA=... SPLIT_YAML=... MODEL_NAME=... SEED=... BATCH_SIZE=... MAX_ROWS=... DTYPE=... DEVICES=... POSITION_CHUNK=...]:"
	@echo "        Pairwise phi intervention score S_phi[y] = E_{contexts, A~nu}[phi(delta_hat[y] - delta_hat[A])] from confirmatory JSONL + a bias vector delta_hat."
	@echo "        phi: identity -> delta_hat - c_rel (backward-compatible); sign -> rank-style; tanh -> smooth rank-style (gamma=PHI_GAMMA)."
	@echo "        Reference distribution nu over K_h: full_vocab | top_k | nucleus (computed from base-model logits)."
	@echo "        Requires REL_INTERVENTION_SCORE_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded (multi-GPU)."
	@echo "        Outputs: REL_INTERVENTION_SCORE_OUTPUT_PT_PATH (.pt 1D [vocab_size] vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "    make win-intervention-score LB_CONFIG_FILE=configs/targets/math_win_intervention_score.cfg [INPUT=... BIAS_PT=... OUTPUT_PT=... S=... REFERENCE_SET_MODE=full_vocab|top_k|nucleus TOP_K=... TOP_P=... WIN_FUNCTION=indicator|sigmoid SIGMOID_GAMMA=... SCORE_CHUNK_SIZE=... SPLIT_YAML=... MODEL_NAME=... SEED=... BATCH_SIZE=... MAX_ROWS=... DTYPE=... DEVICES=... POSITION_CHUNK=...]:"
	@echo "        One-sided win-mass score S_win[y] = E_{contexts, A~nu}[1{delta_hat[y] > delta_hat[A]}] (indicator) or sigmoid((delta_hat[y]-delta_hat[A])/gamma) (sigmoid)."
	@echo "        Values in [0,1]; indicator ties -> 0, sigmoid ties -> 0.5. WIN_FUNCTION=indicator|sigmoid, SIGMOID_GAMMA=gamma."
	@echo "        Reference distribution nu over K_h: full_vocab | top_k | nucleus (computed from base-model logits)."
	@echo "        Requires WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH; rows mapped to YAML valid subset are always excluded (multi-GPU)."
	@echo "        Outputs: WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH (.pt 1D [vocab_size] vector) + sidecar metadata (.metadata.json)."
	@echo ""
	@echo "  Cluster builders:"
	@echo "    make build-clusters LB_CONFIG_FILE=configs/targets/build_clusters.cfg:"
	@echo "        Corpus-answer token clustering"
	@echo "        Outputs: token_to_cluster.npy, cluster metadata/metrics, and run artifacts under configured output dir."
	@echo ""
	@echo "    make train-lora LB_CONFIG_FILE=configs/lora_configs/train_lora.cfg:"
	@echo "        GRPO LoRA train/eval on train/valid/test YAML splits."
	@echo "        Token caps: LORA_GRPO_MAX_COMPLETION_LENGTH (train) and LORA_EVAL_MAX_NEW_TOKENS (valid/test)."
	@echo "        If DEVICE has multiple GPUs, defaults to torchrun DDP across them."
	@echo "        Outputs: run dir under OUTPUT_DIR with checkpoints/, train_log.jsonl, summary files, and config snapshots."
	@echo ""
	@echo "    make train-lora TORCHRUN_NPROC=4 LB_CONFIG_FILE=configs/lora_configs/train_lora.cfg:"
	@echo "        Explicit DDP process count override."
	@echo ""
	@echo "    make train-lora NO_TORCHRUN=1 LB_CONFIG_FILE=configs/lora_configs/train_lora.cfg:"
	@echo "        Force single-process debug run (disables auto-torchrun)."
	@echo ""
	@echo ""
	@echo "  Checkpoint evaluation:"
	@echo "    make evaluate LB_CONFIG_FILE=configs/targets/evaluate.cfg  [CHECKPOINT=/path/to/checkpoint_or_vector.pt] [SPLIT=valid] [BATCH_SIZE=8] [WORKER_CHUNK_SIZE=0]:"
	@echo "        Closed-form validation for one supported checkpoint path:"
	@echo "          - .pt vector from log-bias"
	@echo "          - .pt vector from laplacian-smoothed-log-bias"
	@echo "          - .pt output from transform-bias-by-cluster-visits (delta payload)"
	@echo "          - LoRA adapter checkpoint directory"
	@echo "        CONFIG_EVALUATE_EVAL_CHECKPOINT_ZERO (menuconfig) with CONFIG_EVALUATE_CHECKPOINT_PATH:"
	@echo "          - y + non-empty path: run checkpoint-0 (zero bias) FIRST, then load and evaluate that checkpoint path."
	@echo "          - y + empty path: run ONLY checkpoint-0 (zero bias)."
	@echo "          - n + path: load and evaluate ONLY that checkpoint path."
	@echo "        Optional make args: CHECKPOINT=... SPLIT=... BATCH_SIZE=... WORKER_CHUNK_SIZE=... (passed through to delta/evaluate.py)."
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
# Training
# ---------------------------------------------------------------------------

train-lora:
	@AUTO_NPROC="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config, get_devices; cfg=load_config(); print(len(get_devices(cfg)))" )"; \
	CUDA_VISIBLE_LIST="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config, get_devices; cfg=load_config(); devs=[str(d).strip() for d in get_devices(cfg)]; ok=bool(devs) and all(d.startswith('cuda:') and d.split(':',1)[1].isdigit() for d in devs); print(','.join(d.split(':',1)[1] for d in devs) if ok else '')" )"; \
	NPROC="$(TORCHRUN_NPROC)"; \
	if [ -z "$$NPROC" ]; then NPROC="$$AUTO_NPROC"; fi; \
	if ! [[ "$$NPROC" =~ ^[0-9]+$$ ]]; then \
		echo "ERROR: resolved TORCHRUN_NPROC '$$NPROC' is not a positive integer." >&2; \
		exit 1; \
	fi; \
	if [ "$$NPROC" -gt 1 ] && [ "$(NO_TORCHRUN)" != "1" ]; then \
		echo "train-lora: auto-launching torchrun with nproc=$$NPROC"; \
		echo "train-lora: setting NCCL_NVLS_ENABLE=0 (workaround for nvls.cc invalid-argument init failure)"; \
		if [ -n "$$CUDA_VISIBLE_LIST" ]; then \
			echo "train-lora: honoring DEVICE via CUDA_VISIBLE_DEVICES=$$CUDA_VISIBLE_LIST"; \
			CUDA_VISIBLE_DEVICES="$$CUDA_VISIBLE_LIST" NCCL_NVLS_ENABLE=0 torchrun --standalone --nproc_per_node=$$NPROC delta/train_lora.py; \
		else \
			NCCL_NVLS_ENABLE=0 torchrun --standalone --nproc_per_node=$$NPROC delta/train_lora.py; \
		fi; \
	else \
		echo "train-lora: single-process launch (NO_TORCHRUN=$(NO_TORCHRUN), nproc=$$NPROC)"; \
		$(PYTHON) delta/train_lora.py; \
	fi

# ---------------------------------------------------------------------------
# Closed-form confirmatory pipeline
# ---------------------------------------------------------------------------

confirmatory-dataset:
	$(PYTHON) delta/confirmatory_dataset.py

MODEL_NAME ?=
SEED ?=
BATCH_SIZE ?=
MAX_ROWS ?=
DTYPE ?=
DEVICES ?=
INPUT ?=
S ?=
BIAS_PT ?=

ips_matrix:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'IPS_MATRIX_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'IPS_MATRIX_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'IPS_MATRIX_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set IPS_MATRIX_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set IPS_MATRIX_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set IPS_MATRIX_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/ips_matrix.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

sample-counts:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'SAMPLE_COUNTS_INPUT_JSONL_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'SAMPLE_COUNTS_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_JSON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'SAMPLE_COUNTS_OUTPUT_JSON_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set SAMPLE_COUNTS_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set SAMPLE_COUNTS_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_JSON is required (or set SAMPLE_COUNTS_OUTPUT_JSON_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/sample_counts.py --input-jsonl \"$$INPUT_ARG\" --num-sampled-positions \"$$S_ARG\" --output-json \"$$OUTPUT_ARG\""; \
	eval $$CMD

exp-r-vector:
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
	CMD="$(PYTHON) delta/exp_r_vector.py --input-jsonl \"$$INPUT_ARG\" --output-pt \"$$OUTPUT_ARG\" --t-constant \"$$T_ARG\" --value-mode \"$$MODE_ARG\" --length-lambda \"$$LAMBDA_ARG\" --max-rows \"$$MAX_ROWS_ARG\""; \
	eval $$CMD

calculate_bias_with_combined_reward_vector:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_INPUT_JSONL_PATH',''))" )}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_SPLIT_YAML_PATH',''))" )}"; \
	MATRIX_ARG="$${MATRIX_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_MATRIX_PT_PATH',''))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_OUTPUT_PT_PATH',''))" )}"; \
	T_ARG="$${T:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'COMBINED_BIAS_T',0))" )}"; \
	OMEGA_ARG="$${OMEGA:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'COMBINED_BIAS_OMEGA','1.0'))" )}"; \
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
	CMD="$(PYTHON) delta/compute_bias_with_combined_reward_vector.py --input-jsonl \"$$INPUT_ARG\" --split-yaml-path \"$$SPLIT_YAML_ARG\" --matrix-pt \"$$MATRIX_ARG\" --output-pt \"$$OUTPUT_ARG\" --t-constant \"$$T_ARG\" --omega \"$$OMEGA_ARG\" --k \"$$K_ARG\" --dtype \"$$DTYPE_ARG\" --chunk-cols \"$$CHUNK_COLS_ARG\" --eps \"$$EPS_ARG\" --max-rows \"$$MAX_ROWS_ARG\""; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	eval $$CMD

transform-bias-by-cluster-visits:
	@VISITS_ARG="$${TOKEN_VISIT_COUNTS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_TOKEN_VISIT_COUNTS_PATH',''))" )}"; \
	CLUSTER_MAP_ARG="$${TOKEN_TO_CLUSTER:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_TOKEN_TO_CLUSTER_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_INPUT_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_BIAS_ARG="$${OUTPUT_BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_OUTPUT_BIAS_PT_PATH',''))" )}"; \
	OUTPUT_JSON_ARG="$${OUTPUT_JSON:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_OUTPUT_JSON_PATH',''))" )}"; \
	OUTPUT_CSV_ARG="$${OUTPUT_CSV:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_OUTPUT_CSV_PATH',''))" )}"; \
	EMPTY_FILL_ARG="$${EMPTY_CLUSTER_FILL_VALUE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_CLUSTER_VISITS_EMPTY_CLUSTER_FILL_VALUE','0.0'))" )}"; \
	OMIT_EMPTY_ARG="$${OMIT_EMPTY_CLUSTERS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_bool; cfg=load_config(); print('1' if get_bool(cfg,'BIAS_CLUSTER_VISITS_OMIT_EMPTY_CLUSTERS',False) else '0')" )}"; \
	STRICT_ARG="$${STRICT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_bool; cfg=load_config(); print('1' if get_bool(cfg,'BIAS_CLUSTER_VISITS_STRICT',False) else '0')" )}"; \
	if [ -z "$$(echo "$$VISITS_ARG" | tr -d '[:space:]')" ]; then \
		echo "TOKEN_VISIT_COUNTS is required (or set BIAS_CLUSTER_VISITS_TOKEN_VISIT_COUNTS_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$CLUSTER_MAP_ARG" | tr -d '[:space:]')" ]; then \
		echo "TOKEN_TO_CLUSTER is required (or set BIAS_CLUSTER_VISITS_TOKEN_TO_CLUSTER_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set BIAS_CLUSTER_VISITS_INPUT_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/transform_bias_by_cluster_visits.py --token-visit-counts \"$$VISITS_ARG\" --token-to-cluster \"$$CLUSTER_MAP_ARG\" --bias-pt \"$$BIAS_ARG\" --empty-cluster-fill-value \"$$EMPTY_FILL_ARG\""; \
	if [ -n "$$(echo "$$OUTPUT_BIAS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-bias-pt \"$$OUTPUT_BIAS_ARG\""; fi; \
	if [ -n "$$(echo "$$OUTPUT_JSON_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-json \"$$OUTPUT_JSON_ARG\""; fi; \
	if [ -n "$$(echo "$$OUTPUT_CSV_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --output-csv \"$$OUTPUT_CSV_ARG\""; fi; \
	if [ "$$OMIT_EMPTY_ARG" = "1" ] || [ "$$OMIT_EMPTY_ARG" = "y" ] || [ "$$OMIT_EMPTY_ARG" = "Y" ] || [ "$$OMIT_EMPTY_ARG" = "true" ] || [ "$$OMIT_EMPTY_ARG" = "TRUE" ]; then CMD="$$CMD --omit-empty-clusters"; fi; \
	if [ "$$STRICT_ARG" = "1" ] || [ "$$STRICT_ARG" = "y" ] || [ "$$STRICT_ARG" = "Y" ] || [ "$$STRICT_ARG" = "true" ] || [ "$$STRICT_ARG" = "TRUE" ]; then CMD="$$CMD --strict"; fi; \
	eval $$CMD

log-bias:
	@VECTOR_ARG="$${VECTOR_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_VECTOR_PT_PATH',''))" )}"; \
	MATRIX_ARG="$${MATRIX_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_MATRIX_PT_PATH',''))" )}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_TAU',''))" )}"; \
	K_ARG="$${K:-$${k:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_K',''))" )}}"; \
	DEVICES_ARG="$${DEVICES:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_DEVICES',''))" )}"; \
	DTYPE_ARG="$${DTYPE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_DTYPE',''))" )}"; \
	CHUNK_COLS_ARG="$${CHUNK_COLS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'LOG_BIAS_CHUNK_COLS',0))" )}"; \
	EPS_ARG="$${EPS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_EPS',''))" )}"; \
	OUTPUT_BIAS_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOG_BIAS_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$VECTOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "VECTOR_PT is required (or set LOG_BIAS_VECTOR_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$MATRIX_ARG" | tr -d '[:space:]')" ]; then \
		echo "MATRIX_PT is required (or set LOG_BIAS_MATRIX_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required and must be > 0 (or set LOG_BIAS_TAU in config)."; \
		exit 1; \
	fi; \
	$(PYTHON) -c "tau=float('$$TAU_ARG'); import sys; sys.exit(0 if tau > 0 else 1)" || { \
		echo "TAU must be > 0, got '$$TAU_ARG'."; \
		exit 1; \
	}; \
	if [ -n "$$(echo "$$OUTPUT_BIAS_ARG" | tr -d '[:space:]')" ]; then \
		OUTPUT_ARG="$$OUTPUT_BIAS_ARG"; \
	else \
		VECTOR_DIR="$${VECTOR_ARG%/*}"; \
		VECTOR_FILE="$${VECTOR_ARG##*/}"; \
		VECTOR_STEM="$${VECTOR_FILE%.pt}"; \
		if [ "$$VECTOR_DIR" = "$$VECTOR_ARG" ]; then VECTOR_DIR="."; fi; \
		OUTPUT_ARG="$$VECTOR_DIR/$$VECTOR_STEM"_log_bias.pt; \
	fi; \
	CMD="$(PYTHON) delta/log_bias.py --vector-pt \"$$VECTOR_ARG\" --matrix-pt \"$$MATRIX_ARG\" --tau \"$$TAU_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$$(echo "$$K_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --k \"$$K_ARG\""; fi; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	if [ -n "$$(echo "$$DTYPE_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --dtype \"$$DTYPE_ARG\""; fi; \
	if [ -n "$$(echo "$$CHUNK_COLS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --chunk-cols \"$$CHUNK_COLS_ARG\""; fi; \
	if [ -n "$$(echo "$$EPS_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --eps \"$$EPS_ARG\""; fi; \
	eval $$CMD

laplacian-smoothed-log-bias:
	@VECTOR_ARG="$${VECTOR_PT:-$${V_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_VECTOR_PT_PATH',''))" )}}"; \
	MATRIX_ARG="$${MATRIX_PT:-$${M_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_MATRIX_PT_PATH',''))" )}}"; \
	TAU_ARG="$${TAU:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'LAP_SMOOTH_TAU',0.0))" )}"; \
	LAMBDA_ARG="$${LAMBDA:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'LAP_SMOOTH_LAMBDA',0.0))" )}"; \
	C_MODE_ARG="$${C_MODE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_CONFIDENCE_MODE','all_ones'))" )}"; \
	TOP_R_ARG="$${TOP_R:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'LAP_SMOOTH_TOP_R',0))" )}"; \
	EPS_ARG="$${EPS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'LAP_SMOOTH_EPS',1e-8))" )}"; \
	MAX_ITERS_ARG="$${MAX_ITERS:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'LAP_SMOOTH_MAX_ITERS',500))" )}"; \
	RTOL_ARG="$${RTOL:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'LAP_SMOOTH_RTOL',1e-6))" )}"; \
	ATOL_ARG="$${ATOL:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_float; cfg=load_config(); print(get_float(cfg,'LAP_SMOOTH_ATOL',1e-8))" )}"; \
	DEVICES_ARG="$${DEVICES:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_DEVICES',''))" )}"; \
	DTYPE_ARG="$${DTYPE:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_DTYPE','float64'))" )}"; \
	if [ -n "$${OUTPUT_PT:-}" ]; then \
		OUTPUT_ARG="$$OUTPUT_PT"; \
	else \
		OUTPUT_ARG="$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LAP_SMOOTH_OUTPUT_PT_PATH',''))" )"; \
	fi; \
	if [ -z "$$(echo "$$VECTOR_ARG" | tr -d '[:space:]')" ]; then \
		echo "VECTOR_PT is required (or set LAP_SMOOTH_VECTOR_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$MATRIX_ARG" | tr -d '[:space:]')" ]; then \
		echo "MATRIX_PT is required (or set LAP_SMOOTH_MATRIX_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$TAU_ARG" | tr -d '[:space:]')" ]; then \
		echo "TAU is required and must be > 0 (or set LAP_SMOOTH_TAU in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$LAMBDA_ARG" | tr -d '[:space:]')" ]; then \
		echo "LAMBDA is required and must be >= 0 (or set LAP_SMOOTH_LAMBDA in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		VECTOR_DIR="$${VECTOR_ARG%/*}"; \
		VECTOR_FILE="$${VECTOR_ARG##*/}"; \
		VECTOR_STEM="$${VECTOR_FILE%.pt}"; \
		if [ "$$VECTOR_DIR" = "$$VECTOR_ARG" ]; then VECTOR_DIR="."; fi; \
		OUTPUT_ARG="$$VECTOR_DIR/$$VECTOR_STEM"_laplacian_smoothed_log_bias.pt; \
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
	CMD="$(PYTHON) delta/laplacian_smoothed_log_bias.py --vector-pt \"$$VECTOR_ARG\" --matrix-pt \"$$MATRIX_ARG\" --tau \"$$TAU_ARG\" --lambda-smooth \"$$LAMBDA_ARG\" --confidence-mode \"$$C_MODE_ARG\" --top-r \"$$TOP_R_ARG\" --eps \"$$EPS_ARG\" --max-iters \"$$MAX_ITERS_ARG\" --rtol \"$$RTOL_ARG\" --atol \"$$ATOL_ARG\" --dtype \"$$DTYPE_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$$(echo "$$DEVICES_ARG" | tr -d '[:space:]')" ]; then CMD="$$CMD --devices \"$$DEVICES_ARG\""; fi; \
	eval $$CMD

logprob-shift:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOGPROB_SHIFT_INPUT_JSONL_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOGPROB_SHIFT_BIAS_PT_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'LOGPROB_SHIFT_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set LOGPROB_SHIFT_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set LOGPROB_SHIFT_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set LOGPROB_SHIFT_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set LOGPROB_SHIFT_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/logprob_shift.py --input-jsonl \"$$INPUT_ARG\" --bias-pt \"$$BIAS_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

bias-advantage:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_ADVANTAGE_INPUT_JSONL_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_ADVANTAGE_BIAS_PT_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'BIAS_ADVANTAGE_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'BIAS_ADVANTAGE_OUTPUT_PT_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set BIAS_ADVANTAGE_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set BIAS_ADVANTAGE_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set BIAS_ADVANTAGE_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set BIAS_ADVANTAGE_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/bias_advantage.py --input-jsonl \"$$INPUT_ARG\" --bias-pt \"$$BIAS_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\""; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	eval $$CMD

relative-intervention-score:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'REL_INTERVENTION_SCORE_INPUT_JSONL_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'REL_INTERVENTION_SCORE_BIAS_PT_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'REL_INTERVENTION_SCORE_OUTPUT_PT_PATH',''))" )}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'REL_INTERVENTION_SCORE_SPLIT_YAML_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set REL_INTERVENTION_SCORE_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set REL_INTERVENTION_SCORE_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set REL_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set REL_INTERVENTION_SCORE_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then \
		echo "SPLIT_YAML is required (or set REL_INTERVENTION_SCORE_SPLIT_YAML_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/relative_intervention_score.py --input-jsonl \"$$INPUT_ARG\" --bias-pt \"$$BIAS_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\" --split-yaml-path \"$$SPLIT_YAML_ARG\""; \
	if [ -n "$(strip $(REFERENCE_SET_MODE))" ]; then CMD="$$CMD --reference-set-mode \"$(REFERENCE_SET_MODE)\""; fi; \
	if [ -n "$(strip $(TOP_K))" ]; then CMD="$$CMD --top-k \"$(TOP_K)\""; fi; \
	if [ -n "$(strip $(TOP_P))" ]; then CMD="$$CMD --top-p \"$(TOP_P)\""; fi; \
	if [ -n "$(strip $(PHI_FUNCTION))" ]; then CMD="$$CMD --phi-function \"$(PHI_FUNCTION)\""; fi; \
	if [ -n "$(strip $(PHI_GAMMA))" ]; then CMD="$$CMD --phi-gamma \"$(PHI_GAMMA)\""; fi; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	if [ -n "$(strip $(POSITION_CHUNK))" ]; then CMD="$$CMD --position-chunk \"$(POSITION_CHUNK)\""; fi; \
	eval $$CMD

win-intervention-score:
	@INPUT_ARG="$${INPUT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH',''))" )}"; \
	BIAS_ARG="$${BIAS_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'WIN_INTERVENTION_SCORE_BIAS_PT_PATH',''))" )}"; \
	S_ARG="$${S:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_int; cfg=load_config(); print(get_int(cfg,'WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS',0))" )}"; \
	OUTPUT_ARG="$${OUTPUT_PT:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH',''))" )}"; \
	SPLIT_YAML_ARG="$${SPLIT_YAML:-$$( $(PYTHON) -c "import sys; sys.path.insert(0,'delta'); from config_loader import load_config,get_str; cfg=load_config(); print(get_str(cfg,'WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH',''))" )}"; \
	if [ -z "$$(echo "$$INPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "INPUT is required (or set WIN_INTERVENTION_SCORE_INPUT_JSONL_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$BIAS_ARG" | tr -d '[:space:]')" ]; then \
		echo "BIAS_PT is required (or set WIN_INTERVENTION_SCORE_BIAS_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$S_ARG" | tr -d '[:space:]')" ] || [ "$$S_ARG" = "0" ]; then \
		echo "S is required and must be > 0 (or set WIN_INTERVENTION_SCORE_NUM_SAMPLED_POSITIONS in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$OUTPUT_ARG" | tr -d '[:space:]')" ]; then \
		echo "OUTPUT_PT is required (or set WIN_INTERVENTION_SCORE_OUTPUT_PT_PATH in config)."; \
		exit 1; \
	fi; \
	if [ -z "$$(echo "$$SPLIT_YAML_ARG" | tr -d '[:space:]')" ]; then \
		echo "SPLIT_YAML is required (or set WIN_INTERVENTION_SCORE_SPLIT_YAML_PATH in config)."; \
		exit 1; \
	fi; \
	CMD="$(PYTHON) delta/win_intervention_score.py --input-jsonl \"$$INPUT_ARG\" --bias-pt \"$$BIAS_ARG\" --num-sampled-positions \"$$S_ARG\" --output-pt \"$$OUTPUT_ARG\" --split-yaml-path \"$$SPLIT_YAML_ARG\""; \
	if [ -n "$(strip $(REFERENCE_SET_MODE))" ]; then CMD="$$CMD --reference-set-mode \"$(REFERENCE_SET_MODE)\""; fi; \
	if [ -n "$(strip $(TOP_K))" ]; then CMD="$$CMD --top-k \"$(TOP_K)\""; fi; \
	if [ -n "$(strip $(TOP_P))" ]; then CMD="$$CMD --top-p \"$(TOP_P)\""; fi; \
	if [ -n "$(strip $(WIN_FUNCTION))" ]; then CMD="$$CMD --win-function \"$(WIN_FUNCTION)\""; fi; \
	if [ -n "$(strip $(SIGMOID_GAMMA))" ]; then CMD="$$CMD --sigmoid-gamma \"$(SIGMOID_GAMMA)\""; fi; \
	if [ -n "$(strip $(SCORE_CHUNK_SIZE))" ]; then CMD="$$CMD --score-chunk-size \"$(SCORE_CHUNK_SIZE)\""; fi; \
	if [ -n "$(strip $(MODEL_NAME))" ]; then CMD="$$CMD --model-name \"$(MODEL_NAME)\""; fi; \
	if [ -n "$(strip $(SEED))" ]; then CMD="$$CMD --seed \"$(SEED)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(MAX_ROWS))" ]; then CMD="$$CMD --max-rows \"$(MAX_ROWS)\""; fi; \
	if [ -n "$(strip $(DTYPE))" ]; then CMD="$$CMD --dtype \"$(DTYPE)\""; fi; \
	if [ -n "$(strip $(DEVICES))" ]; then CMD="$$CMD --devices \"$(DEVICES)\""; fi; \
	if [ -n "$(strip $(POSITION_CHUNK))" ]; then CMD="$$CMD --position-chunk \"$(POSITION_CHUNK)\""; fi; \
	eval $$CMD

# ---------------------------------------------------------------------------
# Clustering builders
# ---------------------------------------------------------------------------

build-clusters:
	$(PYTHON) delta/build_clusters.py

build-vocab-embedding-clusters:
	$(PYTHON) delta/build_vocab_clusters.py

# ---------------------------------------------------------------------------
# Checkpoint evaluation
# ---------------------------------------------------------------------------

evaluate:
	@CMD="$(PYTHON) delta/evaluate.py"; \
	if [ -n "$(strip $(CHECKPOINT))" ]; then CMD="$$CMD --checkpoint \"$(CHECKPOINT)\""; fi; \
	if [ -n "$(strip $(SPLIT))" ]; then CMD="$$CMD --split \"$(SPLIT)\""; fi; \
	if [ -n "$(strip $(BATCH_SIZE))" ]; then CMD="$$CMD --batch-size \"$(BATCH_SIZE)\""; fi; \
	if [ -n "$(strip $(WORKER_CHUNK_SIZE))" ]; then CMD="$$CMD --worker-chunk-size \"$(WORKER_CHUNK_SIZE)\""; fi; \
	eval $$CMD

test:
	$(PYTHON) delta/test_best_checkpoint.py
