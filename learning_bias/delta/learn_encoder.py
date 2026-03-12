#!/usr/bin/env python3
"""PCA + FFN encoder learning: regresses PCA-reduced token embeddings to MC target values.

Uses the same full-vocabulary MC target as learn_deltas.py but trains an FFN
instead of storing one free scalar per token.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import jsonlines
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_checkpoint, save_metadata
from config_loader import get_bool, get_float, get_int, get_str, load_config
from dataset_subset import load_problems, load_problems_from_yaml, parse_index_string
from encoder_model import TokenBiasFFN, materialize_bias_vector, parse_hidden_dims
from pca_embeddings import extract_and_reduce, save_pca
from reward import SUPPORTED_REWARD_MODES, compute_reward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def compute_mc_targets(
    model,
    tokenizer,
    problems: list[dict],
    vocab_size: int,
    M: int,
    max_length: int,
    reward_mode: str,
    device: str,
    gen_config: GenerationConfig,
) -> np.ndarray:
    """Compute empirical MC target for every token in the vocabulary.

    Returns shape [vocab_size] with the averaged reward estimate per token.
    """
    N = len(problems)
    targets = np.zeros(vocab_size, dtype=np.float64)

    for i, problem in enumerate(tqdm(problems, desc="MC targets")):
        prompt_text = f"Problem: {problem['problem']}\nAnswer:"
        prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            trajectory = model.generate(
                prompt_ids,
                generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = trajectory[0, prompt_ids.shape[1] :]
        traj_len = gen_ids.shape[0]
        if traj_len < 1:
            continue

        positions = sorted(random.sample(range(traj_len), min(M, traj_len)))
        example_targets = np.zeros(vocab_size, dtype=np.float64)
        pos_done = 0

        for pos in positions:
            context_ids = torch.cat([prompt_ids[0], gen_ids[:pos]]).unsqueeze(0)
            chunk_size = 64
            for a_start in range(0, vocab_size, chunk_size):
                a_end = min(a_start + chunk_size, vocab_size)
                bs = a_end - a_start
                forced = torch.arange(a_start, a_end, device=device)
                ctx_exp = context_ids.expand(bs, -1)
                inp = torch.cat([ctx_exp, forced.unsqueeze(1)], dim=1)
                attn = torch.ones_like(inp)

                with torch.no_grad():
                    cont = model.generate(
                        inp,
                        generation_config=gen_config,
                        attention_mask=attn,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for j in range(bs):
                    gen_part = cont[j, inp.shape[1] :]
                    gen_text = tokenizer.decode(gen_part, skip_special_tokens=True)
                    r = compute_reward(
                        gen_text, problem["solution"],
                        reward_mode, max_length, gen_part.shape[0],
                    )
                    example_targets[a_start + j] += r
            pos_done += 1

        if pos_done > 0:
            example_targets /= pos_done
        targets += example_targets / N

    return targets


def main() -> None:
    cfg = load_config()

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    device = get_str(cfg, "DEVICE", "cuda:0")
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    pca_enable = get_bool(cfg, "ENCODER_PCA_ENABLE", True)
    pca_dim = get_int(cfg, "ENCODER_PCA_DIM", 128)
    pca_whiten = get_bool(cfg, "ENCODER_PCA_WHITEN", False)
    pca_seed = get_int(cfg, "ENCODER_PCA_RANDOM_STATE", 42)
    hidden_dims_str = get_str(cfg, "ENCODER_FFN_HIDDEN_DIMS", "256,64")
    activation = get_str(cfg, "ENCODER_FFN_ACTIVATION", "ReLU")
    dropout = get_float(cfg, "ENCODER_FFN_DROPOUT", 0.0)
    use_layernorm = get_bool(cfg, "ENCODER_FFN_USE_LAYERNORM", False)
    optimizer_name = get_str(cfg, "ENCODER_OPTIMIZER", "Adam")
    lr = get_float(cfg, "ENCODER_LR", 0.001)
    weight_decay = get_float(cfg, "ENCODER_WEIGHT_DECAY", 0.0)
    batch_size = get_int(cfg, "ENCODER_BATCH_SIZE", 256)
    max_epochs = get_int(cfg, "ENCODER_MAX_EPOCHS", 100)
    seed = get_int(cfg, "ENCODER_SEED", 42)
    checkpoint_every = get_int(cfg, "ENCODER_CHECKPOINT_EVERY", 10)
    output_dir = get_str(cfg, "ENCODER_OUTPUT_DIR", "delta/outputs")

    tau = get_float(cfg, "DELTA_TAU", 1.0)
    M = get_int(cfg, "DELTA_NUM_SAMPLED_TOKENS_PER_EXAMPLE", 2)
    reward_mode = get_str(cfg, "DELTA_REWARD_MODE", "correctness")
    max_length = get_int(cfg, "DELTA_MAX_LENGTH", 512)
    split_yaml = get_str(cfg, "SPLIT_YAML_PATH", "")

    # Validation curve config
    val_enable = get_bool(cfg, "VAL_CURVE_ENABLE", False)
    val_sample_size = get_int(cfg, "VAL_CURVE_SAMPLE_SIZE", 20)
    val_eval_every = get_int(cfg, "VAL_CURVE_EVAL_EVERY", 5)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    run_dir = Path(output_dir) / f"encoder_{timestamp}"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Extract and optionally reduce embeddings
    log.info("Extracting token embeddings...")
    reduced, pca, raw_emb = extract_and_reduce(
        model_name, pca_enable, pca_dim, pca_whiten, pca_seed,
        device="cpu", trust_remote_code=trust_remote,
    )
    if pca is not None:
        save_pca(pca, run_dir / "pca.joblib")
    np.save(run_dir / "token_embeddings_raw_shape.npy", np.array(raw_emb.shape))

    input_dim = reduced.shape[1]
    vocab_size = reduced.shape[0]
    log.info(f"Embeddings: vocab={vocab_size}, input_dim={input_dim} (PCA={pca_enable})")

    # Compute MC targets using the LLM
    log.info("Computing MC targets (this may take a long time)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    lm = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
    )
    lm.eval()

    gen_cfg = GenerationConfig(max_new_tokens=max_length, do_sample=False)

    # Load training problems
    if split_yaml and Path(split_yaml).exists():
        problems = load_problems_from_yaml(split_yaml, "train")
    else:
        test_indices_str = get_str(cfg, "TEST_INDICES")
        test_indices = parse_index_string(test_indices_str)
        problems = load_problems("minerva_math", "test", test_indices)

    # Load validation problems
    val_problems: list[dict] = []
    if val_enable:
        if split_yaml and Path(split_yaml).exists():
            all_val = load_problems_from_yaml(split_yaml, "valid")
        else:
            log.warning("VAL_CURVE_ENABLE=y but no SPLIT_YAML_PATH; skipping val curve")
            val_enable = False
            all_val = []
        if val_enable and all_val:
            if val_sample_size > 0 and val_sample_size < len(all_val):
                val_problems = random.sample(all_val, val_sample_size)
            else:
                val_problems = all_val
            log.info(f"Validation curve: {len(val_problems)} problems, eval every {val_eval_every} epochs")

    mc_targets = compute_mc_targets(
        lm, tokenizer, problems, vocab_size, M, max_length, reward_mode, device, gen_cfg
    )
    mc_targets /= tau
    np.save(run_dir / "targets_full_vocab.npy", mc_targets)
    if not (val_enable and val_problems):
        del lm
        torch.cuda.empty_cache()

    # Save metadata
    save_metadata(run_dir / "metadata.json", {
        "model_name": model_name, "vocab_size": vocab_size,
        "input_dim": input_dim, "pca_enable": pca_enable, "pca_dim": pca_dim,
        "hidden_dims": hidden_dims_str, "activation": activation,
        "tau": tau, "M": M, "reward_mode": reward_mode, "max_length": max_length,
        "timestamp": timestamp,
    })

    # Build FFN
    hidden_dims = parse_hidden_dims(hidden_dims_str)
    ffn = TokenBiasFFN(input_dim, hidden_dims, activation, dropout, use_layernorm)
    ffn = ffn.to(device)
    log.info(f"FFN: {ffn}")

    # Training
    X = torch.from_numpy(reduced).float()
    Y = torch.from_numpy(mc_targets).float()
    dataset = TensorDataset(X, Y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    OptimizerClass = getattr(torch.optim, optimizer_name)
    optimizer = OptimizerClass(ffn.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()

    log_path = run_dir / "train_log.jsonl"
    log_writer = jsonlines.open(str(log_path), mode="a")
    best_loss = float("inf")

    # PlotWriter for learning curves
    from plot_writer import PlotWriter
    plot_dir = run_dir / "plots"
    pdflatex = get_str(cfg, "REINFORCE_PDFLATEX_BIN", "pdflatex")
    plot_writer = PlotWriter(str(plot_dir), pdflatex)

    for epoch in tqdm(range(1, max_epochs + 1), desc="encoder-train"):
        ffn.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = ffn(xb).squeeze(-1)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        log_entry: dict = {"step": epoch, "epoch": epoch, "loss": avg_loss}

        # Validation curve
        if val_enable and val_problems and epoch % val_eval_every == 0:
            from val_evaluator import evaluate_validation
            ffn.eval()
            bias_vec = materialize_bias_vector(ffn, X.to(device))
            val_metrics = evaluate_validation(
                lm, tokenizer, bias_vec, val_problems,
                max_gen_tokens=max_length, reward_mode=reward_mode,
                max_length=max_length,
            )
            log_entry.update(val_metrics)
            log.info(
                f"Epoch {epoch} val: correctness={val_metrics['val_correctness']:.4f} "
                f"({val_metrics['val_num_correct']}/{val_metrics['val_total']})"
            )

        log_writer.write(log_entry)

        # Update plots
        if val_enable and val_problems and epoch % val_eval_every == 0:
            plot_writer.update_tex(str(log_path), epoch)
            plot_writer.compile_pdf(epoch)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ffn.state_dict(), ckpt_dir / "encoder_best.pt")

        if epoch % checkpoint_every == 0:
            cp_path = ckpt_dir / f"encoder_step_{epoch:06d}.pt"
            torch.save({
                "epoch": epoch, "model_state": ffn.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss": avg_loss,
            }, cp_path)

    log_writer.close()
    if val_enable and val_problems:
        del lm
        torch.cuda.empty_cache()

    # Materialize final bias vector
    ffn.eval()
    bias = materialize_bias_vector(ffn, X.to(device))
    np.save(run_dir / "bias_vector_final.npy", bias.numpy())
    save_checkpoint(
        ckpt_dir / "checkpoint_final.pt",
        step=max_epochs,
        delta=bias,
        metadata={"type": "encoder", "epoch": max_epochs, "loss": best_loss},
    )
    log.info(f"Encoder training complete. Artifacts in {run_dir}")


if __name__ == "__main__":
    main()
