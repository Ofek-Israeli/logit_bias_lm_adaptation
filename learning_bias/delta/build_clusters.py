#!/usr/bin/env python3
"""Offline clustering pipeline: generate answers, embed whitespace-split strings,
run KMeans, and assign every LLM tokenizer token to its nearest centroid.

Produces artifacts needed for cluster-tied REINFORCE training.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import joblib
import numpy as np
import torch
import torch.multiprocessing as mp
from sklearn.cluster import KMeans
from tqdm import tqdm
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))
from checkpoint_utils import save_metadata
from config_loader import (
    get_bool,
    get_devices,
    get_int,
    get_str,
    load_config,
    require_designation,
    require_split_yaml_path,
    write_config_snapshot,
    write_split_yaml_snapshot,
)
from dataset_subset import load_problems_from_yaml
from hendrycks_stop import build_hendrycks_generate_kwargs
from model_load_utils import load_causal_lm
from minerva_prompt import build_prompt, get_stop_strings_for_prompt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _generate_answers(
    model, tokenizer, problems: list[dict], max_gen_tokens: int,
    batch_size: int, device: str,
) -> list[str]:
    """Generate answers for all problems using batched greedy decoding."""
    gen_config = GenerationConfig(max_new_tokens=max_gen_tokens, do_sample=False)

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = [build_prompt(p["problem"], p) for p in problems]
    stop_strings = get_stop_strings_for_prompt(prompts[0], problems[0]) if prompts else ["Problem:"]
    answers: list[str] = []

    for i in tqdm(range(0, len(prompts), batch_size), desc="generating answers"):
        batch = prompts[i : i + batch_size]
        batch_problems = problems[i : i + batch_size]
        encoded = tokenizer(
            batch, return_tensors="pt", padding=True, truncation=False,
        ).to(device)

        with torch.no_grad():
            extra_generate_kwargs = build_hendrycks_generate_kwargs(
                tokenizer=tokenizer,
                problem=batch_problems[0] if batch_problems else None,
                input_ids=encoded["input_ids"],
                stop_strings=stop_strings,
            )
            outputs = model.generate(
                **encoded, generation_config=gen_config,
                pad_token_id=tokenizer.pad_token_id,
                **extra_generate_kwargs,
            )

        prompt_len = encoded["input_ids"].shape[1]
        for j in range(outputs.shape[0]):
            gen_ids = outputs[j, prompt_len:]
            gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
            answers.append(tokenizer.decode(gen_ids, skip_special_tokens=True))

    tokenizer.padding_side = orig_padding_side
    return answers


def _generate_worker(
    rank: int,
    device: str,
    model_name: str,
    trust_remote: bool,
    problems_shard: list[dict],
    max_gen_tokens: int,
    batch_size: int,
    result_dict: dict,
) -> None:
    """Worker that loads the model on an assigned device and generates answers for its shard."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    model = load_causal_lm(
        model_name, trust_remote_code=trust_remote,
        torch_dtype=torch.float16, device_map=device,
        tokenizer=tokenizer,
    )
    model.eval()
    answers = _generate_answers(model, tokenizer, problems_shard, max_gen_tokens,
                                batch_size, device)
    result_dict[rank] = answers
    del model
    torch.cuda.empty_cache()


def _generate_answers_multi_gpu(
    model_name: str,
    trust_remote: bool,
    problems: list[dict],
    max_gen_tokens: int,
    batch_size: int,
    gpu_devices: list[str],
) -> list[str]:
    """Data-parallel generation: one model copy per configured GPU device."""
    num_gpus = len(gpu_devices)
    shard_size = math.ceil(len(problems) / num_gpus)
    shards = [problems[i * shard_size : (i + 1) * shard_size] for i in range(num_gpus)]
    shards = [s for s in shards if s]

    manager = mp.Manager()
    result_dict = manager.dict()
    processes = []
    for rank, shard in enumerate(shards):
        p = mp.Process(
            target=_generate_worker,
            args=(rank, gpu_devices[rank], model_name, trust_remote, shard, max_gen_tokens,
                  batch_size, result_dict),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    answers: list[str] = []
    for rank in range(len(shards)):
        answers.extend(result_dict[rank])
    return answers


def _build_corpus(answers: list[str], tokenizer=None) -> list[str]:
    """Split answers by whitespace and deduplicate, preserving order.

    When a tokenizer is provided, EOS/EOT special tokens are appended so
    that KMeans centroids account for stop-signal tokens.
    """
    seen: set[str] = set()
    corpus: list[str] = []
    for ans in answers:
        for token in ans.split():
            if token and token not in seen:
                seen.add(token)
                corpus.append(token)

    if tokenizer is not None:
        for attr in ("eos_token", "bos_token"):
            tok = getattr(tokenizer, attr, None)
            if tok and tok not in seen:
                seen.add(tok)
                corpus.append(tok)
        special_ids = getattr(tokenizer, "additional_special_tokens_ids", [])
        for sid in special_ids:
            s = tokenizer.decode([sid])
            if s and s not in seen:
                seen.add(s)
                corpus.append(s)

    return corpus


def _embed_strings(strings: list[str], model_name: str, batch_size: int,
                   normalize: bool) -> np.ndarray:
    """Embed a list of strings with a sentence-transformers model.

    Automatically uses multi-process encoding when more than one GPU is available.
    """
    from sentence_transformers import SentenceTransformer

    st_model = SentenceTransformer(model_name)
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1 and len(strings) > batch_size:
        devices = [f"cuda:{i}" for i in range(num_gpus)]
        pool = st_model.start_multi_process_pool(target_devices=devices)
        embeddings = st_model.encode_multi_process(
            strings, pool, batch_size=batch_size,
            normalize_embeddings=normalize,
        )
        st_model.stop_multi_process_pool(pool)
    else:
        embeddings = st_model.encode(
            strings, batch_size=batch_size, show_progress_bar=True,
            normalize_embeddings=normalize,
        )
    return np.asarray(embeddings, dtype=np.float32)


def _get_token_strings(tokenizer) -> list[str]:
    """Convert every token in the tokenizer vocabulary to a readable string."""
    vocab_size = tokenizer.vocab_size
    token_strings: list[str] = []
    for tid in range(vocab_size):
        tok = tokenizer.convert_ids_to_tokens(tid)
        s = tokenizer.convert_tokens_to_string([tok])
        token_strings.append(s)
    return token_strings


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "build-clusters")

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    split_yaml = require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", "train_valid_test.yaml"))
    max_gen_tokens = get_int(cfg, "DELTA_MAX_LENGTH", 2048)

    embed_model_name = get_str(cfg, "CLUSTER_EMBEDDING_MODEL",
                               "sentence-transformers/all-mpnet-base-v2")
    K = get_int(cfg, "CLUSTER_K", 256)
    seed = get_int(cfg, "CLUSTER_SEED", 42)
    normalize = get_bool(cfg, "CLUSTER_NORMALIZE", True)
    gen_batch = get_int(cfg, "CLUSTER_GEN_BATCH_SIZE", 8)
    embed_batch = get_int(cfg, "CLUSTER_EMBED_BATCH_SIZE", 256)
    max_samples = get_int(cfg, "CLUSTER_MAX_SAMPLES", 0)
    cluster_output_dir = get_str(cfg, "CLUSTER_OUTPUT_DIR", "")
    output_dir = cluster_output_dir or (get_str(cfg, "OUTPUT_DIR", "outputs") + "/clusters")

    np.random.seed(seed)
    torch.manual_seed(seed)

    if devices and all(d.startswith("cuda:") for d in devices):
        num_gpus = len(devices)
    else:
        num_gpus = 1
    log.info(f"Configured devices={devices}; using {num_gpus} GPU worker(s)")

    # --- Step 1: Load cluster problems ---
    problems = load_problems_from_yaml(split_yaml, "cluster")
    if max_samples > 0:
        problems = problems[:max_samples]
    log.info(f"Loaded {len(problems)} cluster problems")

    # --- Step 2: Generate answers ---
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size

    t0 = time.time()
    if num_gpus > 1:
        log.info(f"Multi-GPU generation: splitting {len(problems)} problems across {num_gpus} GPUs")
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass
        gpu_devices = devices if devices and all(d.startswith("cuda:") for d in devices) else [f"cuda:{i}" for i in range(num_gpus)]
        answers = _generate_answers_multi_gpu(
            model_name, trust_remote, problems, max_gen_tokens, gen_batch, gpu_devices,
        )
    else:
        log.info(f"Loading LLM: {model_name}")
        model = load_causal_lm(
            model_name, trust_remote_code=trust_remote,
            torch_dtype=torch.float16, device_map=device,
            tokenizer=tokenizer,
        )
        model.eval()
        answers = _generate_answers(model, tokenizer, problems, max_gen_tokens,
                                    gen_batch, device)
        del model
        torch.cuda.empty_cache()
    log.info(f"Generated {len(answers)} answers in {time.time() - t0:.1f}s")

    # --- Step 3: Build corpus ---
    corpus = _build_corpus(answers, tokenizer)
    log.info(f"Corpus: {len(corpus)} unique strings (incl. special tokens)")

    # --- Step 4: Embed corpus ---
    log.info(f"Embedding corpus with {embed_model_name}")
    corpus_embeddings = _embed_strings(corpus, embed_model_name, embed_batch, normalize)
    log.info(f"Corpus embeddings shape: {corpus_embeddings.shape}")

    # --- Step 5: KMeans ---
    log.info(f"Running KMeans with K={K}")
    kmeans = KMeans(n_clusters=K, random_state=seed, n_init=10)
    kmeans.fit(corpus_embeddings)
    log.info(f"KMeans inertia: {kmeans.inertia_:.4f}")

    # --- Step 6: Embed all tokenizer tokens ---
    log.info(f"Embedding {vocab_size} tokenizer tokens")
    token_strings = _get_token_strings(tokenizer)
    token_embeddings = _embed_strings(token_strings, embed_model_name, embed_batch, normalize)
    log.info(f"Token embeddings shape: {token_embeddings.shape}")

    # --- Step 7: Assign tokens to nearest centroid ---
    token_to_cluster = kmeans.predict(token_embeddings).astype(np.int32)
    cluster_counts = np.bincount(token_to_cluster, minlength=K)
    log.info(f"Cluster sizes: min={cluster_counts.min()}, max={cluster_counts.max()}, "
             f"mean={cluster_counts.mean():.1f}")

    # --- Step 8: Save artifacts ---
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / f"clusters_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    write_split_yaml_snapshot(out_dir, split_yaml)

    with open(out_dir / "generated_answers.json", "w") as f:
        json.dump(answers, f, indent=2)

    with open(out_dir / "cluster_corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)

    joblib.dump(kmeans, str(out_dir / "kmeans_model.pkl"))

    np.save(str(out_dir / "token_to_cluster.npy"), token_to_cluster)

    token_cluster_dict = {str(tid): int(cid) for tid, cid in enumerate(token_to_cluster)}
    with open(out_dir / "token_to_cluster.json", "w") as f:
        json.dump(token_cluster_dict, f, indent=2)

    save_metadata(out_dir / "metadata.json", {
        "llm_model": model_name,
        "tokenizer": model_name,
        "embedding_model": embed_model_name,
        "K": K,
        "seed": seed,
        "normalize": normalize,
        "gen_batch_size": gen_batch,
        "embed_batch_size": embed_batch,
        "max_samples": max_samples,
        "vocab_size": vocab_size,
        "corpus_size": len(corpus),
        "num_answers": len(answers),
        "split_yaml": split_yaml,
        "cluster_subset": "cluster",
        "timestamp": timestamp,
        "kmeans_inertia": float(kmeans.inertia_),
        "cluster_size_min": int(cluster_counts.min()),
        "cluster_size_max": int(cluster_counts.max()),
        "cluster_size_mean": float(cluster_counts.mean()),
    })

    log.info(f"All artifacts saved to {out_dir}")
    log.info(f"Use token_to_cluster.npy as CLUSTER_MAP_PATH for tied training")


if __name__ == "__main__":
    main()
