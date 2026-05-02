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
import site
import sys
import sysconfig
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from urllib.parse import urlparse

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import joblib
import numpy as np
import torch
import torch.multiprocessing as mp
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
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def _resolve_learning_bias_path(raw_path: str) -> Path:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = (Path(__file__).resolve().parent.parent / path).resolve()
    return path


def _prepend_rapids_ld_library_path() -> None:
    roots: set[str] = set(site.getsitepackages())
    roots.add(sysconfig.get_path("platlib"))
    roots.add(sysconfig.get_path("purelib"))
    user = site.getusersitepackages()
    if user:
        roots.add(user)
    subdirs = (
        "libcuml/lib64",
        "libcuml/lib",
        "nvidia/nvjitlink/lib",
        "nvidia/cusparse/lib",
        "nvidia/cuda_runtime/lib",
    )
    entries: list[str] = []
    seen: set[str] = set()
    for root in sorted(roots):
        base = Path(root)
        for rel in subdirs:
            p = base / rel
            if p.is_dir():
                s = str(p.resolve())
                if s not in seen:
                    seen.add(s)
                    entries.append(s)
    if not entries:
        return
    prev = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(entries + ([prev] if prev else []))


def _parse_gpu_ids(raw: str) -> list[int]:
    ids: list[int] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        ids.append(int(item))
    if not ids:
        raise ValueError("CLUSTER_GPU_IDS must provide at least one GPU id.")
    return ids


def _load_answers_from_confirmatory_jsonl(
    input_jsonl: Path,
    *,
    progress_log_every: int,
) -> list[str]:
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Confirmatory JSONL not found: {input_jsonl}")

    answers: list[str] = []
    rows_seen = 0
    rows_missing_text = 0
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            rows_seen += 1
            if progress_log_every > 0 and rows_seen % progress_log_every == 0:
                log.info(
                    "JSONL load progress: rows_seen=%d usable_answers=%d rows_missing_text=%d",
                    rows_seen,
                    len(answers),
                    rows_missing_text,
                )
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no} in {input_jsonl}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at line {line_no} in {input_jsonl}")

            text = str(obj.get("generated_text_full") or obj.get("generated_text") or "").strip()
            if not text:
                rows_missing_text += 1
                continue
            answers.append(text)

    log.info(
        "Loaded confirmatory answers from %s: rows_seen=%d usable_answers=%d rows_missing_text=%d",
        input_jsonl,
        rows_seen,
        len(answers),
        rows_missing_text,
    )
    return answers


def _generate_answers(
    model, tokenizer, problems: list[dict], max_gen_tokens: int,
    batch_size: int, device: str,
) -> list[str]:
    """Generate answers for all problems using batched greedy decoding."""
    from hendrycks_stop import build_hendrycks_generate_kwargs
    from minerva_prompt import build_prompt, get_stop_strings_for_prompt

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
    from model_load_utils import load_causal_lm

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


def _build_corpus(
    answers: list[str],
    tokenizer=None,
    *,
    progress_log_every: int,
) -> list[str]:
    """Split answers by whitespace and deduplicate, preserving order.

    When a tokenizer is provided, EOS/EOT special tokens are appended so
    that KMeans centroids account for stop-signal tokens.
    """
    seen: set[str] = set()
    corpus: list[str] = []
    for idx, ans in enumerate(answers, start=1):
        if progress_log_every > 0 and idx % progress_log_every == 0:
            log.info(
                "Corpus build progress: answers=%d/%d unique_strings=%d",
                idx,
                len(answers),
                len(corpus),
            )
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


def _embed_strings(
    strings: list[str],
    model_name: str,
    batch_size: int,
    normalize: bool,
    *,
    progress_log_every: int,
    stage_name: str,
) -> np.ndarray:
    """Embed a list of strings with a sentence-transformers model.

    Automatically uses multi-process encoding when more than one GPU is available.
    """
    from sentence_transformers import SentenceTransformer

    safe_strings: list[str] = []
    sanitized_count = 0
    for s in strings:
        text = str(s)
        try:
            urlparse(text)
        except ValueError:
            # SentenceTransformers modality inference calls urlparse() on text
            # inputs; malformed IPv6-like strings can raise ValueError.
            text = text.replace("[", "(").replace("]", ")")
            sanitized_count += 1
        safe_strings.append(text)
    if sanitized_count > 0:
        log.warning(
            "Sanitized %d malformed URL-like strings before embedding.",
            sanitized_count,
        )

    st_model = SentenceTransformer(model_name)
    chunk_size = max(batch_size, batch_size * 64)
    chunks = [safe_strings[i : i + chunk_size] for i in range(0, len(safe_strings), chunk_size)]
    num_gpus = torch.cuda.device_count()
    embeddings_list: list[np.ndarray] = []
    if num_gpus > 1 and len(safe_strings) > batch_size:
        devices = [f"cuda:{i}" for i in range(num_gpus)]
        pool = st_model.start_multi_process_pool(target_devices=devices)
        for idx, chunk in enumerate(chunks, start=1):
            chunk_emb = st_model.encode_multi_process(
                chunk, pool, batch_size=batch_size,
                normalize_embeddings=normalize,
            )
            embeddings_list.append(np.asarray(chunk_emb, dtype=np.float32))
            if progress_log_every > 0 and idx % progress_log_every == 0:
                done = sum(x.shape[0] for x in embeddings_list)
                log.info(
                    "%s embedding progress: chunks=%d/%d rows=%d/%d",
                    stage_name,
                    idx,
                    len(chunks),
                    done,
                    len(safe_strings),
                )
        st_model.stop_multi_process_pool(pool)
    else:
        for idx, chunk in enumerate(chunks, start=1):
            chunk_emb = st_model.encode(
                chunk, batch_size=batch_size, show_progress_bar=True,
                normalize_embeddings=normalize,
            )
            embeddings_list.append(np.asarray(chunk_emb, dtype=np.float32))
            if progress_log_every > 0 and idx % progress_log_every == 0:
                done = sum(x.shape[0] for x in embeddings_list)
                log.info(
                    "%s embedding progress: chunks=%d/%d rows=%d/%d",
                    stage_name,
                    idx,
                    len(chunks),
                    done,
                    len(safe_strings),
                )
    return np.concatenate(embeddings_list, axis=0) if embeddings_list else np.zeros((0, 0), dtype=np.float32)


def _get_token_strings(tokenizer, *, progress_log_every: int) -> list[str]:
    """Convert every token in the tokenizer vocabulary to a readable string."""
    vocab_size = tokenizer.vocab_size
    token_strings: list[str] = []
    for tid in range(vocab_size):
        tok = tokenizer.convert_ids_to_tokens(tid)
        s = tokenizer.convert_tokens_to_string([tok])
        token_strings.append(s)
        if progress_log_every > 0 and (tid + 1) % progress_log_every == 0:
            log.info("Token-string conversion progress: %d/%d", tid + 1, vocab_size)
    return token_strings


def _fit_cuml_kmeans_multi_gpu(
    embeddings: np.ndarray,
    *,
    k: int,
    seed: int,
    gpu_ids: list[int],
    workers: int,
) -> tuple[np.ndarray, float]:
    _prepend_rapids_ld_library_path()
    try:
        import dask.array as da
        from dask.distributed import Client
        from dask_cuda import LocalCUDACluster
        from cuml.dask.cluster import KMeans as DaskKMeans
    except Exception as exc:
        raise RuntimeError(
            "CLUSTER_BACKEND='cuml' requires dask-cuda + dask distributed + cuml.dask."
        ) from exc

    if workers <= 0:
        workers = len(gpu_ids)
    workers = max(1, min(workers, len(gpu_ids)))
    visible = ",".join(str(i) for i in gpu_ids)
    chunk_rows = max(1, math.ceil(embeddings.shape[0] / workers))
    cluster = LocalCUDACluster(
        CUDA_VISIBLE_DEVICES=visible,
        n_workers=workers,
        threads_per_worker=1,
    )
    client = Client(cluster)
    try:
        x = da.from_array(np.asarray(embeddings, dtype=np.float32), chunks=(chunk_rows, embeddings.shape[1]))
        km = DaskKMeans(n_clusters=k, random_state=seed, n_init=10)
        km.fit(x)
        centers_raw = km.cluster_centers_
        if hasattr(centers_raw, "compute"):
            centers_raw = centers_raw.compute()
        mod = getattr(type(centers_raw), "__module__", "") or ""
        if mod.startswith("cupy"):
            centers = np.asarray(centers_raw.get(), dtype=np.float32)
        else:
            centers = np.asarray(centers_raw, dtype=np.float32)
        inertia = float(km.inertia_)
    finally:
        client.close()
        cluster.close()
    return centers, inertia


def _assign_worker(
    token_embeddings_path: str,
    centers_path: str,
    start: int,
    end: int,
    gpu_id: int,
) -> np.ndarray:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    try:
        import cupy as cp
    except Exception as exc:
        raise RuntimeError("Token assignment requires CuPy in cuML mode.") from exc
    token_embeddings = np.load(token_embeddings_path, mmap_mode="r")
    centers = np.load(centers_path)
    x = cp.asarray(token_embeddings[start:end], dtype=cp.float32)
    c = cp.asarray(centers, dtype=cp.float32)
    x2 = cp.sum(x * x, axis=1, keepdims=True)
    c2 = cp.sum(c * c, axis=1).reshape(1, -1)
    dist = x2 + c2 - (2.0 * x @ c.T)
    labels = cp.argmin(dist, axis=1)
    return cp.asnumpy(labels).astype(np.int32)


def _assign_tokens_multi_gpu(
    token_embeddings: np.ndarray,
    centers: np.ndarray,
    *,
    gpu_ids: list[int],
    workers: int,
    progress_log_every: int,
) -> np.ndarray:
    if workers <= 0:
        workers = len(gpu_ids)
    workers = max(1, min(workers, len(gpu_ids)))
    n = token_embeddings.shape[0]
    chunk_rows = max(1, math.ceil(n / workers))
    tasks: list[tuple[int, int, int]] = []
    for idx, start in enumerate(range(0, n, chunk_rows)):
        end = min(start + chunk_rows, n)
        gpu_id = gpu_ids[idx % len(gpu_ids)]
        tasks.append((start, end, gpu_id))

    with tempfile.NamedTemporaryFile(prefix="token_emb_", suffix=".npy", delete=False) as tok_tmp:
        tok_path = tok_tmp.name
    with tempfile.NamedTemporaryFile(prefix="cluster_centers_", suffix=".npy", delete=False) as ctr_tmp:
        ctr_path = ctr_tmp.name
    try:
        np.save(tok_path, np.asarray(token_embeddings, dtype=np.float32))
        np.save(ctr_path, np.asarray(centers, dtype=np.float32))
        labels_out = np.zeros((n,), dtype=np.int32)
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map = {
                pool.submit(_assign_worker, tok_path, ctr_path, start, end, gpu_id): (start, end, gpu_id)
                for (start, end, gpu_id) in tasks
            }
            completed = 0
            for fut in as_completed(future_map):
                start, end, gpu_id = future_map[fut]
                labels_chunk = fut.result()
                labels_out[start:end] = labels_chunk
                completed += 1
                if progress_log_every > 0 and completed % progress_log_every == 0:
                    log.info(
                        "Token assignment progress: chunks=%d/%d rows=%d/%d last_gpu=%d",
                        completed,
                        len(tasks),
                        end,
                        n,
                        gpu_id,
                    )
        return labels_out
    finally:
        if os.path.exists(tok_path):
            os.remove(tok_path)
        if os.path.exists(ctr_path):
            os.remove(ctr_path)


def main() -> None:
    cfg = load_config()
    require_designation(cfg, "build-clusters")
    run_started = time.perf_counter()
    stage_times: dict[str, float] = {}

    model_name = get_str(cfg, "MODEL_NAME_OR_PATH")
    devices = get_devices(cfg)
    device = devices[0] if devices else "cuda:0"
    trust_remote = get_bool(cfg, "TRUST_REMOTE_CODE", True)
    cluster_input_jsonl_raw = get_str(cfg, "CLUSTER_INPUT_JSONL_PATH", "").strip()
    split_yaml = (
        None
        if cluster_input_jsonl_raw
        else require_split_yaml_path(get_str(cfg, "SPLIT_YAML_PATH", "train_valid_test.yaml"))
    )
    max_gen_tokens = get_int(cfg, "DELTA_MAX_LENGTH", 2048)

    embed_model_name = get_str(cfg, "CLUSTER_EMBEDDING_MODEL",
                               "sentence-transformers/all-mpnet-base-v2")
    K = get_int(cfg, "CLUSTER_K", 256)
    seed = get_int(cfg, "CLUSTER_SEED", 42)
    normalize = get_bool(cfg, "CLUSTER_NORMALIZE", True)
    gen_batch = get_int(cfg, "CLUSTER_GEN_BATCH_SIZE", 8)
    embed_batch = get_int(cfg, "CLUSTER_EMBED_BATCH_SIZE", 256)
    backend = get_str(cfg, "CLUSTER_BACKEND", "cuml").strip().lower()
    gpu_ids = _parse_gpu_ids(get_str(cfg, "CLUSTER_GPU_IDS", "0,1,2,3,4,5,6,7"))
    workers_cfg = get_int(cfg, "CLUSTER_WORKERS", 0)
    progress_log_every = get_int(cfg, "CLUSTER_PROGRESS_LOG_EVERY", 100)
    max_samples = get_int(cfg, "CLUSTER_MAX_SAMPLES", 0)
    cluster_output_dir = get_str(cfg, "CLUSTER_OUTPUT_DIR", "")
    output_dir = cluster_output_dir or (get_str(cfg, "OUTPUT_DIR", "outputs") + "/clusters")
    cluster_input_jsonl_path = (
        _resolve_learning_bias_path(cluster_input_jsonl_raw)
        if cluster_input_jsonl_raw
        else None
    )

    np.random.seed(seed)
    torch.manual_seed(seed)

    if backend != "cuml":
        raise ValueError(
            "build-answer-token-clusters now requires CLUSTER_BACKEND='cuml' "
            "to distribute clustering across GPUs."
        )
    _prepend_rapids_ld_library_path()
    try:
        import cupy  # noqa: F401
        import cuml  # noqa: F401
        import dask_cuda  # noqa: F401
        import dask.distributed  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "CLUSTER_BACKEND='cuml' is enabled but required GPU dependencies are missing: "
            "cupy, cuml, dask-cuda, and dask distributed."
        ) from exc

    if devices and all(d.startswith("cuda:") for d in devices):
        num_gpus = len(devices)
    else:
        num_gpus = 1
    workers = workers_cfg if workers_cfg > 0 else len(gpu_ids)
    workers = max(1, min(workers, len(gpu_ids)))
    log.info(
        "Configured devices=%s; generation_workers=%d; backend=%s; gpu_ids=%s; kmeans_workers=%d; progress_every=%d",
        devices,
        num_gpus,
        backend,
        gpu_ids,
        workers,
        progress_log_every,
    )

    # --- Step 1: Load tokenizer ---
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    vocab_size = tokenizer.vocab_size
    stage_times["tokenizer_load_sec"] = float(time.perf_counter() - t0)

    # --- Step 2: Get answers from configured source ---
    t0 = time.perf_counter()
    if cluster_input_jsonl_path is not None:
        corpus_source = "confirmatory_jsonl"
        problems: list[dict] = []
        answers = _load_answers_from_confirmatory_jsonl(
            cluster_input_jsonl_path,
            progress_log_every=max(10_000, progress_log_every * 100),
        )
        if max_samples > 0:
            answers = answers[:max_samples]
            log.info("Applied CLUSTER_MAX_SAMPLES to JSONL answers: %d", len(answers))
        if not answers:
            raise ValueError(
                f"No usable answers found in confirmatory JSONL source: {cluster_input_jsonl_path}"
            )
    else:
        corpus_source = "generated"
        # --- Step 2a: Load cluster problems ---
        from dataset_subset import load_problems_from_yaml

        problems = load_problems_from_yaml(split_yaml, "cluster")
        if max_samples > 0:
            problems = problems[:max_samples]
        log.info(f"Loaded {len(problems)} cluster problems")

        # --- Step 2b: Generate answers ---
        t0 = time.time()
        if num_gpus > 1:
            log.info(f"Multi-GPU generation: splitting {len(problems)} problems across {num_gpus} GPUs")
            try:
                mp.set_start_method("spawn", force=True)
            except RuntimeError:
                pass
            gpu_devices = (
                devices
                if devices and all(d.startswith("cuda:") for d in devices)
                else [f"cuda:{i}" for i in range(num_gpus)]
            )
            answers = _generate_answers_multi_gpu(
                model_name, trust_remote, problems, max_gen_tokens, gen_batch, gpu_devices,
            )
        else:
            from model_load_utils import load_causal_lm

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
    stage_times["answer_source_sec"] = float(time.perf_counter() - t0)

    # --- Step 3: Build corpus ---
    t0 = time.perf_counter()
    corpus = _build_corpus(
        answers,
        tokenizer,
        progress_log_every=max(10_000, progress_log_every * 100),
    )
    log.info(f"Corpus: {len(corpus)} unique strings (incl. special tokens)")
    stage_times["build_corpus_sec"] = float(time.perf_counter() - t0)

    # --- Step 4: Embed corpus ---
    t0 = time.perf_counter()
    log.info(f"Embedding corpus with {embed_model_name}")
    corpus_embeddings = _embed_strings(
        corpus,
        embed_model_name,
        embed_batch,
        normalize,
        progress_log_every=progress_log_every,
        stage_name="corpus",
    )
    log.info(f"Corpus embeddings shape: {corpus_embeddings.shape}")
    stage_times["embed_corpus_sec"] = float(time.perf_counter() - t0)

    # --- Step 5: KMeans ---
    t0 = time.perf_counter()
    log.info("Running cuML multi-GPU KMeans with K=%d", K)
    centers, kmeans_inertia = _fit_cuml_kmeans_multi_gpu(
        corpus_embeddings,
        k=K,
        seed=seed,
        gpu_ids=gpu_ids,
        workers=workers,
    )
    log.info("KMeans done: inertia=%.4f centers_shape=%s", kmeans_inertia, tuple(centers.shape))
    stage_times["kmeans_fit_sec"] = float(time.perf_counter() - t0)

    # --- Step 6: Embed all tokenizer tokens ---
    t0 = time.perf_counter()
    log.info(f"Embedding {vocab_size} tokenizer tokens")
    token_strings = _get_token_strings(
        tokenizer,
        progress_log_every=max(10_000, progress_log_every * 100),
    )
    token_embeddings = _embed_strings(
        token_strings,
        embed_model_name,
        embed_batch,
        normalize,
        progress_log_every=progress_log_every,
        stage_name="token_vocab",
    )
    log.info(f"Token embeddings shape: {token_embeddings.shape}")
    stage_times["embed_token_vocab_sec"] = float(time.perf_counter() - t0)

    # --- Step 7: Assign tokens to nearest centroid ---
    t0 = time.perf_counter()
    token_to_cluster = _assign_tokens_multi_gpu(
        token_embeddings,
        centers,
        gpu_ids=gpu_ids,
        workers=workers,
        progress_log_every=progress_log_every,
    )
    cluster_counts = np.bincount(token_to_cluster, minlength=K)
    log.info(f"Cluster sizes: min={cluster_counts.min()}, max={cluster_counts.max()}, "
             f"mean={cluster_counts.mean():.1f}")
    stage_times["assign_tokens_sec"] = float(time.perf_counter() - t0)

    # --- Step 8: Save artifacts ---
    t0 = time.perf_counter()
    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir = Path(output_dir) / f"clusters_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(out_dir)
    if split_yaml:
        write_split_yaml_snapshot(out_dir, split_yaml)

    with open(out_dir / "generated_answers.json", "w") as f:
        json.dump(answers, f, indent=2)

    with open(out_dir / "cluster_corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)

    kmeans_model_payload = {
        "backend": "cuml_multi_gpu_dask",
        "n_clusters": int(K),
        "random_state": int(seed),
        "gpu_ids": [int(x) for x in gpu_ids],
        "workers": int(workers),
        "cluster_centers": np.asarray(centers, dtype=np.float32),
        "inertia": float(kmeans_inertia),
    }
    joblib.dump(kmeans_model_payload, str(out_dir / "kmeans_model.pkl"))

    np.save(str(out_dir / "token_to_cluster.npy"), token_to_cluster)

    token_cluster_dict = {str(tid): int(cid) for tid, cid in enumerate(token_to_cluster)}
    with open(out_dir / "token_to_cluster.json", "w") as f:
        json.dump(token_cluster_dict, f, indent=2)

    stage_times["save_artifacts_sec"] = float(time.perf_counter() - t0)
    runtime_total_sec = float(time.perf_counter() - run_started)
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
        "corpus_source": corpus_source,
        "cluster_input_jsonl_path": (
            str(cluster_input_jsonl_path) if cluster_input_jsonl_path is not None else None
        ),
        "cluster_backend": backend,
        "cluster_gpu_ids": [int(x) for x in gpu_ids],
        "cluster_worker_count": int(workers),
        "progress_log_every": int(progress_log_every),
        "timestamp": timestamp,
        "kmeans_inertia": float(kmeans_inertia),
        "cluster_size_min": int(cluster_counts.min()),
        "cluster_size_max": int(cluster_counts.max()),
        "cluster_size_mean": float(cluster_counts.mean()),
        "stage_times_sec": stage_times,
        "runtime_total_sec": runtime_total_sec,
    })

    log.info(f"All artifacts saved to {out_dir}")
    log.info("Stage timing summary: %s", stage_times)
    log.info(f"Use token_to_cluster.npy as CLUSTER_MAP_PATH for tied training")


if __name__ == "__main__":
    main()
