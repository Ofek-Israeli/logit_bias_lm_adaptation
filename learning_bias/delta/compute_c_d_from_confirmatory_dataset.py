#!/usr/bin/env python3
r"""Estimate per-token C(y), D(y) from confirmatory JSONL.

For sampled positions, define:
  C(y) = sum 1{tok=y, rollout incorrect} / pi0(y | prefix)
  D(y) = sum 1{tok=y, rollout correct}   / pi0(y | prefix)

Rows mapped to the YAML valid split are always excluded.
Output is a float32 tensor with shape [vocab_size, 2], columns [C, D].
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from compute_iwre_from_confirmatory_dataset import (  # noqa: E402
    EPS,
    ROW_INDEX_KEY,
    ROW_PAYLOAD_KEY,
    _extract_gen_ids,
    _load_valid_problem_keys,
    _parse_reward,
    _shard_dataset,
    _torch_dtype_from_name,
)
from config_loader import (  # noqa: E402
    get_designation,
    get_devices,
    get_int,
    get_model_backend,
    get_str,
    load_config,
    require_split_yaml_path,
    validate_runtime_config,
)
from model_load_utils import load_causal_lm  # noqa: E402
from vocab_size_utils import infer_vocab_size_from_model  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger(__name__)

EXPECTED_DESIGNATION = 'calculate_c_d'
DEFAULT_MODEL = 'meta-llama/Meta-Llama-3.1-8B-Instruct'


@dataclass
class CdWorkItem:
    row_index: int
    prompt_text: str
    gen_ids: list[int]
    sampled_positions: list[int]  # deterministic random order (not sorted)
    reward: float


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Compute C(y), D(y) from confirmatory dataset.')
    parser.add_argument('--input-jsonl', default=None, help='Path to confirmatory JSONL file.')
    parser.add_argument(
        '--num-sampled-positions',
        type=int,
        default=None,
        help='Sampled positions per trajectory (P).',
    )
    parser.add_argument('--output-pt', default=None, help='Output .pt path for [C, D] tensor.')
    parser.add_argument('--model-name', default=None, help='HF model/tokenizer id.')
    parser.add_argument('--seed', type=int, default=None, help='Sampling seed.')
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Trajectory rows per forward batch per worker.',
    )
    parser.add_argument('--max-rows', type=int, default=None, help='Optional row cap (0 = all).')
    parser.add_argument(
        '--dtype',
        default=None,
        choices=['float16', 'bfloat16', 'float32'],
        help='Model compute dtype.',
    )
    parser.add_argument(
        '--devices',
        default=None,
        help='Comma-separated devices (e.g., "cuda:0,cuda:1" or "cpu").',
    )
    parser.add_argument(
        '--progress-log-every',
        type=int,
        default=None,
        help='Log worker progress every N processed rows (0 disables periodic logs).',
    )
    parser.add_argument(
        '--trust-remote-code',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Trust remote code when loading model/tokenizer.',
    )
    parser.add_argument(
        '--split-yaml-path',
        default=None,
        help='Split YAML path used to exclude the valid subset.',
    )
    return parser.parse_args()


def _sample_positions_ordered(num_tokens: int, *, s: int, seed: int, row_index: int) -> list[int]:
    if num_tokens <= 0:
        return []
    take = min(s, num_tokens)
    if take == num_tokens:
        return list(range(num_tokens))
    row_seed = (int(seed) * 1_000_003 + int(row_index) * 97_409) & 0xFFFFFFFF
    rng = random.Random(row_seed)
    return [int(x) for x in rng.sample(range(num_tokens), take)]


def _build_cd_work_item(
    obj: dict[str, Any], *, seed: int, s: int, row_index: int, vocab_size: int | None = None
) -> CdWorkItem | None:
    prompt_text = str(obj.get('prompt_text', ''))
    if not prompt_text:
        raise ValueError(f'Missing prompt_text at row_index={row_index}.')
    gen_ids = _extract_gen_ids(obj, row_index=row_index, vocab_size=vocab_size)
    sampled_positions = _sample_positions_ordered(len(gen_ids), s=s, seed=seed, row_index=row_index)
    if not sampled_positions:
        return None
    reward = _parse_reward(obj, row_index=row_index)
    return CdWorkItem(
        row_index=row_index,
        prompt_text=prompt_text,
        gen_ids=gen_ids,
        sampled_positions=sampled_positions,
        reward=reward,
    )


def _resolve_run_args(args: argparse.Namespace, cfg: dict[str, str]) -> dict[str, Any]:
    designation = get_designation(cfg) if cfg else ''
    if designation and designation != EXPECTED_DESIGNATION:
        raise ValueError(
            f'This target requires designation {EXPECTED_DESIGNATION!r}, but config has {designation!r}.'
        )

    input_jsonl = args.input_jsonl or get_str(cfg, 'CD_INPUT_JSONL_PATH', '')
    split_yaml_path_raw = args.split_yaml_path or get_str(cfg, 'CD_SPLIT_YAML_PATH', '')
    output_pt = args.output_pt or get_str(cfg, 'CD_OUTPUT_PT_PATH', '')
    sampled_positions = (
        int(args.num_sampled_positions)
        if args.num_sampled_positions is not None
        else get_int(cfg, 'CD_NUM_SAMPLED_POSITIONS', 0)
    )
    model_name = args.model_name or get_str(cfg, 'MODEL_NAME_OR_PATH', DEFAULT_MODEL) or DEFAULT_MODEL
    seed = int(args.seed) if args.seed is not None else get_int(cfg, 'CD_SEED', 42)
    batch_size = int(args.batch_size) if args.batch_size is not None else get_int(cfg, 'CD_BATCH_SIZE', 8)
    max_rows = int(args.max_rows) if args.max_rows is not None else get_int(cfg, 'CD_MAX_ROWS', 0)
    progress_log_every = (
        int(args.progress_log_every)
        if args.progress_log_every is not None
        else get_int(cfg, 'CD_PROGRESS_LOG_EVERY', 200)
    )
    dtype_name = args.dtype or get_str(cfg, 'CD_DTYPE', 'float16') or 'float16'
    trust_remote_code = (
        bool(args.trust_remote_code)
        if args.trust_remote_code is not None
        else get_str(cfg, 'TRUST_REMOTE_CODE', 'y') == 'y'
    )
    model_backend = get_model_backend(cfg) if cfg else "transformers"

    cfg_devices_raw = get_str(cfg, 'CD_DEVICES', '').strip() if cfg else ''
    if args.devices:
        devices = [d.strip() for d in args.devices.split(',') if d.strip()]
    elif cfg_devices_raw:
        devices = [d.strip() for d in cfg_devices_raw.split(',') if d.strip()]
    elif cfg:
        devices = get_devices(cfg)
    else:
        devices = ['cuda:0']

    if not input_jsonl:
        raise ValueError('Missing input JSONL path (use --input-jsonl or CD_INPUT_JSONL_PATH in config).')
    split_yaml_path = require_split_yaml_path(split_yaml_path_raw)
    if not output_pt:
        raise ValueError('Missing output path (use --output-pt or CD_OUTPUT_PT_PATH in config).')
    if sampled_positions <= 0:
        raise ValueError('CD_NUM_SAMPLED_POSITIONS / --num-sampled-positions must be > 0.')
    if batch_size <= 0:
        raise ValueError('CD_BATCH_SIZE / --batch-size must be > 0.')
    if not devices:
        raise ValueError('No devices configured.')
    if max_rows < 0:
        raise ValueError('--max-rows must be >= 0.')
    if progress_log_every < 0:
        raise ValueError('--progress-log-every must be >= 0.')

    return {
        'input_jsonl': str(Path(input_jsonl).expanduser().resolve()),
        'split_yaml_path': str(split_yaml_path),
        'output_pt': str(Path(output_pt).expanduser().resolve()),
        'num_sampled_positions': int(sampled_positions),
        'model_name': str(model_name),
        'seed': int(seed),
        'batch_size': int(batch_size),
        'max_rows': int(max_rows),
        'progress_log_every': int(progress_log_every),
        'dtype_name': str(dtype_name),
        'dtype': _torch_dtype_from_name(dtype_name),
        'devices': devices,
        'trust_remote_code': bool(trust_remote_code),
        'model_backend': str(model_backend),
    }


def _output_metadata_path(output_pt: Path) -> Path:
    stem = output_pt.with_suffix('')
    return stem.with_name(stem.name + '.metadata.json')


def _prepare_log_probs(
    *,
    items: list[CdWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
) -> tuple[torch.Tensor, list[int]]:
    prompts = [it.prompt_text for it in items]
    prompt_batch = tokenizer(
        prompts,
        add_special_tokens=False,
        return_attention_mask=False,
        padding=False,
    )['input_ids']

    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for prompt_ids, item in zip(prompt_batch, items):
        if not prompt_ids:
            raise ValueError(f'Empty prompt tokenization at row_index={item.row_index}')
        full_ids = [int(x) for x in prompt_ids] + [int(x) for x in item.gen_ids]
        seqs.append(full_ids)
        prompt_lens.append(len(prompt_ids))

    max_len = max(len(seq) for seq in seqs)
    batch_size = len(seqs)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, seq in enumerate(seqs):
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :L] = 1

    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    if hasattr(model, "forward_logits_batch"):
        logits = model.forward_logits_batch(input_ids=input_ids, attention_mask=attention_mask)
    else:
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    logits = logits.float()
    log_probs = torch.log_softmax(logits, dim=-1)
    return log_probs, prompt_lens


def _score_batch_cd(
    *,
    items: list[CdWorkItem],
    tokenizer,
    model,
    pad_token_id: int,
    device: str,
    c_sum: np.ndarray,
    d_sum: np.ndarray,
) -> tuple[int, int]:
    """Score a batch and update C/D numerators.

    Returns: (used_positions, clamped_probability_count)
    """
    log_probs, prompt_lens = _prepare_log_probs(
        items=items,
        tokenizer=tokenizer,
        model=model,
        pad_token_id=pad_token_id,
        device=device,
    )

    used_positions = 0
    clamped_positions = 0
    for i, item in enumerate(items):
        prompt_len = prompt_lens[i]
        reward = float(item.reward)
        for pos0 in item.sampled_positions:
            predictor_pos = prompt_len + pos0 - 1
            if predictor_pos < 0:
                raise ValueError(
                    f'Invalid predictor position at row_index={item.row_index}, sampled_pos={pos0}'
                )
            tok_id = int(item.gen_ids[pos0])
            token_logp = float(log_probs[i, predictor_pos, tok_id].item())
            p0 = math.exp(token_logp)
            if p0 < EPS:
                p0 = EPS
                clamped_positions += 1

            contrib = 1.0 / p0
            if reward > 0.0:
                d_sum[tok_id] += contrib
            else:
                c_sum[tok_id] += contrib
            used_positions += 1

    return used_positions, clamped_positions


def _worker_score_cd(
    *,
    worker_index: int,
    shard_path: str,
    device: str,
    model_name: str,
    trust_remote_code: bool,
    batch_size: int,
    sampled_positions: int,
    seed: int,
    dtype_name: str,
    model_backend: str,
    expected_rows: int,
    progress_log_every: int,
    result_queue,
) -> None:
    try:
        torch_dtype = _torch_dtype_from_name(dtype_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        pad_token_id = int(tokenizer.pad_token_id)
        model = load_causal_lm(
            model_name,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            device_map=device,
            backend=model_backend,
            tokenizer=tokenizer,
        )
        model.eval()

        runtime_vocab_size = infer_vocab_size_from_model(model)
        c_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        d_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        rows_processed = 0
        rows_skipped_empty = 0
        used_positions = 0
        clamped_positions = 0
        started = time.time()
        next_progress_log = int(progress_log_every) if progress_log_every > 0 else 0

        pending: list[CdWorkItem] = []
        with open(shard_path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    wrapped = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid shard JSON at line {line_no} ({shard_path})') from exc
                row_index = int(wrapped[ROW_INDEX_KEY])
                payload = wrapped[ROW_PAYLOAD_KEY]
                if not isinstance(payload, dict):
                    raise ValueError(f'Expected object payload at row_index={row_index}')

                item = _build_cd_work_item(
                    payload,
                    seed=seed,
                    s=sampled_positions,
                    row_index=row_index,
                    vocab_size=runtime_vocab_size,
                )
                rows_processed += 1
                if next_progress_log > 0 and rows_processed >= next_progress_log:
                    elapsed = max(time.time() - started, 1e-9)
                    pct = (100.0 * rows_processed / expected_rows) if expected_rows > 0 else float('nan')
                    log.info(
                        '[cd worker %d] progress: rows=%d/%d (%.1f%%), used_positions=%d, elapsed=%.1fs',
                        worker_index,
                        rows_processed,
                        expected_rows,
                        pct,
                        used_positions,
                        elapsed,
                    )
                    next_progress_log += int(progress_log_every)
                if item is None:
                    rows_skipped_empty += 1
                    continue
                pending.append(item)
                if len(pending) >= batch_size:
                    u, c = _score_batch_cd(
                        items=pending,
                        tokenizer=tokenizer,
                        model=model,
                        pad_token_id=pad_token_id,
                        device=device,
                        c_sum=c_sum,
                        d_sum=d_sum,
                    )
                    used_positions += u
                    clamped_positions += c
                    pending.clear()

        if pending:
            u, c = _score_batch_cd(
                items=pending,
                tokenizer=tokenizer,
                model=model,
                pad_token_id=pad_token_id,
                device=device,
                c_sum=c_sum,
                d_sum=d_sum,
            )
            used_positions += u
            clamped_positions += c

        elapsed_total = max(time.time() - started, 1e-9)
        log.info(
            '[cd worker %d] done: rows=%d/%d, used_positions=%d, clamped=%d, elapsed=%.1fs',
            worker_index,
            rows_processed,
            expected_rows,
            used_positions,
            clamped_positions,
            elapsed_total,
        )

        result_queue.put(
            {
                'status': 'ok',
                'worker_index': int(worker_index),
                'c_sum': c_sum,
                'd_sum': d_sum,
                'rows_processed': int(rows_processed),
                'rows_skipped_empty': int(rows_skipped_empty),
                'used_positions': int(used_positions),
                'clamped_positions': int(clamped_positions),
                'vocab_size': int(runtime_vocab_size),
            }
        )
    except Exception as exc:  # pragma: no cover
        result_queue.put(
            {
                'status': 'error',
                'worker_index': int(worker_index),
                'error': repr(exc),
            }
        )


def _run_score_cd(
    *,
    shard_paths: list[Path],
    resolved: dict[str, Any],
    devices: list[str],
    per_worker_rows: list[int],
) -> dict[str, Any]:
    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    procs: list[mp.Process] = []
    for i, device in enumerate(devices):
        p = ctx.Process(
            target=_worker_score_cd,
            kwargs={
                'worker_index': i,
                'shard_path': str(shard_paths[i]),
                'device': device,
                'model_name': resolved['model_name'],
                'trust_remote_code': bool(resolved['trust_remote_code']),
                'batch_size': int(resolved['batch_size']),
                'sampled_positions': int(resolved['num_sampled_positions']),
                'seed': int(resolved['seed']),
                'dtype_name': str(resolved['dtype_name']),
                'model_backend': str(resolved['model_backend']),
                'expected_rows': int(per_worker_rows[i]),
                'progress_log_every': int(resolved['progress_log_every']),
                'result_queue': result_queue,
            },
        )
        p.start()
        procs.append(p)

    c_sum: np.ndarray | None = None
    d_sum: np.ndarray | None = None
    runtime_vocab_size: int | None = None
    rows_processed = 0
    rows_skipped_empty = 0
    used_positions = 0
    clamped_positions = 0
    for i in range(len(procs)):
        msg = result_queue.get()
        if msg.get('status') != 'ok':
            raise RuntimeError(f'C/D worker failed: {msg}')
        worker_vocab_size = int(msg.get("vocab_size", 0))
        if worker_vocab_size <= 0:
            raise RuntimeError(f"C/D worker returned invalid vocab_size: {msg}")
        if runtime_vocab_size is None:
            runtime_vocab_size = worker_vocab_size
            c_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
            d_sum = np.zeros(runtime_vocab_size, dtype=np.float64)
        elif worker_vocab_size != runtime_vocab_size:
            raise RuntimeError(
                f"Inconsistent C/D worker vocab sizes: expected {runtime_vocab_size}, got {worker_vocab_size}"
            )
        if c_sum is None or d_sum is None:
            raise RuntimeError("Internal error: C/D accumulators not initialized.")
        c_sum += msg['c_sum']
        d_sum += msg['d_sum']
        rows_processed += int(msg['rows_processed'])
        rows_skipped_empty += int(msg['rows_skipped_empty'])
        used_positions += int(msg['used_positions'])
        clamped_positions += int(msg['clamped_positions'])
        log.info(
            'C/D aggregation: completed_workers=%d/%d rows=%d used_positions=%d clamped=%d',
            int(i + 1),
            int(len(procs)),
            rows_processed,
            used_positions,
            clamped_positions,
        )

    for p in procs:
        p.join(timeout=5.0)
        if p.is_alive():
            p.terminate()

    return {
        'c_sum': c_sum if c_sum is not None else np.zeros((0,), dtype=np.float64),
        'd_sum': d_sum if d_sum is not None else np.zeros((0,), dtype=np.float64),
        'rows_processed': int(rows_processed),
        'rows_skipped_empty': int(rows_skipped_empty),
        'used_positions': int(used_positions),
        'clamped_positions': int(clamped_positions),
        'vocab_size': int(runtime_vocab_size or 0),
    }


def main() -> None:
    started = time.time()
    args = _parse_args()
    try:
        cfg = load_config()
    except FileNotFoundError:
        cfg = {}
    if cfg:
        validate_runtime_config(cfg)

    resolved = _resolve_run_args(args, cfg)
    input_jsonl = Path(resolved['input_jsonl'])
    split_yaml_path = str(resolved['split_yaml_path'])
    output_pt = Path(resolved['output_pt'])
    metadata_path = _output_metadata_path(output_pt)
    if not input_jsonl.is_file():
        raise FileNotFoundError(f'Input JSONL file not found: {input_jsonl}')

    devices = list(resolved['devices'])
    if len(devices) > 1 and not all(d.startswith('cuda:') for d in devices):
        raise ValueError(f'Multi-device mode requires CUDA devices, got: {devices}')

    output_pt.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    valid_problem_keys = _load_valid_problem_keys(split_yaml_path)
    log.info(
        'Mandatory valid exclusion active: split_yaml=%s valid_problem_keys=%d',
        split_yaml_path,
        len(valid_problem_keys),
    )

    with tempfile.TemporaryDirectory(prefix='cd_shards_') as td:
        shard_dir = Path(td)
        shard_paths = [shard_dir / f'worker_{i}.jsonl' for i in range(len(devices))]
        shard_meta = _shard_dataset(
            input_jsonl=input_jsonl,
            shard_paths=shard_paths,
            max_rows=int(resolved['max_rows']),
            valid_problem_keys=valid_problem_keys,
        )
        rows_seen = int(shard_meta['rows_seen'])
        if rows_seen <= 0:
            raise ValueError('No rows remained after mandatory valid-split exclusion.')

        per_worker_rows = [int(x) for x in shard_meta['per_worker_rows']]
        scored = _run_score_cd(
            shard_paths=shard_paths,
            resolved=resolved,
            devices=devices,
            per_worker_rows=per_worker_rows,
        )

    sum_sampled_positions = int(scored['used_positions'])
    if sum_sampled_positions <= 0:
        raise ValueError('No sampled positions were processed (sum_n |S_n| = 0).')

    c = scored['c_sum'].astype(np.float32)
    d = scored['d_sum'].astype(np.float32)
    cd = np.stack([c, d], axis=1)
    runtime_vocab_size = int(scored.get("vocab_size", 0))
    if runtime_vocab_size <= 0:
        raise RuntimeError(f"Invalid runtime vocab size from C/D workers: {runtime_vocab_size}")
    if cd.shape != (runtime_vocab_size, 2):
        raise RuntimeError(f'C/D shape mismatch: expected ({runtime_vocab_size}, 2), got {cd.shape}')
    if not np.isfinite(cd).all():
        raise RuntimeError('C/D tensor contains non-finite values.')

    output_tensor = torch.from_numpy(cd)
    torch.save(output_tensor, output_pt)

    metadata = {
        'designation': EXPECTED_DESIGNATION,
        'input_jsonl_path': str(input_jsonl),
        'split_yaml_path': split_yaml_path,
        'output_pt_path': str(output_pt),
        'model_name_or_path': str(resolved['model_name']),
        'trust_remote_code': bool(resolved['trust_remote_code']),
        'devices': list(devices),
        'dtype': str(resolved['dtype_name']),
        'seed': int(resolved['seed']),
        'num_sampled_positions_per_trajectory': int(resolved['num_sampled_positions']),
        'max_rows': int(resolved['max_rows']),
        'batch_size_per_worker': int(resolved['batch_size']),
        'progress_log_every_rows': int(resolved['progress_log_every']),
        'vocab_size': int(runtime_vocab_size),
        'rows_seen': int(rows_seen),
        'rows_seen_before_filter': int(shard_meta['rows_seen_before_filter']),
        'rows_seen_after_filter': int(shard_meta['rows_seen_after_filter']),
        'rows_filtered_by_valid_split': int(shard_meta['rows_filtered_by_valid_split']),
        'valid_problem_keys_count': int(len(valid_problem_keys)),
        'sum_sampled_positions': int(sum_sampled_positions),
        'c_min': float(np.min(cd[:, 0])),
        'c_max': float(np.max(cd[:, 0])),
        'c_mean': float(np.mean(cd[:, 0])),
        'd_min': float(np.min(cd[:, 1])),
        'd_max': float(np.max(cd[:, 1])),
        'd_mean': float(np.mean(cd[:, 1])),
        'clamped_probabilities': int(scored['clamped_positions']),
        'runtime_sec': float(time.time() - started),
    }
    with metadata_path.open('w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)

    log.info('Saved C/D tensor to %s', output_pt)
    log.info('Saved metadata to %s', metadata_path)
    log.info('Sigma_n |S_n| = %d', sum_sampled_positions)

    print(f'output: {output_pt}')
    print(f'metadata: {metadata_path}')
    print(f'sum_sampled_positions: {sum_sampled_positions}')


if __name__ == '__main__':
    main()
