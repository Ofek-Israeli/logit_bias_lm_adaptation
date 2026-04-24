"""Multi-GPU worker pool for learn-deltas continuation estimation and validation."""

from __future__ import annotations

import logging
import os
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as mp
from multiprocessing.connection import wait
from transformers import AutoTokenizer, GenerationConfig

sys.path.insert(0, os.path.dirname(__file__))

from model_load_utils import load_causal_lm

log = logging.getLogger(__name__)


def _ordered_results_from_indexed(results_by_index: dict[int, dict[str, Any]], total: int) -> list[dict[str, Any]]:
    """Return results in original input-item index order."""
    missing = [i for i in range(total) if i not in results_by_index]
    if missing:
        raise RuntimeError(f"Missing indexed worker results for item indices: {missing[:10]}")
    return [results_by_index[i] for i in range(total)]


def _worker_fn(
    device: str,
    model_name: str,
    trust_remote_code: bool,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Worker loop: load model on *device*, then process tasks until shutdown."""
    from hendrycks_stop import build_hendrycks_generate_kwargs
    from minerva_prompt import build_prompt, get_stop_strings_for_prompt
    from reward import compute_reward
    from val_evaluator import evaluate_validation
    from z_pipeline import reward_to_z

    log_w = logging.getLogger(f"learn.worker.{device}")
    log_w.info(f"Loading model on {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = load_causal_lm(
        model_name,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()
    vocab_size = tokenizer.vocab_size
    log_w.info(f"Model ready on {device}")

    def _is_cuda_oom(exc: BaseException) -> bool:
        return isinstance(exc, torch.OutOfMemoryError) or ("CUDA out of memory" in str(exc))

    def _generate_with_adaptive_batch(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        gen_config: GenerationConfig,
        stop_strings: list[str],
        problem: dict | None,
    ) -> torch.Tensor:
        """Run generation and recursively split batch on CUDA OOM."""
        local_cfg = GenerationConfig(**gen_config.to_dict())
        try:
            with torch.no_grad():
                kwargs = {
                    "generation_config": local_cfg,
                    "pad_token_id": tokenizer.pad_token_id,
                }
                kwargs.update(
                    build_hendrycks_generate_kwargs(
                        tokenizer=tokenizer,
                        problem=problem,
                        input_ids=input_ids,
                        stop_strings=stop_strings,
                    )
                )
                if attention_mask is not None:
                    kwargs["attention_mask"] = attention_mask
                return model.generate(input_ids, **kwargs)
        except Exception as e:
            if not _is_cuda_oom(e):
                raise
            batch_size = int(input_ids.shape[0])
            if batch_size <= 1:
                raise RuntimeError(
                    "CUDA OOM even with micro-batch size 1. Keeping CONFIG_DELTA_MAX_LENGTH fixed; "
                    "terminate and reduce config/model memory footprint."
                ) from e
            torch.cuda.empty_cache()
            mid = batch_size // 2
            log_w.warning(
                "CUDA OOM on %s with generation batch size=%d; retrying with halves (%d + %d).",
                device,
                batch_size,
                mid,
                batch_size - mid,
            )
            left = _generate_with_adaptive_batch(
                input_ids[:mid],
                None if attention_mask is None else attention_mask[:mid],
                gen_config,
                stop_strings,
                problem,
            )
            right = _generate_with_adaptive_batch(
                input_ids[mid:],
                None if attention_mask is None else attention_mask[mid:],
                gen_config,
                stop_strings,
                problem,
            )
            # Left/right recursive calls can produce different output lengths;
            # pad to merge safely.
            max_len = max(int(left.shape[1]), int(right.shape[1]))
            if int(left.shape[1]) < max_len:
                pad = torch.full(
                    (left.shape[0], max_len - int(left.shape[1])),
                    tokenizer.pad_token_id,
                    device=left.device,
                    dtype=left.dtype,
                )
                left = torch.cat([left, pad], dim=1)
            if int(right.shape[1]) < max_len:
                pad = torch.full(
                    (right.shape[0], max_len - int(right.shape[1])),
                    tokenizer.pad_token_id,
                    device=right.device,
                    dtype=right.dtype,
                )
                right = torch.cat([right, pad], dim=1)
            return torch.cat([left, right], dim=0)

    def _estimate_one_item(
        *,
        item: dict[str, Any],
        num_sampled_pos: int,
        num_candidate_tok: int,
        num_continuations: int,
        cont_batch_size: int,
        max_length: int,
        continuation_temp: float,
        reward_mode: str,
        lambda_c: float,
        lambda_l: float,
        tau: float,
        q_enable: bool,
        logz_enable: bool,
        logz_estimator_mode: str,
    ) -> dict[str, Any]:
        """Compute one estimate result item with unchanged math semantics."""
        token_weight = (vocab_size / num_candidate_tok) if (0 < num_candidate_tok < vocab_size) else 1.0
        estimator_stats: dict[str, int] = {}
        step = int(item["step"])
        prob = item["problem"]
        rng = random.Random(int(item["rng_seed"]))

        gen_config_traj = GenerationConfig(
            max_new_tokens=max_length,
            do_sample=False,
            temperature=1.0,
        )
        gen_config_cont = GenerationConfig(
            max_new_tokens=max_length,
            do_sample=True,
            temperature=continuation_temp,
        )

        prompt_text = build_prompt(prob["problem"], prob)
        stop_strings = get_stop_strings_for_prompt(prompt_text, prob)
        prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

        traj_outputs = _generate_with_adaptive_batch(
            prompt_ids,
            attention_mask=None,
            gen_config=gen_config_traj,
            stop_strings=stop_strings,
            problem=prob,
        )
        gen_ids = traj_outputs[0, prompt_ids.shape[1] :]
        gen_ids = gen_ids[gen_ids != tokenizer.pad_token_id]
        traj_len = int(gen_ids.shape[0])

        if traj_len < 1:
            return {
                "step": step,
                "traj_len": 0,
                "positions_sampled": 0,
                "reward_evals": 0,
                "visited_token_ids": np.array([], dtype=np.int64),
                "q_token_ids": np.array([], dtype=np.int64),
                "q_values": np.array([], dtype=np.float64),
                "logz_token_ids": np.array([], dtype=np.int64),
                "logz_values": np.array([], dtype=np.float64),
                "logz_estimator_stats": dict(estimator_stats),
            }

        if 0 < num_sampled_pos < traj_len:
            positions = sorted(rng.sample(range(traj_len), num_sampled_pos))
            weight = traj_len / len(positions)
        else:
            positions = list(range(traj_len))
            weight = 1.0

        all_input_rows: list[torch.Tensor] = []
        row_meta: list[int] = []
        visited_set: set[int] = set()

        for pos in positions:
            context_ids = torch.cat([prompt_ids[0], gen_ids[:pos]])
            if 0 < num_candidate_tok < vocab_size:
                sampled_tokens = sorted(rng.sample(range(vocab_size), num_candidate_tok))
            else:
                sampled_tokens = list(range(vocab_size))
            visited_set.update(sampled_tokens)
            for tok_id in sampled_tokens:
                all_input_rows.append(
                    torch.cat([context_ids, torch.tensor([tok_id], device=device)])
                )
                row_meta.append(tok_id)

        if not all_input_rows:
            return {
                "step": step,
                "traj_len": traj_len,
                "positions_sampled": len(positions),
                "reward_evals": 0,
                "visited_token_ids": np.fromiter(visited_set, dtype=np.int64),
                "q_token_ids": np.array([], dtype=np.int64),
                "q_values": np.array([], dtype=np.float64),
                "logz_token_ids": np.array([], dtype=np.int64),
                "logz_values": np.array([], dtype=np.float64),
                "logz_estimator_stats": dict(estimator_stats),
            }

        max_row_len = max(r.shape[0] for r in all_input_rows)
        padded_rows: list[torch.Tensor] = []
        mask_rows: list[torch.Tensor] = []
        pad_id = tokenizer.pad_token_id
        for row in all_input_rows:
            pad_len = max_row_len - row.shape[0]
            if pad_len > 0:
                padded_rows.append(
                    torch.cat([torch.full((pad_len,), pad_id, device=device, dtype=row.dtype), row])
                )
                mask_rows.append(
                    torch.cat(
                        [
                            torch.zeros(pad_len, device=device, dtype=torch.long),
                            torch.ones(row.shape[0], device=device, dtype=torch.long),
                        ]
                    )
                )
            else:
                padded_rows.append(row)
                mask_rows.append(torch.ones(row.shape[0], device=device, dtype=torch.long))

        total_rows = len(padded_rows)
        reward_buf = np.zeros((total_rows, num_continuations), dtype=np.float64)

        for chunk_start in range(0, total_rows, cont_batch_size):
            chunk_end = min(chunk_start + cont_batch_size, total_rows)
            input_ids = torch.stack(padded_rows[chunk_start:chunk_end])
            attention_mask = torch.stack(mask_rows[chunk_start:chunk_end])
            batch_size_a = input_ids.shape[0]

            for m in range(num_continuations):
                continuations = _generate_with_adaptive_batch(
                    input_ids,
                    attention_mask=attention_mask,
                    gen_config=gen_config_cont,
                    stop_strings=stop_strings,
                    problem=prob,
                )
                for j in range(batch_size_a):
                    abs_j = chunk_start + j
                    gen_part = continuations[j, input_ids.shape[1] :]
                    gen_text = tokenizer.decode(gen_part, skip_special_tokens=True)
                    num_tokens = int(gen_part.shape[0])
                    reward_buf[abs_j, m] = compute_reward(
                        gen_text,
                        prob["solution"],
                        reward_mode,
                        max_length,
                        num_tokens,
                        lambda_c,
                        lambda_l,
                        problem=prob,
                    )

        q_updates: dict[int, float] = {}
        z_sum_updates: dict[int, float] = {}
        z_count_updates: dict[int, float] = {}
        for j, tok in enumerate(row_meta):
            if q_enable:
                # Horvitz-Thompson correction for token subsampling.
                q_updates[tok] = q_updates.get(tok, 0.0) + (weight * token_weight * float(np.mean(reward_buf[j])))
            if logz_enable:
                z_vals = reward_to_z(reward_buf[j], tau=tau)
                # Horvitz-Thompson correction for token subsampling.
                z_sum_updates[tok] = z_sum_updates.get(tok, 0.0) + (
                    weight * token_weight * float(np.mean(z_vals))
                )
                z_count_updates[tok] = z_count_updates.get(tok, 0.0) + (weight * token_weight)

        q_token_ids = np.fromiter(q_updates.keys(), dtype=np.int64) if q_updates else np.array([], dtype=np.int64)
        q_values = np.array([q_updates[int(t)] for t in q_token_ids], dtype=np.float64) if q_updates else np.array([], dtype=np.float64)
        z_token_ids = np.fromiter(z_sum_updates.keys(), dtype=np.int64) if z_sum_updates else np.array([], dtype=np.int64)
        z_sum_values = (
            np.array([z_sum_updates[int(t)] for t in z_token_ids], dtype=np.float64)
            if z_sum_updates
            else np.array([], dtype=np.float64)
        )
        z_count_values = (
            np.array([z_count_updates[int(t)] for t in z_token_ids], dtype=np.float64)
            if z_count_updates
            else np.array([], dtype=np.float64)
        )

        return {
            "step": step,
            "traj_len": traj_len,
            "positions_sampled": len(positions),
            "reward_evals": int(total_rows * num_continuations),
            "visited_token_ids": np.fromiter(visited_set, dtype=np.int64),
            "q_token_ids": q_token_ids,
            "q_values": q_values,
            "z_token_ids": z_token_ids,
            "z_sum_values": z_sum_values,
            "z_count_values": z_count_values,
            "logz_estimator_stats": dict(estimator_stats),
        }

    while True:
        task = task_queue.get()
        if task is None:
            break
        try:
            if task["type"] == "estimate":
                num_sampled_pos = int(task["num_sampled_pos"])
                num_candidate_tok = int(task["num_candidate_tok"])
                num_continuations = int(task["num_continuations"])
                cont_batch_size = int(task["cont_batch_size"])
                max_length = int(task["max_length"])
                continuation_temp = float(task["continuation_temp"])
                reward_mode = str(task["reward_mode"])
                lambda_c = float(task["lambda_c"])
                lambda_l = float(task["lambda_l"])
                tau = float(task["tau"])
                q_enable = bool(task["q_enable"])
                logz_enable = bool(task["logz_enable"])
                logz_estimator_mode = str(task.get("logz_estimator_mode", "original"))
                results: list[dict[str, Any]] = []
                for item in task["items"]:
                    results.append(
                        _estimate_one_item(
                            item=item,
                            num_sampled_pos=num_sampled_pos,
                            num_candidate_tok=num_candidate_tok,
                            num_continuations=num_continuations,
                            cont_batch_size=cont_batch_size,
                            max_length=max_length,
                            continuation_temp=continuation_temp,
                            reward_mode=reward_mode,
                            lambda_c=lambda_c,
                            lambda_l=lambda_l,
                            tau=tau,
                            q_enable=q_enable,
                            logz_enable=logz_enable,
                            logz_estimator_mode=logz_estimator_mode,
                        )
                    )

                result_queue.put({"status": "ok", "results": results})
            elif task["type"] == "estimate_item":
                item_index = int(task["item_index"])
                result = _estimate_one_item(
                    item=task["item"],
                    num_sampled_pos=int(task["num_sampled_pos"]),
                    num_candidate_tok=int(task["num_candidate_tok"]),
                    num_continuations=int(task["num_continuations"]),
                    cont_batch_size=int(task["cont_batch_size"]),
                    max_length=int(task["max_length"]),
                    continuation_temp=float(task["continuation_temp"]),
                    reward_mode=str(task["reward_mode"]),
                    lambda_c=float(task["lambda_c"]),
                    lambda_l=float(task["lambda_l"]),
                    tau=float(task["tau"]),
                    q_enable=bool(task["q_enable"]),
                    logz_enable=bool(task["logz_enable"]),
                    logz_estimator_mode=str(task.get("logz_estimator_mode", "original")),
                )
                result_queue.put({"status": "ok", "item_index": item_index, "result": result})

            elif task["type"] == "evaluate":
                bias = task["bias"].to(device)
                metrics = evaluate_validation(
                    model,
                    tokenizer,
                    bias,
                    task["problems"],
                    max_gen_tokens=task["max_gen_tokens"],
                    reward_mode=task["reward_mode"],
                    max_length=task["max_length"],
                    lambda_correctness=task["lambda_correctness"],
                    lambda_length=task["lambda_length"],
                    batch_size=task.get("batch_size", 8),
                    collect_predictions=task.get("collect_predictions", False),
                )
                result_queue.put({"status": "ok", "metrics": metrics})

        except Exception as e:
            log_w.error(f"Worker error on {device}: {e}", exc_info=True)
            result_queue.put({"status": "error", "error": str(e)})


class LearnDeltaWorkerPool:
    """Pool of persistent workers for learn-deltas rollout estimation."""

    def __init__(self, devices: list[str], model_name: str, trust_remote_code: bool = True):
        self.devices = devices
        self.num_workers = len(devices)
        self.task_queues: list[mp.Queue] = []
        self.result_queues: list[mp.Queue] = []
        self.processes: list[mp.Process] = []

        mp.set_start_method("spawn", force=True)

        log.info(f"Starting {self.num_workers} learn-delta workers on {devices}")
        for device in devices:
            tq: mp.Queue = mp.Queue()
            rq: mp.Queue = mp.Queue()
            p = mp.Process(
                target=_worker_fn,
                args=(device, model_name, trust_remote_code, tq, rq),
                daemon=True,
            )
            p.start()
            self.task_queues.append(tq)
            self.result_queues.append(rq)
            self.processes.append(p)
        log.info("All learn-delta workers started")

    def estimate_deltas_distributed(
        self,
        items: list[dict[str, Any]],
        *,
        num_sampled_pos: int,
        num_candidate_tok: int,
        num_continuations: int,
        cont_batch_size: int,
        max_length: int,
        continuation_temp: float,
        reward_mode: str,
        lambda_c: float,
        lambda_l: float,
        tau: float,
        q_enable: bool,
        logz_enable: bool,
        logz_estimator_mode: str,
        max_in_flight_per_worker: int = 2,
    ) -> list[dict[str, Any]]:
        """Estimate sparse per-token updates with dynamic indexed scheduling."""
        if not items:
            return []
        max_in_flight_per_worker = max(1, int(max_in_flight_per_worker))
        per_worker_limit = [max_in_flight_per_worker] * self.num_workers
        in_flight = [0] * self.num_workers
        pending_idx = 0
        done = 0
        total = len(items)
        results_by_index: dict[int, dict[str, Any]] = {}
        next_worker_cursor = 0
        reader_to_worker = {rq._reader: i for i, rq in enumerate(self.result_queues)}

        base_task = {
            "type": "estimate_item",
            "num_sampled_pos": num_sampled_pos,
            "num_candidate_tok": num_candidate_tok,
            "num_continuations": num_continuations,
            "cont_batch_size": cont_batch_size,
            "max_length": max_length,
            "continuation_temp": continuation_temp,
            "reward_mode": reward_mode,
            "lambda_c": lambda_c,
            "lambda_l": lambda_l,
            "tau": tau,
            "q_enable": q_enable,
            "logz_enable": logz_enable,
            "logz_estimator_mode": logz_estimator_mode,
        }
        log.info(
            "Estimate dispatch: %d items across %d workers (max_in_flight_per_worker=%d).",
            total,
            self.num_workers,
            max_in_flight_per_worker,
        )
        last_progress_log = time.time()

        def _dispatch_available() -> None:
            nonlocal pending_idx, next_worker_cursor
            if pending_idx >= total:
                return
            start = next_worker_cursor
            for _ in range(self.num_workers):
                w = next_worker_cursor
                next_worker_cursor = (next_worker_cursor + 1) % self.num_workers
                if in_flight[w] < per_worker_limit[w] and pending_idx < total:
                    task = dict(base_task)
                    task["item_index"] = pending_idx
                    task["item"] = items[pending_idx]
                    self.task_queues[w].put(task)
                    in_flight[w] += 1
                    pending_idx += 1
                    break
            if next_worker_cursor == start:
                return

        # Prime pipeline up to bounded depth.
        max_total_in_flight = max_in_flight_per_worker * self.num_workers
        while pending_idx < total and sum(in_flight) < max_total_in_flight:
            before = pending_idx
            _dispatch_available()
            if pending_idx == before:
                break

        while done < total:
            active_readers = [self.result_queues[i]._reader for i in range(self.num_workers) if in_flight[i] > 0]
            if not active_readers:
                raise RuntimeError("No active workers in-flight while results remain pending")
            ready = wait(active_readers)
            for reader in ready:
                worker_idx = reader_to_worker[reader]
                resp = self.result_queues[worker_idx].get()
                in_flight[worker_idx] -= 1
                if resp["status"] == "error":
                    raise RuntimeError(f"Worker {worker_idx} ({self.devices[worker_idx]}) failed: {resp['error']}")
                idx = int(resp["item_index"])
                results_by_index[idx] = resp["result"]
                done += 1
                now = time.time()
                if done == total or (now - last_progress_log) >= 30.0:
                    log.info(
                        "Estimate progress: %d/%d items complete (%.1f%%).",
                        done,
                        total,
                        (100.0 * done / total),
                    )
                    last_progress_log = now

            while pending_idx < total and sum(in_flight) < max_total_in_flight:
                before = pending_idx
                _dispatch_available()
                if pending_idx == before:
                    break

        return _ordered_results_from_indexed(results_by_index, total)

    def evaluate_validation_distributed(
        self,
        bias: torch.Tensor,
        val_problems: list[dict],
        max_gen_tokens: int,
        reward_mode: str = "correctness",
        max_length: int = 512,
        lambda_correctness: float = 1.0,
        lambda_length: float = 1.0,
        batch_size: int = 8,
        collect_predictions: bool = False,
    ) -> dict:
        """Distribute validation across workers and aggregate metrics."""
        bias_cpu = bias.detach().cpu()
        chunks = self._split(val_problems)
        total_chunks = sum(1 for c in chunks if c)
        total_assigned = sum(len(c) for c in chunks if c)
        log.info(
            "Validation dispatch: %d problems across %d workers.",
            total_assigned,
            total_chunks,
        )

        for i, chunk in enumerate(chunks):
            if chunk:
                self.task_queues[i].put(
                    {
                        "type": "evaluate",
                        "problems": chunk,
                        "bias": bias_cpu,
                        "max_gen_tokens": max_gen_tokens,
                        "reward_mode": reward_mode,
                        "max_length": max_length,
                        "lambda_correctness": lambda_correctness,
                        "lambda_length": lambda_length,
                        "batch_size": batch_size,
                        "collect_predictions": collect_predictions,
                    }
                )

        total_correct = 0
        total_reward = 0.0
        total_gen_length = 0.0
        total_problems = 0
        all_predictions: list[dict] = []
        pending = {i: len(chunk) for i, chunk in enumerate(chunks) if chunk}
        reader_to_worker = {self.result_queues[i]._reader: i for i in pending}
        completed_workers = 0
        last_progress_log = time.time()

        while pending:
            ready = wait(list(reader_to_worker.keys()), timeout=10.0)
            if not ready:
                now = time.time()
                if (now - last_progress_log) >= 30.0:
                    log.info(
                        "Validation progress: %d/%d workers complete, %d/%d problems aggregated.",
                        completed_workers,
                        total_chunks,
                        total_problems,
                        total_assigned,
                    )
                    last_progress_log = now
                continue

            for reader in ready:
                i = reader_to_worker.pop(reader)
                chunk_n = pending.pop(i)
                resp = self.result_queues[i].get()
                if resp["status"] == "error":
                    raise RuntimeError(f"Worker {i} ({self.devices[i]}) failed: {resp['error']}")
                metrics = resp["metrics"]
                n = metrics["val_total"]
                total_correct += metrics["val_num_correct"]
                total_reward += metrics["val_mean_reward"] * n
                total_gen_length += metrics["val_mean_gen_length"] * n
                total_problems += n
                completed_workers += 1
                log.info(
                    "Validation worker %d done: chunk=%d, aggregated=%d/%d problems.",
                    i,
                    chunk_n,
                    total_problems,
                    total_assigned,
                )
                if collect_predictions and "predictions" in metrics:
                    all_predictions.extend(metrics["predictions"])

        denom = max(total_problems, 1)
        result = {
            "val_correctness": total_correct / denom,
            "val_mean_reward": total_reward / denom,
            "val_mean_gen_length": total_gen_length / denom,
            "val_num_correct": total_correct,
            "val_total": total_problems,
        }
        if collect_predictions:
            result["predictions"] = all_predictions
        return result

    def shutdown(self) -> None:
        """Stop workers and release processes."""
        for tq in self.task_queues:
            tq.put(None)
        for p in self.processes:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        log.info("All learn-delta workers stopped")

    def _split(self, items: list[Any]) -> list[list[Any]]:
        chunks: list[list[Any]] = [[] for _ in range(self.num_workers)]
        for i, item in enumerate(items):
            chunks[i % self.num_workers].append(item)
        return chunks
