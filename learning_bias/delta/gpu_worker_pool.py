"""Multi-GPU worker pool for REINFORCE training and validation.

Spawns one persistent process per GPU, each with its own model copy.
The main process distributes problems and collects results.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import time
from typing import Any

import torch
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(__file__))
from reward import DEFAULT_MATH_SCORER

log = logging.getLogger(__name__)


def _worker_fn(
    device: str,
    model_name: str,
    trust_remote_code: bool,
    adapter_path: str,
    task_queue: mp.Queue,
    result_queue: mp.Queue,
) -> None:
    """Worker loop: load model on *device*, then process tasks until shutdown."""
    import torch.nn.functional as F

    from transformers import AutoTokenizer

    from model_load_utils import load_causal_lm
    from minerva_prompt import build_prompt, get_stop_strings_for_prompt
    from prompt_encoding import encode_prompt_ids
    from reinforce_common import BiasLogitsProcessor, sample_trajectories
    from val_evaluator import evaluate_validation

    log_w = logging.getLogger(f"worker.{device}")
    log_w.info(f"Loading model on {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = load_causal_lm(
        model_name,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch.float16,
        device_map=device,
        tokenizer=tokenizer,
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model.eval()
    vocab_size = tokenizer.vocab_size
    log_w.info(f"Model ready on {device}")

    while True:
        task = task_queue.get()
        if task is None:
            break

        try:
            if task["type"] == "sample":
                bias = task["bias"].to(device)
                results = []
                for problem in task["problems"]:
                    prompt_text = build_prompt(problem["problem"], problem)
                    stop_strings = get_stop_strings_for_prompt(prompt_text, problem)
                    prompt_ids = torch.tensor(
                        [encode_prompt_ids(tokenizer, prompt_text)], dtype=torch.long, device=device
                    )
                    trajs = sample_trajectories(
                        model, tokenizer, prompt_ids, bias,
                        task["num_trajectories"], task["max_gen_tokens"],
                        task["temperature"], task["top_p"], task["top_k"],
                        problem["solution"], task["reward_mode"],
                        task["max_length_for_reward"],
                        task["lambda_correctness"], task["lambda_length"],
                        stop_strings=stop_strings,
                        problem=problem,
                        math_scorer=task.get("math_scorer", DEFAULT_MATH_SCORER),
                    )
                    grad_contrib = torch.zeros(vocab_size, dtype=torch.float64)
                    traj_summaries = []
                    for traj in trajs:
                        traj_summaries.append({
                            "reward": traj.reward,
                            "correctness": traj.correctness,
                            "num_tokens": traj.num_tokens,
                            "mean_log_prob": traj.log_probs.mean().item(),
                        })
                        logits_stack = torch.stack(traj.full_logits)
                        p_all = F.softmax(logits_stack, dim=-1).double()
                        e_all = torch.zeros(traj.num_tokens, vocab_size, dtype=torch.float64)
                        e_all[torch.arange(traj.num_tokens), traj.token_ids[:traj.num_tokens].long()] = 1.0
                        grad_contrib += traj.reward * (e_all - p_all.cpu()).sum(dim=0)
                    results.append({
                        "problem": problem,
                        "grad_contrib": grad_contrib,
                        "traj_summaries": traj_summaries,
                        "num_trajs": len(trajs),
                    })
                result_queue.put({"status": "ok", "results": results})

            elif task["type"] == "evaluate":
                bias = task["bias"].to(device)
                local_batch_size = int(task.get("batch_size", 8))
                local_total = len(task.get("problems", []))
                local_batches = (local_total + max(local_batch_size, 1) - 1) // max(local_batch_size, 1)
                auto_every = max(1, local_batches // 10)
                requested_every = int(task.get("progress_log_every_batches", 0))
                # Cap requested cadence by local chunk scale to avoid long silent
                # windows when caller passes an interval derived from global size.
                local_progress_every = auto_every if requested_every <= 0 else max(1, min(requested_every, auto_every))
                metrics = evaluate_validation(
                    model, tokenizer, bias, task["problems"],
                    max_gen_tokens=task["max_gen_tokens"],
                    reward_mode=task["reward_mode"],
                    max_length=task["max_length"],
                    lambda_correctness=task["lambda_correctness"],
                    lambda_length=task["lambda_length"],
                    batch_size=local_batch_size,
                    collect_predictions=task.get("collect_predictions", False),
                    progress_label=task.get("progress_label", ""),
                    progress_log_every_batches=local_progress_every,
                    force_mc_explanation_then_answer=task.get(
                        "force_mc_explanation_then_answer", True
                    ),
                    apply_chat_template=task.get("apply_chat_template", False),
                    math_scorer=task.get("math_scorer", DEFAULT_MATH_SCORER),
                )
                result_queue.put(
                    {
                        "status": "ok",
                        "metrics": metrics,
                        "task_id": int(task.get("task_id", -1)),
                        "device": device,
                    }
                )

        except Exception as e:
            log_w.error(f"Worker error on {device}: {e}", exc_info=True)
            result_queue.put({"status": "error", "error": str(e)})


class GPUWorkerPool:
    """Pool of GPU workers for parallel trajectory sampling and validation."""

    def __init__(
        self,
        devices: list[str],
        model_name: str,
        trust_remote_code: bool = True,
        adapter_path: str = "",
    ):
        self.devices = devices
        self.num_workers = len(devices)
        self.task_queues: list[mp.Queue] = []
        self.result_queues: list[mp.Queue] = []
        self.processes: list[mp.Process] = []

        mp.set_start_method("spawn", force=True)

        log.info(f"Starting {self.num_workers} GPU workers on {devices}")
        for device in devices:
            tq: mp.Queue = mp.Queue()
            rq: mp.Queue = mp.Queue()
            p = mp.Process(
                target=_worker_fn,
                args=(device, model_name, trust_remote_code, adapter_path, tq, rq),
                daemon=True,
            )
            p.start()
            self.task_queues.append(tq)
            self.result_queues.append(rq)
            self.processes.append(p)

        log.info("All GPU workers started")

    def sample_trajectories_distributed(
        self,
        problems: list[dict],
        bias: torch.Tensor,
        num_trajectories: int,
        max_gen_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        reward_mode: str = "correctness",
        max_length_for_reward: int = 256,
        lambda_correctness: float = 1.0,
        lambda_length: float = 1.0,
    ) -> list[dict]:
        """Distribute problems across workers for trajectory sampling.

        Returns a list of per-problem dicts, each containing:
          - "problem": the problem dict
          - "grad_contrib": torch.Tensor [vocab_size] gradient contribution
          - "traj_summaries": list of per-trajectory scalar metrics
          - "num_trajs": number of trajectories sampled
        """
        bias_cpu = bias.detach().cpu()
        chunks = self._split(problems)

        for i, chunk in enumerate(chunks):
            if chunk:
                self.task_queues[i].put({
                    "type": "sample",
                    "problems": chunk,
                    "bias": bias_cpu,
                    "num_trajectories": num_trajectories,
                    "max_gen_tokens": max_gen_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "reward_mode": reward_mode,
                    "max_length_for_reward": max_length_for_reward,
                    "lambda_correctness": lambda_correctness,
                    "lambda_length": lambda_length,
                })

        all_results: list[dict] = []
        for i, chunk in enumerate(chunks):
            if chunk:
                resp = self.result_queues[i].get()
                if resp["status"] == "error":
                    raise RuntimeError(f"Worker {i} ({self.devices[i]}) failed: {resp['error']}")
                all_results.extend(resp["results"])

        return all_results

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
        progress_label: str = "",
        progress_log_every_batches: int = 0,
        force_mc_explanation_then_answer: bool = True,
        apply_chat_template: bool = False,
        math_scorer: str = DEFAULT_MATH_SCORER,
        worker_chunk_size: int = 0,
    ) -> dict:
        """Distribute validation across workers and aggregate metrics."""
        bias_cpu = bias.detach().cpu()
        label = progress_label or "validation"
        total_items = len(val_problems)
        if total_items == 0:
            result = {
                "val_correctness": 0.0,
                "val_mean_reward": 0.0,
                "val_mean_gen_length": 0.0,
                "val_num_correct": 0,
                "val_total": 0,
                "val_total_gen_tokens": 0,
                "elapsed_s": 0.0,
            }
            if collect_predictions:
                result["predictions"] = []
            return result
        if worker_chunk_size < 0:
            raise ValueError(f"worker_chunk_size must be >= 0, got {worker_chunk_size}")

        effective_chunk_size = (
            int(worker_chunk_size)
            if worker_chunk_size > 0
            else max(1, int(batch_size) * 2)
        )
        chunks = [
            val_problems[i : i + effective_chunk_size]
            for i in range(0, total_items, effective_chunk_size)
        ]
        total_chunks = len(chunks)
        active_workers = min(self.num_workers, total_chunks)
        t_start = time.perf_counter()
        log.info(
            "%s distributed start: workers=%d active_workers=%d total_problems=%d "
            "batch_size=%d chunk_size=%d total_chunks=%d",
            label,
            self.num_workers,
            active_workers,
            total_items,
            batch_size,
            effective_chunk_size,
            total_chunks,
        )
        next_chunk_idx = 0
        in_flight_by_worker = [-1 for _ in range(self.num_workers)]

        def _dispatch(worker_idx: int, chunk_idx: int) -> None:
            chunk = chunks[chunk_idx]
            worker_batches = (len(chunk) + max(batch_size, 1) - 1) // max(batch_size, 1)
            worker_auto_every = max(1, worker_batches // 10)
            worker_progress_every = (
                worker_auto_every
                if progress_log_every_batches <= 0
                else max(1, min(progress_log_every_batches, worker_auto_every))
            )
            self.task_queues[worker_idx].put(
                {
                    "type": "evaluate",
                    "task_id": chunk_idx,
                    "problems": chunk,
                    "bias": bias_cpu,
                    "max_gen_tokens": max_gen_tokens,
                    "reward_mode": reward_mode,
                    "max_length": max_length,
                    "lambda_correctness": lambda_correctness,
                    "lambda_length": lambda_length,
                    "batch_size": batch_size,
                    "collect_predictions": collect_predictions,
                    "progress_label": f"{label} worker={self.devices[worker_idx]} chunk={chunk_idx + 1}/{total_chunks}",
                    "progress_log_every_batches": worker_progress_every,
                    "force_mc_explanation_then_answer": force_mc_explanation_then_answer,
                    "apply_chat_template": apply_chat_template,
                    "math_scorer": math_scorer,
                }
            )
            in_flight_by_worker[worker_idx] = chunk_idx

        for worker_idx in range(active_workers):
            _dispatch(worker_idx, next_chunk_idx)
            next_chunk_idx += 1

        total_correct = 0
        total_reward = 0.0
        total_gen_length = 0
        total_problems = 0
        all_predictions: list[dict] = []
        completed_chunks = 0
        per_worker_stats = {
            dev: {"problems": 0, "tokens": 0.0, "elapsed_s": 0.0}
            for dev in self.devices
        }

        while completed_chunks < total_chunks:
            had_result = False
            for worker_idx in range(active_workers):
                inflight_chunk = in_flight_by_worker[worker_idx]
                if inflight_chunk < 0:
                    continue
                try:
                    resp = self.result_queues[worker_idx].get_nowait()
                except queue.Empty:
                    continue
                had_result = True
                in_flight_by_worker[worker_idx] = -1
                if resp["status"] == "error":
                    raise RuntimeError(
                        f"Worker {worker_idx} ({self.devices[worker_idx]}) failed: {resp['error']}"
                    )
                m = resp["metrics"]
                n = int(m["val_total"])
                tokens = float(m.get("val_total_gen_tokens", m["val_mean_gen_length"] * n))
                elapsed_s = float(m.get("elapsed_s", 0.0))
                total_correct += int(m["val_num_correct"])
                total_reward += float(m["val_mean_reward"]) * n
                total_gen_length += tokens
                total_problems += n
                if collect_predictions and "predictions" in m:
                    all_predictions.extend(m["predictions"])
                device = str(resp.get("device") or self.devices[worker_idx])
                stats = per_worker_stats.setdefault(device, {"problems": 0, "tokens": 0.0, "elapsed_s": 0.0})
                stats["problems"] += n
                stats["tokens"] += tokens
                stats["elapsed_s"] += elapsed_s
                completed_chunks += 1
                log.info(
                    "%s distributed progress: chunks=%d/%d gathered=%d/%d",
                    label,
                    completed_chunks,
                    total_chunks,
                    total_problems,
                    total_items,
                )
                if next_chunk_idx < total_chunks:
                    _dispatch(worker_idx, next_chunk_idx)
                    next_chunk_idx += 1
            if not had_result:
                time.sleep(0.01)

        elapsed_wall = max(time.perf_counter() - t_start, 1e-9)

        total = max(total_problems, 1)
        result = {
            "val_correctness": total_correct / total,
            "val_mean_reward": total_reward / total,
            "val_mean_gen_length": total_gen_length / total,
            "val_num_correct": total_correct,
            "val_total": total_problems,
            "val_total_gen_tokens": int(total_gen_length),
            "elapsed_s": elapsed_wall,
        }
        examples_per_sec = total_problems / elapsed_wall
        tokens_per_sec = total_gen_length / elapsed_wall
        for device, stats in per_worker_stats.items():
            worker_elapsed = max(float(stats["elapsed_s"]), 1e-9)
            log.info(
                "%s worker stats: device=%s problems=%d tokens=%.0f active_time=%.1fs ex/s=%.2f tok/s=%.1f",
                label,
                device,
                int(stats["problems"]),
                float(stats["tokens"]),
                float(stats["elapsed_s"]),
                float(stats["problems"]) / worker_elapsed,
                float(stats["tokens"]) / worker_elapsed,
            )
        log.info(
            "%s distributed done: workers=%d total_problems=%d elapsed=%.1fs ex/s=%.2f tok/s=%.1f",
            label,
            active_workers,
            total_problems,
            elapsed_wall,
            examples_per_sec,
            tokens_per_sec,
        )
        if collect_predictions:
            result["predictions"] = all_predictions
        return result

    def shutdown(self) -> None:
        """Send stop signals and join all workers."""
        for tq in self.task_queues:
            tq.put(None)
        for p in self.processes:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        log.info("All GPU workers stopped")

    def _split(self, items: list) -> list[list]:
        """Split items into N roughly equal chunks for N workers."""
        chunks: list[list] = [[] for _ in range(self.num_workers)]
        for i, item in enumerate(items):
            chunks[i % self.num_workers].append(item)
        return chunks
