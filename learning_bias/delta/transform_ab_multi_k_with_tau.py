#!/usr/bin/env python3
"""Select (c, k) from ab_multi_k checkpoint and transform with tau.

By default the output matches transform_A_B_with_tau.py:
  out(y) = ln(A(y) + exp(1/tau) * B(y)).

With --skip-ln, the same pre-log pipeline is applied but the final log is omitted:
  out(y) = A(y) + exp(1/tau) * B(y) (after unseen fill and non-positive clamp to tiny).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select (c,k) from ab_multi_k .pt and apply A/B tau transform."
    )
    parser.add_argument("--input-pt", required=True, help="Path to nested ab_multi_k .pt file.")
    parser.add_argument("--c", required=True, help="c value selector (e.g. 0.2).")
    parser.add_argument("--k", type=int, required=True, help="k selector (e.g. 256).")
    parser.add_argument("--tau", type=float, required=True, help="Tau (must be > 0).")
    parser.add_argument("--output-pt", required=True, help="Path to output transformed .pt file.")
    parser.add_argument(
        "--unseen-fill-mode",
        choices=["min_seen_positive", "tiny"],
        default="min_seen_positive",
        help=(
            "How to fill unseen tokens (A=0 and B=0) before log transform. "
            "'min_seen_positive' uses min positive z_avg among seen tokens; "
            "'tiny' uses torch.finfo(float64).tiny."
        ),
    )
    parser.add_argument(
        "--auto-add-missing-c",
        action="store_true",
        help="If requested c is missing, compute and append it into input checkpoint.",
    )
    parser.add_argument("--input-jsonl", default=None, help="Fallback input JSONL path for missing-c compute.")
    parser.add_argument("--split-yaml-path", default=None, help="Fallback split YAML path for missing-c compute.")
    parser.add_argument("--model-name", default=None, help="Fallback model name for missing-c compute.")
    parser.add_argument(
        "--num-sampled-positions",
        type=int,
        default=None,
        help="Fallback sampled positions per trajectory for missing-c compute.",
    )
    parser.add_argument("--devices", default=None, help='Fallback devices, e.g. "cuda:0,cuda:1".')
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Fallback batch size per worker for missing-c compute.",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Fallback dtype for missing-c compute.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Fallback seed for missing-c compute.")
    parser.add_argument("--max-rows", type=int, default=None, help="Fallback max rows for missing-c compute.")
    parser.add_argument(
        "--expected-size",
        type=int,
        default=0,
        help="Expected first dimension size (0 infers from selected tensor).",
    )
    parser.add_argument(
        "--skip-ln",
        action="store_true",
        help="Omit the final natural log; save z = A + exp(1/tau)*B (float32) after unseen fill and clamp.",
    )
    return parser.parse_args()


def _candidate_c_keys(c_raw: str) -> list[str]:
    text = str(c_raw).strip()
    if not text:
        return []
    keys: list[str] = [f"c_{text}"]
    try:
        c_float = float(text)
    except ValueError:
        return keys
    canonical = format(c_float, ".12g")
    candidate = f"c_{canonical}"
    if candidate not in keys:
        keys.append(candidate)
    return keys


def _canonical_c_key(c_raw: str) -> str:
    return f"c_{format(float(str(c_raw).strip()), '.12g')}"


def _load_nested_obj(path: Path) -> dict[str, Any]:
    obj: Any = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict at {path}, got {type(obj)}")
    return obj


def _resolve_ck_tensor_from_obj(obj: dict[str, Any], c_raw: str, k_value: int) -> tuple[torch.Tensor, str, str]:
    if k_value <= 0:
        raise ValueError(f"--k must be > 0, got {k_value}")
    k_key = f"k_{int(k_value)}"

    # Multi-c payload: c_* -> k_* -> tensor.
    c_keys = _candidate_c_keys(c_raw)
    c_payload: Any | None = None
    chosen_c_key: str | None = None
    for candidate in c_keys:
        payload = obj.get(candidate)
        if isinstance(payload, dict):
            c_payload = payload
            chosen_c_key = candidate
            break

    if c_payload is None:
        available_c = sorted(k for k, v in obj.items() if isinstance(v, dict))
        raise KeyError(
            f"Could not resolve c={c_raw!r}. Tried keys={c_keys}. Available c keys: {available_c[:20]}"
        )

    tensor = c_payload.get(k_key) if isinstance(c_payload, dict) else None
    if not isinstance(tensor, torch.Tensor):
        available_k = sorted(k for k, v in c_payload.items() if isinstance(v, torch.Tensor))
        raise KeyError(
            f"Missing key {k_key!r} under {chosen_c_key!r}. Available k keys: {available_k[:20]}"
        )
    return tensor, chosen_c_key, k_key


def _extract_k_list(obj: dict[str, Any]) -> list[int]:
    # Expect c_* -> k_* shape for multi-c payloads.
    c_keys = sorted(k for k, v in obj.items() if isinstance(v, dict) and k.startswith("c_"))
    if not c_keys:
        raise ValueError(
            "Input checkpoint does not look like multi-c payload (expected top-level c_* keys)."
        )
    first = obj[c_keys[0]]
    if not isinstance(first, dict):
        raise ValueError(f"Malformed payload under {c_keys[0]!r}; expected dict of k_* tensors.")
    k_vals: list[int] = []
    for key, value in first.items():
        if not key.startswith("k_") or not isinstance(value, torch.Tensor):
            continue
        try:
            k_vals.append(int(key.split("_", 1)[1]))
        except ValueError:
            continue
    if not k_vals:
        raise ValueError(f"No k_* tensor entries found under {c_keys[0]!r}.")
    return sorted(set(k_vals))


def _metadata_path_for_checkpoint(input_path: Path) -> Path:
    stem = input_path.with_suffix("")
    return stem.with_name(stem.name + ".metadata.json")


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected metadata dict in {path}, got {type(payload)}")
    return payload


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _validate_ck_tensor(tensor: torch.Tensor, expected_size: int, *, c_key: str, k_key: str) -> None:
    if tensor.ndim != 2 or int(tensor.shape[1]) != 2:
        raise ValueError(
            f"Invalid tensor shape for {c_key}/{k_key}: expected [vocab_size, 2], got {tuple(tensor.shape)}"
        )
    if expected_size > 0 and int(tensor.shape[0]) != expected_size:
        raise ValueError(
            f"Invalid tensor shape for {c_key}/{k_key}: expected ({expected_size}, 2), got {tuple(tensor.shape)}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Non-finite values found for {c_key}/{k_key}.")


def _run_missing_c_compute(
    *,
    input_path: Path,
    c_raw: str,
    metadata: dict[str, Any],
    args: argparse.Namespace,
    k_list: list[int],
) -> dict[str, Any]:
    input_jsonl = str(args.input_jsonl or metadata.get("input_jsonl_path") or "").strip()
    split_yaml_path = str(args.split_yaml_path or metadata.get("split_yaml_path") or "").strip()
    model_name = str(args.model_name or metadata.get("model_name_or_path") or "").strip()
    devices = str(args.devices or ",".join(metadata.get("devices", [])) or "").strip()
    dtype = str(args.dtype or metadata.get("dtype") or "").strip()
    num_sampled_positions = (
        args.num_sampled_positions
        if args.num_sampled_positions is not None
        else metadata.get("num_sampled_positions_per_trajectory")
    )
    seed = args.seed if args.seed is not None else metadata.get("seed")
    batch_size = args.batch_size if args.batch_size is not None else metadata.get("batch_size_per_worker")
    max_rows = args.max_rows if args.max_rows is not None else metadata.get("max_rows")
    trust_remote_code = metadata.get("trust_remote_code")

    missing: list[str] = []
    if not input_jsonl:
        missing.append("input_jsonl_path/--input-jsonl")
    if not split_yaml_path:
        missing.append("split_yaml_path/--split-yaml-path")
    if not model_name:
        missing.append("model_name_or_path/--model-name")
    if not devices:
        missing.append("devices/--devices")
    if not dtype:
        missing.append("dtype/--dtype")
    if num_sampled_positions is None:
        missing.append("num_sampled_positions_per_trajectory/--num-sampled-positions")
    if seed is None:
        missing.append("seed/--seed")
    if batch_size is None:
        missing.append("batch_size_per_worker/--batch-size")
    if max_rows is None:
        missing.append("max_rows/--max-rows")
    if missing:
        raise ValueError(
            "Cannot auto-add missing c because required compute settings are unavailable. "
            f"Missing: {', '.join(missing)}. "
            "Provide fallback args to transform_ab_multi_k_with_tau.py (or via make variables)."
        )

    if not Path(input_jsonl).is_file():
        raise FileNotFoundError(f"Resolved input_jsonl_path does not exist: {input_jsonl}")
    if not Path(split_yaml_path).is_file():
        raise FileNotFoundError(f"Resolved split_yaml_path does not exist: {split_yaml_path}")

    canonical_c = format(float(str(c_raw).strip()), ".12g")
    k_list_arg = ",".join(str(int(k)) for k in sorted(set(k_list)))

    with tempfile.NamedTemporaryFile(suffix=".pt", prefix="ab_missing_c_", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        cmd = [
            sys.executable,
            str((Path(__file__).resolve().parent / "compute_A_B_from_confirmatory_dataset.py")),
            "--input-jsonl",
            str(input_jsonl),
            "--split-yaml-path",
            str(split_yaml_path),
            "--k-list",
            k_list_arg,
            "--num-sampled-positions",
            str(int(num_sampled_positions)),
            "--c-list",
            canonical_c,
            "--output-pt",
            str(tmp_path),
            "--model-name",
            str(model_name),
            "--devices",
            str(devices),
            "--dtype",
            str(dtype),
            "--seed",
            str(int(seed)),
            "--batch-size",
            str(int(batch_size)),
            "--max-rows",
            str(int(max_rows)),
        ]
        if isinstance(trust_remote_code, bool):
            cmd.append("--trust-remote-code" if trust_remote_code else "--no-trust-remote-code")
        subprocess.run(cmd, check=True)
        out = _load_nested_obj(tmp_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
        tmp_meta = _metadata_path_for_checkpoint(tmp_path)
        if tmp_meta.exists():
            tmp_meta.unlink()
    return out


def _extract_new_c_payload(computed_obj: dict[str, Any], c_raw: str) -> tuple[str, dict[str, torch.Tensor]]:
    candidates = _candidate_c_keys(c_raw)
    canonical_key = _canonical_c_key(c_raw)
    if canonical_key not in candidates:
        candidates.append(canonical_key)

    # compute_A_B_from_confirmatory_dataset may output either {k_*: tensor} when single c
    # or {c_*: {k_*: tensor}} in multi-c mode.
    if any(k.startswith("k_") for k in computed_obj.keys()):
        per_k = computed_obj
        if not isinstance(per_k, dict):
            raise ValueError("Unexpected computed output format for missing-c append.")
        casted = {k: v for k, v in per_k.items() if k.startswith("k_") and isinstance(v, torch.Tensor)}
        if not casted:
            raise ValueError("Computed output missing k_* tensors.")
        return canonical_key, casted

    for key in candidates:
        payload = computed_obj.get(key)
        if isinstance(payload, dict):
            casted = {k: v for k, v in payload.items() if k.startswith("k_") and isinstance(v, torch.Tensor)}
            if casted:
                return key, casted
    available = sorted(k for k, v in computed_obj.items() if isinstance(v, dict))
    raise KeyError(
        f"Computed output did not contain requested c={c_raw!r}. Tried {candidates}. "
        f"Available c keys: {available[:20]}"
    )


def _append_missing_c_in_place(input_path: Path, c_raw: str, args: argparse.Namespace, expected_size: int) -> str:
    obj = _load_nested_obj(input_path)
    metadata_path = _metadata_path_for_checkpoint(input_path)
    metadata = _read_json_if_exists(metadata_path)
    k_list = _extract_k_list(obj)
    computed = _run_missing_c_compute(
        input_path=input_path,
        c_raw=c_raw,
        metadata=metadata,
        args=args,
        k_list=k_list,
    )
    c_key, new_per_k = _extract_new_c_payload(computed, c_raw)
    for k_key, tensor in new_per_k.items():
        _validate_ck_tensor(tensor, expected_size, c_key=c_key, k_key=k_key)

    if c_key in obj and isinstance(obj[c_key], dict):
        # Already present due to race/parallel run; keep existing.
        return c_key
    obj[c_key] = new_per_k

    tmp_path = input_path.with_suffix(input_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(input_path)

    if metadata:
        c_val = float(format(float(str(c_raw).strip()), ".12g"))
        existing = metadata.get("c_list")
        c_list: list[float] = []
        if isinstance(existing, list):
            for item in existing:
                try:
                    c_list.append(float(item))
                except (TypeError, ValueError):
                    continue
        if all(not math.isclose(c_val, x, rel_tol=0.0, abs_tol=1e-12) for x in c_list):
            c_list.append(c_val)
        metadata["c_list"] = sorted(c_list)
        _atomic_write_json(metadata_path, metadata)

    return c_key


def _transform_ab_tensor(
    tensor: torch.Tensor,
    tau: float,
    expected_size: int,
    unseen_fill_mode: str,
    *,
    apply_log: bool = True,
) -> tuple[torch.Tensor, int, int]:
    tensor = tensor.detach().to(torch.float64)
    if tensor.ndim != 2:
        raise ValueError(f"Expected rank-2 tensor [vocab,2], got shape {tuple(tensor.shape)}.")
    if int(tensor.shape[1]) != 2:
        raise ValueError(f"Expected tensor second dimension to be 2, got shape {tuple(tensor.shape)}.")
    if expected_size > 0 and int(tensor.shape[0]) != expected_size:
        raise ValueError(
            f"Input tensor shape mismatch: expected ({expected_size}, 2), got {tuple(tensor.shape)}."
        )

    scale = math.exp(1.0 / tau)
    transformed_input = tensor[:, 0] + (scale * tensor[:, 1])

    if unseen_fill_mode not in {"min_seen_positive", "tiny"}:
        raise ValueError(
            f"Unsupported --unseen-fill-mode={unseen_fill_mode!r}. "
            "Choose one of: min_seen_positive, tiny."
        )

    unseen_mask = (tensor[:, 0] == 0.0) & (tensor[:, 1] == 0.0)
    num_filled_unseen = int(unseen_mask.sum().item())
    if num_filled_unseen > 0:
        if unseen_fill_mode == "min_seen_positive":
            seen_positive_mask = (~unseen_mask) & (transformed_input > 0.0)
            if bool(seen_positive_mask.any()):
                min_seen = torch.min(transformed_input[seen_positive_mask])
                transformed_input = torch.where(unseen_mask, min_seen, transformed_input)
        else:
            tiny = torch.finfo(torch.float64).tiny
            transformed_input = torch.where(unseen_mask, torch.full_like(transformed_input, tiny), transformed_input)

    non_positive = transformed_input <= 0.0
    num_clamped = int(non_positive.sum().item())
    if num_clamped > 0:
        min_positive = torch.finfo(torch.float64).tiny
        transformed_input = torch.where(
            non_positive,
            torch.full_like(transformed_input, min_positive),
            transformed_input,
        )

    if apply_log:
        transformed = torch.log(transformed_input).to(torch.float32)
    else:
        transformed = transformed_input.to(torch.float32)
    if not bool(torch.isfinite(transformed).all()):
        raise ValueError("Transformed tensor contains non-finite values.")
    return transformed, num_filled_unseen, num_clamped


def main() -> None:
    args = _parse_args()
    input_path = Path(args.input_pt)
    output_path = Path(args.output_pt)
    tau = float(args.tau)
    k = int(args.k)
    expected_size = int(args.expected_size)
    unseen_fill_mode = str(args.unseen_fill_mode)

    if tau <= 0:
        raise ValueError(f"--tau must be > 0, got {tau}.")
    if k <= 0:
        raise ValueError(f"--k must be > 0, got {k}.")

    obj = _load_nested_obj(input_path)
    try:
        tensor, chosen_c_key, chosen_k_key = _resolve_ck_tensor_from_obj(obj, args.c, k)
    except KeyError as exc:
        # Missing c should be auto-resolved when requested.
        if args.auto_add_missing_c and "Could not resolve c=" in str(exc):
            added_c_key = _append_missing_c_in_place(
                input_path=input_path,
                c_raw=args.c,
                args=args,
                expected_size=expected_size,
            )
            obj = _load_nested_obj(input_path)
            tensor, chosen_c_key, chosen_k_key = _resolve_ck_tensor_from_obj(obj, args.c, k)
            print(f"auto_added_c_key: {added_c_key}")
        else:
            raise
    apply_log = not bool(args.skip_ln)
    transformed, num_filled_unseen, num_clamped = _transform_ab_tensor(
        tensor=tensor,
        tau=tau,
        expected_size=expected_size,
        unseen_fill_mode=unseen_fill_mode,
        apply_log=apply_log,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(transformed, output_path)

    print(f"input: {input_path}")
    print(f"resolved_c_key: {chosen_c_key}")
    print(f"resolved_k_key: {chosen_k_key}")
    print(f"output: {output_path}")
    print(f"tau: {tau}")
    print(f"selected_shape: {tuple(tensor.shape)}")
    print(f"output_shape: {tuple(transformed.shape)}")
    print(f"output_dtype: {transformed.dtype}")
    print(f"unseen_fill_mode: {unseen_fill_mode}")
    print(f"apply_log: {apply_log}")
    print(f"num_filled_unseen: {num_filled_unseen}")
    print(f"num_clamped_non_positive: {num_clamped}")
    print(f"output_min: {float(transformed.min().item()):.10f}")
    print(f"output_max: {float(transformed.max().item()):.10f}")


if __name__ == "__main__":
    main()
