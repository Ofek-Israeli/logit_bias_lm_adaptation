"""Verification utility for the vLLM delta logits processor.

Produces a machine-readable vllm_processor_verification.json artifact
that proves the processor is active and numerically correct.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

log = logging.getLogger(__name__)


def verify_processor(
    processor,
    vocab_size: int,
    checkpoint_path: str,
    model_name: str,
    output_path: str | Path,
    tolerance: float = 1e-4,
) -> dict:
    """Run a numerical sanity check on the delta processor.

    Creates a fake logits tensor, applies the processor, and verifies
    the difference equals the expected delta within tolerance.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import vllm
        vllm_version = vllm.__version__
    except ImportError:
        vllm_version = "not_installed"

    result = {
        "vllm_version": vllm_version,
        "checkpoint_path": str(checkpoint_path),
        "model_name": model_name,
        "vocab_size_checkpoint": processor.vocab_size,
        "vocab_size_runtime": vocab_size,
        "processor_class": type(processor).__name__,
        "processor_instantiated": True,
        "sanity_check_passed": False,
        "tolerance": tolerance,
    }

    if processor.vocab_size != vocab_size:
        result["error"] = (
            f"Vocab mismatch: processor={processor.vocab_size}, runtime={vocab_size}"
        )
        _write_and_fail(result, output_path)

    # Numerical check: apply processor to zeros, verify output equals delta
    fake_token_ids = [0, 1, 2]
    fake_logits = torch.zeros(vocab_size)

    processed = processor(fake_token_ids, fake_logits.clone())
    expected = processor.delta[:vocab_size]
    diff = (processed[:vocab_size] - expected).abs().max().item()

    result["max_numerical_diff"] = diff
    if diff <= tolerance:
        result["sanity_check_passed"] = True
    else:
        result["error"] = f"Numerical diff {diff} exceeds tolerance {tolerance}"

    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    if not result["sanity_check_passed"]:
        raise RuntimeError(
            f"Processor verification FAILED: {result.get('error', 'unknown')}\n"
            f"Artifact: {output_path}"
        )

    log.info(f"Processor verification passed. Artifact: {output_path}")
    return result


def _write_and_fail(result: dict, output_path: Path) -> None:
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    raise RuntimeError(
        f"Processor verification FAILED: {result.get('error', 'unknown')}\n"
        f"Artifact: {output_path}"
    )
