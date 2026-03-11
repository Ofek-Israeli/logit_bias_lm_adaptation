"""Training metrics schema and JSONL collector."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jsonlines


@dataclasses.dataclass
class StepMetrics:
    step: int
    mean_reward: float = 0.0
    reward_std: float = 0.0
    correctness_rate: float = 0.0
    length_rate: float = 0.0
    mean_gen_length: float = 0.0
    frac_hit_cap: float = 0.0
    mean_log_prob: float = 0.0
    policy_entropy: float = 0.0
    grad_norm: float = 0.0
    update_norm: float = 0.0
    param_norm: float = 0.0
    max_abs_param: float = 0.0
    frac_finite_grad: float = 1.0
    val_score: float | None = None
    exported_bias_mean: float | None = None
    exported_bias_std: float | None = None
    exported_bias_max_abs: float | None = None
    elapsed_s: float = 0.0


class MetricsCollector:
    """Appends step-level metrics to a JSONL file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = jsonlines.open(str(self.path), mode="a")

    def log(self, metrics: StepMetrics | dict) -> None:
        if isinstance(metrics, StepMetrics):
            d = dataclasses.asdict(metrics)
            d = {k: v for k, v in d.items() if v is not None}
        else:
            d = metrics
        self._writer.write(d)

    def close(self) -> None:
        self._writer.close()
