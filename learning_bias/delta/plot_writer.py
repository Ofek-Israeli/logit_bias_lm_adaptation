"""Training plot writer using matplotlib for PDF + pgfplots TeX template.

Produces:
  - training_curves.pdf via matplotlib
  - training_curves.tex as canonical pgfplots source
  - optionally compiles TeX to PDF via pdflatex
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import jsonlines
import pandas as pd

log = logging.getLogger(__name__)

# Core metrics to always plot
CORE_METRICS = [
    "mean_reward", "correctness_rate", "length_rate",
    "val_correctness", "val_mean_reward",
    "val_correctness_ffn", "val_mean_reward_ffn",
]

PAIRED_METRICS = {
    "val_correctness": "val_correctness_ffn",
    "val_mean_reward": "val_mean_reward_ffn",
}

# Additional diagnostics when available
EXTRA_METRICS = [
    "mean_gen_length", "policy_entropy", "mean_log_prob",
    "grad_norm", "update_norm", "frac_hit_cap", "param_norm",
]


def _read_metrics(path: str) -> pd.DataFrame:
    records = []
    with jsonlines.open(path) as reader:
        for obj in reader:
            records.append(obj)
    return pd.DataFrame(records)


PGFPLOTS_TEMPLATE = r"""\documentclass[border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\begin{{document}}
\begin{{tikzpicture}}
{plots}
\end{{tikzpicture}}
\end{{document}}
"""

SINGLE_PLOT_TEMPLATE = r"""
\begin{{axis}}[
    title={{{title}}},
    xlabel={{Step}},
    ylabel={{{ylabel}}},
    width=8cm, height=5cm,
    at={{{position}}},
    grid=major,
]
\addplot coordinates {{{coords}}};
\end{{axis}}
"""


class PlotWriter:
    """Maintains training curve plots during REINFORCE training."""

    def __init__(self, plot_dir: str, pdflatex_bin: str = "pdflatex"):
        self.plot_dir = Path(plot_dir)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.pdflatex_bin = pdflatex_bin

    def update_tex(self, metrics_path: str, step: int) -> None:
        """Regenerate training_curves.tex and training_curves.pdf from metrics JSONL."""
        try:
            df = _read_metrics(metrics_path)
        except Exception as e:
            log.warning(f"Could not read metrics for plotting: {e}")
            return

        if df.empty or "step" not in df.columns:
            return

        self._write_matplotlib_pdf(df)
        self._write_pgfplots_tex(df)

    def _write_matplotlib_pdf(self, df: pd.DataFrame) -> None:
        """Generate PDF using matplotlib. Paired metrics share a subplot."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            log.warning("matplotlib not available, skipping PDF plot")
            return

        paired_secondaries = set(PAIRED_METRICS.values())
        available = [
            m for m in CORE_METRICS + EXTRA_METRICS
            if m in df.columns and m not in paired_secondaries
        ]
        n = len(available)
        if n == 0:
            return

        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)

        for i, metric in enumerate(available):
            r, c = divmod(i, cols)
            ax = axes[r][c]
            ax.plot(df["step"], df[metric], linewidth=0.8, label="raw delta")
            paired = PAIRED_METRICS.get(metric)
            if paired and paired in df.columns:
                ax.plot(df["step"], df[paired], linewidth=0.8, linestyle="--", label="FFN delta")
                ax.legend(fontsize=7)
                ax.set_title(metric.replace("val_", "val: "))
            else:
                ax.set_title(metric)
            ax.set_xlabel("Step")
            ax.set_ylabel(metric)
            ax.grid(True, alpha=0.3)

        for i in range(n, rows * cols):
            r, c = divmod(i, cols)
            axes[r][c].set_visible(False)

        fig.tight_layout()
        fig.savefig(self.plot_dir / "training_curves.pdf", dpi=150)
        plt.close(fig)

    def _write_pgfplots_tex(self, df: pd.DataFrame) -> None:
        """Write canonical pgfplots TeX source."""
        plots = []
        y_offset = 0

        for metric in CORE_METRICS:
            if metric not in df.columns:
                continue
            coords = " ".join(
                f"({int(row.step)},{row[metric]:.6f})"
                for _, row in df.iterrows()
                if pd.notna(row.get(metric))
            )
            plots.append(SINGLE_PLOT_TEMPLATE.format(
                title=metric,
                ylabel=metric,
                position=f"(0cm, {y_offset}cm)",
                coords=coords,
            ))
            y_offset -= 7

        tex_content = PGFPLOTS_TEMPLATE.format(plots="\n".join(plots))
        tex_path = self.plot_dir / "training_curves.tex"
        tex_path.write_text(tex_content)

    def compile_pdf(self, step: int) -> None:
        """Compile TeX to PDF via pdflatex."""
        tex_path = self.plot_dir / "training_curves.tex"
        if not tex_path.exists():
            return

        try:
            result = subprocess.run(
                [self.pdflatex_bin, "-interaction=nonstopmode",
                 "-output-directory", str(self.plot_dir),
                 str(tex_path)],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode != 0:
                log.warning(f"pdflatex failed at step {step}: {result.stderr[:200]}")
        except (FileNotFoundError, PermissionError, OSError):
            log.warning(f"pdflatex not found or not executable: {self.pdflatex_bin!r}")
        except subprocess.TimeoutExpired:
            log.warning(f"pdflatex timed out at step {step}")
