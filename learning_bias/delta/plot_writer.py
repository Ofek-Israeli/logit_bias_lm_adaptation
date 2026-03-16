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

# Core metrics to always plot (secondaries are folded into the base via OVERLAY_METRICS)
CORE_METRICS = [
    "mean_reward", "correctness_rate", "length_rate",
    "val_correctness", "val_mean_reward",
    "val_correctness_ffn", "val_mean_reward_ffn",
    "val_correctness_cluster", "val_mean_reward_cluster",
    "val_correctness_logz", "val_mean_reward_logz",
    "val_correctness_cluster_logz", "val_mean_reward_cluster_logz",
    "val_correctness_ffn_logz", "val_mean_reward_ffn_logz",
]

OVERLAY_METRICS = {
    "val_correctness": [
        ("val_correctness_ffn", "FFN (Q)", "--"),
        ("val_correctness_cluster", "cluster (Q)", "-."),
        ("val_correctness_logz", "raw (logZ)", ":"),
        ("val_correctness_cluster_logz", "cluster (logZ)", (0, (3, 1, 1, 1))),
        ("val_correctness_ffn_logz", "FFN (logZ)", (0, (1, 1))),
    ],
    "val_mean_reward": [
        ("val_mean_reward_ffn", "FFN (Q)", "--"),
        ("val_mean_reward_cluster", "cluster (Q)", "-."),
        ("val_mean_reward_logz", "raw (logZ)", ":"),
        ("val_mean_reward_cluster_logz", "cluster (logZ)", (0, (3, 1, 1, 1))),
        ("val_mean_reward_ffn_logz", "FFN (logZ)", (0, (1, 1))),
    ],
}

# Additional diagnostics when available
EXTRA_METRICS = [
    "mean_gen_length", "policy_entropy", "mean_log_prob",
    "grad_norm", "update_norm", "frac_hit_cap", "param_norm",
]


_X_COL = "cumulative_reward_evals"
_X_LABEL = "Cumulative reward evaluations"
_X_COL_FALLBACK = "step"
_X_LABEL_FALLBACK = "Step"


def _x_axis(df: pd.DataFrame) -> tuple[str, str]:
    """Return (column_name, axis_label) for the x-axis."""
    if _X_COL in df.columns:
        return _X_COL, _X_LABEL
    return _X_COL_FALLBACK, _X_LABEL_FALLBACK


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
    xlabel={{{xlabel}}},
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
        """Generate PDF using matplotlib. Overlay metrics share a subplot."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            log.warning("matplotlib not available, skipping PDF plot")
            return

        overlay_secondaries: set[str] = set()
        for overlays in OVERLAY_METRICS.values():
            for col, _label, _ls in overlays:
                overlay_secondaries.add(col)

        available = [
            m for m in CORE_METRICS + EXTRA_METRICS
            if m in df.columns and m not in overlay_secondaries
        ]
        n = len(available)
        if n == 0:
            return

        x_col, x_label = _x_axis(df)

        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)

        for i, metric in enumerate(available):
            r, c = divmod(i, cols)
            ax = axes[r][c]
            ax.plot(df[x_col], df[metric], linewidth=0.8, label="raw (Q)")

            overlays = OVERLAY_METRICS.get(metric, [])
            has_overlay = False
            for col, label, linestyle in overlays:
                if col in df.columns:
                    ax.plot(df[x_col], df[col], linewidth=0.8,
                            linestyle=linestyle, label=label)
                    has_overlay = True
            if has_overlay:
                ax.legend(fontsize=7)
                ax.set_title(metric.replace("val_", "val: "))
            else:
                ax.set_title(metric)
            ax.set_xlabel(x_label)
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
        x_col, x_label = _x_axis(df)
        plots = []
        y_offset = 0

        for metric in CORE_METRICS:
            if metric not in df.columns:
                continue
            coords = " ".join(
                f"({int(row[x_col])},{row[metric]:.6f})"
                for _, row in df.iterrows()
                if pd.notna(row.get(metric))
            )
            plots.append(SINGLE_PLOT_TEMPLATE.format(
                title=metric,
                xlabel=x_label,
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
