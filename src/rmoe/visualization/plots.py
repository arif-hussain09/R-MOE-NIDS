"""Headless visualization utilities for prequential NIDS benchmarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Force non-interactive backend so plotting works cleanly in headless CI/CLI runs
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rmoe.evaluation.metrics import ExperimentResult  # noqa: E402


def plot_experiment_metrics(
    result: ExperimentResult,
    output_path: Path,
    drift_point: int | None = None,
) -> Path:
    """Render the 3-panel Accuracy/Kappa, Catastrophic Forgetting, and Macro-F1 chart."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 11), sharex=True)

    ax1.plot(result.steps, result.accuracy_values, label="Accuracy", color="#1f77b4")
    ax1.plot(
        result.steps,
        result.kappa_values,
        label="Cohen's Kappa",
        color="#ff7f0e",
        linestyle="--",
    )
    ax1.set_ylabel("Score")
    ax1.set_title(f"{result.model_type.upper()} — Incremental Learning ({result.drift_mode})")
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(result.steps, result.forgetting_history, color="#1f77b4", alpha=0.12)
    ax2.plot(result.steps, result.forgetting_history, color="#1f77b4", label="Forgetting Gap")
    ax2.set_ylabel("Forgetting Gap")
    ax2.set_title("Catastrophic Forgetting Over Time")
    ax2.grid(True, alpha=0.3)

    ax3.plot(result.steps, result.macro_f1_values, label="Macro F1", color="#2ca02c")
    ax3.set_ylabel("Macro F1-Score")
    ax3.set_xlabel("Training Samples")
    ax3.set_title("Rolling Macro F1-Score")
    ax3.grid(True, alpha=0.3)

    if drift_point is not None:
        for ax in (ax1, ax2, ax3):
            ax.axvline(drift_point, color="#d62728", linestyle=":", alpha=0.8, label="Drift")

    for ax in (ax1, ax2, ax3):
        ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_reliability_diagram(
    result: ExperimentResult,
    output_path: Path,
) -> Path | None:
    """Render probability calibration reliability diagram(s) with ECE and Brier Score."""
    bins = result.calibration_summary.get("bins", [])
    if not bins:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    router_bins = result.router_calibration_summary.get("bins", [])
    n_panels = 2 if router_bins else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5), squeeze=False)

    def _draw_panel(ax, cal_summary: dict, title: str) -> None:
        cal_bins = cal_summary.get("bins", [])
        confs = [b["avg_confidence"] for b in cal_bins]
        accs = [b["avg_accuracy"] for b in cal_bins]
        ece = cal_summary.get("ece")
        brier = cal_summary.get("brier_score")
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Perfect Calibration")
        ax.plot(confs, accs, marker="o", linewidth=2, color="#1f77b4", label="Observed")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        subtitle = (
            f"ECE={ece:.4f}, Brier={brier:.4f}"
            if isinstance(ece, float) and isinstance(brier, float)
            else ""
        )
        ax.set_title(f"{title}\n{subtitle}".strip())
        ax.grid(True, alpha=0.3)
        ax.legend()

    _draw_panel(axes[0, 0], result.calibration_summary, f"{result.model_type.upper()} Calibration")
    if router_bins:
        _draw_panel(axes[0, 1], result.router_calibration_summary, "Router Calibration")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_router_metrics(
    result: ExperimentResult,
    output_path: Path,
    drift_point: int | None = None,
) -> Path | None:
    """Render Router Accuracy & Kappa curves when R-MoE router telemetry is present."""
    if not result.router_accuracy_values:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(result.steps, result.router_accuracy_values, label="Router Accuracy", color="black")
    ax.plot(
        result.steps,
        result.router_kappa_values,
        label="Router Kappa",
        color="#ff7f0e",
        linestyle="--",
    )
    if drift_point is not None:
        ax.axvline(drift_point, color="#d62728", linestyle=":", alpha=0.8, label="Drift")
    ax.set_xlabel("Training Samples")
    ax.set_ylabel("Score")
    ax.set_title(f"Router Performance ({result.drift_mode})")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_reliability_diagram(
    result: ExperimentResult,
    output_path: Path,
) -> Path | None:
    """Render probability calibration reliability diagram(s) with ECE and Brier Score."""
    bins = result.calibration_summary.get("bins", [])
    if not bins:
        return None

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    router_bins = result.router_calibration_summary.get("bins", [])
    n_panels = 2 if router_bins else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5), squeeze=False)

    def _draw_panel(ax, cal_summary: dict, title: str) -> None:
        cal_bins = cal_summary.get("bins", [])
        confs = [b["avg_confidence"] for b in cal_bins]
        accs = [b["avg_accuracy"] for b in cal_bins]
        ece = cal_summary.get("ece")
        brier = cal_summary.get("brier_score")
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", label="Perfect Calibration")
        ax.plot(confs, accs, marker="o", linewidth=2, color="#1f77b4", label="Observed")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        subtitle = (
            f"ECE={ece:.4f}, Brier={brier:.4f}"
            if isinstance(ece, float) and isinstance(brier, float)
            else ""
        )
        ax.set_title(f"{title}\n{subtitle}".strip())
        ax.grid(True, alpha=0.3)
        ax.legend()

    _draw_panel(axes[0, 0], result.calibration_summary, f"{result.model_type.upper()} Calibration")
    if router_bins:
        _draw_panel(axes[0, 1], result.router_calibration_summary, "Router Calibration")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
