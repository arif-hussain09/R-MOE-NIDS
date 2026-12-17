"""Typed configuration dataclasses and YAML loader for R-MoE experiments."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml

ModelType = Literal["rmoe", "hat", "naive_bayes"]
DatasetName = Literal["synthetic", "cicids2017", "ciciot2023"]
DriftMode = Literal["none", "sudden"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Configuration for offline dataset sanitization, consolidation, and resampling."""

    dataset: Literal["cicids2017", "ciciot2023"] = "cicids2017"
    raw_dir: Path = Path("data/raw")
    output_path: Path = Path("data/processed/final_data.csv")
    encoding: str | None = None
    random_state: int = 42
    target_counts: dict[str, int] | None = None


@dataclass(frozen=True)
class RouterConfig:
    """Hyperparameters for the gating HAT router and Dynamic Suppression logic."""

    confidence_threshold: float = 0.65  # tau: switches between Hard and Soft routing
    penalty_factor: float = 0.30        # lambda: suppression weight on weaker expert
    uncertainty_margin: float = 0.10    # U: |w_g1 - w_g0| <= U suspends penalties
    grace_period: int = 50
    delta: float = 1e-5
    tau: float = 0.05
    adwin_delta: float = 0.002
    use_scaler: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0.0, 1.0].")
        if not 0.0 <= self.penalty_factor <= 1.0:
            raise ValueError("penalty_factor must be in [0.0, 1.0].")
        if not 0.0 <= self.uncertainty_margin <= 1.0:
            raise ValueError("uncertainty_margin must be in [0.0, 1.0].")
        if self.grace_period < 1:
            raise ValueError("grace_period must be >= 1.")
        if self.adwin_delta <= 0.0:
            raise ValueError("adwin_delta must be > 0.")


@dataclass(frozen=True)
class ExpertConfig:
    """Hyperparameters for an individual Hoeffding Adaptive Tree expert."""

    grace_period: int = 200
    delta: float = 1e-6
    tau: float = 0.08
    leaf_prediction: Literal["mc", "nb", "nba"] = "mc"
    adwin_delta: float = 0.001
    use_scaler: bool = True
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.grace_period < 1:
            raise ValueError("grace_period must be >= 1.")
        if self.adwin_delta <= 0.0:
            raise ValueError("adwin_delta must be > 0.")


def default_agile_expert_config() -> ExpertConfig:
    """Return the paper's default hyperparameters for the Agile (Group 1) HAT expert."""
    return ExpertConfig(
        grace_period=50,
        delta=1e-4,
        tau=0.10,
        leaf_prediction="nba",
        adwin_delta=0.05,
        use_scaler=True,
        seed=None,
    )


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level configuration controlling stream evaluation and model selection."""

    model_type: ModelType = "rmoe"
    dataset: DatasetName = "synthetic"
    data_path: Path | None = None
    synthetic_samples: int = 5_000
    synthetic_features: int = 20
    drift_mode: DriftMode = "sudden"
    drift_point: int = 2_500
    window_size: int = 1_000
    log_interval: int = 250
    holdout_interval: int | None = None
    holdout_per_group: int = 200
    progress_interval: int | None = None
    recovery_window_steps: int = 10_000
    seed: int = 42
    output_dir: Path = Path("outputs/base_run")
    router: RouterConfig = field(default_factory=RouterConfig)
    stable_expert: ExpertConfig = field(default_factory=ExpertConfig)
    agile_expert: ExpertConfig = field(default_factory=default_agile_expert_config)

    def __post_init__(self) -> None:
        if self.synthetic_samples < 1:
            raise ValueError("synthetic_samples must be >= 1.")
        if self.drift_point < 1:
            raise ValueError("drift_point must be >= 1.")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if self.log_interval < 1:
            raise ValueError("log_interval must be >= 1.")
        if self.holdout_interval is not None and self.holdout_interval < 1:
            raise ValueError("holdout_interval must be >= 1.")
        if self.holdout_per_group < 0:
            raise ValueError("holdout_per_group must be >= 0.")
        if self.progress_interval is not None and self.progress_interval < 1:
            raise ValueError("progress_interval must be >= 1.")
        if self.recovery_window_steps < 1:
            raise ValueError("recovery_window_steps must be >= 1.")


def _coerce_path(value: str | Path | None) -> Path | None:
    return Path(value) if value is not None else None


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated :class:`ExperimentConfig` instance.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    exp_raw = dict(raw.get("experiment") or {})
    if "data_path" in exp_raw:
        exp_raw["data_path"] = _coerce_path(exp_raw["data_path"])
    if "output_dir" in exp_raw:
        exp_raw["output_dir"] = Path(exp_raw["output_dir"])

    router_cfg = RouterConfig(**(raw.get("router") or {}))
    stable_cfg = ExpertConfig(**(raw.get("stable_expert") or {}))
    agile_overrides = raw.get("agile_expert") or {}
    agile_cfg = replace(default_agile_expert_config(), **agile_overrides)

    return ExperimentConfig(
        **exp_raw,
        router=router_cfg,
        stable_expert=stable_cfg,
        agile_expert=agile_cfg,
    )
