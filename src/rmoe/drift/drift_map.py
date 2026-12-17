"""Concept drift simulation for the Router Bottleneck Test and ablations."""

from __future__ import annotations

import random
from dataclasses import dataclass, field


# Table 3: Router Bottleneck Test sudden drift specification
DEFAULT_SUDDEN_DRIFT_MAP: dict[int, tuple[tuple[int, ...], tuple[float, ...]]] = {
    2: ((3,), (1.0,)),          # PortScan -> DDoS (Deterministic cross-group swap)
    3: ((2,), (1.0,)),          # DDoS -> PortScan (Deterministic cross-group swap)
    0: ((0, 1), (0.8, 0.2)),    # BENIGN -> 80% BENIGN, 20% DoS (Probabilistic shift)
    1: ((1, 0), (0.8, 0.2)),    # DoS -> 80% DoS, 20% BENIGN (Probabilistic shift)
    4: ((4,), (1.0,)),          # BruteForce -> stable control
    5: ((5,), (1.0,)),          # Bot -> stable control
}


@dataclass
class SuddenDriftInjector:
    """Injects sudden concept drift at ``drift_point`` using a deterministic PRNG.

    Fixes the unseeded global ``random.choices`` calls in the original notebooks
    by scoping a dedicated :class:`random.Random` instance to each injector.
    """

    drift_point: int = 200_000
    drift_map: dict[int, tuple[tuple[int, ...], tuple[float, ...]]] = field(
        default_factory=lambda: dict(DEFAULT_SUDDEN_DRIFT_MAP)
    )
    seed: int = 42

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def transform_label(self, step: int, y_true: int) -> int:
        """Return the potentially drifted label for the 1-indexed stream ``step``."""
        if step < self.drift_point or y_true not in self.drift_map:
            return y_true

        candidates, weights = self.drift_map[y_true]
        if len(candidates) == 1:
            return candidates[0]
        return self._rng.choices(candidates, weights=weights, k=1)[0]
