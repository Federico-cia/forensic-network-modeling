from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Spec:
    family: str
    role: bool = False
    additive: bool = False
    rank: int = 0
    beta_scale: float = 2.5
    blocks: int = 5
    partition: str = "finite"
    alpha: float = 1.0
    beta_shape: float = 1.0
    degree: bool = False
    closure: bool = False
    diagnostic_only: bool = False


@dataclass(frozen=True)
class Budget:
    chains: int
    ame_warmup: int
    ame_draws: int
    ame_thin: int
    sbm_warmup: int
    sbm_draws: int
    sbm_thin: int
    ergm_steps: int
    ergm_draws: int
    completion_draws: int
    replication_draws: int


@dataclass
class Fit:
    probability: np.ndarray
    probability_draws: np.ndarray | None = None
    replicated: np.ndarray | None = None
    traces: dict[str, np.ndarray] = field(default_factory=dict)
    additive: np.ndarray | None = None
    interaction: np.ndarray | None = None
    memberships: np.ndarray | None = None
    coassignment: np.ndarray | None = None
    assignments: np.ndarray | None = None
    coefficients: list[dict] = field(default_factory=list)
    optimization: list[dict] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

