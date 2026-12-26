"""Simulator configuration and JSON loading."""

import json
from dataclasses import InitVar, dataclass, field
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .qber import QberProfile, make_qber_profile


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters of a reproducible, fixed-click-count simulation."""

    pulse_rate_hz: float = 100_000_000
    detection_probability: float = 0.0016228145
    batch_size: int = 1024
    simulation_duration_s: float = 5
    random_seed: int = 42
    qber_profile: Mapping[str, object] = field(
        default_factory=lambda: {"type": "Fixed", "value": 0.02}
    )
    base_dir: InitVar[Path] = Path(".")
    profile: QberProfile = field(init=False, repr=False, compare=False)

    def __post_init__(self, base_dir: Path) -> None:
        for name in ("pulse_rate_hz", "detection_probability", "simulation_duration_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.pulse_rate_hz <= 0:
            raise ValueError("pulse_rate_hz must be positive")
        if not 0 < self.detection_probability <= 1:
            raise ValueError("detection_probability must be in (0, 1]")
        if self.simulation_duration_s < 0:
            raise ValueError("simulation_duration_s must be non-negative")
        if type(self.batch_size) is not int or not 0 < self.batch_size < 2**63:
            raise ValueError("batch_size must be a positive int64")
        if type(self.random_seed) is not int or self.random_seed < 0:
            raise ValueError("random_seed must be a non-negative integer")
        if self.simulation_duration_s * self.pulse_rate_hz >= 2**63:
            raise ValueError("Simulation horizon exceeds the int64 gate counter range")

        seed = np.random.SeedSequence(self.random_seed, spawn_key=(1,))
        profile = make_qber_profile(self.qber_profile, seed=seed, base_dir=base_dir)
        object.__setattr__(self, "qber_profile", MappingProxyType(dict(self.qber_profile)))
        object.__setattr__(self, "profile", profile)

    @classmethod
    def from_json(cls, path: str | Path) -> "SimulationConfig":
        """Read a configuration, resolving CSV paths against the JSON file."""
        path = Path(path)
        with path.open(encoding="utf-8") as stream:
            settings = json.load(stream)
        if not isinstance(settings, dict):
            raise ValueError("Simulator configuration must be a JSON object")
        unknown = settings.keys() - {
            "pulse_rate_hz", "detection_probability", "batch_size",
            "simulation_duration_s", "random_seed", "qber_profile",
        }
        if unknown:
            raise ValueError(f"Unknown simulator fields: {', '.join(sorted(unknown))}")
        return cls(**settings, base_dir=path.parent)
