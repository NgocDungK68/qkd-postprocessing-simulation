"""Columnar click data and the two parties' batch payloads."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class ClickTiming:
    """One gate counter and simulation timestamp per click."""

    gate_counter: NDArray[np.int64]
    timestamp_s: NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class ClickBatch:
    """A single party's data, with decoded bits and basis codes 0=Z, 1=X."""

    batch_index: int
    start_time_s: float
    arrival_time_s: float
    timing: ClickTiming
    bit: NDArray[np.uint8]
    basis: NDArray[np.uint8]


@dataclass(frozen=True, eq=False)
class SimulatorGroundTruth:
    """Simulator-only error probabilities and realized Bernoulli flips."""

    configured_qber: NDArray[np.float64]
    bit_flipped: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class SimulatedBatch:
    """Simulation output before handoff of the separate party payloads."""

    alice: ClickBatch
    bob: ClickBatch
    ground_truth: SimulatorGroundTruth
