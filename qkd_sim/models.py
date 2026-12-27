"""Columnar click data and the two parties' batch payloads."""

from dataclasses import InitVar, dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class ClickTiming:
    """One gate counter and simulation timestamp per click."""

    gate_counter: NDArray[np.int64]
    timestamp_s: NDArray[np.float64]
    _validate: InitVar[bool] = True

    def __post_init__(self, _validate: bool) -> None:
        if not _validate:
            return
        gc, times = self.gate_counter, self.timestamp_s
        if gc.ndim != 1 or times.ndim != 1 or gc.shape != times.shape:
            raise ValueError("Gate counter and timestamp must be equally sized 1-D arrays")
        if gc.dtype.kind not in "iu" or np.any(gc < 0) or np.any(gc[1:] <= gc[:-1]):
            raise ValueError("Gate counters must be non-negative integers and strictly increasing")
        if (
            times.dtype.kind not in "fiu"
            or not np.all(np.isfinite(times) & (times >= 0))
            or np.any(times[1:] <= times[:-1])
        ):
            raise ValueError("Timestamps must be finite, non-negative and strictly increasing")


@dataclass(frozen=True, eq=False)
class ClickBatch:
    """A single party's data, with decoded bits and basis codes 0=Z, 1=X."""

    batch_index: int
    start_time_s: float
    arrival_time_s: float
    timing: ClickTiming
    bit: NDArray[np.uint8]
    basis: NDArray[np.uint8]
    _validate: InitVar[bool] = True

    def __post_init__(self, _validate: bool) -> None:
        if not _validate:
            return
        times = self.timing.timestamp_s
        if self.bit.shape != times.shape or self.basis.shape != times.shape:
            raise ValueError("Bit, basis and timing must be equally sized 1-D arrays")
        for name, values in (("Bit", self.bit), ("Basis", self.basis)):
            if not np.all((values == 0) | (values == 1)):
                raise ValueError(f"{name} must contain only 0 or 1")
        start, arrival = self.start_time_s, self.arrival_time_s
        if not (isfinite(start) and isfinite(arrival) and 0 <= start < arrival):
            raise ValueError("Batch time window must be finite, non-negative and non-empty")
        if times.size and (times[0] < start or times[-1] >= arrival):
            raise ValueError("Click timestamps must be within [batch start, batch arrival)")


@dataclass(frozen=True, eq=False)
class SiftedBlock:
    """Aligned sifted positions, independent of acquisition batch boundaries."""

    alice_bits: NDArray[np.uint8]
    bob_bits: NDArray[np.uint8]
    basis: NDArray[np.uint8]
    alice_timing: ClickTiming
    bob_timing: ClickTiming
    available_time_s: float

    @property
    def gate_counter(self) -> NDArray[np.int64]:
        """The common gate counters for the retained clicks."""
        return self.alice_timing.gate_counter

    @property
    def sifted_bit_count(self) -> int:
        """Number of retained bits per party."""
        return self.basis.size


@dataclass(frozen=True, eq=False)
class SiftedBatch(SiftedBlock):
    """Sifted positions from one pair of acquisition batches."""

    raw_click_count: int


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
