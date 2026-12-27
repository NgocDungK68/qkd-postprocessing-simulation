"""FIFO block assembly and basis-independent BB84 parameter estimation."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, isfinite, log, sqrt
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .models import ClickTiming, SiftedBatch, SiftedBlock


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _probability(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite probability")
    return float(value)


def _block(parts: list[tuple[SiftedBlock, slice | NDArray[np.bool_]]]) -> SiftedBlock:
    """Gather aligned columns with a single copy per output column."""

    def gather(columns: Iterable[NDArray]) -> NDArray:
        arrays = list(columns)
        if len(arrays) == 1:
            # A boolean mask already gives us a private copy.
            column = arrays[0] if arrays[0].flags.owndata else arrays[0].copy()
        else:
            column = np.concatenate(arrays)
        column.setflags(write=False)
        return column

    # Normalize mixed signed/unsigned counters before NumPy can promote them to float64.
    gc_dtype = np.uint64 if any(b.gate_counter.dtype.kind == "u" for b, _ in parts) else np.int64
    gc = gather(b.gate_counter[i].astype(gc_dtype, copy=False) for b, i in parts)
    return SiftedBlock(
        alice_bits=gather(b.alice_bits[i] for b, i in parts),
        bob_bits=gather(b.bob_bits[i] for b, i in parts),
        basis=gather(b.basis[i] for b, i in parts),
        alice_timing=ClickTiming(gc, gather(b.alice_timing.timestamp_s[i] for b, i in parts)),
        bob_timing=ClickTiming(gc, gather(b.bob_timing.timestamp_s[i] for b, i in parts)),
        available_time_s=max(b.available_time_s for b, _ in parts),
    )


class SiftedBuffer:
    """FIFO for chronologically ordered sifted batches from one session."""

    def __init__(self) -> None:
        self._batches: deque[SiftedBatch] = deque()
        self._offset = 0
        self._size = 0
        self._last_click: tuple[int, float, float] | None = None

    def __len__(self) -> int:
        return self._size

    def append(self, sifted_batch: SiftedBatch) -> None:
        batch = sifted_batch
        if not batch.sifted_bit_count:
            return
        gc, alice, bob = (
            batch.gate_counter,
            batch.alice_timing.timestamp_s,
            batch.bob_timing.timestamp_s,
        )
        if self._last_click is not None:
            last_gc, last_alice, last_bob = self._last_click
            if int(gc[0]) <= last_gc or alice[0] <= last_alice or bob[0] <= last_bob:
                raise ValueError("Sifted batches overlap or are out of session order")
        self._last_click = int(gc[-1]), float(alice[-1]), float(bob[-1])
        self._batches.append(batch)
        self._size += batch.sifted_bit_count

    def pop(self, n_bits: int) -> SiftedBlock | None:
        """Consume exactly n_bits when available, otherwise leave the FIFO intact."""
        n_bits = _positive_int(n_bits, "n_bits")
        if n_bits > self._size:
            return None
        remaining = n_bits
        parts = []
        while remaining:
            batch = self._batches[0]
            take = min(remaining, batch.sifted_bit_count - self._offset)
            parts.append((batch, slice(self._offset, self._offset + take)))
            self._offset += take
            remaining -= take
            if self._offset == batch.sifted_bit_count:
                self._batches.popleft()
                self._offset = 0
        self._size -= n_bits
        return _block(parts)


def select_pe_indices(
    n_bits: int, sample_ratio: float = 0.5, rng: np.random.Generator | None = None
) -> NDArray[np.intp]:
    """Uniformly choose ceil(n_bits * sample_ratio) distinct positions."""
    n = _positive_int(n_bits, "n_bits")
    ratio = _probability(sample_ratio, "sample_ratio")
    # A decimal setting such as 0.14 on 100 bits requests exactly 14 positions.
    k = ceil(n * Fraction(str(ratio)))
    if not 0 < k < n:
        raise ValueError("Sampling must leave both a non-empty sample and a non-empty remainder")
    generator = np.random.default_rng() if rng is None else rng
    return np.sort(generator.choice(n, size=k, replace=False))


@dataclass(frozen=True, eq=False)
class PEResult:
    """Public sampling statistics and the undisclosed positions on acceptance."""

    n_total: int
    sample_indices: NDArray[np.intp]
    n_errors: int
    estimated_qber: float
    qber_threshold: float
    available_time_s: float
    remaining: SiftedBlock | None

    @property
    def accepted(self) -> bool:
        return self.remaining is not None


def estimate_pe(
    block: SiftedBlock, sample_indices: ArrayLike, qber_threshold: float = 0.04
) -> PEResult:
    """Compare Alice's disclosed sample with Bob's local bits at the public indices."""
    threshold = _probability(qber_threshold, "qber_threshold")
    n = block.sifted_bit_count
    indices = np.asarray(sample_indices)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not 0 < indices.size < n
        or np.any(indices < 0)
        or np.any(indices >= n)
    ):
        raise ValueError("Expected a non-empty proper subset of integer block indices")
    indices = indices.astype(np.intp, copy=True)
    keep = np.ones(n, dtype=bool)
    keep[indices] = False
    if n - np.count_nonzero(keep) != indices.size:
        raise ValueError("Sample indices must be unique")
    indices.setflags(write=False)
    alice_sample = block.alice_bits[indices]
    errors = int(np.count_nonzero(alice_sample != block.bob_bits[indices]))
    estimate = errors / indices.size
    remaining = _block([(block, keep)]) if estimate <= threshold else None
    return PEResult(n, indices, errors, estimate, threshold, block.available_time_s, remaining)


def finite_key_bound(
    n_total: int, n_sample: int, qber_threshold: float, epsilon_pe: float
) -> float:
    """Return delta + nu from the PE term of Theorem 3, or reject an infeasible target."""
    m = _positive_int(n_total, "n_total")
    k = _positive_int(n_sample, "n_sample")
    delta = _probability(qber_threshold, "qber_threshold")
    eps = _probability(epsilon_pe, "epsilon_pe")
    if k >= m or delta >= 0.5 or not 0 < eps < 1:
        raise ValueError("Require k < m, threshold < 1/2 and 0 < epsilon_pe < 1")
    nu = sqrt(m * (k + 1) / ((m - k) * k**2) * (log(2) - log(eps)))
    if delta + nu >= 0.5:
        raise ValueError("No admissible nu satisfies this PE budget for the chosen block")
    return delta + nu
