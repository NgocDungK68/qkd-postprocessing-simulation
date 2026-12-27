from dataclasses import replace
from math import exp

import numpy as np
import pytest

from qkd_sim import (
    ClickTiming,
    SiftedBatch,
    SiftedBuffer,
    estimate_pe,
    finite_key_bound,
    select_pe_indices,
)


def batch(start, count):
    gc = np.arange(start, start + count)
    bits = (gc % 2).astype(np.uint8)
    return SiftedBatch(
        bits,
        bits ^ (gc % 3 == 0),
        (gc % 4 < 2).astype(np.uint8),
        ClickTiming(gc, gc / 10),
        ClickTiming(gc, gc / 10 + 0.03),
        (start + count) / 10,
        count + 7,
    )


def test_fifo_partial_pops_preserve_all_positions_and_available_time():
    buf = SiftedBuffer()
    buf.append(batch(0, 0))
    buf.append(batch(0, 4))
    a = buf.pop(2)
    assert len(buf) == 2
    assert buf.pop(3) is None
    buf.append(batch(4, 3))
    buf.append(batch(7, 2))
    b, c = buf.pop(6), buf.pop(1)
    assert [x.available_time_s for x in (a, b, c)] == [0.4, 0.9, 0.9]
    expected = batch(0, 9)
    for field in ("alice_bits", "bob_bits", "basis", "gate_counter"):
        np.testing.assert_array_equal(
            np.concatenate([getattr(x, field) for x in (a, b, c)]), getattr(expected, field)
        )
    for party in ("alice_timing", "bob_timing"):
        np.testing.assert_array_equal(
            np.concatenate([getattr(x, party).timestamp_s for x in (a, b, c)]),
            getattr(expected, party).timestamp_s,
        )
    assert len(buf) == 0
    with pytest.raises(ValueError, match="overlap"):
        buf.append(batch(8, 2))
    with pytest.raises(ValueError):
        buf.pop(0)


def test_selection_reproducible_uniform_and_unique():
    rng = np.random.default_rng(71)
    indices = select_pe_indices(9, rng=rng)
    np.testing.assert_array_equal(indices, select_pe_indices(9, rng=np.random.default_rng(71)))
    assert indices.size == np.unique(indices).size == 5
    counts = np.zeros(9)
    for _ in range(2000):
        counts[select_pe_indices(9, 0.3, rng)] += 1
    assert np.all(np.abs(counts - 2000 / 3) < 100)


def test_pe_boundary_sample_removal_and_abort():
    block = batch(0, 8)
    indices = np.array([3, 1, 4, 2])
    result = estimate_pe(block, indices, 0.25)
    assert result.accepted
    assert result.n_total == 8 and result.n_errors == 1 and result.estimated_qber == 0.25
    keep = [0, 5, 6, 7]
    assert result.available_time_s == result.remaining.available_time_s == block.available_time_s
    np.testing.assert_array_equal(result.sample_indices, indices)
    for name in ("alice_bits", "bob_bits", "basis", "gate_counter"):
        np.testing.assert_array_equal(getattr(result.remaining, name), getattr(block, name)[keep])
    for name in ("alice_timing", "bob_timing"):
        np.testing.assert_array_equal(
            getattr(result.remaining, name).timestamp_s, getattr(block, name).timestamp_s[keep]
        )
    aborted = estimate_pe(block, indices, 0.24)
    assert not aborted.accepted and aborted.remaining is None
    assert aborted.n_errors == 1
    # Relabel both bases: the disclosed bits and the PE verdict must be identical.
    relabelled = estimate_pe(replace(block, basis=1 - block.basis), indices, 0.25)
    assert relabelled.estimated_qber == result.estimated_qber
    np.testing.assert_array_equal(relabelled.remaining.alice_bits, result.remaining.alice_bits)


@pytest.mark.parametrize(
    "indices", [[], [1, 1], [-1], [6], [True], [0.1], [[0, 1]], list(range(6))]
)
def test_invalid_sample(indices):
    with pytest.raises(ValueError):
        estimate_pe(batch(0, 6), indices)


@pytest.mark.parametrize(
    "n,ratio", [(1, 0.5), (0, 0.5), (True, 0.5), (8, 0), (8, 1), (8, np.nan), (8, -0.3)]
)
def test_invalid_selection(n, ratio):
    with pytest.raises(ValueError):
        select_pe_indices(n, ratio)


@pytest.mark.parametrize("threshold", [-0.01, 1.01, np.nan, True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        estimate_pe(batch(0, 6), [0, 1], threshold)


@pytest.mark.parametrize("m,k,delta,eps", [(100000, 50000, 0.04, 1e-10), (15000, 1100, 0.02, 1e-5)])
def test_inverts_equation_58(m, k, delta, eps):
    bound = finite_key_bound(m, k, delta, eps)
    assert delta < bound < 0.5
    reconstructed = 2 * exp(-(m - k) * k**2 * (bound - delta) ** 2 / (m * (k + 1)))
    assert reconstructed == pytest.approx(eps, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "args",
    [
        (4, 0, 0.1, 1e-3),
        (4, 4, 0.1, 1e-3),
        (4, 2, 0.5, 1e-3),
        (1000, 500, 0.1, 0),
        (1000, 500, 0.1, 1),
        (4, 2, 0.1, 1e-12),
    ],
)
def test_invalid_or_infeasible_bound(args):
    with pytest.raises(ValueError):
        finite_key_bound(*args)


def test_decimal_sample_ratio_at_integer_boundary():
    assert select_pe_indices(100, 0.14, np.random.default_rng(0)).size == 14


def test_buffer_preserves_large_mixed_signed_unsigned_gc():
    buffer = SiftedBuffer()
    for i, dtype in enumerate((np.int64, np.uint64)):
        original = batch(i, 1)
        gc = np.array([2**53 + i], dtype=dtype)
        buffer.append(
            replace(
                original,
                alice_timing=ClickTiming(gc, original.alice_timing.timestamp_s),
                bob_timing=ClickTiming(gc, original.bob_timing.timestamp_s),
            )
        )
    result = buffer.pop(2)
    assert result.gate_counter.tolist() == [2**53, 2**53 + 1]
    assert result.gate_counter.dtype.kind == "u"
