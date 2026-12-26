from pathlib import Path

import numpy as np
import pytest

from qkd_sim import ChannelSimulator, ClickBatch, ClickTiming, SimulationConfig, sift_batch

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def click_batch(gc, times, bits, bases, *, arrival=1.0, batch_index=0):
    return ClickBatch(
        batch_index,
        0.0,
        arrival,
        ClickTiming(np.asarray(gc), np.asarray(times, dtype=float)),
        np.asarray(bits, dtype=np.uint8),
        np.asarray(bases, dtype=np.uint8),
    )


def test_sift_preserves_local_bits_metadata_and_both_bases():
    alice = click_batch([10, 11, 14, 15], [0.1, 0.2, 0.4, 0.5], [0, 0, 1, 1], [0, 0, 1, 1])
    bob = click_batch(
        [10, 11, 14, 15],
        [0.11, 0.21, 0.41, 0.51],
        [1, 1, 1, 0],
        [0, 1, 1, 0],
        arrival=1.5,
        batch_index=8,
    )

    result = sift_batch(alice, bob)

    np.testing.assert_array_equal(result.alice_bits, [0, 1])
    np.testing.assert_array_equal(result.bob_bits, [1, 1])
    np.testing.assert_array_equal(result.basis, [0, 1])
    np.testing.assert_array_equal(result.gate_counter, [10, 14])
    np.testing.assert_array_equal(result.bob_timing.gate_counter, [10, 14])
    np.testing.assert_array_equal(result.alice_timing.timestamp_s, [0.1, 0.4])
    np.testing.assert_array_equal(result.bob_timing.timestamp_s, [0.11, 0.41])
    assert result.available_time_s == 1.5
    assert result.raw_click_count == 4
    assert result.sifted_bit_count == 2
    assert not result.alice_bits.flags.writeable
    np.testing.assert_array_equal(alice.bit, [0, 0, 1, 1])
    np.testing.assert_array_equal(bob.bit, [1, 1, 1, 0])


def test_no_matching_bases_yields_an_empty_batch_at_latest_arrival():
    alice = click_batch([10, 11], [0.1, 0.2], [1, 0], [0, 1], arrival=2.0)
    bob = click_batch([10, 11], [0.1, 0.2], [0, 0], [1, 0])
    result = sift_batch(alice, bob)
    assert result.raw_click_count == 2
    assert result.sifted_bit_count == 0
    assert result.alice_bits.size == result.bob_bits.size == result.gate_counter.size == 0
    assert result.alice_timing.timestamp_s.size == result.bob_timing.timestamp_s.size == 0
    assert result.available_time_s == 2.0


@pytest.mark.parametrize("bob_gc", [[10], [10, 12]])
def test_rejects_gc_mismatch_even_with_equal_batch_index(bob_gc):
    alice = click_batch([10, 11], [0.1, 0.2], [0, 0], [0, 1])
    bob = click_batch(bob_gc, [0.1, 0.2][: len(bob_gc)], [0] * len(bob_gc), [0] * len(bob_gc))
    with pytest.raises(ValueError, match="gate counters"):
        sift_batch(alice, bob)


def test_compares_mixed_signed_and_unsigned_large_gate_counters_exactly():
    alice = click_batch(np.array([2**53], dtype=np.int64), [0.1], [0], [0])
    same = click_batch(np.array([2**53], dtype=np.uint64), [0.1], [1], [0])
    different = click_batch(np.array([2**53 + 1], dtype=np.uint64), [0.1], [1], [0])
    assert sift_batch(alice, same).sifted_bit_count == 1
    with pytest.raises(ValueError, match="gate counters"):
        sift_batch(alice, different)


@pytest.mark.parametrize(
    "profile", ["fixed", "uniform", "gaussian", "drift", "sinusoidal", "burst", "step", "csv"]
)
def test_sifted_fraction_with_all_profiles(profile):
    config = SimulationConfig.from_json(CONFIGS / "default.json").with_qber_profile(
        CONFIGS / "profiles" / f"{profile}.json"
    )
    sifted = raw = 0
    for batch in ChannelSimulator(config):
        result = sift_batch(batch.alice, batch.bob)
        sifted += result.sifted_bit_count
        raw += result.raw_click_count
    assert raw > 0
    assert sifted / raw == pytest.approx(0.5, abs=0.005)
