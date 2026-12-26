import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from qkd_sim import ChannelSimulator, ClickBatch, ClickTiming, SimulationConfig


def test_default_batch_timing_and_count():
    config = SimulationConfig()
    channel = ChannelSimulator(config)
    assert channel.batch_pulse_count == 631_002
    assert channel.batch_duration_s == pytest.approx(0.00631002)
    assert channel.gc_step == 616

    previous = None
    count = 0
    for index, batch in enumerate(channel):
        alice, bob = batch.alice, batch.bob
        assert alice.batch_index == bob.batch_index == index
        assert alice.timing is bob.timing
        assert alice.bit.size == bob.bit.size == config.batch_size
        assert alice.basis.size == bob.basis.size == config.batch_size
        assert not np.shares_memory(alice.basis, bob.basis)
        gc = alice.timing.gate_counter
        timestamp = alice.timing.timestamp_s
        assert gc[0] == index * channel.batch_pulse_count
        np.testing.assert_array_equal(np.diff(gc), channel.gc_step)
        np.testing.assert_array_equal(timestamp, gc / config.pulse_rate_hz)
        assert np.all(np.diff(timestamp) > 0)
        assert timestamp[0] == alice.start_time_s
        assert timestamp[-1] < alice.arrival_time_s <= config.simulation_duration_s
        if previous is not None:
            assert alice.start_time_s == previous.arrival_time_s
            assert gc[0] > previous.timing.gate_counter[-1]
        previous = alice
        count += 1

    assert count == 792
    assert (count + 1) * channel.batch_duration_s > config.simulation_duration_s


def test_rust_rounding_and_complete_batch_at_duration_boundary():
    config = SimulationConfig(
        batch_size=2, detection_probability=0.8, pulse_rate_hz=10, simulation_duration_s=0.3
    )
    channel = ChannelSimulator(config)  # 2.5 pulses rounds to 3
    assert channel.batch_pulse_count == 3
    assert next(iter(channel)).alice.arrival_time_s == 0.3
    assert len(list(channel)) == 1
    assert not list(ChannelSimulator(replace(config, simulation_duration_s=np.nextafter(0.3, 0))))
    assert not list(ChannelSimulator(replace(config, simulation_duration_s=0)))


def test_reproducible_and_party_columns_are_independent():
    config = SimulationConfig(
        simulation_duration_s=0.1,
        qber_profile={"type": "Uniform", "min": 0.1, "max": 0.3, "update_interval_s": 0.01},
    )
    channel = ChannelSimulator(config)
    for first, second in zip(channel, ChannelSimulator(replace(config)), strict=True):
        for p1, p2 in ((first.alice, second.alice), (first.bob, second.bob)):
            np.testing.assert_array_equal(p1.bit, p2.bit)
            np.testing.assert_array_equal(p1.basis, p2.basis)
            np.testing.assert_array_equal(p1.timing.timestamp_s, p2.timing.timestamp_s)
            assert p1.bit.base is None
            assert p1.basis.base is None
            assert not p1.bit.flags.writeable
        np.testing.assert_array_equal(
            first.ground_truth.configured_qber, second.ground_truth.configured_qber
        )
        np.testing.assert_array_equal(
            first.ground_truth.bit_flipped, second.ground_truth.bit_flipped
        )

    no_noise = ChannelSimulator(replace(config, qber_profile={"type": "Fixed", "value": 0}))
    original, noiseless = next(iter(channel)), next(iter(no_noise))
    np.testing.assert_array_equal(original.alice.bit, noiseless.alice.bit)
    np.testing.assert_array_equal(original.bob.basis, noiseless.bob.basis)


@pytest.mark.parametrize("qber", [0.0, 0.12, 1.0])
def test_bb84_statistics(qber):
    config = SimulationConfig(
        simulation_duration_s=1.0, qber_profile={"type": "Fixed", "value": qber}
    )
    clicks = matched = matched_errors = mismatched_errors = 0
    for batch in ChannelSimulator(config):
        same = batch.alice.basis == batch.bob.basis
        errors = batch.alice.bit != batch.bob.bit
        np.testing.assert_array_equal(errors[same], batch.ground_truth.bit_flipped[same])
        clicks += same.size
        matched += np.count_nonzero(same)
        matched_errors += np.count_nonzero(same & errors)
        mismatched_errors += np.count_nonzero(~same & errors)
    assert matched / clicks == pytest.approx(0.5, abs=0.006)
    assert mismatched_errors / (clicks - matched) == pytest.approx(0.5, abs=0.01)
    if qber in (0, 1):
        assert matched_errors == qber * matched
    else:
        assert matched_errors / matched == pytest.approx(qber, abs=0.006)


def test_time_profile_updates_within_batch_and_across_batch_sizes():
    config = SimulationConfig(
        pulse_rate_hz=10,
        detection_probability=1,
        simulation_duration_s=1,
        batch_size=10,
        qber_profile={"type": "Step", "before": 0, "after": 1, "at_s": 0.4},
    )
    batch = next(iter(ChannelSimulator(config)))
    expected = [0] * 4 + [1] * 6
    np.testing.assert_array_equal(batch.ground_truth.configured_qber, expected)
    np.testing.assert_array_equal(batch.ground_truth.bit_flipped, expected)
    split = list(ChannelSimulator(replace(config, batch_size=2)))
    np.testing.assert_array_equal(
        np.concatenate([b.ground_truth.configured_qber for b in split]), expected
    )
    np.testing.assert_array_equal(np.concatenate([b.bob.bit for b in split]), batch.bob.bit)


def test_config_loads_csv_relative_to_json(tmp_path):
    (tmp_path / "trace.csv").write_text("time_s,qber\n0,0.23\n")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"qber_profile": {"type": "CSV", "file": "trace.csv"}}))
    batch = next(iter(ChannelSimulator(SimulationConfig.from_json(path))))
    assert np.all(batch.ground_truth.configured_qber == 0.23)


@pytest.mark.parametrize(
    "fields",
    [
        {"pulse_rate_hz": 0},
        {"detection_probability": 0},
        {"detection_probability": 1.1},
        {"batch_size": 0},
        {"batch_size": 2.0},
        {"simulation_duration_s": -1},
        {"random_seed": True},
        {"qber_profile": {"type": "Uniform", "min": 0, "max": 1}},
    ],
)
def test_invalid_config(fields):
    with pytest.raises(ValueError):
        SimulationConfig(**fields)


def test_replacing_file_config_preserves_csv_directory(tmp_path, monkeypatch):
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    (profile_dir / "trace.csv").write_text("time_s,qber\n0,0.23\n")
    (profile_dir / "csv.json").write_text('{"type": "CSV", "file": "trace.csv"}')
    (tmp_path / "run.json").write_text('{"qber_profile": "profiles/csv.json"}')
    monkeypatch.chdir(tmp_path)
    original = SimulationConfig.from_json("run.json")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    changed = replace(original, random_seed=original.random_seed + 1)
    batch = next(iter(ChannelSimulator(changed)))
    assert changed.base_dir == profile_dir
    assert np.all(batch.ground_truth.configured_qber == 0.23)


def test_shared_defaults_and_step_crossing():
    configs = Path(__file__).resolve().parents[1] / "configs"
    default = SimulationConfig.from_json(configs / "default.json")
    assert replace(default, base_dir=SimulationConfig().base_dir) == SimulationConfig()
    step = default.with_qber_profile(configs / "profiles" / "step.json")
    step = replace(
        step,
        simulation_duration_s=0.013,
        qber_profile={**step.qber_profile, "at_s": 0.010, "after": 0.08},
    )
    first, second = ChannelSimulator(step)
    assert np.all(first.ground_truth.configured_qber == 0.02)
    assert np.count_nonzero(second.ground_truth.configured_qber == 0.02) == 600
    assert np.count_nonzero(second.ground_truth.configured_qber == 0.08) == 424


@pytest.mark.parametrize(
    ("gc", "times"),
    [
        ([0, 1], [0]),
        ([0, 0], [0, 1]),
        ([1, 0], [0, 1]),
        ([-1, 0], [0, 1]),
        ([0, 1], [0.1, 0.1]),
        ([0, 1], [0.2, 0.1]),
        ([0, 1], [0.1, np.nan]),
        ([[0, 1]], [[0.1, 0.2]]),
    ],
)
def test_click_timing_rejects_invalid_columns(gc, times):
    with pytest.raises(ValueError):
        ClickTiming(np.asarray(gc), np.asarray(times, dtype=float))


@pytest.mark.parametrize(
    ("bit", "basis", "start", "arrival"),
    [
        ([0], [0, 1], 0.0, 1.0),
        ([0, 2], [0, 1], 0.0, 1.0),
        ([0, 1], [0, -1], 0.0, 1.0),
        ([0, 1], [0, 1], 0.2, 1.0),
        ([0, 1], [0, 1], 0.0, 0.2),
        ([0, 1], [0, 1], 0.0, np.inf),
    ],
)
def test_click_batch_rejects_invalid_payload(bit, basis, start, arrival):
    timing = ClickTiming(np.array([0, 1]), np.array([0.1, 0.2]))
    with pytest.raises(ValueError):
        ClickBatch(0, start, arrival, timing, np.asarray(bit), np.asarray(basis))


def test_stochastic_profile_at_shared_timestamps_across_batch_sizes():
    config = SimulationConfig(
        pulse_rate_hz=10_000,
        detection_probability=1,
        simulation_duration_s=1,
        batch_size=1_000,
        qber_profile={"type": "Uniform", "min": 0.01, "max": 0.08, "update_interval_s": 0.25},
    )
    whole = ChannelSimulator(config)
    split = ChannelSimulator(replace(config, batch_size=125))
    np.testing.assert_array_equal(
        np.concatenate([b.ground_truth.configured_qber for b in whole]),
        np.concatenate([b.ground_truth.configured_qber for b in split]),
    )


def test_rejects_horizon_that_cannot_preserve_click_timestamp_order():
    config = SimulationConfig(
        pulse_rate_hz=1,
        detection_probability=1,
        simulation_duration_s=float(2**53),
    )
    with pytest.raises(ValueError, match="distinct click timestamps"):
        ChannelSimulator(config)
