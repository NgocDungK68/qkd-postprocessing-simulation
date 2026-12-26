"""Fixed-size BB84 detection batches driven by a simulation clock."""

from collections.abc import Iterator
from math import isfinite, modf, ulp

import numpy as np

from .config import SimulationConfig
from .models import ClickBatch, ClickTiming, SimulatedBatch, SimulatorGroundTruth


class ChannelSimulator:
    """Generate two party payloads and simulator-only truth per arrival."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        pulses = config.batch_size / config.detection_probability
        if not isfinite(pulses) or pulses >= 2**63:
            raise ValueError("Batch pulse count exceeds the int64 gate counter range")
        fraction, integral = modf(pulses)
        # Rust f64::round rounds half-way cases away from zero.
        self.batch_pulse_count = int(integral) + int(fraction >= 0.5)
        self.batch_duration_s = self.batch_pulse_count / config.pulse_rate_hz
        self.gc_step = max(1, self.batch_pulse_count // config.batch_size)
        # Beyond this precision, even successive valid GCs can share a float timestamp.
        if self.batch_duration_s <= config.simulation_duration_s and (
            self.gc_step <= ulp(config.simulation_duration_s * config.pulse_rate_hz)
            or self.gc_step / config.pulse_rate_hz <= ulp(config.simulation_duration_s)
        ):
            raise ValueError(
                "Simulation horizon is too large to represent distinct click timestamps"
            )

    def __iter__(self) -> Iterator[SimulatedBatch]:
        """Start a reproducible session at pulse zero and yield complete batches."""
        config = self.config
        if self.batch_duration_s > config.simulation_duration_s:
            return
        seed = np.random.SeedSequence(config.random_seed, spawn_key=(0,))
        rng = np.random.default_rng(seed)
        offsets = np.arange(config.batch_size, dtype=np.int64) * self.gc_step
        base_gc = 0
        batch_index = 0

        while True:
            next_gc = base_gc + self.batch_pulse_count
            arrival_time = next_gc / config.pulse_rate_hz
            if arrival_time > config.simulation_duration_s:
                return
            gate_counter = base_gc + offsets
            timestamp = gate_counter / config.pulse_rate_hz
            start_time = base_gc / config.pulse_rate_hz
            qber = np.asarray(config.profile(timestamp), dtype=np.float64)

            # Consecutive draws belong to the same click irrespective of grouping.
            draws = rng.random((config.batch_size, 5))
            alice_bit, alice_basis, bob_basis, random_bit = (
                (draws[:, column] < 0.5).astype(np.uint8) for column in range(4)
            )
            ideal_bob = np.where(alice_basis == bob_basis, alice_bit, random_bit)
            flipped = draws[:, 4] < qber
            bob_bit = ideal_bob ^ flipped

            for column in (
                alice_bit,
                alice_basis,
                bob_basis,
                bob_bit,
                gate_counter,
                timestamp,
                qber,
                flipped,
            ):
                column.setflags(write=False)
            # All columns share the generated grid. Validate external data at construction.
            timing = ClickTiming(gate_counter, timestamp, _validate=False)
            alice = ClickBatch(
                batch_index,
                start_time,
                arrival_time,
                timing,
                alice_bit,
                alice_basis,
                _validate=False,
            )
            bob = ClickBatch(
                batch_index, start_time, arrival_time, timing, bob_bit, bob_basis, _validate=False
            )
            yield SimulatedBatch(alice, bob, SimulatorGroundTruth(qber, flipped))

            base_gc = next_gc
            batch_index += 1
