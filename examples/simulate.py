"""Run a click simulation and print offline validation statistics."""

import argparse
from pathlib import Path

import numpy as np

from qkd_sim import ChannelSimulator, SimulationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_config = Path(__file__).resolve().parents[1] / "configs" / "default.json"
    parser.add_argument("config", type=Path, nargs="?", default=default_config)
    parser.add_argument("--profile", type=Path, help="Override the QBER profile with a JSON file")
    args = parser.parse_args()
    config = SimulationConfig.from_json(args.config)
    if args.profile is not None:
        config = config.with_qber_profile(args.profile)
    channel = ChannelSimulator(config)

    batches = clicks = matched = errors = 0
    probability_sum = last_arrival = 0.0
    for batch in channel:
        alice, bob = batch.alice, batch.bob
        same_basis = alice.basis == bob.basis
        batches += 1
        clicks += alice.bit.size
        matched += int(np.count_nonzero(same_basis))
        errors += int(np.count_nonzero(same_basis & (alice.bit != bob.bit)))
        probability_sum += float(np.sum(batch.ground_truth.configured_qber[same_basis]))
        last_arrival = alice.arrival_time_s

    print(
        f"Nominal click rate: {config.pulse_rate_hz * config.detection_probability:,.2f} clicks/s"
    )
    print(f"Batch size: {config.batch_size} clicks")
    print(f"Batch pulse count: {channel.batch_pulse_count}")
    print(f"Batch duration: {channel.batch_duration_s * 1000:.8g} ms")
    print(f"GC step: {channel.gc_step}")
    print(f"Complete batches: {batches} ({clicks:,} clicks)")
    print(f"Last batch arrival: {last_arrival:.9g} s")
    if clicks:
        print(f"Matching bases (offline): {matched / clicks:.3%}")
    if matched:
        print(f"Mean configured QBER on matched bases: {probability_sum / matched:.3%}")
        print(f"Observed error fraction on matched bases (offline): {errors / matched:.3%}")


if __name__ == "__main__":
    main()
