"""BB84 basis reconciliation for an aligned pair of acquisition batches."""

import numpy as np

from .models import ClickBatch, ClickTiming, SiftedBatch


def sift_batch(alice: ClickBatch, bob: ClickBatch) -> SiftedBatch:
    """Sift two batches from the same session after checking exact GC alignment.

    Model Alice's authenticated basis announcement and Bob's match-mask reply
    in memory. Each party applies the public mask to its own local bit column.
    """
    alice_gc = alice.timing.gate_counter
    bob_gc = bob.timing.gate_counter
    # Mixed signed and unsigned comparisons may otherwise promote large GCs to float64.
    if alice_gc.dtype.kind != bob_gc.dtype.kind:
        aligned = np.array_equal(
            alice_gc.astype(np.uint64, copy=False), bob_gc.astype(np.uint64, copy=False)
        )
    else:
        aligned = np.array_equal(alice_gc, bob_gc)
    if not aligned:
        raise ValueError("Alice and Bob gate counters must match exactly in acquisition order")

    keep = alice.basis == bob.basis
    alice_bits = alice.bit[keep]
    bob_bits = bob.bit[keep]
    basis = alice.basis[keep]
    gate_counter = alice_gc[keep]
    alice_times = alice.timing.timestamp_s[keep]
    bob_times = bob.timing.timestamp_s[keep]
    for column in (alice_bits, bob_bits, basis, gate_counter, alice_times, bob_times):
        column.setflags(write=False)

    return SiftedBatch(
        alice_bits=alice_bits,
        bob_bits=bob_bits,
        basis=basis,
        alice_timing=ClickTiming(gate_counter, alice_times, _validate=False),
        bob_timing=ClickTiming(gate_counter, bob_times, _validate=False),
        available_time_s=max(alice.arrival_time_s, bob.arrival_time_s),
        raw_click_count=alice_gc.size,
    )
