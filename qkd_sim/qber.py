"""QBER probabilities indexed by simulation time in seconds."""

import csv
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite, tau
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class QberProfile:
    """Evaluate one configured probability law at a scalar or array of times."""

    _evaluate: Callable[[FloatArray], FloatArray]

    def __call__(self, time_s: ArrayLike) -> float | FloatArray:
        times = np.asarray(time_s, dtype=np.float64)
        if not np.all(np.isfinite(times) & (times >= 0)):
            raise ValueError("QBER timestamps must be finite and non-negative")
        values = np.clip(self._evaluate(times), 0.0, 1.0)
        return float(values) if times.ndim == 0 else values


def _read_trace(path: Path) -> tuple[FloatArray, FloatArray]:
    """Load a zero-order-hold trace with strictly increasing timestamps."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != ["time_s", "qber"]:
            raise ValueError("QBER CSV header must be time_s,qber")
        rows = []
        for row in reader:
            if row:
                if len(row) != 2:
                    raise ValueError("Each QBER CSV row must contain time_s and qber")
                rows.append((float(row[0]), float(row[1])))
    if not rows:
        raise ValueError("QBER CSV requires at least one sample")
    times, values = np.asarray(rows, dtype=np.float64).T
    if not np.all(np.isfinite(times) & (times >= 0)) or not np.all(np.diff(times) > 0):
        raise ValueError("QBER CSV timestamps must be finite, non-negative and strictly increasing")
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("QBER CSV probabilities must be in [0, 1]")
    return times, values


def _interval_profile(
    interval_s: float,
    seed: np.random.SeedSequence,
    draw: Callable[[np.random.Generator], float],
) -> QberProfile:
    exact_interval = Fraction(str(interval_s))

    @lru_cache(maxsize=256)
    def sample(index: int) -> float:
        sequence = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, index))
        return draw(np.random.default_rng(sequence))

    def evaluate(times: FloatArray) -> FloatArray:
        flat_times = times.ravel()
        with np.errstate(over="ignore"):
            intervals = flat_times / interval_s
        # Resolve near-integer ratios using the decimal timestamp and interval.
        # This keeps 0.3 in interval 3 of a 0.1 s schedule and its predecessor in 2.
        safe_ratio = np.minimum(intervals, 2.0**52)
        nearest = np.rint(safe_ratio)
        exact = (safe_ratio >= 2.0**52) | (np.abs(safe_ratio - nearest) <= 2 * np.spacing(nearest))
        regular_indices, inverse = np.unique(np.floor(intervals[~exact]), return_inverse=True)
        regular_values = np.fromiter((sample(int(i)) for i in regular_indices), dtype=np.float64)
        values = np.empty_like(flat_times)
        values[~exact] = regular_values[inverse]
        boundary_times, inverse = np.unique(flat_times[exact], return_inverse=True)
        boundary_values = np.fromiter(
            (sample(Fraction(str(t)) // exact_interval) for t in boundary_times),
            dtype=np.float64,
        )
        values[exact] = boundary_values[inverse]
        return values.reshape(times.shape)

    return QberProfile(evaluate)


def make_qber_profile(
    settings: Mapping[str, object],
    *,
    seed: int | np.random.SeedSequence = 0,
    base_dir: Path = Path("."),
) -> QberProfile:
    """Build a profile from a JSON-style configuration object."""
    if not isinstance(settings, Mapping):
        raise ValueError("qber_profile must be an object")
    kind = settings.get("type")
    if not isinstance(kind, str):
        raise ValueError("qber_profile.type must name a profile")
    schemas = {
        "fixed": {"value"},
        "uniform": {"min", "max", "update_interval_s"},
        "gaussian": {"mean", "std_dev", "update_interval_s"},
        "drift": {"initial", "slope_per_s"},
        "sinusoidal": {"mean", "amplitude", "period_s"},
        "burst": {"baseline", "peak", "start_s", "duration_s"},
        "step": {"before", "after", "at_s"},
        "csv": {"file"},
    }
    kind = kind.lower()
    if kind not in schemas:
        raise ValueError(f"Unknown QBER profile type: {kind}")
    if settings.keys() - {"type"} != schemas[kind]:
        raise ValueError(f"{kind} QBER profile requires fields {', '.join(sorted(schemas[kind]))}")

    def number(name: str, low: float = -np.inf, high: float = np.inf) -> float:
        value = settings[name]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not low <= value <= high
            or not isfinite(value)
        ):
            raise ValueError(f"Invalid {kind} QBER field: {name}")
        return float(value)

    def probability(name: str) -> float:
        return number(name, 0, 1)

    def positive(name: str) -> float:
        value = number(name, 0)
        if value == 0:
            raise ValueError(f"{kind} QBER field {name} must be positive")
        return value

    match kind:
        case "fixed":
            value = probability("value")
            return QberProfile(lambda times: np.full_like(times, value))
        case "uniform" | "gaussian":
            interval = positive("update_interval_s")
            sequence = (
                seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
            )
            if kind == "uniform":
                low = probability("min")
                high = number("max", low, 1)
                return _interval_profile(interval, sequence, lambda rng: rng.uniform(low, high))
            mean = probability("mean")
            std_dev = number("std_dev", 0)
            return _interval_profile(interval, sequence, lambda rng: rng.normal(mean, std_dev))
        case "drift":
            initial = probability("initial")
            slope = number("slope_per_s")

            def drift(times: FloatArray) -> FloatArray:
                with np.errstate(over="ignore"):
                    return initial + slope * times

            return QberProfile(drift)
        case "sinusoidal":
            mean = probability("mean")
            amplitude = probability("amplitude")
            period = positive("period_s")
            return QberProfile(
                lambda times: mean + amplitude * np.sin(tau * (times % period / period))
            )
        case "burst":
            baseline = probability("baseline")
            peak = probability("peak")
            start = number("start_s", 0)
            duration = positive("duration_s")
            end = start + duration
            if isfinite(end):
                end = float(Fraction(str(start)) + Fraction(str(duration)))
            return QberProfile(
                lambda times: np.where((times >= start) & (times < end), peak, baseline)
            )
        case "step":
            before = probability("before")
            after = probability("after")
            at = number("at_s", 0)
            return QberProfile(lambda times: np.where(times < at, before, after))
        case "csv":
            filename = settings["file"]
            if not isinstance(filename, str) or not filename:
                raise ValueError("CSV QBER profile requires a file path")
            times, values = _read_trace(base_dir / filename)
            return QberProfile(
                lambda query: values[np.maximum(0, np.searchsorted(times, query, side="right") - 1)]
            )
    raise AssertionError("Missing QBER profile implementation")
