import numpy as np
import pytest

from qkd_sim import make_qber_profile


@pytest.mark.parametrize(
    ("settings", "times", "expected"),
    [
        ({"type": "Fixed", "value": 0.02}, [0, 1], [0.02, 0.02]),
        ({"type": "Drift", "initial": 0.1, "slope_per_s": 0.5}, [0, 1, 3], [0.1, 0.6, 1]),
        ({"type": "Drift", "initial": 0.1, "slope_per_s": -0.5}, [0, 1], [0.1, 0]),
        (
            {"type": "Sinusoidal", "mean": 0.5, "amplitude": 0.2, "period_s": 4},
            [0, 1, 2, 3, 4],
            [0.5, 0.7, 0.5, 0.3, 0.5],
        ),
        (
            {"type": "Burst", "baseline": 0.02, "peak": 0.14, "start_s": 2, "duration_s": 1},
            [0, 1.99, 2, 2.99, 3],
            [0.02, 0.02, 0.14, 0.14, 0.02],
        ),
        (
            {"type": "Burst", "baseline": 0.02, "peak": 0.14, "start_s": 0.1, "duration_s": 0.2},
            [0.099, 0.1, np.nextafter(0.3, 0), 0.3],
            [0.02, 0.14, 0.14, 0.02],
        ),
        ({"type": "Step", "before": 0.02, "after": 0.1, "at_s": 2}, [1.99, 2, 3], [0.02, 0.1, 0.1]),
    ],
)
def test_deterministic_profiles(settings, times, expected):
    profile = make_qber_profile(settings)
    np.testing.assert_allclose(profile(times), expected)
    assert profile(times[0]) == pytest.approx(expected[0])


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "Uniform", "min": 0.1, "max": 0.9},
        {"type": "Gaussian", "mean": 0.5, "std_dev": 0.1},
    ],
)
def test_stochastic_profiles_are_constant_in_each_interval_and_order_independent(parameters):
    settings = {**parameters, "update_interval_s": 0.1}
    profile = make_qber_profile(settings, seed=9)
    times = np.array([0.0, 0.09, 0.1, 0.19, np.nextafter(0.3, 0), 0.3, 0.39, 100.1])
    values = profile(times)
    assert values[0] == values[1] != values[2] == values[3]
    assert values[4] != values[5] == values[6]
    assert np.all((0 <= values) & (values <= 1))
    another = make_qber_profile(settings, seed=9)
    np.testing.assert_array_equal(values, [another(t) for t in reversed(times)][::-1])
    np.testing.assert_array_equal(values, another(times))
    assert not np.array_equal(values, make_qber_profile(settings, seed=10)(times))
    assert profile(np.empty((0, 2))).shape == (0, 2)


@pytest.mark.parametrize(
    ("settings", "value"),
    [
        ({"type": "Uniform", "min": 0.1, "max": 0.1, "update_interval_s": 1}, 0.1),
        ({"type": "Gaussian", "mean": 0.3, "std_dev": 0, "update_interval_s": 1}, 0.3),
    ],
)
def test_constant_stochastic_profiles(settings, value):
    np.testing.assert_array_equal(make_qber_profile(settings)([0, 1, 2]), [value] * 3)


def test_gaussian_clipping():
    profile = make_qber_profile(
        {"type": "Gaussian", "mean": 0.5, "std_dev": 3, "update_interval_s": 1}
    )
    values = profile(np.arange(100))
    assert values.min() == 0
    assert values.max() == 1


def test_csv_is_right_continuous_and_holds_first_and_last_sample(tmp_path):
    path = tmp_path / "qber.csv"
    path.write_text("time_s,qber\n1,0.02\n2,0.1\n4,0.05\n")
    profile = make_qber_profile({"type": "CSV", "file": path.name}, base_dir=tmp_path)
    np.testing.assert_array_equal(
        profile([0, 1, 1.9, 2, 3, 4, 20]), [0.02, 0.02, 0.02, 0.1, 0.1, 0.05, 0.05]
    )


@pytest.mark.parametrize("rows", ["", "1,0.2\n1,0.3\n", "1,1.1\n", "1,nan\n", "1,0.2,extra\n"])
def test_invalid_csv(rows, tmp_path):
    path = tmp_path / "qber.csv"
    path.write_text("time_s,qber\n" + rows)
    with pytest.raises(ValueError):
        make_qber_profile({"type": "CSV", "file": path.name}, base_dir=tmp_path)


@pytest.mark.parametrize("time", [-1, np.inf, np.nan])
def test_invalid_timestamp(time):
    with pytest.raises(ValueError):
        make_qber_profile({"type": "Fixed", "value": 0.1})(time)
