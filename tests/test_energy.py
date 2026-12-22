"""Energy, checked against sums done by hand."""

import pytest

from a100_llm_microbench.energy import integrate, longest_unchanged_s, per_output_token, refresh_interval_s


def test_constant_power():
    assert integrate([0, 1, 2, 3], [100] * 4, 0.5, 2.5) == (pytest.approx(200), None)


def test_ramp_with_edges_between_samples():
    # Power equals 100 t, so the integral from 0.5 to 2.25 is 50 (2.25^2 - 0.5^2) = 240.625.
    assert integrate([0, 1, 2, 3], [0, 100, 200, 300], 0.5, 2.25)[0] == pytest.approx(240.625)


def test_window_inside_one_interval():
    assert integrate([0, 1], [100, 200], 0.25, 0.75)[0] == pytest.approx(75)


def test_window_edges_on_samples():
    assert integrate([0, 1, 2], [100, 300, 100], 0, 2)[0] == pytest.approx(400)


@pytest.mark.parametrize(
    ("start", "end", "reason"),
    [(-1, 1, "before the window"), (1, 9, "after the window"), (1, 6.5, "gap of 3.0 s"), (2, 2, "empty")],
)
def test_never_extrapolates(start, end, reason):
    joules, why = integrate([0, 1, 2, 5, 6, 7], [100] * 6, start, end)
    assert joules is None
    assert reason in why


def test_no_samples():
    assert integrate([], [], 0, 1)[0] is None


def test_a_gap_outside_the_window_does_not_matter():
    assert integrate([0, 1, 2, 5], [100] * 4, 0.5, 1.5)[0] == pytest.approx(100)


def test_refresh_interval():
    times = [0, 0.5, 1, 1.5, 2, 2.5, 3]
    assert refresh_interval_s(times, [1, 1, 2, 2, 3, 3, 4]) == pytest.approx(1.0)
    assert refresh_interval_s(times, [1] * 7) is None


def test_refresh_interval_leaves_out_a_pause():
    # Changes every second, then 14 hours without samples, then changes every second again.
    times = [0, 1, 2, 3, 50000, 50001, 50002, 50003]
    assert refresh_interval_s(times, [1, 2, 3, 4, 9, 8, 7, 6]) == pytest.approx(1.0)


def test_longest_unchanged():
    times, watts = [0, 1, 2, 3, 4, 5], [1, 2, 2, 2, 3, 3]
    assert longest_unchanged_s(times, watts, 0.5, 5.5) == pytest.approx(3.5)
    assert longest_unchanged_s([0, 1, 2], [7, 7, 7], 0, 2) == pytest.approx(2)


def test_per_output_token():
    assert per_output_token(1000, 100, 10) == pytest.approx(100)
