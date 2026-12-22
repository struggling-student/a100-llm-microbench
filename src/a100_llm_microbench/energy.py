"""Energy from power samples: trapezoids, with linear interpolation at both edges of the window."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right

MAX_GAP_S = 2.0


def integrate(
    times: list[float], watts: list[float], start: float, end: float, max_gap_s: float = MAX_GAP_S
) -> tuple[float | None, str | None]:
    """Joules between `start` and `end`, or (None, reason). Nothing is ever extrapolated."""
    if end <= start:
        return None, "empty window"
    first = bisect_right(times, start) - 1  # last sample at or before the start
    last = bisect_left(times, end)  # first sample at or after the end
    if first < 0:
        return None, "no power sample before the window"
    if last >= len(times):
        return None, "no power sample after the window"
    t, w = times[first : last + 1], watts[first : last + 1]
    gap = max(b - a for a, b in itertools.pairwise(t))
    if gap > max_gap_s:
        return None, f"gap of {gap:.1f} s between power samples"

    def at(x: float, i: int) -> float:
        """Power at time x, between samples i and i + 1."""
        if t[i + 1] == t[i]:
            return w[i]
        return w[i] + (w[i + 1] - w[i]) * (x - t[i]) / (t[i + 1] - t[i])

    points = [(start, at(start, 0)), *zip(t[1:-1], w[1:-1], strict=True), (end, at(end, len(t) - 2))]
    joules = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in itertools.pairwise(points))
    return joules, None


def refresh_interval_s(times: list[float], watts: list[float]) -> float | None:
    """How often the reading can change; None if it hardly did.

    The lower quartile of the times between changes: on a steady load a healthy reading often repeats its
    value, which makes the mean too long. Pauses in sampling are left out.
    """
    intervals: list[float] = []
    changed_at = None
    for (t0, w0), (t1, w1) in itertools.pairwise(zip(times, watts, strict=True)):
        if t1 - t0 > MAX_GAP_S:
            changed_at = None
        elif w1 != w0:
            if changed_at is not None:
                intervals.append(t1 - changed_at)
            changed_at = t1
    return sorted(intervals)[len(intervals) // 4] if intervals else None


def is_stale(times: list[float], watts: list[float], before: float, start: float) -> bool:
    """True if the reading did not move between `before`, when the load changed, and `start`."""
    first, last = bisect_right(times, before) - 1, bisect_right(times, start) - 1
    return first >= 0 and last - first >= 2 and len(set(watts[first : last + 1])) == 1


def per_output_token(long_j: float, single_j: float, output_tokens: int) -> float:
    """Decode energy per token: what a PxN request costs beyond a Px1 request."""
    return (long_j - single_j) / (output_tokens - 1)
