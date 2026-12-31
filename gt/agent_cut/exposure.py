"""Exposure offsets for the registered camera model."""

from cutbase import *
from surfaces import alignment


def fit_offset(q, c):
    x = float(q.z.get("exposure_ms", {}).get(c, 0.0))
    if not np.isfinite(x) or abs(x) > 44 or (c not in tracks and x != 0):
        raise ValueError("Invalid clock")
    return x * 0.001


def fit_sample(q, k, c):
    """For a time-aware solver, do not fit one side of an event to the other side."""
    if "exposure_ms" not in q.z or c not in q.views:
        return q.at(k)
    z = (alignment(q.s, c)[k][0] + fit_offset(q, c)) * FPS
    at = q.at(z)
    return {n: T for n, T in at.items() if q.birth[n] <= k <= q.death[n]}
