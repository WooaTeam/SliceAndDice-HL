"""Offline separation detector. No labels, object tracks, fixed counts or phase knowledge."""

import numpy as np
from scipy.signal import find_peaks

from .features import extract


def _window(x, start, end):
    ids = np.arange(len(x))[None, :] + np.arange(start, end + 1)[:, None]
    return x[ids.clip(0, len(x) - 1)]


def _mean(x, start, end):
    return _window(x, start, end).mean(0)


def _sat(x):
    return np.clip(x, 0.0, 1.0)


def _length(x):
    return np.linalg.norm(x, axis=-1)


def evidence(features):
    """A pressure stroke is only a proposal. Look for release after the stroke."""
    h, gaps, z = (features[k] for k in ("hands", "gaps", "z"))
    sep = _length(h[:, 0, :2] - h[:, 1, :2])
    # Millimetres of descent, followed by an opening of the two grips.
    height = _mean(z, 0, 3)
    drop = _window(z, -8, -1).max(0) - height
    recent = _mean(z, -3, -1) - height
    opening = _mean(sep, 5, 7) - _window(sep, -1, 1).min(0)
    onset = _mean(sep, 2, 4) - _mean(sep, -1, 0)
    before = sep - _mean(sep, -4, -2)
    # The support hand should be holding the object before the split. Large
    # lateral movement while approaching the board is more likely placement.
    hold = _length(_mean(h[:, 0], -2, 0) - _mean(h[:, 0], -6, -4))
    grip = _length(_mean(h[:, 1, :2], -2, 0) - _mean(h[:, 1, :2], -6, -4))
    stationary = 1 / (1 + (hold / 22) ** 2 + (grip / 50) ** 2)
    present = _sat((5 - _mean(gaps[:, 1], -2, 2)) / 3) * _sat((6 - _mean(gaps[:, 0], -3, 2)) / 4)
    fruit = _sat(_mean(features["fruit"], -4, 3) / 25)
    blade = _sat(_mean(features["knives"], -6, 3))
    near = _sat((180 - sep) / 65) * _sat((sep - 38) / 30)
    descent = _sat((drop - 4) / 9) * _sat((78 - height) / 24) * present * near
    phase = 1 + 0.55 * np.tanh(recent / 10) + 0.5 * np.tanh(onset / 12) - 0.3 * np.tanh(before / 12)
    score = descent * stationary * _sat((opening - 7) / 15) * fruit * blade * phase
    # An offline recording needs observable pre- and post-contact motion.
    score[:8] = score[-7:] = 0.0
    return dict(
        score=score,
        drop=drop,
        opening=opening,
        height=height,
        fruit=fruit,
        blade=blade,
        down=descent * _sat(recent / 12),
    )


def peaks(features, baseline=False):
    keys = features["keys"]
    if not len(keys):
        return []
    if not np.all(np.diff(keys) == 1):
        raise ValueError("Expected consecutive 10 Hz keys")
    trace = evidence(features)
    y = trace["down" if baseline else "score"]
    ids, _ = find_peaks(y, height=0.6 if baseline else 1.0, distance=12)
    return [
        dict(
            k=int(keys[i]),
            strength=float(y[i]),
            drop_mm=float(trace["drop"][i]),
            opening_mm=float(trace["opening"][i]),
        )
        for i in ids
    ]


def detect(stream, tool_hand=1):
    """Return proposed transition keys, using both sides of the event."""
    return peaks(extract(stream, tool_hand))
