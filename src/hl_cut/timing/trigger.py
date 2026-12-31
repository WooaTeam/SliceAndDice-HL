"""Offline detection on 10 Hz observations, with confirmation on either release path."""

import numpy as np
from scipy.signal import find_peaks

from .detector import _length, _mean, _sat, _window, evidence
from .features import extract as _extract


def features_for_detection(stream, tool_hand=1):
    """Scale view counts to the five-camera model when some views are absent."""
    f = _extract(stream, tool_hand)
    observed = stream["usable"].sum(1)
    scale = np.where(observed >= 3, 1.0 / np.maximum(observed, 1), 0.0)
    f["fruit"] *= (scale * stream["usable"].shape[1]) ** 4
    f["knives"] *= 5 * scale
    f["observed"] = observed
    return f


def scores(features):
    """A short hidden-blade stroke can end without much lateral hand separation."""
    state = evidence(features)
    h, gaps, z, count = (features[k] for k in ("hands", "gaps", "z", "knives"))
    # Loss of sight counts only during a plunge, followed by a prompt lift.
    # Require the object, support hand and knife to have been observed nearby.
    low = _mean(z, 0, 2)
    plunge = _mean(z, -3, -1) - low
    lift = _window(z, 2, 7).max(0) - low
    hidden = _mean(count, -4, -1) - _mean(count, 0, 2)
    hold = _length(_mean(h[:, 0], -2, 0) - _mean(h[:, 0], -6, -4))
    grip = _length(_mean(h[:, 1, :2], -2, 0) - _mean(h[:, 1, :2], -6, -4))
    still = 1 / (1 + (hold / 22) ** 2 + (grip / 50) ** 2)
    apart = _length(h[:, 0, :2] - h[:, 1, :2])
    present = _sat((5 - _mean(gaps[:, 1], -2, 2)) / 3) * _sat((6 - _mean(gaps[:, 0], -3, 2)) / 4)
    rebound = (
        np.maximum(hidden, 0.0)
        / 2
        * _sat(plunge / 12)
        * _sat(lift / 20)
        * _sat((75 - state["height"]) / 20)
        * state["fruit"]
        * _sat((190 - apart) / 50)
        * still
        * present
    )
    # Do not infer the post-contact movement by bridging a long hand dropout.
    seen = (_window(gaps, 4, 7).min(0) <= 2).all(axis=1)
    if "observed" in features:
        # A camera outage by itself must not be counted as disappearance.
        seen &= _window(features["observed"], -4, 2).min(0) >= 3
    seen[:8] = seen[-7:] = False
    opening = np.where(seen, state["score"], 0.0)
    rebound = np.where(seen, rebound, 0.0)
    state.update(
        separation=opening,
        rebound=rebound,
        hidden=hidden,
        lift=lift,
        strength=np.maximum(opening, rebound),
    )
    return state


def _align(hands, z, peak):
    # Prefer a downward step which lasts at least three samples. A 5 mm/tick
    # penalty discourages moving the transition to an unrelated sawing stroke.
    candidates = peak + np.arange(-1, 3)
    descent = z[candidates - 1] - _window(z, 0, 2)[:, candidates].max(0)
    best = candidates[np.argmax(descent - 5 * abs(candidates - peak))]
    # When the grip is already low and still, the support hand can reveal
    # when a piece actually starts moving away from the blade.
    dwell = z[peak : peak + 3]
    if dwell.mean() < 45 and np.ptp(dwell) < 5:
        hold = hands[:, 0]

        def moving(t):
            delta = hold[t : t + 2].mean(0) - hold[t - 3 : t].mean(0)
            return np.linalg.norm(delta) >= 7

        for j in range(peak, peak + 5):
            if moving(j) and moving(j + 1):
                return j
    return best


def events(features):
    keys = features["keys"]
    if not len(keys):
        return []
    if not np.all(np.diff(keys) == 1):
        raise ValueError("Expected consecutive 10 Hz keys")
    trace = scores(features)
    # Collapse repeated strokes before adjusting the time within each contact.
    ids = find_peaks(trace["strength"], height=1.0, distance=12)[0]
    proposals = []
    for i in ids:
        j = _align(features["hands"], features["z"], i)
        opening = trace["separation"][i] >= trace["rebound"][i]
        k = int(keys[j])
        proposals.append(
            dict(
                k=k,
                window=[int(min(keys[i], k - 2)), int(max(keys[i], k + 2))],
                peak=int(keys[i]),
                cue="separation" if opening else "rebound",
                strength=float(trace["strength"][i]),
                descent_mm=float(trace["drop"][i]),
                opening_mm=float(trace["opening"][i]),
                lift_mm=float(trace["lift"][i]),
                lost_views=float(trace["hidden"][i]),
            )
        )
    return proposals


def detect(stream, tool_hand=1):
    """Return transition times on a continuous stream. No event count is required."""
    return events(features_for_detection(stream, tool_hand))
