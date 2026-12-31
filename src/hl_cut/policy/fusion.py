"""Robust averaging of cutting planes across views and frames."""

import numpy as np


def combine(planes, strengths, center):
    """Sign-invariant medoid and robust local average, with d relative to center."""
    if not planes:
        return np.array([1.0, 0.0, 0.0, center[0]])
    planes = np.stack(planes)
    strengths = np.array(strengths)
    scaled = planes * [25, 25, 25, 1]
    delta = scaled[:, None] - scaled[None, :]
    opposite = scaled[:, None] + scaled[None, :]
    dist2 = np.minimum((delta**2).sum(axis=2), (opposite**2).sum(axis=2))
    proximity = 1 / (1 + dist2 / 10**2)
    i = np.argmax(proximity @ strengths)
    signs = np.where(planes[:, :3] @ planes[i, :3] >= 0, 1, -1)
    plane = (strengths * proximity[i] * signs) @ planes
    plane /= np.linalg.norm(plane[:3])
    plane[3] += plane[:3] @ center
    return plane
