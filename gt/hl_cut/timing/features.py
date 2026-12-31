"""Local hand, tool and fruit evidence in the board coordinate frame (mm)."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .observe import FRUIT, HAND, KNIFE, STEP

GRIP = [3, 4, 5, 8, 10, 12]


def palms(stream):
    """Interpolate for locating search regions only. Report gaps separately."""
    centers = stream["hands"][:, :, GRIP].mean(2)
    gaps = np.full(centers.shape[:2], np.inf)
    for j in range(2):
        valid = np.isfinite(centers[:, j]).all(axis=1)
        ids = np.flatnonzero(valid)
        if not len(ids):
            centers[:, j] = 0.0
            continue
        for c in range(3):
            centers[:, j, c] = np.interp(np.arange(len(valid)), ids, centers[ids, j, c])
        gaps[:, j] = distance_transform_edt(~valid)
    return centers, gaps


def project(stream, i, points):
    """Project into downsampled Gemini masks with Brown-Conrady distortion."""
    t = stream["transforms"][i]
    x, y, z = np.einsum("vij,nj->ivn", t[:, :3, :3], points) + t[:, :3, 3].T[:, :, None]
    x, y = x / np.maximum(z, 1.0), y / np.maximum(z, 1.0)
    r = x * x + y * y
    a, b, c, d, e = stream["dist"][:, :5].T[:, :, None]
    scale = 1 + r * (a + r * (b + e * r))
    xy = np.stack(
        [
            x * scale + 2 * c * x * y + d * (r + 2 * x * x),
            y * scale + 2 * d * x * y + c * (r + 2 * y * y),
        ]
    )
    uv = xy * stream["fxy"].T[:, :, None] + stream["cxy"].T[:, :, None]
    u, v = np.rint(np.nan_to_num(uv / STEP).clip(-1e6, 1e6)).astype(int)
    masks = stream["masks"][i]
    ok = (
        (u >= 0)
        & (u < masks.shape[2])
        & (v >= 0)
        & (v < masks.shape[1])
        & (z > 0)
        & stream["usable"][i, :, None]
    )
    pixels = masks[
        np.arange(len(t))[:, None], v.clip(0, masks.shape[1] - 1), u.clip(0, masks.shape[2] - 1)
    ]
    return np.where(ok, pixels, 0)


def _grid(x, y, z, step):
    return np.mgrid[-x : x + 0.1 : step, -y : y + 0.1 : step, -z : z + 0.1 : step].reshape(3, -1).T


def extract(stream, tool_hand=1):
    """Sample a small visual hull by each grip and the space between hands."""
    if tool_hand not in (0, 1):
        raise ValueError("tool_hand must be 0 (left) or 1 (right)")
    h, gaps = palms(stream)
    if tool_hand == 0:
        h, gaps = h[:, ::-1], gaps[:, ::-1]
    palm = _grid(64, 64, 80, 8)
    volume = _grid(120, 120, 80, 10)
    prior = np.exp(-0.5 * ((palm[:, :2] / 34) ** 2).sum(1) - 0.5 * (palm[:, 2] / 60) ** 2)
    z = h[:, 1, 2].copy()
    fruit = np.zeros(len(h))
    knives = np.zeros(len(h))
    for i, (hold, grip) in enumerate(h):
        if gaps[i].max() > 8 or not stream["usable"][i].any():
            continue
        target = (hold + grip) / 2
        target[2] = 60.0
        labels = project(stream, i, np.vstack([palm + grip, volume + target]))
        # Higher powers reward consistent foreground support across views.
        hand = ((labels[:, : len(palm)] & HAND) != 0).mean(0) ** 6 * prior
        hand[palm[:, 2] + grip[2] < 0] = 0.0
        if hand.sum() > 1e-8:
            z[i] += 0.5 * np.average(palm[:, 2], weights=hand)
        around = labels[:, len(palm) :]
        votes = ((around & FRUIT) != 0).mean(0) ** 4
        fruit[i] = votes[volume[:, 2] >= -60].sum()
        knives[i] = ((around & KNIFE) != 0).any(1).sum()
    return dict(keys=stream["keys"], hands=h, gaps=gaps, z=z, fruit=fruit, knives=knives)
