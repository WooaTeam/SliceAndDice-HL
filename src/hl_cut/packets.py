"""Back-project measured knife pixels to rays."""

import numpy as np
import cv2 as cv

cv.setNumThreads(1)


def load(p):
    with np.load(p, allow_pickle=False) as t:
        return {k: t[k] for k in t.files}


def distort(x, y, coeffs):
    a, b, c, d, e, p, q, r, s, i, j, k, l = coeffs
    z = x * x + y * y
    f = 1 + z * (a + z * (b + z * (c + z * (d + z * e))))
    return (
        x * f + (p + r * z) * (z + 2 * x * x) + (q + s * z) * 2 * x * y + i * z + j * z * z,
        y * f + (q + s * z) * (z + 2 * y * y) + (p + r * z) * 2 * x * y + k * z + l * z * z,
    )


def ray(uv, intr):
    fx, fy = intr["fxy"]
    cx, cy = intr["cxy"]
    if intr["model"] == "Gemini":
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        xy = cv.undistortPoints(np.asarray(uv, "d")[:, None], K, np.array(intr["dist"]))[:, 0]
        X = np.c_[xy, np.ones(len(xy))]
        return X / np.linalg.norm(X, axis=1)[:, None]
    u, v = ((uv - [cx, cy]) / [fx, fy]).T
    a, b = u.copy(), v.copy()
    eps = 1.0e-6
    for _ in range(8):
        x, y = distort(a, b, intr["dist"])
        x1, y1 = distort(a + eps, b, intr["dist"])
        x2, y2 = distort(a, b + eps, intr["dist"])
        A, B, C, G = (x1 - x) / eps, (x2 - x) / eps, (y1 - y) / eps, (y2 - y) / eps
        det = A * G - B * C
        a, b = a - (G * (x - u) - B * (y - v)) / det, b - (A * (y - v) - C * (x - u)) / det
    t = a * a + b * b
    xi = intr["xi"]
    z = (np.sqrt(np.maximum(1 + (1 - xi**2) * t, 0)) - xi * t) / (1 + t)
    directions = np.stack([a * (z + xi), b * (z + xi), z], axis=1)
    ok = (z > intr["zmin"]) & (np.hypot(x - u, y - v) < 0.00001)
    directions[~ok] = np.nan
    return directions
