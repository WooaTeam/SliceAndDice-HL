import numpy as np
from cutbase import D


def read(s, k):
    with np.load(D / "cloud" / s / f"{k}.npz") as data:
        p = data["p"].astype(float)
        v = data["votes"]
    n = ((v % 255) > 0).sum(1)
    h = (v == 255).sum(1)
    w = np.array([0.0, 0.0, 0.007, 0.075, 0.385, 1.0])[n]
    w *= 1 + h * 0.72
    return p, w, v


def components(s, k, col=-1):
    p, w, v = read(s, k)
    for j in np.unique(v[:, col]):
        if j in (0, 255):
            continue
        mask = v[:, col] == j
        x = p[mask]
        w0 = w[mask]
        if w0.sum() < 5:
            continue
        center = w0 @ x / w0.sum()
        for _ in range(2):
            keep = np.linalg.norm(x - center, axis=1) < 132
            wt = w0 * keep
            if wt.sum() < 0.1:
                break
            center = wt @ x / wt.sum()
        if wt.sum() < 0.1:
            continue
        vals, vec = np.linalg.eigh(((x - center).T * wt) @ (x - center) / wt.sum())
        yield center, np.sqrt(np.maximum(0, vals) * 5), vec[:, 2], wt.sum(), v[mask]
