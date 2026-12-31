"""Precomputed per-instance foreground, hand and tool masks."""

from cutbase import D, np


def path_mask(s, c, k):
    return D / "semantic" / s / c / f"{k:05}.npz"


def read_masks(s, c, k):
    with np.load(path_mask(s, c, k)) as d:
        x, y, r, b = d["roi"]
        q = d["scores"]
        idx = d["labels"]
        masks = (
            np.unpackbits(d["bits"], axis=1, count=(b - y) * (r - x)).reshape(len(q), b - y, r - x)
            if len(q)
            else np.zeros((0, b - y, r - x), np.uint8)
        )
        return (x, y, r, b), idx, q, masks
