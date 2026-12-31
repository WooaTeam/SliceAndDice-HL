"""Metric voxel observations. Each vote retains its instance index for tracking."""

from pathlib import Path
import sys
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from cutbase import gem, D, load, dump
from raster import CameraView
from semantic import read_masks


# Bounds around the calibrated cutting board in millimetres. The same box is used for all tasks.
def grid():
    return np.mgrid[-600:326:5, -275:366:5, -15:241:5].reshape(3, -1).T.copy().astype(np.int16)


def indices(view, p):
    uv, depth = view.map(p)
    x, y = np.rint(np.nan_to_num(uv, nan=-1.0).clip(-1e6, 1e6)).astype("i4").T
    return np.where(
        (depth > 0) & (x >= 0) & (y >= 0) & (x < view.w) & (y < view.h), x + y * view.w, 0
    )


def masks(s, c, k, view):
    (x, y, r, b), labels, score, raw = read_masks(s, c, k)
    z = np.zeros((view.h, view.w), "u1")
    tile = z[y:b, x:r]
    for i in np.argsort(score):
        if labels[i] >= 2:
            tile[raw[i] > 0] = 255
    for i in np.argsort(score):
        if labels[i] < 2:
            tile[raw[i] > 0] = int(i) + 1
    return z.reshape(-1)


def process(i):
    k = int(keys[i])
    pids = np.zeros(len(xyz), "u1")
    imgs = []
    for j, c in enumerate(gem[:-1]):
        m = masks(sid, c, k, CameraView(sid, c, k))
        if not valid[i, j]:
            m[:] = 0
        imgs.append(m)
        pids += (m[lookup[j]] % 255) > 0
    ix = np.flatnonzero(pids >= 1)
    v = CameraView(sid, gem[-1], k)
    last = masks(sid, gem[-1], k, v)
    if not valid[i, -1]:
        last[:] = 0
    tail = last[indices(v, xyz[ix])]
    use = pids[ix] + ((tail % 255) > 0) >= 2
    ix = ix[use]
    ids = np.stack([m[l[ix]] for m, l in zip(imgs, lookup)] + [tail[use]], axis=-1)
    nv = ((ids % 255) > 0).sum(1)
    # Retain triples or two votes supported by the head view or a hiding hand.
    keep = (nv >= 3) | ((ids[:, -1] % 255) > 0) | (ids == 255).any(1)
    np.savez(out / f"{k}.npz", p=xyz[ix[keep]], votes=ids[keep])


def main(s, jobs):
    global keys, valid, sid, xyz, lookup, out
    obs = np.load(D / "visual_input" / (s + ".npz"))
    keys = obs["keys"]
    valid = obs["usable"]
    assert np.ptp(obs["transforms"][:, :-1], axis=0).max() < 1e-6
    sid = s
    out = D / "cloud" / sid
    out.mkdir(parents=True, exist_ok=True)
    xyz = grid()
    lookup = [indices(CameraView(sid, c, int(keys[0])), xyz) for c in gem[:-1]]
    with ProcessPoolExecutor(jobs) as pool:
        for i, _ in enumerate(
            pool.map(process, [i for i, k in enumerate(keys) if not (out / f"{k}.npz").exists()])
        ):
            if i % 200 == 0:
                print(s, i)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
