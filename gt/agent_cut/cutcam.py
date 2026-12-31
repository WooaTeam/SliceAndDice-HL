"""Cutting bench. T maps millimetres in the static work frame into OpenCV camera axes."""

from cutbase import D, fixed, gem, load, config
from calibrate import cam
import numpy as np
from functools import lru_cache
from scipy.spatial.transform import Rotation, Slerp
import os


def marker(s):
    return np.asarray(config(s)["world_to_printed"], float)


@lru_cache(50)
def stream(s, c):
    data = np.load(D / "board" / s / (c + ".npz"))
    if c in fixed:
        T = data["stationary"][None].copy()
        first = 0
    else:
        T = data["T"].copy()
        quality = data["quality"]
        first = int(data["keys"][0])
        ok = np.isfinite(T).all(axis=(1, 2)) & (quality > 0.65)
        g = np.flatnonzero(ok)
        bad = np.flatnonzero(~ok)
        if len(bad):
            T[bad, :3, :3] = Slerp(g, Rotation.from_matrix(T[g, :3, :3]))(
                bad.clip(g.min(), g.max())
            ).as_matrix()
            for j in range(3):
                T[bad, j, 3] = np.interp(bad, g, T[g, j, 3])
            T[bad, 3] = [0, 0, 0, 1]
    T[:, :3, 3] *= 1000
    return T @ marker(s), first


def rawpose(s, c, k):
    T, i = stream(s, c)
    return T[0] if c in fixed else T[k - i]


@lru_cache(40)
def refined(s, c):
    f = D / "poses" / s / (c + ".npz")
    if not f.exists() or os.getenv("CUT_RAWPOSE"):
        return
    d = np.load(f)
    return d["T"], int(d["keys"][0])


def pose(s, c, k):
    r = refined(s, c)
    if r is None:
        return rawpose(s, c, k)
    T, i = r
    return T[0] if c in fixed else T[k - i]


def project(s, c, k, xyz):
    T = pose(s, c, k)
    return cam(s, c).project(np.asarray(xyz) @ T[:3, :3].T + T[:3, 3])


def ray(s, c, k, uv):
    T = pose(s, c, k)
    return -T[:3, 3] @ T[:3, :3], cam(s, c).rays(uv) @ T[:3, :3]


def unproject(s, c, k, uv, z=0):
    eye, r = ray(s, c, k, uv)
    return eye + r * ((np.asarray(z) - eye[2]) / r[..., 2])[..., None]


def cloud(s, c, k):
    m = cam(s, c)
    d = m.d
    dep = np.load(D / "inputs" / s / c / "depth" / f"{k:05}.npy")
    fx, fy, cx, cy = d[17:21]
    y, x = np.nonzero((dep > 80) & (dep < 3000))
    z = dep[y, x]
    Q = (
        np.column_stack(((x - cx) * z / fx, (y - cy) * z / fy, z))
        @ np.array(d[2:11]).reshape(3, 3).T
        + d[11:14]
    )
    T = pose(s, c, k)
    return (Q - T[:3, 3]) @ T[:3, :3], m.project(Q)


def triangulate(s, k, observations):
    A = []
    b = []
    for c, uv in observations.items():
        o, d = ray(s, c, k, uv)
        M = np.eye(3) - np.outer(d, d)
        A.extend(M)
        b.extend(M @ o)
    return np.linalg.lstsq(A, b, rcond=None)[0]
