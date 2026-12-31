"""Wearable geometry. Pixel centers at integer indices, metres, T maps board->camera."""

import os, json
from pathlib import Path

R = Path(os.environ["D"])
import numpy as np, cv2 as cv
from functools import lru_cache
from scipy.spatial.transform import Rotation

cv.setNumThreads(1)
BOARD = np.array([(x * 0.015, y * 0.015, 0.0) for y in range(1, 9) for x in range(1, 12)])
BC = np.array([0.09, 0.0675, 0.0])


def norm(x):
    return np.linalg.norm(x, axis=-1)


def unit(x):
    return x / np.maximum(1e-12, norm(x))[..., None]


def tf(T, x):
    return np.asarray(x) @ T[:3, :3].T + T[:3, 3]


def inv(T):
    M = np.eye(4)
    M[:3, :3] = T[:3, :3].T
    M[:3, 3] = -T[:3, 3] @ T[:3, :3]
    return M


def pose(r, t):
    T = np.eye(4)
    T[:3, :3] = cv.Rodrigues(np.ravel(r))[0] if np.size(r) == 3 else r
    T[:3, 3] = np.ravel(t)
    return T


def tangent(z):
    z = unit(z)
    x = unit(np.cross([0, 1.0, 0], z))
    return np.array([x, np.cross(z, x), z])


def path(s, c, k):
    return R / "inputs" / s / c / "rgb" / f"{k:05}.jpg"


def image(s, c, k):
    return cv.imread(str(path(s, c, k)))


def save(f, **data):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(f)


def distort(a, b, lens):
    q = a * a + b * b
    k1, k2, k3, k4, k5, p1, p2, p3, p4, s1, s2, s3, s4 = lens[11:24]
    radial = 1 + q * (k1 + q * (k2 + q * (k3 + q * (k4 + q * k5))))
    p = p1 + p3 * q
    t = p2 + p4 * q
    return (
        a * radial + p * (q + 2 * a * a) + 2 * t * a * b + s1 * q + s3 * q * q,
        b * radial + t * (q + 2 * b * b) + 2 * p * a * b + s2 * q + s4 * q * q,
    )


class Camera:
    def __init__(self, s, c):
        data = json.loads((R / "inputs" / s / c / "intrinsics.json").read_text())
        self.c = c
        self.s = s
        self.x6 = c != "WG"
        if self.x6:
            p = self.p = np.array(data["lens"])
            i = data["idx"]
            self.w, self.h = 1920, 1920
            self.fxy = np.array([p[1] * 1920 / (p[24] / 2), p[2] * 1920 / p[25]])
            self.cxy = np.array([(p[3] - i * p[24] / 2) * 1920 / (p[24] / 2), p[4] * 1920 / p[25]])
            self.f = self.fxy.mean() / (1 + p[0])
            self.zmin = np.cos(np.radians(p[26] / 2))
        else:
            q = data["rgb"]
            self.d = data["depth"]
            self.w, self.h = q[14:16]
            self.K = np.eye(3)
            self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2] = q[17:21]
            self.D = np.array(q[21:29])[[0, 1, 6, 7, 2, 3, 4, 5]]
            self.f = self.K[0, 0]

    def rays(self, uv):
        u = np.asarray(uv, "d")
        shape = u.shape[:-1] + (3,)
        if not u.size:
            return np.empty(shape)
        if not self.x6:
            out = cv.undistortPoints(u.reshape(-1, 1, 2).copy(), self.K, self.D).reshape(-1, 2)
            return unit(np.column_stack([out, np.ones(len(out))])).reshape(shape)
        p = self.p
        u, v = ((u.reshape(-1, 2) - self.cxy) / self.fxy).T
        a, b = u.copy(), v.copy()
        for _ in range(7):
            x, y = distort(a, b, p)
            x1, y1 = distort(a + 1e-6, b, p)
            x2, y2 = distort(a, b + 1e-6, p)
            A, B, C, D = (x1 - x) * 1e6, (x2 - x) * 1e6, (y1 - y) * 1e6, (y2 - y) * 1e6
            det = A * D - B * C
            a, b = a - (D * (x - u) - B * (y - v)) / det, b - (A * (y - v) - C * (x - u)) / det
        q = a * a + b * b
        xi = p[0]
        z = (np.sqrt(np.maximum(1 + (1 - xi**2) * q, 0)) - xi * q) / (1 + q)
        return np.stack([a * (z + xi), b * (z + xi), z], axis=1).reshape(shape)

    def project(self, x):
        x = np.asarray(x)
        shape = x.shape[:-1] + (2,)
        if not x.size:
            return np.empty(shape)
        if not self.x6:
            a, b, c = x.reshape(-1, 3).T
            a = a / c
            b = b / c
            r = a * a + b * b
            k1, k2, p1, p2, k3, k4, k5, k6 = self.D
            rad = (1 + r * (k1 + r * (k2 + r * k3))) / (1 + r * (k4 + r * (k5 + r * k6)))
            return np.column_stack(
                (
                    (a * rad + p1 * 2 * a * b + p2 * (r + 2 * a * a)) * self.K[0, 0] + self.K[0, 2],
                    (b * rad + p1 * (r + 2 * b * b) + p2 * 2 * a * b) * self.K[1, 1] + self.K[1, 2],
                )
            ).reshape(shape)
        p = self.p
        xx = x.reshape(-1, 3)
        a, b = (xx[:, :2] / np.maximum(1e-10, xx[:, 2] + p[0] * norm(xx))[:, None]).T
        return (np.column_stack(distort(a, b, p)) * self.fxy + self.cxy).reshape(shape)

    def tangent_view(self, center, fov, n):
        B = tangent(self.rays(np.asarray(center)))
        f = n / (2 * np.tan(np.radians(fov / 2)))
        y, x = np.indices((n, n), dtype="f")
        xyz = np.stack(
            ((x - (n - 1) * 0.5) / f, (y - (n - 1) * 0.5) / f, np.ones_like(x)), axis=-1
        ) @ B.astype("f")
        uv = self.project(xyz).astype("f")
        if self.x6:
            uv[xyz[:, :, 2] < self.zmin * norm(xyz)] = -1e4
        else:
            uv[xyz[:, :, 2] < 0.35] = -1e4
        return cv.convertMaps(uv, None, cv.CV_16SC2), B, f


@lru_cache(60)
def cam(s, c):
    return Camera(s, c)


class Masks:
    """Read one mask stream. IDs are only valid inside a single view."""

    def __init__(self, s, c, kind):
        q = np.load(R / "masks" / s / c / (kind + ".npz"))
        self.roi = q["roi"]
        self.ids = q["ids"]
        self.idx = q["idx"]
        self.bits = q["bits"]
        self.labels = str(q["label"]).split("|")
        self.wh = (cam(s, c).w, cam(s, c).h)

    def at(self, k):
        x, y, r, b = self.roi
        for j in np.flatnonzero(self.idx == k):
            m = np.zeros(self.wh[::-1], "u1")
            m[y:b, x:r] = np.unpackbits(self.bits[j], count=(r - x) * (b - y)).reshape(b - y, r - x)
            yield int(self.ids[j]), m

    def union(self, k):
        m = np.zeros(self.wh[::-1], "u1")
        for _, a in self.at(k):
            m |= a
        return m
