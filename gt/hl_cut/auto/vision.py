"""Score particles on RGB foreground, occlusion and the five depth cameras."""

import ctypes as ct, subprocess, hashlib, os
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2 as cv
from cutbase import D, gem
from raster import CameraView
from surfaces import bias_stats, depth_pic


@lru_cache(1)
def lib():
    src = Path(__file__).with_name("ray_score.cpp")
    flags = ["-fopenmp"] if os.getenv("CUT_PARALLEL_POSES") == "1" else []
    dest = (
        D
        / "cache"
        / (
            "likelihood_"
            + ("omp_" if flags else "")
            + hashlib.sha256(src.read_bytes()).hexdigest()[:12]
            + ".so"
        )
    )
    if not dest.exists():
        part = dest.with_suffix(".so." + str(os.getpid()))
        subprocess.run(
            [
                "g++",
                "-shared",
                "-fPIC",
                "-march=native",
                "-O3",
                "-ffast-math",
                *flags,
                str(src),
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(dest)
    dll = ct.CDLL(str(dest))
    f = dll.likelihood
    f.dll = dll
    f.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 7
    f.restype = None
    return f


def shell(m):
    if hasattr(m, "samples"):
        return m.samples
    a, b, c = m.local[m.faces].transpose(1, 0, 2)
    norm = np.cross(b - a, c - a)
    area = np.linalg.norm(norm, axis=1)
    norm /= area[:, None]
    u = np.arange(124) + 0.5
    ix = np.searchsorted(np.cumsum(area), u / len(u) * area.sum())
    t = (u * 0.618034) % 1
    h = np.sqrt((u * 0.7548776) % 1)
    pts = (1 - h[:, None]) * a[ix] + (h * (1 - t))[:, None] * b[ix] + (h * t)[:, None] * c[ix]
    m.samples = np.ascontiguousarray(np.c_[pts, norm[ix], m.material[ix] > 0], dtype=np.float32)
    return m.samples


class Frame:
    def __init__(self, obs, s, k, i, kind):
        self.apple = kind == "apple"
        self.labels = obs["masks"][i]
        self.cams = []
        self.depth = []
        assert len(gem) == 5
        for j, c in enumerate(gem):
            v = CameraView(s, c, k, True)
            z = depth_pic(s, c, k)
            self.depth.append(np.zeros((v.h, v.w), "u2") if z is None else z)
            self.cams.append(
                np.r_[
                    obs["transforms"][i, j, :3].ravel(),
                    obs["fxy"][j] / 4,
                    obs["cxy"][j] / 4,
                    obs["dist"][j, :5],
                    v.T[:3].ravel(),
                    v.f,
                    v.cx,
                    obs["centers"][i, j],
                    bias_stats(s, c)[0],
                    float(obs["usable"][i, j]),
                ]
            )
        self.depth = np.ascontiguousarray(self.depth, dtype="u2")
        self.cams = np.ascontiguousarray(self.cams, dtype="f")
        assert self.cams.shape == (5, 42)
        self.color = np.zeros_like(self.labels[0])
        if self.apple:
            rgb = cv.imread(str(D / "inputs" / s / "WG" / "rgb" / f"{k:05d}.jpg"))[::4, ::4].astype(
                "i"
            )
            b, g, r = rgb.transpose(2, 0, 1)
            self.color[(r - g > 53) & (r > 90)] = 1
            self.color[(r - g < 36) & (g > 120)] = 2

    def score(self, m, pose):
        pose = np.ascontiguousarray(pose[:, :3], dtype="f")
        data = shell(m)
        out = np.empty(len(pose), "f")
        lib()(
            len(pose),
            len(data),
            *self.labels.shape[1:][::-1],
            *self.depth.shape[1:][::-1],
            int(self.apple),
            *[
                q.ctypes.data
                for q in (pose, data, self.cams, self.labels, self.depth, self.color, out)
            ],
        )
        return out.astype(float)
