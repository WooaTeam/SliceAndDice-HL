"""Auxiliary rigid geometry for inspection. Fruit solids come directly from the solver."""

from cutmesh import unit
from cutbase import *
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
import cv2 as cv
from timeline import translate

# material indices used by CPU and browser
SKIN, FLESH, PEEL, BANANA, WOOD, EDGE, BOWL, BLADE, HANDLE, FLOOR, GLOVE, STEM = range(12)
BOARD = 40
CUP = 41
KNIFE = 42
LEFT = 43
RIGHT = 44
TABLE = 45


def rot(theta):
    return Rotation.from_euler("z", theta, degrees=True).as_matrix()


def normals(v, f, mt):
    a, b, c = v[f].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    normal = np.empty((len(f), 3, 3))
    for m in np.unique(mt):
        mask = mt == m
        if m in (FLESH, BANANA, WOOD, FLOOR, BLADE):
            normal[mask] = unit(face[mask])[:, None]
            continue
        accum = np.zeros(v.shape, float)
        for i in range(3):
            np.add.at(accum, f[mask, i], face[mask])
        normal[mask] = unit(accum[f[mask]])
    return normal


def mesh(v, f, mat, uv=None):
    v = np.asarray(v, "d")
    f = np.asarray(f, "i")
    mt = np.broadcast_to(np.asarray(mat, "i"), (len(f),)).copy()
    coords = v if uv is None else np.asarray(uv, "d")
    return SimpleNamespace(local=v, faces=f, material=mt, texture=coords, normals=normals(v, f, mt))


def contour(w, h, r, n=14):
    r = min(w / 2 - 1.0e-5, h / 2 - 1.0e-5, r)
    parts = []
    for i, s in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        t = np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, n)
        parts.append(
            np.array(s) * ([w / 2 - r, h / 2 - r]) + r * np.stack([np.cos(t), np.sin(t)], 1)
        )
    return np.vstack(parts)


def prism(outer, low, high, mat, holes=(), side=None):
    loop = []
    sides = []
    start = 0
    for l, ring in enumerate([outer, *holes]):
        pts = np.asarray(ring, "d").copy()
        area = np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - pts[:, 1] * np.roll(pts[:, 0], -1))
        if (area < 0) ^ (l > 0):
            pts = pts[::-1]
        loop.append(pts)
        for i in range(len(pts)):
            sides.append((start + i, start + (i + 1) % len(pts)))
        start += len(pts)
    points = np.vstack(loop)
    tri = Delaunay(points).simplices
    center = points[tri].mean(1)
    keep = np.ones(len(tri), bool)
    for i, p in enumerate(loop):
        keep &= np.array(
            [(cv.pointPolygonTest(p.astype("f"), tuple(x), False) >= 0) == (i == 0) for x in center]
        )
    tri = tri[keep]
    N = len(points)
    rim = np.array([t for a, b in sides for t in [(a, b, b + N), (a, b + N, a + N)]])
    v = np.vstack([np.c_[points, np.ones(N) * h] for h in [low, high]])
    return mesh(
        v,
        np.vstack([tri + N, tri[:, ::-1], rim]),
        [mat] * (2 * len(tri)) + [side if side is not None else mat] * len(rim),
    )
