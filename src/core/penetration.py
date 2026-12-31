"""A sampled signed interior field for *non-convex* fragments. Used for quality diagnostics/soft separation."""

from cutmesh import unit
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from raster import compiler
import ctypes as ct


class Interior:
    def __init__(self, m, h=0.65):
        self.h = h
        self.origin = m.local.min(0) - h * np.array([2.45217, 2.31919, 2.25301])
        dim = np.ceil((m.local.max(0) - self.origin) / h).astype(int) + 4
        W, H, D = dim
        # Each sample is inside if a +z ray has crossed more lower than upper surfaces.
        xy = np.ascontiguousarray((m.local[:, :2] - self.origin[:2]) / h, "f")
        vz = np.ascontiguousarray((m.local[:, 2] - self.origin[2]) / h, "f")
        F = np.ascontiguousarray(m.faces, "i")
        hits = np.zeros((D, H, W), "i2")
        fn = sign_kernel()
        fn(W, H, D, len(F), F.ctypes.data, xy.ctypes.data, vz.ctypes.data, hits.ctypes.data)
        occ = np.cumsum(hits, axis=0) > 0
        if abs(occ.sum() * h**3 / m.volume - 1) > 0.045:
            raise ValueError("sampled field disagrees with solid volume")
        self.field = np.maximum(0, (distance_transform_edt(occ).astype("f") - 0.48) * h)
        self.pt = surface_points(m)

    def test(self, points):
        coords = ((points - self.origin) / self.h)[:, ::-1].T
        a = map_coordinates(self.field, coords, order=1, prefilter=False)
        if not a.size or a.max() <= 0.30:
            return 0.0, None
        maximum = a.max()
        ix = np.where(a > maximum - 0.35)[0]
        loc = coords[:, ix]
        g = np.array(
            [
                (
                    map_coordinates(self.field, loc + j[:, None], order=1, prefilter=False)
                    - map_coordinates(self.field, loc - j[:, None], order=1, prefilter=False)
                ).mean()
                for j in np.eye(3)
            ]
        )[::-1]
        return float(maximum), unit(g)


def surface_points(mesh):
    A, B, C = mesh.local[mesh.faces].transpose(1, 0, 2)
    long = (
        (np.linalg.norm(A - B, axis=1) > 4)
        | (np.linalg.norm(A - C, axis=1) > 4)
        | (np.linalg.norm(B - C, axis=1) > 4)
    )
    A, B, C = A[long], B[long], C[long]
    extra = np.vstack([mesh.local, (A + B + C) / 3, (A + B) / 2, (A + C) / 2, (B + C) / 2])
    return np.unique(extra.round(4), axis=0)


def sign_kernel():
    fn = compiler().library.raster_sign
    fn.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 4
    fn.restype = None
    return fn


def penetration(a, A, b, B):
    for m in (a, b):
        if not hasattr(m, "_interior"):
            m._interior = Interior(m)

    def test(m, U, n, V):
        rel = (m._interior.pt @ U[:3, :3].T + (U[:3, 3] - V[:3, 3])) @ V[:3, :3]
        d, g = n._interior.test(rel)
        if g is None:
            return 0.0, None
        return d, V[:3, :3] @ g

    x, u = test(a, A, b, B)
    y, v = test(b, B, a, A)
    if max(x, y) < 0.3:
        return 10.0, None
    n = u if x > y else -v
    if np.linalg.norm(n) < 0.8:
        n = unit(B[:3, 3] - A[:3, 3])
    return -float(max(x, y)), n
