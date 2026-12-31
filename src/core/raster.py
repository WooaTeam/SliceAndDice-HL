"""Small CPU rasterizer, mesh projection, native depth and color cameras, arbitrary orbit views."""

from cutbase import *
import ctypes as ct, subprocess
from cutcam import cam, pose
from cutmesh import unit
import cv2 as cv


@lru_cache(1)
def compiler():
    src = S / "raster.cpp"
    lib = D / "cache" / ("surface_" + hashlib.sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        temp = lib.with_suffix(".tmp%d" % os.getpid())
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(temp)], check=True
        )
        temp.replace(lib)
    dll = ct.CDLL(str(lib))
    fn = dll.draw_surface
    fn.library = dll
    ptr = ct.c_void_p
    num = ct.c_int
    fn.argtypes = [num, num, num, ptr, ptr, ptr, num, num, ptr, ptr, ptr, ptr]
    fn.restype = None
    return fn


class CameraView:
    def __init__(self, s, c, k, depth=False):
        m = cam(s, c)
        self.name = c
        self.T = pose(s, c, k).copy()
        self.native = m
        self.radial = m.x6
        self.depth = depth
        if depth:
            d = m.d
            self.w, self.h = d[14:16]
            self.f = np.array(d[17:19])
            self.cx = np.array(d[19:21])
            r = np.array(d[2:11]).reshape(3, 3)
            self.T[:3, 3] -= d[11:14]
            self.T[:3, :] = r.T @ self.T[:3, :]
        else:
            self.w = m.w
            self.h = m.h
        self.eye = -self.T[:3, 3] @ self.T[:3, :3]

    def map(self, points):
        q = np.asarray(points) @ self.T[:3, :3].T + self.T[:3, 3]
        if self.depth:
            return q[..., :2] / np.maximum(q[..., 2:], 1.0) * self.f + self.cx, q[..., 2]
        if self.radial:
            d = np.linalg.norm(q, axis=-1)
            return self.native.project(q), np.where(q[..., 2] > self.native.zmin * d, d, -1)
        return self.native.project(q), q[..., 2]

    def from_pixels(self, uv, z):
        if self.depth:
            return (
                self.eye
                + np.column_stack([(uv - self.cx) / self.f, np.ones(len(z))])
                * z[:, None]
                @ self.T[:3, :3]
            )
        r = self.native.rays(uv)
        return self.eye + r * (z if self.radial else z / r[:, 2])[:, None] @ self.T[:3, :3]


class Orbit(CameraView):
    def __init__(
        self, width, height, target=(-70, 0, 26), yaw=-20, elevation=43, span=610, radius=1020
    ):
        self.w = width
        self.h = height
        self.name = "orbit"
        self.radial = False
        self.depth = True
        self.f = np.array([width, width]) * radius / span
        self.cx = np.array([width * 0.5 - 0.5, height * 0.5 - 0.5])
        az, el = np.radians([yaw, elevation])
        d = np.array([-np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), -np.sin(el)])
        right = unit(np.cross(d, [0.0, 0.0, 1.0]))
        self.eye = np.array(target) - d * radius
        R = np.stack([right, np.cross(d, right), d])
        self.T = np.eye(4)
        self.T[:3, :3] = R
        self.T[:3, 3] = -R @ self.eye


class Buffer:
    def __init__(self, view, roi=None, bary=False, scale=1):
        self.view = view
        if roi is None:
            roi = [0, 0, view.w, view.h]
        self.roi = np.array(roi, int)
        x, y, r, b = self.roi
        self.w, self.h = int((r - x) * scale), int((b - y) * scale)
        self.scale = scale
        self.z = np.full((self.h, self.w), np.inf, "f")
        self.id = np.full((self.h, self.w), -1, "i")
        self.face = np.full_like(self.id, -1)
        self.uv = np.zeros((self.h, self.w, 2), "f") if bary else None
        self.entries = {}
        self.nf = 0

    def draw(self, j, mesh, T):
        pts = mesh.local @ T[:3, :3].T + T[:3, 3]
        pix, z = self.view.map(pts)
        return self.direct(j, mesh, T, pix, z)

    def direct(self, j, mesh, T, pix, z):
        p = np.ascontiguousarray((pix - self.roi[:2] + 0.5) * self.scale - 0.5, "f")
        z = np.ascontiguousarray(z, "f")
        faces = np.ascontiguousarray(mesh.faces, "i")
        if len(z) != len(p) or p.shape != (len(z), 2) or faces.shape[1] != 3:
            raise ValueError("shape error")
        if np.isfinite(p).all() and np.isfinite(z).all():
            compiler()(
                self.w,
                self.h,
                len(faces),
                faces.ctypes.data,
                p.ctypes.data,
                z.ctypes.data,
                int(j),
                self.nf,
                self.z.ctypes.data,
                self.id.ctypes.data,
                self.face.ctypes.data,
                self.uv.ctypes.data if self.uv is not None else None,
            )
        self.entries[j] = (self.nf, mesh, T)
        self.nf += len(faces)

    def points(self):
        y, x = np.nonzero(self.id >= 0)
        uv = (np.stack([x, y], 1) + 0.5) / self.scale - 0.5 + self.roi[:2]
        return self.view.from_pixels(uv, self.z[y, x]), (y, x)

    def populate(self, Q, k, override=None, include=None):
        for n, T in (Q.at(k) if override is None else override).items():
            if include is None or n in include:
                self.draw(Q.ids[n], Q.mesh[n], T)
        return self

    def materials(self):
        m = np.full(self.face.shape, -1, "i")
        for j, (start, mesh, T) in self.entries.items():
            ids = self.id == j
            m[ids] = mesh.material[self.face[ids] - start]
        return m
