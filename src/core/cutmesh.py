"""Watertight fruit solids and conservative plane subdivisions in persistent root coordinates (mm)."""

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    material: np.ndarray

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, float)
        self.faces = np.asarray(self.faces, np.int32)
        self.material = np.asarray(self.material, np.int32)
        if len(self.material) != len(self.faces):
            raise ValueError("invalid material mapping")
        self.update()

    def update(self):
        a, b, c = self.vertices[self.faces].transpose(1, 0, 2)
        d = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
        self.volume = d.sum()
        if self.volume < 0:
            self.faces = self.faces[:, [0, 2, 1]].copy()
            d = -d
            self.volume = -self.volume
        if not self.volume > 1e-7:
            raise ValueError("degenerate mesh")
        self.centroid = d @ (a + b + c) / (4 * self.volume)
        self.local = self.vertices - self.centroid

    def __getstate__(self):
        # Large SDF caches are parent-only. They are never needed in sensor workers.
        return {k: v for k, v in self.__dict__.items() if k != "_interior"}

    def check(self):
        f = self.faces
        edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).astype("i8")
        a, b = edges.T
        k = len(self.vertices)
        if not np.array_equal(np.sort(a * k + b), np.sort(b * k + a)) or len(
            np.unique(a * k + b)
        ) != len(a):
            raise ValueError("not a closed oriented 2-manifold")
        if len(self.vertices) - len(edges) // 2 + len(f) != 2:
            raise ValueError("not a single genus-zero component")
        a, b, c = self.vertices[f].transpose(1, 0, 2)
        if np.linalg.norm(np.cross(b - a, c - a), axis=-1).min() < 1e-10:
            raise ValueError("degenerate face")
        return True

    @property
    def bounds(self):
        return np.array([self.vertices.min(0), self.vertices.max(0)])


def loft(rings, start, end):
    n, m, _ = rings.shape
    a = np.arange((n - 1) * m)
    b = (a + 1) % m + a // m * m
    h = m * n
    L = np.arange(m)
    R = (L + 1) % m
    V = np.vstack([rings.reshape(-1, 3), start, end])
    F = np.vstack(
        [
            np.column_stack([a, b, b + m]),
            np.column_stack([a, b + m, a + m]),
            np.column_stack([np.full(m, h), R, L]),
            np.column_stack([np.full(m, h + 1), h - m + L, h - m + R]),
        ]
    )
    return Mesh(V, F, np.zeros(len(F), "i"))


def apple(root, n):
    radii = np.array(root["radii"], float)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)[None, :]
    t = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[1:-1, None]
    r, z = np.cos(t), np.sin(t)
    # Optional stem cavity and taper, with no change to the user specified envelope.
    taper = root.get("taper", 0.0)
    dent = root.get("dent", 0.0)
    r = r * (1 + taper * z) * (1 + root.get("lobes", 0.0) * np.cos(5 * a) * z * z)
    z = z * (1 - dent * np.exp(-((r / 0.235) ** 2)) * np.where(z > 0, 1.0, 0.52))
    rings = np.stack(np.broadcast_arrays(r * np.cos(a), r * np.sin(a), z), -1)
    if dent:
        rings[..., 2] = np.where(z >= 0, z / np.max(z), z / (-np.min(z)))
    return loft(rings * radii, [0, 0, -radii[2] * (1 - 0.52 * dent)], [0, 0, radii[2] * (1 - dent)])


def banana(root, n):
    p = np.asarray(root["centerline"], float)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    u = np.linspace(0, t[-1], max(n, len(p)))
    q = PchipInterpolator(t, p)(u)
    mid = q[:, :3]
    r = q[:, 3]
    tangents = unit(np.gradient(mid, axis=0))
    g = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    normals = [unit(np.cross(g, tangents[0]))]
    for v in tangents[1:]:
        normals.append(unit(normals[-1] - v.dot(normals[-1]) * v))
    N = np.array(normals)
    B = np.cross(tangents, N)
    a = np.linspace(0, 2 * np.pi, n // 2, endpoint=False)
    rad = r[:, None] * (1 + root.get("ridges", 0.018) * np.cos(5 * a))
    rings = mid[:, None] + rad[..., None] * (
        N[:, None] * np.cos(a)[:, None] + B[:, None] * np.sin(a)[:, None]
    )
    return loft(rings[r > 1e-6], mid[0], mid[-1])


def clip(mesh, n, d, material):
    """Keep n.x <= d. Edge intersections are shared. Close every ring with its own outward cap."""
    verts = mesh.vertices
    h = verts @ n - d
    h[np.abs(h) < 1.0e-5] = 0
    if max(h) <= 0 or min(h) >= 0:
        raise ValueError("plane misses solid")
    faces = mesh.faces
    inside = h[faces] <= 0
    kept = inside.all(1)
    straddles = inside.any(1) & ~kept
    V = list(verts)
    F = faces[kept].tolist()
    mat = mesh.material[kept].tolist()
    cross = {}

    def split(i, j):
        if h[i] == 0:
            return i
        if h[j] == 0:
            return j
        key = (min(i, j), max(i, j))
        if key not in cross:
            cross[key] = len(V)
            V.append(verts[i] + (verts[j] - verts[i]) * (h[i] / (h[i] - h[j])))
        return cross[key]

    for f, mt in zip(faces[straddles], mesh.material[straddles]):
        polygon = []
        for i, j in zip(f, f[[1, 2, 0]]):
            if h[i] <= 0:
                polygon.append(i)
            if h[i] * h[j] < 0:
                polygon.append(split(i, j))
        for j in range(1, len(polygon) - 1):
            F.append([polygon[0], polygon[j], polygon[j + 1]])
            mat.append(int(mt))
    f = np.array(F)
    E = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = E[:, 0] * len(V) + E[:, 1]
    rv = E[:, 1] * len(V) + E[:, 0]
    bounds = E[~np.isin(rv, key)]
    nxt = {b: a for a, b in bounds}
    if len(nxt) != len(bounds) or not nxt:
        raise ValueError("non-manifold cut loop")
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        while True:
            i = nxt.pop(loop[-1])
            if i == start:
                break
            loop.append(i)
        u = len(V)
        vv = np.array([V[i] for i in loop])
        V.append(vv.mean(0))
        for i, j in zip(loop, loop[1:] + loop[:1]):
            if np.cross(V[i] - V[u], V[j] - V[u]) @ n < -1.0e-7:
                raise ValueError("cap is not star-convex")
            F.append([i, j, u])
            mat.append(material)
    used, idx = np.unique(np.array(F).reshape(-1), return_inverse=True)
    return Mesh(np.asarray(V)[used], idx.reshape(-1, 3), mat)


def closed_mesh(root, n=None):
    vertices = np.asarray(root["vertices_mm"], float)
    faces = np.asarray(root["faces"])
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or len(vertices) < 4
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Expected finite metric vertices of a closed volume")
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4 or faces.dtype.kind not in "iu":
        raise ValueError("Expected triangle indices")
    if faces.min() < 0 or faces.max() >= len(vertices) or len(np.unique(faces)) != len(vertices):
        raise ValueError("Invalid or unused vertex")
    out = Mesh(vertices, faces, np.zeros(len(faces), np.int32))
    out.check()
    # A disconnected union may still have Euler characteristic 2 (sphere plus torus).
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    edges = coo_matrix(
        (np.ones(faces.size, dtype="B"), (faces.ravel(), np.roll(faces, -1, axis=1).ravel())),
        shape=(len(vertices), len(vertices)),
    )
    if connected_components(edges, directed=False, return_labels=False) != 1:
        raise ValueError("One connected object required")
    return out


def build(scene, resolution=48, check=True):
    meshes = {}
    active = set()
    for root in scene["roots"]:
        name = root["id"]
        if name in meshes:
            raise ValueError("duplicate root")
        meshes[name] = {"apple": apple, "banana": banana, "closed_mesh": closed_mesh}[root["type"]](
            root, resolution
        )
        active.add(name)
    for i, event in enumerate(scene.get("cuts", [])):
        parent = event["parent"]
        neg, pos = event["neg"], event["pos"]
        if parent not in active or {neg, pos} & meshes.keys() or neg == pos:
            raise ValueError("ambiguous lineage")
        m = meshes[parent]
        active.remove(parent)
        active.update([neg, pos])
        n = unit(np.asarray(event["normal"], float))
        d = float(event["offset"])
        a = meshes[neg] = clip(m, n, d, i + 1)
        b = meshes[pos] = clip(m, -n, -d, i + 1)
        if abs((a.volume + b.volume) / m.volume - 1) > 1e-7:
            raise ValueError("volume conservation error")
        if (
            np.linalg.norm((a.centroid * a.volume + b.centroid * b.volume) / m.volume - m.centroid)
            > 1e-5
        ):
            raise ValueError("first moment conservation error")
    if check:
        for m in meshes.values():
            m.check()
    return meshes
