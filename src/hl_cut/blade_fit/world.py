"""Convert the automatic finite fruit cuts into time-dependent world hints."""

from observe_blade import *
from cutbase import RECONSTRUCTION
from timeline import Timeline
from dataclasses import dataclass


@dataclass
class Hint:
    i: int
    center: np.ndarray
    normal: np.ndarray
    radius: float
    top: float
    bottom: float
    dt: int
    confidence: float = 1.0


def cap_confidence(poses, normal, mid):
    """Ignore the sign of a plane and tolerate a small translation in hand."""
    normals = poses[:, :3, :3] @ normal
    centers = poses[:, :3, :3] @ mid + poses[:, :3, 3]
    angle = np.degrees(np.arccos(np.clip(abs(normals @ normals[-1]), 0, 1))).mean()
    drift = np.linalg.norm(centers - centers[-1], axis=1).mean()
    return float(1.0 / max(1.0, angle / 15.0, drift / 10.0) ** 2)


@lru_cache(None)
def hints(s):
    scene = load(D / RECONSTRUCTION / s / "decisions.json")
    q = Timeline(scene).loadfit(RECONSTRUCTION)
    out = {}
    times = []
    for j, ev in enumerate(scene["cuts"]):
        k0 = ev["k"]
        i0 = k0 - q.lo
        times.append(i0)
        # Retain the event for export and dropout tests. Never turn a sweep
        # inferred from knife poses into a new observation of those poses.
        if ev.get("edge_plane"):
            continue
        m = q.mesh[ev["neg"]]
        v = m.vertices[np.unique(m.faces[m.material == j + 1])]
        parent = ev["parent"]
        n = np.asarray(ev["normal"])
        mid = 0.5 * (v.min(0) + v.max(0))
        mid += n * (ev["offset"] - mid @ n)
        origin = q.mesh[parent].centroid
        history = q.T[max(q.birth[parent] - q.lo, i0 - 5) : i0, q.ids[parent]]
        confidence = cap_confidence(history, n, mid - origin)
        for dt in range(-15, 7):
            i = i0 + dt
            if i < 0 or i >= len(q.keys) or (i in out and abs(out[i].dt) <= abs(dt)):
                continue
            # Freeze the last parent transform once the parent has split.
            A = q.T[max(q.birth[parent] - q.lo, min(i, i0 - 1)), q.ids[parent]]
            R = A[:3, :3]
            t = A[:3, 3]
            normal = R @ n
            if normal[0] < 0:
                normal = -normal
            pts = (v - origin) @ R.T + t
            center = R @ (mid - origin) + t
            radius = np.ptp(pts @ unit(np.cross([0, 0, 1], normal))) / 2.0
            out[i] = Hint(
                i0, center, normal, float(radius), pts[:, 2].max(), pts[:, 2].min(), dt, confidence
            )
    return out, np.array(times, dtype=int)
