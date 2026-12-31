"""Robust point-to-arc observations in the same joint pose solve as silhouette, depth and contact."""

import numpy as np
from raster import CameraView
from cutbase import gem
from evidence import ARM, camera_state


def encode_training_traces(doc, traces, selection):
    keep = []
    for e in doc["cuts"]:
        key = str(e["k"])
        if key not in selection:
            continue
        for k in selection[key]:
            row = traces[key]["frames"][str(k)]
            if not row["pool"]:
                raise ValueError("Uncertain or displaced arc")
            for c, uv in row["pixel_traces"].items():
                if c not in gem:
                    raise ValueError("Out-of-protocol mark")
                keep.append(dict(cut=e["k"], k=k, c=c, uv=uv))
    doc["observed_cut_edges"] = keep


def matrix(x):
    """dX/dTx,Ty,Tz,Rx,Ry,Rz for a left update around the piece centroid."""
    A = np.zeros((len(x), 3, 6))
    A[:, :, :3] = np.eye(3)
    a, b, c = (x / ARM).T
    A[:, 0, 4] = c
    A[:, 0, 5] = -b
    A[:, 1, 3] = -c
    A[:, 1, 5] = a
    A[:, 2, 3] = b
    A[:, 2, 4] = -a
    return A


def residuals(view, uv, cross, mesh, T):
    """Process only the near side of the 3D cross-section. Observations are 2D polylines."""
    edges, N = cross
    eye = (view.eye - T[:3, 3]) @ T[:3, :3] + mesh.centroid
    good = np.sum((eye - edges[:, 0]) * N, axis=1) > -0.035 * np.linalg.norm(eye)
    xyz = (edges[good] - mesh.centroid) @ T[:3, :3].T + T[:3, 3]
    if not len(xyz):
        return
    pix = view.native.project(xyz @ view.T[:3, :3].T + view.T[:3, 3])
    d = pix[:, 1] - pix[:, 0]
    g = uv[:, None] - pix[None, :, 0]
    dots = np.sum(g * d, axis=2) / np.maximum(np.sum(d * d, axis=1), 1e-9)
    a = dots.clip(0, 1)
    dist2 = np.sum((g - d[None] * a[..., None]) ** 2, axis=2)
    j = np.argmin(dist2, axis=1)
    ii = np.arange(len(j))
    w = a[ii, j, None]
    X = xyz[j, 0] * (1 - w) + xyz[j, 1] * w
    tangent = d[j]
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 0.00001)
    proj = view.map(X)[0]
    dp = np.array([(view.map(X + h)[0] - proj) / 0.001 for h in np.eye(3) * 0.001])
    jac = np.einsum("nc,inc->ni", normal, dp)
    scale = np.linalg.norm(jac, axis=1).clip(min=0.18)
    J = np.einsum("ni,nij->nj", jac, matrix(X - T[:3, 3])) / scale[:, None]
    r = np.sum(normal * (uv - proj), axis=1) / scale
    accept = (dist2[ii, j] < 9.0**2) & (np.linalg.norm(tangent, axis=1) > 0.01)
    return J[accept], r[accept]


def include(Q, system, group, strength=3.0):
    points = Q.z.get("observed_cut_edges", [])
    if not points:
        return
    from seam_refine import section

    arcs = {}
    events = {e["k"]: e for e in Q.z["cuts"]}
    if len(events) != len(Q.z["cuts"]):
        raise ValueError("Seam support requires distinct cut times")
    pairs = set()
    for row in points:
        event = events[row["cut"]]
        c = row["c"]
        k = int(row["k"])
        if c not in Q.views or c not in gem:
            raise ValueError("Observation outside fitting protocol")
        if not camera_state(Q.s, c, k)[0]:
            continue
        if row["cut"] not in arcs:
            m = Q.mesh[Q.source[event["parent"]]]
            arcs[row["cut"]] = section(m, np.asarray(event["normal"]), event["offset"])
        arc = arcs[row["cut"]]
        i = k - Q.lo
        view = CameraView(Q.s, c, k)
        children = [Q.ids[event[n]] for n in ("neg", "pos")]
        if not (0 <= i < len(Q.keys)):
            raise ValueError("Invalid cut observation time")
        for j in children:
            if not Q.active[i, j]:
                continue
            n = Q.names[j]
            data = residuals(view, np.asarray(row["uv"], float), arc, Q.mesh[n], Q.T[i, j])
            if data is None:
                continue
            J, r = data
            if len(r) < 3:
                continue
            w = strength / len(r) / np.sqrt(1 + (r / 1.6) ** 2)
            for u, f, y in zip(J, w, r):
                system.constraint([group[i, j]], [u], f, y)
        if not Q.active[i, children].all():
            continue
        a, b = children
        idx = [group[i, a], group[i, b]]
        if tuple(idx) in pairs:
            continue
        pairs.add(tuple(idx))
        # The two pieces may part. Couple only if the seed has the seam in common at this observation.
        p = arc[0].reshape(-1, 3)[:: max(1, len(arc[0]) // 3)]

        def world(A, j):
            return (p - Q.mesh[Q.names[j]].centroid) @ A[:3, :3].T + A[:3, 3]

        if np.max(np.linalg.norm(world(Q.seed[i, a], a) - world(Q.seed[i, b], b), axis=1)) > 1.0:
            continue
        x, y = Q.T[i, children]
        V = world(x, a)
        W = world(y, b)
        L = matrix(V - x[:3, 3])
        R = matrix(W - y[:3, 3])
        for J, K, diff in zip(L, R, W - V):
            for l, r, t in zip(J, K, diff):
                system.constraint(idx, [l, -r], 2.0 / len(V), t)
