"""Board and mutual support of dynamic solids. A conservative separating-axis diagnostic, not a physics simulation."""

from timeline import *
from cutmesh import unit
import itertools
from penetration import penetration
from scipy.spatial import ConvexHull
from functools import lru_cache


@lru_cache(2)
def directions(n=65):
    i = np.arange(n)
    z = (i + 0.5) / n
    r = np.sqrt(1 - z * z)
    t = i * 2.39996322972865
    return np.vstack([np.eye(3), np.column_stack([r * np.cos(t), r * np.sin(t), z])])


def solid(m, A):
    if not hasattr(m, "ctl"):
        n = np.unique(m.material)
        s = []
        for j in n:
            if j > 0:
                D = m.local[m.faces[m.material == j][0]]
                s.append(unit(np.cross(D[1] - D[0], D[2] - D[0])))
        m.planes = np.vstack([np.eye(3), np.asarray(s).reshape(-1, 3)])
        # Sample from the true extrema of the model, retaining the center of the corners.
        m.ctl = np.unique(
            np.r_[
                np.argmin(m.local @ directions(132).T, 0), np.argmax(m.local @ directions(132).T, 0)
            ]
        )
        m.radius = np.linalg.norm(m.local, axis=1).max()
    R = A[:3, :3]
    p = A[:3, 3]
    X = m.local @ R.T + p
    return (X, m.planes @ R.T, p, m.ctl, X.min(0), X.max(0), m.radius)


def separation(a, b, margin=1.0):
    X, U, p, I, x0, x1, rx = a
    Y, V, q, J, y0, y1, ry = b
    if np.any(x1 + margin < y0) or np.any(y1 + margin < x0):
        return 99.0, None
    if np.linalg.norm(q - p) > rx + ry + margin:
        return 99.0, None
    v = unit(q - p)
    mix = unit(np.cross(U[:, None, :], V[None, :, :])).reshape(-1, 3)
    axes = np.vstack([v, U, V, mix, directions()])
    axes = axes[np.linalg.norm(axes, axis=1) > 0.99]
    # Orient the axes toward b. The interval test remains conservative for a concave fruit.
    axes[(axes @ v) < 0] *= -1
    X0 = X[I]
    Y0 = Y[J]
    delta = np.min(Y0 @ axes.T, axis=0) - np.max(X0 @ axes.T, axis=0)
    best = axes[np.argsort(delta)[-6:]]
    d = np.min(Y @ best.T, axis=0) - np.max(X @ best.T, axis=0)
    i = np.argmax(d)
    if -0.8 > d[i] > -12:
        # Refine directions near the best normal for rounded edges.
        normal = best[i]
        u = unit(np.cross(normal, np.eye(3)[np.argmin(abs(normal))]))
        v = np.cross(normal, u)
        du, dv = np.mgrid[-0.12:0.121:0.06, -0.12:0.121:0.06]
        N = unit(normal + du.reshape(-1, 1) * u + dv.reshape(-1, 1) * v)
        d = np.min(Y @ N.T, axis=0) - np.max(X @ N.T, axis=0)
        i = np.argmax(d)
        best = N
    return float(d[i]), best[i]


def board_height(s, center):
    x, y, z = center
    if config(s):
        surface = config(s).get("support", {})
        a, b, c, d = surface.get("xy_mm", [-156, -112, 156, 112])
        return (
            float(surface.get("height_mm", 0))
            if a <= x <= c and b <= y <= d
            else surface.get("outside_mm")
        )
    if abs(x) < 156 and abs(y) < 112:
        return 0.0
    if y > 128 or x > 186 or x < -168 and (x < -400 or y > 112):
        return -15.0
    return None


def contacts(Q, indices=None):
    if indices is None:
        indices = range(len(Q.keys))
    cache = {}
    sat = {}
    floors = []
    contacts = []
    for i in indices:
        solids = {}
        for j in np.flatnonzero(Q.active[i]):
            T = Q.T[i, j]
            key = (j, T[:3].round(5).tobytes())
            if key not in cache:
                cache[key] = solid(Q.mesh[Q.names[j]], T)
            a = cache[key]
            solids[j] = (key, a)
            floor = board_height(Q.s, T[:3, 3])
            if floor is not None:
                floors.append((i, j, a[4][2] - floor))
        for j, l in itertools.combinations(solids, 2):
            aa, a = solids[j]
            bb, b = solids[l]
            key = (aa, bb)
            if key not in sat:
                if np.any(a[5] < b[4]) or np.any(b[5] < a[4]):
                    sat[key] = (99.0, None)
                elif any(
                    Q.root[Q.source[Q.names[h]]]["type"] in ("banana", "closed_mesh")
                    for h in [j, l]
                ):
                    sat[key] = penetration(
                        Q.mesh[Q.names[j]], Q.T[i, j], Q.mesh[Q.names[l]], Q.T[i, l]
                    )
                else:
                    sat[key] = separation(a, b)
            gap, n = sat[key]
            if gap < 0.9:
                contacts.append((i, j, l, gap, n))
        if len(cache) > 320:
            cache.clear()
            sat.clear()
    return floors, contacts


def summary(Q):
    a, b = contacts(Q)
    detail = {}
    f = np.array([e[2] for e in a])
    if len(f):
        detail["floor_q_mm"] = np.percentile(f, [1, 10, 50, 90]).round(2).tolist()
    detail["floor_below_4"] = int((f < -4.0).sum())
    detail["pairs_below_3"] = int(sum(1 for _, _, _, v, _ in b if v < -3.0))
    detail["time_with_overlap3"] = len(set(i for i, j, l, gap, n in b if gap < -3.0))
    detail["max_intrusion"] = round(float(max([0.0] + [-gap for i, j, l, gap, n in b])), 2)
    lowest = {}
    for i, j, l, d, n in b:
        name = Q.names[j] + "~" + Q.names[l]
        if d < lowest.get(name, (0, 0))[0]:
            lowest[name] = (round(float(d), 2), int(Q.keys[i]))
    detail["examples"] = dict(sorted(lowest.items(), key=lambda v: v[1][0])[:10])
    return detail


if __name__ == "__main__":
    for s in sys.argv[1:]:
        q = Timeline(current(s))
        print(s, summary(q))
