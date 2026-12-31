"""Resolve support and fragment contact while preserving smooth motion."""

from optimizer import *
from scipy import sparse
from scipy.sparse.linalg import factorized
from copy import deepcopy


def container_scene(s):
    return deepcopy(current(s))


def edges(Q, groups, ng):
    i, j = np.where(Q.active)
    a = groups[i, j]
    pix = np.unique(a, return_index=True)[1]
    rows = np.stack([i[pix], j[pix]], 1)
    links = []
    for z in range(Q.active.shape[1]):
        r = np.unique(groups[Q.active[:, z], z])
        links.extend(zip(r[:-1], r[1:]))
    if not links:
        return rows, None
    t = np.array(links, dtype=int)
    a, b = rows[t[:, 0]], rows[t[:, 1]]
    length = np.linalg.norm(Q.T[a[:, 0], a[:, 1], :3, 3] - Q.T[b[:, 0], b[:, 1], :3, 3], axis=1)
    weight = 0.22 * np.clip(1 - length / 75.0, 0.05, 1.0)
    W = sparse.coo_matrix(
        (np.r_[weight, weight], (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 0]])), shape=(ng, ng)
    ).tocsc()
    return rows, factorized((sparse.diags(1.0 + np.ravel(W.sum(axis=0))) - W).tocsc())


def relax(Q, steps=10, wearable=None, verbose=False):
    if wearable == None:
        wearable = bool(set(Q.views) & tracks.keys())
    groups, n = stable_groups(Q, after_motion=bool(Q.z.get("physical_motion")))
    rows, smooth = edges(Q, groups, n)
    ii, jj = np.where(Q.active)
    inv = groups[ii, jj]
    original = Q.T[ii, jj, :3, 3].copy()
    progress = []
    from itertools import combinations

    for step in range(steps):
        floor, pairs = constraints.contacts(Q)
        xp = np.zeros((n, 3))
        yp = np.zeros((n, 3))
        severity = np.zeros(n)
        for i, j, d in floor:
            if d >= -0.24:
                continue
            h = groups[i, j]
            xp[h, 2] = max(xp[h, 2], -d - 0.19)
        collected = set()
        count = 0
        for i, j, l, d, axis in sorted(pairs, key=lambda p: p[3]):
            g, h = groups[i, j], groups[i, l]
            if d > -0.58 or (g, h) in collected or axis is None:
                continue
            collected.add((g, h))
            count += 1
            # For deep overlap an interior-distance gradient can point toward the wrong side.
            if d < -5.0 and Q.z.get("physical_motion"):
                x = constraints.solid(Q.mesh[Q.names[j]], Q.T[i, j])
                y = constraints.solid(Q.mesh[Q.names[l]], Q.T[i, l])
                gap, alt = constraints.separation(x, y)
                if gap < 0 and alt is not None:
                    axis = alt

            # One stationary piece cannot be displaced by a brief touch. Use estimated mobility.
            def wt(g, z):
                dl = Q.T[i, z, :3, 3]
                q = 1.0 if Q.mode[i, z] >= 4 else 0.8
                if i > 0 and i + 1 < len(Q.keys) and groups[i + 1, z] == g == groups[i - 1, z]:
                    q *= 0.47
                return q

            a, b = wt(g, j), wt(h, l)
            eff = -d - 0.38
            for u, w, v in [(g, a, -axis), (h, b, axis)]:
                part = (w / (a + b)) * eff
                yy = yp[u] @ v
                if yy < part:
                    yp[u] += (part - yy) * v
                severity[u] = max(severity[u], eff)
        worst = max(np.linalg.norm(xp, axis=1).max(), severity.max())
        progress.append([count, round(float(worst), 3)])
        if verbose:
            print("projection", step, progress[-1], flush=True)
        if worst < 0.15:
            break
        inc = yp + xp
        if smooth is not None and step < steps - 2:
            inc = np.stack([smooth(z) for z in inc.T], 1)
        inc *= np.minimum(1, 6.0 / np.linalg.norm(inc, axis=1).clip(1e-5))[:, None]
        Q.T[ii, jj, :3, 3] += (0.82 if step < steps - 2 else 1.0) * inc[inv]
    Q.check()
    change = np.linalg.norm(Q.T[ii, jj, :3, 3] - original, axis=1)
    return dict(
        steps=progress,
        movement=np.percentile(change, [50, 90, 99, 100]).round(3).tolist(),
        frames_changed_by_2=int(np.count_nonzero(change > 2.0)),
        result=constraints.summary(Q),
    )
