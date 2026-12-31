"""Joint refinement of all active pieces. Coupled contact, support and both temporal directions.
No X6 measurements, predicted masks or vertices enter the GT equations."""

from evidence import *
from timeline import *
import constraints
import argparse
import hashlib
from scipy import sparse
from scipy.sparse.linalg import spsolve
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

cv.setNumThreads(1)


def stable_groups(Q, after_motion=False):
    g = np.full(Q.active.shape, -1, "i")
    n = 0
    for j in range(g.shape[1]):
        ix = np.flatnonzero(Q.active[:, j])
        a = (Q.T if after_motion else Q.seed)[ix, j]
        dt = np.linalg.norm(np.diff(a[:, :3, 3], axis=0), axis=1)
        dr = rotangle(a[1:, :3, :3], a[:-1, :3, :3])
        same = (dt < 0.045) & (dr < 0.0007)
        use = np.r_[True, ~same]
        g[ix, j] = n + use.cumsum() - 1
        n += use.sum()
    return g, n


def normal_eq_piece(args):
    Q, idx, cams, do_fit, semantic = args
    m = len(Q.names)
    n = len(idx)
    stats = np.full((n, m, len(cams), len(FIELDS)), np.nan, "f")
    H = np.zeros((n, m, 6, 6))
    b = np.zeros((n, m, 6))
    for l, i in enumerate(idx):
        k = int(Q.keys[i])
        for j, c in enumerate(cams):
            stats[l, :, j] = observe(Q, k, c, H[l], b[l], fit=do_fit, semantic=semantic)
    return stats, H, b


def measure(Q, cams, workers=9, do_fit=False, semantic=True, idx=None):
    if idx is None:
        idx = np.arange(len(Q.keys))
    chunks = np.array_split(idx, min(len(idx), max(workers * 2, int(len(idx) / 95))))
    args = [(Q, a, cams, do_fit, semantic) for a in chunks]
    if workers == 1:
        records = list(map(normal_eq_piece, args))
    else:
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(normal_eq_piece, args))
    return tuple(np.concatenate(batch, axis=0) for batch in zip(*records))


def verification(Q, cams, stage, workers=9, semantic=True, require_all=True):
    validate_masks(Q, cams, require_all and semantic)
    stats, _, _ = measure(Q, cams, workers, False, semantic)
    f = D / stage / Q.s
    f.mkdir(parents=True, exist_ok=True)
    out = f / ("check_" + "_".join(cams) + ".npz")
    np.savez_compressed(
        out,
        fields=FIELDS,
        values=stats,
        cameras=cams,
        keys=Q.keys,
        names=Q.names,
        pose_hash=fingerprint(Q),
    )
    return stats


def fingerprint(Q):
    return hashlib.sha256(np.ascontiguousarray(Q.T, dtype="<f4").tobytes()).hexdigest()


def validate_masks(Q, cams, enabled):
    if not enabled:
        return
    for c in cams:
        missing = [k for k in Q.keys if not path_mask(Q.s, c, k).is_file()]
        if missing:
            raise FileNotFoundError((Q.s, c, len(missing), "missing masks"))


class System:
    def __init__(self, h, b):
        self.n = len(h)
        self.b = b.copy()
        self.H = sparse.bsr_matrix(
            (h, np.arange(self.n), np.arange(self.n + 1)), shape=(6 * self.n, 6 * self.n)
        )
        self.rows = []
        self.cols = []
        self.data = []
        self.goal = []

    def constraint(self, index, vec, weight, target):
        # weight * (sum dot(vec,x[index])-target)^2
        a = len(self.goal)
        w = np.sqrt(weight)
        self.goal.append(w * target)
        for j, v in zip(index, vec):
            for t in np.flatnonzero(v):
                self.rows.append(a)
                self.cols.append(j * 6 + t)
                self.data.append(w * v[t])

    def solve(self):
        A = sparse.coo_matrix(
            (self.data, (self.rows, self.cols)), shape=(len(self.goal), self.n * 6)
        ).tocsr()
        H = (self.H.tocsr() + A.T @ A).tocsc()
        rhs = self.b.ravel() + A.T @ np.asarray(self.goal)
        return spsolve(H, rhs).reshape(self.n, 6)


def solve(Q, stats, A, b, step=0, contact=True):
    """One robust, bounded Gauss-Newton step, solved jointly over the whole take."""
    group, num = stable_groups(Q)
    i, j = np.where(Q.active)
    u = group[i, j]
    n = np.bincount(u, minlength=num)
    T = Q.T[i, j]
    R0 = Q.seed[i, j]
    dx = np.column_stack(
        [
            T[:, :3, 3] - R0[:, :3, 3],
            Rotation.from_matrix(T[:, :3, :3] @ R0[:, :3, :3].transpose(0, 2, 1)).as_rotvec() * ARM,
        ]
    )
    prev = np.zeros((num, 6))
    np.add.at(prev, u, dx / n[u, None])
    H = np.zeros((num, 6, 6))
    rhs = np.zeros((num, 6))
    np.add.at(H, u, A[i, j] / n[u, None, None])
    np.add.at(rhs, u, b[i, j] / n[u, None])
    # Weakly supported poses must not follow a single poor silhouette. Preserve unobservable rotation.
    prior = np.array([0.36, 0.36, 0.55, 0.62, 0.62, 0.62])
    coarse = getattr(Q, "loose", False)
    if coarse:
        prior *= np.array([0.24, 0.24, 0.39, 0.38, 0.38, 0.38])
    H += np.diag(prior)
    rhs -= prev * prior
    sys = System(H, rhs)
    I = np.eye(6)
    # Couple increments in both directions, refusing to propagate a bad match across a cut.
    for z in range(len(Q.names)):
        ix = np.flatnonzero(Q.active[:, z])
        name = Q.names[z]
        use = np.r_[True, np.diff(group[ix, z]) != 0]
        ix = ix[use]
        for t in range(1, len(ix)):
            ll, rr = ix[t - 1], ix[t]
            l, r = group[ll, z], group[rr, z]
            P, Q1 = Q.seed[ll, z], Q.seed[rr, z]
            shift = np.linalg.norm(P[:3, 3] - Q1[:3, 3]) + ARM * rotangle(P[:3, :3], Q1[:3, :3])
            w = 0.45 + 2.25 / (1 + (shift / 7) ** 2)
            for a in range(6):
                sys.constraint([l, r], [I[a], -I[a]], w, prev[r, a] - prev[l, a])
        if name in Q.parents:
            parent = Q.parents[name]
            p = Q.ids[parent]
            ii = ix[0]
            l, r = group[ii - 1, p], group[ii, z]
            for a in range(6):
                sys.constraint([l, r], [I[a], -I[a]], 2.0, prev[r, a] - prev[l, a])
    if contact:
        floors, pairs = constraints.contacts(Q)
        for i0, j0, d in floors:
            if d > 3.5:
                continue
            g = group[i0, j0]
            w = 5 if d < 0 else 1.8
            if d > 1.6 and Q.mode[i0, j0] != 2:
                continue
            sys.constraint([g], [I[2]], w / n[g], np.clip(-d, -2.8, 4.0))
        seen = {}
        for i0, j0, l0, d, axis in pairs:
            g, h = group[i0, j0], group[i0, l0]
            if d > -0.45 or (g, h) in seen:
                continue
            v = np.r_[axis, 0.0, 0.0, 0.0]
            seen[g, h] = True
            # No interpolated wrap of one piece through its sibling. Multi-view fidelity limits each step.
            sys.constraint([g, h], [-v, v], 6.3, min(6.0, -d - 0.35))
    if Q.z.get("observed_cut_edges"):
        from seam_terms import include

        include(Q, sys, group)
    inc = sys.solve()
    dt = prev + inc * (0.90 if step == 0 else 0.74)
    for sl, limit in [
        (slice(0, 3), 24.0 if coarse else 7.0),
        (slice(3, 6), 12.0 if coarse else 4.3),
    ]:
        dt[:, sl] *= np.minimum(1.0, limit / np.maximum(1.0e-7, np.linalg.norm(dt[:, sl], axis=1)))[
            :, None
        ]
    i, j = np.where(Q.active)
    Q.T[i, j, :3, 3] = R0[:, :3, 3] + dt[u, :3]
    Q.T[i, j, :3, :3] = Rotation.from_rotvec(dt[u, 3:] / ARM).as_matrix() @ R0[:, :3, :3]
    Q.check()
    return dict(
        groups=int(num),
        translation=np.percentile(np.linalg.norm(dt[:, :3], axis=1), [50, 90, 99, 100])
        .round(3)
        .tolist(),
        rot_deg=np.percentile(
            np.degrees(np.linalg.norm(dt[:, 3:], axis=1) / ARM), [50, 90, 99, 100]
        )
        .round(3)
        .tolist(),
    )


def optimize(q, out="fit", workers=8, loops=3, semantic=True, require_all=True, contact=True):
    validate_masks(q, q.views, semantic and require_all)
    t = time.monotonic()
    rec = [dict(start=constraints.summary(q))]
    print(q.s, "init", rec[0], flush=True)
    for ii in range(loops):
        q.iteration = ii
        stats, A, b = measure(q, q.views, workers, True, semantic)
        step = solve(q, stats, A, b, ii, contact)
        step["contact"] = constraints.summary(q)
        rec.append(step)
        print(q.s, ii, step, "sec", round(time.monotonic() - t, 1), flush=True)
        if ii == 0:
            q.save(out, iteration=ii + 1)
            np.savez_compressed(
                D / out / q.s / "initial.npz",
                fields=FIELDS,
                values=stats,
                cameras=q.views,
                keys=q.keys,
                names=q.names,
            )
    q.save(out, iteration=loops)
    dump(
        D / out / q.s / "solver.json",
        dict(camera=q.views, seconds=time.monotonic() - t, steps=rec, pose_hash=fingerprint(q)),
    )
    return q


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips", nargs="+")
    p.add_argument("--out", default="fit")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--loops", type=int, default=3)
    p.add_argument("--no-semantic", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--no-contact", action="store_true")
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    for s in a.clips:
        q = Timeline(current(s))
        if not a.evaluate:
            optimize(q, a.out, a.jobs, a.loops, not a.no_semantic, not a.partial, not a.no_contact)
        else:
            q.loadfit(a.out)
        verification(q, q.views, a.out, a.jobs, not a.no_semantic, not a.partial)
        if a.holdout:
            verification(q, list(tracks), a.out, a.jobs, True, True)


if __name__ == "__main__":
    main()
