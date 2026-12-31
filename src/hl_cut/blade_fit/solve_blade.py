"""Second-order inference over independent + bidirectional + contact hypotheses."""

import argparse, multiprocessing as mp
from bridge import *


def path(p, w):
    # Exact second-order chain. A robust metric on the tip/heel frame avoids
    # discontinuities as the knife is flipped or points straight upwards.
    M = geometry(p)
    v = M[1:, :, None] - M[:-1, None, :]
    cost = 0.152 * np.log1p(((v / np.repeat([23, 16, 10], 3)) ** 2).sum(-1))
    rot = matrix(p)
    rel = np.einsum("naij,nbij->nab", rot[1:], rot[:-1])
    step = np.degrees(np.arccos(np.clip((rel - 1) * 0.5, -1, 1)))
    cost += 0.32 * (step / 32.0) ** 2 + 0.006 * np.maximum(0, step - 42.0) ** 2
    prev = w[0][None, :] + w[1][:, None] - cost[0]
    hist = []
    for i in range(2, len(w)):
        a = (v[i - 1, :, :, None, :] - v[i - 2, None, :, :, :]) / np.repeat([8.5, 7.0, 5.0], 3)
        tmp = prev[None, :, :] - 0.29 * np.log1p((a * a).sum(-1))
        hist.append(tmp.argmax(-1))
        prev = tmp.max(-1) + w[i][:, None] - cost[i - 1]
    j, i = np.unravel_index(prev.argmax(), prev.shape)
    out = [j, i]
    for a in hist[::-1]:
        out.append(a[j, i])
        j, i = i, out[-1]
    return np.array(out[::-1])


def smooth(p, quality):
    M = geometry(p)
    n = len(p)
    A = diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    W = diags(quality)
    q = M
    for _ in range(3):
        robust = 1 / (1 + (norm(A @ q) / 19.0) ** 2) ** 0.68
        q = spsolve((W + 0.95 * A.T @ diags(robust) @ A).tocsc(), W @ M)
    return floor(np.c_[q[:, :3], angular(q[:, 3:6], q[:, 6:9])])


def work(i):
    return solver.optimize(i)


def run(s, mode, workers):
    global solver
    hidden = mode.startswith("hide")
    independent = mode == "visual_free"
    solver = m = Bridge(
        s,
        3 if hidden else -1,
        plane=mode not in ("hide_free", "free", "visual_free"),
        independent=independent,
    )
    t = time.monotonic()
    # For the no-plane ablation, away from predicted contacts all optimizations
    # are identical and can be reused exactly.
    prev = clipdir(s) / ("hide_cache.npz" if hidden else "track_cache.npz")
    selected = m.ids
    free = not independent and not m.plane and bool(m.hints) and prev.exists()
    if free:
        selected = np.asarray([i for i in m.ids if i in m.hints])
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
        result = list(ex.map(work, selected, chunksize=4))
    p, w = map(np.asarray, zip(*result))
    if free:
        a = np.load(prev)
        assert np.array_equal(a["hidden"], m.hidden) and np.array_equal(a["anchor"], m.anchor)
        P, W = a["p"], a["w"]
        P[selected - m.lo] = p
        W[selected - m.lo] = w
        p, w = P, W
    elif m.plane:
        np.savez_compressed(prev, p=p, w=w, anchor=m.anchor, hidden=m.hidden)
    pred = m.pos.copy()
    pred[m.ids] = p[np.arange(len(w)), path(p, w)]
    # Only a very small tolerance around the stationary detections is snapped.
    stationary = norm(geometry(pred)[:, None] - geometry(m.rest)).min(1) < 6
    quality = np.where(m.anchor, 1.2, 0.53)
    quality[stationary] = 2.5
    out = smooth(pred, quality)
    out[: m.lo] = m.rest[0]
    out[m.hi + 1 :] = m.rest[1]
    pri = m.pos.copy()
    left = m.pos.copy()
    pri[m.ids] = [m.refs[i][0] for i in m.ids]
    left[m.ids] = [m.refs[i][1] for i in m.ids]
    tip, heel, butt, neck, gr = endpoints(out)
    assert (
        np.isfinite(out).all()
        and np.max(abs(norm(tip - heel) - LENGTH)) < 1e-5
        and np.min(closest(out)) >= 0.0
    )
    assert (
        not {"priors", "schedule", "staticfit", "endpoint_prior", "knife_evidence", "sequence_fit"}
        & sys.modules.keys()
    )
    np.savez_compressed(
        clipdir(s) / (mode + ".npz"),
        keys=m.k,
        par=out,
        raw=pred,
        tip=tip,
        heel=heel,
        butt=butt,
        up=vectors(out)[1],
        R=matrix(out),
        grip_world=world_grip(out, m.loc),
        event=m.k[m.events],
        grip_local=m.loc,
        grip_gap=m.gap,
        search=np.isin(np.arange(len(out)), m.ids),
        anchor=m.anchor,
        hidden=m.hidden,
        left=m.k[m.left],
        right=m.k[m.right],
        forward=left,
        transport=pri,
    )
    (clipdir(s) / (mode + "_chain.npz")).write_bytes((clipdir(s) / (mode + ".npz")).read_bytes())
    print(
        s,
        mode,
        "seconds",
        round(time.monotonic() - t, 1),
        "max tip step",
        norm(np.diff(tip, axis=0)).max().round(1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--modes", nargs="+", default=["track", "free", "hide", "hide_free"])
    parser.add_argument("--takes", nargs="+", default=list(IDs))
    args = parser.parse_args()
    for mode in args.modes:
        for s in args.takes:
            run(s, mode, args.workers)
