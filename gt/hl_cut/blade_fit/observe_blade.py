"""Knife stage I. Image likelihood fit. Only Gemini measurements, hand tracks and the
generic metric knife are visible here. No cut or grasp schedules, endpoint marks or
reference trajectories enter this module.
"""

from concurrent.futures import ProcessPoolExecutor
from gt.hl_cut.timing.features import palms
from vision import *

cv.setNumThreads(1)


def floor(p, h=0.2):
    p[..., 2] += np.maximum(0, h - closest(p))
    return p


def by_grip(xyz, ang, local_handle):
    shape = np.broadcast_shapes(np.shape(xyz), np.shape(ang), np.shape(local_handle))
    p = np.zeros(shape[:-1] + (6,))
    p[..., 3:] = ang
    p[..., :3] = xyz - np.einsum(
        "...ij,...j->...i", matrix(p), np.asarray(local_handle) - [LENGTH / 2, 0, 0]
    )
    return floor(p)


def world_grip(p, loc):
    return p[..., :3] + np.einsum(
        "...ij,...j->...i", matrix(p), np.asarray(loc) - [LENGTH / 2, 0, 0]
    )


def geometry(p):
    f, u = vectors(p)
    return np.concatenate([p[..., :3], f * 66.0, u * 30.0], axis=-1)


def likelihood(v, p):
    xyz = apply(p, POLY0)
    return np.array([o.score(xyz) for o in v]).T


def diverse(p, w, n):
    # Non-maximum suppression in physical coordinates, including rotation.
    ind = np.argsort(-w)[: max(80, n * 4)]
    x = geometry(p[ind])
    d = norm(x[:, None] - x[None, :])
    a = w[ind].copy()
    good = []
    for j in range(n):
        i = np.argmax(a)
        good.append(ind[i])
        a -= 0.23 * np.exp(-0.5 * (d[i] / 14) ** 2)
        a[i] = -np.inf
    return np.array(good)


def static(a, s, side):
    # A few seconds at either end with the knife resting on a planar support.
    idx = np.arange(2, 18, 4) if not side else np.arange(-3, -19, -4)
    r = a["rays"][idx].astype(float)
    o = a["centers"][idx, :, None, :]
    r[a["scores"][idx] < 0.36] = np.nan
    xy = (o + r * (5.0 - o[..., 2:]) / r[..., 2:])[..., :2]
    valid = np.isfinite(xy).all(-1) & (norm(xy) < 330)
    if not np.any(valid):
        raise ValueError("missing resting tool at boundary")
    x = xy[valid]
    mid = np.median(x, axis=0)
    keep = norm(x - mid) < 175
    line = np.linalg.eigh(np.cov(x[keep].T))[1][:, -1]
    yaw = np.degrees(np.arctan2(-line[0], line[1]))
    if abs(yaw) > 100:
        yaw -= np.sign(yaw) * 180
    rng = np.random.default_rng(312 + side)
    views0 = []
    for i in idx:
        seed = np.r_[mid, 5, yaw, 0, 90.0]
        views0 += views(s, int(a["keys"][i]), seed, True)
    # The board-plane PCA loses the tip sign and the side facing up.
    n = 480
    ang = np.c_[
        yaw + rng.integers(0, 2, n) * 180 + rng.normal(0, 6, n),
        rng.normal(0, 1.1, n),
        rng.choice([-90, 90], n),
    ]
    p = by_grip(
        np.r_[mid, 5] + rng.normal(size=(n, 3)) * [5, 5, 0.4],
        ang,
        np.c_[rng.uniform(-52, 34, n), rng.uniform(9, 20, n), np.zeros(n)],
    )
    vs = [o for o in views0 if o.usable and o.good]
    if len(vs) < 3:
        raise ValueError("no consensus at boundary")
    for scale in [1, 0.6, 0.32, 0.17, 0.08, 0]:
        w = likelihood(vs, p).sum(1) / len(idx) - 0.015 * abs(p[:, 4])
        w -= 0.003 * np.maximum(0, norm(endpoints(p)[0][:, :2]) - 220)
        b = p[diverse(p, w, 16)]
        if scale:
            p = np.r_[
                b,
                b[rng.integers(0, len(b), 128)]
                + rng.normal(size=(128, 6)) * [6, 8, 1.5, 4, 1.4, 2.3] * scale,
            ]
            p[:, 2] += 0.1 - closest(p)
    return b[0]


def scene(s):
    a = dict(np.load(D / "visual_input" / f"{s}.npz"))
    g, d = palms(a)
    g = g[:, 1]
    d = d[:, 1]
    keys = a["keys"]
    assert np.all(np.diff(keys) == 1)
    rest = np.array([static(a, s, side) for side in (0, 1)])
    # Bracket the search when a measured hand approaches or leaves the
    # multi-view resting templates. This is a search interval, not a grasp label.
    near = []
    for j, p in enumerate(rest):
        handlepts = apply(p, np.array([[-105, 25], [-45, 18], [-15, 11]]))
        dist = norm(g[:, None] - handlepts).min(axis=1)
        near.append((dist < 87) & (d <= 2))
    if not all(np.any(x) for x in near):
        raise ValueError("no visible approach or release")
    first = max(2, np.flatnonzero(near[0])[0] - 5)
    last = min(len(g) - 3, np.flatnonzero(near[1])[-1] + 5)
    # An already lifted hand can be far from its eventual resting position.
    if last <= first:
        raise ValueError("tool pickup and release not bracketed")
    print(s, "boundary", rest.round(1), "search", keys[first], keys[last], flush=True)
    path = clipdir(s)
    np.savez(path / "scene.npz", keys=keys, rest=rest, g=g, d=d, span=[first, last])
    return dict(np.load(path / "scene.npz"))


# Loose grip prior for independent per-frame detection only. The sequence pass
# re-estimates the local grip from well-observed poses.
LOC = np.array([-39.0, 26.0, 5.0])


@lru_cache(None)
def context(s):
    return dict(np.load(clipdir(s) / "scene.npz"))


def prior(p, g, gap):
    dx = world_grip(p, LOC) - g
    f, u = vectors(p)
    lateral = np.sum(dx * np.cross(f, u), -1)
    grip = np.minimum(2.1, np.log1p((norm(dx) / 24) ** 2 + (lateral / 20) ** 2))
    # Allow arbitrary roll and turning, penalize upside-down poses lightly.
    return (
        -0.32 * grip / (1 + gap * 0.35)
        - 0.10 * np.maximum(0, -u[:, 2])
        - 0.035 * np.maximum(0, f[:, 0]) ** 2
    )


def initial(s, i):
    a = context(s)
    k = int(a["keys"][i])
    g = a["g"][i]
    gap = a["d"][i]
    rng = np.random.default_rng(k + 353)
    n = 900
    # Search all directions; emphasize in-front-of-hand orientations.
    ang = np.c_[rng.normal(33, 36, n), rng.normal(-8, 21, n), rng.normal(0, 35, n)]
    ang[: n // 3] = np.c_[
        rng.uniform(-85, 175, n // 3), rng.uniform(-46, 70, n // 3), rng.uniform(-110, 110, n // 3)
    ]
    ang[n // 3 : n // 2] = np.c_[
        rng.uniform(50, 145, n // 6),
        rng.normal(0, 10, n // 6),
        rng.choice([90, -90], n // 6) + rng.normal(0, 16, n // 6),
    ]
    lh = LOC + rng.normal(size=(n, 3)) * [17, 10, 8]
    p = by_grip(g, ang, lh)
    p = np.r_[a["rest"], p]
    seed = by_grip(g, [39, -5, 0], LOC)
    v = views(s, k, seed, True)
    vs = [o for o in v if o.usable]
    for scale in [1.0, 0.62, 0.34, 0.18, 0.0]:
        y = likelihood(vs, p).sum(1)
        w = y + prior(p, g, gap)
        w[:2] = y[:2] - 0.065
        idx = diverse(p, w, 18)
        if scale:
            elite = p[idx]
            p = floor(
                np.r_[
                    a["rest"],
                    elite,
                    elite[rng.integers(0, 12, 202)]
                    + rng.normal(size=(202, 6)) * [12, 15, 10, 12, 10, 25] * scale,
                ]
            )
    p = p[idx]
    return p, likelihood(v, p)


def do(arg):
    return initial(*arg)


def detect(s, nproc):
    a = scene(s)
    lo, hi = a["span"]
    with ProcessPoolExecutor(nproc) as ex:
        data = list(ex.map(do, [(s, i) for i in range(lo, hi + 1)], chunksize=3))
    p, v = map(np.asarray, zip(*data))
    np.savez_compressed(clipdir(s) / "observed.npz", p=p, v=v)
    print(s, "finished", len(p), "dynamic candidates", time.ctime(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("takes", nargs="*")
    args = parser.parse_args()
    assert not {"priors", "schedule", "staticfit", "endpoint_prior"} & sys.modules.keys()
    for s in args.takes or IDs:
        detect(s, args.workers)
