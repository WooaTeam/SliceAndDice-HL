"""Local image-space refinement with a frozen bidirectional reference.
The hidden-span experiment never reopens frames removed upstream.
"""

from solve_blade import *


def polish_one(i):
    p = current[i]
    if np.min(norm(geometry(m["rest"]) - geometry(p))) < 5.0:
        return p
    g = m["g"][i]
    gap = m["d"][i]
    h = hh.get(i)
    rng = np.random.default_rng(i + 5139)
    ref = geometry(p)
    V = None if hidden[i] else views(sid, int(m["keys"][i]), by_grip(g, [39, -5, 0], LOC), True)
    trust = 0.0 if h is None else cut_seeds(h, g, loc)[1]

    def cost(P):
        diff = geometry(P) - ref
        refcost = 0.27 * np.log1p(((diff / np.repeat([9.5, 8.0, 7.5], 3)) ** 2).sum(1))
        contact = cut_reward(P, h, g, trust)
        # Encourage the cutting edge to pass through the fruit before release,
        # allowing for a blurred event and uncertain cap geometry.
        if h is not None:
            weight = np.exp(-0.5 * ((h.dt - 0.7) / 2.25) ** 2) * np.clip(
                (h.top + 70 - g[2]) / 38, 0.25, 1
            )
            close = np.maximum(0, closest(P) - 2.5 - max(0, h.bottom * 0.5))
            contact -= weight * (
                0.37 * normalized(close / 7.5) + 0.13 * normalized(vectors(P)[1][:, 2] - 0.95)
            )
        fit = likelihood(V, P).sum(1) if V else 0.0
        return 1.32 * fit - refcost + 0.34 * contact + 0.22 * prior(P, g, gap)

    cand = p[None].copy()
    for scale in [1.0, 0.57, 0.31, 0.17, 0.095]:
        perturb = (
            cand[rng.integers(len(cand), size=89)]
            + rng.normal(size=(89, 6)) * [4.6, 6.0, 4.7, 4.7, 4.7, 6] * scale
        )
        cand = floor(np.r_[cand, p[None], perturb])
        v = cost(cand)
        cand = cand[np.argsort(-v)[:6]]
    return cand[0]


def refine(s, mode, workers):
    global m, current, loc, hh, hidden, sid
    sid = s
    m = context(s)
    d = clipdir(s)
    src = d / (mode + "_chain.npz")
    if not src.exists():
        src.write_bytes((d / (mode + ".npz")).read_bytes())
    a = dict(np.load(src))
    current = a["par"]
    loc = a["grip_local"]
    hidden = a["hidden"]
    hh = hints(s)[0] if "free" not in mode else {}
    ix = np.flatnonzero(a["search"])
    new = current.copy()
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        new[ix] = list(pool.map(polish_one, ix, chunksize=5))
    out = smooth(new, np.where(a["anchor"], 5.0, 1.55))
    out[~a["search"]] = current[~a["search"]]
    R = matrix(out)
    assert np.max(abs(np.linalg.det(R) - 1)) < 1e-6 and np.min(closest(out)) >= 0
    assert (
        not {
            "priors",
            "schedule",
            "staticfit",
            "endpoint_prior",
            "knife_evidence",
            "sequence_fit",
            "check_blade",
        }
        & sys.modules.keys()
    )
    tip, heel, butt, _, _ = endpoints(out)
    a.update(
        par=out,
        tip=tip,
        heel=heel,
        butt=butt,
        up=vectors(out)[1],
        R=R,
        grip_world=world_grip(out, loc),
    )
    np.savez_compressed(d / (mode + ".npz"), **a)
    print(
        s,
        mode,
        "p95 step from chain (mm)",
        np.percentile(norm(out[:, :3] - current[:, :3]), 95).round(2),
        flush=True,
    )


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["track", "free", "hide", "hide_free"]:
        for s in IDs:
            refine(s, mode, int(os.getenv("BLADE_JOBS", "16")))
