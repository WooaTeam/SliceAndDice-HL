"""Visual-only reconstruction. Requires no previous object trajectory or split table."""

from pathlib import Path
import sys, time
import numpy as np
from cutbase import D, RECONSTRUCTION, gem, load, dump
from cutmesh import build, clip
from timeline import Timeline
from tracker import Body, roots, radius
from vision import Frame
from hulls import components
from hl_cut.timing.features import palms
from hl_cut.timing.bridge import packet
from hl_cut.policy import infer
from hl_cut.replay.branch import affinity
from types import SimpleNamespace
from scipy.ndimage import gaussian_filter1d


def reroute(q, stream, e, live, count, contact=None):
    k = e["k"]
    ranks = []
    for name, b in live.items():
        if not b.hist:
            continue
        obs = packet(stream, q, name, k)
        mat = np.array(b.hist[-len(obs["times"]) :])
        support = affinity(obs, b.m, mat)
        h = np.nanmedian(obs["hands"][-4:, 0, [3, 4, 5, 8, 10, 12]], axis=(0, 1))
        held = b.distance(h[None])[0]
        # An edge-on cut wafer has good ray agreement even when it is not
        # supported. Compare contact over time and weight by a linear size.
        left = obs["hands"][-6:, 0]
        local = (b.p0[None] @ mat[-6:, :3, :3].transpose(0, 2, 1)) + mat[-6:, None, :3, 3]
        sep = radius(left[:, :, None] - local[:, None]).min(axis=(1, 2))
        gap = np.nanmedian(sep) if np.isfinite(sep).any() else 45.0
        held = held if np.isfinite(held) else 66.0
        w = support * np.exp(
            -0.5 * (max(0, held - 30) / 47) ** 2 - 0.5 * (max(0, gap - 12) / 26) ** 2
        )
        w *= min(1.4, (b.m.volume / 100000) ** 0.44)
        ranks.append((float(w), name, obs))
    reasons = {n: round(w, 4) for w, n, _ in ranks}
    rejections = {}
    if contact is not None:
        ranks = contact.rank(e, ranks)
    else:
        ranks.sort(reverse=True)
    for value, name, obs in ranks:
        if not value > 0.004 and contact is None:
            rejections[name] = "material support below gate"
            continue
        b = live[name]
        A = b.T
        plane, diag = infer(obs)
        if contact is not None:
            plane, diag = contact(e, b, obs, value, plane, diag)
            if plane is None:
                rejections[name] = diag["reject"]
                continue
        elif diag["fallback"]:
            rejections[name] = "no supported cut plane"
            continue
        if plane[0] < 0:
            plane = -plane
        n = A[:3, :3].T @ plane[:3]
        offset = float(plane[3] - plane[:3] @ A[:3, 3] + n @ b.m.centroid)
        try:
            kids = [clip(b.m, sg * n, sg * offset, count) for sg in [1, -1]]
            for m in kids:
                m.check()
            if diag.get("edge_plane") and min(m.volume for m in kids) < 0.035 * b.m.volume:
                raise ValueError("sliver at edge of support")
        except ValueError as exc:
            rejections[name] = "invalid submesh: " + str(exc)
            continue
        pair = ["part%d_%s" % (count, u) for u in ["neg", "pos"]]
        child = []
        for cname, m in zip(pair, kids):
            T = A.copy()
            T[:3, 3] += A[:3, :3] @ (m.centroid - b.m.centroid)
            child.append(Body(cname, m, T, k, b.source))
        cut = dict(
            k=k,
            window=e["window"],
            parent=name,
            neg=pair[0],
            pos=pair[1],
            normal=n.tolist(),
            offset=offset,
            evidence="visual " + e["cue"] + "; current material and pre-event blade observations",
        )
        if diag.get("edge_plane"):
            cut.update(
                evidence="visual " + e["cue"] + "; finite edge sweep, plane inferred from knife",
                edge_plane=True,
            )
        record = dict(
            **e,
            accepted=True,
            selected=name,
            world=plane.tolist(),
            blade=diag,
            candidates=reasons,
            fragment_links=pair,
            fraction=float(kids[1].volume / b.m.volume),
            source=b.source,
        )
        if contact is not None:
            record.update(rank=contact.scores, rejections=rejections)
        return cut, record, child
    return None, dict(**e, accepted=False, candidates=reasons, rejections=rejections), []


def unsupported_tail(b, live, T):
    # Reject long unobserved end excursions. A concentration of other visible,
    # resting pieces supports a deposit area, not a precise final placement.
    valid = np.flatnonzero(np.asarray(b.records) >= 0.25)
    if not len(valid) or len(T) - valid[-1] < 10:
        return None
    peers = []
    for a in live.values():
        if a is b:
            continue
        stable = [
            x[:3, 3] for x, c in zip(a.hist[-18:], a.records[-18:]) if c >= 0.25 and x[2, 3] < 85
        ]
        if len(stable) >= 5 and np.linalg.norm(np.std(stable, axis=0)) < 24:
            peers.append(np.median(stable, 0))
    if len(peers) < 3:
        return None
    target = np.median(peers, 0)
    if np.sum(radius(np.array(peers) - target) < 90) < 3:
        return None
    first = valid[-1] + 1
    delta = radius(T[first - 1 :, :3, 3] - target)
    j = first - 1 + int(delta.argmin())
    if delta[-1] < 125 or delta.min() > 101:
        return None
    # Report the rest as unresolved even when the proxy hides the motion.
    stop = min(j + 5, len(T) - 1)
    end = target + np.clip(T[j, :3, 3] - target, [-47, -47, -22], [47, 47, 27])
    T[j + 1 :] = T[j].copy()
    T[j : stop + 1, :3, 3] = np.linspace(T[j, :3, 3], end, stop - j + 1)
    T[stop:, :3, 3] = end
    return int(first)


def run(s, *, initialize=roots, export_all=False, contact=None):
    from reconstruct import guard_fit_inputs

    guard_fit_inputs()
    t = time.time()
    rng = np.random.default_rng(531)
    p = D / "visual_input"
    obs = dict(np.load(p / f"{s}.npz"))
    keys = obs["keys"]
    events = {e["k"]: e for e in load(p / f"{s}.json")["events"]}
    k0 = int(keys[0])
    kind = str(np.load(D / "semantic" / s / gem[0] / f"{k0:05d}.npz")["names"][0])
    start = initialize(s, k0, kind)
    shape = {root["id"]: root["type"] for root, _ in start}
    init = [a for a, _ in start]
    meshes = build(dict(roots=init))
    live = {a["id"]: Body(a["id"], meshes[a["id"]], T, k0, a["id"]) for a, T in start}
    hist = live.copy()
    h, gap = palms(obs)
    records = []
    cuts = []
    for i, tick in enumerate(keys):
        k = int(tick)
        if k in events:
            q = SimpleNamespace(
                lo=k0,
                mesh={n: b.m for n, b in live.items()},
                birth={n: b.birth for n, b in live.items()},
                T=np.full((i, len(live), 4, 4), np.nan),
                ids={n: j for j, n in enumerate(live)},
            )
            for n, b in live.items():
                q.T[b.birth - k0 :, q.ids[n]] = b.hist
            cut, report, kids = reroute(q, obs, events[k], live, len(cuts) + 1, contact)
            records.append(report)
            print(
                k,
                "cut",
                report.get("selected", "-"),
                report["candidates"],
                round(report.get("fraction", 0), 3),
            )
            if cut:
                cuts.append(cut)
                del live[cut["parent"]]
                for kid in kids:
                    live[kid.name] = hist[kid.name] = kid
        hold = np.where((gap[i] > 4)[:, None], 1e4, h[i])
        movement = h[i] - h[max(0, i - 1)]
        f = Frame(obs, s, k, i, kind)
        cloud = list(components(s, k))
        for b in live.values():
            if (
                i
                and b.rest > 6
                and b.distance(hold).min() > 135
                and b.distance(hold - movement).min() > 100
                and b.last > 0.22
                and i % 10 != 0
            ):
                b.hist.append(b.T.copy())
                b.records.append(b.last)
                b.vel *= 0
                continue
            f.apple = shape[b.source] == "apple"
            b.search(f, hold, movement, cloud, live.values(), rng, initial=(i == 0))
        if i % 100 == 0 or k in events or i == len(keys) - 1:
            print(
                s,
                k,
                round(time.time() - t, 1),
                " ".join("%s:%d,%d,%d" % (n, *b.T[:3, 3]) for n, b in live.items()),
            )
    used = {r["source"] for r in records if r["accepted"]}
    kept = set(m["id"] for m in init) if export_all or not used else used
    z = dict(
        clip=s,
        visual_only=True,
        container_motion_applied=True,
        physical_motion=True,
        roots=[a for a in init if a["id"] in kept],
        tracks={},
        cuts=cuts,
        notes=[
            "All detected starting objects and their descendants are exported."
            if export_all
            else "All initial candidates were detected at the start. Only objects selected by a cut and their descendants are exported."
        ],
    )
    if export_all:
        z["notes"] = ["Retain all initial hulls for review, including unsplit objects."]
    for n, b in hist.items():
        if b.source not in kept:
            continue
        T = np.array(b.hist)
        stop = unsupported_tail(b, live, T) if n in live else None
        if stop is not None:
            print("unresolved tail", n, b.birth + stop)
        if len(T) > 3:
            from scipy.spatial.transform import Rotation

            T[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], 0.75, axis=0, mode="nearest")
            T[:, :3, :3] = Rotation.from_matrix(
                gaussian_filter1d(T[:, :3, :3], 0.7, axis=0, mode="nearest")
            ).as_matrix()
        z["tracks"][n] = [
            dict(
                k=b.birth + i,
                p=A[:3, 3].tolist(),
                R=A[:3, :3].tolist(),
                views=[],
                mode="unresolved"
                if stop is not None and i >= stop
                else ("supported" if c >= 0.25 else "occluded"),
            )
            for i, (A, c) in enumerate(zip(T, b.records))
        ]
    a = Timeline(z)
    out = D / "decisions" / s
    if (D / RECONSTRUCTION / s / "tracks.npz").exists():
        raise FileExistsError("Use a new output folder")
    dump(out / "scene.json", z)
    dump(
        out / "algorithm.json",
        dict(
            clip=s,
            rig=RECONSTRUCTION,
            conditional=False,
            external_motion=False,
            events=records,
            candidates=len(init),
            used=sorted(kept),
            instances=int(a.active.sum()),
            final_count=int(a.active[-1].sum()),
        ),
    )
    print(s, "total", len(init), len(used), len(cuts), round(time.time() - t, 1))


if __name__ == "__main__":
    if "--mixed" in sys.argv:
        from hl_cut.platter.init_mixed import seed

        run(sys.argv[1], initialize=seed, export_all=True)
    else:
        run(sys.argv[1])
