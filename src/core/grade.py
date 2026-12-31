"""Pose-independent acceptance policy. Only input views can support a label. Evaluation never feeds back."""

from audit import getq
from support import *
import csv

NAMES = ["inactive", "display", "partial", "candidate"]
FLAGS = [
    "low_visibility",
    "cut_interval",
    "too_few_visual_views",
    "no_clear_depth",
    "fast_motion",
    "contact_issue",
    "inside_bowl",
]
RULES = dict(
    min_visible=55,
    min_fraction=0.35,
    min_iou=0.56,
    min_conf=0.45,
    min_valid_depth=18,
    min_depth_hits=12,
    max_depth_mm=12,
    min_support_ratio=0.4,
    fast_mm_per_tick=60.0,
    max_intrusion=3.0,
    allow_missing_depth=False,
)


def metrics(x):
    a = np.array(x).ravel()
    a = a[np.isfinite(a)]
    return (
        dict(
            n=len(a),
            median=round(float(np.median(a)), 4),
            p90=round(float(np.percentile(a, 90)), 4),
            mean=round(float(a.mean()), 4),
        )
        if len(a)
        else dict(n=0, median=None, p90=None, mean=None)
    )


def evidence_set(Q, rig, cams):
    z = np.load(D / rig / Q.s / ("check_" + "_".join(cams) + ".npz"))
    if (
        str(z["pose_hash"]) != fingerprint(Q)
        or z["names"].tolist() != Q.names
        or z["fields"].tolist() != FIELDS
    ):
        raise RuntimeError("stale evidence")
    v = z["values"]
    g = lambda s: v[:, :, :, C[s]]
    ok = (g("camera_valid") == 1) & Q.active[:, :, None]
    projected = (
        ok
        & (g("model_visible_px") >= RULES["min_visible"])
        & (g("model_visible_px") >= RULES["min_fraction"] * g("self_px"))
    )
    visual = (
        projected
        & (g("instance_iou") >= RULES["min_iou"])
        & (g("matched_score") >= RULES["min_conf"])
    )
    depth = (
        ok
        & (g("depth_valid_px") >= RULES["min_valid_depth"])
        & (g("depth_clear_px") >= RULES["min_depth_hits"])
        & (g("depth_clear_px") >= RULES["min_support_ratio"] * g("depth_valid_px"))
    )
    both = depth & visual
    camera = {}
    for h, c in enumerate(cams):
        Y = projected[:, :, h]
        camera[c] = dict(
            usable=int(np.any(ok[:, :, h], 1).sum()),
            direct=int(np.any((g("direct_pose")[:, :, h] == 1) & ok[:, :, h], 1).sum()),
            project=int(Y.sum()),
            visual=int(visual[:, :, h].sum()),
            depth=int(depth[:, :, h].sum()),
            both=int(both[:, :, h].sum()),
            instance_iou=metrics(np.nan_to_num(g("instance_iou")[:, :, h][Y], nan=0.0)),
            depth_raw=metrics(g("depth_med_raw_mm")[:, :, h]),
            depth_corr=metrics(g("depth_med_corr_mm")[:, :, h]),
            depth_clear=metrics(g("depth_clear_med_mm")[:, :, h]),
            depth_signed=metrics(g("depth_med_signed_mm")[:, :, h]),
        )
    return dict(visual=visual, depth=depth, both=both, projected=projected), camera


def classify(Q, ev):
    flags = np.zeros_like(Q.mode, dtype="uint16")
    flags[Q.mode >= 4] |= 1
    edge = np.zeros_like(Q.active, dtype=bool)
    for e in Q.z["cuts"]:
        a, b = e["window"]
        for name in [e["parent"], e["neg"], e["pos"]]:
            edge[(Q.keys >= a) & (Q.keys <= b), Q.ids[name]] = True
    flags[edge] |= 2
    nv = ev["visual"].sum(2)
    nz = ev["depth"].sum(2)
    n2 = ev["both"].sum(2)
    flags[nv < 2] |= 4
    flags[n2 < 1] |= 8
    speed = np.zeros(Q.active.shape)
    dt = np.linalg.norm(np.diff(Q.T[:, :, :3, 3], axis=0), axis=2)
    dt = np.nan_to_num(dt, nan=0.0)
    speed[1:] = dt
    speed[:-1] = np.maximum(speed[:-1], dt)
    flags[speed > RULES["fast_mm_per_tick"]] |= 16
    floor, pairs = constraints.contacts(Q)
    for i, j, d in floor:
        if d < -4.0:
            flags[i, j] |= 32
    for i, j, l, d, r in pairs:
        if d < -3.0:
            flags[i, j] |= 32
            flags[i, l] |= 32
    vessel = np.zeros_like(Q.active)
    flags[~Q.active] = 0
    y = Q.active.astype("B")
    y[Q.active & (nv >= 1) & ((flags & 65) == 0)] = 2
    y[Q.active & (flags == 0)] = 3
    assert not np.any((y == 3) & ((nv < 2) | (n2 == 0) | edge | vessel | ~Q.active))
    return dict(
        quality=y,
        reasons=flags,
        speed=speed.astype("f"),
        n_visual=nv.astype("u1"),
        n_depth=nz.astype("u1"),
        n_both=n2.astype("u1"),
    )


def count(Q, x, selected):
    y = x["quality"]
    k = selected & Q.active
    return dict(
        total=int(k.sum()),
        candidate=int(np.sum(k & (y == 3))),
        partial=int(np.sum(k & (y == 2))),
        display=int(np.sum(k & (y == 1))),
        any_candidate=int(np.sum(np.any(k & (y == 3), 1))),
        all_candidate=int(np.sum(np.any(k, 1) & np.all((~k) | (y == 3), 1))),
        any_visual=int(np.sum(k & (x["n_visual"] > 0))),
        any_depth=int(np.sum(k & (x["n_both"] > 0))),
        reasons={
            name: int(np.count_nonzero((x["reasons"][k] & (1 << i))))
            for i, name in enumerate(FLAGS)
        },
    )


def grade(rig, s):
    Q = getq(s, rig)
    p = D / rig / s
    held = list(tracks) if rig == RECONSTRUCTION else fixed
    assert set(held).isdisjoint(Q.views)
    ev, train = evidence_set(Q, rig, Q.views)
    x = classify(Q, ev)
    np.savez_compressed(
        p / "quality.npz",
        keys=Q.keys,
        names=Q.names,
        views=Q.views,
        active=Q.active,
        quality_map=NAMES,
        reason_bits=FLAGS,
        **x,
        **ev,
    )
    after = np.arange(len(Q.names))[None, :] >= len(Q.root)
    moving = x["speed"] > 3.0
    totals = count(Q, x, Q.active)
    info = dict(
        clip=s,
        rig=rig,
        sid=IDs[s],
        fps=FPS,
        n=len(Q.keys),
        orig=len(Q.root),
        end=int(Q.active[-1].sum()),
        cuts=len(Q.z["cuts"]),
        states=NAMES,
        summary=totals,
        after_cut=count(Q, x, after),
        moving=count(Q, x, moving),
        per_object={
            n: count(Q, x, np.arange(len(Q.names))[None, :] == j) for j, n in enumerate(Q.names)
        },
        policy=RULES,
        fit=train,
        solver=load(D / (rig + "_core") / s / "solver.json"),
        support=load(p / "support.json"),
    )
    dump(p / "metrics.json", info)
    with (p / "frames.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "k",
                "seconds",
                "object",
                "root",
                "quality",
                "visual_cameras",
                "visual_and_depth",
                "mm_per_tick",
                "reason",
                "x_mm",
                "y_mm",
                "z_mm",
            ]
        )
        for i, j in zip(*np.where(Q.active)):
            n = Q.names[j]
            k = int(Q.keys[i])
            w.writerow(
                [
                    k,
                    k / FPS,
                    n,
                    Q.source[n],
                    NAMES[x["quality"][i, j]],
                    "+".join(np.array(Q.views)[ev["visual"][i, j]]),
                    "+".join(np.array(Q.views)[ev["both"][i, j]]),
                    round(float(x["speed"][i, j]), 2),
                    "|".join(why for t, why in enumerate(FLAGS) if x["reasons"][i, j] & (1 << t)),
                    *Q.T[i, j, :3, 3].round(3),
                ]
            )
    print(rig, s, totals, flush=True)
    return info


if __name__ == "__main__":
    for s in sys.argv[1:]:
        grade(RECONSTRUCTION, s)
