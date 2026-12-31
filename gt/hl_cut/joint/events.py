"""Combine hand release with independent finite-edge pressure / retreat cycles."""

import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from cutbase import D, dump
from gt.hl_cut.timing.features import palms
from gt.hl_cut.timing.trigger import detect


def independent(s, stream):
    # This file is generated before there are any object tracks or events.
    with np.load(D / "knife" / s / "visual_free.npz") as data:
        a = dict(data)
    np.testing.assert_array_equal(a["keys"], stream["keys"])
    if len(a["event"]) or a["hidden"].any():
        raise ValueError("Use the independent, unmasked visual pass")
    return a


def material(s, blade, i):
    """Support on *both* sides of the finite edge, in the pre-existing visual hull."""
    hits = []
    for j in range(i - 10, i + 1):
        k = blade["keys"][j]
        with np.load(D / "cloud" / s / f"{k}.npz") as a:
            xyz, votes = a["p"], a["votes"]
        count = ((votes % 255) > 0).sum(1)
        weight = np.choose(count, [0.0, 0.0, 0.007, 0.075, 0.385, 1.0]) * (
            1 + 0.72 * (votes == 255).sum(1)
        )
        x, y, n = ((xyz - blade["par"][j, :3]) @ blade["R"][j]).T
        valid = (abs(x) < 49) & (abs(n) < 25) & (abs(y) < 65) & (xyz[:, 2] > 2) & (xyz[:, 2] < 91)
        hits.append(min(weight[valid & (n > 0)].sum(), weight[valid & (n < 0)].sum()))
    return float(np.median(hits))


def propose(s, stream, blade):
    events = detect(stream)
    history = []
    h, gaps = palms(stream)
    keys = stream["keys"]
    p = blade["par"][:, :3]
    z = gaussian_filter1d(p[:, 2], 1.0)
    for i in find_peaks(-z, prominence=12.0, distance=7)[0]:
        if i < 12 or i + 11 >= len(keys) or z[i] > 18.0:
            continue
        k = int(keys[i])
        # Hand-led detector takes precedence on short, strong releases.
        if any(abs(r["k"] - k) <= 12 for r in events):
            continue
        near = slice(i - 5, i + 1)
        grip = np.linalg.norm(blade["grip_world"][near] - h[near, 1], axis=1)
        support = np.linalg.norm(p[near] - h[near, 0], axis=1)
        away = np.linalg.norm(p[i + 6 : i + 12] - p[i], axis=1)
        retreat = float(np.median(away))
        up = float(np.median(blade["up"][near, 2]))
        hold = float(np.median(support))
        gap = float(np.median(grip))
        # Require substantial withdrawal. Oscillation in a fixed kerf is
        # one stroke sequence, even if the heel touches the board repeatedly.
        reason = None
        if up < 0.25 or gap > 40.0 or hold > 170.0 or np.max(np.median(gaps[near], axis=0)) > 4.0:
            reason = "no upright held blade"
        elif retreat < 44.25:
            reason = "no withdrawal"
        mass = material(s, blade, i) if reason is None else None
        if mass is not None and mass < 12:
            reason = "no material across blade"
        history.append(
            dict(
                peak=k,
                clearance_mm=float(z[i]),
                withdrawal_mm=retreat,
                up=up,
                grip_error_mm=gap,
                support_mm=hold,
                material=mass,
                reject=reason,
            )
        )
        if reason is not None:
            continue
        # Timestamp the last descent, not the end of the dwell on the board.
        j = i
        while j > i - 5 and z[j - 1] < z[i] + 6:
            j -= 1
        t = int(keys[j])
        if any(abs(r["k"] - t) < 12 for r in events):
            history[-1]["reject"] = "same stroke"
            continue
        events.append(
            dict(
                k=t,
                window=[t - 2, k + 2],
                peak=k,
                cue="edge_retreat",
                strength=retreat / 44.25,
                material=mass,
                clearance_mm=float(z[i]),
            )
        )
    return sorted(events, key=lambda e: e["k"]), history


def run(s):
    p = D / "visual_input"
    stream = dict(np.load(p / (s + ".npz")))
    blade = independent(s, stream)
    events, history = propose(s, stream, blade)
    dump(
        p / (s + ".json"),
        dict(
            clip=s,
            frames=len(stream["keys"]),
            first=int(stream["keys"][0]),
            last=int(stream["keys"][-1]),
            events=events,
            valleys=history,
        ),
    )
    print(s, [(e["k"], e["cue"]) for e in events], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
