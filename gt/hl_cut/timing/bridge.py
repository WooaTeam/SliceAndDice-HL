"""Convert detected times and current scene geometry to agent_cut.Timeline splits.

The caller owns initialization and tracking. Never infer a split by observing a
trajectory's termination. Only consume the live state *before* each proposal.
"""

from copy import deepcopy

import numpy as np

from .features import GRIP, project
from .observe import KNIFE
from .trigger import detect

if __package__ == "timing":
    from policy.v3.solver import infer
else:
    from ..policy.v3.solver import infer


def packet(stream, q, parent, k, tool_hand=1):
    """Supply exactly the v3 fields in the frame of the last uncut mesh."""
    keys = stream["keys"]
    rows = np.flatnonzero((keys < k) & (keys >= max(q.birth[parent], k - 15)))
    if not len(rows) or keys[rows[-1]] != k - 1:
        raise ValueError("Missing parent history up to k-1")
    obs = {
        name: stream[name][rows]
        for name in ("hands", "centers", "rays", "areas", "scores", "usable", "exposure")
    }
    obs["exposure"] = obs["exposure"] - k / 10.0
    obs["usable"] = obs["usable"] & (obs["exposure"] < 0)
    obs["hand"] = obs["hands"][:, tool_hand, GRIP].mean(axis=1)
    obs["times"] = (keys[rows] - k) / 10.0
    poses = q.T[keys[rows] - q.lo, q.ids[parent]]
    if not np.isfinite(poses).all():
        raise ValueError("Missing live pose")
    obs["motion"] = poses[-1] @ np.linalg.inv(poses)
    mesh = q.mesh[parent]
    obs["vertices"] = mesh.local @ poses[-1, :3, :3].T + poses[-1, :3, 3]
    obs["faces"] = mesh.faces
    return obs


def _rank(stream, obs, k, tool_hand):
    """Prefer material held near the grip and touched by the observed blade."""
    vertices = obs["vertices"]
    grip = obs["hand"]
    support = obs["hands"][:, 1 - tool_hand, GRIP].mean(axis=1)
    dist = []
    for i in range(max(0, len(grip) - 6), len(grip)):
        if not np.isfinite([support[i], grip[i]]).all():
            continue
        hold, tool = (
            np.stack([support[i], grip[i]]) @ obs["motion"][i, :3, :3].T + obs["motion"][i, :3, 3]
        )
        target = 0.6 * hold + 0.4 * tool
        target[2] *= 0.6
        dist.append(np.linalg.norm(vertices - target, axis=1).min())
    if not dist or np.median(dist) > 85.0:
        return None
    row = np.searchsorted(stream["keys"], k - 1)
    views = project(stream, row, vertices)
    blade = ((views & KNIFE) != 0).any(axis=1) & obs["usable"][-1]
    return float(np.median(dist) - 5 * blade.sum())


def _anchor(k, r, p):
    return dict(k=int(k), R=r.tolist(), p=p.tolist(), views=[], mode="unresolved")


def _retain_updates(q, scene, k):
    """An upstream optimizer can update T without changing the input anchors."""
    for name, col in q.ids.items():
        live = q.active[:, col] & (q.keys < k)
        if np.array_equal(q.T[live, col], q.seed[live, col]):
            continue
        anchors = {a["k"]: a for a in scene["tracks"][name]}
        for tick, pose in zip(q.keys[live], q.T[live, col]):
            a = _anchor(tick, pose[:3, :3], pose[:3, 3])
            if tick in anchors:
                anchors[tick].update(p=a["p"], R=a["R"])
            else:
                anchors[tick] = a
        scene["tracks"][name] = [anchors[t] for t in sorted(anchors)]


def _split(q, event, parent, plane):
    """Transform the world plane into the persistent canonical root coordinates."""
    from cutmesh import clip

    k = event["k"]
    pose = q.T[k - 1 - q.lo, q.ids[parent]]
    r, center = pose[:3, :3], pose[:3, 3]
    mesh = q.mesh[parent]
    n = r.T @ plane[:3]
    d = float(plane[3] - plane[:3] @ center + n @ mesh.centroid)
    z = deepcopy(q.z)
    _retain_updates(q, z, k)
    number = len(z["cuts"]) + 1
    neg, pos = f"hl_{number}_a", f"hl_{number}_b"
    while neg in q.ids or pos in q.ids:
        neg, pos = "_" + neg, "_" + pos
    children = [(neg, clip(mesh, n, d, number)), (pos, clip(mesh, -n, -d, number))]
    track = [a for a in z["tracks"][parent] if a["k"] < k]
    if not track or track[-1]["k"] < k - 1:
        track.append(_anchor(k - 1, r, center))
    z["tracks"][parent] = track
    for name, piece in children:
        piece.check()
        # Child seed is continuous at birth. Later motion belongs to the tracker.
        p = center + r @ (piece.centroid - mesh.centroid)
        z["tracks"][name] = [_anchor(k, r, p)]
    z["cuts"].append(
        dict(
            k=k,
            window=event["window"],
            parent=parent,
            neg=neg,
            pos=pos,
            normal=n.tolist(),
            offset=d,
            evidence=f"HL {event['cue']}, hand descent {event['descent_mm']:.1f} mm, "
            f"opening {event['opening_mm']:.1f} mm, v3 pre-switch plane",
        )
    )
    return type(q)(z, span=(q.lo, q.hi), views=q.views)


def apply_event(stream, q, event, tool_hand=1):
    """Return a fresh Timeline or the unchanged input with a rejection reason."""
    k = event["k"]
    if not q.lo < k <= q.hi or (q.z["cuts"] and q.z["cuts"][-1]["k"] >= k):
        raise ValueError("Expected a new event in chronological order")
    choices = []
    for parent in q.branch(k - 1):
        obs = packet(stream, q, parent, k, tool_hand)
        rank = _rank(stream, obs, k, tool_hand)
        if rank is None:
            continue
        plane, diag = infer(obs)
        if not diag["fallback"]:
            choices.append((rank, parent, plane, diag))
    if not choices:
        return q, dict(**event, accepted=False, reason="no nearby parent with blade evidence")
    for rank, parent, plane, diag in sorted(choices, key=lambda c: c[0]):
        try:
            result = _split(q, event, parent, plane)
        except (KeyError, ValueError):
            continue
        return result, dict(
            **event, accepted=True, parent=parent, plane=plane.tolist(), rank=rank, geometry=diag
        )
    return q, dict(**event, accepted=False, reason="no valid closed split")


def initialize(stream, seed, tool_hand=1, advance=None):
    """Detect the times without a scene, then apply them to an unsplit Timeline.

    Optional advance(q, k) returns the current Timeline with object motion
    updated through k. It must preserve the previously accepted cuts.
    """
    if seed.z["cuts"]:
        raise ValueError("Provide uncut roots, not an existing event table")
    q, log = seed, []
    for event in detect(stream, tool_hand):
        if advance is not None:
            q = advance(q, event["k"] - 1)
        q, entry = apply_event(stream, q, event, tool_hand)
        log.append(entry)
    return q, log


def from_scene(scene, stream=None, tool_hand=1, advance=None):
    """Entry point for the five-Gemini reconstruction in the agent_cut environment."""
    from timeline import Timeline
    from .native import observe

    if scene.get("cuts"):
        raise ValueError("Do not provide predetermined cuts")
    if stream is None:
        stream = observe(scene["clip"])
    span = (int(stream["keys"][0]), int(stream["keys"][-1]))
    seed = Timeline(dict(scene, cuts=[]), span=span)
    result, log = initialize(stream, seed, tool_hand, advance)
    result.surface_guard = True
    return result, log
