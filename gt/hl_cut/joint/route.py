"""Validate a live parent and a v3 plane using the independent finite blade."""

import argparse
from functools import partial

import numpy as np

from cutbase import D
from cutmesh import unit
from gt.hl_cut.joint.events import independent


def sweep(poses, motion, vertices):
    """Pressure samples in the last uncut parent frame, units in mm."""
    R, t = motion[:, :3, :3], motion[:, :3, 3]
    p = np.einsum("nij,nj->ni", R, poses[:, :3, 3]) + t
    axis = poses[:, :3, 0]
    # Roll can be weakly observed on an edge-on blade. Prefer its long axis.
    normals = unit(np.cross(axis, [0.0, 0.0, 1.0]))
    n = np.einsum("nij,nj->ni", R, normals)
    n *= np.where(n @ n[-1] < 0, -1.0, 1.0)[:, None]
    normal = unit(np.median(n, 0))
    offset = np.median(p @ normal)
    spread = np.median(abs(p @ normal - offset))
    angle = np.degrees(np.arccos(np.clip(n @ normal, -1.0, 1.0)))
    d = vertices @ normal - offset
    margin = min(-d.min(), d.max())
    # Test a slab around the finite tip-to-heel segment, swept vertically.
    # A distant object lying on the infinite plane is insufficient.
    delta = vertices[None] - p[:, None]
    local = delta @ R
    x = np.einsum("nvi,ni->nv", local, axis)
    y = np.einsum("nvi,ni->nv", local, normals)
    z = local[:, :, 2]
    inside = (abs(x) < 45.0) & (abs(y) < 14.0) & (z > -5.0)
    across = (inside & (y > 2.0)).any(1) & (inside & (y < -2.0)).any(1)
    good = across & (poses[:, 2, 1] > 0.45) & (poses[:, 2, 3] < 32.0)
    diag = dict(
        hits=int(good.sum()),
        margin_mm=float(margin),
        mad_mm=float(spread),
        angle_mad_deg=float(np.median(angle)),
    )
    ok = good.sum() >= 3 and spread < 7 and margin > 5 and np.median(angle) < 14
    return (np.r_[normal, offset] if ok else None), diag


class Contact:
    def __init__(self, blade):
        self.keys = blade["keys"]
        self.poses = np.zeros((len(self.keys), 3, 4))
        self.poses[:, :, :3] = blade["R"]
        self.poses[:, :, 3] = blade["par"][:, :3]

    def rank(self, e, candidates):
        # Keep the raw support gate separate from the ranking. A near tie in
        # the image can correspond to completely different pieces in depth.
        i = int(np.searchsorted(self.keys, e["k"]))
        self.scores = {}
        self.contacts = {}
        for score, name, obs in candidates:
            length = min(6, len(obs["motion"]))
            edge, check = sweep(
                self.poses[i - length : i], obs["motion"][-length:], obs["vertices"]
            )
            self.contacts[name] = edge, check
            boost = 1.0 + check["hits"] / 6 if edge is not None else 1.0
            if check["margin_mm"] < -12 and check["hits"] == 0:
                boost *= 0.25
            self.scores[name] = float(score * boost)
        return sorted(candidates, key=lambda entry: (self.scores[entry[1]], entry[1]), reverse=True)

    def __call__(self, e, parent, obs, score, plane, diag):
        length = min(6, len(obs["motion"]))
        edge, check = self.contacts[parent.name]
        diag = dict(diag, sweep=check)
        if score > 0.004 and not diag["fallback"]:
            if edge is not None:
                angle = np.degrees(np.arccos(np.clip(abs(edge[:3] @ plane[:3]), 0, 1)))
                check["disagreement_deg"] = float(angle)
                if angle > 45.0 and check["hits"] >= 4:
                    return edge, dict(diag, edge_plane=True, reason="inconsistent blade direction")
            elif score < 0.12 and check["margin_mm"] < -12:
                return None, dict(diag, reject="weak ray support and distant blade")
            return plane, diag
        if edge is None:
            return None, dict(diag, reject="no reliable plane or finite sweep")
        # Require a held piece for an alternative parent without ray support.
        hand = obs["hands"][-length:, 0]
        dist = np.linalg.norm(
            hand[:, :, None]
            - (
                parent.p0[None] @ np.asarray(parent.hist[-length:])[:, :3, :3].transpose(0, 2, 1)
                + np.asarray(parent.hist[-length:])[:, None, :3, 3]
            )[:, None],
            axis=-1,
        )
        gaps = dist.min(axis=(1, 2))
        if not np.isfinite(gaps).any() or np.nanmedian(gaps) > 30.0:
            return None, dict(diag, reject="no hand support near finite sweep")
        return edge, dict(diag, edge_plane=True, reason="insufficient rays")


def main(s, mixed, geometry=True):
    from follow import run

    with np.load(D / "visual_input" / f"{s}.npz") as stream:
        blade = independent(s, stream)
    kwargs = {}
    if mixed:
        from gt.hl_cut.platter.init_mixed import seed

        kwargs.update(initialize=partial(seed, geometry=geometry), export_all=True)
    run(s, contact=Contact(blade), **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("clip")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--legacy-shapes", action="store_true")
    args = parser.parse_args()
    main(args.clip, args.mixed, not args.legacy_shapes)
