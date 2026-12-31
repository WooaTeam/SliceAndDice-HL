"""Stage II. Two-sided propagation + contact with a *finite*, uncertain cut."""

from world import *
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def normalized(x):
    return np.log1p(np.square(x))


def rot_interp(A, B, t):
    R = Rotation.from_matrix(A.T @ B)
    return A @ Rotation.from_rotvec(t * R.as_rotvec()).as_matrix()


def combine(p, q, t):
    r = rot_interp(matrix(p), matrix(q), t)
    return np.r_[p[:3] * (1 - t) + q[:3] * t, angular(r[:, 0], r[:, 1])]


def palm_motion(joints, a, b):
    # Estimate orientation from all fingers except the tips. Reject reflection.
    J = np.array([0, 1, 2, 3, 5, 6, 7, 10, 11, 12, 15, 16, 17, 20, 21, 22])
    X = joints[a, J]
    Y = joints[b, J]
    u, sv, vt = np.linalg.svd((Y - Y.mean(0)).T @ (X - X.mean(0)))
    R = (u * [1, 1, np.linalg.det(u @ vt)]) @ vt
    err = np.median(norm((X - X.mean(0)) @ R.T - (Y - Y.mean(0))))
    return rot_interp(np.eye(3), R, 0.87 / (1 + (err / 17) ** 2))


def propagate(p, g, joints, gaps, a, b):
    # One step in the hand frame. Attenuate use of the hand if it has released.
    offset = p[:3] - g[a]
    L = local(g[a][None, :], p)[0]
    d = norm((L - [-54, 25, 4]) * [0.42, 1, 1])
    weight = 1.0 / (1 + (d / 46) ** 4)
    if closest(p) < 3 and abs(p[5]) > 70 and p[2] < 12:
        weight *= 0.28
    R = palm_motion(joints, a, b)
    R = rot_interp(np.eye(3), R, weight / (1 + 0.11 * (gaps[a] + gaps[b])))
    m = R @ matrix(p)
    return floor(np.r_[g[a] + weight * (g[b] - g[a]) + R @ offset, angular(m[:, 0], m[:, 1])])


def cut_seeds(h, g, loc):
    n = h.normal.copy()
    # A cut with a large discrepancy between handle and plane may be wrong.
    # In that case rotate toward grip-to-fruit, not toward the projected cap.
    center = h.center.copy()
    toward = center - g
    toward[2] = 0.0
    if norm(toward) < 28:
        toward = np.cross([0, 0, 1], n)
    axis = unit(toward)
    m = np.cross(axis, [0, 0, 1])
    if m @ n < 0:
        n = -n
    disagreement = abs(n @ (g - center) - loc[2])
    trust = h.confidence / (1 + (disagreement / 22) ** 2)
    yaw_n = np.degrees(np.arctan2(n[1], n[0]))
    yaw_h = np.degrees(np.arctan2(m[1], m[0])) - np.degrees(
        np.arcsin(np.clip(loc[2] / max(38, norm(toward)), -0.25, 0.25))
    )
    yaw = yaw_h + ((yaw_n - yaw_h + 180) % 360 - 180) * (0.12 + 0.74 * trust)
    roll = np.clip(-np.degrees(np.arcsin(np.clip(n[2], -1, 1))), -26, 26)
    # Depth is not equated with the split timestamp. Use the measured hand
    # height to distinguish the end of the stroke from withdrawal.
    clearance = max(2.0, h.bottom)
    reach = max(95.0, LENGTH - loc[0])
    angle = -np.degrees(np.arcsin(np.clip((g[2] - loc[1] - clearance) / reach, -0.19, 0.52)))
    angles = np.array(
        [
            [yaw, angle, roll],
            [yaw, angle * 0.55, roll],
            [yaw, angle * 0.1, 0],
            [yaw_h, angle, 0],
            [yaw_n, angle, roll],
            [yaw, angle * 0.62, -12],
            [yaw, angle * 0.65, 15],
        ]
    )
    p = by_grip(g, angles, loc)
    # Additional hypotheses span tip pivot and full-length board contact.
    q = p.copy()
    q[:, :3] -= np.outer((q[:, :3] - center) @ n, n)
    q[:, 2] += np.maximum(0, clearance - closest(q))
    t = p.copy()
    t[:, 2] += clearance - closest(t)
    return floor(np.r_[p, q, t]), trust


def cut_reward(p, h, g, trust):
    if h is None:
        return np.zeros(len(p))
    f, u = vectors(p)
    n = np.cross(f, u)
    a = h.normal
    z = h.center
    # Distances of two points on the proposed incision from the blade plane.
    width = min(h.radius, 39.0)
    along = unit(np.cross([0, 0, 1], a))
    offset = np.abs(np.sum((p[:, :3] - z) * n, axis=1))
    error = offset + width * abs(n @ along) * 0.68
    angle = norm(np.cross(n, a))
    span = abs(np.sum((p[:, :3] - z) * f, axis=1))
    high = closest(p) - max(0, h.bottom)
    # The pressure interval is broad but asymmetric. Cap every term; no hard snap.
    t = h.dt
    engage = np.exp(-0.5 * (t / (6.7 if t < 0 else 3.3)) ** 2)
    down = np.exp(-0.5 * ((t - 1.25) / 2.3) ** 2)
    near = np.clip((h.top + 70 - g[2]) / 42, 0.22, 1.0)
    loss = (0.31 * h.confidence + 0.69 * trust) * (
        0.46 * normalized(error / 8) + 0.24 * normalized(angle / 0.26)
    )
    loss += 0.25 * normalized(np.maximum(0, span - 26) / 15) + 0.21 * normalized(
        np.maximum(0, 0.81 - u[:, 2]) / 0.23
    )
    depth = 0.33 * normalized(np.maximum(0, high - 4) / 10)
    return -near * (engage * np.minimum(2.4, loss) + down * np.minimum(1.45, depth))


def turn(p, alpha):
    # Spin about the tip-butt line: both endpoints stay fixed. Reflectance
    # and a single narrow silhouette frequently leave this dof ambiguous.
    tip, _, butt, *_ = endpoints(p)
    axis = unit(tip - butt)
    R = Rotation.from_rotvec(np.radians(alpha)[:, None] * axis).as_matrix() @ matrix(p)
    return floor(np.c_[tip - LENGTH * 0.5 * R[:, :, 0], angular(R[:, :, 0], R[:, :, 1])])


class Bridge:
    def __init__(self, s, mask_radius=-1, plane=True, reverse=True, *, independent=False):
        a = context(s)
        self.s = s
        self.k = a["keys"]
        self.gap = a["d"]
        self.g = a["g"]
        self.rest = a["rest"]
        self.lo, self.hi = a["span"]
        self.ids = np.arange(self.lo, self.hi + 1)
        if independent and (plane or mask_radius >= 0):
            raise ValueError("Independent observation pass cannot use cuts or cut-based masks")
        self.hints, self.events = ({}, np.empty(0, int)) if independent else hints(s)
        self.plane = plane
        self.reverse = reverse
        self.hidden = np.zeros(len(self.k), bool)
        if len(self.events):
            self.hidden = (
                np.min(abs(np.arange(len(self.k))[:, None] - self.events), axis=1) <= mask_radius
            )
        self.q = dict(np.load(clipdir(s) / "observed.npz"))
        p, v = self.q["p"], self.q["v"]
        # Drop knife observations BEFORE selecting anchors and estimating grip.
        p[self.hidden[self.ids]] = 0
        v[self.hidden[self.ids]] = 0
        raw = np.load(D / "visual_input" / f"{s}.npz")
        joints = raw["hands"][:, 1].copy()
        valid = np.flatnonzero(np.isfinite(joints).all((1, 2)))
        if not len(valid):
            raise ValueError("no hand")
        for vec in joints.reshape(len(joints), -1).T:
            vec[:] = np.interp(np.arange(len(vec)), valid, vec[valid])
        self.joints = joints
        # Visible anchor test: two separated views, a grasp or verified rest.
        best = p[:, 0]
        score = v[:, 0]
        centers = raw["centers"][self.ids][:, [gem.index(c) for c in CAMS]]
        dirs = unit(centers - best[:, None, :3])
        hit = score > 0.48
        sep = np.abs(dirs @ dirs.swapaxes(1, 2)) < np.cos(np.deg2rad(23))
        pair = (hit[:, :, None] & hit[:, None, :] & sep).any((1, 2))
        l = local(self.g[self.ids, None], best)[:, 0]
        grasp = (norm((l - LOC) * [0.65, 1, 1]) < 36) & (self.gap[self.ids] <= 2)
        still = norm(geometry(best)[:, None] - geometry(self.rest)).min(1) < 9
        seed = pair & (grasp | still) & (score.sum(1) > 1.43)
        # Discard isolated or flipping anchors. Neighbours inside the dropout
        # are excluded even for the consistency check.
        geom = geometry(best)
        support = np.zeros(len(best), bool)
        for delta in [1, 2, 3]:
            match = (
                seed[delta:]
                & seed[:-delta]
                & (norm(geom[delta:] - geom[:-delta]) < 23.0 + delta * 27)
            )
            support[:-delta] |= match
            support[delta:] |= match
        seed &= support
        strong = seed & grasp & ~still & (self.gap[self.ids] == 0)
        self.loc = np.median(l[strong], axis=0) if strong.sum() > 9 else LOC
        self.anchor = np.zeros(len(self.k), bool)
        self.anchor[self.ids] = seed
        self.anchor[: self.lo] = self.anchor[self.hi + 1 :] = True
        self.pos = np.tile(self.rest[0], (len(self.k), 1))
        self.pos[self.ids] = best
        self.pos[self.hi + 1 :] = self.rest[1]
        timeline = np.arange(len(self.k))
        self.left = np.maximum.accumulate(timeline * self.anchor)
        self.right = np.minimum.accumulate(np.where(self.anchor, timeline, len(timeline))[::-1])[
            ::-1
        ]
        assert not np.any(self.anchor & self.hidden)
        self.refs = {}
        for i in self.ids:
            L, R = self.left[i], self.right[i]
            if L == R:
                self.refs[i] = np.repeat(self.pos[i, None], 5, 0)
                continue
            # Propagate in both directions through the obscured interval. The
            # nearer endpoint is the stronger one. Never upgrade inferred poses
            # into a measured endpoint.
            f = propagate(self.pos[L], self.g, joints, self.gap, L, i)
            b = propagate(self.pos[R], self.g, joints, self.gap, R, i) if reverse else f
            t = (i - L) / (R - L)
            l, r = self.pos[L], self.pos[R] if reverse else self.pos[L]
            self.refs[i] = floor(
                np.array(
                    [
                        combine(f, b, t),
                        f,
                        b,
                        combine(l, r, t),
                        combine(combine(f, b, t), combine(l, r, t), 0.24),
                    ]
                )
            )
        print(
            s,
            "measured anchors",
            seed.sum(),
            "/",
            len(self.ids),
            "grip local",
            self.loc.round(1),
            "forced hidden",
            int(self.hidden.sum()),
            "plane",
            plane,
            "reverse",
            reverse,
            flush=True,
        )

    def admission(self, i):
        return self.hints.get(i) if self.plane else None

    def optimize(self, i):
        j = i - self.lo
        g = self.g[i]
        gap = self.gap[i]
        h = self.admission(i)
        r = self.refs[i]
        if h is not None:
            cuts, trust = cut_seeds(h, g, self.loc)
        else:
            cuts, trust = np.empty((0, 6)), 0
        hidden = self.hidden[i]
        direct = self.q["p"][j] if not hidden else np.empty((0, 6))
        bases = np.r_[r, cuts, direct, self.rest]
        # Reopen all five views at the same hand-centered crop as in stage I.
        v = None if hidden else views(self.s, int(self.k[i]), by_grip(g, [39, -5, 0], LOC), True)
        dist = min(i - self.left[i], self.right[i] - i) if self.reverse else i - self.left[i]
        weight = (0.16 + 0.20 / (1.0 + dist * 0.25)) if not self.anchor[i] else 0.19

        def cost(P):
            M = geometry(P)
            a = norm(M - geometry(r[0]))
            b = norm(M - geometry(r[3]))
            still = norm(M[:, None] - geometry(self.rest)).min(axis=1)
            dx = world_grip(P, self.loc) - g
            f, u = vectors(P)
            dx2 = norm(dx) ** 2 + 0.55 * np.sum(np.cross(f, u) * dx, axis=1) ** 2
            hold = 0.43 * np.log1p(dx2 / (17.0 + gap * 2.5) ** 2)
            # Permit stationary poses with no hand only at actual resting places.
            hold = np.minimum(hold, 0.23 + 0.45 * normalized(still / 8))
            continuity = weight * np.minimum(
                4.0, 0.85 * normalized(a / 23) + 0.15 * normalized(b / 32)
            )
            fit = cut_reward(P, h, g, trust)
            visual = likelihood(v, P).sum(1) if v else np.zeros(len(P))
            return visual + fit - continuity - hold - 0.12 * np.maximum(0, -u[:, 2])

        rng = np.random.default_rng(710 + i)
        p = bases
        for scale in (1, 0.54, 0.27, 0.12, 0):
            w = cost(p)
            idx = diverse(p, w, 13)
            if not scale:
                break
            top = p[idx]
            p = floor(
                np.r_[
                    bases,
                    top,
                    top[rng.integers(0, 11, 115)]
                    + rng.normal(size=(115, 6)) * [8, 10, 8, 7, 7, 15] * scale,
                ]
            )
        # Propagate roll alternatives of the best fit through the chain.
        # A lower local silhouette score can avoid an impossible flip later.
        spin = turn(p[idx[0]], np.arange(45, 360, 45))
        special = np.r_[r[:1], self.rest, spin]
        return np.r_[p[idx[:9]], special], np.r_[w[idx[:9]], cost(special)]
