"""Independent moving rigid pieces. All motion proposals come from the current images or previous state."""

import numpy as np
from scipy.spatial.transform import Rotation
from timeline import translate
from cutmesh import build, unit
from hulls import components
from vision import shell


def yaw(a):
    return Rotation.from_euler("z", a, degrees=True).as_matrix()


def radius(x):
    return np.linalg.norm(x, axis=-1)


def turn(n):
    a = unit(n)
    axis = np.cross(a, [0, 0, 1])
    return (
        Rotation.from_rotvec(unit(axis) * np.arccos(np.clip(a[2], -1, 1))).as_matrix()
        if radius(axis) > 1e-6
        else np.diag([1.0, np.sign(a[2]), np.sign(a[2])])
    )


def roots(s, k, kind):
    # Category-scale templates. A foreground blob on the table can stay a distractor.
    found = sorted(components(s, k), key=lambda q: -q[3])
    result = []
    apple = kind == "apple"
    for p, r, axis, w, _ in found:
        if w < 90 or r[1] < 18 or (not apple and r[2] < 60):
            continue
        if any(radius(p - a[1][:3, 3]) < (54 if apple else 30) for a in result):
            continue
        name = f"fruit{len(result)}"
        if apple:
            rr = float(np.clip(r[1], 37, 41))
            model = dict(type="apple", radii=[rr, rr, rr * 0.98], taper=0.054, dent=0.058)
            R = np.eye(3)
        else:
            # Standard curved fruit with the narrow stalk at x < 0.
            model = dict(
                type="banana",
                centerline=[
                    [-100, -42, 0, 0],
                    [-96, -39, 0, 6],
                    [-81, -22, 0, 9],
                    [-61, -5, 0, 16],
                    [-30, 7, 0, 19],
                    [0, 11, 0, 20],
                    [30, 9, 0, 19],
                    [63, -1, 0, 16],
                    [76, -9, 0, 11],
                    [82, -13, 0, 3],
                    [84, -14, 0, 0],
                ],
                stalk_positive=False,
            )
            R = yaw(np.degrees(np.arctan2(axis[1], axis[0])))
        result.append((dict(id=name, **model), translate(R, p)))
    return result


class Body:
    def __init__(self, name, m, T, k, source):
        self.name = name
        self.m = m
        self.T = T.copy()
        self.vel = np.zeros(3)
        self.birth = k
        self.source = source
        self.hist = []
        self.records = []
        self.rest = 0
        self.last = -1.0
        pts = shell(m)[:, :3].astype(float)
        self.p0 = pts
        self.axes = np.linalg.eigh(np.cov(pts.T))[1]
        self.extent = np.maximum(6.0, np.ptp(pts @ self.axes, axis=0) * 0.42)
        self.caps = []
        for a in sorted(set(m.material) - {0}):
            i, j, l = m.local[m.faces[np.argmax(m.material == a)]]
            self.caps.append(unit(np.cross(j - i, l - i)))
        self.rad = radius(pts).max()

    def distance(self, hand):
        return radius(hand[:, None, :] - self.p0 @ self.T[:3, :3].T - self.T[:3, 3]).min(1)

    def collide(self, H, others):
        # Conservative soft constraint using oriented interior ellipsoids.
        out = np.zeros(len(H))
        for b in others:
            if b is self:
                continue
            diff = H[:, :3, 3] - b.T[:3, 3]
            if radius(diff).min() > self.rad + b.rad + 12:
                continue
            a = np.einsum("ijk,ij->ik", H[:, :3, :3], diff) @ self.axes / self.extent
            c = diff @ b.T[:3, :3] @ b.axes / b.extent
            d = radius(diff)
            sep = d / np.maximum(0.01, radius(a)) + d / np.maximum(0.01, radius(c)) - d
            out += np.clip(sep, 0, 45) * 0.022
        return out

    def search(self, frame, hands, motion, cloud, others, rng, initial=False):
        B = self.T
        old = B[:3, 3]
        oldR = B[:3, :3]
        dh = self.distance(hands)
        before = self.distance(hands - motion)
        # A grasp going through a large inter-frame displacement may already be
        # far from the last pose. Test contact in the preceding frame too.
        dh = np.minimum(dh, before)
        reach = dh.min() < 93
        age = len(self.hist)
        fresh = age < 10 and bool(self.caps)
        p = [old, old + self.vel]
        r = [oldR, oldR]
        for d, disp in zip(dh, motion):
            if d < 85 and radius(disp) < 190:
                p.append(old + disp)
                r.append(oldR)
        handprior = np.array(p)
        reacquire = (
            not self.caps
            and not initial
            and self.last < 0.50
            and (reach or old[2] > 58 or self.last < 0.19)
        )
        far = []
        # No jumps to unexplained observations unless there is a hand nearby.
        for center, axes, axis, w, _ in cloud:
            if w < 6:
                continue
            fragment = bool(self.caps and frame.apple and 2 <= age < 31 and self.m.volume < 105000)
            if (
                fragment
                and 58 < radius(center - old) < 195
                and w > 80
                and axes[0] > 12
                and axes[1] > 18
                and axes[2] < 56
            ):
                if not any(b is not self and radius(b.T[:3, 3] - center) < 42 for b in others):
                    far.append(center)
                    p.append(center)
                    r.append(oldR)
            if radius(center - old) > (100 if reach or fresh else 28):
                # The maximum cut piece can be as large as a whole fruit in
                # projection. Only consider a well-supported, volumetric, unclaimed instance.
                if not reacquire or abs(center[0]) > 167 or abs(center[1]) > 124:
                    continue
                if frame.apple and (axes[0] < 24 or axes[1] < 31 or w < 150):
                    continue
                if not frame.apple and (axes[2] < 70 or w < 300):
                    continue
                if any(b is not self and radius(b.T[:3, 3] - center) < 42 for b in others):
                    continue
                far.append(center)
            if not self.caps and frame.apple and axes[2] < 26:
                continue
            p.append(center)
            r.append(oldR)
            if not frame.apple and axes[2] > 52 and self.rad > 60:
                theta = np.degrees(np.arctan2(axis[1], axis[0]))
                for orient in (theta, theta + 180):
                    for z in (0.0, 180.0):
                        p.append(center)
                        r.append(
                            yaw(orient) @ Rotation.from_euler("x", z, degrees=True).as_matrix()
                        )
        R0 = np.asarray(r)
        P0 = np.asarray(p)
        if frame.apple and self.caps and (reach or age < 18):
            alts = []
            for cap in self.caps:
                up = turn(oldR @ cap) @ oldR
                alts.extend(yaw([0.0, 90.0, -90.0, 180.0]) @ up)
            rr = np.asarray(alts)
            R0 = np.concatenate([R0, np.repeat(rr, len(p), axis=0)])
            P0 = np.concatenate([P0, np.tile(p, (len(rr), 1))])
        if not frame.apple and initial:
            R0 = np.concatenate([yaw(np.arange(0, 360, 10)) @ np.diag([1, t, t]) for t in (1, -1)])
            P0 = np.repeat(old[None], len(R0), axis=0)
        P = np.vstack([P0, P0])
        R = np.vstack([R0, R0])
        n0 = len(P0)
        up = np.einsum("ij,kj->ik", R[n0:, 2], self.p0).min(1)
        P[n0:, 2] = -up + np.where((abs(P0[:, 0]) < 170) & (abs(P0[:, 1]) < 138), 0.0, -15.0)
        P = np.vstack([P, old])
        R = np.vstack([R, oldR[None]])
        best = -np.inf
        ret = None
        for loop in range(3):
            N = (110 if reach or fresh else 40) if not initial else 320
            idx = rng.integers(len(P), size=N)
            shift = [15.0, 7.0, 3.5][loop] if reach or fresh else [6.0, 3.0, 2.0][loop]
            spin = ([0.41, 0.21, 0.087] if reach or fresh else [0.22, 0.125, 0.060])[loop]
            if frame.apple and not self.caps:
                spin = 0.04
            P = np.vstack([P, P[idx] + rng.normal(size=(N, 3)) * shift])
            R = np.vstack(
                [R, Rotation.from_rotvec(rng.normal(size=(N, 3)) * spin).as_matrix() @ R[idx]]
            )
            board = (abs(P[:, 0]) < 167) & (abs(P[:, 1]) < 119)
            floor = -np.einsum("ij,kj->ik", R[:, 2], self.p0).min(1) + np.where(board, 0.0, -15.0)
            P[:, 2] = np.maximum(P[:, 2], floor - 2.0)
            pin = np.arange(len(P)) >= len(P) - N // 3
            P[pin, 2] = floor[pin]
            H = translate(R, P)
            raw = frame.score(self.m, H)
            err = radius(P[:, None] - handprior).min(1)
            vel = radius(P - old)
            angle = np.arccos(np.clip((np.einsum("ijk,jk->i", R, oldR) - 1) * 0.5, -1.0, 1.0))
            penalty = (0.0022 if reach or fresh else 0.007) * err + (
                0.001 if reach or fresh else 0.002
            ) * vel
            penalty += (0.028 if self.caps or not frame.apple else 0.1) * angle
            if far:
                jump = radius(P[:, None] - np.array(far)).min(1)
                penalty = np.minimum(penalty, 0.19 + 0.009 * jump)
            if initial:
                penalty = 0.0017 * vel
            elif fresh:
                penalty *= 0.66
            if not initial:
                penalty += self.collide(H, others)
            if before.min() < 45 and radius(motion[before.argmin()]) > 24:
                displacement = motion[before.argmin()]
                advantage = 0.15 * np.exp(-0.5 * (radius(P - old - displacement) / 23.0) ** 2)
                penalty -= advantage * np.clip(1.0 - raw, 0.0, 1.0)
            score = raw - penalty - 0.054 * np.clip((P[:, 2] - floor) / 11, 0.0, 1.0) * board
            top = np.argsort(-score)[:7]
            j = top[0]
            if loop == 0:
                oldscore = score[len(P) - N - 1]
                if (
                    not initial
                    and not fresh
                    and not reach
                    and self.rest >= 4
                    and score[j] < oldscore + 0.18
                ):
                    break
            if score[j] > best:
                best = score[j]
                ret = H[j]
                conf = raw[j]
            P = P[top]
            R = R[top]
        if ret is None or (not initial and best < oldscore + (0.005 if reach or fresh else 0.044)):
            ret = B.copy()
            conf = oldscore
        v = ret[:3, 3] - old
        if not initial and radius(v) < 2.6 and np.linalg.norm(ret[:3, :3] - oldR) < 0.14:
            ret = B.copy()
            v = v * 0
        self.vel = v * 0.64 + self.vel * 0.18
        self.rest = self.rest + 1 if radius(v) < 0.01 else 0
        self.T = ret
        self.hist.append(ret.copy())
        self.records.append(float(conf))
        self.last = conf
