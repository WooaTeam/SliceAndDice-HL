"""Validated, immutable cut lineage with dense rigid transforms, explicit uncertainties and sub-frame births."""

from cutbase import *
from cutmesh import build
from scipy.spatial.transform import Rotation, Slerp
from scipy.interpolate import PchipInterpolator

MODES = ("inactive", "observed", "resting", "supported", "occluded", "unresolved")


def scene_path(s):
    return D / "decisions" / s / "scene.json"


def current(s):
    return load(scene_path(s))


def check_graph(z, lo, hi, views=gem):
    birth = {a["id"]: lo for a in z["roots"]}
    death = {}
    source = {j: j for j in birth}
    parents = {}
    alive = set(birth)
    if len(birth) != len(z["roots"]) or not alive:
        raise ValueError("Root ID error")
    last = -10
    for ev in z["cuts"]:
        k = ev["k"]
        j = ev["parent"]
        l = ev["neg"]
        r = ev["pos"]
        n = ev["normal"]
        if not (
            isinstance(k, int)
            and j in alive
            and k >= last
            and birth[j] < k <= hi
            and {l, r}.isdisjoint(birth)
            and l != r
        ):
            raise ValueError(f"Bad event order or fragment reuse {j} @ {k}")
        if (
            np.shape(n) != (3,)
            or not np.isfinite(n).all()
            or not np.isfinite(ev["offset"])
            or abs(np.linalg.norm(n) - 1) > 0.004
        ):
            raise ValueError("Unit cut normal required")
        if not ev["window"][0] <= k <= ev["window"][1] or not ev["evidence"].strip():
            raise ValueError("Interval/evidence missing")
        if not 0 < float(ev.get("subframe", 0.15)) < 1:
            raise ValueError("subframe range")
        last = k
        death[j] = k - 1
        alive.remove(j)
        alive.update([l, r])
        for i in (l, r):
            parents[i] = j
            birth[i] = k
            source[i] = source[j]
    for j in alive:
        death[j] = hi
    if set(z["tracks"]) != set(birth):
        raise ValueError("Missing or extraneous node")
    for j, a in z["tracks"].items():
        if not j.isascii() or not j.replace("_", "").replace("-", "").isalnum():
            raise ValueError(j)
        keys = [b["k"] for b in a]
        if (
            not keys
            or not all(isinstance(v, (int, np.integer)) for v in keys)
            or keys != sorted(set(keys))
            or keys[0] < birth[j]
            or keys[-1] > death[j]
        ):
            raise ValueError(f"Out of life or missing poses of {j}")
        for b in a:
            r = np.asarray(b["R"])
            p = np.asarray(b["p"])
            mode = b["mode"]
            if (
                r.shape != (3, 3)
                or not np.isfinite(r).all()
                or abs(np.linalg.det(r) - 1) > 0.0002
                or np.max(abs(r.T @ r - np.eye(3))) > 0.0002
            ):
                raise ValueError(f"Invalid SO3 {j}")
            if p.shape != (3,) or not np.isfinite(p).all() or mode not in MODES[1:]:
                raise ValueError(f"Invalid state {b}")
            if not set(b.get("views", [])) <= set(views):
                raise ValueError(
                    f"Camera outside reconstruction protocol at {j}/{b['k']} {b.get('views')}"
                )
    return birth, death, parents, source


def rotangle(a, b):
    r = a.swapaxes(-2, -1) @ b
    return np.arccos(((np.trace(r, axis1=-2, axis2=-1) - 1) * 0.5).clip(-1, 1))


def slerp(r, s, f):
    R = Rotation.from_matrix(np.array(r))
    return (
        R
        * Rotation.from_rotvec(
            (R.inv() * Rotation.from_matrix(np.array(s))).as_rotvec() * np.asarray(f)[..., None]
        )
    ).as_matrix()


def translate(r, p):
    T = np.tile(np.eye(4), np.shape(r)[:-2] + (1, 1))
    T[..., :3, :3] = r
    T[..., :3, 3] = p
    return T


class Timeline:
    def __init__(self, scene, span=None, views=gem):
        self.s = s = scene["clip"]
        self.z = scene
        self.lo, self.hi = (meta(s)["first"], meta(s)["last"]) if span is None else span
        self.views = list(views)
        self.birth, self.death, self.parents, self.source = check_graph(
            scene, self.lo, self.hi, self.views
        )
        self.mesh = build(scene)
        self.names = list(self.mesh)
        self.ids = {n: i for i, n in enumerate(self.names)}
        self.keys = np.arange(self.lo, self.hi + 1)
        self.root = {x["id"]: x for x in scene["roots"]}
        self.cuts = {t["parent"]: t for t in scene["cuts"]}
        self.split = {n: v["k"] - 1 + v.get("subframe", 0.15) for n, v in self.cuts.items()}
        size = (len(self.keys), len(self.names))
        self.T = np.full((*size, 4, 4), np.nan)
        self.anchor = np.zeros(size, "?")
        self.mode = np.zeros(size, "u1")
        self.nviews = np.zeros(size, "u1")
        self.used = np.zeros((*size, len(self.views)), bool)
        self.gap = np.zeros(size, np.int32)
        for j, n in enumerate(self.names):
            a = scene["tracks"][n]
            keys = np.array([e["k"] for e in a])
            xyz = np.array([e["p"] for e in a])
            RR = np.array([e["R"] for e in a])
            life = np.arange(self.birth[n], self.death[n] + 1)
            rows = life - self.lo
            self.anchor[keys - self.lo, j] = True
            x = life.clip(*keys[[0, -1]])
            if len(keys) == 1:
                p = xyz[:1].repeat(len(x), 0)
                r = RR[:1].repeat(len(x), 0)
            else:
                # PCHIP preserves exact static spans. Round edges are never exchanged across IDs.
                p = PchipInterpolator(keys, xyz)(x)
                r = Slerp(keys, Rotation.from_matrix(RR))(x).as_matrix()
            self.T[rows, j] = translate(r, p)
            for idx, k in enumerate(life):
                i = k - self.lo
                l = max(np.searchsorted(keys, k, side="right") - 1, 0)
                u = min(np.searchsorted(keys, k), len(a) - 1)
                A, B = a[l], a[u]
                cams = set(A["views"]) & set(B["views"])
                self.gap[i, j] = max(int(k - keys[l]), int(keys[u] - k))
                if k < keys[0] or k > keys[-1]:
                    mode = "unresolved"
                    cams.clear()
                elif l == u:
                    mode = A["mode"]
                elif any(b["mode"] == "unresolved" for b in [A, B]):
                    mode = "unresolved"
                elif any(b["mode"] == "occluded" for b in [A, B]):
                    mode = "occluded"
                elif np.linalg.norm(xyz[l] - xyz[u]) < 0.65 and rotangle(RR[l], RR[u]) < 0.015:
                    mode = "resting"
                elif keys[u] - keys[l] > 14:
                    mode = "occluded"
                else:
                    mode = "supported"
                self.mode[i, j] = MODES.index(mode)
                if self.anchor[i, j]:
                    self.nviews[i, j] = len(cams)
                    self.used[i, j] = [c in cams for c in self.views]
        self.active = self.mode > 0
        self.seed = self.T.copy()
        self.check()

    def branch(self, k):
        return [
            j
            for j in self.names
            if self.split.get(self.parents.get(j), -np.inf) <= k < self.split.get(j, np.inf)
        ]

    def birth_transform(self, n):
        m = self.parents[n]
        T = self.T[self.death[m] - self.lo, self.ids[m]].copy()
        T[:3, 3] += T[:3, :3] @ (self.mesh[n].centroid - self.mesh[m].centroid)
        return T

    def at(self, k):
        """Return transforms of local = canonical minus this segment's volume centroid. Supports 30Hz and shutter times."""
        k = np.clip(k, self.lo, self.hi)
        if k == int(k):
            i = int(k) - self.lo
            return {self.names[j]: self.T[i, j] for j in np.flatnonzero(self.active[i])}
        out = {}
        for n in self.branch(k):
            j = self.ids[n]
            if k < self.birth[n]:
                A = self.birth_transform(n)
                B = self.T[self.birth[n] - self.lo, j]
                t0 = self.split[self.parents[n]]
                alpha = (k - t0) / (self.birth[n] - t0)
            elif k >= self.death[n]:
                out[n] = self.T[self.death[n] - self.lo, j]
                continue
            else:
                a = int(k)
                i = a - self.lo
                alpha = k - a
                A, B = self.T[i : i + 2, j]
            out[n] = translate(
                slerp(A[:3, :3], B[:3, :3], alpha), A[:3, 3] * (1 - alpha) + B[:3, 3] * alpha
            )
        return out

    def check(self):
        count = len(self.root) + np.searchsorted(
            [t["k"] for t in self.z["cuts"]], self.keys, side="right"
        )
        ok = self.active
        r = self.T[ok][:, :3, :3]
        if np.any(np.linalg.det(r) <= 0.0) or not np.allclose(
            r.transpose(0, 2, 1) @ r, np.eye(3), atol=2.1e-4
        ):
            raise ValueError("non-rigid pose")
        if np.any(ok.sum(1) != count) or not np.isfinite(self.T[ok]).all():
            raise ValueError("gaps in lineage")
        V = np.array([self.mesh[n].volume for n in self.names])
        if np.max(abs((ok @ V) / (ok[0] @ V) - 1)) > 1e-6:
            raise ValueError("missing or duplicate volume")
        for n in self.parents:
            a = self.birth_transform(n)
            b = self.split[self.parents[n]]
            if self.branch(b).count(n) != 1:
                raise ValueError(f"missing {n} in split")
            norm = np.linalg.norm(a - self.at(b)[n])
            if norm > 3e-4:
                raise ValueError(f"birth discontinuity {norm}")
        return True

    def loadfit(self, folder):
        f = D / folder / self.s / "tracks.npz"
        data = np.load(f)
        if (
            data["names"].tolist() != self.names
            or not np.array_equal(data["keys"], self.keys)
            or not np.allclose(self.seed, data["seed"], equal_nan=True)
        ):
            raise ValueError("stale decision cache")
        self.T = data["T"].copy()
        self.check()
        return self

    def playback(self, k):
        """Optional subframe-only support corrections. Never used to grade a real observation."""
        poses = self.at(k)
        f = int(round(k * 3))
        if f % 3 == 0 or abs(k * 3 - f) > 1.0e-7:
            return poses
        for name, delta in getattr(self, "preview_shift", {}).get(str(f), {}).items():
            pose = poses[name].copy()
            pose[:3, 3] += np.asarray(delta)
            poses[name] = pose
        return poses

    def save(self, folder, **extras):
        self.check()
        dst = D / folder / self.s
        dst.mkdir(parents=True, exist_ok=True)
        temp = dst / f"tmp{os.getpid()}.npz"
        np.savez_compressed(
            temp,
            keys=self.keys,
            names=self.names,
            modes=MODES,
            mode=self.mode,
            active=self.active,
            views=self.views,
            anchor=self.anchor,
            nviews=self.nviews,
            used=self.used,
            T=self.T,
            seed=self.seed,
            gap=self.gap,
            **extras,
        )
        temp.replace(dst / "tracks.npz")
        dump(dst / "decisions.json", self.z)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        q = Timeline(current(s))
        q.save("seed")
        print(s, len(q.mesh), q.active.sum(), q.anchor.sum(), np.bincount(q.mode.ravel()))
