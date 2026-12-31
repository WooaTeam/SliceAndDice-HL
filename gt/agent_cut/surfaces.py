"""RGB-D image evidence and calibration diagnostics. Never measures fitting quality against a synthetic depth map."""

from cutbase import *
from cutcam import marker, pose, cam
from raster import Buffer, CameraView
from concurrent.futures import ProcessPoolExecutor
from semantic import read_masks, path_mask
import cv2 as cv

cv.setNumThreads(1)


@lru_cache(40)
def alignment(s, c):
    d = D / "inputs" / s / c
    clock = load(d / "clock.json")
    if c in tracks:
        return {int(i): (x[0], np.nan) for i, x in clock.items()}
    depth = load(d / "depth_clock.json")
    return {int(i): (x[0], depth[i][0]) for i, x in clock.items()}


def depth_pic(s, c, k):
    if c in tracks:
        return None
    r, d = alignment(s, c)[int(k)]
    if abs(r - d) > 0.004:
        return None
    p = D / "inputs" / s / c / "depth" / f"{k:05d}.npy"
    return np.load(p, mmap_mode="r")


def zcheck(args):
    # Compare measured depth to the *printed board*, not fruit or table, at the instant of each exposure.
    s, c = args
    rec = []
    for k in range(first, meta(s)["last"] + 1, 1 if c == "WG" else 5):
        d = depth_pic(s, c, k)
        if d is None:
            continue
        v = CameraView(s, c, k, True)
        m = marker(s)
        T = v.T @ np.linalg.inv(m)
        n = T[:3, 2]
        corners = np.array([[5, 5, 0], [175, 5, 0], [175, 130, 0], [5, 130, 0.0]])
        verts = (corners - m[:3, 3]) @ m[:3, :3]
        uv = v.map(verts)[0]
        x, y = np.maximum(uv.min(0).astype("i"), 0)
        x1, y1 = np.minimum(uv.max(0).astype("i") + 1, [v.w, v.h])
        if x1 <= x or y1 <= y:
            continue
        Y, X = np.mgrid[y:y1, x:x1]
        local = np.stack([(X - v.cx[0]) / v.f[0], (Y - v.cx[1]) / v.f[1], np.ones_like(X)], -1)
        true = (n @ T[:3, 3]) / (local @ n)
        q = (local * true[..., None] - T[:3, 3]) @ T[:3, :3]
        ok = (abs(q[..., 0] - 90) < 76) & (abs(q[..., 1] - 67.5) < 56)
        depth = d[y:y1, x:x1]
        use = ok & (depth > 50) & (depth < 2900)
        if use.sum() < 90:
            continue
        err = depth[use] - true[use]
        zm = np.median(err)
        mad = np.median(abs(err - zm))
        rec.append([k, use.sum(), np.median(true[use]), zm, mad, np.percentile(abs(err), 90)])
    data = np.array(rec)
    out = D / "depth_check" / s
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / (c + ".npy"), data)
    if not data.size:
        print(s, c, "No usable checkerboard depth samples")
        return
    print(
        s,
        c,
        len(data),
        np.percentile(data[:, 3], [10, 50, 90]).round(1),
        np.median(data[:, 4]).round(1),
        flush=True,
    )


@lru_cache(40)
def bias_stats(s, c):
    f = D / "depth_check" / s / (c + ".npy")
    if not f.is_file() and config(s):
        return (0.0, 18.0)
    a = np.load(f)
    if a.size == 0:
        return (0.0, 18.0)
    valid = (abs(a[:, 3]) < 32) & (a[:, 4] < 25)
    a = a[valid]
    if not len(a):
        return (0.0, 18.0)
    return float(np.median(a[:, 3])), float(np.median(a[:, 4]))


def rgb_at_depth(v, uv, z):
    d = v.native.d
    r = np.array(d[2:11]).reshape(3, 3)
    local = np.column_stack([(uv - v.cx) / v.f, np.ones(len(z))]) * z[:, None]
    return v.native.project(local @ r.T + d[11:14])


def region(v, pts, margin=14):
    if not len(pts):
        return None
    x, y = np.maximum(np.floor(pts.min(0)).astype(int) - margin, 0)
    r, b = np.minimum(np.ceil(pts.max(0)).astype(int) + margin, [v.w, v.h])
    return None if r <= x or b <= y else (x, y, r, b)


def projected(Q, poses, v, margin=14, bary=False):
    parts = []
    uv = []
    for name, A in poses.items():
        m = Q.mesh[name]
        j = Q.ids[name]
        p, z = v.map(m.local @ A[:3, :3].T + A[:3, 3])
        parts.append((j, m, A, p, z))
        uv.append(p)
    roi = region(v, np.concatenate(uv), margin)
    if roi is None:
        return
    out = Buffer(v, roi, bary)
    for part in parts:
        out.direct(*part)
    return out


def masks(s, c, k, threshold=0.41):
    if not path_mask(s, c, k).is_file():
        return None
    roi, t, score, m = read_masks(s, c, k)
    x, y, r, b = roi
    use = (t < 2) & (score >= threshold)
    empty = np.zeros((b - y, r - x), "B")

    def merged(select):
        return m[select].max(0) if np.any(select) else empty

    sem = merged(use)
    hand = merged((t == 3) & (score > 0.41))
    knife = merged((t == 2) & (score > 0.39))
    return dict(
        roi=roi,
        m=m[use],
        score=score[use],
        names=t[use],
        fg=sem,
        hand=hand,
        knife=knife,
        hide=hand | knife,
    )


def sample(m, xy, key="fg", outside=0):
    x, y, r, b = m["roi"]
    uv = np.rint(xy).astype("i")
    X, Y = uv.T
    good = (X >= x) & (Y >= y) & (X < r) & (Y < b)
    res = np.full(len(X), outside, dtype=m[key].dtype)
    res[good] = m[key][Y[good] - y, X[good] - x]
    return res


def cropmask(m, roi, key="fg"):
    x, y, r, b = roi
    x1, y1, r1, b1 = m["roi"]
    out = np.zeros((b - y, r - x), m[key].dtype)
    X, Y = max(x, x1), max(y, y1)
    R, B = min(r, r1), min(b, b1)
    if X < R and Y < B:
        out[Y - y : B - y, X - x : R - x] = m[key][Y - y1 : B - y1, X - x1 : R - x1]
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        list(pool.map(zcheck, [(s, c) for s in IDs for c in gem]))
