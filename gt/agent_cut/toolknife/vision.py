"""Knife evidence. The only view names accepted below are calibrated Gemini cameras.

The model-to-mask and mask-to-model terms are asymmetric. A point predicted
behind a finger or a fruit can be missing without paying a silhouette penalty.
Conversely visible knife pixels are tested against the full rigid profile.
"""

from model import *
from semantic import path_mask

CAMS = ("WG", "SL", "Z4", "99", "ZL")


def semantic(s, c, k, cut, required=False):
    f = path_mask(s, c, k)
    x, y, r, b = cut
    if not f.is_file():
        if required:
            raise FileNotFoundError(str(f))
        return [], np.zeros((b - y, r - x), "u1"), False
    with np.load(f) as m:
        lx, ty, rx, by = map(int, m["roi"])
        la = m["labels"]
        ss = m["scores"]
        bits = m["bits"]
    a = max(x, lx)
    e = max(y, ty)
    d = min(r, rx)
    h = min(b, by)
    oc = np.zeros((b - y, r - x), "u1")
    kn = []
    if (d - a) * (h - e) <= 0:
        return [], oc, True
    width = rx - lx
    first = ((e - ty) * width) // 8
    offset = (e - ty) * width - first * 8
    size = offset + (h - e) * width
    for i, lab in enumerate(la):
        arr = np.unpackbits(bits[i, first : first + (size + 7) // 8], count=size)[offset:].reshape(
            h - e, width
        )[:, a - lx : d - lx]
        if lab == 2:
            yy, xx = np.nonzero(arr)
            if len(yy) >= 7:
                kn.append((float(ss[i]), xx + a - x, yy + e - y))
        elif ss[i] > 0.29:
            oc[e - y : h - y, a - x : d - x] |= arr
    return kn, oc, True


# Cross sections of heel-to-tip profile; the handle has non-zero thickness.
F_LO = np.array([-112, -88, -63, -39, -17, -5, 3, 13, 24, 35, 46, 57, 68, 78, 85], dtype="f")
U_LO = np.interp(
    F_LO, [-116, -107, -16, 0, 22, 52, 75, 88.5], [16, 14.2, 1.9, 0, -1.3, -1.4, -0.9, 0]
)
U_HI = np.interp(
    F_LO,
    [-116, -108, -46, -4, 4, 27, 58, 75, 81, 86, 88.5],
    [37.7, 37.5, 28.6, 23.3, 21.8, 18.8, 14.8, 12.4, 9.5, 5, 0],
)
BRANCH = np.array([0, 6, 14])
POLY0 = np.r_[np.c_[F_LO, U_LO], np.c_[F_LO, U_HI]]
NB = len(F_LO)


def dot(a, b):
    return (a * b).sum(axis=-1)


def length(a):
    return np.sqrt(dot(a, a) + 1.0e-8)


def sample_bilinear(im, p):
    shape = p.shape
    uv = np.asarray(p, dtype="f").reshape(-1, shape[-2], 2)
    return cv.remap(
        im, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(0, 1, 0, 0)
    ).reshape(*shape[:-1], -1)


def lnorm(z):
    return np.sqrt(z[..., 0] ** 2 + z[..., 1] ** 2 + 1.0e-6)


def normxy(p):
    return p / lnorm(p)[..., None]


def left(v):
    return np.stack([-v[:, 1], v[:, 0]], -1)


class View:
    def __init__(self, s, c, k, p0, require=False, use_rgb=True):
        assert c in CAMS
        self.c = c
        self.k = k
        self.s = s
        self.m = C.cam(s, c)
        T = C.pose(s, c, k)
        self.R = T[:3, :3].T
        self.t = T[:3, 3]
        wc = np.asarray(p0[:3]) @ self.R + self.t
        u, v = self.m.project(wc)
        self.scale = sc = self.m.f / max(250.0, wc[2])
        # About 280 mm each side, independent of sensor focal length.
        R = int(min(570, max(81, sc * 278)))
        x, y = max(0, int(u) - R), max(0, int(v) - R)
        r, b = min(1280, int(u) + R), min(720, int(v) + R)
        self.xy = np.array([x, y])
        self.usable = False
        self.valid = False
        if b <= y + 5 or r <= x + 5:
            return
        self.usable = True
        kin, oc, self.valid = semantic(s, c, k, (x, y, r, b), require)
        self.shape = oc.shape
        q0 = self.project(apply(p0, np.c_[F_LO, (U_HI + U_LO) * 0.5]))
        self.visible_prior = np.mean(
            (q0[:, 0] >= 0) & (q0[:, 1] >= 0) & (q0[:, 0] < r - x) & (q0[:, 1] < b - y)
        )
        fg = np.zeros(oc.shape, dtype="f")
        for score, X, Y in kin:
            # Reject distant detections of the table fork and other cutlery.
            i = np.arange(0, len(X), max(1, len(X) // 96))
            d2 = np.min((X[i, None] - q0[:, 0]) ** 2 + (Y[i, None] - q0[:, 1]) ** 2, axis=1)
            d = np.sqrt(np.median(d2)) / sc
            mind = np.sqrt(d2.min()) / sc
            if d > 155 or mind > 113:
                continue
            a = np.clip((score - 0.19) / 0.52, 0.0, 1.0) ** 0.67
            a *= np.exp(-0.5 * (max(0, d - (50 + 27 * a)) / (32.0 + a * 14.0)) ** 2)
            if a < 0.11:
                continue
            fg[Y, X] = np.maximum(fg[Y, X], a)
        # Disconnected blobs can belong to the exposed handle and blade.
        # In motion, hand overlaps are often extra loose masks. Down-weight them.
        fg *= 1.0 - 0.18 * oc
        self.K = fg
        self.oc = oc
        self.quality = float(fg.max(initial=0.0))
        self.inlier = fg > max(0.115, self.quality * 0.33)
        yy, xx = np.nonzero(self.inlier)
        self.area = len(xx)
        self.good = len(xx) >= 7 and self.quality > 0.17
        self.sig = sig = 1.35 + 1.55 * sc
        if self.good:
            take = np.linspace(0.1, len(xx) - 0.1, min(len(xx), 56), endpoint=True).astype("i")
            yy, xx = yy[take], xx[take]
            self.obs = np.c_[xx, yy].astype("f")
            self.w = fg[yy, xx].copy() ** 1.7
            self.w /= max(1.0e-6, self.w.sum())
            self.quality *= min(1.0, (self.area / max(55.0, sc * sc * 470)) ** 0.33)
            dist = cv.distanceTransform((~self.inlier).astype("u1"), cv.DIST_L2, 5)
            nearest = cv.dilate(fg, np.ones((5, 5), "u1"))
            # The soft halo is weak enough that touching a hand mask alone is
            # never reported as measured knife support.
            soft = np.maximum(fg, 0.70 * nearest) + 0.29 * self.quality / (
                1.0 + (dist / (sig * 2.0)) ** 2
            )
            soft = cv.GaussianBlur(soft, (0, 0), max(0.65, sig * 0.42))
            self.fgdist = dist
        else:
            self.quality = 0.0
            soft = fg * 0.0
        oc2 = cv.GaussianBlur(cv.dilate(oc, np.ones((3, 3), "u1")).astype("f"), (0, 0), 1.0)
        if use_rgb:
            im = img(s, c, k)[y:b, x:r]
            bl, gn, rd = cv.split(im.astype("f"))
            mx = np.maximum(np.maximum(bl, rd), gn)
            mn = np.minimum(np.minimum(bl, rd), gn)
            gray = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
            # Bright or dark neutral metal, or the white handle. Warm fruit,
            # wood and skin usually have a larger spread between channels.
            steel = np.clip((31.0 + 0.066 * mx - (mx - mn)) / 28.0, -0.5, 1.0)
            canny = cv.Canny(gray, 38, 89)
            d = cv.distanceTransform(255 - canny, cv.DIST_L2, 3)
            edge = 1.0 / (1.0 + (d / (sig * 0.58)) ** 2)
            steel = steel * (1.0 - 0.72 * oc2)
            edge = edge * (1.0 - 0.68 * oc2)
        else:
            steel, edge = fg * 0.0, fg * 0.0
        self.map = cv.merge(
            [soft.astype("f"), oc2.astype("f"), steel.astype("f"), edge.astype("f")]
        )
        self.factor = {"WG": 1.14, "SL": 1.05, "Z4": 1.02, "99": 0.83, "ZL": 0.88}[c]

    def project(self, xyz):
        uv = self.m.project(xyz @ self.R + self.t)
        return np.asarray(uv - self.xy, dtype="f")

    def tube(self, mids, ext):
        # Observed pixels to the projected tapered blade and handle, including
        # the physical handle thickness. Distances outside a taper are positive.
        a, b, c = np.moveaxis(mids[:, BRANCH], 1, 0)
        d = 0.0
        for j, (p0, p1, th) in enumerate([(a, b, 4.8), (b, c, 0.65)]):
            h = p1 - p0
            hh = h[:, 0] ** 2 + h[:, 1] ** 2 + 1.0e-6
            x = self.obs[None, :, 0] - p0[:, 0, None]
            y = self.obs[None, :, 1] - p0[:, 1, None]
            t = np.clip((x * h[:, 0, None] + y * h[:, 1, None]) / hh[:, None], 0.0, 1.0)
            x -= h[:, 0, None] * t
            y -= h[:, 1, None] * t
            hw1 = ext[:, BRANCH[j]]
            hw2 = ext[:, BRANCH[j + 1]]
            size = hw1[:, None] + (hw2 - hw1)[:, None] * t
            e = np.maximum(
                np.sqrt(x * x + y * y) - np.sqrt(size * size + (th * self.scale) ** 2), 0.0
            )
            d = e if j == 0 else np.minimum(d, e)
        return (1.0 / (1.0 + (d / (1.35 * self.sig)) ** 2)) @ self.w

    def score(self, xyz, only=False):
        if not self.usable:
            return np.zeros(len(xyz))
        uv = self.project(xyz)
        uv0, uv1 = uv[:, :NB], uv[:, NB:]
        m = (uv0 + uv1) * 0.5
        h = (uv1 - uv0) * 0.5
        unit = normxy(left(m[:, -1] - m[:, 0]))[:, None, :]
        span = (h * unit).sum(axis=-1)
        ext = np.abs(span)
        dirs = unit * np.sign(span)[..., None]
        # Probe outside the two edges in image space. A narrow visible profile
        # cannot gain reward simply by landing inside a much wider mask.
        outside = dirs * (1.6 * self.sig)
        outside[:, :6, :] *= 1.29
        probe = np.concatenate(
            [m, m - 0.67 * h, m + 0.67 * h, uv0 - outside, uv1 + outside], axis=1
        )
        q = sample_bilinear(self.map, probe)
        q0 = q[:, : 3 * NB].reshape(len(xyz), 3, NB, 4).mean(axis=1)
        q1 = q[:, 3 * NB :].reshape(len(xyz), 2, NB, 4).mean(axis=1)
        if self.good:
            covers = self.tube(m, ext)
            inside = q0[:, :, 0]
            outside = q1[:, :, 0]
            miss = np.maximum(0.0, 1.0 - inside * 1.15) * (1.0 - q0[:, :, 1])
            # A missing blade over an occluder is allowed. Missing handle
            # pixels are common, as most fingers wrap around the handle.
            gain = 0.92 * inside - 0.42 * outside - 0.25 * miss * self.quality
            pix = 0.68 * gain[:, 6:].mean(axis=1) + 0.32 * gain[:, :6].mean(axis=1)
            mask = 0.67 * covers * self.quality + 0.72 * pix
        else:
            mask = 0.0
        # A low-weight texture cue under specular changes.
        texture = 0.7 * q0[:, 6:, 2].mean(axis=1) + 0.3 * q0[:, :6, 2].mean(axis=1)
        edge = q0[:, :, 3].mean(axis=1) - 0.4 * q1[:, :, 3].mean(axis=1)
        return self.factor * (mask + 0.061 * texture + 0.034 * edge)


def views(s, k, p0, require=False, use_rgb=True):
    return [View(s, c, k, p0, require, use_rgb) for c in CAMS]
