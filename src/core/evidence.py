"""Robust RGB-D normal equations and auditable camera scores. Held-out lenses are evaluated separately."""

from surfaces import *
from timeline import Timeline, current, rotangle
from scipy.ndimage import distance_transform_edt
from cutmesh import unit

# Translational size of 1 radian. Rotations are applied on the left about the individual center.
ARM = 38.0
FIELDS = [
    "self_px",
    "covered_px",
    "occluded_px",
    "model_visible_px",
    "proposal_px",
    "instance_iou",
    "contour_mm",
    "matched_score",
    "invalid_semantic_px",
    "depth_px",
    "depth_valid_px",
    "depth_occluded_px",
    "depth_med_raw_mm",
    "depth_med_corr_mm",
    "depth_med_signed_mm",
    "depth_p90_corr_mm",
    "depth_within12",
    "depth_supported_px",
    "sil_edges",
    "depth_eq",
    "rgb_eq",
    "camera_valid",
    "direct_pose",
    "depth_usable_px",
    "depth_clear_px",
    "depth_board_suspect_px",
    "depth_clear_med_mm",
]
C = {v: i for i, v in enumerate(FIELDS)}


def accumulate(normal, rhs, weight, J, y, w):
    valid = np.isfinite(y) & np.isfinite(J).all(1) & (w > 0)
    if valid.sum() < 5:
        return
    J = J[valid]
    y = y[valid]
    w = w[valid]
    W = weight * w / max(1, len(w))
    normal += J.T @ (W[:, None] * J)
    rhs += J.T @ (W * y)


def z_equations(Q, poses, k, c, mask, stats, H, b, fit):
    d = depth_pic(Q.s, c, k)
    if d is None:
        return
    v = CameraView(Q.s, c, k, True)
    buf = projected(Q, poses, v, 2)
    if buf is None:
        return
    bias, mad = bias_stats(Q.s, c)
    y, x = np.nonzero(buf.id >= 0)
    if not len(x):
        return
    ids = buf.id[y, x]
    z = buf.z[y, x].astype("d")
    uv = np.column_stack([x, y]) + buf.roi[:2]
    u, w = uv.T
    obs = np.asarray(d[w, u], float)
    valid = (obs > 100) & (obs < 3000)
    # Visible, non-self-occluded mesh samples, with an independently estimated external occluder mask.
    occl = np.zeros(len(x), bool)
    fg = np.zeros(len(x), bool)
    if mask is not None:
        rgb = rgb_at_depth(v, uv, z)
        occl = sample(mask, rgb, "hide") > 0
        fg = sample(mask, rgb) > 0
    signed = obs - z - bias
    # A valid value may correspond to the board behind the fruit. Mark that failure separately.
    p0 = v.from_pixels(uv, z)
    zobs = v.from_pixels(uv, obs - bias)[:, 2]
    aboard = (abs(p0[:, 0]) < 159) & (abs(p0[:, 1]) < 114)
    back = aboard & (zobs <= 8.0)
    gated = getattr(Q, "surface_guard", False)

    if fit:
        ray = np.column_stack([(uv - v.cx) / v.f, np.ones(len(z))]) @ v.T[:3, :3]
        xyz = v.eye + z[:, None] * ray
        core = (cv.erode(buf.id.astype("f"), np.ones((3, 3), "B"))[y, x] == ids) & (
            cv.dilate(buf.id.astype("f"), np.ones((3, 3), "B"))[y, x] == ids
        )
    for j, (offset, m, T) in buf.entries.items():
        ix = np.flatnonzero(ids == j)
        if not len(ix):
            continue
        good = ix[valid[ix] & ~occl[ix]]
        row = stats[j]
        row[C["depth_px"]] = len(ix)
        row[C["depth_valid_px"]] = len(good)
        row[C["depth_occluded_px"]] = occl[ix].sum()
        if len(good) < 8:
            continue
        r = signed[good]
        # Include large mismatches in scores, even though we downweight them for optimization.
        row[C["depth_med_raw_mm"]] = np.median(abs(r + bias))
        row[C["depth_med_corr_mm"]] = np.median(abs(r))
        row[C["depth_med_signed_mm"]] = np.median(r)
        row[C["depth_p90_corr_mm"]] = np.percentile(abs(r), 90)
        row[C["depth_within12"]] = np.mean(abs(r) <= 12)
        row[C["depth_supported_px"]] = np.sum(abs(r) <= 12)
        clear = good[~back[good]]
        row[C["depth_board_suspect_px"]] = back[good].sum()
        row[C["depth_usable_px"]] = len(clear)
        row[C["depth_clear_px"]] = (abs(signed[clear]) <= 12.0).sum()
        if len(clear) >= 8:
            row[C["depth_clear_med_mm"]] = np.median(abs(signed[clear]))
        if not fit:
            continue
        keep = good[(abs(r) < 35) & (core[good] | (abs(r) < 13))]
        row[C["depth_eq"]] = len(keep)
        if len(keep) < 10:
            continue
        if len(keep) > 480:
            keep = keep[np.linspace(0, len(keep) - 1, 480).astype(int)]
        f = buf.face[y[keep], x[keep]] - offset
        if not hasattr(m, "normal"):
            A, B, G = m.vertices[m.faces].transpose(1, 0, 2)
            m.normal = unit(np.cross(B - A, G - A))
        n = m.normal[f] @ T[:3, :3].T
        p = xyz[keep] - T[:3, 3]
        g = (n * ray[keep]).sum(1)
        J = np.c_[n, np.cross(p, n) / ARM]
        target = signed[keep] * g
        w = np.clip(-g, 0.04, 1.0) * (1 / (1 + (signed[keep] / (7 + 0.75 * mad)) ** 2))
        w *= np.where(core[keep], 1.0, 0.45) * np.where(fg[keep], 1.0, 0.72)
        if gated and c in fixed:
            w *= np.where(back[keep], 0.05, 1.0)
        quality = min(1, len(keep) / 90) * min(1, len(good) / len(ix) * 1.6)
        scale = {"WG": 2.2, "SL": 1.05, "99": 0.65, "Z4": 0.65, "ZL": 0.23}[c]
        accumulate(H[j], b[j], scale * quality, J, target, w)


@lru_cache(30)
def lens_valid(s, c):
    f = D / "poses" / s / (c + ".npz")
    if (c in tracks or config(s)) and f.exists():
        g = np.load(f)
        return g["valid"], g["observed"]
    d = np.load(D / "board" / s / (c + ".npz"))
    ok = (d["quality"] > 0.65) & np.isfinite(d["T"]).all((1, 2))
    return ok, ok


def camera_state(s, c, k):
    if c in fixed:
        return True, True
    v, d = lens_valid(s, c)
    return bool(v[k - first]), bool(d[k - first])


def rgb_equations(Q, poses, k, c, mask, stats, H, b, fit):
    v = CameraView(Q.s, c, k)
    buf = projected(Q, poses, v, 14)
    if buf is None:
        return
    x0, y0 = buf.roi[:2]
    y, x = np.nonzero(buf.id >= 0)
    if not len(x):
        return
    ids = buf.id[y, x]
    uv = np.column_stack([x + x0, y + y0])
    if mask is None:
        for j in buf.entries:
            stats[j, C["self_px"]] = np.sum(ids == j)
        return
    fx, fy, fr, fb = mask["roi"]
    ok = (uv[:, 0] >= fx) & (uv[:, 1] >= fy) & (uv[:, 0] < fr) & (uv[:, 1] < fb)
    fore = sample(mask, uv, "fg") > 0
    occ = sample(mask, uv, "hide") > 0
    masks0 = mask["m"]
    scores = mask["score"]
    counts = masks0.sum((1, 2)).astype(float)
    inroi = uv[ok] - [fx, fy]
    hit = masks0[:, inroi[:, 1], inroi[:, 0]]
    for j, (offset, m, T) in buf.entries.items():
        ix = np.flatnonzero(ids == j)
        if len(ix) < 5:
            continue
        row = stats[j]
        qty = ok[ix] & ~occ[ix]
        num = qty.sum()
        row[C["self_px"]] = len(ix)
        row[C["covered_px"]] = (qty & fore[ix]).sum()
        row[C["occluded_px"]] = occ[ix].sum()
        row[C["model_visible_px"]] = num
        row[C["invalid_semantic_px"]] = (~ok[ix]).sum()
        if num < 12 or not len(counts):
            continue
        # Matching uses visible support, not the entire solid hidden behind the hand.
        overlap = hit[:, (ids[ok] == j) & ~occ[ok]].sum(1)
        iou = overlap / np.maximum(1.0, counts + num - overlap)
        i = int(np.argmax(iou * (0.88 + 0.12 * scores)))
        row[C["proposal_px"]] = counts[i]
        row[C["instance_iou"]] = iou[i]
        row[C["matched_score"]] = scores[i]
        if (
            fit
            and getattr(Q, "loose", False)
            and Q.iteration <= 3
            and iou[i] > 0.19
            and num > max(40, len(ix) * 0.65)
            and 0.51 < counts[i] / num < 1.65
        ):
            # A bounded translation proposal with shape and foreground support checks.
            # Use the full candidate centroid only while the object is sufficiently uncovered.
            a = uv[ix[qty]]
            mm = cv.moments(masks0[i])
            t = np.array([fx + mm["m10"] / mm["m00"], fy + mm["m01"] / mm["m00"]])
            base = T[:3, 3]
            d = t - a.mean(0)
            J = np.column_stack(
                [(v.map(base + du)[0] - v.map(base)[0]) / 0.25 for du in np.eye(3) * 0.25]
            )
            d /= max(1.0, np.linalg.norm(d) / (12 if c != "WG" else 24))
            w = (
                (2.1 if Q.iteration < 2 else 1.1)
                * min(1.0, (iou[i] - 0.16) * 5)
                * min(1.0, scores[i] * 1.6)
            )
            w *= min(1.0, (num / len(ix) - 0.62) * 4) * np.exp(-1.35 * abs(np.log(counts[i] / num)))
            w /= max(0.02, (J * J).sum() * 0.5)
            H[j, :3, :3] += w * J.T @ J
            b[j, :3] += w * J.T @ d
        if iou[i] < 0.265 or num < 0.16 * len(ix) or counts[i] < 18:
            continue
        x1 = max(0, x[ix].min() - 11, fx - x0)
        y1 = max(0, y[ix].min() - 11, fy - y0)
        x2 = min(buf.w, x[ix].max() + 12, fr - x0)
        y2 = min(buf.h, y[ix].max() + 12, fb - y0)
        if x1 + 5 >= x2 or y1 + 5 >= y2:
            continue
        L = buf.id[y1:y2, x1:x2]
        a = (L == j).astype("B")
        ypos = slice(y1 + y0 - fy, y2 + y0 - fy)
        xpos = slice(x1 + x0 - fx, x2 + x0 - fx)
        target = masks0[i, ypos, xpos]
        hidden = mask["hide"][ypos, xpos] | ((L >= 0) & (L != j))
        safe = cv.dilate(hidden, np.ones((5, 5), "B")) == 0
        safe[:2] = False
        safe[-2:] = False
        safe[:, 0:2] = False
        safe[:, -2:] = False
        kernel = cv.getStructuringElement(cv.MORPH_CROSS, (3, 3))
        edge = (a > cv.erode(a, kernel)) & safe
        tgt = (target > cv.erode(target, kernel)) & safe
        if edge.sum() < 9 or tgt.sum() < 9:
            continue
        dist, ind = distance_transform_edt(~tgt, return_indices=True)
        yy, xx = np.nonzero(edge)
        idx = dist[yy, xx] < (15 if c == "WG" or c in tracks else 10)
        if idx.sum() < 8:
            continue
        yy = yy[idx]
        xx = xx[idx]
        n = len(xx)
        delta = dist[yy, xx]
        uv0 = np.stack([xx + x1 + x0, yy + y1 + y0], axis=1)
        dxy = np.stack([ind[1, yy, xx] - xx, ind[0, yy, xx] - yy], axis=1)
        smooth = cv.GaussianBlur(a.astype("f"), (5, 5), 1.0)
        grad = unit(-np.stack([cv.Sobel(smooth, cv.CV_32F, i, 1 - i)[yy, xx] for i in (1, 0)], 1))
        P = v.from_pixels(uv0, buf.z[yy + y1, xx + x1])
        g = np.stack([((v.map(P + dv)[0] - uv0) * grad).sum(-1) for dv in np.eye(3) * 0.25], 1) * 4
        scale = np.linalg.norm(g, axis=1).clip(0.1, 8.0)
        cost = (dxy * grad).sum(1) / scale
        row[C["contour_mm"]] = np.median(delta / scale)
        row[C["sil_edges"]] = n
        if not fit:
            continue
        nrm = g / scale[:, None]
        J = np.c_[nrm, np.cross(P - T[:3, 3], nrm) / ARM]
        w = 1 / (1 + (delta / scale / 5.5) ** 2)
        w *= np.clip(0.35 + 0.65 * (abs(cost) + 1) / (delta / scale + 1), 0.35, 1)
        quality = (
            min(1, n / 38)
            * min(1, 1.6 * num / len(ix))
            * min(1, (iou[i] - 0.2) * 3.3)
            * min(1, scores[i] * 1.45)
        )
        quality *= {
            "WG": 1.85,
            "SL": 1.35,
            "99": 0.9,
            "Z4": 1.0,
            "ZL": 0.72,
            "57T": 1.25,
            "CCS": 1.25,
        }[c]
        row[C["rgb_eq"]] = quality
        accumulate(H[j], b[j], quality, J, cost, w)


def observe(Q, k, c, H=None, b=None, fit=False, semantic=True):
    out = np.full((len(Q.names), len(FIELDS)), np.nan, "f")
    if fit and c not in Q.views:
        raise ValueError("Held-out input in solver")
    valid, direct = camera_state(Q.s, c, k)
    out[:, C["camera_valid"]] = float(valid)
    out[:, C["direct_pose"]] = float(direct)
    if not valid:
        return out
    from exposure import fit_sample

    poses = fit_sample(Q, k, c)
    mask = masks(Q.s, c, k) if semantic else None
    if c in gem:
        z_equations(Q, poses, k, c, mask, out, H, b, fit)
    if mask is not None:
        rgb_equations(Q, poses, k, c, mask, out, H, b, fit)
    return out
