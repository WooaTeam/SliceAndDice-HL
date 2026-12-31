"""Per-class visual hull at time zero, using calibrated Gemini masks only."""

from cutbase import *
from cutcam import project
from scipy.ndimage import label
from timeline import translate
from scipy.spatial.transform import Rotation

LABELS = ["apple", "orange", "cucumber"]


def fg(s, k, c):
    with np.load(D / "semantic" / s / c / f"{k:05d}.npz") as d:
        x, y, r, b = d["roi"]
        out = np.zeros((720, 1280), "u1")
        z = out[y:b, x:r]
        scores = d["scores"]
        bits = d["bits"]
        cls = d["cls"]
        for i in np.argsort(scores):
            if cls[i] >= 6 or scores[i] < 0.34:
                continue
            im = np.unpackbits(bits[i], count=(b - y) * (r - x)).reshape(b - y, r - x)
            z[im > 0] = 1 + cls[i] // 2
    return out


def solids(s, k, cams):
    grid = np.mgrid[-605:335:4, -275:371:4, -15:235:4]
    xyz = grid.reshape(3, -1).T
    evidence = []
    for c in cams:
        im = fg(s, k, c)
        x, y = np.rint(project(s, c, k, xyz)).astype(int).T
        evidence.append(im[y.clip(0, 719), x.clip(0, 1279)])
    counts = np.array(evidence)
    for j, name in enumerate(LABELS, 1):
        vote = np.sum(counts == j, 0)
        core = vote >= max(3, len(cams) - 1)
        if core.sum() < 200:
            core = vote >= 3
        labs, n = label(core.reshape(grid.shape[1:]), np.ones((3, 3, 3)))
        ids = labs.ravel()
        for comp in np.argsort(-np.bincount(ids))[1:]:
            if comp == 0:
                continue
            ix = ids == comp
            if ix.sum() < 100:
                break
            p = xyz[ix]
            w = np.array([0, 0, 0.007, 0.075, 0.385, 1.0])[vote[ix]]
            weights = w.sum()
            if weights < 25:
                continue
            o = np.average(p, axis=0, weights=w)
            vals, vec = np.linalg.eigh(((p - o).T * w) @ (p - o) / w.sum())
            diam = np.sqrt(np.maximum(0, vals) * 5)
            if diam[1] < 10:
                continue
            axis = vec[:, -1]
            if axis[0] < 0:
                axis *= -1
            yield name, o, diam, axis, weights, p


def seed(s, k, kind=None, views=fixed, *, geometry=False):
    # The moving camera can crop the far side, splitting a single elongated object.
    result = []
    for name, o, r, axis, w, p in solids(s, k, views):
        R = np.eye(3)
        elongated = r[2] > 2.2 * r[1] if geometry else name == "cucumber"
        if elongated:
            # A straight loft is the existing elongated-fruit primitive.
            L = np.ptp(np.percentile((p - o) @ axis, [1, 99])) * 0.52
            if L < 45:
                continue
            rad = float(
                r[:2].mean() * 0.91 if geometry else np.clip(r[:2].mean() * 0.91, 12.0, 25.0)
            )
            model = dict(
                type="banana",
                centerline=[
                    [float(a * L), 0, 0, b * rad]
                    for a, b in [
                        (-1, 0),
                        (-0.98, 0.8),
                        (-0.93, 0.97),
                        (-0.5, 0.99),
                        (0, 1),
                        (0.5, 1),
                        (0.94, 0.93),
                        (0.99, 0.73),
                        (1, 0),
                    ]
                ],
                ridges=0.01,
            )
            R = Rotation.from_euler("z", np.arctan2(axis[1], axis[0])).as_matrix()
        else:
            if r[1] < 19:
                continue
            rr = float(r[1] if geometry else np.clip(r[1], 32, 43))
            if not geometry and name == "apple":
                model = dict(type="apple", radii=[rr, rr, rr * 0.98], taper=0.054, dent=0.058)
            else:
                model = dict(type="apple", radii=[rr, rr, rr * 0.98], taper=0.0, dent=0.0)
        if any(np.linalg.norm(o - old[:3, 3]) < 45 for _, old in result):
            continue
        model.update(id=f"fruit{len(result)}", category=name)
        print("init", name, o.round(1), r.round(1), axis.round(2), round(w))
        result.append((model, translate(R, o)))
    return result


if __name__ == "__main__":
    s = next(iter(IDs))
    print(seed(s, first, views=gem if "all" in sys.argv else fixed))
