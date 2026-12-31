"""Pack consecutive observations without any event metadata."""

import numpy as np
from ..packets import load, ray

STEP = 4
FRUIT, HAND, KNIFE = 1, 2, 4


def pack(root, sid, cameras, intr, hands, views):
    keys = cameras["keys"]
    if not np.all(np.diff(keys) == 1):
        raise ValueError("Expected consecutive 10 Hz keys")
    cols = [list(cameras["names"]).index(c) for c in views]
    trans = cameras["world_to_rgb"][:, cols]
    usable = cameras["usable"][:, cols].copy()
    exposure = cameras["rgb_effective_time_s"][:, cols]
    usable &= np.isfinite(exposure)
    centers = -np.einsum("fvji,fvj->fvi", trans[:, :, :3, :3], trans[:, :, :3, 3])
    f, v = usable.shape
    joints = np.full((f, 2, 25, 3), np.nan)
    if hands is not None:
        np.testing.assert_array_equal(hands["keys"], keys)
        for j, side in enumerate(("left", "right")):
            ok = hands[side + "_valid"].astype(bool)
            joints[ok, j] = hands[side + "_joints"][ok]
    rays = np.full((f, v, 512, 3), np.nan, dtype=np.float32)
    scores = np.zeros((f, v))
    areas = np.zeros((f, v), int)
    w, h = np.max([intr[c]["size"] for c in views], axis=0)
    masks = np.zeros((f, v, (h + STEP - 1) // STEP, (w + STEP - 1) // STEP), np.uint8)
    for j, c in enumerate(views):
        for i in np.flatnonzero(usable[:, j]):
            path = root / "semantic" / sid / c / f"{keys[i]:05d}.npz"
            if not path.is_file():
                usable[i, j] = False
                continue
            p = load(path)
            if not len(p["scores"]):
                continue
            x, y, r, b = p["roi"]
            width = r - x
            labels = p["names"][p["labels"]]
            # Merge every foreground prompt except hand and knife. Discard
            # object names and any distinction between whole and sliced fruit.
            flags = np.where(labels == "hand", HAND, np.where(labels == "knife", KNIFE, FRUIT))
            x0, y0 = -x % STEP, -y % STEP
            sub = masks[
                i,
                j,
                (y + y0) // STEP : (b + STEP - 1) // STEP,
                (x + x0) // STEP : (r + STEP - 1) // STEP,
            ]
            for flag in np.unique(flags):
                bits = np.bitwise_or.reduce(p["bits"][flags == flag], axis=0)
                binary = np.unpackbits(bits, count=width * (b - y)).reshape(b - y, width)
                sub |= binary[y0::STEP, x0::STEP] * np.uint8(flag)
            cand = np.flatnonzero(flags == KNIFE)
            if not len(cand):
                continue
            m = cand[p["scores"][cand].argmax()]
            px = np.flatnonzero(np.unpackbits(p["bits"][m], count=width * (b - y)))
            if len(px) < 10:
                continue
            sample = px[np.linspace(0, len(px) - 1, 512).astype(int)]
            uv = np.column_stack([x + sample % width, y + sample // width])
            g = ray(uv, intr[c]) @ trans[i, j, :3, :3]
            if not np.isfinite(g).all():
                continue
            scores[i, j], areas[i, j], rays[i, j] = p["scores"][m], len(px), g
    return dict(
        keys=keys,
        centers=centers,
        transforms=trans,
        usable=usable,
        exposure=exposure,
        rays=rays,
        scores=scores,
        areas=areas,
        masks=masks,
        hands=joints,
        fxy=np.array([intr[c]["fxy"] for c in views]),
        cxy=np.array([intr[c]["cxy"] for c in views]),
        dist=np.array([intr[c]["dist"] for c in views]),
    )
