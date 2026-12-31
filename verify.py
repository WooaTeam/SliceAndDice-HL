"""Check a finished Simple Platter replay. No solver imports this script."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def check(cond, message):
    if not cond:
        raise ValueError(message)


def rigid(T, label):
    check(np.isfinite(T).all(), f"Non-finite {label} transform")
    check(np.allclose(T[:, 3], [0, 0, 0, 1]), f"Invalid homogeneous row in {label}")
    R = T[:, :3, :3]
    check(
        np.max(abs(R @ R.swapaxes(1, 2) - np.eye(3))) < 1e-5,
        f"Non-rigid {label} rotation",
    )
    check(np.allclose(np.linalg.det(R), 1, atol=1e-5), f"Improper {label} rotation")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Require byte-identical output on the reference platform",
    )
    args = p.parse_args()
    reconstruction = args.run / "reconstruction" / "153002"
    scene = json.loads((reconstruction / "decisions.json").read_text())
    check(scene["visual_only"], "Unexpected source of event decisions")
    check(
        len(scene["roots"]) == 3 and len(scene["cuts"]) == 12,
        "Unexpected reconstruction counts",
    )
    events = np.array([c["k"] for c in scene["cuts"]])
    check(np.all(np.diff(events) > 0), "Unordered cut events")
    with (
        np.load(reconstruction / "tracks.npz", allow_pickle=False) as tracks,
        np.load(args.run / "release/motion/153002.npz", allow_pickle=False) as tool,
    ):
        check(
            tracks["views"].tolist() == ["99", "SL", "Z4", "ZL", "WG"],
            "Unexpected camera set",
        )
        keys = tracks["keys"]
        check(
            np.array_equal(keys, np.arange(30, 1506))
            and np.array_equal(tool["keys"], keys),
            "Wrong frame grid",
        )
        check(
            np.array_equal(tool["contact_event"], events),
            "Inconsistent split and knife event keys",
        )
        active = tracks["active"].astype(bool)
        names = tracks["names"].tolist()
        check(len(names) == len(set(names)) == 27, "Incorrect identity count")
        live = {a["id"] for a in scene["roots"]}
        used = set(live)
        split = {a["k"]: a for a in scene["cuts"]}
        for k, row in zip(keys, active, strict=True):
            if k in split:
                c = split[k]
                kids = {c["neg"], c["pos"]}
                check(
                    c["parent"] in live and len(kids) == 2 and not kids & used,
                    f"Invalid split at {k}",
                )
                live.remove(c["parent"])
                live.update(kids)
                used.update(kids)
            check(
                live == {x for x, a in zip(names, row, strict=True) if a},
                f"Inconsistent active pieces at {k}",
            )
        check(len(live) == 15, "Missing pieces in the last sample")
        rigid(tracks["T"][active], "fruit")
        rigid(tool["T_world_knife"], "knife")
        print(
            f"Checked {len(keys)} samples, {len(events)} cuts, {len(live)} final pieces."
        )
        print("Cut keys", events.tolist())
    checks = Path(__file__).parent / "reference.sha256"
    mismatch = []
    for line in checks.read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if hashlib.sha256((args.run / rel).read_bytes()).hexdigest() != digest:
            mismatch.append(rel)
    if mismatch:
        print("Different from the reference run", *mismatch)
        check(not args.strict, "Strict output comparison failed")
    else:
        print("All five files match the original run byte for byte.")


if __name__ == "__main__":
    main()
