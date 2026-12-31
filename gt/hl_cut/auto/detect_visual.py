"""Freeze detections using only the synchronized input observations."""

import sys
import hashlib
from pathlib import Path
import numpy as np
from cutbase import D, dump
from gt.hl_cut.timing.native import observe
from gt.hl_cut.timing.trigger import features_for_detection, events, scores


def run(s):
    out = D / "visual_input"
    out.mkdir(parents=True, exist_ok=True)
    obs = observe(s)
    f = features_for_detection(obs)
    detections = events(f)
    np.savez_compressed(out / (s + ".npz"), **obs)
    np.savez_compressed(
        out / (s + "_trace.npz"), **f, **{"cue_" + k: v for k, v in scores(f).items()}
    )
    path = out / (s + ".npz")
    with path.open("rb") as fp:
        digest = hashlib.sha256(fp.read()).hexdigest()
    dump(
        out / (s + ".json"),
        dict(
            clip=s,
            sha256=digest,
            frames=len(obs["keys"]),
            first=int(obs["keys"][0]),
            last=int(obs["keys"][-1]),
            events=detections,
        ),
    )
    print(s, len(obs["keys"]), [e["k"] for e in detections])


if __name__ == "__main__":
    for sid in sys.argv[1:]:
        run(sid)
