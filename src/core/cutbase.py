"""Capture-specific adapters. Native time is measured from the first LED peak."""

from pathlib import Path
import json, os, sys, time, hashlib
import numpy as np
from datetime import datetime
from functools import lru_cache

D = Path(os.environ["D"])
S = Path(os.environ["S"])
RECONSTRUCTION = "reconstruction"
IDs = {}
FPS = 10
first = 30
tracks = {"57T": 0, "CCS": 1}
fixed = ["99", "SL", "Z4", "ZL"]
gem = fixed + ["WG"]
allcams = gem + list(tracks)


def load(p):
    return json.loads(Path(p).read_text())


def dump(p, data):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    q = p.with_suffix(".part." + str(os.getpid()))
    q.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False))
    q.replace(p)


# The registered range is continuous. It contains no event annotations.
registration = load(D / "registration.json") if (D / "registration.json").is_file() else {}
if registration:
    IDs = {s: row["capture"] for s, row in registration["sessions"].items()}
    first = int(registration["first"])
    if registration.get("fps") != FPS:
        raise ValueError("The timing policy expects 10 Hz input")
    if not all(s.isalnum() for s in IDs):
        raise ValueError("Invalid sequence ID")


def config(s):
    return registration.get("sessions", {}).get(s, {})


@lru_cache(64)
def meta(s):
    last = int(config(s)["last"])
    return dict(
        clip=s,
        capture=IDs[s],
        first=first,
        last=last,
        group="cut",
        boundaries=[first / FPS, last / FPS],
    )
