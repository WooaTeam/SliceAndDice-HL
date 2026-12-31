"""Load the pre-calibrated camera models from the bundle."""

from cutbase import *
import camera


@lru_cache(30)
def cam(s, c):
    if os.getenv("CUT_WEARABLE") and c in fixed:
        raise ValueError("Fixed camera blocked in wearable mode")
    if c in tracks or c == "WG":
        return camera.Camera(s, c)
    data = load(D / "inputs" / s / c / "intrinsics.json")
    m = object.__new__(camera.Camera)
    m.s = s
    m.c = c
    m.x6 = False
    q = data["rgb"]
    m.d = data["depth"]
    m.w, m.h = q[14:16]
    m.K = np.eye(3)
    m.K[0, 0], m.K[1, 1], m.K[0, 2], m.K[1, 2] = q[17:21]
    m.D = np.array(q[21:29])[[0, 1, 6, 7, 2, 3, 4, 5]]
    m.f = m.K[0, 0]
    return m
