"""Visual checks on Gemini only. Run under agent_cut/env.sh."""

from cutbase import *
import cutcam as C, cv2 as cv
import numpy as np

cv.setNumThreads(1)
root = D / "knife"


def clipdir(s):
    p = root / s
    p.mkdir(exist_ok=True, parents=True)
    return p


def img(s, c, k):
    assert c in gem
    f = D / "inputs" / s / c / "rgb" / f"{k:05}.jpg"
    return cv.imread(str(f))
