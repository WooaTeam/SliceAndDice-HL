"""Read fitted pieces after checking the decision tree and the time axis."""

from cutbase import load, D, RECONSTRUCTION, np
from timeline import Timeline


def getq(s, folder=RECONSTRUCTION):
    d = D / folder / s
    q = Timeline(
        load(d / "decisions.json"), views=np.load(d / "tracks.npz")["views"].tolist()
    ).loadfit(folder)
    return q
