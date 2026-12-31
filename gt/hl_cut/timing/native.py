"""Use the original agent_cut camera API before there are any fruit tracks."""

import numpy as np

from .observe import pack


def observe(clip):
    """Run inside the agent_cut environment. No scene or release is required."""
    from cutbase import D, gem, load
    from cutcam import cam, pose
    from evidence import camera_state

    hands = {}
    for j, side in enumerate(("left", "right")):
        with np.load(D / "hands" / clip / f"soma{j}.npz", allow_pickle=False) as f:
            keys = f["keys"]
            if j:
                np.testing.assert_array_equal(keys, hands["keys"])
            hands["keys"] = keys
            hands[side + "_joints"] = f["joints"]
            hands[side + "_valid"] = f["valid"]
    intr, clocks = {}, {}
    for name in gem:
        model = cam(clip, name)
        intr[name] = dict(
            model="Gemini",
            size=[model.w, model.h],
            dist=model.D.tolist(),
            fxy=model.K.diagonal()[:2].tolist(),
            cxy=model.K[:2, 2].tolist(),
        )
        clocks[name] = load(D / "inputs" / clip / name / "clock.json")
    cameras = dict(
        keys=keys,
        names=gem,
        world_to_rgb=np.array([[pose(clip, c, int(k)) for c in gem] for k in keys]),
        usable=np.array([[camera_state(clip, c, int(k))[0] for c in gem] for k in keys], bool),
        rgb_effective_time_s=np.array(
            [[clocks[c].get(str(k), [np.nan])[0] for c in gem] for k in keys]
        ),
    )
    return pack(D, clip, cameras, intr, hands, gem)
