"""Compact reference-free delivery for the automatic branch."""

from cutbase import D, IDs, dump, FPS, os, sys, Path
from model import LENGTH, norm
from asset import tool_asset, BLADE
import numpy as np
import zipfile


def export():
    root = D / "release"
    root.mkdir(exist_ok=True)
    folder = root / "motion"
    folder.mkdir(exist_ok=True)
    a = tool_asset()
    lines = ["# local origin at heel; units mm", "o knife"]
    lines += ["v %.6f %.6f %.6f" % tuple(p) for p in a.local]
    for i, name in [(BLADE, "blade"), (a.material[-1], "handle")]:
        lines.append("g " + name)
        lines += ["f %d %d %d" % tuple(f + 1) for f in a.faces[a.material == i]]
    (folder / "knife.obj").write_text("\n".join(lines) + "\n")
    manifest = dict(
        units="mm",
        fps=FPS,
        coordinates="board frame, z up",
        world="local homogeneous column vector multiplied by T_world_knife",
        source=["stationary template", "multi-view anchor", "estimated interval"],
        captures={},
    )
    for s in IDs:
        p = dict(np.load(D / "knife" / s / "track.npz"))
        stream = np.load(D / "visual_input" / f"{s}.npz")
        keys = p["keys"]
        n = len(keys)
        assert np.array_equal(stream["keys"], keys) and np.all(np.diff(keys) == 1)
        T = np.tile(np.eye(4), (n, 1, 1))
        T[:, :3, 3] = p["heel"]
        T[:, :3, :3] = p["R"]
        xyz = a.local @ p["R"].transpose(0, 2, 1) + p["heel"][:, None, :]
        assert np.isfinite(xyz).all() and xyz[:, :, 2].min() > -1e-5
        assert np.max(abs(norm(p["tip"] - p["heel"]) - LENGTH)) < 1e-5
        assert np.max(abs(p["heel"] + T[:, :3, 0] * LENGTH - p["tip"])) < 1e-5
        assert np.allclose(p["R"] @ p["R"].transpose(0, 2, 1), np.eye(3), atol=1e-7)
        assert np.allclose(np.linalg.det(p["R"]), 1.0)
        flags = np.where(p["search"], np.where(p["anchor"], 1, 2), 0)
        assert np.all((p["left"] <= keys) & (p["right"] >= keys))
        file = folder / (s + ".npz")
        np.savez_compressed(
            file,
            keys=keys,
            t_sec=keys / FPS,
            T_world_knife=T,
            tip=p["tip"],
            heel=p["heel"],
            butt=p["butt"],
            vertices_local=a.local,
            faces=a.faces,
            blade_face=(a.material == BLADE),
            source=flags,
            left=p["left"],
            right=p["right"],
            contact_event=p["event"],
            grip_gap_ticks=p["grip_gap"],
            grip_local=p["grip_local"],
            joints_world=stream["hands"],
            hand_valid=np.isfinite(stream["hands"]).all((-1, -2)),
        )
        manifest["captures"][s] = dict(
            id=IDs[s],
            n=n,
            anchor=int(sum(flags == 1)),
            estimated=int(sum(flags == 2)),
            stationary=int(sum(flags == 0)),
            events=p["event"].tolist(),
            min_z_mm=float(xyz[:, :, 2].min()),
        )
    dump(folder / "manifest.json", manifest)
    assert (
        not {"priors", "schedule", "staticfit", "endpoint_prior", "knife_evidence", "check_blade"}
        & sys.modules.keys()
    )
    print(manifest["captures"])


if __name__ == "__main__":
    export()
