"""Export local OBJ geometry for every root and fragment with indices into tracks.npz."""

import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--clip", default="153002")
    args = p.parse_args()
    root = args.run.resolve(strict=True)
    core = Path(__file__).resolve().parent / "src/core"
    os.environ.update(D=str(root), S=str(core))
    sys.path.insert(0, str(core))
    from cutbase import RECONSTRUCTION
    from timeline import Timeline

    if not args.clip.isalnum():
        p.error("Invalid clip ID")
    doc = json.loads((root / RECONSTRUCTION / args.clip / "decisions.json").read_text())
    seq = Timeline(doc).loadfit(RECONSTRUCTION)
    dest = root / "release/meshes" / args.clip
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for j, name in enumerate(seq.names):
        m = seq.mesh[name]
        stem = f"piece_{j:02d}.obj"
        with (dest / stem).open("w") as f:
            f.write("# Local mesh in millimetres. Transform with tracks.T[i, j].\n")
            np.savetxt(f, m.local, fmt="v %.9g %.9g %.9g")
            np.savetxt(f, m.faces + 1, fmt="f %d %d %d")
        rows.append(
            dict(
                column=j,
                name=name,
                source=seq.source[name],
                file=stem,
                first_key=int(seq.birth[name]),
                last_key=int(seq.death[name]),
            )
        )
    (dest / "index.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("Exported", len(rows), "rigid meshes to", dest)


if __name__ == "__main__":
    main()
