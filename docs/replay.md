# Simple Platter

## Following a piece

Open `reconstruction/153002/decisions.json` in the output directory. Each cut records the frame key `k`, the piece that was cut (`parent`), and the two new IDs (`neg` and `pos`). The parent disappears at frame `k`. Either child can be cut again.

After running `python export_meshes.py demo-output`, use `index.json` to match the meshes to their tracks. This example lists the pieces on either side of the first cut.

```python
import json
from pathlib import Path
import numpy as np

run = Path("demo-output")
scene = run / "reconstruction/153002"
meshes = run / "release/meshes/153002"
index = json.loads((meshes / "index.json").read_text())
cut = json.loads((scene / "decisions.json").read_text())["cuts"][0]

with np.load(scene / "tracks.npz") as tracks:
    i = np.searchsorted(tracks["keys"], cut["k"])
    for frame in (i - 1, i):
        print(tracks["keys"][frame], [
            (piece["name"], piece["file"]) for piece in index
            if tracks["active"][frame, piece["column"]]
        ])
```

For each active mesh, let `j` be its `column` in the index. Multiply each local OBJ vertex `[x, y, z, 1]` as a column vector by `T[frame, j]` to place it on the board. Show only pieces for which `active[frame, j]` is true. Coordinates are in millimetres, with Z pointing up. Time in seconds from the start of the clip is `(k - 30) / 10`.

The knife mesh is in `release/motion/knife.obj`. Use `T_world_knife` from `release/motion/153002.npz` to transform it in the same way. The origin is at the heel of the knife. The file also contains hand joints (`joints_world`) and their validity flags (`hand_valid`).

## About the preview

The [README animation](orange.webp) shows frames 193–224 of capture `153002`. On the left, the four fixed views (`ZL`, `99`, `SL`, `Z4` from top to bottom) sit beside the head camera view (`WG`). We cropped all five inputs around the cutting board. The right half shows the reconstructed cutting sequence.

We ran the solver on a short clip (frames 174–225), using additional views of the resting knife to initialize the fit. The reconstruction splits the orange at frame 199. The colored skeletons show the supplied hand joints. We rendered the estimated meshes and knife poses in Blender from the head camera viewpoint.

## What the solver sees

Capture `153002` contains 1,476 synchronized samples at 10 Hz from four fixed cameras and one head camera. The fixed views include identifiable participants who consented to public release of this recording. The archive contains RGB frames, depth maps, calibration, masks and hand joint estimates. Fixed-camera depth maps store zeros outside the workspace. The head camera keeps the full depth image.

The demo reads [precomputed hand joints](../src/hl_cut/timing/native.py) and [fits simple 3D shapes](../src/hl_cut/platter/init_mixed.py) to the fruit and vegetables using first-frame masks from the four fixed cameras. It estimates the [motion of a predefined knife model](../src/hl_cut/blade_fit/solve_blade.py) and [when each cut occurs](../src/hl_cut/joint/events.py).

For each proposed cut, the solver [identifies the piece being cut](../src/hl_cut/auto/follow.py), [estimates the cutting plane](../src/hl_cut/policy/solver.py) and [splits the mesh](../src/core/cutmesh.py). It then fits the motion of the resulting pieces and refines the knife trajectory.

- `decisions/153002/algorithm.json` records why the solver accepted or rejected each cut.
- `reconstruction/153002/frames.csv`, `quality.npz` and `metrics.json` report visibility, depth support and fitting quality.
- `release/motion/manifest.json` explains the knife pose source flags. The reference run has 876 measured anchors, 592 poses estimated between observations and 8 resting poses.

## Reproducing the reference run

Use Bash, GNU coreutils, unzip and the system libraries required by OpenCV. From the repository root, `sha256sum -c SHA256SUMS` checks the downloaded ZIP and `bash test.sh` runs the unit tests without the data.

Keep the input folder in place because the output links to it. The demo uses eight workers by default. To use the same worker counts as the reference run, choose an unused destination and run

```bash
CUT_AUTO_JOBS=18 BLADE_JOBS=16 bash run.sh SimplePlatter runs/reference
python verify.py runs/reference --strict
```

The standard check verifies the time grid, split history and rigid transforms. It reports differences from the [reference checksums](../reference.sha256). The strict check requires identical bytes for all five files. Floating-point results can vary across CPUs and compilers. These checks test reproducibility on this recording. They do not measure reconstruction accuracy.
