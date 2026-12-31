# Slice and Dice with Heuristic Learning

[Wooa Team](https://github.com/WooaTeam) · [Demo data](https://github.com/WooaTeam/SliceAndDice-HL/releases/tag/v1.0.0) · [HL code](src/hl_cut/policy/solver.py)

![An orange being cut in half, with the camera view on the left and our 3D reconstruction on the right](docs/orange.webp)

*Head camera view (left) and our 3D reconstruction (right).*

We use Heuristic Learning (HL) to reconstruct fruit cutting from five RGB-D views. When the knife cuts through the orange, we estimate the cutting plane, split the mesh and track each half separately.

## 🛠️ Installation

The demo runs on CPU. We tested it on Linux (x86-64) with Python 3.12 and an OpenMP-enabled g++. Allow about 12 GB of free disk space.

```bash
git clone https://github.com/WooaTeam/SliceAndDice-HL.git
cd SliceAndDice-HL
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 🚀 Run the demo

Download **Simple Platter** (1.8 GB) and run the reconstruction. We've included camera calibration, segmentation masks and hand poses.

```bash
curl -fLO https://github.com/WooaTeam/SliceAndDice-HL/releases/download/v1.0.0/SimplePlatter-153002-v1.zip
unzip -q SimplePlatter-153002-v1.zip
bash run.sh SimplePlatter demo-output
```

For another run, replace `demo-output` with a new directory name.

### Check the results

The recording starts with an orange, an apple and a cucumber. Our reconstruction finds **12 cuts** and tracks **15 pieces** by the last frame.

```bash
python verify.py demo-output
python export_meshes.py demo-output
```

The exporter writes 27 OBJ files to `demo-output/release/meshes/153002/`, including the original fruit and all intermediate pieces. See [how to match each mesh to its 3D trajectory](docs/replay.md).
