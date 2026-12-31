# Slice and Dice with Heuristic Learning

**Wooa Team** · Five-camera reconstruction of fruit cutting

This project estimates when a cut happens, which piece it splits, where the cutting plane lies, and how the knife and pieces move under occlusion. It runs offline from synchronized RGB-D views, camera calibration, per-frame segmentation masks and estimated hand joints. The solver uses no audio or agent-authored event schedule.

## Simple Platter

The [v1.0.0 release](https://github.com/WooaTeam/SliceAndDice-HL/releases/tag/v1.0.0) provides the replay archive for capture `153002`. It covers 1,476 consecutive samples at 10 Hz from four fixed cameras and one head camera. The two held-out Insta360 cameras and the original sensor recordings stay outside the bundle.

| Archive | Bytes | Expanded files |
| --- | ---: | ---: |
| `SimplePlatter-153002-v1.zip` | 1,814,688,622 | 22,174 |

The RGB inputs are the actual synchronized JPEG frames. The depth maps preserve 16-bit measurements in millimetres. Four fixed views use a rectangular depth crop around the workspace, padded with zeros at the original resolution. The head view retains the entire depth image. The archive includes the calibrated inputs, mask observations and left/right joint estimates required by the solver. It excludes final tracks, cut times, parent labels, cutting planes, pretrained weights and raw BAG/INSV files.

The fixed-camera views include identifiable participants who consented to public release of this recording.

## Run the demo

Use Linux x86-64 with Bash, GNU coreutils, CPython 3.12, g++ with OpenMP, unzip, and the system libraries for OpenCV. The replay runs on CPU. Allow about 12 GB of free space including the archive, unpacked data, environment and solver output. Download [the replay ZIP](https://github.com/WooaTeam/SliceAndDice-HL/releases/download/v1.0.0/SimplePlatter-153002-v1.zip) into this checkout, or use the first command below. No GitHub sign-in is required.

```bash
curl -fL -O https://github.com/WooaTeam/SliceAndDice-HL/releases/download/v1.0.0/SimplePlatter-153002-v1.zip
sha256sum -c SHA256SUMS
unzip -q SimplePlatter-153002-v1.zip
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash test.sh
bash run.sh SimplePlatter demo-output
python verify.py demo-output
python export_meshes.py demo-output
```

Use a fresh output directory for each run. Keep the unpacked input directory in place since the run creates symlinks to it. Worker counts default to eight. Set `CUT_AUTO_JOBS=18 BLADE_JOBS=16` before `bash run.sh` to reproduce the reference concurrency. A fresh Linux checkout with the pinned dependencies took 262 seconds on our shared server with these settings. Performance depends on the machine.

The captured sample already has synchronization, camera calibration, hand joint estimates and open-vocabulary masks. Replaying the HL pipeline begins at these observations. Raw sensor decoding, training and inference of the upstream hand and segmentation networks, two-view X6 validation and the Blender edit are separate tasks.

## How the reconstruction works

1. **Measure.** Combine camera poses, time stamps, the two tracked hands and semantic masks. Back-project blade pixels and build a multiview voxel cloud for the fruit.
2. **Estimate the knife independently.** Fit the rigid blade and handle to the five images. Use a bidirectional trajectory model to bridge occlusions. This pass has no access to future split decisions.
3. **Find a cut.** Combine downward motion, hand separation or rebound, and finite blade sweeps near the board. Reject redundant pressure cycles and require supporting visual evidence.
4. **Split a live object.** Rank only pieces present before the event. The V3 policy estimates the plane in persistent local coordinates. A finite blade sweep provides a fallback where the ray estimates conflict. Split the mesh into closed children and preserve their lineage.
5. **Fit and check motion.** Optimize piece poses against RGB masks and measured depth. Refine board support and interpenetration, then assign a quality state to every active piece. The second knife pass may use stable cut planes. Planes inferred from that blade do not feed back into its pose.

The historical `gt/agent_cut` directory contains shared geometry and RGB-D fitting routines. This automatic path makes no calls to an LLM or external service. The `gt` output directory is a legacy name for the fitted estimates. The five views used in fitting cannot independently establish ground-truth accuracy.

## What to inspect

| Output inside the run | Meaning |
| --- | --- |
| `decisions/153002/algorithm.json` | Candidate scores, accepted and rejected events, parent selection and plane evidence |
| `gt/153002/decisions.json` | Root solids, splits, parent and child IDs, local plane normals and offsets |
| `gt/153002/tracks.npz` | Per-frame active mask, IDs and rigid transforms |
| `gt/153002/quality.npz`, `frames.csv`, `metrics.json` | Per-piece visibility, depth support and quality flags |
| `release/motion/153002.npz` | Knife motion and mesh, hand joints, hand validity and time keys |
| `release/motion/manifest.json` | Units, pose provenance and counts |
| `release/meshes/153002/index.json` | One local OBJ per tree node, mapped to trajectory columns by the optional exporter |

All object and knife transforms use millimetres in a board frame with Z up. For an active piece `j` at row `i`, apply `T[i,j]` to a homogeneous column vector of the exported local OBJ. Show only pieces with `active[i,j]`. Use the same convention for `T_world_knife`. The knife origin is the heel. Time from the first displayed frame is `(k - 30) / 10` seconds. The solver uses later observations and operates offline.

## Reference replay

The sample starts with three objects and yields 12 splits and 15 active pieces at the end. There are 27 mesh identities over the whole sequence, counting retired parents. Of the 1,476 knife poses, 876 are measurement anchors, 592 are estimates between observations and 8 use the resting template. Keep the `source` and `hand_valid` flags when evaluating results.

`python verify.py demo-output --strict` compares five output files with the original run via [reference.sha256](reference.sha256). We verified byte equality on the reference machine using the release ZIP and a clean checkout. Other processors or compilers can change the floating-point results. The default check reports checksum differences and checks the time grid, active lineage, event correspondence and rigid transforms. This is a regression test on one recording. It does not measure accuracy on unseen scenes.
