# Slice and Dice with Heuristic Learning

**Wooa Team** · Five-camera reconstruction of fruit cutting

This project estimates when a cut happens, which piece it splits, where the cutting plane lies, and how the knife and pieces move under occlusion. It runs offline from synchronized RGB-D views, camera calibration, per-frame segmentation masks and estimated hand joints. The solver uses no audio or agent-authored event schedule.

## Simple Platter

The [v1.0.0 release](https://github.com/WooaTeam/SliceAndDice-HL/releases/tag/v1.0.0) provides the replay archive for capture `153002`. It covers 1,476 consecutive samples at 10 Hz from four fixed cameras and one head camera. The two held-out Insta360 cameras and the original sensor recordings stay outside the bundle.

| Archive | Bytes | Expanded files |
| --- | ---: | ---: |
| `SimplePlatter-153002-v1.zip` | 1,814,688,622 | 22,174 |

The RGB inputs are the actual synchronized JPEG frames. The depth maps preserve 16-bit measurements in millimetres. Four fixed views use a rectangular depth crop around the workspace, padded with zeros at the original resolution. The head view retains the entire depth image. The archive includes the calibrated inputs, mask observations and left/right joint estimates required by the solver. It excludes final tracks, cut times, parent labels, cutting planes, pretrained weights and raw BAG/INSV files.

Keep the data within the authorized project team.

