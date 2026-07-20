# Adding A New Dataset

This guide describes the work needed to fit SMPL from a new sparse skeleton
dataset. Most dataset behavior belongs in a YAML profile, but a new Python
loader is still needed when the source file format or metadata layout is not
covered by the existing loaders.

## 1. Inspect The Source Data

Before writing a profile, identify:

- file format and array/object shape
- joint count and joint order
- source coordinate convention
- fitted skeleton sampling rate in frames per second
- sequence id, frame id, and subject id conventions
- whether frames have confidence scores or missing joints
- whether the skeleton contains endpoints that are not SMPL-24 joints
- whether any layout conversion is needed before fitting

Create a small sample under `data/` when possible. Tests and examples should use
that local sample rather than an absolute path.

## 2. Pick Or Add A Dataset Loader

Dataset loading is selected by `dataset.loader` in the YAML profile and
implemented in `sparse2smpl/skeleton_data.py`.

Existing loaders:

- `rtpose_json`: RT-Pose `Train.json` style data
- `npy_sequence`: `.npy` skeleton sequences shaped `(T, J, 3)`, `(T, J*3)`, or
  one frame shaped `(J, 3)`

Use `npy_sequence` when the dataset is already a dense 3D joint array and a
filename regex is enough to extract metadata.

Add or extend a loader when:

- the source is not JSON or `.npy`
- one file contains multiple sequences
- frame ids are stored explicitly and should be preserved
- subject ids cannot be derived from profile `subject_groups`,
  `subject_from`, or simple file metadata
- confidence scores or missing-joint masks need to be loaded
- a dataset-specific layout conversion is required

If a dataset needs layout conversion before fitting, prefer making that
conversion explicit in a clearly named loader path or generic layout adapter.
Avoid silent profile-name-specific conversions.

Every loader should return a `SkeletonDataset` containing `SkeletonFrame`
objects with source joints in the original dataset coordinate system. The YAML
profile handles the coordinate transform into SMPL space.

## 3. Create The YAML Profile

Start from the closest existing profile:

- `profiles/rtpose.yaml` for a compact sparse human skeleton
- `profiles/mmradarpose.yaml` for a richer skeleton with endpoint mesh
  targets
- `profiles/smpl.yaml` for native SMPL-24-like joints

For a BVH-style kinematic skeleton, generate a starter profile first:

```bash
python -m sparse2smpl.cli profile skeleton.bvh \
  --name DATASET_NAME \
  --output profiles/DATASET_NAME.yaml
```

The generated file pre-fills source joint order, source connectivity, and a
reviewable kinematic tree comment. It intentionally leaves fitting-specific
sections as TODOs because target mappings and coordinate conventions require
dataset-specific review.

Save the new profile as:

```text
profiles/DATASET_NAME.yaml
```

For direct kinematic retargeting, the YAML also selects the source pipeline and
formats; public command names never select a dataset:

```yaml
source:
  dataset: DATASET_NAME
  pipeline: acclaim_asf_amc
  skeleton_format: asf
  motion_format: amc
  sync_metadata_format: c3d
coordinate_transform:
  # Output point = input[axes] * signs.
  axes: [0, 1, 2]
  signs: [1, 1, 1]
```

Use this profile with `inspect source`, `fit`, and `convert`. All three require
`--profile`. `profile` creates the YAML configuration; `fit` instead uses that
configuration to estimate subject-specific SMPL shape
coefficients. As in positional-fitting profiles, `coordinate_transform` maps
source coordinates into native SMPL Y-up/+Z-forward model coordinates.
Retargeting remains in that model frame; the serializer separately normalizes
every converted NPZ to AMASS Z-up/-Y-forward.

Sparse positional-fitting profiles require these top-level sections:

- `name`
- `dataset`
- `fit_defaults`
- `pose_analysis`
- `robust_fitting`
- `joint_names`
- `coordinate_transform`
- `source_edges`
- `shape_limb_edges`
- `shape_frame_selection` if the default all-frame shape fit is not appropriate
- `symmetric_limb_pairs`
- `targets`
- `vector_alignments` if direction constraints are needed
- `root_initialization`
- `keypoint_weights`
- `bad_frame_limb_bounds`
- `fixed_smpl_joints`

Either profile kind may additionally declare an optional
`visualization.reference_camera`. It affects only interactive display.

Declare the fitted skeleton cadence under `dataset`. This value is serialized as
the AMASS-standard `mocap_framerate` and is also used to generate zero-based
`times` in seconds:

```yaml
dataset:
  loader: npy_sequence
  frame_rate: 30.0
```

Profiles without `dataset.frame_rate` can still be loaded for inspection, but a
pose result from them cannot be saved until its frame rate is supplied. Frame
IDs identify source samples; dataset-specific sensor IDs and synchronization do
not belong in the pose-fitting profile.

Keep comments in the YAML for anything that is not obvious from the field name,
especially coordinate transforms, source joint order, and skeleton connectivity.

## 4. Define Source Joints And Connectivity

`joint_names` should be numbered in source-array order:

```yaml
joint_names:
  0: pelvis
  1: right_hip
  2: right_knee
```

`source_edges` describes the source skeleton connectivity. It is used for
diagnostics and skeleton plots. It is not the SMPL kinematic tree.

Include a text tree comment above `source_edges` so the profile can be reviewed
without opening a plot.

## 5. Set The Coordinate Transform

`coordinate_transform` maps source coordinates into native SMPL coordinates
for both positional fitting and direct retargeting:

```yaml
coordinate_transform:
  # Output point = input[axes] * signs.
  axes: [0, 2, 1]
  signs: [1, 1, -1]
```

`signs` describes axis direction after permutation; it does not authorize a
mirror transform. The complete signed-permutation matrix must have determinant
`+1`. Profile loading rejects determinant `-1` reflections.

Check this with `inspect frame` before fitting. A wrong transform usually shows
up as incorrect facing direction, upside-down skeletons, or left/right swaps.
This profile transform does not select the converted NPZ world convention.
Every saved motion archive is serialized in AMASS's right-handed Z-up,
-Y-forward world; the writer rotates the fitted global root, translation, and
world-space diagnostic arrays together. The generic fitter retains the shaped
SMPL pelvis offset needed to correct `trans` for SMPL's internal rotation
pivot, preserving the reconstructed surface under that world rotation.

### Optional fixed visualization camera

A profile may provide a readable default perspective for side-by-side source
video review:

```yaml
visualization:
  reference_camera:
    frame: model_world
    calibrated: false
    position: [2.11, 1.33, 4.44]
    target: [0.0, 0.0, 0.0]
    up: [0.0, 1.0, 0.0]
    focal_px: 264.0
    reference_size: [320, 240]
```

Coordinates use native SMPL model world: X-left, Y-up, +Z-forward. This is a
fixed uncalibrated visualization preference, not a source-camera transform.
The notebook may reduce its focal scale and shift its principal point once to
the complete motion, but does not pan it per frame or modify the stored root
motion. Real intrinsics and extrinsics remain sequence/view-specific calibration
metadata and should not be represented by this profile field.

## 6. Map Sparse Targets To SMPL

`targets` defines the supervised sparse fitting landmarks. Target names become
the common namespace used by shape fitting, pose fitting, root initialization,
weights, and diagnostics.

Supported source-side operators:

- `joint`
- `midpoint`
- `lerp`
- `extrapolate`

Supported SMPL-side operators:

- `joint`
- `midpoint`
- `lerp`
- `extrapolate`
- `mesh_vertex`

Use `mesh_vertex` when the observed landmark is an anatomical endpoint not
represented by a named SMPL-24 joint, such as a head apex or hand endpoint.

Only put landmarks in `targets` when they should be supervised by the pose fit.
Source-only joints can still appear in `joint_names` and `source_edges`.

## 7. Choose Shape-Fitting Limbs

`shape_limb_edges` uses target names, not raw source-only joints. These edges
drive Stage-1 SMPL beta fitting through robust median limb lengths.

Use stable anatomical segments:

- hips, thighs, shins, ankles/feet when observed
- torso segments that correspond reasonably to SMPL targets
- upper arms and forearms
- endpoint-to-joint lengths only when the SMPL target is meaningful, such as a
  mesh vertex chosen for a hand endpoint

Do not include segments whose source marker does not correspond to the mapped
SMPL target.

`symmetric_limb_pairs` should reference edge names from `shape_limb_edges`.

## 8. Configure Shape Frame Selection

If no `shape_frame_selection` is provided, all frames in the subject group are
used.

Available modes:

- `all`: use all frames
- `frame_ids`: use explicit frames per sequence
- `neutral_pose`: score frames by configured joint angles and keep the lowest
  scoring frames

Use explicit calibration frames when available. Use `neutral_pose` when action
frames vary widely and neutral-ish frames should be selected automatically.

## 9. Configure Root Initialization

Root initialization is profile-driven:

```yaml
root_initialization:
  pelvis: pelvis
  up: [pelvis, neck]
  left_pairs:
    - [right_hip, left_hip]
    - [right_shoulder, left_shoulder]
```

The generic formula is:

```text
up = normalize(up_end - up_start)
left_dir = normalize(sum(left_landmark - right_landmark))
facing = normalize(-cross(up, left_dir))
```

The names in `root_initialization` must be target names.

## 10. Set Weights And Fixed Joints

`keypoint_weights` must include every target name. Start with higher weights for
pelvis/torso/hips and lower weights for noisy distal endpoints, then tune from
diagnostic plots.

`fixed_smpl_joints` lists SMPL local rotations that should be regularized toward
identity because the sparse targets do not constrain them well. Do not add a
joint just because the dataset has no extra endpoint; add it only when the local
rotation is weakly observed.

Use `vector_alignments` for endpoint direction constraints, for example
wrist-to-hand-end direction, when the endpoint maps to a mesh vertex.

`fit_defaults.pose_weights` may override shared pose-loss defaults for a
profile. Keep these overrides sparse and justify them in YAML comments. Command
line weight flags, when supplied, take precedence for that run.

## 11. Configure Robust Fitting And Bad-Frame Diagnosis

`bad_frame_limb_bounds` defines sequence-relative limb-ratio envelopes. Every
out-of-bounds frame is diagnosed and remains in the sequence output. The bounds
also identify individual target observations eligible for the generic robust
policy:

```yaml
pose_analysis:
  enabled: true
  side_swap_detection: true
  camera_horizontal_axis: 0
  side_profile_max_shoulder_projection_ratio: 0.5
  side_profile_bbox_width_ratio: 1.0
  side_swap_vposer_energy_margin: 3.0

robust_fitting:
  isolated_target_weight: 0.15
  max_downweighted_run: 2
  temporal_gap_factor: 2.0
```

`pose_analysis.enabled` controls the extra quality-analysis and accepted-segment
refit around positional pose optimization. Disable it for trusted mocap-derived
coordinates that still need one SMPL pose fit, such as mmRadarPose. Direct
rotation sources such as CMU also declare it false because they do not use the
positional fitter at all.

Only outlier runs no longer than `max_downweighted_run` are downweighted.
Persistent bad runs retain full positional weight: they are not interpolated,
replaced, or dropped. `temporal_gap_factor` declares when a numeric source-frame
ID jump starts a new temporal segment, preventing velocity or acceleration
regularization from bridging missing source time.

When `pose_analysis.side_swap_detection` is enabled and the profile exposes at least two
anatomical L/R SMPL target pairs, the fitter also evaluates a counterfactual
fit with those target pairs exchanged. A frame is rejected only when its
shoulder projection is below `side_profile_max_shoulder_projection_ratio` and
the counterfactual lowers VPoser energy by more than
`side_swap_vposer_energy_margin`. `camera_horizontal_axis` is the transformed
target axis used for that side-view projection. The bounding-box ratio is
the projected target-box width divided by shoulder breadth from the fitted,
shape-constrained SMPL body. It is recorded as supporting evidence, not used to
rewrite the annotation. Keep these as generic thresholds; do not add sequence
IDs, frame intervals, or annotation corrections to a profile.

Rejected L/R frames and numeric source-time gaps are hard boundaries. Accepted
runs are fitted and serialized independently, so no pose is interpolated across
a rejected interval and no missing source time is compressed.

Use `exclude` for source edges that are unstable or not anatomically meaningful
for frame quality checks.

For an unsplit accepted run, the outputs are:

```text
fit.npz: times, mocap_framerate, bad_frame_indices, bad_frame_ids,
         bad_frame_reasons, source_capture_times, source_dataset_indices,
         source_start_time_seconds, source_start_dataset_index,
         source_start_frame_id
bad_frames.json: frame_index, frame_id, reason
segments.json: parent-to-clip ranges, gaps, and rejected-frame evidence
```

`bad_frame_indices` are zero-based positions in the emitted sequence. Keep both
indices and IDs: an index is convenient for array processing, while an ID
preserves source-facing provenance.

When the recording is split, each accepted run is stored under
`segment_<index>/fit.npz`. Rejected input frames are absent from those NPZ files
and are instead recorded in `segments.json` with both their zero-based selected
index and original dataset index. Each segment also records its parent capture-
time offset so a zero-based AMASS clip can still synchronize with a full source
video without compressing intervening gaps. The same parent timing is embedded
in each `fit.npz`, allowing bundle preparation to align a segment without first
locating its manifest.

## 12. Add Tests

Add focused tests before running long fits:

- profile loads successfully
- invalid profile references fail with clear errors
- sample dataset loads with expected sequence/frame/subject ids
- coordinate transform maps a known point correctly
- source target evaluation returns expected target names and shape
- filename parser extracts expected metadata if used
- short `convert` smoke run completes when model assets are available

If a new loader is added, include loader-specific tests in `tests/`.

## 13. Smoke-Test The Dataset

Start lightweight:

```bash
python -m sparse2smpl.cli inspect dataset DATASET_PATH \
  --profile profiles/DATASET_NAME.yaml
```

Inspect one frame:

```bash
python -m sparse2smpl.cli inspect frame DATASET_PATH \
  --profile profiles/DATASET_NAME.yaml \
  --sequence SEQUENCE_ID \
  --frame FRAME_ID
```

Run a short fit:

```bash
python -m sparse2smpl.cli convert DATASET_PATH \
  --profile profiles/DATASET_NAME.yaml \
  --sequence SEQUENCE_ID \
  --max-frames 20 \
  --output-dir outputs_DATASET_NAME_smoke
```

For repeated experiments, fit or reuse a cached subject shape:

```bash
python -m sparse2smpl.cli fit DATASET_PATH \
  --profile profiles/DATASET_NAME.yaml \
  --subject SUBJECT_ID \
  --output-dir subject_shapes

python -m sparse2smpl.cli convert DATASET_PATH \
  --profile profiles/DATASET_NAME.yaml \
  --sequence SEQUENCE_ID \
  --shape subject_shapes/SUBJECT_ID_shape.npz \
  --output-dir outputs_DATASET_NAME_seq
```

Review the diagnostic plots before tuning weights:

```text
skeleton_overlay.png
mesh_skeleton_overlay.png
root_facing_dot.png
vposer_prior.png
per_keypoint_error.png
```

## 14. Common Failure Modes

- Wrong coordinate transform: skeleton appears rotated, mirrored, or upside down.
- Wrong left/right convention: root facing is flipped or root-facing dot is low.
- Bad target mapping: one limb has persistently high error across frames.
- Shape edge mismatch: fitted body proportions are biased because a source
  endpoint does not correspond to the SMPL target.
- Too many fixed joints: pose cannot adapt even though positional targets exist.
- Too few fixed joints: weakly observed rotations drift.
- Shape fit uses poor frames: distal limbs look too long/short or asymmetric.
- Loader metadata is wrong: subject shapes are accidentally fit across different
  people.

When in doubt, first verify `inspect dataset`, `inspect frame`, and sparse
skeleton plots before changing optimization weights.
