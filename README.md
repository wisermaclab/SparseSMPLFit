# SparseSMPLFit

SparseSMPLFit is an alpha-stage Python toolkit for fitting base-SMPL shape and
pose from sparse 3D skeleton observations. Its core abstraction is a YAML
profile that describes the input layout, coordinate system, joint mapping, and
fitting behavior. RT-Pose, mmRadarPose, and CMU are bundled as example
integrations rather than treated as the purpose of the toolkit. A
profile-selected Acclaim ASF/AMC pipeline also demonstrates direct retargeting
when authoritative joint rotations are available.

The Python distribution contains code and four built-in profiles. It does
**not** contain SMPL models, VPoser checkpoints, motion-capture datasets, or
generated fit artifacts. Those assets must be obtained separately under their
own terms; see [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md).

## Dataset licensing

SparseSMPLFit's `GPL-3.0-only` license covers the project code and
documentation; it does not relicense any dataset. Dataset files and
derived material remain subject to their applicable source dataset licenses,
including attribution, use, and redistribution restrictions. No dataset files
or dataset-derived samples are distributed in this repository or its Python
artifacts; acquire all inputs separately under their source terms.

## Current capabilities

- Profile-driven loaders for JSON skeleton annotations and NumPy sequences
  shaped `(T, J, 3)`, `(T, J*3)`, or one frame `(J, 3)`.
- Built-in reference profiles for native SMPL-24 observations and example
  integrations with RT-Pose, mmRadarPose/HSS-26, and CMU ASF/AMC.
- Subject-level SMPL shape fitting from robust profile-defined limb lengths.
- Sparse sequence pose fitting with root orientation, translation, and VPoser
  latent optimization.
- Profile-selected Acclaim ASF/AMC-to-base-SMPL retargeting without VPoser or
  inverse kinematics.
- Pickle-free, validated AMASS-style base-SMPL NPZ output.
- Sparse/mesh overlays, per-keypoint errors, root-facing diagnostics, and
  VPoser-prior diagnostics.
- Profile-controlled robust fitting for noisy positional skeletons: short,
  isolated limb glitches can be downweighted, persistent limb anomalies are
  never interpolated, and source-time gaps become clip boundaries.
- Counterfactual L/R-label diagnosis using side-view geometry and VPoser energy;
  likely swaps are rejected rather than used to rewrite source annotations.
- Auditable manifests mapping rejected input indices and source IDs to the
  remaining contiguous AMASS-style clips.

## Installation

Python 3.10 or newer is required.

From a source checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ".[fit,dev]"
```

From an installed release, select the extras needed for the task:

```bash
python -m pip install "sparse-smpl-fit[fit]"
sparse-smpl-fit --help
sparse-smpl-fit --version
visualize-smpl --help
```

Available extras are:

- `fit`: PyTorch, SMPL-X's Python package, SciPy, and Matplotlib;
- `notebook`: JupyterLab, widgets, and the interactive Matplotlib backend;
- `video`: headless OpenCV for source-AVI decoding;
- `dev`: pytest and distribution build/check tools.

Base installation with no extras supports profile loading, dataset inspection,
profile generation, Acclaim ASF/AMC parsing, labeled C3D point reading, and NPZ
validation. Fitting and mesh rendering require `fit`.

## Required model and data assets

Fitting commands use these default locations relative to the current working
directory:

```text
models/smpl_models/smpl/SMPL_NEUTRAL.pkl
models/smpl_models/smpl/SMPL_MALE.pkl
models/smpl_models/smpl/SMPL_FEMALE.pkl
models/vposer_v1_0/snapshots/TR00_E096.pt
```

Use `--model-root` and `--vposer-checkpoint` to choose other locations. The
SMPL root passed to `--model-root` must be a layout accepted by
`smplx.create(..., model_type="smpl")`. Inspect a local asset tree with:

```bash
sparse-smpl-fit inspect models models
```

Source inspection does not require body-model files. Source shape fitting and
direct conversion do require base-SMPL model files. Profile-driven pose fitting
also requires the supported VPoser checkpoint.

Dataset paths below show a suggested source-checkout layout. The files are not
distributed; replace the paths with data you acquired and are permitted to use.

## Built-in profiles

Installed packages include immutable reference profiles:

| Profile | Example use |
| --- | --- |
| `smpl` | Positional observations already using the base-SMPL 24-joint layout |
| `rtpose` | Sparse JSON skeleton observations |
| `mmradarpose` | HSS-26 positional skeleton arrays |
| `cmu` | ASF/AMC joint rotations with optional synchronized C3D markers |

These profiles exercise the same profile-selection mechanism available to
custom datasets. They are examples of supported mappings and source pipelines,
not dataset-specific operating modes.

No command chooses a profile from a dataset-specific default. Commands that
interpret source data require `--profile`. Profile arguments accept either a
built-in name (with an optional `.yaml` suffix) or an explicit custom YAML
path. An existing custom path wins over a built-in name:

```bash
sparse-smpl-fit inspect dataset /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml
```

Source checkouts also keep reviewable copies under `profiles/`. Python callers
can resolve a packaged profile without relying on the working directory:

```python
from sparse2smpl.resources import BUILTIN_PROFILE_NAMES, builtin_profile_path

print(BUILTIN_PROFILE_NAMES)
smpl_profile = builtin_profile_path("smpl")
```

For example, inspect observations using the profile that describes their source
layout:

```bash
sparse-smpl-fit inspect dataset /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml

sparse-smpl-fit inspect frame /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml \
  --frame 2
```

`inspect dataset` and `inspect frame` are the recommended checks before a long
fit.

## Profile-driven fitting

`profile` and `fit` serve different purposes. `profile` creates a YAML
description of a source dataset or motion format. `fit` consumes data through
an existing profile and estimates reusable, subject-specific SMPL shape
coefficients (`betas`). Shape is normally estimated once per subject; motion
conversion then keeps that shape and gender fixed.

Fit and cache a subject shape:

```bash
sparse-smpl-fit fit \
  /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml \
  --subject subject_01 \
  --gender neutral \
  --output-dir subject_shapes
```

Fit a short sequence using that shape:

```bash
sparse-smpl-fit convert \
  /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml \
  --shape subject_shapes/subject_01_shape.npz \
  --max-frames 20 \
  --output-dir outputs
```

For a one-off run, `convert` fits shape first when `--shape` is omitted:

```bash
sparse-smpl-fit convert /path/to/skeletons.npy \
  --profile /path/to/custom_profile.yaml \
  --gender neutral \
  --max-frames 20 \
  --output-dir outputs
```

Iteration counts come from each profile unless overridden with `--iterations`,
`--shape-iterations`, or `--pose-iterations`. Fitting automatically selects an
available CUDA or Apple MPS accelerator and otherwise uses CPU; the selected
device is included in the command's JSON summary. `fit` and `convert` show
optimization progress and current loss on stderr while preserving the final
machine-readable JSON on stdout.

### How profiles drive the fit

Important profile fields include:

- `dataset`: loader, frame rate, layouts, filename parsing, and subject groups;
- `joint_names` and `source_edges`: source order and connectivity;
- `coordinate_transform`: source coordinates to SMPL coordinates;
- `targets`: source-to-SMPL landmark mappings;
- `shape_limb_edges`, `symmetric_limb_pairs`, and `shape_frame_selection`;
- `root_initialization`, `keypoint_weights`, and `vector_alignments`;
- `fixed_smpl_joints` and `bad_frame_limb_bounds`;
- `fit_defaults`: default shape/pose budgets and optional pose-loss weights;
- `pose_analysis`: whether to run positional quality analysis/refitting and the
  optional anatomical L/R counterfactual;
- optional `visualization.reference_camera`: a fixed, explicitly uncalibrated
  model-world display preference for source-video comparison;
- `robust_fitting`: isolated-target reliability, maximum short-run length,
  and source-gap threshold.

Supported source target operators are `joint`, `midpoint`, `lerp`, and
`extrapolate`. SMPL targets additionally support `mesh_vertex`.

See [HOWTO_NEW_DATASET.md](HOWTO_NEW_DATASET.md) for loader selection, profile
authoring, validation, and smoke-testing guidance. A BVH hierarchy can seed a
profile, but dataset-specific mappings and coordinate conventions still require
manual review:

```bash
sparse-smpl-fit profile skeleton.bvh \
  --name my_dataset \
  --output profiles/my_dataset.yaml
```

## Rotation-based source conversion: CMU example

The bundled `cmu` profile retargets authoritative ASF/AMC local rotations to
base SMPL while preserving root travel. It works in native SMPL
Y-up/+Z-forward space, then serializes the result in AMASS Z-up/-Y-forward
coordinates.

After acquiring the CMU files separately, inspect the source mapping:

```bash
sparse-smpl-fit inspect source \
  --profile cmu \
  --skeleton "data/CMU/walking straight/105.asf" \
  --motion "data/CMU/walking straight/105_02.amc.txt" \
  --sync-metadata "data/CMU/walking straight/105_02.c3d"
```

Fit one reusable shape per subject, choosing gender from known metadata:

```bash
sparse-smpl-fit fit "data/CMU/walking straight/105.asf" \
  --profile cmu \
  --gender neutral \
  --output-dir subject_shapes
```

Convert a trial with that shape:

```bash
sparse-smpl-fit convert "data/CMU/walking straight/105_02.amc.txt" \
  --profile cmu \
  --skeleton "data/CMU/walking straight/105.asf" \
  --sync-metadata "data/CMU/walking straight/105_02.c3d" \
  --shape subject_shapes/105_shape.npz \
  --output-dir outputs_cmu/105_02.npz
```

`--output-dir` may name either a directory or an `.npz` file for direct
retargeting. Without `--shape`, provide `--gender`; `--shape-output` can retain
the fitted shape for later trials.

The optional synchronized C3D must cover the same frame range as the AMC. With
`--shape` it is used only for synchronization; when shape is fitted inline, it
can refine the result if a reviewed marker-to-SMPL attachment layout is
available. It never replaces the AMC pose or infers gender. See
[THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md#mosh-marker-attachment-layout)
for the optional MoSh++ layout. The CMU profile exports rigid base-SMPL hands,
not finger motion.

## Output contract

All newly written pose archives use a validated, pickle-free AMASS-style
**base-SMPL** contract:

| Field | Contract |
| --- | --- |
| `poses` | finite `float64`, shape `(T, 72)`, axis-angle radians; global root first |
| `trans` | finite `float64`, shape `(T, 3)`, metres |
| `betas` | finite `float64`, shape `(10,)` |
| `gender` | scalar string: `neutral`, `male`, or `female` |
| `mocap_framerate` | positive scalar frames per second |
| `times` | finite `float64`, shape `(T,)`, zero-based and uniformly spaced at `1 / mocap_framerate` |
| `mocap_time_length` | scalar clip length in seconds equal to `T / mocap_framerate` |
| `world_up_axis` | scalar `z` (fixed AMASS world convention) |
| `world_forward_axis` | scalar `-y` (fixed AMASS world convention) |

### Base-SMPL pose layout and hierarchy

For frame `t`, `poses[t]` is exactly 24 consecutive axis-angle rotation
vectors. Joint `i` occupies `poses[t, 3*i:3*i+3]`. Joint 0 is the pelvis/root:
its rotation is global in the archive's world frame. Every other block is a
local joint rotation relative to the parent shown below. `trans[t]` is the
pelvis/root's global translation and is not part of the 72 pose values.

```text
0 pelvis
|-- 1 left_hip -- 4 left_knee -- 7 left_ankle -- 10 left_foot
|-- 2 right_hip -- 5 right_knee -- 8 right_ankle -- 11 right_foot
`-- 3 spine1 -- 6 spine2 -- 9 spine3
    |-- 12 neck -- 15 head
    |-- 13 left_collar -- 16 left_shoulder -- 18 left_elbow
    |   `-- 20 left_wrist -- 22 left_hand
    `-- 14 right_collar -- 17 right_shoulder -- 19 right_elbow
        `-- 21 right_wrist -- 23 right_hand
```

The numeric labels are the serialized joint indices, not a depth-first order;
the blocks are stored from index 0 through 23. Joints 22 and 23 rotate the
base-SMPL model's terminal left- and right-hand segments as rigid units. There
are no finger joints in this hierarchy.

For `T` frames, `times = arange(T) / mocap_framerate`, so the final sample's
timestamp is `times[-1] = (T - 1) / mocap_framerate`. The stored clip length is
instead `mocap_time_length = T / mocap_framerate`, matching the AMASS/MoSh++
convention. A one-frame clip therefore starts at time zero and has length
`1 / mocap_framerate`.

The two explicit world-axis fields prevent consumers from guessing a coordinate
frame. Every converted NPZ follows AMASS's right-handed Z-up, -Y-forward world,
with +X pointing to the subject's left. Profile-driven fitting may still use
base SMPL's native Y-up, +Z-forward coordinates internally; serialization
rotates the global root orientation, translation, targets, fitted joints, and
facing vectors together. Translation includes the shaped SMPL pelvis-pivot
correction, so reconstructing the converted pose rotates the complete surface
without shifting it. Inputs already in AMASS coordinates pass through without
an additional rotation. The CMU retargeter instead produces native SMPL
Y-up/+Z-forward motion, which the shared writer rotates during serialization.

When a profile-driven positional conversion selects a constant source-position
stride greater than one, the exported frame rate is divided by that stride.
Irregular or reordered selections are rejected because they cannot be
represented by one uniform AMASS frame rate. For noisy positional input,
rejected frames and numeric source-time gaps split the result into separate
uniform clips; missing time is never compressed into one AMASS timeline. AMC
frame IDs must likewise be contiguous; this release does not silently compress
missing CMU samples.

Profile-driven fits add source identifiers, targets, fitted joints, errors,
diagnosis arrays, fit metrics, and profile metadata. CMU conversion adds
non-object source and retargeting provenance. Every archive must load with
`numpy.load(path, allow_pickle=False)`.

Validate an output through the CLI:

```bash
sparse-smpl-fit inspect amass /path/to/motion.npz
```

The command prints the frame count, pose dimension, gender, frame rate, final
sample timestamp, clip duration, and field list. The same validator is
available as a Python API and raises `ValueError` for a contract violation:

```python
from sparse2smpl.amass_io import validate_amass_smpl, write_amass_smpl

summary = validate_amass_smpl("/path/to/motion.npz")
```

### Compatibility boundary

This is AMASS-style metadata around a 72-value **base-SMPL** pose, not strict
AMASS SMPL-H/DMPL output. It has no articulated SMPL-H hands and no DMPL
soft-tissue parameters. In the common 156-value SMPL-H pose layout, the body
portion ends after base-SMPL joint 21 (`right_wrist`) at 66 values, and the
remaining 90 values describe 15 articulated joints per hand. Base-SMPL blocks
22 and 23 instead rotate the two rigid terminal hand segments shown above, so
they are not the first two SMPL-H finger rotations. Appending zeros to all 72
base-SMPL values would therefore put rotations into the wrong SMPL-H joints.
A strict SMPL-H/DMPL consumer may also require different model files and fields
such as DMPL coefficients. It must explicitly support base SMPL or perform a
model-aware conversion that handles the two pose spaces deliberately. `times`,
`world_up_axis`, and `world_forward_axis` are self-describing extensions. The
positional-source timing fields described below are provenance extensions as
well; they do not replace or alter any AMASS core field. AMASS consumers that
ignore unknown NPZ fields can continue to use the standard core fields.

## Output layout and diagnostics

Positional `convert` operations always write a parent manifest. With one accepted
contiguous run, the layout is:

```text
<output-dir>/seq_<sequence>/fit.npz
<output-dir>/seq_<sequence>/bad_frames.json
<output-dir>/seq_<sequence>/segments.json
<output-dir>/seq_<sequence>/diagnostics/
```

If rejected frames or source-time gaps split the recording, each accepted run
gets its own AMASS-style archive and diagnostics directory:

```text
<output-dir>/seq_<sequence>/segments.json
<output-dir>/seq_<sequence>/segment_000/fit.npz
<output-dir>/seq_<sequence>/segment_000/bad_frames.json
<output-dir>/seq_<sequence>/segment_000/diagnostics/
<output-dir>/seq_<sequence>/segment_001/fit.npz
...
```

`segments.json` records each clip's parent input range, source IDs, original
capture-time offset, frame rate, and duration. Every segment `fit.npz` also
stores `source_capture_times` and `source_dataset_indices`, plus the scalar
`source_start_time_seconds`, `source_start_dataset_index`, and
`source_start_frame_id`. Thus downstream consumers can align a split positional
clip with its parent recording or another synchronized stream. The standard
`times` array remains local to the emitted AMASS clip and starts at zero. The
manifest's `rejected_frames` entries record zero-based selected and dataset
indices, source-facing IDs, original and swapped VPoser energies, their
improvement, side-view evidence, and the no-interpolation policy.

The timing fields have distinct meanings:

- `times[T]`: zero-based time within the emitted AMASS clip.
- `source_capture_times[T]`: time of every emitted pose measured from the start
  of the unsplit source recording.
- `source_dataset_indices[T]`: original dataset position of every emitted pose.
- `source_start_time_seconds`: convenience copy of
  `source_capture_times[0]`.
- `source_start_dataset_index`: convenience copy of
  `source_dataset_indices[0]`.
- `source_start_frame_id`: source-facing identifier of the first emitted frame.

Bundle preparation should use `source_capture_times` for per-frame camera or
radar alignment. For an older archive without embedded timing, read the matching
segment's `parent_time_start_seconds` from `segments.json` and add its local
`times`. If neither source is present, `times` describes only the clip-local
timeline and cannot recover its position in the parent recording.

These fields are written during positional `convert`. Outputs generated by
older releases must be regenerated to embed them; their existing
`segments.json` remains a valid fallback until then.

Diagnostics can include:

```text
skeleton_overlay.png
mesh_skeleton_overlay.png
root_facing_dot.png
vposer_prior.png
per_keypoint_error.png
```

Render a mesh preview from any converted archive:

```bash
sparse-smpl-fit visualize \
  /path/to/converted/fit.npz \
  --model-root models/smpl_models
```

The same command accepts direct-retarget AMASS archives such as CMU output;
no profile or pose-fitting diagnostic arrays are required:

```bash
sparse-smpl-fit visualize \
  outputs/105_02.npz
```

For animation and frame-range controls, use the installed advanced visualizer:

```bash
visualize-smpl outputs_cmu/105_02.npz \
  --model-root models/smpl_models \
  --output renders/105_02.png \
  --max-frames 6
```

Use a `.gif` suffix for a Pillow animation, an `.mp4` suffix for video, or a
suffix-free output path for numbered PNG frames. MP4 rendering requires an
`ffmpeg` executable. A source checkout also includes the optional interactive
notebook at `tools/visualize_smpl.ipynb`. It discovers the built-in profile from
the archive's `profile` or `retarget_profile` metadata. The CMU example profile
supplies a fixed uncalibrated reference camera that gives its reference AVI a
readable world-frame comparison without changing `poses`, `trans`, or root
travel. A custom profile can be selected with the notebook's
`PROFILE_OVERRIDE`. Profile reference cameras are never labeled as calibrated
and never pan per frame.

## Limitations

- The project is alpha-stage; profiles and numerical behavior may change.
- Licensed model weights and datasets are not distributed with the package.
- Generic profile-driven fitting currently accepts the supported JSON skeleton
  schema and dense NumPy skeleton arrays. Other formats need a loader or
  preprocessing step.
- Pose fitting targets sparse positions and is not a replacement for a
  calibrated marker-based body fitting system.
- When profile pose analysis is enabled, ordinary limb and VPoser-threshold
  diagnoses inside accepted clips are stored
  as `bad_frame_indices` (zero-based clip positions) and `bad_frame_ids`. Short
  limb-outlier runs may receive lower target weights; persistent limb anomalies
  retain their observations and are never interpolated. Frames that pass both
  the side-view check and the L/R-swapped VPoser-improvement threshold are
  excluded from fitting and recorded in `segments.json`; they are not repaired,
  interpolated, or emitted as placeholder poses. Source-time gaps likewise
  split clips rather than smoothing or compressing missing time.
- Generic full-sequence outputs use the uniform frame rate declared in the
  profile; uniformly strided subsets use a correspondingly reduced rate.
  The fitter does not ingest arbitrary sensor timestamps; positional outputs
  preserve available source capture times and frame IDs so downstream systems
  can align them with synchronized streams.
- CMU input must be a fully specified AMC. Marker-based shape refinement
  requires a reviewed base-SMPL attachment layout; it is skipped and reported
  when the optional layout provider is unavailable.
- The bundled CMU profile exports rigid base-SMPL hands, not CMU finger motion.
- Mesh-vertex targets assume the expected base-SMPL topology and must be reviewed
  when using different model assets.
- Results depend on input quality, profile mappings, model/checkpoint versions,
  optimization budgets, and device numerics. Review diagnostics before using an
  output downstream.

## Tests

Install development dependencies and run the current suite without relying on a
stale count in this document:

```bash
python -m pip install -e ".[fit,dev]"
python -m pytest -q
```

Some integration tests require user-supplied model or dataset assets and may be
skipped when those assets are absent.

See [CONTRIBUTING.md](CONTRIBUTING.md) for `.venv` setup, focused pytest
commands, optional-asset test behavior, output compatibility expectations, and
the checks to run before submitting a change.

## Project documents

SparseSMPLFit is licensed under the GNU General Public License v3.0 only
(`GPL-3.0-only`). Copyright © 2026 Wireless System Research Group,
McMaster University. See [LICENSE](LICENSE) for the complete terms. This code
license does not grant rights to separately acquired third-party assets.

SparseSMPLFit's Python package does not grant rights to SMPL/VPoser model files,
motion-capture datasets, or derived artifacts. Review acquisition, citation,
and redistribution requirements in
[THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md) before publishing or sharing
inputs, checkpoints, meshes, or fitted outputs.

- [CHANGELOG.md](CHANGELOG.md): user-visible changes and release status;
- [BUNDLE_PREPARATION.md](BUNDLE_PREPARATION.md): downstream conversion,
  frame resolution/rejection, segmentation, validation, timing, and provenance
  contract;
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup, testing, and change
  checks;
- [LICENSE](LICENSE): GNU General Public License v3.0-only terms;
- [SECURITY.md](SECURITY.md): supported versions, private reporting, and
  untrusted-file guidance;
- [RELEASING.md](RELEASING.md): maintainer release gates and artifact checks;
- [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md): model/data acquisition,
  citations, provenance, and redistribution cautions.

## Use from a bundle-preparation repository

Downstream bundle builders should pin an immutable SparseSMPLFit revision, run
the profile-driven `convert` command, and treat each generated `segments.json`
as the authoritative list of clips. Rejected frames and source-time gaps may
split one input into several clips; do not infer a fixed `fit.npz` path or join
segments across a gap.

Resolve requested source frames through the manifest and validate every
selected archive:

```bash
sparse-smpl-fit inspect bundle-frame \
  prepared_sequences/seq_<sequence>/segments.json \
  --frame-id <requested-frame-id>

sparse-smpl-fit inspect amass \
  prepared_sequences/seq_<sequence>/segment_<index>/fit.npz
```

Bundle metadata should retain the pinned revision, exact command, profile,
source provenance and license, manifest, and validation results. See the
[bundle preparation contract](BUNDLE_PREPARATION.md) for installation,
conversion, timing, frame-resolution, and validation details. Generated motion
uses the [base-SMPL output contract](#output-contract), including its
[SMPL-H/DMPL compatibility boundary](#compatibility-boundary).
