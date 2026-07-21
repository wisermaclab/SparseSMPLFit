# Changelog

All notable user-visible changes are recorded here. This project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses semantic
versioning for published distributions.

## [Unreleased]

### Documentation

- Added a stable downstream bundle-preparation contract that points to the
  public SparseSMPLFit repository, pins the initial release commit, and defines
  manifest-driven segment discovery, validation, provenance, and source-timing
  requirements for AMASS-style base-SMPL sequences.

### Changed

- CLI help now lists the bundled `cmu`, `mmradarpose`, `rtpose`, and `smpl`
  profiles and clarifies that custom YAML profile paths are also supported.
- The visualization notebook can explicitly normalize a uniformly sampled,
  nonzero motion-time offset for playback without relaxing strict CLI loading.
- `inspect amass` now validates the positional source-timing extension as an
  all-or-nothing contract and reports the source time, dataset-index range, and
  starting source frame for bundle consumers.

### Added

- A manifest-backed bundle frame resolver and `inspect bundle-frame` command.
  Requests for parent-level rejected frames or per-segment diagnosed bad frames
  fail explicitly; accepted requests return the owning NPZ, local index, and
  both clip-local and source-capture timestamps.

## [0.1.0] - 2026-07-19

Initial public release.

### Added

- AMASS-style base-SMPL sequence serialization with explicit `times`, canonical
  `mocap_time_length`, frame rate, and right-handed world-axis metadata.
- An `inspect amass` command that checks stored shapes, float64 dtypes,
  finiteness, timing consistency, axes, and pickle-free loading.
- Built-in skeleton profiles that remain available after wheel installation.
- Distribution inspection and clean-install validation for releases.
- CI across supported Python versions, release artifact validation, security
  guidance, and third-party model/data provenance documentation.
- Contributor documentation for environment setup, pytest workflows, output
  compatibility, and pre-submission checks.
- GPL-3.0-only project licensing with SPDX package metadata and source notices.
- Zero-based `bad_frame_indices` in fitted NPZ files and matching indices in
  bad-frame JSON sidecars.
- Parent `segments.json` manifests that preserve rejected-frame indices,
  source IDs, VPoser counterfactual evidence, timing gaps, capture-time offsets,
  and parent mappings for independently timed AMASS-style clips.
- Parent-recording capture times, dataset indices, and start-frame metadata in
  every positional-fit NPZ, preserving camera/radar alignment after splitting.
- Dependency-free labeled C3D trajectory loading and optional CMU surface-shape
  refinement using a separately acquired, reviewed MoSh++ marker layout.

### Changed

- Direct source retargeting now uses the shared YAML `coordinate_transform` to
  normalize source data into native SMPL model space; AMASS world conversion
  remains a separate serializer responsibility.
- Repeated `--device` command options were removed; fitting now discovers a
  usable CUDA or Apple MPS accelerator and falls back to CPU automatically.
- The variadic `--genders` option was replaced by scalar `--gender`, preventing
  a following positional input path from being consumed as another value.
- Shape fitting and motion conversion now report optimization or retargeting
  progress on stderr without contaminating the JSON result written to stdout.
- Profiles now explicitly declare whether positional pose analysis and
  anatomical L/R swap detection apply. mmRadarPose keeps its required pose fit
  but skips analysis/refitting; CMU direct retargeting declares both disabled.
- The top-level CLI was consolidated to `inspect`, `profile`, `fit`, `convert`,
  and `visualize`; `profile` and `fit` accept their inputs directly without
  redundant intermediate subcommands. YAML profiles now select positional
  fitting or direct retargeting instead of exposing pipeline-specific
  conversion commands.
- All converted NPZ files now serialize in AMASS's Z-up, -Y-forward world;
  profile-native root motion and spatial diagnostics are rotated together,
  including the shaped SMPL pelvis-pivot correction required for exact surface
  preservation.
- Uniformly strided frame subsets now receive a correctly reduced output frame
  rate; irregular subsets and gapped AMC sequences are rejected.
- The visualizer treats metadata-free AMASS archives as Z-up/-Y-forward and
  continues to honor explicit coordinate metadata on external inputs.
- Mesh visualization now accepts every compatible AMASS archive without
  requiring positional-fit diagnostics or a YAML profile, and all fitting and
  rendering commands discover the execution device automatically.
- The notebook no longer presents a hand-tuned display projection as a
  source-camera match. A synchronized source AVI is always shown beside one
  fixed SMPL world-frame reference view that preserves root travel. Profiles
  may supply an explicitly uncalibrated default reference camera; CMU does so
  for readable example framing. Only a camera supplied with real calibration
  is labeled as a calibrated view.
- Input, optimization, shape, pose, and provenance arrays receive stricter
  shape/finiteness validation; output writes are atomic.
- Noisy positional profiles now use a shared, YAML-controlled robust policy:
  short isolated limb outliers are downweighted, persistent outlier runs remain
  unmodified, and source-frame gaps split temporal regularization. Rotation-step
  continuity metrics are recorded for review.
- Camera-referenced profiles can detect intermittent anatomical L/R annotation
  swaps without modifying YAML mappings or source data. Side-on frames whose
  swapped-target fit materially improves VPoser energy are rejected; contiguous
  accepted runs are refitted and emitted as separate AMASS-style clips with no
  interpolation or time compression across rejected intervals.

### Security

- VPoser checkpoints load in weights-only mode and project NPZ archives load
  with `allow_pickle=False`.
- Release artifacts are checked to exclude models, datasets, checkpoints,
  fitted shapes, motion archives, generated media, executed notebooks, and
  developer-home paths.
