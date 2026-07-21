# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

# Bundle preparation contract

This document is the stable integration guide for downstream repositories that
use [SparseSMPLFit](https://github.com/wisermaclab/SparseSMPLFit) to create
AMASS-style base-SMPL motion for a synchronized data bundle.

SparseSMPLFit creates the motion artifact; it does not grant redistribution
rights for the source data, SMPL/VPoser assets, or generated derivatives. Check
and record those terms separately as described in
[THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md).

## Pin the converter

Record an immutable revision in the bundle recipe. The initial `0.1.0` release
commit is:

```text
d5ae1946e4fc57cbde4305191631c07b48c51091
```

It can be installed with the fitting dependencies directly from GitHub:

```bash
python -m pip install \
  "sparse-smpl-fit[fit] @ git+https://github.com/wisermaclab/SparseSMPLFit.git@d5ae1946e4fc57cbde4305191631c07b48c51091"
```

Do not silently follow `main` in a reproducible preparation pipeline. Update
the pinned revision deliberately after reviewing the changelog and rebuilding
the bundle.

## Produce an RT-Pose sequence

After separately acquiring the source dataset and required SMPL/VPoser assets,
a sequence can be converted through the built-in RT-Pose profile:

```bash
sparse-smpl-fit convert data/RT-Pose/Train.json \
  --profile rtpose \
  --sequence 186 \
  --gender neutral \
  --output-dir prepared_sequences
```

Use a reviewed `--shape` artifact instead of `--gender` when the subject shape
was fitted separately. The profile supplies the RT-Pose coordinate transform,
frame rate, joint mapping, quality policy, and fitting defaults.

## Discover outputs from the manifest

A positional conversion always writes:

```text
prepared_sequences/seq_186/segments.json
```

Treat `segments.json` as the authoritative list of emitted clips. Do not assume
that a conversion produced one `fit.npz`, and do not discover clips by sorting
directory names. Each entry under `segments` contains an `output_path` relative
to the directory containing the manifest.

With one accepted contiguous run, the path is normally:

```text
prepared_sequences/seq_186/fit.npz
```

Rejected frames or source-time gaps can instead produce:

```text
prepared_sequences/seq_186/segment_000/fit.npz
prepared_sequences/seq_186/segment_001/fit.npz
...
```

Frames rejected by pose analysis are absent from every emitted NPZ and are
listed under `rejected_frames`. Source gaps are listed under
`source_gap_breaks`. Both are hard clip boundaries: never concatenate adjacent
segments or interpolate across the missing interval. A manifest may contain no
segments if no input frame was accepted; bundle preparation must handle that as
a failed or skipped source sequence.

`diagnosed_input_frames` and the per-clip `bad_frame_indices` are diagnostic
flags, not necessarily omitted poses. They are distinct from the manifest's
`rejected_frames`, but the bundle frame resolver rejects both categories so a
flagged pose cannot be selected accidentally.

## Resolve a requested frame

Bundle preparation should request a frame through the manifest resolver rather
than choose an NPZ path itself. For a camera-facing frame ID:

```bash
sparse-smpl-fit inspect bundle-frame \
  prepared_sequences/seq_186/segments.json \
  --frame-id 000288
```

An accepted request exits with status zero and reports `motion_path`,
`segment_id`, `local_index`, `clip_time_seconds`, and
`source_capture_time_seconds`. Exactly one of these identifiers may be used:

- `--frame-id` for `frame_ids`;
- `--source-frame-id` for `source_frame_ids`;
- `--dataset-index` for `source_dataset_indices`;
- `--selected-index` for the parent manifest's selected-frame position.

A frame under the manifest's `rejected_frames` or the owning clip's
`bad_frame_indices` returns status `rejected` on stderr and exits with code 2.
An unknown frame returns status `not_found` and exits with code 3. Neither case
returns a motion path.

Python bundle builders can use the same checked resolver directly:

```python
from sparse2smpl.bundle import RejectedBundleFrameError, resolve_bundle_frame

try:
    location = resolve_bundle_frame(
        "prepared_sequences/seq_186/segments.json",
        frame_id="000288",
    )
except RejectedBundleFrameError:
    # Do not substitute, interpolate, or silently choose an adjacent frame.
    raise

motion_path = location.motion_path
local_index = location.local_index
```

## Timing carried by every positional clip

Every emitted positional `fit.npz` has two clocks:

| Field | Meaning |
| --- | --- |
| `times[T]` | Uniform, zero-based time inside this AMASS-style clip |
| `mocap_framerate` | Clip sampling rate in frames per second |
| `mocap_time_length` | `T / mocap_framerate` |
| `source_capture_times[T]` | Each pose's time in the unsplit source recording |
| `source_dataset_indices[T]` | Each pose's original dataset position |
| `source_start_time_seconds` | Copy of `source_capture_times[0]` |
| `source_start_dataset_index` | Copy of `source_dataset_indices[0]` |
| `source_start_frame_id` | Source-facing identifier for the first pose |

For example, a segment that begins 14.3 seconds into its source recording still
has `times[0] == 0.0`, while `source_capture_times[0] == 14.3`. Use `times` for
playing the independent motion clip and `source_capture_times` for camera or
radar alignment. Keep both arrays in the bundle.

These timing fields are SparseSMPLFit provenance extensions around the
AMASS-style base-SMPL core. The motion remains a 72-value base-SMPL pose, not a
strict AMASS SMPL-H/DMPL sequence.

## Validate and consume every segment

The CLI validator checks the AMASS-style core and, when present, the complete
source-timing extension:

```bash
sparse-smpl-fit inspect amass \
  prepared_sequences/seq_186/segment_000/fit.npz
```

A bundle-preparation script can validate all manifest entries without encoding
the split layout itself:

```python
import json
from pathlib import Path

from sparse2smpl.amass_io import validate_amass_smpl

sequence_dir = Path("prepared_sequences/seq_186")
manifest = json.loads((sequence_dir / "segments.json").read_text())

for segment in manifest["segments"]:
    motion_path = sequence_dir / segment["output_path"]
    summary = validate_amass_smpl(motion_path)
    if not summary["source_timing_present"]:
        raise ValueError(f"missing source timing: {motion_path}")
```

For an archive generated before the timing extension was added, the manifest's
`parent_time_start_seconds + times` is a migration fallback. Regenerate the
archive before preparing a new bundle so the timing is self-contained.

## Record with the bundle

Keep at least the following provenance beside the generated motion:

- SparseSMPLFit repository URL and pinned commit;
- SparseSMPLFit version and exact command line;
- profile name or custom YAML plus its content hash;
- source dataset identity, acquisition location, license, attribution, and any
  modification or privacy-processing notice;
- SMPL/VPoser asset versions without redistributing restricted model files;
- `segments.json` and the validator result for every included clip.

See the README's [output contract](README.md#output-contract) for the complete
base-SMPL fields and its
[compatibility boundary](README.md#compatibility-boundary) before integrating
with a strict AMASS consumer.
