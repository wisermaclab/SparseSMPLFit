# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Dependency-free C3D timing and labeled point-trajectory reader."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from .types import C3DMetadata, C3DTrajectories


_PROCESSORS = {84: ("Intel", "<"), 86: ("MIPS", ">")}
_UNIT_TO_METRES = {
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "meter": 1.0,
    "metre": 1.0,
    "in": 0.0254,
    "inch": 0.0254,
}


def read_c3d_metadata(path: str | Path) -> C3DMetadata:
    """Read standard C3D header metadata without loading marker trajectories."""
    source_path = Path(path)
    with source_path.open("rb") as handle:
        header = handle.read(512)
        if len(header) != 512:
            raise ValueError(f"C3D file {source_path} is shorter than one header block")
        if header[1] != 80:
            raise ValueError(f"C3D file {source_path} has invalid header magic {header[1]}")
        # Byte zero points to the parameter block, whose processor code selects
        # the byte order needed for numeric header fields.
        parameter_block = int(header[0])
        handle.seek((parameter_block - 1) * 512)
        parameter_header = handle.read(4)
    if len(parameter_header) != 4 or parameter_header[1] != 80:
        raise ValueError(f"C3D file {source_path} has an invalid parameter block")
    processor_code = int(parameter_header[3])
    # DEC/VAX uses a distinct floating-point representation and cannot be read
    # correctly by merely changing struct endianness.
    if processor_code not in _PROCESSORS:
        raise ValueError(
            f"unsupported C3D processor code {processor_code}; "
            "DEC/VAX floating-point headers require an optional full C3D reader"
        )
    processor, endian = _PROCESSORS[processor_code]
    point_count = int(struct.unpack_from(f"{endian}H", header, 2)[0])
    first_frame = int(struct.unpack_from(f"{endian}H", header, 6)[0])
    last_frame = int(struct.unpack_from(f"{endian}H", header, 8)[0])
    point_rate = float(struct.unpack_from(f"{endian}f", header, 20)[0])
    if point_count <= 0 or last_frame < first_frame:
        raise ValueError("C3D header has invalid point or frame counts")
    if not np.isfinite(point_rate) or point_rate <= 0.0:
        raise ValueError("C3D header has an invalid point rate")
    return C3DMetadata(
        source_path=source_path,
        point_count=point_count,
        frame_count=last_frame - first_frame + 1,
        first_frame=first_frame,
        last_frame=last_frame,
        point_rate=point_rate,
        processor=processor,
    )


def read_c3d_trajectories(path: str | Path) -> C3DTrajectories:
    """Read labeled point trajectories from an Intel or MIPS C3D file.

    The implementation intentionally covers the standard POINT group used by
    CMU rather than introducing a heavy optional C3D dependency. Both floating
    point and scaled-integer point storage are supported; analog samples are
    skipped.
    """

    metadata = read_c3d_metadata(path)
    source_path = metadata.source_path
    payload = source_path.read_bytes()
    parameter_block = int(payload[0])
    parameter_offset = (parameter_block - 1) * 512
    processor_code = int(payload[parameter_offset + 3])
    _, endian = _PROCESSORS[processor_code]
    parameters = _read_parameters(payload, parameter_offset, endian)

    point_parameters = parameters.get("POINT")
    if point_parameters is None:
        raise ValueError(f"C3D file {source_path} has no POINT parameter group")
    used = int(_scalar_parameter(point_parameters, "USED"))
    data_start = int(_scalar_parameter(point_parameters, "DATA_START"))
    scale = float(_scalar_parameter(point_parameters, "SCALE"))
    rate = float(_scalar_parameter(point_parameters, "RATE"))
    raw_units = str(_scalar_parameter(point_parameters, "UNITS")).strip().lower()
    labels = _string_array_parameter(point_parameters, "LABELS")
    if used != metadata.point_count:
        raise ValueError(
            f"C3D POINT:USED {used} conflicts with header point count "
            f"{metadata.point_count}"
        )
    if not np.isclose(rate, metadata.point_rate):
        raise ValueError(
            f"C3D POINT:RATE {rate} conflicts with header rate {metadata.point_rate}"
        )
    if len(labels) < used:
        raise ValueError(
            f"C3D POINT:LABELS contains {len(labels)} labels for {used} points"
        )
    labels = labels[:used]
    if raw_units not in _UNIT_TO_METRES:
        raise ValueError(
            f"unsupported C3D POINT:UNITS {raw_units!r}; expected one of "
            f"{sorted(_UNIT_TO_METRES)}"
        )
    if data_start <= 0:
        raise ValueError("C3D POINT:DATA_START must be positive")

    analog_values_per_frame = int(struct.unpack_from(f"{endian}H", payload, 4)[0])
    point_value_size = 4 if scale < 0.0 else 2
    point_bytes_per_frame = used * 4 * point_value_size
    analog_bytes_per_frame = analog_values_per_frame * point_value_size
    frame_bytes = point_bytes_per_frame + analog_bytes_per_frame
    data_offset = (data_start - 1) * 512
    required = data_offset + metadata.frame_count * frame_bytes
    if required > len(payload):
        raise ValueError(
            f"C3D point data requires {required} bytes but file has {len(payload)}"
        )

    points = np.empty((metadata.frame_count, used, 3), dtype=np.float64)
    valid = np.empty((metadata.frame_count, used), dtype=np.bool_)
    if scale < 0.0:
        dtype = np.dtype(f"{endian}f4")
        for frame_index in range(metadata.frame_count):
            offset = data_offset + frame_index * frame_bytes
            values = np.frombuffer(
                payload,
                dtype=dtype,
                count=used * 4,
                offset=offset,
            ).reshape(used, 4)
            points[frame_index] = values[:, :3]
            # A negative residual denotes an invalid point in standard C3D.
            valid[frame_index] = np.all(np.isfinite(values[:, :3]), axis=1) & (
                values[:, 3] >= 0.0
            )
    else:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("C3D POINT:SCALE must be finite and non-zero")
        dtype = np.dtype(f"{endian}i2")
        for frame_index in range(metadata.frame_count):
            offset = data_offset + frame_index * frame_bytes
            values = np.frombuffer(
                payload,
                dtype=dtype,
                count=used * 4,
                offset=offset,
            ).reshape(used, 4)
            points[frame_index] = values[:, :3].astype(np.float64) * scale
            # Integer C3D stores residual/camera information in the fourth word;
            # -1 is the conventional invalid-point sentinel.
            valid[frame_index] = values[:, 3] != -1

    points *= _UNIT_TO_METRES[raw_units]
    valid &= np.all(np.isfinite(points), axis=2)
    points[~valid] = np.nan
    marker_names = tuple(label.rsplit(":", 1)[-1].strip() for label in labels)
    duplicates = sorted({name for name in marker_names if marker_names.count(name) > 1})
    if duplicates:
        raise ValueError(
            "C3D marker names are ambiguous after removing subject prefixes: "
            f"{duplicates}"
        )
    return C3DTrajectories(
        metadata=metadata,
        labels=tuple(labels),
        marker_names=marker_names,
        points=points,
        valid=valid,
        source_units=raw_units,
    )


def _read_parameters(
    payload: bytes,
    parameter_offset: int,
    endian: str,
) -> dict[str, dict[str, tuple[int, tuple[int, ...], bytes]]]:
    """Return raw C3D parameters grouped by their declared group name."""

    group_names: dict[int, str] = {}
    pending: list[tuple[int, str, int, tuple[int, ...], bytes]] = []
    position = parameter_offset + 4
    limit = min(
        len(payload),
        parameter_offset + int(payload[parameter_offset + 2]) * 512,
    )
    while position + 2 <= limit:
        name_length = int(struct.unpack_from("b", payload, position)[0])
        if name_length == 0:
            break
        group_id = int(struct.unpack_from("b", payload, position + 1)[0])
        size = abs(name_length)
        name_start = position + 2
        offset_position = name_start + size
        if offset_position + 2 > limit:
            raise ValueError("C3D parameter record extends past the parameter section")
        name = payload[name_start:offset_position].decode("latin-1").upper()
        next_offset = int(struct.unpack_from(f"{endian}h", payload, offset_position)[0])
        next_position = offset_position + next_offset
        if next_offset <= 0 or next_position <= position or next_position > limit:
            raise ValueError(f"C3D parameter {name!r} has an invalid record offset")
        value_position = offset_position + 2
        if group_id < 0:
            group_names[-group_id] = name
        else:
            if value_position + 2 > next_position:
                raise ValueError(f"C3D parameter {name!r} has a truncated value")
            data_type = int(struct.unpack_from("b", payload, value_position)[0])
            dimension_count = int(payload[value_position + 1])
            dimensions_start = value_position + 2
            dimensions_end = dimensions_start + dimension_count
            dimensions = tuple(int(value) for value in payload[dimensions_start:dimensions_end])
            item_count = int(np.prod(dimensions, dtype=np.int64)) if dimensions else 1
            data_size = abs(data_type) * item_count
            data_end = dimensions_end + data_size
            if data_type not in {-1, 1, 2, 4} or data_end > next_position:
                raise ValueError(f"C3D parameter {name!r} has unsupported or truncated data")
            pending.append(
                (group_id, name, data_type, dimensions, payload[dimensions_end:data_end])
            )
        position = next_position

    groups: dict[str, dict[str, tuple[int, tuple[int, ...], bytes]]] = {}
    for group_id, name, data_type, dimensions, data in pending:
        group_name = group_names.get(group_id)
        if group_name is None:
            raise ValueError(f"C3D parameter {name!r} references unknown group {group_id}")
        groups.setdefault(group_name, {})[name] = (data_type, dimensions, data)
    # Retain byte order beside each numeric value by normalizing it now.
    normalized: dict[str, dict[str, tuple[int, tuple[int, ...], bytes]]] = {}
    for group_name, values in groups.items():
        normalized[group_name] = {}
        for name, (data_type, dimensions, data) in values.items():
            if data_type in {2, 4} and endian == ">":
                dtype = np.dtype(">i2" if data_type == 2 else ">f4")
                native_dtype = np.dtype("<i2" if data_type == 2 else "<f4")
                data = np.frombuffer(data, dtype=dtype).astype(native_dtype).tobytes()
            normalized[group_name][name] = (data_type, dimensions, data)
    return normalized


def _scalar_parameter(parameters, name: str):
    try:
        data_type, dimensions, data = parameters[name]
    except KeyError as exc:
        raise ValueError(f"C3D POINT group is missing required parameter {name}") from exc
    if data_type == -1:
        return data.decode("latin-1").rstrip("\x00 ")
    if dimensions and int(np.prod(dimensions, dtype=np.int64)) != 1:
        raise ValueError(f"C3D POINT:{name} must be scalar")
    if data_type == 1:
        return int(data[0])
    if data_type == 2:
        return int(struct.unpack("<h", data)[0])
    if data_type == 4:
        return float(struct.unpack("<f", data)[0])
    raise ValueError(f"C3D POINT:{name} has unsupported type {data_type}")


def _string_array_parameter(parameters, name: str) -> tuple[str, ...]:
    try:
        data_type, dimensions, data = parameters[name]
    except KeyError as exc:
        raise ValueError(f"C3D POINT group is missing required parameter {name}") from exc
    if data_type != -1 or not dimensions:
        raise ValueError(f"C3D POINT:{name} must be a character array")
    width = dimensions[0]
    count = int(np.prod(dimensions[1:], dtype=np.int64)) if len(dimensions) > 1 else 1
    return tuple(
        data[index * width : (index + 1) * width]
        .decode("latin-1")
        .rstrip("\x00 ")
        for index in range(count)
    )


def validate_c3d_sync(metadata: C3DMetadata, frame_ids: np.ndarray) -> None:
    """Require AMC frame count and endpoints to match a C3D capture exactly.

    Raises:
        ValueError: If the AMC IDs and C3D header describe different frame
            counts or ranges. This function never resamples either source.
    """

    # Require exact count and endpoints. Silent trimming or interpolation would
    # corrupt the AMASS timing contract and sensor alignment.
    ids = np.asarray(frame_ids, dtype=np.int64)
    if len(ids) != metadata.frame_count:
        raise ValueError(
            f"AMC has {len(ids)} frames but C3D has {metadata.frame_count}; "
            "explicit resampling is not implemented"
        )
    if ids[0] != metadata.first_frame or ids[-1] != metadata.last_frame:
        raise ValueError(
            f"AMC frame range {ids[0]}..{ids[-1]} does not match "
            f"C3D range {metadata.first_frame}..{metadata.last_frame}"
        )
