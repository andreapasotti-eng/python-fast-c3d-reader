"""Synthetic C3D writer for unit tests, benchmarks, and cross-language verification."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

PathLike = Union[str, os.PathLike[str]]


def _pack_string_array_param(
    group_id: int, name: str, strings: Sequence[str], *, endian: str = "<", is_last: bool = False
) -> bytes:
    max_len = max([len(s) for s in strings] + [4])
    n_items = len(strings)
    arr = np.full((max_len, n_items), ord(" "), dtype=np.uint8)
    for col, s in enumerate(strings):
        b = s.encode("latin-1", errors="replace")[:max_len]
        arr[: len(b), col] = np.frombuffer(b, dtype=np.uint8)
    payload = arr.tobytes(order="F")

    name_b = name.encode("latin-1")
    meta = bytes([0xFF & (-1)]) + bytes([2, max_len, n_items])  # dtype=-1, ndims=2
    desc_b = b""
    body = meta + payload + bytes([len(desc_b)]) + desc_b
    next_offset = 0 if is_last else (2 + len(body))
    return (
        struct.pack("bb", len(name_b), group_id)
        + name_b
        + struct.pack(f"{endian}h", next_offset)
        + body
    )


def _pack_numeric_array_param(
    group_id: int,
    name: str,
    values: np.ndarray,
    data_type_code: int,
    *,
    endian: str = "<",
    scalar: bool = False,
    is_last: bool = False,
) -> bytes:
    name_b = name.encode("latin-1")
    if data_type_code == 2:
        dt = f"{endian}i2"
    elif data_type_code == 4:
        dt = f"{endian}f4"
    else:
        raise ValueError(f"Unsupported param data_type_code={data_type_code}")

    arr = np.asarray(values, dtype=dt)
    payload = arr.tobytes(order="F")
    if scalar:
        dims_part = bytes([0xFF & data_type_code, 0])
    else:
        dims_part = bytes([0xFF & data_type_code, arr.ndim]) + bytes(arr.shape)
    body = dims_part + payload + bytes([0])  # desc_len = 0
    next_offset = 0 if is_last else (2 + len(body))
    return (
        struct.pack("bb", len(name_b), group_id)
        + name_b
        + struct.pack(f"{endian}h", next_offset)
        + body
    )


def _pack_group(group_id: int, name: str, *, endian: str = "<", is_last: bool = False) -> bytes:
    name_b = name.encode("latin-1")
    body = bytes([0])  # desc_len = 0
    next_offset = 0 if is_last else (2 + len(body))
    return (
        struct.pack("bb", len(name_b), -abs(group_id))
        + name_b
        + struct.pack(f"{endian}h", next_offset)
        + body
    )


def write_synthetic_c3d(
    filepath: PathLike,
    markers: Optional[np.ndarray],
    analog: Optional[np.ndarray],
    *,
    frame_rate: float = 100.0,
    analog_per_frame: int = 10,
    scale: float = -0.1,
    start_frame: int = 1,
    camera_info: Optional[np.ndarray] = None,
    residual_error: Optional[np.ndarray] = None,
    endian: str = "<",
    point_labels: Optional[Sequence[str]] = None,
    analog_labels: Optional[Sequence[str]] = None,
    analog_scale: Optional[Sequence[float]] = None,
    analog_offset: Optional[Sequence[int]] = None,
    analog_gen_scale: float = 1.0,
) -> None:
    """Write a standard spec-compliant binary `.c3d` file from synthetic arrays."""
    if endian not in ("<", ">"):
        raise ValueError("endian must be '<' (Intel) or '>' (MIPS big-endian)")

    if markers is not None and markers.size > 0:
        markers = np.asarray(markers, dtype=np.float64)
        if markers.ndim != 3 or markers.shape[2] != 3:
            raise ValueError("markers must have shape (n_frames, n_markers, 3)")
        n_frames, n_markers, _ = markers.shape
    else:
        n_markers = 0
        if analog is not None and analog.size > 0:
            n_frames = analog.shape[0] // analog_per_frame
        else:
            raise ValueError("Both markers and analog are empty.")

    if analog is not None and analog.size > 0:
        analog = np.asarray(analog, dtype=np.float64)
        if analog.ndim != 2:
            raise ValueError("analog must be 2D (n_frames * analog_per_frame, n_channels)")
        if analog.shape[0] != n_frames * analog_per_frame:
            raise ValueError("analog row count must equal n_frames * analog_per_frame")
        n_analog_channels = analog.shape[1]
        apf = analog_per_frame
    else:
        n_analog_channels = 0
        apf = 0

    # Build Parameter Block bytes first so we know exact data_start_block
    chunks: list[bytes] = []
    # Group 1: POINT, Group 2: ANALOG
    chunks.append(_pack_group(1, "POINT", endian=endian))
    chunks.append(_pack_numeric_array_param(1, "RATE", np.array([frame_rate]), 4, endian=endian, scalar=True))
    if point_labels:
        chunks.append(_pack_string_array_param(1, "LABELS", point_labels, endian=endian))

    chunks.append(_pack_group(2, "ANALOG", endian=endian))
    chunks.append(_pack_numeric_array_param(2, "GEN_SCALE", np.array([analog_gen_scale]), 4, endian=endian, scalar=True))
    if analog_labels:
        chunks.append(_pack_string_array_param(2, "LABELS", analog_labels, endian=endian))
    if analog_scale is not None:
        chunks.append(
            _pack_numeric_array_param(2, "SCALE", np.asarray(analog_scale, dtype=np.float32), 4, endian=endian)
        )
    if analog_offset is not None:
        has_more = False
        chunks.append(
            _pack_numeric_array_param(
                2, "OFFSET", np.asarray(analog_offset, dtype=np.int16), 2, endian=endian, is_last=not has_more
            )
        )
    else:
        # Mark the last chunk as terminated
        if chunks:
            pass

    param_stream = b"".join(chunks) + b"\x00\x00"
    n_param_blocks = max(1, (4 + len(param_stream) + 511) // 512)
    param_padded = bytearray(512 * n_param_blocks)
    proc_byte = 86 if endian == ">" else 84
    param_padded[0] = 1
    param_padded[1] = 80
    param_padded[2] = n_param_blocks
    param_padded[3] = proc_byte
    param_padded[4 : 4 + len(param_stream)] = param_stream

    first_param_block = 2
    data_start_block = first_param_block + n_param_blocks
    end_frame = start_frame + n_frames - 1
    n_analog_samples_per_frame = n_analog_channels * apf

    header_buf = bytearray(512)
    header_buf[0] = first_param_block
    header_buf[1] = 80
    struct.pack_into(
        f"{endian}5Hf2Hf",
        header_buf,
        2,
        n_markers,
        n_analog_samples_per_frame,
        start_frame,
        end_frame,
        10,
        float(scale),
        data_start_block,
        apf,
        float(frame_rate),
    )

    # Vectorized frame payload construction
    is_float = scale < 0
    scale_abs = abs(scale)
    fields: list[tuple] = []
    if n_markers > 0:
        fields.append(("markers_raw", f"{endian}f4" if is_float else f"{endian}i2", (n_markers, 4)))
    if n_analog_channels > 0:
        fields.append(("analog_raw", f"{endian}f4" if is_float else f"{endian}i2", (apf, n_analog_channels)))
    frame_dtype = np.dtype(fields, align=False)
    frame_buf = np.empty(n_frames, dtype=frame_dtype)

    if n_markers > 0:
        assert markers is not None
        cam = (
            np.full((n_frames, n_markers), 15, dtype=np.uint8)
            if camera_info is None
            else np.asarray(camera_info, dtype=np.uint8)
        )
        res = (
            np.full((n_frames, n_markers), scale_abs * 2.0, dtype=np.float64)
            if residual_error is None
            else np.asarray(residual_error, dtype=np.float64)
        )
        nan_mask = np.any(np.isnan(markers), axis=-1)
        coords_clean = np.where(nan_mask[..., None], 0.0, markers)

        if is_float:
            frame_buf["markers_raw"][:, :, :3] = coords_clean.astype(f"{endian}f4")
            packed = cam.astype(np.float64) * 256.0 + np.round(res / scale_abs)
            packed = np.where(nan_mask, -1.0, packed)
            frame_buf["markers_raw"][:, :, 3] = packed.astype(f"{endian}f4")
        else:
            frame_buf["markers_raw"][:, :, :3] = np.round(coords_clean / scale).astype(f"{endian}i2")
            res_byte = np.round(res / scale_abs).astype(np.int8)
            res_byte = np.where(nan_mask, np.int8(-1), res_byte)
            w4_u16 = (cam.astype(np.uint16) << 8) | res_byte.view(np.uint8).astype(np.uint16)
            frame_buf["markers_raw"][:, :, 3] = w4_u16.astype(f"{endian}u2").view(f"{endian}i2")

    if n_analog_channels > 0:
        assert analog is not None
        a_reshaped = analog.reshape(n_frames, apf, n_analog_channels)
        if is_float:
            frame_buf["analog_raw"] = a_reshaped.astype(f"{endian}f4")
        else:
            frame_buf["analog_raw"] = np.round(a_reshaped).astype(f"{endian}i2")

    out_path = Path(filepath)
    with out_path.open("wb") as fh:
        fh.write(header_buf)
        fh.write(param_padded)
        frame_buf.tofile(fh)
