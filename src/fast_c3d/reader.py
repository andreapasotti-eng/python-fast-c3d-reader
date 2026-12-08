"""Vectorized pure-Python & NumPy binary C3D reader."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

PathLike = Union[str, os.PathLike[str]]


@dataclass(frozen=True)
class C3DHeader:
    """Parsed 512-byte C3D binary header and endianness metadata."""

    first_parameter_block: int
    processor_type: int  # 1 = Intel (<), 2 = DEC VAX (< + VAX floats), 3 = SGI/MIPS (>)
    endian: str  # '<' or '>'
    n_markers: int
    n_analog_samples_per_frame: int
    start_frame: int
    end_frame: int
    n_frames: int
    max_interpolation_gap: int
    scale: float
    data_start_block: int
    analog_per_frame: int
    frame_rate: float
    analog_frame_rate: float
    n_analog_channels: int


@dataclass
class C3DData:
    """Container returned by :func:`read_c3d`."""

    header: C3DHeader
    markers: Optional[np.ndarray]  # (n_frames, n_markers, 3) float32 or None
    camera_info: Optional[np.ndarray]  # (n_frames, n_markers) uint8 or None
    residual_error: Optional[np.ndarray]  # (n_frames, n_markers) float32 or None
    analog: Optional[np.ndarray]  # (n_frames * analog_per_frame, n_analog_channels) float32 or None
    parameters: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    point_labels: List[str] = field(default_factory=list)
    analog_labels: List[str] = field(default_factory=list)

    @property
    def frame_rate(self) -> float:
        return self.header.frame_rate

    @property
    def analog_frame_rate(self) -> float:
        return self.header.analog_frame_rate

    @property
    def n_markers(self) -> int:
        return self.header.n_markers

    @property
    def n_analog_channels(self) -> int:
        return self.header.n_analog_channels


def _vax_f32_to_ieee(raw_words: np.ndarray) -> np.ndarray:
    """Convert raw uint32 DEC VAX F-floating words to IEEE-754 float32."""
    u = raw_words.astype(np.uint32, copy=False)
    swapped = ((u & 0xFFFF) << 16) | ((u >> 16) & 0xFFFF)
    exp = (swapped >> 23) & 0xFF
    sign_or_zero = (swapped == 0) | ((exp == 0) & ((swapped & 0x80000000) == 0))
    # IEEE float32 uses exponent bias 127 vs VAX F-float bias 129
    adjusted = np.where(exp > 2, swapped - np.uint32(2 << 23), np.uint32(0))
    out = adjusted.view(np.float32).copy()
    out[sign_or_zero] = 0.0
    return out


def _read_float32_scalar(buf: bytes, offset: int, endian: str, processor_type: int) -> float:
    if processor_type == 2:
        (raw_u32,) = struct.unpack_from("<I", buf, offset)
        return float(_vax_f32_to_ieee(np.array([raw_u32], dtype=np.uint32))[0])
    (val,) = struct.unpack_from(f"{endian}f", buf, offset)
    return float(val)


def read_c3d_header(filepath: PathLike) -> C3DHeader:
    """Parse the 512-byte header and processor type from a `.c3d` file."""
    path = Path(filepath)
    with path.open("rb") as fh:
        header_buf = fh.read(512)
        if len(header_buf) < 512:
            raise ValueError(f"Truncated C3D header (< 512 bytes): {path}")

        first_param_block = header_buf[0]
        magic_key = header_buf[1]
        if magic_key != 80 or first_param_block < 1:
            raise ValueError(f"Invalid C3D file format (magic={magic_key}, param_block={first_param_block})")

        # Processor type resides at byte index 3 of the first parameter record
        fh.seek(512 * (first_param_block - 1) + 3)
        proc_raw = fh.read(1)
        if not proc_raw:
            raise ValueError("Missing C3D parameter block processor byte.")
        processor_type = proc_raw[0] - 83
        if processor_type not in (1, 2, 3):
            processor_type = 1  # Default cleanly to Intel little-endian if non-standard

    endian = ">" if processor_type == 3 else "<"
    n_markers, n_analog_samples, start_frame, end_frame, max_gap = struct.unpack_from(
        f"{endian}5H", header_buf, 2
    )
    scale = _read_float32_scalar(header_buf, 12, endian, processor_type)
    data_start_block, analog_per_frame = struct.unpack_from(f"{endian}2H", header_buf, 16)
    frame_rate = _read_float32_scalar(header_buf, 20, endian, processor_type)

    if end_frame < start_frame:
        raise ValueError(f"Invalid C3D frame range: {start_frame}..{end_frame}")
    n_frames = end_frame - start_frame + 1

    if analog_per_frame > 0:
        if n_analog_samples % analog_per_frame != 0:
            raise ValueError(
                f"Inconsistent analog header: samples={n_analog_samples}, per_frame={analog_per_frame}"
            )
        n_analog_channels = n_analog_samples // analog_per_frame
    else:
        n_analog_channels = 0

    return C3DHeader(
        first_parameter_block=first_param_block,
        processor_type=processor_type,
        endian=endian,
        n_markers=n_markers,
        n_analog_samples_per_frame=n_analog_samples,
        start_frame=start_frame,
        end_frame=end_frame,
        n_frames=n_frames,
        max_interpolation_gap=max_gap,
        scale=scale,
        data_start_block=data_start_block,
        analog_per_frame=analog_per_frame,
        frame_rate=frame_rate,
        analog_frame_rate=frame_rate * analog_per_frame,
        n_analog_channels=n_analog_channels,
    )


def _decode_char_param(raw_bytes: bytes, dims: List[int]) -> Any:
    if not dims:
        return raw_bytes.decode("latin-1", errors="replace").rstrip("\x00 ").strip()
    if len(dims) == 1:
        return raw_bytes[: dims[0]].decode("latin-1", errors="replace").rstrip("\x00 ").strip()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(dims, order="F")
    flat_tail = arr.reshape((dims[0], -1), order="F")
    return [
        bytes(flat_tail[:, col]).decode("latin-1", errors="replace").rstrip("\x00 ").strip()
        for col in range(flat_tail.shape[1])
    ]


def read_c3d_parameters(filepath: PathLike, header: Optional[C3DHeader] = None) -> Dict[str, Dict[str, Any]]:
    """Parse C3D groups & parameters (e.g., `POINT:LABELS`, `ANALOG:LABELS`, `ANALOG:SCALE`)."""
    if header is None:
        header = read_c3d_header(filepath)

    path = Path(filepath)
    param_offset = 512 * (header.first_parameter_block - 1)
    max_readable = max(512, 512 * max(1, header.data_start_block - header.first_parameter_block))

    with path.open("rb") as fh:
        fh.seek(param_offset)
        buf = fh.read(max_readable)

    if len(buf) < 4:
        return {}

    n_param_blocks = buf[2]
    if n_param_blocks > 0:
        target_len = 512 * n_param_blocks
        if target_len > len(buf):
            with path.open("rb") as fh:
                fh.seek(param_offset)
                buf = fh.read(target_len)

    e = header.endian
    groups_by_id: Dict[int, str] = {}
    params: Dict[str, Dict[str, Any]] = {}

    pos = 4
    total_len = len(buf)
    while pos + 2 <= total_len:
        name_len_raw = struct.unpack_from("b", buf, pos)[0]
        item_id = struct.unpack_from("b", buf, pos + 1)[0]
        if name_len_raw == 0 or item_id == 0:
            break

        name_len = abs(name_len_raw)
        pos += 2
        if pos + name_len + 2 > total_len:
            break

        name = buf[pos : pos + name_len].decode("latin-1", errors="replace").strip()
        pos += name_len

        next_offset_pos = pos
        (next_offset,) = struct.unpack_from(f"{e}h", buf, next_offset_pos)
        cur = pos + 2

        if item_id < 0:
            gid = abs(item_id)
            groups_by_id[gid] = name
            params.setdefault(name, {})
        else:
            gid = item_id
            group_name = groups_by_id.get(gid, f"GROUP_{gid}")
            params.setdefault(group_name, {})

            if cur + 2 <= total_len:
                (data_type,) = struct.unpack_from("b", buf, cur)
                n_dims = buf[cur + 1]
                cur += 2
                if cur + n_dims <= total_len:
                    dims = list(buf[cur : cur + n_dims])
                    cur += n_dims
                    n_elems = 1
                    for d in dims:
                        n_elems *= d
                    elem_size = abs(data_type)
                    byte_count = elem_size * n_elems

                    if elem_size > 0 and cur + byte_count <= total_len:
                        raw_payload = buf[cur : cur + byte_count]
                        value: Any
                        if data_type == -1:
                            value = _decode_char_param(raw_payload, dims)
                        elif data_type == 1:
                            arr = np.frombuffer(raw_payload, dtype=np.int8)
                            value = int(arr[0]) if not dims else arr.reshape(dims, order="F").tolist()
                        elif data_type == 2:
                            arr = np.frombuffer(raw_payload, dtype=f"{e}i2")
                            value = int(arr[0]) if not dims else arr.reshape(dims, order="F").tolist()
                        elif data_type == 4:
                            if header.processor_type == 2:
                                arr = _vax_f32_to_ieee(np.frombuffer(raw_payload, dtype="<u4"))
                            else:
                                arr = np.frombuffer(raw_payload, dtype=f"{e}f4")
                            value = float(arr[0]) if not dims else arr.reshape(dims, order="F").tolist()
                        else:
                            value = raw_payload
                        params[group_name][name] = value

        if next_offset <= 0:
            break
        nxt = next_offset_pos + next_offset
        if nxt <= pos or nxt >= total_len:
            break
        pos = nxt

    return params


def read_c3d(
    filepath: PathLike,
    *,
    parse_parameters: bool = True,
    apply_analog_scale: bool = False,
    mmap: bool = False,
) -> C3DData:
    """Read binary marker & analog channels from a C3D file using vectorized NumPy.

    Parameters
    ----------
    filepath : str or os.PathLike
        Path to the `.c3d` file.
    parse_parameters : bool, default True
        Whether to parse the C3D parameter block (`POINT:LABELS`, `ANALOG:LABELS`, etc.).
        Set to False for maximum raw-throughput batch reads.
    apply_analog_scale : bool, default False
        If True and `parse_parameters=True`, calibrate raw analog channels using
        `(raw - ANALOG:OFFSET) * ANALOG:SCALE * ANALOG:GEN_SCALE`.
    mmap : bool, default False
        Use `numpy.memmap` to map the binary data section directly without staging
        a raw structured intermediate buffer via `fread`.
    """
    path = Path(filepath)
    header = read_c3d_header(path)

    if header.n_markers == 0 and header.n_analog_channels == 0:
        raise ValueError("C3D file contains neither markers nor analog channels.")

    params: Dict[str, Dict[str, Any]] = {}
    point_labels: List[str] = []
    analog_labels: List[str] = []
    if parse_parameters:
        params = read_c3d_parameters(path, header=header)
        raw_pl = params.get("POINT", {}).get("LABELS", [])
        if isinstance(raw_pl, list):
            point_labels = [str(s) for s in raw_pl]
        elif isinstance(raw_pl, str) and raw_pl:
            point_labels = [raw_pl]

        raw_al = params.get("ANALOG", {}).get("LABELS", [])
        if isinstance(raw_al, list):
            analog_labels = [str(s) for s in raw_al]
        elif isinstance(raw_al, str) and raw_al:
            analog_labels = [raw_al]

    e = header.endian
    is_float = header.scale < 0
    is_vax = header.processor_type == 2

    fields: List[tuple] = []
    if header.n_markers > 0:
        if is_float:
            m_dtype = "<u4" if is_vax else f"{e}f4"
            fields.append(("markers_raw", m_dtype, (header.n_markers, 4)))
        else:
            fields.append(("markers_raw", f"{e}i2", (header.n_markers, 4)))

    if header.n_analog_channels > 0:
        if is_float:
            a_dtype = "<u4" if is_vax else f"{e}f4"
            fields.append(("analog_raw", a_dtype, (header.analog_per_frame, header.n_analog_channels)))
        else:
            fields.append(("analog_raw", f"{e}i2", (header.analog_per_frame, header.n_analog_channels)))

    frame_dtype = np.dtype(fields, align=False)
    data_offset = (header.data_start_block - 1) * 512

    file_size = path.stat().st_size
    expected_bytes = data_offset + header.n_frames * frame_dtype.itemsize
    if file_size < expected_bytes:
        raise ValueError(
            f"Truncated C3D data section: expected {expected_bytes} bytes, found {file_size}."
        )

    if mmap:
        mm = np.memmap(path, dtype=frame_dtype, mode="r", offset=data_offset, shape=(header.n_frames,))
        raw_frames = mm
    else:
        with path.open("rb") as fh:
            fh.seek(data_offset)
            raw_frames = np.fromfile(fh, dtype=frame_dtype, count=header.n_frames)

    markers: Optional[np.ndarray] = None
    camera_info: Optional[np.ndarray] = None
    residual_error: Optional[np.ndarray] = None
    analog: Optional[np.ndarray] = None

    try:
        if header.n_markers > 0:
            m_raw = raw_frames["markers_raw"]
            if is_float:
                if is_vax:
                    m_f32 = _vax_f32_to_ieee(m_raw)
                else:
                    m_f32 = m_raw
                markers = np.array(m_f32[:, :, :3], dtype=np.float32, copy=True)
                w4 = m_f32[:, :, 3].astype(np.float64, copy=False)
                invalid = w4 < 0.0
                markers[invalid] = np.nan
                camera_info = np.clip(np.trunc(w4 / 256.0), 0.0, 255.0).astype(np.uint8)
                residual_error = ((w4 - camera_info.astype(np.float64) * 256.0) * abs(header.scale)).astype(
                    np.float32
                )
                residual_error[invalid] = np.nan
            else:
                xyz = m_raw[:, :, :3]
                markers = (xyz.astype(np.float32) * np.float32(header.scale)).copy()
                w4_u16 = m_raw[:, :, 3].view(f"{e}u2")
                camera_info = ((w4_u16 >> 8) & 0xFF).astype(np.uint8)
                res_byte = (w4_u16 & 0xFF).astype(np.uint8).view(np.int8)
                invalid = (res_byte < 0) | np.all(xyz == 0, axis=-1)
                markers[invalid] = np.nan
                residual_error = res_byte.astype(np.float32) * np.float32(abs(header.scale))
                residual_error[res_byte < 0] = np.nan

        if header.n_analog_channels > 0:
            a_raw = raw_frames["analog_raw"]
            if is_float and is_vax:
                a_raw = _vax_f32_to_ieee(a_raw)
            analog = np.array(
                a_raw.reshape(header.n_frames * header.analog_per_frame, header.n_analog_channels),
                dtype=np.float32,
                copy=True,
            )

            if apply_analog_scale and params:
                a_grp = params.get("ANALOG", {})
                gen_scale = float(a_grp.get("GEN_SCALE", 1.0))
                scales_raw = a_grp.get("SCALE")
                offsets_raw = a_grp.get("OFFSET")
                if scales_raw is not None:
                    scales = np.asarray(scales_raw, dtype=np.float32)[: header.n_analog_channels]
                    if offsets_raw is not None:
                        offsets = np.asarray(offsets_raw, dtype=np.float32)[: header.n_analog_channels]
                        analog = (analog - offsets) * scales * np.float32(gen_scale)
                    else:
                        analog = analog * scales * np.float32(gen_scale)
    finally:
        if mmap:
            del raw_frames
            del mm

    return C3DData(
        header=header,
        markers=markers,
        camera_info=camera_info,
        residual_error=residual_error,
        analog=analog,
        parameters=params,
        point_labels=point_labels,
        analog_labels=analog_labels,
    )
