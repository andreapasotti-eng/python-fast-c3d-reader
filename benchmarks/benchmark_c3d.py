"""Throughput & speedup benchmark for fast_c3d across multiple synthetic `.c3d` sizes."""

from __future__ import annotations

import os
import statistics
import struct
import tempfile
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from fast_c3d import read_c3d, read_c3d_header, write_synthetic_c3d


def naive_python_c3d_read(filepath: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Reference unvectorized pure-Python struct.unpack per-marker/sample loop."""
    hdr = read_c3d_header(filepath)
    e = hdr.endian
    is_float = hdr.scale < 0
    fmt_m = f"{e}4f" if is_float else f"{e}4h"
    fmt_a = f"{e}f" if is_float else f"{e}h"
    step_m = 16 if is_float else 8
    step_a = 4 if is_float else 2

    markers = np.empty((hdr.n_frames, hdr.n_markers, 3), dtype=np.float32) if hdr.n_markers else None
    analog = (
        np.empty((hdr.n_frames * hdr.analog_per_frame, hdr.n_analog_channels), dtype=np.float32)
        if hdr.n_analog_channels
        else None
    )

    with filepath.open("rb") as fh:
        fh.seek((hdr.data_start_block - 1) * 512)
        raw = fh.read()

    off = 0
    m_unpack = struct.Struct(fmt_m).unpack_from
    a_unpack = struct.Struct(fmt_a).unpack_from

    for i in range(hdr.n_frames):
        if markers is not None:
            for j in range(hdr.n_markers):
                x, y, z, _ = m_unpack(raw, off)
                off += step_m
                markers[i, j, 0] = x
                markers[i, j, 1] = y
                markers[i, j, 2] = z
        if analog is not None:
            base = i * hdr.analog_per_frame
            for s in range(hdr.analog_per_frame):
                for ch in range(hdr.n_analog_channels):
                    (val,) = a_unpack(raw, off)
                    off += step_a
                    analog[base + s, ch] = val

    return markers, analog


def run_benchmark(n_repeats: int = 5) -> None:
    rng = np.random.default_rng(7)
    cases = [
        ("Small_Float", dict(frames=1500, markers=20, analog=8, apf=10, scale=-0.1)),
        ("Medium_Float", dict(frames=4500, markers=40, analog=16, apf=10, scale=-0.1)),
        ("Medium_Int16", dict(frames=4500, markers=40, analog=16, apf=10, scale=0.1)),
        ("Large_Float", dict(frames=10000, markers=50, analog=16, apf=10, scale=-0.1)),
        ("HD_EMG_AnalogOnly", dict(frames=1380, markers=0, analog=128, apf=200, scale=-1.0)),
    ]

    methods: List[Tuple[str, Callable[[Path], object]]] = [
        ("naive_python_loop", naive_python_c3d_read),
        ("fast_c3d_raw", lambda p: read_c3d(p, parse_parameters=False, mmap=False)),
        ("fast_c3d_mmap", lambda p: read_c3d(p, parse_parameters=False, mmap=True)),
        ("fast_c3d_full_params", lambda p: read_c3d(p, parse_parameters=True, mmap=False)),
    ]

    print(f"Running Python fast_c3d Benchmark ({n_repeats} timed repeats, warm-up enabled)...\n")
    print("| Dataset | Size (MB) | Reader | Median Time (ms) | Throughput (MB/s) | Speedup vs Naive |")
    print("|---|---:|---|---:|---:|---:|")

    with tempfile.TemporaryDirectory() as tmpdir:
        for name, cfg in cases:
            mk = (
                rng.normal(0.0, 400.0, size=(cfg["frames"], cfg["markers"], 3))
                if cfg["markers"] > 0
                else None
            )
            an = rng.normal(0.0, 100.0, size=(cfg["frames"] * cfg["apf"], cfg["analog"]))
            if cfg["scale"] > 0:
                if mk is not None:
                    mk = np.round(mk)
                an = np.round(an)

            p_labels = [f"M{i:02d}" for i in range(cfg["markers"])] if cfg["markers"] > 0 else None
            a_labels = [f"CH{i:03d}" for i in range(cfg["analog"])]

            fpath = Path(tmpdir) / f"{name}.c3d"
            write_synthetic_c3d(
                fpath,
                mk,
                an,
                frame_rate=100.0,
                analog_per_frame=cfg["apf"],
                scale=cfg["scale"],
                point_labels=p_labels,
                analog_labels=a_labels,
            )
            size_mb = os.path.getsize(fpath) / (1024**2)

            naive_ms: Optional[float] = None
            for m_name, fn in methods:
                if m_name == "naive_python_loop" and size_mb > 20.0:
                    continue

                fn(fpath)  # warm-up
                repeats = 1 if (m_name == "naive_python_loop" and size_mb > 5.0) else n_repeats
                runs = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    fn(fpath)
                    runs.append(time.perf_counter() - t0)
                med_s = statistics.median(runs)
                med_ms = med_s * 1000.0
                mb_s = size_mb / med_s

                if m_name == "naive_python_loop":
                    naive_ms = med_ms
                    speedup = "1.0x"
                elif naive_ms is not None:
                    speedup = f"{naive_ms / med_ms:.0f}x"
                else:
                    speedup = "-"

                print(f"| {name} | {size_mb:.2f} | `{m_name}` | {med_ms:.2f} | {mb_s:.1f} | {speedup} |")


if __name__ == "__main__":
    run_benchmark()
