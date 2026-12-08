"""Self-contained synthetic gait demo for python-fast-c3d-reader."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from fast_c3d import read_c3d, write_synthetic_c3d


def main() -> None:
    rng = np.random.default_rng(7)
    n_frames, n_markers, n_analog, apf, fs = 500, 30, 8, 10, 100.0
    t = np.arange(n_frames)[:, None] / fs
    idx_m = np.arange(n_markers)[None, :]

    markers = np.empty((n_frames, n_markers, 3), dtype=np.float64)
    markers[:, :, 0] = 450.0 * t + 80.0 * np.sin(2.0 * np.pi * t + idx_m * 0.25)
    markers[:, :, 1] = 150.0 * ((idx_m < 15) * 2 - 1) + 25.0 * np.cos(np.pi * t + idx_m * 0.2)
    markers[:, :, 2] = 120.0 + 700.0 * (idx_m >= 20) + 95.0 * np.abs(np.sin(np.pi * t + idx_m * 0.3))

    t_a = np.arange(n_frames * apf)[:, None] / (fs * apf)
    phases = np.arange(n_analog)[None, :] * 0.4
    analog = np.maximum(0.0, 650.0 * np.sin(2.0 * np.pi * t_a + phases)) + 8.0 * rng.standard_normal(
        (n_frames * apf, n_analog)
    )

    p_labels = [f"MKR_{i+1:02d}" for i in range(n_markers)]
    a_labels = [f"EMG_{i+1:02d}" for i in range(n_analog)]

    with tempfile.TemporaryDirectory() as tmpdir:
        c3d_file = Path(tmpdir) / "synthetic_gait.c3d"
        write_synthetic_c3d(
            c3d_file,
            markers,
            analog,
            frame_rate=fs,
            analog_per_frame=apf,
            scale=-0.1,
            point_labels=p_labels,
            analog_labels=a_labels,
        )

        t0 = time.perf_counter()
        data = read_c3d(c3d_file, parse_parameters=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        max_err = float(np.max(np.abs(data.markers - markers.astype(np.float32))))
        assert max_err < 1e-4
        print(f"Loaded synthetic C3D in {dt_ms:.2f} ms")
        print(f"  Markers shape : {data.markers.shape} @ {data.frame_rate:.1f} Hz ({data.point_labels[:4]}...)")
        print(f"  Analog shape  : {data.analog.shape} @ {data.analog_frame_rate:.1f} Hz ({data.analog_labels})")
        print(f"  Max readback error vs ground truth: {max_err:.2e}")


if __name__ == "__main__":
    main()
