"""Comprehensive test suite for pure-Python & NumPy C3D reader."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fast_c3d import read_c3d, read_c3d_header, read_c3d_parameters, write_synthetic_c3d


def _make_sample_arrays(n_frames: int = 200, n_markers: int = 12, n_analog: int = 8, apf: int = 10):
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 2.0, n_frames)[:, None]
    idx_m = np.arange(n_markers)[None, :]
    markers = np.empty((n_frames, n_markers, 3), dtype=np.float64)
    markers[:, :, 0] = 100.0 * np.sin(2.0 * np.pi * 0.8 * t + idx_m * 0.3)
    markers[:, :, 1] = 50.0 * np.cos(2.0 * np.pi * 0.5 * t + idx_m * 0.2)
    markers[:, :, 2] = 800.0 + 40.0 * np.sin(2.0 * np.pi * 1.2 * t + idx_m * 0.1)

    t_a = np.linspace(0.0, 2.0, n_frames * apf)[:, None]
    ch = np.arange(n_analog)[None, :]
    analog = 150.0 * np.sin(2.0 * np.pi * (2.0 + ch) * t_a) + 0.5 * rng.standard_normal((n_frames * apf, n_analog))
    cam_info = np.full((n_frames, n_markers), 21, dtype=np.uint8)
    residuals = np.full((n_frames, n_markers), 0.4, dtype=np.float64)
    return markers, analog, cam_info, residuals


@pytest.mark.parametrize("mmap", [False, True])
@pytest.mark.parametrize("endian", ["<", ">"])
def test_float_markers_and_analog(tmp_path: Path, mmap: bool, endian: str):
    markers_gt, analog_gt, cam_gt, res_gt = _make_sample_arrays()
    c3d_path = tmp_path / "float_test.c3d"
    p_labels = [f"MK_{i:02d}" for i in range(12)]
    a_labels = [f"EMG_{i:02d}" for i in range(8)]

    write_synthetic_c3d(
        c3d_path,
        markers_gt,
        analog_gt,
        frame_rate=100.0,
        analog_per_frame=10,
        scale=-0.2,
        camera_info=cam_gt,
        residual_error=res_gt,
        endian=endian,
        point_labels=p_labels,
        analog_labels=a_labels,
    )

    out = read_c3d(c3d_path, mmap=mmap)
    assert out.n_markers == 12
    assert out.n_analog_channels == 8
    assert np.isclose(out.frame_rate, 100.0)
    assert np.isclose(out.analog_frame_rate, 1000.0)
    assert out.point_labels == p_labels
    assert out.analog_labels == a_labels
    assert np.max(np.abs(out.markers - markers_gt.astype(np.float32))) < 1e-4
    assert np.max(np.abs(out.analog - analog_gt.astype(np.float32))) < 1e-4
    assert np.array_equal(out.camera_info, cam_gt)
    assert np.max(np.abs(out.residual_error - res_gt.astype(np.float32))) < 1e-3


@pytest.mark.parametrize("endian", ["<", ">"])
def test_int16_occluded_and_zero_crossing(tmp_path: Path, endian: str):
    markers_gt, analog_gt, cam_gt, _ = _make_sample_arrays(apf=5)
    markers_int = markers_gt.copy()
    markers_int[:, 0, 0] = 0.0  # Zero on X axis only must remain valid
    markers_int[50:60, 2, :] = np.nan  # Occluded marker must decode as NaN
    analog_int = np.round(analog_gt[: 200 * 5, :])

    c3d_path = tmp_path / "int16_test.c3d"
    write_synthetic_c3d(
        c3d_path,
        markers_int,
        analog_int,
        frame_rate=120.0,
        analog_per_frame=5,
        scale=0.1,
        camera_info=cam_gt,
        residual_error=np.full((200, 12), 0.3),
        endian=endian,
    )

    out = read_c3d(c3d_path, parse_parameters=False)
    assert np.all(np.isnan(out.markers[50:60, 2, :]))
    assert np.all(~np.isnan(out.markers[:, 0, 0]))
    valid = ~np.isnan(markers_int)
    assert np.max(np.abs(out.markers[valid] - markers_int[valid])) <= 0.11
    assert np.array_equal(out.analog, analog_int.astype(np.float32))
    assert np.array_equal(out.camera_info[:40], cam_gt[:40])


def test_markers_only(tmp_path: Path):
    markers_gt, _, cam_gt, res_gt = _make_sample_arrays()
    c3d_path = tmp_path / "markers_only.c3d"
    write_synthetic_c3d(c3d_path, markers_gt, None, camera_info=cam_gt, residual_error=res_gt)
    out = read_c3d(c3d_path)
    assert out.analog is None
    assert out.n_analog_channels == 0
    assert np.max(np.abs(out.markers - markers_gt.astype(np.float32))) < 1e-4


def test_analog_only(tmp_path: Path):
    _, analog_gt, _, _ = _make_sample_arrays()
    c3d_path = tmp_path / "analog_only.c3d"
    write_synthetic_c3d(
        c3d_path,
        None,
        analog_gt,
        analog_per_frame=10,
        scale=-1.0,
        analog_labels=[f"CH_{i}" for i in range(8)],
    )
    out = read_c3d(c3d_path)
    assert out.markers is None
    assert out.n_markers == 0
    assert len(out.analog_labels) == 8
    assert np.max(np.abs(out.analog - analog_gt.astype(np.float32))) < 1e-4


def test_analog_scaling_from_parameters(tmp_path: Path):
    raw_analog = np.array([[100, -50], [200, 50], [300, 150], [400, 250]], dtype=np.float64)
    c3d_path = tmp_path / "scaled_analog.c3d"
    scales = [0.5, 0.25]
    offsets = [100, -50]
    gen_scale = 2.0

    write_synthetic_c3d(
        c3d_path,
        None,
        raw_analog,
        analog_per_frame=2,
        scale=1.0,
        analog_labels=["FX1", "FY1"],
        analog_scale=scales,
        analog_offset=offsets,
        analog_gen_scale=gen_scale,
    )

    hdr = read_c3d_header(c3d_path)
    params = read_c3d_parameters(c3d_path, hdr)
    assert params["ANALOG"]["GEN_SCALE"] == pytest.approx(2.0)

    scaled = read_c3d(c3d_path, parse_parameters=True, apply_analog_scale=True)
    expected = (raw_analog - np.array(offsets)) * np.array(scales) * gen_scale
    assert np.allclose(scaled.analog, expected.astype(np.float32))


def test_cross_language_compatibility_with_octave_reader(tmp_path: Path):
    octave = shutil.which("octave-cli")
    if not octave and Path("/opt/homebrew/bin/octave-cli").is_file():
        octave = "/opt/homebrew/bin/octave-cli"
    matlab_src = Path(__file__).resolve().parents[2] / "matlab-fast-c3d-reader" / "src"
    if not octave or not matlab_src.is_dir():
        pytest.skip("octave-cli or sibling matlab-fast-c3d-reader not available")

    markers_gt, analog_gt, cam_gt, res_gt = _make_sample_arrays(n_frames=60, n_markers=8, n_analog=4, apf=5)
    c3d_path = tmp_path / "cross_lang.c3d"
    write_synthetic_c3d(
        c3d_path,
        markers_gt,
        analog_gt[: 60 * 5],
        analog_per_frame=5,
        scale=-0.1,
        camera_info=cam_gt,
        residual_error=res_gt,
    )

    py_out = read_c3d(c3d_path, parse_parameters=False)
    mat_dump = tmp_path / "oct_out.npz"
    csv_m = tmp_path / "oct_m.csv"
    csv_a = tmp_path / "oct_a.csv"

    oct_cmd = (
        f"addpath('{matlab_src}'); "
        f"d = c3d_read_safe_fast('{c3d_path}', false); "
        f"csvwrite('{csv_m}', reshape(d.markers, size(d.markers,1), [])); "
        f"csvwrite('{csv_a}', d.analog);"
    )
    res = subprocess.run([octave, "--quiet", "--eval", oct_cmd], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    oct_m = np.loadtxt(csv_m, delimiter=",").reshape(60, 8, 3, order="F")
    oct_a = np.loadtxt(csv_a, delimiter=",")
    assert np.max(np.abs(py_out.markers - oct_m)) < 1e-4
    assert np.max(np.abs(py_out.analog - oct_a)) < 1e-4
    assert not mat_dump.exists()
