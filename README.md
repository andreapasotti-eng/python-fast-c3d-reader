# Python Fast C3D Reader

High-performance pure-Python & NumPy binary parser for `.c3d` motion capture files (3D marker trajectories, camera masks, residuals, analog channels, and standard `POINT`/`ANALOG` parameter blocks) with **zero native compilation** (no C/C++ build step, no `ezc3d` or `btk` required).

> Looking for MATLAB / GNU Octave? Check out the sister repository: [`matlab-fast-c3d-reader`](https://github.com/andreapasotti-eng/matlab-fast-c3d-reader).

## Features

- Vectorized **NumPy structured dtypes** — zero Python loops over frames or samples
- Supports floating-point (`scale < 0`) and 16-bit integer (`scale >= 0`) `.c3d` formats
- Supports Intel little-endian, SGI/MIPS big-endian, and DEC VAX F-float encodings
- Handles markers + analog, markers-only, and analog-only acquisitions (e.g., high-density EMG)
- Optional `mmap=True` zero-intermediate-buffer reading via `numpy.memmap`
- Lightweight pure-Python parameter parser (`POINT:LABELS`, `ANALOG:LABELS`, `ANALOG:SCALE`, `ANALOG:OFFSET`, `ANALOG:GEN_SCALE`)

## Quick Start

```bash
pip install -e .
```

```python
from fast_c3d import read_c3d

# Full read with labels & metadata
data = read_c3d("trial.c3d")
print(data.markers.shape, data.point_labels)
print(data.analog.shape, data.analog_labels)

# Maximum raw throughput (skip parameter parsing, memory-mapped)
raw = read_c3d("trial.c3d", parse_parameters=False, mmap=True)
```

## Automated Tests & Benchmarks

All tests and benchmarks generate synthetic `.c3d` files in temporary directories and clean up automatically:

```bash
pip install -e ".[dev]"
pytest -v
python benchmarks/benchmark_c3d.py
python examples/demo_c3d_reader.py
```

## Benchmark (Python 3.12 + NumPy, Apple Silicon)

![Python C3D Reader Benchmark](docs/benchmark_c3d_python.png)

Measured via `python benchmarks/benchmark_c3d.py` on synthetic `.c3d` files (warm-up + median of 5 runs) against an unvectorized pure-Python `struct.unpack` per-marker/sample reference loop (`naive_python_loop`):

| Dataset | Size (MB) | Reader | Median Time (ms) | Throughput (MB/s) | Speedup vs Naive |
|---|---:|---|---:|---:|---:|
| Small_Float (1500f, 20m, 8a) | 0.92 | `naive_python_loop` | 21.11 | 43.4 | 1.0x |
| Small_Float (1500f, 20m, 8a) | 0.92 | `fast_c3d_raw` | **0.36** | **2548.2** | **59x** |
| Small_Float (1500f, 20m, 8a) | 0.92 | `fast_c3d_mmap` | 0.37 | 2476.5 | 57x |
| Small_Float (1500f, 20m, 8a) | 0.92 | `fast_c3d_full_params` | 0.42 | 2202.3 | 51x |
| Medium_Float (4500f, 40m, 16a) | 5.49 | `naive_python_loop` | 123.59 | 44.5 | 1.0x |
| Medium_Float (4500f, 40m, 16a) | 5.49 | `fast_c3d_raw` | 2.57 | 2136.9 | 48x |
| Medium_Float (4500f, 40m, 16a) | 5.49 | `fast_c3d_mmap` | **2.17** | **2526.6** | **57x** |
| Medium_Float (4500f, 40m, 16a) | 5.49 | `fast_c3d_full_params` | 2.56 | 2147.1 | 48x |
| Medium_Int16 (4500f, 40m, 16a) | 2.75 | `naive_python_loop` | 132.99 | 20.7 | 1.0x |
| Medium_Int16 (4500f, 40m, 16a) | 2.75 | `fast_c3d_raw` | **3.35** | **821.1** | **40x** |
| Medium_Int16 (4500f, 40m, 16a) | 2.75 | `fast_c3d_mmap` | 3.62 | 758.2 | 37x |
| Medium_Int16 (4500f, 40m, 16a) | 2.75 | `fast_c3d_full_params` | 3.87 | 710.8 | 34x |
| Large_Float (10000f, 50m, 16a) | 13.73 | `naive_python_loop` | 295.34 | 46.5 | 1.0x |
| Large_Float (10000f, 50m, 16a) | 13.73 | `fast_c3d_raw` | 9.67 | 1420.0 | 31x |
| Large_Float (10000f, 50m, 16a) | 13.73 | `fast_c3d_mmap` | **8.99** | **1527.9** | **33x** |
| Large_Float (10000f, 50m, 16a) | 13.73 | `fast_c3d_full_params` | 9.48 | 1449.4 | 31x |
| HD_EMG_AnalogOnly (1380f, 0m, 128a) | 134.77 | `fast_c3d_raw` | 30.10 | 4477.0 | - |
| HD_EMG_AnalogOnly (1380f, 0m, 128a) | 134.77 | `fast_c3d_mmap` | **21.19** | **6361.2** | - |
| HD_EMG_AnalogOnly (1380f, 0m, 128a) | 134.77 | `fast_c3d_full_params` | 27.09 | 4975.5 | - |

## Scope & Limitations

Designed for fast, zero-compile loading of binary C3D data and standard parameter metadata (`POINT` and `ANALOG` groups). Event markers or custom manufacturer parameter groups beyond standard scalars/arrays are preserved raw in `data.parameters` when `parse_parameters=True`.

## License

MIT License — see [LICENSE](LICENSE).
