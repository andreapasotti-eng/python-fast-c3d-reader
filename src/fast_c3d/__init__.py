"""Fast pure-Python & NumPy binary reader for C3D motion capture files."""

from .reader import (
    C3DData,
    C3DHeader,
    read_c3d,
    read_c3d_header,
    read_c3d_parameters,
)
from .synthetic import write_synthetic_c3d

__all__ = [
    "C3DHeader",
    "C3DData",
    "read_c3d",
    "read_c3d_header",
    "read_c3d_parameters",
    "write_synthetic_c3d",
]

__version__ = "0.1.0"
