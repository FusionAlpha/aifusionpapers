"""NumPy interface to the native OpenMP velocity integrals."""

import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._plasma import coefficients


@lru_cache(maxsize=1)
def _load_kernels():
    library = Path(__file__).with_name("_openmp_native.so")
    if not library.is_file():
        raise RuntimeError("OpenMP library missing. Run python -m mgk0d.build_cpu")
    handle = ctypes.CDLL(str(library))
    kernels = {}
    flr_kernels = {}
    for real, complex_type, suffix in (
        (np.float32, np.complex64, "f32"),
        (np.float64, np.complex128, "f64"),
    ):
        kernel = getattr(handle, f"mgk0d_moments_{suffix}")
        r = np.ctypeslib.ndpointer(real, flags="C_CONTIGUOUS")
        z = np.ctypeslib.ndpointer(complex_type, flags="C_CONTIGUOUS")
        d = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        kernel.argtypes = [ctypes.c_int] * 5 + [z, z, r, r, r, d, ctypes.c_double, z]
        kernel.restype = ctypes.c_int
        kernels[np.dtype(complex_type)] = kernel
        flr = getattr(handle, f"mgk0d_flr_{suffix}")
        flr.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_double, r, r, r]
        flr.restype = None
        flr_kernels[np.dtype(real)] = flr
    return kernels, flr_kernels


class OpenMPMoments:
    def __init__(self, threads):
        self.threads = threads
        self.actual_threads = 0
        self.kernels, self.flr_kernels = _load_kernels()
        self.length, self.coefficients = coefficients()

    def __call__(self, pole, weight, velocity, nodes, hermite, terms):
        if nodes.size != 48:
            raise ValueError("OpenMP velocity quadrature expects 48 Hermite nodes")
        nt, npitch, ne = pole.shape
        degree = hermite.shape[1] - 1
        out = np.zeros((terms, nt, degree + 1), dtype=pole.dtype)
        self.actual_threads = self.kernels[pole.dtype](
            nt,
            npitch * ne,
            degree,
            terms,
            self.threads,
            np.ascontiguousarray(pole),
            np.ascontiguousarray(weight),
            velocity,
            nodes,
            hermite,
            self.coefficients,
            self.length,
            out,
        )
        return out

    def flr_weight(self, argument, prefactor, ratio):
        out = np.empty_like(argument)
        self.flr_kernels[argument.dtype](
            argument.size, self.threads, ratio, argument, prefactor, out
        )
        return out
