"""CUDA plasma response used by the Wigner dispersion."""

import re

import cupy as cp
import numpy as np

from ._plasma import coefficients


def plasma_kernel():
    _, coefficients_host = coefficients()
    poly = cp.asarray(coefficients_host)
    kernel = cp.ElementwiseKernel(
        "complex128 p, raw float64 coef, float64 length",
        "complex128 out",
        """
        double sign=p.imag()>0 ? 1. : -1.;
        complex<double> iz(-sign*p.imag(), sign*p.real());
        complex<double> den=length-iz, ratio=(length+iz)/den, poly=0.;
        for(int j=0;j<40;j++) poly=poly*ratio+coef[j];
        out=complex<double>(0.,sign*1.772453850905516)*(2.*poly/(den*den)+0.5641895835477563/den);
        """,
        "tem_plasma",
    )

    return poly, kernel


# Each block integrates one (theta, Hermite node) over pitch and energy.
# Three current moments reuse the same complex denominator.
_far_kernel = cp.RawKernel(
    r"""
#include <cupy/complex.cuh>

extern "C" __global__ void far_moments(
    const complex<double>* pole, const complex<double>* weight,
    const double* velocity, const double* nodes, complex<double>* result,
    int velocity_count, int node_count, int terms
) {
    const int row = blockIdx.x;
    const int node = row % node_count;
    const int theta = row / node_count;
    const int lane = threadIdx.x;
    __shared__ double partial[6][128];
    complex<double> m0(0, 0), m1(0, 0), m2(0, 0);
    for (int v = lane; v < velocity_count; v += blockDim.x) {
        const int index = theta * velocity_count + v;
        const auto p = pole[index];
        if (p.real()*p.real() + p.imag()*p.imag() >= 16.) {
            const auto w = weight[index];
            const double x = nodes[node] - p.real(), y = -p.imag();
            const double norm = x*x + y*y;
            const auto a = norm > 1e-30 && norm < 1e30
                ? (1./norm)*complex<double>(w.real()*x+w.imag()*y, w.imag()*x-w.real()*y)
                : w / complex<double>(x,y);
            m0 += a;
            if (terms == 3) {
                const auto b = -velocity[index] * a;
                m1 += b;
                m2 -= velocity[index] * b;
            }
        }
    }
    partial[0][lane] = m0.real();
    partial[1][lane] = m0.imag();
    partial[2][lane] = m1.real();
    partial[3][lane] = m1.imag();
    partial[4][lane] = m2.real();
    partial[5][lane] = m2.imag();
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (lane < stride) {
            for (int j = 0; j < 2*terms; ++j) {
                partial[j][lane] += partial[j][lane+stride];
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        for (int j = 0; j < terms; ++j) {
            result[j*gridDim.x + row] = complex<double>(partial[2*j][0], partial[2*j+1][0]);
        }
    }
}
""",
    "far_moments",
)


def far_moments(pole, weight, velocity, nodes, hermite, terms):
    theta_count, pitch_count, energy_count = pole.shape
    result = cp.empty((terms, theta_count, nodes.size), dtype=pole.dtype)
    kernel = _far_single if pole.dtype == cp.complex64 else _far_kernel
    kernel(
        (theta_count * nodes.size,),
        (128,),
        (
            pole,
            weight,
            velocity,
            nodes,
            result,
            np.int32(pitch_count * energy_count),
            np.int32(nodes.size),
            np.int32(terms),
        ),
    )
    return result @ hermite


# CUDA's double-precision J0 evaluates the same FLR weight at the cached nodes.
_flr_weight = cp.ElementwiseKernel(
    "float64 argument, float64 prefactor, float64 scale",
    "float64 weight",
    "const double bessel = j0(argument * scale); weight = prefactor * bessel * bessel;",
    "mgk0d_flr_weight",
)

_NEAR_SOURCE = r"""
    const int stride = degree + 1;
    const complex<double> p(input.real(), input.imag());
    if (p.real()*p.real() + p.imag()*p.imag() < 16.) {
        const double sign = p.imag()>0 ? 1. : -1.;
        const complex<double> iz(-sign*p.imag(), sign*p.real());
        const complex<double> den = length-iz, ratio = (length+iz)/den;
        complex<double> poly(0., 0.);
        for (int j=0; j<40; ++j) poly = poly*ratio+coef[j];
        auto a = complex<double>(0.,sign*1.772453850905516)
                 * (2.*poly/(den*den) + 0.5641895835477563/den);
        moments[i*stride] = a;
        if (degree) {
            auto b = 2.*(1.+p*a);
            moments[i*stride+1] = b;
            for (int j=2; j<=degree; ++j) {
                const auto next = 2.*p*b - (2.*(j-1))*a;
                a = b;
                b = next;
                moments[i*stride+j] = b;
            }
        }
    } else {
        for (int j=0; j<=degree; ++j) moments[i*stride+j] = complex<double>(0.,0.);
    }
    """


def _float_source(source):
    source = re.sub(r"\bdouble\b", "float", source)
    return re.sub(r"(?<![\w.])(?:\d+\.\d*|\d+e[+-]?\d+)", r"\g<0>f", source)


_far_single = cp.RawKernel(_float_source(_far_kernel.code), "far_moments")
_near_double = cp.ElementwiseKernel(
    "complex128 input, raw float64 coef, float64 length, int32 degree",
    "raw complex128 moments",
    _NEAR_SOURCE,
    "mgk0d_near_response",
)
_near_single = cp.ElementwiseKernel(
    "complex64 input, raw float64 coef, float64 length, int32 degree",
    "raw complex64 moments",
    _NEAR_SOURCE,
    "mgk0d_near_response_single",
)
_flr_single = cp.ElementwiseKernel(
    "float32 argument, float32 prefactor, float32 scale",
    "float32 weight",
    "const float bessel = j0f(argument * scale); weight = prefactor * bessel * bessel;",
    "mgk0d_flr_weight_single",
)


def near_response(pole, coefficients, degree):
    moments = cp.empty(pole.shape + (degree + 1,), dtype=pole.dtype)
    kernel = _near_single if pole.dtype == cp.complex64 else _near_double
    kernel(pole, coefficients, np.sqrt(40 / np.sqrt(2)), np.int32(degree), moments)
    return moments
