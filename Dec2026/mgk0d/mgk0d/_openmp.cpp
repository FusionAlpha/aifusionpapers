// Fixed-node velocity integrals shared by electrostatic and electromagnetic solves.
#include <cmath>
#include <complex>
#include <omp.h>

constexpr int node_count = 48;

std::complex<double> plasma(std::complex<double> p, const double* coefficients, double length) {
    const double sign = p.imag() > 0. ? 1. : -1.;
    const std::complex<double> iz(-sign * p.imag(), sign * p.real());
    const auto den = length - iz;
    const auto ratio = (length + iz) / den;
    std::complex<double> poly = 0.;
    for (int j = 0; j < 40; ++j)
        poly = poly * ratio + coefficients[j];
    return std::complex<double>(0., sign * 1.772453850905516)
        * (2. * poly / (den * den) + 0.5641895835477563 / den);
}

template<typename T, int Terms>
int integrate(
    int theta_count, int velocity_count, int degree, int threads,
    const std::complex<T>* pole, const std::complex<T>* weight, const T* velocity,
    const T* nodes, const T* hermite, const double* coefficients, double length,
    std::complex<T>* output
) {
    int actual_threads = 0;
    const int moment_count = degree + 1;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual_threads = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int theta = 0; theta < theta_count; ++theta) {
            alignas(64) T far_re[Terms][node_count] = {};
            alignas(64) T far_im[Terms][node_count] = {};
            std::complex<T>* rows[Terms];
            for (int m = 0; m < Terms; ++m)
                rows[m] = output + (m * theta_count + theta) * moment_count;

            for (int i = theta * velocity_count; i < (theta + 1) * velocity_count; ++i) {
                const auto p = pole[i];
                const auto w = weight[i];
                T powers[Terms];
                powers[0] = T(1);
                if constexpr (Terms == 3) {
                    powers[1] = -velocity[i];
                    powers[2] = velocity[i] * velocity[i];
                }
                if (std::norm(p) < T(16)) {
                    // Match CUDA's double-precision guard against cancellation.
                    const std::complex<double> q(p);
                    auto a = plasma(q, coefficients, length);
                    auto b = 2. * (1. + q * a);
                    for (int h = 0; h < moment_count; ++h) {
                        const auto weighted = w * std::complex<T>(a);
                        for (int m = 0; m < Terms; ++m)
                            rows[m][h] += powers[m] * weighted;
                        const auto next = 2. * q * b - 2. * (h + 1) * a;
                        a = b;
                        b = next;
                    }
                } else {
                    const T y = -p.imag(), yy = y * y;
                    const T wr = w.real(), wi = w.imag();
                    #pragma omp simd
                    for (int k = 0; k < node_count; ++k) {
                        const T x = nodes[k] - p.real();
                        const T den = x * x + yy;
                        const T re = (wr * x + wi * y) / den;
                        const T im = (wi * x - wr * y) / den;
                        for (int m = 0; m < Terms; ++m) {
                            far_re[m][k] += powers[m] * re;
                            far_im[m][k] += powers[m] * im;
                        }
                    }
                }
            }
            for (int m = 0; m < Terms; ++m)
                for (int k = 0; k < node_count; ++k) {
                    const std::complex<T> value(far_re[m][k], far_im[m][k]);
                    for (int h = 0; h < moment_count; ++h)
                        rows[m][h] += hermite[k * moment_count + h] * value;
                }
        }
    }
    return actual_threads;
}

#define ENTRY(name, T) \
extern "C" int name(int nt, int nv, int degree, int terms, int threads, \
    const std::complex<T>* p, const std::complex<T>* w, const T* v, \
    const T* k, const T* h, const double* coef, double length, std::complex<T>* out) { \
    if (terms == 3) \
        return integrate<T, 3>(nt, nv, degree, threads, p, w, v, k, h, coef, length, out); \
    return integrate<T, 1>(nt, nv, degree, threads, p, w, v, k, h, coef, length, out); \
}

ENTRY(mgk0d_moments_f32, float)
ENTRY(mgk0d_moments_f64, double)

template<typename T>
void flr(int count, int threads, double ratio, const T* argument, const T* prefactor, T* result) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i = 0; i < count; ++i) {
        const T bessel = static_cast<T>(::j0(argument[i] * ratio));
        result[i] = prefactor[i] * (bessel * bessel);
    }
}

extern "C" void mgk0d_flr_f32(
    int count, int threads, double ratio, const float* argument, const float* prefactor, float* out
) {
    flr(count, threads, ratio, argument, prefactor, out);
}

extern "C" void mgk0d_flr_f64(
    int count, int threads, double ratio, const double* argument, const double* prefactor, double* out
) {
    flr(count, threads, ratio, argument, prefactor, out);
}
