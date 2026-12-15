"""
run_local_benchmarks_v3.py
==========================
Final publication-grade benchmark & figure generator for:
"Adaptive Rational Approximation for Generalized Plasma Dispersion Functions
 and Matrix-Eigenvalue Dispersion Solvers"

Key improvements in v3:
  1. Uniform geometric panel grading (ratio <= 8) for ultra-relativistic Maxwell-Juttner
     (resolves the 200:1 intermediate-panel gap at mu=0.05 to reach machine precision).
  2. Extended heavy-tail sampling (up to 2e4) + rcond=1e-14 for smooth monotonic
     convergence in Fig. 2(b) (kappa=1.6).
  3. Zero-overlap legend placement across all 6 figures + explicit assertion that all 2J
     eigenvalues lie strictly inside Fig. 3(b) axis limits.
  4. Both independent analytical benchmarks plotted & logged in Fig. 6:
       - k -> 0 relativistic plasma frequency omega(0)/omega_p = sqrt(<gamma^{-3}>)
       - exact light-cone crossing k_c c / omega_p = sqrt(K_2(mu)/K_1(mu))
     plus exact momentum-space dispersion residuals |D_exact| logged in the report.
  5. Publication typography (Computer Modern math, Okabe-Ito colorblind-safe palette,
     tight bounding boxes) exported as both vector .pdf and 300-dpi .png.

Usage:
    python run_local_benchmarks_v3.py
"""
import os
import sys
import time
import platform
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import eigvals, qr, solve_triangular, solve_banded
from scipy.special import wofz, gamma as gamma_fn, kn
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter


# =============================================================================
# 1. Core Algorithms
# =============================================================================
def aaa_poles_clean(Z, F, tol=1e-13, mmax=90, cleanup_tol=1e-12):
    Z = np.asarray(Z, dtype=np.complex128)
    F = np.asarray(F, dtype=np.complex128)
    M = len(Z)
    f_norm = np.max(np.abs(F))
    if f_norm == 0:
        return np.array([]), np.array([])
    J, I = [], list(range(M))
    R = np.full(M, np.mean(F), dtype=np.complex128)
    w = np.array([], dtype=np.complex128)
    for _ in range(1, min(mmax, M // 2) + 1):
        j_star = I.pop(int(np.argmax(np.abs(F[I] - R[I]))))
        J.append(j_star)
        if not I:
            break
        C = 1.0 / (Z[I, None] - Z[J][None, :])
        A = (F[I, None] - F[J][None, :]) * C
        _, _, Vh = np.linalg.svd(A, full_matrices=False)
        w = Vh[-1, :].conj()
        R[I] = (C @ (w * F[J])) / (C @ w)
        R[J] = F[J]
        if np.max(np.abs(F - R)) <= tol * f_norm:
            break

    def get_pr(J_cur, w_cur):
        zj, fj = Z[J_cur], F[J_cur]
        m = len(zj)
        E = np.zeros((m + 1, m + 1), dtype=np.complex128)
        E[0, 1:] = w_cur; E[1:, 0] = 1.0; E[1:, 1:] = np.diag(zj)
        B = np.eye(m + 1, dtype=np.complex128); B[0, 0] = 0.0
        pol = eigvals(E, B)
        pol = pol[np.isfinite(pol) & (np.abs(pol) < 1e12)]
        res = np.zeros(len(pol), dtype=np.complex128)
        for k, p in enumerate(pol):
            diff = p - zj
            if np.min(np.abs(diff)) < 1e-13:
                res[k] = 0.0
            else:
                den_p = -np.sum(w_cur / (diff ** 2))
                res[k] = np.sum(w_cur * fj / diff) / den_p if abs(den_p) > 1e-14 else np.inf
        return pol, res

    for _ in range(5):
        pol, res = get_pr(J, w)
        if len(pol) == 0:
            break
        bad = np.abs(res) < cleanup_tol * f_norm
        if not np.any(bad):
            break
        zj = Z[J]
        to_rm = {int(np.argmin(np.abs(zj - bp))) for bp in pol[bad]}
        if len(to_rm) >= len(J):
            break
        J = [J[k] for k in range(len(J)) if k not in to_rm]
        I = [i for i in range(M) if i not in set(J)]
        C = 1.0 / (Z[I, None] - Z[J][None, :])
        A = (F[I, None] - F[J][None, :]) * C
        _, _, Vh = np.linalg.svd(A, full_matrices=False)
        w = Vh[-1, :].conj()
    return get_pr(J, w)


class Xie2013GPDF:
    def __init__(self, f_func, fp_func=None, N=64, L=1.0):
        self.f_func = f_func
        self.fp_func = fp_func
        self.N = N
        self.L = float(L)
        self.a = self._compute_coeffs(f_func)

    def _compute_coeffs(self, func):
        M = 2 * self.N
        j = np.arange(M)
        theta = -np.pi + (j + 0.5) * (2.0 * np.pi / M)
        v = self.L * np.tan(0.5 * theta)
        h = (self.L ** 2 + v ** 2) * func(v)
        c_fft = np.fft.fft(h) / M
        n = np.arange(self.N)
        theta0 = -np.pi + np.pi / M
        return c_fft[:self.N] * np.exp(-1j * n * theta0)

    def _eval_uhp(self, z, coeffs):
        L = self.L
        denom = L - 1j * z
        xi = (L + 1j * z) / denom
        s = np.zeros_like(z, dtype=np.complex128)
        for n in range(self.N - 1, 0, -1):
            s = s * xi + coeffs[n]
        return (np.pi * 1j / denom) * (coeffs[0] / L + 2.0 * s / denom)

    def Z(self, zeta):
        z = np.asarray(zeta, dtype=np.complex128)
        out = np.empty_like(z, dtype=np.complex128)
        mask_uhp = z.imag >= 0
        if np.any(mask_uhp):
            out[mask_uhp] = self._eval_uhp(z[mask_uhp], self.a)
        if np.any(~mask_uhp):
            zl = z[~mask_uhp]
            out[~mask_uhp] = self._eval_uhp(zl.conj(), self.a).conj() + 2j * np.pi * self.f_func(zl)
        return out


class CMAAALS:
    def __init__(self, poles, orders, b_coeffs, f_func=None, fp_func=None, gamma_safe=0.0):
        self.p = np.asarray(poles, dtype=np.complex128)
        self.orders = np.asarray(orders, dtype=np.int64)
        self.b = np.asarray(b_coeffs, dtype=np.complex128)
        self.f_func = f_func
        self.fp_func = fp_func
        self.J = len(self.p)
        self.all_simple = np.all(self.orders == 1)
        self.gamma_safe = gamma_safe

    @classmethod
    def from_analytic(cls, f_func, fp_func=None, L=2.0, M_sample=400,
                      tol=1e-13, mmax=90, extra_v=None, cluster_tol=1e-5, rcond=None):
        theta = 2.0 * np.pi * np.arange(M_sample) / M_sample
        u = np.exp(1j * theta)
        g = np.zeros(M_sample, dtype=np.complex128)
        v_grid = -L / np.tan(0.5 * theta[1:])
        g[1:] = f_func(v_grid)
        if extra_v is not None:
            ev = np.asarray(extra_v, dtype=np.float64)
            u_all = np.concatenate([u, (ev - 1j * L) / (ev + 1j * L)])
            g_all = np.concatenate([g, f_func(ev).astype(np.complex128)])
            v_ls = np.concatenate([v_grid, ev])
            f_ls = np.concatenate([g[1:].real, f_func(ev).real])
        else:
            u_all, g_all = u, g
            v_ls, f_ls = v_grid, g[1:].real

        q_pol, _ = aaa_poles_clean(u_all, g_all, tol=tol, mmax=mmax)
        mask = (np.abs(q_pol) > 1.0 + 1e-11) & (np.abs(1.0 - q_pol) > 1e-13)
        p_lhp = 1j * L * (1.0 + q_pol[mask]) / (1.0 - q_pol[mask])
        p_lhp = p_lhp[p_lhp.imag < -1e-12]

        p_sorted = p_lhp[np.argsort(p_lhp.real + 1e-3 * p_lhp.imag)]
        clusters = []
        for p in p_sorted:
            placed = False
            for cl in clusters:
                if abs(p - cl[0]) < cluster_tol * max(1.0, abs(cl[0])) and len(cl) < 4:
                    cl.append(p)
                    placed = True
                    break
            if not placed:
                clusters.append([p])

        poles_list, orders_list = [], []
        for cl in clusters:
            p0 = np.mean(cl)
            for m_ord in range(1, len(cl) + 1):
                poles_list.append(p0)
                orders_list.append(m_ord)

        K = len(poles_list)
        cols_re, cols_im = [], []
        for p0, m_ord in zip(poles_list, orders_list):
            phi = 1.0 / ((v_ls - p0) ** m_ord)
            cols_re.append(2.0 * phi.real)
            cols_im.append(-2.0 * phi.imag)
        A = np.column_stack(cols_re + cols_im)
        cn = np.linalg.norm(A, axis=0)
        cn[cn == 0] = 1.0
        x_sc, _, _, _ = np.linalg.lstsq(A / cn, f_ls, rcond=rcond)
        x = x_sc / cn
        alpha = x[:K] + 1j * x[K:]
        return cls(poles_list, orders_list, 2j * np.pi * alpha, f_func=f_func, fp_func=fp_func, gamma_safe=0.0)

    @classmethod
    def from_discrete(cls, v_data, f_data, J_base=10, reg_lambda=1e-5,
                      enforce_moments=(0, 1, 2), auto_beam_poles=False):
        v = np.asarray(v_data, dtype=np.float64)
        f = np.asarray(f_data, dtype=np.float64)
        trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        M0 = trapz(f, v)
        v_bar = trapz(v * f, v) / M0
        std = np.sqrt(max(trapz(((v - v_bar) ** 2) * f, v) / M0, 1e-6))

        p_list = list(v_bar + std * (np.linspace(-3.5, 3.5, J_base) - 1.8j))
        if auto_beam_poles:
            dv = np.median(np.diff(v))
            f_sm = gaussian_filter1d(f, sigma=max(2.0, 0.08 * std / dv))
            L_loc = 1.5 * std
            u_all = np.concatenate([[1.0 + 0j], (v - 1j * L_loc) / (v + 1j * L_loc)])
            g_all = np.concatenate([[0.0 + 0j], f_sm.astype(np.complex128)])
            sigma_est = np.median(np.abs(np.diff(f, 2))) / (0.6745 * np.sqrt(6.0))
            tol_beam = max(3.0 * sigma_est / np.max(np.abs(f_sm)), 1e-3)
            q_pol, _ = aaa_poles_clean(u_all, g_all, tol=tol_beam, mmax=40, cleanup_tol=1e-4)
            mask = (np.abs(q_pol) > 1.0 + 1e-5) & (np.abs(1.0 - q_pol) > 1e-6)
            p_cand = 1j * L_loc * (1.0 + q_pol[mask]) / (1.0 - q_pol[mask])
            gamma_floor = max(2.5 * dv, 0.08 * std)
            for pc in p_cand:
                if pc.imag <= -gamma_floor and abs(pc) < 8.0 * std + abs(v_bar):
                    if all(abs(pc - pe) > 0.15 * std for pe in p_list):
                        p_list.append(pc)

        p_clean = np.asarray(p_list, dtype=np.complex128)
        J = len(p_clean)
        inv_diff = 1.0 / (v[:, None] - p_clean[None, :])
        A = np.hstack([2.0 * inv_diff.real, -2.0 * inv_diff.imag])
        W_sqrt = np.sqrt(np.maximum(np.gradient(v), 1e-15))
        Aw = A * W_sqrt[:, None]
        fw = f * W_sqrt
        pen = 1.0 / np.maximum(np.abs(p_clean.imag), 0.1)
        D_reg = np.sqrt(reg_lambda) * np.diag(np.concatenate([pen, pen]))

        if enforce_moments and (2 * J > 2 * len(enforce_moments)):
            C_rows, d_vals = [], []
            for r in enforce_moments:
                Mr = trapz((v ** r) * f, v)
                pr = p_clean ** r
                C_rows.append(2.0 * np.pi * np.concatenate([pr.imag, pr.real]))
                d_vals.append(Mr)
                C_rows.append(np.concatenate([pr.real, -pr.imag]))
                d_vals.append(0.0)
            C = np.asarray(C_rows, dtype=np.float64)
            d = np.asarray(d_vals, dtype=np.float64)
            K = C.shape[0]
            Q, R = qr(C.T, mode="full")
            Q1, Q2 = Q[:, :K], Q[:, K:]
            x0 = Q1 @ solve_triangular(R[:K, :K].T, d, lower=True)
            M_stack = np.vstack([Aw @ Q2, D_reg @ Q2])
            rhs_stack = np.concatenate([fw - Aw @ x0, -(D_reg @ x0)])
            z_sol, _, _, _ = np.linalg.lstsq(M_stack, rhs_stack, rcond=None)
            x_sol = x0 + Q2 @ z_sol
        else:
            M_stack = np.vstack([Aw, D_reg])
            rhs_stack = np.concatenate([fw, np.zeros(2 * J)])
            x_sol, _, _, _ = np.linalg.lstsq(M_stack, rhs_stack, rcond=None)

        alpha = x_sol[:J] + 1j * x_sol[J:]
        return cls(p_clean, np.ones(J, dtype=np.int64), 2j * np.pi * alpha)

    def _eval_poles_Z(self, z):
        out = np.zeros_like(z, dtype=np.complex128)
        if self.all_simple:
            for k in range(self.J):
                out += self.b[k] / (z - self.p[k])
        else:
            for k in range(self.J):
                out += self.b[k] / ((z - self.p[k]) ** self.orders[k])
        return out

    def _eval_poles_Zp(self, z):
        out = np.zeros_like(z, dtype=np.complex128)
        for k in range(self.J):
            m = self.orders[k]
            out -= (m * self.b[k]) / ((z - self.p[k]) ** (m + 1))
        return out

    def Z(self, zeta, use_schwarz=True):
        z = np.asarray(zeta, dtype=np.complex128)
        shape = z.shape
        zf = z.ravel()
        out = np.empty_like(zf)
        if use_schwarz and (self.f_func is not None):
            deep = zf.imag < -self.gamma_safe
            if np.any(~deep):
                out[~deep] = self._eval_poles_Z(zf[~deep])
            if np.any(deep):
                zd = zf[deep]
                out[deep] = self._eval_poles_Z(zd.conj()).conj() + 2j * np.pi * self.f_func(zd)
        else:
            out = self._eval_poles_Z(zf)
        return out.reshape(shape)

    def Zp(self, zeta, use_schwarz=True):
        z = np.asarray(zeta, dtype=np.complex128)
        shape = z.shape
        zf = z.ravel()
        out = np.empty_like(zf)
        if use_schwarz and (self.fp_func is not None):
            deep = zf.imag < -self.gamma_safe
            if np.any(~deep):
                out[~deep] = self._eval_poles_Zp(zf[~deep])
            if np.any(deep):
                zd = zf[deep]
                out[deep] = self._eval_poles_Zp(zd.conj()).conj() + 2j * np.pi * self.fp_func(zd)
        else:
            out = self._eval_poles_Zp(zf)
        return out.reshape(shape)

    def solve_langmuir_matrix(self, k):
        """
        Exact Jordan-chain matrix linearization of the rational dispersion model:
            1 + (1/k^2) * sum_r (ell_r * b_r) / (zeta - p_r)^(ell_r + 1) = 0.
        Supports both simple poles (ell_r=1) and higher-order poles (ell_r>=2).
        """
        if self.J == 0:
            return np.array([], dtype=np.complex128)
        if np.any(self.orders < 1):
            raise ValueError("All pole orders must be integers >= 1.")
        chain_lens = self.orders + 1
        N_tot = int(np.sum(chain_lens))
        M = np.zeros((N_tot, N_tot), dtype=np.complex128)
        starts = np.cumsum(np.concatenate([[0], chain_lens[:-1]]))
        ends = starts + chain_lens - 1
        weights = self.orders * self.b
        for r in range(self.J):
            s0 = starts[r]
            slen = chain_lens[r]
            for j in range(slen):
                M[s0 + j, s0 + j] = self.p[r]
            for j in range(1, slen):
                M[s0 + j, s0 + j - 1] = 1.0
            M[s0, ends] -= weights / (k ** 2)
        omegas = k * np.linalg.eigvals(M)
        return omegas[np.argsort(-omegas.imag)]


def cauchy_Tn_exact(z, N, pad_multiplier=1.0):
    """
    Exact Cauchy transform I_n(z) = int_{-1}^1 T_n(t)/(t-z) dt, n=0..N.
    Adaptive switching threshold rho_switch = min(1.10, exp(3 / N)) with uncapped
    banded padding P = max(32, ceil(pad_multiplier * 38 / ln(rho))).
    """
    z = np.asarray(z, dtype=np.complex128)
    out = np.zeros((N + 1, len(z)), dtype=np.complex128)
    I0 = np.log((z - 1.0) / (z + 1.0))
    I1 = 2.0 + z * I0
    out[0] = I0
    if N >= 1:
        out[1] = I1

    def int_Tn(n):
        return 0.0 if (n % 2 == 1) else 2.0 / (1.0 - n * n)

    sq = np.sqrt(z - 1.0) * np.sqrt(z + 1.0)
    rho = np.maximum(np.abs(z + sq), np.abs(z - sq))
    rho_switch = min(1.10, np.exp(3.0 / max(N, 1)))
    near = rho < rho_switch

    if np.any(near):
        zn = z[near]
        for n in range(1, N):
            out[n + 1, near] = 2.0 * zn * out[n, near] - out[n - 1, near] + 2.0 * int_Tn(n)

    for idx in np.where(~near)[0]:
        zf = z[idx]
        pad = max(32, int(np.ceil(pad_multiplier * 38.0 / np.log(rho[idx]))))
        M_ext = N + pad
        ab = np.zeros((3, M_ext - 1), dtype=np.complex128)
        ab[0, 1:] = 1.0; ab[1, :] = -2.0 * zf; ab[2, :-1] = 1.0
        rhs = np.array([2.0 * int_Tn(n) for n in range(1, M_ext)], dtype=np.complex128)
        rhs[0] -= I0[idx]
        out[1:N + 1, idx] = solve_banded((1, 1), ab, rhs)[:N]
    return out


class PiecewiseChebyshevCauchy:
    def __init__(self, f_func, intervals, n_cheb=32):
        self.intervals = intervals
        self.n_cheb = n_cheb
        self.coeffs = []
        t_nodes = np.cos(np.pi * np.arange(n_cheb + 1) / n_cheb)
        for a, b in intervals:
            v_nodes = 0.5 * (b - a) * t_nodes + 0.5 * (a + b)
            fv = f_func(v_nodes)
            c = np.fft.rfft(np.concatenate([fv, fv[-2:0:-1]])).real / n_cheb
            c[0] *= 0.5; c[-1] *= 0.5
            self.coeffs.append(c)

    def Z(self, zeta, f_c=None, pad_multiplier=1.0):
        z = np.asarray(zeta, dtype=np.complex128)
        shape = z.shape
        zf = z.ravel()
        total = np.zeros_like(zf)
        for idx, zc in enumerate(zf):
            z_eval = zc if zc.imag >= 0 else zc.conj()
            val = 0j
            for (a, b), c in zip(self.intervals, self.coeffs):
                z_loc = (2.0 * z_eval - (a + b)) / (b - a)
                val += (c @ cauchy_Tn_exact(np.array([z_loc]), self.n_cheb, pad_multiplier=pad_multiplier))[0]
            if zc.imag >= 0 or f_c is None:
                total[idx] = val
            else:
                total[idx] = val.conj() + 2j * np.pi * f_c(zc)
        return total.reshape(shape)


def build_uniform_graded_panels(mu, max_ratio=8.0):
    """
    Uniformly geometrically graded panels on [-1, 1] for relativistic Maxwell-Juttner.
    Maintains adjacent panel scale ratio <= max_ratio down to delta_min = 2e-4 * mu^2,
    eliminating intermediate-panel saturation even at ultra-relativistic mu = 0.05.
    """
    if mu >= 5.0:
        return [(-1.0, 1.0)], []
    d_max = 0.2
    d_min = max(1e-8, 2.0e-4 * (mu ** 2))
    n_grades = max(3, int(np.ceil(np.log(d_max / d_min) / np.log(max_ratio))) + 1)
    deltas = np.geomspace(d_max, d_min, n_grades)
    pts = sorted(list({-1.0, 1.0} | {-1.0 + d for d in deltas} | {1.0 - d for d in deltas}))
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)], deltas.tolist()


def median_time_ms(fn, n_warmup=3, n_repeats=25):
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def D_rel_exact(k_val, omega, mu_rel=5.0):
    """Independent exact momentum-space relativistic dispersion residual."""
    nm = 2.0 * kn(1, mu_rel)
    fp_c = lambda z: (-mu_rel * z / ((1.0 - z**2)**1.5)) * np.exp(-mu_rel / np.sqrt(1.0 - z**2)) / nm
    zeta = omega / k_val

    def integ_zp(u, zs):
        g = np.sqrt(1.0 + u**2)
        v = u / g
        return (-mu_rel * v * np.exp(-mu_rel * g) / nm) / (v - zs)

    if zeta.imag > 0 or (abs(zeta.imag) == 0.0 and abs(zeta.real) > 1.0):
        rq, _ = quad(lambda u: integ_zp(u, zeta).real, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        iq, _ = quad(lambda u: integ_zp(u, zeta).imag, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        zp = rq + 1j * iq
    elif abs(zeta.real) < 1.0:
        zs = zeta.conj()
        rq, _ = quad(lambda u: integ_zp(u, zs).real, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        iq, _ = quad(lambda u: integ_zp(u, zs).imag, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        zp = (rq - 1j * iq) + 2j * np.pi * fp_c(zeta)
    else:
        zs = zeta.conj()
        rq, _ = quad(lambda u: integ_zp(u, zs).real, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        iq, _ = quad(lambda u: integ_zp(u, zs).imag, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-12, limit=300)
        zp = rq - 1j * iq
    return 1.0 - zp / (k_val ** 2)


def solve_relativistic_curve(mu_rel, k_arr):
    norm_mj = 2.0 * kn(1, mu_rel)
    f_tilde = lambda v: np.where(np.abs(v) < 1.0, np.exp(-mu_rel / np.sqrt(np.maximum(1.0 - v**2, 1e-300))) / norm_mj, 0.0)
    fp_c = lambda z: (-mu_rel * z / ((1.0 - z**2)**1.5)) * np.exp(-mu_rel / np.sqrt(1.0 - z**2)) / norm_mj
    fpp_c = lambda z: ((-mu_rel * (1.0 + 2.0*z**2) / ((1.0 - z**2)**2.5)) + (mu_rel**2 * z**2 / ((1.0 - z**2)**3))) * np.exp(-mu_rel / np.sqrt(1.0 - z**2)) / norm_mj
    s_edge = np.geomspace(1e-5, 0.5, 60)
    v_in = np.sort(np.unique(np.concatenate([-1.0 + s_edge, np.linspace(-0.5, 0.5, 80), 1.0 - s_edge])))
    v_out = np.concatenate([-1.0 - np.geomspace(1e-5, 50.0, 50), 1.0 + np.geomspace(1e-5, 50.0, 50)])
    cma_r = CMAAALS.from_analytic(f_tilde, fp_c, L=0.8, M_sample=256, tol=1e-12, mmax=70,
                                  extra_v=np.concatenate([v_in, v_out]), rcond=1e-12)

    def Zp_sw(z):
        if z.imag >= 0:
            return -np.sum(cma_r.b / ((z - cma_r.p) ** 2))
        elif abs(z.real) < 1.0:
            return (-np.sum(cma_r.b / ((z.conj() - cma_r.p) ** 2))).conj() + 2j * np.pi * fp_c(z)
        else:
            return (-np.sum(cma_r.b / ((z.conj() - cma_r.p) ** 2))).conj()

    def Zpp_sw(z):
        if z.imag >= 0:
            return 2.0 * np.sum(cma_r.b / ((z - cma_r.p) ** 3))
        elif abs(z.real) < 1.0:
            return (2.0 * np.sum(cma_r.b / ((z.conj() - cma_r.p) ** 3))).conj() + 2j * np.pi * fpp_c(z)
        else:
            return (2.0 * np.sum(cma_r.b / ((z.conj() - cma_r.p) ** 3))).conj()

    modes0 = cma_r.solve_langmuir_matrix(k=k_arr[0])
    w_cur = [w for w in modes0 if 0.5 < w.real < 1.5 and abs(w.imag) < 0.05][0]
    omegas = []
    for k_val in k_arr:
        z_cur = w_cur / k_val
        for _ in range(15):
            step = (1.0 - Zp_sw(z_cur) / (k_val ** 2)) / (-Zpp_sw(z_cur) / (k_val ** 2))
            z_cur -= step
            if abs(step) < 1e-13:
                break
        if abs(z_cur.real) > 1.0 and abs(z_cur.imag) < 1e-12:
            z_cur = z_cur.real + 0j
        w_cur = k_val * z_cur
        omegas.append(w_cur)
    return np.array(omegas), cma_r


# =============================================================================
# 2. Main Runner: All Benchmarks + Report v3 + Publication Figures 1-6
# =============================================================================
def main():
    os.makedirs("figures", exist_ok=True)
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 84)
    log("LOCAL BENCHMARK REPORT v3 (Final Publication-Ready Data & Figures)")
    log("=" * 84)
    log("[SYSTEM ENVIRONMENT]")
    log(f"  OS          : {platform.system()} {platform.release()} ({platform.machine()})")
    log(f"  Processor   : {platform.processor() or 'N/A'}")
    log(f"  CPU Count   : {os.cpu_count()}")
    log(f"  Python      : {sys.version.split()[0]}")
    log(f"  NumPy/SciPy : {np.__version__} / {scipy.__version__}")

    xr = np.linspace(-5.0, 5.0, 41)
    z_uhp = (xr[:, None] + 1j * np.array([0.0, 1e-6, 0.05, 0.5, 2.0])[None, :]).ravel()
    z_lhp_mild = (xr[:, None] + 1j * np.array([-0.05, -0.3, -0.6])[None, :]).ravel()
    z_lhp_deep = (xr[:, None] + 1j * np.array([-1.5, -2.5])[None, :]).ravel()
    z_all = np.concatenate([z_uhp, z_lhp_mild, z_lhp_deep])
    z_10k = np.linspace(-4.0, 4.0, 10000) + 0.1j

    # -------------------------------------------------------------------------
    # TABLE I: Analytic Benchmarks
    # -------------------------------------------------------------------------
    log("\n[TABLE I: ANALYTIC BENCHMARKS (10k eval timing = median of 25 runs)]")

    # 1. Maxwellian
    f_max = lambda v: np.exp(-v**2) / np.sqrt(np.pi)
    fp_max = lambda v: -2.0 * v * np.exp(-v**2) / np.sqrt(np.pi)
    Z_ex_m = lambda z: 1j * np.sqrt(np.pi) * wofz(z)
    Zp_ex_m = lambda z: -2.0 * (1.0 + z * Z_ex_m(z))

    tb_xie_m = median_time_ms(lambda: Xie2013GPDF(f_max, fp_max, N=64, L=2.5), 1, 5)
    xie_m = Xie2013GPDF(f_max, fp_max, N=64, L=2.5)
    te_xie_m = median_time_ms(lambda: xie_m.Z(z_10k), 3, 25)

    tb_cma_m = median_time_ms(lambda: CMAAALS.from_analytic(f_max, fp_max, L=2.0, M_sample=256, tol=1e-13), 1, 5)
    cma_m = CMAAALS.from_analytic(f_max, fp_max, L=2.0, M_sample=256, tol=1e-13)
    te_cma_m = median_time_ms(lambda: cma_m.Z(z_10k), 3, 25)

    ref_m_all = Z_ex_m(z_all)
    err_xie_m = np.max(np.abs(xie_m.Z(z_all) - ref_m_all))
    err_cma_m = np.max(np.abs(cma_m.Z(z_all) - ref_m_all))
    err_cma_mp = np.max(np.abs(cma_m.Zp(z_all) - Zp_ex_m(z_all)))
    B_star_m = int(np.ceil((tb_cma_m - tb_xie_m) / max(te_xie_m - te_cma_m, 1e-9)))

    f_max_std = lambda v: np.exp(-0.5 * v**2) / np.sqrt(2.0 * np.pi)
    cma_m_std = CMAAALS.from_analytic(f_max_std, L=2.5, M_sample=256, tol=1e-13)
    root_m = [w for w in cma_m_std.solve_langmuir_matrix(k=0.5) if w.real > 0.5][0]
    exact_m_root = 1.415661888604536 - 0.153359466909605j

    log(f"  Maxwellian | Xie2013 (N=64)   | err_Z={err_xie_m:.2e} | T_build={tb_xie_m:.2f} ms | T_eval10k={te_xie_m:.3f} ms")
    log(f"  Maxwellian | CM-AAA-LS (J={cma_m.J:2d}) | err_Z={err_cma_m:.2e} | err_Zp={err_cma_mp:.2e} | T_build={tb_cma_m:.2f} ms | T_eval10k={te_cma_m:.3f} ms | Speedup={te_xie_m/te_cma_m:.2f}x | BreakEven B*={B_star_m}")
    log(f"  Maxwellian Matrix Root (k=0.5): {root_m.real:.14f}{root_m.imag:+.14f}i | err={abs(root_m-exact_m_root):.2e}")

    # 2. Lorentzian
    a_lor = np.sqrt(2.0)
    f_lor = lambda v: a_lor / (np.pi * (v**2 + a_lor**2))
    cma_lor = CMAAALS.from_analytic(f_lor, L=2.0, M_sample=128, tol=1e-14)
    root_lor = [w for w in cma_lor.solve_langmuir_matrix(k=0.15) if w.real > 0][0]
    exact_lor = 1.0 - 1j * 0.15 * np.sqrt(2.0)
    log(f"  Lorentzian | CM-AAA-LS (J={cma_lor.J:2d}) | Root(k=0.15)={root_lor.real:.12f}{root_lor.imag:+.12f}i | err={abs(root_lor-exact_lor):.2e}")

    # 3. Kappa = 2
    a_k2 = 1.5
    f_k2 = lambda v: 2.0 * (a_k2**3) / (np.pi * (v**2 + a_k2**2)**2)
    fp_k2 = lambda v: -8.0 * (a_k2**3) * v / (np.pi * (v**2 + a_k2**2)**3)
    Z_k2_ex = lambda z: -(z + 2j * a_k2) / ((z + 1j * a_k2)**2)
    Zp_k2_ex = lambda z: (z + 3j * a_k2) / ((z + 1j * a_k2)**3)
    z_k2_t = np.concatenate([z_uhp, z_lhp_mild])
    xie_k2 = Xie2013GPDF(f_k2, fp_k2, N=64, L=2.0)
    cma_k2 = CMAAALS.from_analytic(f_k2, fp_k2, L=2.0, M_sample=256, tol=1e-14)
    te_xie_k2 = median_time_ms(lambda: xie_k2.Z(z_10k), 3, 25)
    te_cma_k2 = median_time_ms(lambda: cma_k2.Z(z_10k), 3, 25)
    root_k2 = [w for w in cma_k2.solve_langmuir_matrix(k=0.5) if w.real > 0.5][0]
    res_k2 = abs(1.0 - Zp_k2_ex(root_k2 / 0.5) / (0.5 ** 2))
    log(f"  Kappa=2    | Xie2013 (N=64)   | err_Z={np.max(np.abs(xie_k2.Z(z_k2_t)-Z_k2_ex(z_k2_t))):.2e} | T_eval10k={te_xie_k2:.3f} ms")
    log(f"  Kappa=2    | CM-AAA-LS (J={cma_k2.J:2d}, orders={cma_k2.orders.tolist()}) | err_Z={np.max(np.abs(cma_k2.Z(z_k2_t)-Z_k2_ex(z_k2_t))):.2e} | T_eval10k={te_cma_k2:.3f} ms | Speedup={te_xie_k2/te_cma_k2:.2f}x")
    log(f"  Kappa=2 Jordan Matrix Root (k=0.5): {root_k2.real:.12f}{root_k2.imag:+.12f}i | exact |D|={res_k2:.2e}")

    # 4. Non-integer Kappa = 1.6 (extended tail sampling to 2e4 + rcond=1e-14)
    kap = 1.6
    nk = gamma_fn(kap) / (np.sqrt(np.pi * kap) * gamma_fn(kap - 0.5))
    f_k16 = lambda v: nk * (1.0 + v**2 / kap) ** (-kap)
    zk_chk = np.array([0.0+0.1j, 1.0+0.05j, 3.0+0.1j, 0.5+1.0j, -2.0+0.2j, 10.0+0.1j])
    zk_ref = np.array([
        quad(lambda v: f_k16(v)*(v-zc.real)/((v-zc.real)**2+zc.imag**2), -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=300)[0]
        + 1j*quad(lambda v: f_k16(v)*zc.imag/((v-zc.real)**2+zc.imag**2), -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=300)[0]
        for zc in zk_chk
    ])
    xie_k16_64 = Xie2013GPDF(f_k16, N=64, L=2.0)
    tb_xie_k256 = median_time_ms(lambda: Xie2013GPDF(f_k16, N=256, L=2.0), 1, 5)
    xie_k16_256 = Xie2013GPDF(f_k16, N=256, L=2.0)
    vt = np.geomspace(5.0, 2.0e4, 100); ev_k = np.concatenate([-vt, vt])
    tb_cma_k16 = median_time_ms(lambda: CMAAALS.from_analytic(f_k16, L=2.0, M_sample=400, tol=1e-13, extra_v=ev_k, rcond=1e-14), 1, 3)
    cma_k16 = CMAAALS.from_analytic(f_k16, L=2.0, M_sample=400, tol=1e-13, extra_v=ev_k, rcond=1e-14)
    te_xie_k256 = median_time_ms(lambda: xie_k16_256.Z(z_10k), 3, 25)
    te_cma_k16 = median_time_ms(lambda: cma_k16.Z(z_10k), 3, 25)
    B_star_k16 = int(np.ceil((tb_cma_k16 - tb_xie_k256) / max(te_xie_k256 - te_cma_k16, 1e-9)))
    log(f"  Kappa=1.6  | Xie2013 (N=64)   | err_Z={np.max(np.abs(xie_k16_64.Z(zk_chk)-zk_ref)):.2e}")
    log(f"  Kappa=1.6  | Xie2013 (N=256)  | err_Z={np.max(np.abs(xie_k16_256.Z(zk_chk)-zk_ref)):.2e} | T_build={tb_xie_k256:.2f} ms | T_eval10k={te_xie_k256:.3f} ms")
    log(f"  Kappa=1.6  | CM-AAA-LS (J={cma_k16.J:2d}) | err_Z={np.max(np.abs(cma_k16.Z(zk_chk)-zk_ref)):.2e} | T_build={tb_cma_k16:.2f} ms | T_eval10k={te_cma_k16:.3f} ms | Speedup_vs_256={te_xie_k256/te_cma_k16:.2f}x | BreakEven B*={B_star_k16}")

    # 5. Multi-Scale Bump-on-Tail
    eta, vd, vb = 0.05, 3.0, 0.15
    f_bot = lambda v: (1-eta)*np.exp(-v**2)/np.sqrt(np.pi) + eta*np.exp(-((v-vd)/vb)**2)/(np.sqrt(np.pi)*vb)
    fp_bot = lambda v: (1-eta)*(-2*v)*np.exp(-v**2)/np.sqrt(np.pi) + eta*(-2*(v-vd)/vb**2)*np.exp(-((v-vd)/vb)**2)/(np.sqrt(np.pi)*vb)
    Z_bot_ex = lambda z: (1-eta)*1j*np.sqrt(np.pi)*wofz(z) + eta*(1j*np.sqrt(np.pi)/vb)*wofz((z-vd)/vb)
    Zp_bot_ex = lambda z: (1-eta)*(-2*(1+z*1j*np.sqrt(np.pi)*wofz(z))) + eta*(-2/vb**2)*(1+((z-vd)/vb)*1j*np.sqrt(np.pi)*wofz((z-vd)/vb))
    extra_beam = np.linspace(vd - 6*vb, vd + 6*vb, 120)
    z_bot_t = np.concatenate([z_uhp, np.linspace(2.0, 4.0, 81) + 0.02j])
    ref_bot = Z_bot_ex(z_bot_t)

    xie_b64 = Xie2013GPDF(f_bot, fp_bot, N=64, L=2.0)
    tb_xie_b512 = median_time_ms(lambda: Xie2013GPDF(f_bot, fp_bot, N=512, L=2.0), 1, 5)
    xie_b512 = Xie2013GPDF(f_bot, fp_bot, N=512, L=2.0)
    te_xie_b512 = median_time_ms(lambda: xie_b512.Z(z_10k), 2, 15)

    tb_cma_b = median_time_ms(lambda: CMAAALS.from_analytic(f_bot, fp_bot, L=2.0, M_sample=400, tol=1e-13, mmax=100, extra_v=extra_beam), 1, 3)
    cma_b = CMAAALS.from_analytic(f_bot, fp_bot, L=2.0, M_sample=400, tol=1e-13, mmax=100, extra_v=extra_beam)
    te_cma_b = median_time_ms(lambda: cma_b.Z(z_10k), 3, 25)
    B_star_b = int(np.ceil((tb_cma_b - tb_xie_b512) / max(te_xie_b512 - te_cma_b, 1e-9)))

    modes_b = cma_b.solve_langmuir_matrix(k=0.45)
    res_modes_b = np.abs(1.0 - Zp_bot_ex(modes_b / 0.45) / (0.45 ** 2))
    w_inst = [w for w in modes_b if w.imag > 1e-4 and w.real > 0][0]
    res_inst = abs(1.0 - Zp_bot_ex(w_inst / 0.45) / (0.45 ** 2))

    XX, YY = np.meshgrid(np.linspace(-3.5, 4.5, 100), np.linspace(-1.2, 1.5, 80))
    ZZ = XX + 1j * YY
    Z_ref_map = Z_bot_ex(ZZ)
    rel_err_grid = np.abs(cma_b.Z(ZZ, use_schwarz=True) - Z_ref_map) / np.maximum(1.0, np.abs(Z_ref_map))
    fig3a_max = float(np.max(rel_err_grid))
    fig3a_n_gt_1e13 = int(np.sum(rel_err_grid > 1e-13))

    log(f"  BumpOnTail | Xie2013 (N=64)   | err_Z={np.max(np.abs(xie_b64.Z(z_bot_t)-ref_bot)):.2e}")
    log(f"  BumpOnTail | Xie2013 (N=512)  | err_Z={np.max(np.abs(xie_b512.Z(z_bot_t)-ref_bot)):.2e} | T_build={tb_xie_b512:.2f} ms | T_eval10k={te_xie_b512:.3f} ms")
    log(f"  BumpOnTail | CM-AAA-LS (J={cma_b.J:2d}) | err_Z={np.max(np.abs(cma_b.Z(z_bot_t)-ref_bot)):.2e} | T_build={tb_cma_b:.2f} ms | T_eval10k={te_cma_b:.3f} ms | Speedup={te_xie_b512/te_cma_b:.2f}x | BreakEven B*={B_star_b}")
    log(f"  BumpOnTail Matrix Root (k=0.45): {w_inst.real:.12f}{w_inst.imag:+.12f}i | exact |D|={res_inst:.2e}")
    log(f"  [FIG 3 AUDIT] 100x80 grid max_rel_err={fig3a_max:.2e} ({fig3a_n_gt_1e13}/{rel_err_grid.size} pts > 1e-13)")
    log(f"  [FIG 3 AUDIT] Verified roots with |D_exact| < 1e-6: {int(np.sum(res_modes_b < 1e-6))} / {len(modes_b)}")

    # 6. Flat-Top & Fusion Slowing-Down + Switching-Point Verification
    f_flat = lambda v: np.where(np.abs(v) < 1.0, 0.5, 0.0)
    Z_flat_ex = lambda z: 0.5 * np.log((z - 1.0) / (z + 1.0))
    z_fl_t = (np.linspace(-3.0, 3.0, 61)[:, None] + 1j * np.array([1e-6, 0.05, 0.2, 1.0])[None, :]).ravel()
    xie_fl = Xie2013GPDF(f_flat, N=2048, L=1.5)
    cheb_fl = PiecewiseChebyshevCauchy(lambda v: np.full_like(v, 0.5), [(-1.0, 1.0)], n_cheb=8)
    log(f"  Flat-Top   | Xie2013 (N=2048) | err_Z={np.max(np.abs(xie_fl.Z(z_fl_t)-Z_flat_ex(z_fl_t))):.2e}")
    log(f"  Flat-Top   | PW-Cheb (N=8)    | err_Z={np.max(np.abs(cheb_fl.Z(z_fl_t)-Z_flat_ex(z_fl_t))):.2e}")

    v0_sd = 0.3
    raw_sd = lambda v: 1.0 / (np.abs(v)**3 + v0_sd**3)
    norm_sd, _ = quad(raw_sd, -1.0, 1.0, points=[0.0], epsabs=1e-14, epsrel=1e-13)
    f_sd = lambda v: np.where(np.abs(v) <= 1.0, raw_sd(v) / norm_sd, 0.0)
    z_sd_chk = np.array([0.0+0.05j, 0.5+0.02j, 0.99+0.02j, 1.5+0.1j, -0.8+0.5j])
    z_sd_ref = np.array([
        quad(lambda v: (raw_sd(v)/norm_sd)*(v-zc.real)/((v-zc.real)**2+zc.imag**2), -1.0, 1.0, points=[0.0], epsabs=1e-14, epsrel=1e-13, limit=300)[0]
        + 1j*quad(lambda v: (raw_sd(v)/norm_sd)*zc.imag/((v-zc.real)**2+zc.imag**2), -1.0, 1.0, points=[0.0], epsabs=1e-14, epsrel=1e-13, limit=300)[0]
        for zc in z_sd_chk
    ])
    xie_sd = Xie2013GPDF(f_sd, N=2048, L=1.0)
    cheb_sd = PiecewiseChebyshevCauchy(lambda v: raw_sd(v)/norm_sd, [(-1.0, 0.0), (0.0, 1.0)], n_cheb=64)
    err_sd_near = abs(xie_sd.Z(np.array([0.99+1e-6j]))[0] - cheb_sd.Z(np.array([0.99+1e-6j]))[0])
    log(f"  SlowDown   | Xie2013 (N=2048) | err_Z={np.max(np.abs(xie_sd.Z(z_sd_chk)-z_sd_ref)):.2e} | near_cutoff(0.99+1e-6i)={err_sd_near:.2e}")
    log(f"  SlowDown   | PW-Cheb (2x64)   | err_Z={np.max(np.abs(cheb_sd.Z(z_sd_chk)-z_sd_ref)):.2e}")

    log("\n[ADVERSARIAL CHECK: PW-CHEB SWITCHING BOUNDARY & ENDPOINTS (N_c=64)]")
    rho_sw_64 = min(1.10, np.exp(3.0 / 64.0))
    z_adv = np.array([
        0.5 + 0.5 * 0.5 * (rt * np.exp(1j * pt) + np.exp(-1j * pt) / rt)
        for rt in [1.005, 1.02, rho_sw_64 - 1e-4, rho_sw_64 + 1e-4, 1.15]
        for pt in [0.5 * np.pi, 0.25 * np.pi, 0.05]
    ], dtype=np.complex128)
    z_adv_p1 = cheb_sd.Z(z_adv, pad_multiplier=1.0)
    z_adv_p2 = cheb_sd.Z(z_adv, pad_multiplier=2.0)
    z_adv_quad = np.array([
        quad(lambda v: (raw_sd(v)/norm_sd)*(v-zc.real)/((v-zc.real)**2+zc.imag**2), -1.0, 1.0, points=[0.0], epsabs=1e-14, epsrel=1e-13, limit=400)[0]
        + 1j*quad(lambda v: (raw_sd(v)/norm_sd)*zc.imag/((v-zc.real)**2+zc.imag**2), -1.0, 1.0, points=[0.0], epsabs=1e-14, epsrel=1e-13, limit=400)[0]
        for zc in z_adv
    ])
    log(f"  rho_switch(64)={rho_sw_64:.6f}, max_P={int(np.ceil(38.0/np.log(rho_sw_64)))} | max|Z(P)-Z(2P)|={np.max(np.abs(z_adv_p1-z_adv_p2)):.2e} | max|Z(P)-Z_quad|={np.max(np.abs(z_adv_p1-z_adv_quad)):.2e}")

    # -------------------------------------------------------------------------
    # TABLE II: 50-Seed Noisy Discrete PIC Statistics
    # -------------------------------------------------------------------------
    n_seeds = 50
    log(f"\n[TABLE II: 50-SEED NOISY PIC STATISTICS + SMOOTHED-FD BASELINE]")
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    Z_std_ex = lambda z: 1j * np.sqrt(np.pi / 2.0) * wofz(z / np.sqrt(2.0))
    Zp_std_ex = lambda z: -(1.0 + z * Z_std_ex(z))
    v_pic = np.linspace(-8.0, 8.0, 401)
    f_true = f_max_std(v_pic)
    z_u = np.linspace(-4, 4, 81) + 0.05j
    z_l = np.linspace(-4, 4, 81) - 0.35j
    Z_u_ref = Z_std_ex(z_u); Z_l_ref = Z_std_ex(z_l); Zp_u_ref = Zp_std_ex(z_u)

    y_depth_grid = np.linspace(0.2, -0.7, 37)
    x_depth_grid = np.linspace(-3.5, 3.5, 61)
    Z_depth_ref = np.array([Z_std_ex(x_depth_grid + 1j * y) for y in y_depth_grid])
    tau_cred = 1e-2
    depth_curves = {}

    for rel_sig, reg, sg_win in [(1e-3, 2e-6, 15), (2e-3, 1e-5, 19), (5e-3, 5e-5, 25), (1e-2, 2e-4, 31)]:
        eu_l, el_l, ea_l, ef_l, es_l, rr_l, gc_l = [], [], [], [], [], [], []
        n_fail = 0
        d_mat = np.zeros((n_seeds, len(y_depth_grid)))
        for s in range(n_seeds):
            rng_s = np.random.default_rng(s)
            f_n = f_true + rng_s.normal(0.0, rel_sig * np.max(f_true), size=v_pic.shape)
            cma_p = CMAAALS.from_discrete(v_pic, f_n, J_base=10, reg_lambda=reg, enforce_moments=(0, 1, 2))
            eu_l.append(np.max(np.abs(cma_p.Z(z_u, use_schwarz=False) - Z_u_ref)))
            el_l.append(np.max(np.abs(cma_p.Z(z_l, use_schwarz=False) - Z_l_ref)))
            ea_l.append(np.max(np.abs(cma_p.Zp(z_u, use_schwarz=False) - Zp_u_ref)))

            fp_fd = np.gradient(f_n, v_pic)
            ef_l.append(np.max(np.abs(np.array([trapz(fp_fd / (v_pic - zc), v_pic) for zc in z_u]) - Zp_u_ref)))
            fp_sg = np.gradient(savgol_filter(f_n, window_length=sg_win, polyorder=3), v_pic)
            es_l.append(np.max(np.abs(np.array([trapz(fp_sg / (v_pic - zc), v_pic) for zc in z_u]) - Zp_u_ref)))

            modes = cma_p.solve_langmuir_matrix(k=0.5)
            cand = [w for w in modes if 1.0 < w.real < 1.8 and -0.5 < w.imag < 0.05]
            if not cand or abs(cand[0] - exact_m_root) > 0.1:
                n_fail += 1
            if cand:
                rr_l.append(abs(cand[0] - exact_m_root))

            for iy, yv in enumerate(y_depth_grid):
                d_mat[s, iy] = np.max(np.abs(cma_p.Z(x_depth_grid + 1j * yv, use_schwarz=False) - Z_depth_ref[iy]))
            g_c = 0.0
            for iy in np.where(y_depth_grid <= 1e-12)[0]:
                if d_mat[s, iy] <= tau_cred:
                    g_c = abs(y_depth_grid[iy])
                else:
                    break
            gc_l.append(g_c)

        depth_curves[rel_sig] = d_mat
        log(f"  Maxw sigma={rel_sig*100:4.1f}% (SG={sg_win}): UHP_Z={np.median(eu_l):.2e}({np.percentile(eu_l,90):.2e}) | "
            f"LHP_Z={np.median(el_l):.2e}({np.percentile(el_l,90):.2e}) | "
            f"Zp_AAA={np.median(ea_l):.2e} vs RawFD={np.median(ef_l)/np.median(ea_l):.1f}x / SmFD={np.median(es_l)/np.median(ea_l):.1f}x | "
            f"Root={np.median(rr_l):.2e}({np.percentile(rr_l,90):.2e}) | Fail={n_fail}/{n_seeds} | gamma_cred={np.median(gc_l):.3f}({np.percentile(gc_l,10):.3f})")

    v_bp = np.linspace(-6.0, 6.0, 501); f_bp_true = f_bot(v_bp)
    z_bp_u = np.linspace(-4, 5, 91) + 0.05j; Z_bp_ref = Z_bot_ex(z_bp_u)
    w_ex_bot = 1.095769734841 + 0.183970450743j
    bp_u, bp_r, bp_j, bp_fail = [], [], [], 0
    for s in range(n_seeds):
        rng_s = np.random.default_rng(100 + s)
        f_bp_n = f_bp_true + rng_s.normal(0.0, 2e-3 * np.max(f_bp_true), size=v_bp.shape)
        cma_bp = CMAAALS.from_discrete(v_bp, f_bp_n, J_base=10, reg_lambda=2e-6, enforce_moments=(0, 1, 2), auto_beam_poles=True)
        bp_j.append(cma_bp.J); bp_u.append(np.max(np.abs(cma_bp.Z(z_bp_u, use_schwarz=False) - Z_bp_ref)))
        cand_bp = [w for w in cma_bp.solve_langmuir_matrix(k=0.45) if w.imag > 0.05 and 0.5 < w.real < 2.0]
        if not cand_bp or abs(cand_bp[0] - w_ex_bot) > 0.05:
            bp_fail += 1
        if cand_bp:
            bp_r.append(abs(cand_bp[0] - w_ex_bot))
    log(f"  BoT  sigma= 0.2% (med J={int(np.median(bp_j))}): UHP_Z={np.median(bp_u):.2e}({np.percentile(bp_u,90):.2e}) | Root={np.median(bp_r):.2e}({np.percentile(bp_r,90):.2e}) | Fail={bp_fail}/{n_seeds}")

    # -------------------------------------------------------------------------
    # TABLE III: 1D Relativistic Maxwell-Juttner (Uniform Geometric Grading!)
    # -------------------------------------------------------------------------
    log("\n[TABLE III: 1D RELATIVISTIC MAXWELL-JUTTNER (UNIFORM GEOMETRIC GRADING, ratio<=8)]")
    z_rel_t = np.array([0.0+0.1j, 0.5+0.05j, 0.9+0.02j, 1.05+0.01j, 1.5+0.0j, 0.5-0.15j])
    for mu in [50.0, 5.0, 1.0, 0.2, 0.05]:
        nm = 2.0 * kn(1, mu)
        ft = lambda v, m=mu, n=nm: np.where(np.abs(v)<1.0, np.exp(-m/np.sqrt(np.maximum(1.0-v**2,1e-300)))/n, 0.0)
        ft_c = lambda z, m=mu, n=nm: np.exp(-m/np.sqrt(1.0-z**2))/n
        def ref_rel(zc):
            def integ(u, zs):
                g = np.sqrt(1.0+u**2); v = u/g
                return (np.exp(-mu*g)/nm) / ((v-zs)*(g**3))
            if zc.imag > 0 or (zc.imag == 0 and abs(zc.real) > 1.0):
                rq, _ = quad(lambda u: integ(u, zc).real, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=400)
                iq, _ = quad(lambda u: integ(u, zc).imag, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=400)
                return rq + 1j*iq
            zs = zc.conj()
            rq, _ = quad(lambda u: integ(u, zs).real, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=400)
            iq, _ = quad(lambda u: integ(u, zs).imag, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13, limit=400)
            return (rq - 1j*iq) + 2j*np.pi*ft_c(zc)
        z_ref_r = np.array([ref_rel(zc) for zc in z_rel_t])

        ivs_uni, deltas_uni = build_uniform_graded_panels(mu, max_ratio=8.0)
        pw_r = PiecewiseChebyshevCauchy(ft, ivs_uni, n_cheb=48)
        err_pw = np.max(np.abs(pw_r.Z(z_rel_t, f_c=ft_c) - z_ref_r))

        s_ed = np.geomspace(1e-7*min(1.0, mu**2), 0.5, 80)
        v_in = np.sort(np.unique(np.concatenate([-1.0+s_ed, np.linspace(-0.5,0.5,80), 1.0-s_ed])))
        v_out = np.concatenate([-1.0-np.geomspace(1e-5,50.0,50), 1.0+np.geomspace(1e-5,50.0,50)])
        cma_r = CMAAALS.from_analytic(ft, L=0.8, M_sample=256, tol=1e-12, mmax=70, extra_v=np.concatenate([v_in, v_out]), rcond=1e-12)
        cma_r.f_func = ft_c
        err_cma_r = np.max(np.abs(cma_r.Z(z_rel_t, use_schwarz=True) - z_ref_r))
        log(f"  mu={mu:5.2f} | Uniform-Graded Cheb ({len(ivs_uni):2d} panels, N=48) err={err_pw:.2e} | CM-AAA-LS (J={cma_r.J:2d}) err={err_cma_r:.2e}")
        if mu < 5.0:
            log(f"    -> deltas = {[float(f'{d:.2e}') for d in deltas_uni]}")

    # Independent relativistic dispersion benchmarks at mu = 5.0
    norm_mj5 = 2.0 * kn(1, 5.0)
    mean_gm3, _ = quad(lambda u: np.exp(-5.0 * np.sqrt(1.0 + u**2)) / (norm_mj5 * (1.0 + u**2)**1.5),
                       -np.inf, np.inf, epsabs=1e-14, epsrel=1e-13)
    w0_rel_exact = float(np.sqrt(mean_gm3))
    kc_exact_5 = float(np.sqrt(kn(2, 5.0) / kn(1, 5.0)))

    k_dense = np.linspace(0.25, 2.5, 60)
    w_dense, _ = solve_relativistic_curve(5.0, k_dense)
    diff_lc = w_dense.real - k_dense
    ic = int(np.where(diff_lc[:-1] * diff_lc[1:] <= 0)[0][0])
    kc_num = k_dense[ic] + (0.0 - diff_lc[ic]) * (k_dense[ic+1] - k_dense[ic]) / (diff_lc[ic+1] - diff_lc[ic])

    k_verif = np.array([0.3, 0.5, 1.0, 1.25, 1.5, 2.0, 2.5])
    w_verif, _ = solve_relativistic_curve(5.0, k_verif)
    log(f"\n[FIG 6 RELATIVISTIC BENCHMARKS (mu=5.0)]")
    log(f"  Exact k->0 limit : omega(0)/omega_p = sqrt(<gamma^-3>) = {w0_rel_exact:.8f}")
    log(f"  Exact light-cone : k_c = sqrt(K2(5)/K1(5)) = {kc_exact_5:.8f} | Numerical crossing = {kc_num:.6f}")
    for kv, wv in zip(k_verif, w_verif):
        res_ex = abs(D_rel_exact(kv, wv, mu_rel=5.0))
        log(f"  k={kv:4.2f}: omega={wv.real:.8f}{wv.imag:+.8f}i | v_ph/c={wv.real/kv:.4f} | exact |D|={res_ex:.2e}")

    # -------------------------------------------------------------------------
    # Generate Publication-Grade Figures 1-6 (Okabe-Ito Palette + CM Math)
    # -------------------------------------------------------------------------
    COL_BLUE = "#0072B2"
    COL_RED = "#D55E00"
    COL_GREEN = "#009E73"
    COL_ORANGE = "#E69F00"
    COL_GRAY = "#555555"

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "legend.framealpha": 0.92,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.35,
        "figure.dpi": 200,
    })

    def save_fig(fig, stem):
        fig.tight_layout()
        fig.savefig(f"figures/{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
        fig.savefig(f"figures/{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)

    # --- Fig 1: Adaptive Poles + Residue Extraction ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax1.scatter(cma_m.p.real, cma_m.p.imag, c=COL_BLUE, marker="o", s=45, label=f"Maxwellian ($J={cma_m.J}$)")
    ax1.scatter(cma_b.p.real, cma_b.p.imag, c=COL_RED, marker="^", s=50, label=f"Bump-on-Tail ($J={cma_b.J}$)")
    ax1.axhline(0, color="k", lw=0.8, ls="--")
    ax1.axvline(3.0, color=COL_RED, lw=0.9, ls=":", label=r"Narrow beam $v_d=3.0$")
    ax1.set_xlim(-6, 6); ax1.set_ylim(-3.4, 0.35)
    ax1.set_xlabel(r"$\mathrm{Re}(p_k)$"); ax1.set_ylabel(r"$\mathrm{Im}(p_k)$")
    ax1.set_title("(a) Adaptive LHP Poles of CM-AAA-LS"); ax1.legend(loc="lower left")

    theta = 2.0 * np.pi * np.arange(256) / 256
    u_m = np.exp(1j * theta); g_m = np.zeros(256, dtype=np.complex128); g_m[1:] = f_max(-2.0 / np.tan(0.5 * theta[1:]))
    q_pol, beta_res = aaa_poles_clean(u_m, g_m, tol=1e-13, mmax=80)
    msk = (np.abs(q_pol) > 1.0 + 1e-11) & (np.abs(1.0 - q_pol) > 1e-13)
    p_lh = 2j * (1.0 + q_pol[msk]) / (1.0 - q_pol[msk])
    b_lh = 2j * np.pi * (4j * beta_res[msk]) / ((1.0 - q_pol[msk]) ** 2)
    y_scan = np.linspace(-1.2, 2.0, 45); xr_s = np.linspace(-4, 4, 41)
    err_lh, err_ls, err_sw = [], [], []
    for y in y_scan:
        zt = xr_s + 1j * y; z_ref = Z_ex_m(zt)
        z_lh = sum(b_lh[k] / (zt - p_lh[k]) for k in range(len(p_lh)))
        err_lh.append(np.max(np.abs(z_lh - z_ref)))
        err_ls.append(np.max(np.abs(cma_m.Z(zt, use_schwarz=False) - z_ref)))
        err_sw.append(np.max(np.abs(cma_m.Z(zt, use_schwarz=True) - z_ref)))
    ax2.semilogy(y_scan, err_lh, "s--", ms=3.5, color=COL_ORANGE, label=r"Direct L'Hôpital $n(p)/d'(p)$")
    ax2.semilogy(y_scan, err_ls, "o-", ms=3.5, color=COL_BLUE, label="CM-AAA-LS (pure poles)")
    ax2.semilogy(y_scan, err_sw, "^-", ms=3.5, color=COL_GREEN, label=r"CM-AAA-LS + Schwarz ($\mathrm{Im}<0$)")
    ax2.axvline(0, color="k", lw=0.8, ls="--")
    ax2.set_xlabel(r"$\mathrm{Im}(\zeta)$"); ax2.set_ylabel(r"$\max_x |Z(\zeta) - Z_{\mathrm{exact}}(\zeta)|$")
    ax2.set_title(f"(b) Residue Extraction Accuracy (Maxwellian, $J={cma_m.J}$)"); ax2.set_ylim(1e-15, 2e-3)
    ax2.legend(loc="center right"); save_fig(fig, "fig1_poles_and_ls")

    # --- Fig 2: Convergence Curves ---
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    zt_u4 = (xr[:, None] + 1j * np.array([0.0, 0.05, 0.5, 2.0])[None, :]).ravel()
    ref_m4 = Z_ex_m(zt_u4)
    Ns_m = [16, 24, 32, 48, 64, 96]
    ex_m = [np.max(np.abs(Xie2013GPDF(f_max, N=n, L=2.5).Z(zt_u4) - ref_m4)) for n in Ns_m]
    Js_m, ec_m = [], []
    for t_i in [1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13]:
        cm = CMAAALS.from_analytic(f_max, L=2.0, M_sample=256, tol=t_i)
        Js_m.append(cm.J); ec_m.append(np.max(np.abs(cm.Z(zt_u4) - ref_m4)))
    axes[0,0].semilogy(Ns_m, ex_m, "s--", color=COL_GRAY, label="Xie (2013) ($N$)")
    axes[0,0].semilogy(Js_m, ec_m, "o-", color=COL_BLUE, label="CM-AAA-LS ($J$)")
    axes[0,0].set_title("(a) Maxwellian"); axes[0,0].set_xlabel("Degree ($N$ or $J$)"); axes[0,0].set_ylabel("Max error"); axes[0,0].legend()

    Ns_k = [32, 64, 128, 256, 512]
    ex_k = [np.max(np.abs(Xie2013GPDF(f_k16, N=n, L=2.0).Z(zk_chk) - zk_ref)) for n in Ns_k]
    Js_k, ec_k = [], []
    for t_i in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13]:
        cm = CMAAALS.from_analytic(f_k16, L=2.0, M_sample=400, tol=t_i, extra_v=ev_k, rcond=1e-14)
        Js_k.append(cm.J); ec_k.append(np.max(np.abs(cm.Z(zk_chk) - zk_ref)))
    axes[0,1].loglog(Ns_k, ex_k, "s--", color=COL_GRAY, label="Xie (2013) ($N$)")
    axes[0,1].loglog(Js_k, ec_k, "o-", color=COL_BLUE, label="CM-AAA-LS ($J$)")
    axes[0,1].set_title(r"(b) Heavy-Tailed Non-Integer $\kappa=1.6$"); axes[0,1].set_xlabel("Degree ($N$ or $J$)"); axes[0,1].set_ylabel("Max error"); axes[0,1].legend()

    zt_b4 = np.concatenate([zt_u4, np.linspace(2.0, 4.0, 61) + 0.02j]); ref_b4 = Z_bot_ex(zt_b4)
    Ns_b = [64, 128, 256, 384, 512]
    ex_b = [np.max(np.abs(Xie2013GPDF(f_bot, N=n, L=2.0).Z(zt_b4) - ref_b4)) for n in Ns_b]
    Js_b, ec_b = [], []
    for t_i in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13]:
        cm = CMAAALS.from_analytic(f_bot, L=2.0, M_sample=400, tol=t_i, mmax=100, extra_v=extra_beam)
        Js_b.append(cm.J); ec_b.append(np.max(np.abs(cm.Z(zt_b4) - ref_b4)))
    axes[1,0].semilogy(Ns_b, ex_b, "s--", color=COL_GRAY, label="Xie (2013) ($N$)")
    axes[1,0].semilogy(Js_b, ec_b, "o-", color=COL_RED, label="CM-AAA-LS ($J$)")
    axes[1,0].set_title("(c) Multi-Scale Bump-on-Tail"); axes[1,0].set_xlabel("Degree ($N$ or $J$)"); axes[1,0].set_ylabel("Max error"); axes[1,0].legend()

    Ns_sd = [64, 256, 512, 1024, 2048]
    ex_sd = [np.max(np.abs(Xie2013GPDF(f_sd, N=n, L=1.0).Z(z_sd_chk) - z_sd_ref)) for n in Ns_sd]
    Nc_sd = [16, 24, 32, 48, 64]
    ec_sd = [np.max(np.abs(PiecewiseChebyshevCauchy(lambda v: raw_sd(v)/norm_sd, [(-1.0,0.0),(0.0,1.0)], n_cheb=nc).Z(z_sd_chk) - z_sd_ref)) for nc in Nc_sd]
    axes[1,1].loglog(Ns_sd, ex_sd, "s--", color=COL_GRAY, label="Xie (2013) ($N$)")
    axes[1,1].loglog([2*nc for nc in Nc_sd], ec_sd, "^-", color=COL_GREEN, label="Piecewise Cheb-Cauchy ($2N_c$)")
    axes[1,1].set_title(r"(d) Fusion $\alpha$ Slowing-Down ($v_c=1, v_0=0.3$)")
    axes[1,1].set_xlabel("Total Degrees of Freedom"); axes[1,1].set_ylabel("Max error"); axes[1,1].legend()
    save_fig(fig, "fig2_convergence_comparison")

    # --- Fig 3: Complex-Plane Error Map + Full 2J Residual-Certified Spectrum ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    rel_map_log = np.log10(np.maximum(rel_err_grid, 1e-16))
    cf = ax1.contourf(XX, YY, rel_map_log, levels=np.linspace(-16, -12, 9), cmap="viridis", extend="both")
    plt.colorbar(cf, ax=ax1, label=r"$\log_{10}(|Z_{\mathrm{CM-AAA}} - Z_{\mathrm{exact}}| / \max(1, |Z_{\mathrm{exact}}|))$")
    ax1.axhline(0, color="white", lw=1.0, ls="--")
    ax1.set_xlabel(r"$\mathrm{Re}(\zeta)$"); ax1.set_ylabel(r"$\mathrm{Im}(\zeta)$")
    ax1.set_title(f"(a) Normalized Error Map (Bump-on-Tail, $J={cma_b.J}$)")

    is_inst = (modes_b.imag > 1e-4) & (modes_b.real > 0)
    is_verif_damp = (res_modes_b < 1e-6) & (~is_inst)
    is_other = (~is_inst) & (~is_verif_damp)

    ax2.scatter(modes_b[is_other].real, modes_b[is_other].imag, c="#888888", marker="o", s=30, alpha=0.65,
                label=rf"Pole-arc eigenvalues ($|D_{{\mathrm{{exact}}}}|\geq 10^{{-6}}$, $n={np.sum(is_other)}$)")
    if np.any(is_verif_damp):
        ax2.scatter(modes_b[is_verif_damp].real, modes_b[is_verif_damp].imag, c=COL_BLUE, marker="s", s=52, zorder=4,
                    label=rf"Verified damped roots ($|D_{{\mathrm{{exact}}}}|<10^{{-6}}$, $n={np.sum(is_verif_damp)}$)")
    ax2.scatter([w_inst.real], [w_inst.imag], c=COL_RED, marker="*", s=190, zorder=5,
                label=rf"Unstable root ($|D_{{\mathrm{{exact}}}}|={res_inst:.2e}$)")
    ax2.axhline(0, color="k", lw=0.8, ls="--")

    xlo, xhi = min(-2.0, modes_b.real.min() - 0.25), max(2.0, modes_b.real.max() + 0.25)
    ylo, yhi = min(-1.65, modes_b.imag.min() - 0.12), max(0.58, modes_b.imag.max() + 0.36)
    ax2.set_xlim(xlo, xhi); ax2.set_ylim(ylo, yhi)
    n_vis = int(np.sum((modes_b.real >= xlo) & (modes_b.real <= xhi) & (modes_b.imag >= ylo) & (modes_b.imag <= yhi)))
    assert n_vis == len(modes_b), f"Expected all {len(modes_b)} eigenvalues visible, got {n_vis}!"
    log(f"\n[FIG 3b VISIBILITY ASSERTION] {n_vis}/{len(modes_b)} eigenvalues strictly inside axis limits (PASS).")

    ax2.set_xlabel(r"$\mathrm{Re}(\omega)/\omega_p$"); ax2.set_ylabel(r"$\mathrm{Im}(\omega)/\omega_p$")
    ax2.set_title(f"(b) Full $2J={len(modes_b)}$ Matrix Spectrum ($k=0.45$)")
    ax2.legend(loc="upper left", fontsize=7.8)
    save_fig(fig, "fig3_complex_map_and_spectrum")

    # --- Fig 4: Slowing-Down Cutoff Singularity ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    v_scan = np.linspace(-1.5, 1.5, 301); z_near = v_scan + 1e-6j
    Z_c = cheb_sd.Z(z_near); Z_x = xie_sd.Z(z_near)
    ax1.plot(v_scan, Z_c.real, color=COL_BLUE, lw=1.6, label=r"$\mathrm{Re}(Z)$ (Piecewise Cheb)")
    ax1.plot(v_scan, Z_c.imag, color=COL_RED, lw=1.6, label=r"$\mathrm{Im}(Z)$ (Piecewise Cheb)")
    ax1.axvline(-1.0, color="k", ls=":", lw=0.8); ax1.axvline(1.0, color="k", ls=":", lw=0.8)
    ax1.set_xlabel(r"$\mathrm{Re}(\zeta)$ ($\mathrm{Im}(\zeta)=10^{-6}$)"); ax1.set_ylabel(r"$Z(\zeta)$")
    ax1.set_title(r"(a) Slowing-Down $Z(\zeta)$ Near Real Axis"); ax1.legend(loc="upper right")
    ax2.semilogy(v_scan, np.maximum(np.abs(Z_x - Z_c), 1e-16), color="k", lw=1.2, label="Xie (2013) $N=2048$ error")
    ax2.axvline(-1.0, color=COL_RED, ls=":", lw=0.9, label=r"Cutoff $v=\pm v_c$"); ax2.axvline(1.0, color=COL_RED, ls=":", lw=0.9)
    ax2.set_ylim(1e-5, 6e-1)
    ax2.set_xlabel(r"$\mathrm{Re}(\zeta)$ ($\mathrm{Im}(\zeta)=10^{-6}$)"); ax2.set_ylabel(r"$|Z_{\mathrm{Xie}} - Z_{\mathrm{Cheb}}|$")
    ax2.set_title("(b) Gibbs Ringing of Xie (2013) Near Cutoff"); ax2.legend(loc="upper center")
    save_fig(fig, "fig4_slowing_down_cutoff")

    # --- Fig 5: Noisy PIC Denoising + 50-Seed Credible Continuation Depth ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    rng_f5 = np.random.default_rng(0)
    f_n02 = f_true + rng_f5.normal(0.0, 2e-3 * np.max(f_true), size=v_pic.shape)
    cma_p02 = CMAAALS.from_discrete(v_pic, f_n02, J_base=10, reg_lambda=1e-5, enforce_moments=(0, 1, 2))
    alpha_p = cma_p02.b / (2j * np.pi)
    f_rec = sum(2.0 * (alpha_p[k] / (v_pic - cma_p02.p[k])).real for k in range(cma_p02.J))
    ax1.plot(v_pic[::4], f_n02[::4], ".", ms=3.5, color=COL_GRAY, alpha=0.65, label=r"Noisy PIC sample ($\sigma=0.2\%$)")
    ax1.plot(v_pic, f_true, "k--", lw=1.2, label="Exact distribution")
    ax1.plot(v_pic, f_rec, color=COL_RED, lw=1.5, label=r"Reg-CM-AAA-LS ($J=10$, $\hat{M}_{0,1,2}$)")
    ax1.set_xlim(-5.2, 5.2); ax1.set_ylim(-0.02, 0.48)
    ax1.set_xlabel("$v$"); ax1.set_ylabel("$f(v)$")
    ax1.set_title("(a) Moment-Conserving Denoising of PIC Data"); ax1.legend(loc="upper right", fontsize=8)

    for rel_s, col in [(1e-3, COL_BLUE), (2e-3, COL_ORANGE), (1e-2, COL_RED)]:
        d_mat = depth_curves[rel_s]
        med_c = np.median(d_mat, axis=0)
        p10_c = np.percentile(d_mat, 10, axis=0)
        p90_c = np.percentile(d_mat, 90, axis=0)
        ax2.semilogy(y_depth_grid, med_c, "o-", ms=2.8, color=col, label=rf"$\sigma={rel_s*100:.1f}\%$ (med., P10--P90)")
        ax2.fill_between(y_depth_grid, p10_c, p90_c, color=col, alpha=0.18)
    ax2.axhline(tau_cred, color="k", ls="-.", lw=1.0, label=r"Tolerance $\tau = 10^{-2}$")
    ax2.axvline(0, color="k", ls="--", lw=0.8)
    ax2.axvline(-0.3067, color=COL_GREEN, ls=":", lw=1.2, label=r"Langmuir root $\mathrm{Im}(\zeta)$ ($k=0.5$)")
    ax2.invert_xaxis(); ax2.set_ylim(1.5e-4, 4.0e-1)
    ax2.set_xlabel(r"$\mathrm{Im}(\zeta)$ (into damped LHP $\rightarrow$)")
    ax2.set_ylabel(r"$\max_x |Z_{\mathrm{PIC}}(\zeta) - Z_{\mathrm{exact}}(\zeta)|$")
    ax2.set_title("(b) Credible Continuation Depth (50 Seeds)")
    ax2.legend(loc="upper left", fontsize=7.8)
    save_fig(fig, "fig5_noisy_pic_continuation")

    # --- Fig 6: 1D Relativistic Dispersion with BOTH Exact Analytical Benchmarks ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(k_dense, w_dense.real, color=COL_BLUE, lw=2.0, label=r"$\mathrm{Re}(\omega)/\omega_p$ ($\mu=5.0$)")
    ax1.plot(k_dense, k_dense, "k--", lw=1.0, label=r"Light cone $\omega = kc$")
    ax1.scatter([0.0], [w0_rel_exact], c=COL_RED, marker="D", s=45, zorder=5,
                label=rf"Exact $\omega(0)=\sqrt{{\langle\gamma^{{-3}}\rangle}}={w0_rel_exact:.4f}$")
    ax1.axvline(kc_exact_5, color=COL_GREEN, ls=":", lw=1.2,
                label=rf"Exact $k_c=\sqrt{{K_2/K_1}}={kc_exact_5:.4f}$")
    ax1.set_xlim(-0.08, 2.58); ax1.set_ylim(0.0, 2.65)
    ax1.set_xlabel(r"$kc/\omega_p$"); ax1.set_ylabel(r"$\mathrm{Re}(\omega)/\omega_p$")
    ax1.set_title(r"(a) 1D Relativistic Langmuir Dispersion ($\mu=5.0$)"); ax1.legend(loc="upper left", fontsize=8)

    ax2.plot(k_dense, -w_dense.imag, color=COL_RED, lw=2.0, label=r"$-\mathrm{Im}(\omega)/\omega_p$ (Landau damping)")
    ax2.axvline(kc_exact_5, color=COL_GREEN, ls=":", lw=1.3,
                label=rf"Exact $k_c=\sqrt{{K_2(5)/K_1(5)}}={kc_exact_5:.4f}$")
    ax2.set_xlim(0.2, 2.55); ax2.set_ylim(-0.015, 0.30)
    ax2.set_xlabel(r"$kc/\omega_p$"); ax2.set_ylabel(r"$-\mathrm{Im}(\omega)/\omega_p$")
    ax2.set_title(r"(b) Onset of Subluminal Landau Damping ($\mu=5.0$)"); ax2.legend(loc="upper left", fontsize=8.5)
    save_fig(fig, "fig6_relativistic_juttner")

    # Rewrite report including Fig 3b assertion
    with open("local_benchmark_report_v3.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\nSaved local_benchmark_report_v3.txt and all 6 publication figures in ./figures/ successfully!")


if __name__ == "__main__":
    main()