#!/usr/bin/env python3
"""
================================================================================
Near-Axis Spectral Theory of Effective Ripple in Quasisymmetric Stellarators
  [v4: Publication-Grade PoP Plotting & Complete QH+QA 3D MFS Pipeline]

Key upgrades in v4:
  - Decoupled compute & plot architecture with `--replot` (2s figure iteration)
    saving all computed data to `outputs/paper_plot_data_v4.pkl`.
  - AIP Physics of Plasmas (PoP) publication figure styling: STIX math font,
    inward ticks on all 4 axes, labeled contours on Fig. 2(a), slope callouts
    on Fig. 1(b), shaded destructive-interference region & zoomed linear budget
    window on Fig. 5(c).
  - Upgraded 3D QA benchmark (Exp. 3C): well-conditioned smooth Nfp=2 QA axis
    (a=0.11, |iota0|~0.30, O(1) std(B20)) with fixed spacing-safe Frenet tube
    (R_src=0.14 > dl_phi) and 4-step MFS feedback for clean 3D convergence.

Usage:
  Full publication run:   python run_paper_pipeline_v4.py
  Fast preview run:       python run_paper_pipeline_v4.py --quick
  Instant figure replot:  python run_paper_pipeline_v4.py --replot
================================================================================
"""

import os
import time
import pickle
import argparse
import numpy as np
import sympy as sp
from scipy.interpolate import CubicSpline
from scipy.optimize import root, brentq, least_squares, minimize_scalar
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


class DualLogger:
    def __init__(self, filepath):
        self.fp = open(filepath, "w", encoding="utf-8")

    def log(self, msg=""):
        print(msg, flush=True)
        self.fp.write(msg + "\n")
        self.fp.flush()

    def close(self):
        self.fp.close()


# =============================================================================
# SECTION 1: UNIVERSAL CROSS-MODE BOUNCE-FILTER KERNEL & EXACT ASYMPTOTICS
# =============================================================================
_ALPHA_N, _ALPHA_W = np.polynomial.legendre.leggauss(72)
_ALPHA_N = 0.25 * np.pi * (_ALPHA_N + 1.0)
_ALPHA_W = 0.25 * np.pi * _ALPHA_W

_S_N, _S_W = np.polynomial.legendre.leggauss(72)
_S_N = 0.5 * (_S_N + 1.0)
_S_W = 0.5 * _S_W
_K_N = np.sqrt(1.0 - _S_N**4)
_KDK_W = 2.0 * (_S_N**3) * _S_W

_KM, _AM = _K_N[:, None], _ALPHA_N[None, :]
_SA = np.sin(_AM)
_BASE = 4.0 * (_KM**2) * (np.cos(_AM)**2) / np.sqrt(np.maximum(1.0 - (_KM * _SA)**2, 1e-30))
_I0_K = _BASE @ _ALPHA_W
_U_KA = 2.0 * np.arcsin(np.clip(_KM * _SA, -1.0, 1.0))

_T_N, _T_W = np.polynomial.legendre.leggauss(44)
_T_N = 0.5 * np.pi * _T_N
_T_W = 0.5 * np.pi * _T_W


def C_of_nu(nu):
    return (_BASE * np.cos(nu * _U_KA)) @ _ALPHA_W


def universal_W_cross(nu1, nu2):
    C1 = C_of_nu(nu1)
    C2 = C_of_nu(nu2)
    ratio = np.where(_I0_K > 1e-30, (C1 * C2) / _I0_K, 0.0)
    return float(np.sum(_KDK_W * ratio))


def universal_W(nu):
    return universal_W_cross(nu, nu)


C2_ANALYTICAL = 8.0 * (np.pi**2) / 9.0 - 640.0 / 81.0
C2_QUADRATURE = float(np.sum(_KDK_W * ((_BASE * (_U_KA**2)) @ _ALPHA_W)))
C_INF_ANALYTICAL = 0.5 * np.pi * float(
    np.sum(_KDK_W * np.where(_I0_K > 1e-30, _K_N * np.sqrt(np.maximum(1.0 - _K_N**2, 0.0)) / _I0_K, 0.0))
)

_NU_TAB = np.linspace(0.0, 45.0, 450)
_W_SPLINE = CubicSpline(_NU_TAB, [universal_W(v) for v in _NU_TAB])


def fast_W(nu):
    nu = abs(float(nu))
    return float(_W_SPLINE(nu)) if nu <= 45.0 else universal_W(nu)


def analytical_eps_eff_32_modes(r, nae, modes_list):
    R0, Gg = nae["R0"], nae["G_geom"]
    iN = nae["iota0"] - nae["N_hel"]
    eta_bar, nfp = nae["eta_bar"], nae["nfp"]
    chi_min = 0.0 if eta_bar < 0 else np.pi

    by_n = {}
    for (p, m, n, cmn, smn) in modes_list:
        if n == 0:
            continue
        if n < 0:
            m, n, smn = -m, -n, -smn
        by_n.setdefault(n, []).append((p, m, cmn, smn))

    pref = (9.0 / 8.0) * (R0**2) / (Gg**2 * iN**2) * (abs(eta_bar)**1.5) / np.sqrt(r)
    total = 0.0
    for n, group in by_n.items():
        wn = n * nfp
        Cs = np.zeros_like(_K_N)
        Cc = np.zeros_like(_K_N)
        for (p, m, cmn, smn) in group:
            amp = r**p
            Ck = C_of_nu(m - wn / iN)
            Cs += amp * (cmn * np.cos(m * chi_min) + smn * np.sin(m * chi_min)) * Ck
            Cc += amp * (cmn * np.sin(m * chi_min) - smn * np.cos(m * chi_min)) * Ck
        integrand = np.where(_I0_K > 1e-30, (Cs**2 + Cc**2) / _I0_K, 0.0)
        total += (wn**2) * float(np.sum(_KDK_W * integrand))
    return pref * total


def analytical_eps_eff_b20(r_val, nae2):
    b20_fft = np.fft.rfft(nae2["B20"]) / len(nae2["B20"])
    R0, Gg, iN, eta, nfp = nae2["R0"], nae2["G_geom"], nae2["iota_N"], nae2["eta_bar"], nae2["nfp"]
    pref = (9.0 / 8.0) * (R0**2) / (Gg**2 * iN**2) * (abs(eta)**1.5) * (r_val**3.5)
    tot = 0.0
    for n in range(1, min(14, len(b20_fft))):
        an, bn = 2.0 * b20_fft[n].real, -2.0 * b20_fft[n].imag
        amp2 = an * an + bn * bn
        if amp2 < 1e-24:
            continue
        wn = n * nfp
        tot += (wn**2) * amp2 * fast_W(wn / abs(iN))
    return (pref * tot)**(2.0 / 3.0)


# =============================================================================
# SECTION 2: INDEPENDENT EXACT BOOZER-COORDINATE NEMOV INTEGRATOR
# =============================================================================
def exact_nemov_boozer(r, nae, modes_list, n_wells=60, pts_per_well=80, n_bprime=36):
    R0, Gg = nae["R0"], nae["G_geom"]
    iN = nae["iota0"] - nae["N_hel"]
    eta_bar, nfp = nae["eta_bar"], nae["nfp"]

    chi0 = 0.3712345
    phi_grid = np.linspace(0.0, n_wells * (2.0 * np.pi / abs(iN)), n_wells * pts_per_well + 1)

    def eval_b_dth(phi_arr):
        chi = chi0 + iN * phi_arr
        b = 1.0 + r * eta_bar * np.cos(chi)
        db = -r * eta_bar * np.sin(chi)
        for (p, m, n, cmn, smn) in modes_list:
            arg = m * chi - n * nfp * phi_arr
            b = b + (r**p) * (cmn * np.cos(arg) + smn * np.sin(arg))
            if m != 0:
                db = db + (r**p) * m * (-cmn * np.sin(arg) + smn * np.cos(arg))
        return b, db

    b_grid, _ = eval_b_dth(phi_grid)
    b_min, b_max = float(np.min(b_grid)), float(np.max(b_grid))
    int_ds_B = R0 * float(_trapz(1.0 / b_grid**2, phi_grid))
    bp_n, bp_w = np.polynomial.legendre.leggauss(n_bprime)
    eps_m = 1e-6 * (b_max - b_min)
    bp_a, bp_b = b_min + eps_m, b_max - eps_m
    bp_grid = 0.5 * (bp_b - bp_a) * bp_n + 0.5 * (bp_b + bp_a)
    bp_w = 0.5 * (bp_b - bp_a) * bp_w

    tot = 0.0
    for bp, w_bp in zip(bp_grid, bp_w):
        diff = b_grid - bp
        cidx = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
        roots = []
        for idx in cidx:
            if diff[idx] == 0.0 and idx > 0:
                continue
            try:
                roots.append(brentq(lambda x: eval_b_dth(x)[0] - bp, phi_grid[idx], phi_grid[idx + 1], xtol=1e-13))
            except ValueError:
                pass
        s_h2i = 0.0
        for j in range(len(roots) - 1):
            p1, p2 = roots[j], roots[j + 1]
            if p2 - p1 < 1e-12:
                continue
            pm = 0.5 * (p1 + p2)
            if eval_b_dth(pm)[0] >= bp:
                continue
            dp = 0.5 * (p2 - p1)
            pq = pm + dp * np.sin(_T_N)
            jq = dp * np.cos(_T_N) * _T_W
            bq, dbq = eval_b_dth(pq)
            sq = np.sqrt(np.maximum(bp - bq, 0.0))
            Ij = np.sum(jq * (R0 / bq**2) * (sq / np.sqrt(bp)))
            Hj = (1.0 / bp) * np.sum(jq * sq * (4.0 / bq - 1.0 / bp) * (-R0 * dbq / bq**2))
            if Ij > 1e-30:
                s_h2i += (Hj**2) / Ij
        tot += w_bp * s_h2i

    return (np.pi * R0**2 / (8.0 * np.sqrt(2.0))) * (tot / (int_ds_B * (r * Gg)**2))


# =============================================================================
# SECTION 3: AUTOMATED SYMPY -> NUMPY 2ND-ORDER VACUUM GARREN-BOOZER COMPILER
# =============================================================================
def compile_sympy_nae2():
    r, chi, phi = sp.symbols("r chi phi", real=True)
    R0_s, iotaN_s, eta_s = sp.symbols("R0 iota_N eta", real=True, nonzero=True)
    B2c_s, B2s_s = sp.symbols("B2c B2s", real=True)
    kap, tau, sig = sp.Function("kap")(phi), sp.Function("tau")(phi), sp.Function("sig")(phi)
    X20, X2c, X2s = sp.Function("X20")(phi), sp.Function("X2c")(phi), sp.Function("X2s")(phi)
    Y20, Y2c, Y2s = sp.Function("Y20")(phi), sp.Function("Y2c")(phi), sp.Function("Y2s")(phi)
    Z20, Z2c, Z2s = sp.Function("Z20")(phi), sp.Function("Z2c")(phi), sp.Function("Z2s")(phi)
    B20 = sp.Function("B20")(phi)

    z = sp.Symbol("z")
    def f_coeffs(expr, max_m=2):
        ex = sp.expand(expr.rewrite(sp.exp).subs(sp.exp(sp.I * chi), z).subs(sp.exp(-sp.I * chi), 1 / z))
        res = {"0": sp.cancel(ex.coeff(z, 0))}
        for m in range(1, max_m + 1):
            cp, cm = ex.coeff(z, m), ex.coeff(z, -m)
            res[f"{m}c"] = sp.cancel(cp + cm)
            res[f"{m}s"] = sp.cancel(sp.I * (cp - cm))
        return res

    X = r * (eta_s / kap) * sp.cos(chi) + r**2 * (X20 + X2c * sp.cos(2 * chi) + X2s * sp.sin(2 * chi))
    Y = r * (kap / eta_s) * (sig * sp.cos(chi) + sp.sin(chi)) + r**2 * (Y20 + Y2c * sp.cos(2 * chi) + Y2s * sp.sin(2 * chi))
    Z = r**2 * (Z20 + Z2c * sp.cos(2 * chi) + Z2s * sp.sin(2 * chi))
    inv_b2 = sp.series(1 / (1 + r * eta_s * sp.cos(chi) + r**2 * (B20 + B2c_s * sp.cos(2 * chi) + B2s_s * sp.sin(2 * chi)))**2, r, 0, 3).removeO()

    er = (sp.diff(Z, r), sp.diff(X, r), sp.diff(Y, r))
    echi = (sp.diff(Z, chi), sp.diff(X, chi), sp.diff(Y, chi))
    ephi = (R0_s + sp.diff(Z, phi) - R0_s * kap * X,
            sp.diff(X, phi) + R0_s * kap * Z - R0_s * tau * Y,
            sp.diff(Y, phi) + R0_s * tau * X)
    V = (ephi[0] + iotaN_s * echi[0], ephi[1] + iotaN_s * echi[1], ephi[2] + iotaN_s * echi[2])
    dot = lambda u, v: u[0] * v[0] + u[1] * v[1] + u[2] * v[2]
    det3 = lambda a, b, c: (a[0] * (b[1] * c[2] - b[2] * c[1])
                          - a[1] * (b[0] * c[2] - b[2] * c[0])
                          + a[2] * (b[0] * c[1] - b[1] * c[0]))

    eq1 = sp.series(dot(V, er), r, 0, 3).removeO()
    eq2 = sp.series(dot(V, echi), r, 0, 4).removeO()
    eq3 = sp.series(dot(V, ephi) - R0_s**2 * inv_b2, r, 0, 3).removeO()
    eq4 = sp.series(det3(er, echi, ephi) - R0_s * r * inv_b2, r, 0, 3).removeO()
    eq_curl = sp.series(sp.diff(dot(V, er), chi) - sp.diff(dot(V, echi), r), r, 0, 3).removeO()

    sol_Z = sp.solve([f_coeffs(eq1.coeff(r, 1), 2)["0"],
                      f_coeffs(eq2.coeff(r, 2), 2)["2c"],
                      f_coeffs(eq2.coeff(r, 2), 2)["2s"]], [Z20, Z2c, Z2s])
    eq3_r2 = f_coeffs(eq3.coeff(r, 2), 2)
    sol_X2B = sp.solve([eq3_r2["0"], eq3_r2["2c"], eq3_r2["2s"]], [B20, X2c, X2s])
    eq4_r2 = f_coeffs(eq4.coeff(r, 2), 2)
    sol_Y2 = sp.solve([eq4_r2["1c"], eq4_r2["1s"]], [Y2c, Y2s])
    eqc_r2 = f_coeffs(eq_curl.coeff(r, 2), 2)
    e1c = sp.expand(eqc_r2["1c"].subs(sol_Y2).doit())
    e1s = sp.expand(eqc_r2["1s"].subs(sol_Y2).doit())

    dkap_s, dsig_s, dZ20_s, dZ2c_s, dZ2s_s, dX2c_s, dX2s_s = sp.symbols("dkap dsig dZ20 dZ2c dZ2s dX2c dX2s")
    kap_s, tau_s, sig_s = sp.symbols("kap tau sig")
    Z20_s, Z2c_s, Z2s_s, X2c_s, X2s_s = sp.symbols("Z20 Z2c Z2s X2c X2s")
    X20_s, Y20_s, dX20_s, dY20_s = sp.symbols("X20 Y20 dX20 dY20")
    rmap = {
        sp.diff(kap, phi): dkap_s, sp.diff(sig, phi): dsig_s,
        sp.diff(Z20, phi): dZ20_s, sp.diff(Z2c, phi): dZ2c_s, sp.diff(Z2s, phi): dZ2s_s,
        sp.diff(X2c, phi): dX2c_s, sp.diff(X2s, phi): dX2s_s,
        sp.diff(X20, phi): dX20_s, sp.diff(Y20, phi): dY20_s,
        kap: kap_s, tau: tau_s, sig: sig_s, Z20: Z20_s, Z2c: Z2c_s, Z2s: Z2s_s,
        X2c: X2c_s, X2s: X2s_s, X20: X20_s, Y20: Y20_s,
    }
    e1c_s, e1s_s = sp.expand(e1c.xreplace(rmap)), sp.expand(e1s.xreplace(rmap))
    A11, A12, C11, C12 = e1c_s.coeff(dX20_s), e1c_s.coeff(dY20_s), e1c_s.coeff(X20_s), e1c_s.coeff(Y20_s)
    R1 = sp.simplify(e1c_s.subs({dX20_s: 0, dY20_s: 0, X20_s: 0, Y20_s: 0}))
    A21, A22, C21, C22 = e1s_s.coeff(dX20_s), e1s_s.coeff(dY20_s), e1s_s.coeff(X20_s), e1s_s.coeff(Y20_s)
    R2 = sp.simplify(e1s_s.subs({dX20_s: 0, dY20_s: 0, X20_s: 0, Y20_s: 0}))

    f_Z2 = sp.lambdify((R0_s, iotaN_s, eta_s, kap_s, dkap_s, sig_s, dsig_s),
                       [sol_Z[Z20].xreplace(rmap), sol_Z[Z2c].xreplace(rmap), sol_Z[Z2s].xreplace(rmap)], "numpy")
    aX = (R0_s, iotaN_s, eta_s, B2c_s, B2s_s, kap_s, dkap_s, tau_s, sig_s, dsig_s,
          Z20_s, Z2c_s, Z2s_s, dZ20_s, dZ2c_s, dZ2s_s)
    f_X2cs = sp.lambdify(aX, [sol_X2B[X2c].xreplace(rmap), sol_X2B[X2s].xreplace(rmap)], "numpy")
    f_B20 = sp.lambdify(aX + (X20_s,), sol_X2B[B20].xreplace(rmap), "numpy")
    f_ODE = sp.lambdify((R0_s, iotaN_s, eta_s, kap_s, dkap_s, tau_s, sig_s, dsig_s,
                         Z20_s, Z2c_s, Z2s_s, X2c_s, X2s_s, dX2c_s, dX2s_s),
                        [A11, A12, C11, C12, R1, A21, A22, C21, C22, R2], "numpy")
    f_Y2cs = sp.lambdify((R0_s, iotaN_s, eta_s, kap_s, sig_s, X20_s, Y20_s, X2c_s, X2s_s),
                         [sol_Y2[Y2c].xreplace(rmap), sol_Y2[Y2s].xreplace(rmap)], "numpy")

    tau_c = -iotaN_s * (eta_s**4 + 1) / (2 * eta_s**2)
    csubs = {
        R0_s: 1, kap_s: 1, tau_s: tau_c, sig_s: 0, B2s_s: 0,
        dkap_s: 0, dsig_s: 0, dZ20_s: 0, dZ2c_s: 0, dZ2s_s: 0,
        dX2c_s: 0, dX2s_s: 0, dX20_s: 0, dY20_s: 0,
    }
    z_c = {Z20_s: sp.simplify(sol_Z[Z20].xreplace(rmap).subs(csubs)),
           Z2c_s: sp.simplify(sol_Z[Z2c].xreplace(rmap).subs(csubs)),
           Z2s_s: sp.simplify(sol_Z[Z2s].xreplace(rmap).subs(csubs))}
    x_c = {X2c_s: sp.simplify(sol_X2B[X2c].xreplace(rmap).subs(csubs).subs(z_c)),
           X2s_s: sp.simplify(sol_X2B[X2s].xreplace(rmap).subs(csubs).subs(z_c))}
    sxy = sp.solve([e1c_s.subs(csubs).subs(z_c).subs(x_c),
                    e1s_s.subs(csubs).subs(z_c).subs(x_c)], [X20_s, Y20_s])
    B20_const = sp.simplify(sol_X2B[B20].xreplace(rmap).subs(csubs).subs(z_c).subs(x_c).subs(sxy))
    b2c_coeff = sp.simplify(sp.diff(B20_const, B2c_s))
    return f_Z2, f_X2cs, f_B20, f_ODE, f_Y2cs, b2c_coeff


_D_CACHE = {}
def get_D(nphi, nfp):
    key = (nphi, nfp)
    if key not in _D_CACHE:
        kf = np.fft.fftfreq(nphi, d=1.0 / nphi) * nfp
        dp = lambda a: np.fft.ifft(1j * kf * np.fft.fft(a)).real
        _D_CACHE[key] = np.column_stack([dp(np.eye(nphi)[j]) for j in range(nphi)])
    return _D_CACHE[key]


def make_nae2_solver(kernels):
    f_Z2, f_X2cs, f_B20, f_ODE, f_Y2cs = kernels

    def solve_nae2(R_cos, Z_sin, nfp, eta_bar, B2c=0.0, B2s=0.0, N_hel=0, nphi=65, nd=4096):
        vp = np.linspace(0, 2 * np.pi / nfp, nd, endpoint=False)
        R = np.zeros_like(vp); dR = np.zeros_like(vp)
        Z = np.zeros_like(vp); dZ = np.zeros_like(vp)
        for n, rc in enumerate(R_cos):
            if rc != 0:
                R += rc * np.cos(n * nfp * vp)
                dR += -rc * n * nfp * np.sin(n * nfp * vp)
        for n, zs in enumerate(Z_sin):
            if zs != 0:
                Z += zs * np.sin(n * nfp * vp)
                dZ += zs * n * nfp * np.cos(n * nfp * vp)
        dl = np.sqrt(dR**2 + R**2 + dZ**2)
        kf_d = np.fft.fftfreq(nd, d=1.0 / nd) * nfp
        dl_fft = np.fft.fft(dl)
        L_fp = float(dl_fft[0].real * (2 * np.pi / (nfp * nd)))
        L_tot = nfp * L_fp
        R0 = L_tot / (2 * np.pi)
        int_osc_fft = np.zeros_like(dl_fft)
        int_osc_fft[1:] = dl_fft[1:] / (1j * kf_d[1:])
        l_osc = np.fft.ifft(int_osc_fft).real
        l_osc -= l_osc[0]
        lc = (L_fp / (2 * np.pi / nfp)) * vp + l_osc

        vp_of_phi = CubicSpline(np.append(lc, L_fp) * (2 * np.pi / L_tot), np.append(vp, 2 * np.pi / nfp))
        phi_g = np.linspace(0, 2 * np.pi / nfp, nphi, endpoint=False)
        vp_g = vp_of_phi(phi_g)
        Rg = sum(rc * np.cos(n * nfp * vp_g) for n, rc in enumerate(R_cos))
        Zg = sum(zs * np.sin(n * nfp * vp_g) for n, zs in enumerate(Z_sin))

        Dm = get_D(nphi, nfp)
        dp = lambda a: Dm @ a
        dR_p, dZ_p, dvp_p = dp(Rg), dp(Zg), dp(vp_g - phi_g) + 1.0
        tR, tvp, tZ = dR_p / R0, (Rg * dvp_p) / R0, dZ_p / R0
        dv = lambda a, b, c: (dp(a) - b * dvp_p, dp(b) + a * dvp_p, dp(c))
        dtR, dtvp, dtZ = dv(tR, tvp, tZ)
        kg = np.sqrt(dtR**2 + dtvp**2 + dtZ**2) / R0
        if np.min(kg) < 0.08:
            return None
        nR, nvp, nZ = dtR / (R0 * kg), dtvp / (R0 * kg), dtZ / (R0 * kg)
        bR, bvp, bZ = tvp * nZ - tZ * nvp, tZ * nR - tR * nZ, tR * nvp - tvp * nR
        dnR, dnvp, dnZ = dv(nR, nvp, nZ)
        tg = (dnR * bR + dnvp * bvp + dnZ * bZ) / R0

        def ric(x):
            s = np.concatenate([[0.0], x[:-1]])
            iot = x[-1]
            return dp(s) + (iot - N_hel) * ((eta_bar / kg)**4 + 1.0 + s**2) + 2.0 * R0 * (eta_bar / kg)**2 * tg

        x0 = np.zeros(nphi)
        x0[-1] = N_hel - np.mean(R0 * tg)
        sol = root(ric, x0, method="hybr", tol=1e-13)
        if not sol.success:
            return None
        sg = np.concatenate([[0.0], sol.x[:-1]])
        iota0 = float(sol.x[-1])
        iN = iota0 - N_hel
        if abs(iN) < 0.08:
            return None
        dkg, dsg = dp(kg), dp(sg)

        Z20g, Z2cg, Z2sg = f_Z2(R0, iN, eta_bar, kg, dkg, sg, dsg)
        dZ20g, dZ2cg, dZ2sg = dp(Z20g), dp(Z2cg), dp(Z2sg)
        X2cg, X2sg = f_X2cs(R0, iN, eta_bar, B2c, B2s, kg, dkg, tg, sg, dsg,
                            Z20g, Z2cg, Z2sg, dZ20g, dZ2cg, dZ2sg)
        dX2cg, dX2sg = dp(X2cg), dp(X2sg)
        a11, a12, c11, c12, r1, a21, a22, c21, c22, r2 = f_ODE(
            R0, iN, eta_bar, kg, dkg, tg, sg, dsg, Z20g, Z2cg, Z2sg, X2cg, X2sg, dX2cg, dX2sg
        )
        dg = lambda v: np.diag(np.broadcast_to(v, (nphi,)))
        M = np.block([[dg(a11) @ Dm + dg(c11), dg(a12) @ Dm + dg(c12)],
                      [dg(a21) @ Dm + dg(c21), dg(a22) @ Dm + dg(c22)]])
        try:
            XY = np.linalg.solve(M, -np.concatenate([np.broadcast_to(r1, (nphi,)), np.broadcast_to(r2, (nphi,))]))
        except np.linalg.LinAlgError:
            return None
        X20g, Y20g = XY[:nphi], XY[nphi:]
        Y2cg, Y2sg = f_Y2cs(R0, iN, eta_bar, kg, sg, X20g, Y20g, X2cg, X2sg)
        B20g = f_B20(R0, iN, eta_bar, B2c, B2s, kg, dkg, tg, sg, dsg,
                     Z20g, Z2cg, Z2sg, dZ20g, dZ2cg, dZ2sg, X20g)

        cg = np.linspace(0, 2 * np.pi, 96, endpoint=False)[:, None]
        Gg = float(np.mean(np.sqrt((eta_bar / kg[None, :])**2 * np.sin(cg)**2
                   + (kg[None, :] / eta_bar)**2 * (np.cos(cg) - sg[None, :] * np.sin(cg))**2)))
        p_el = (eta_bar / kg)**2 + (kg / eta_bar)**2 * (1.0 + sg**2)
        elong = float(np.max(0.5 * (p_el + np.sqrt(np.maximum(p_el**2 - 4.0, 0.0)))))

        c0, s0 = np.cos(vp_g), np.sin(vp_g)
        c2c = lambda vR, vvp, vZ: np.vstack([vR * c0 - vvp * s0, vR * s0 + vvp * c0, vZ])

        return {
            "R0": R0, "L": L_tot, "nfp": nfp, "N_hel": N_hel, "eta_bar": eta_bar,
            "iota0": iota0, "iota_N": iN, "G_geom": Gg, "elong": elong,
            "phi": phi_g, "vp": vp_g, "R_ax": Rg, "Z_ax": Zg, "kap": kg, "tau": tg, "sig": sg,
            "B2c": B2c, "B2s": B2s, "B20": B20g,
            "X20": X20g, "X2c": X2cg, "X2s": X2sg,
            "Y20": Y20g, "Y2c": Y2cg, "Y2s": Y2sg,
            "Z20": Z20g, "Z2c": Z2cg, "Z2s": Z2sg,
            "t_cyl": (tR, tvp, tZ), "n_cyl": (nR, nvp, nZ), "b_cyl": (bR, bvp, bZ),
            "r0_cart": c2c(Rg, np.zeros_like(Rg), Zg),
            "t_cart": c2c(tR, tvp, tZ), "n_cart": c2c(nR, nvp, nZ), "b_cart": c2c(bR, bvp, bZ),
        }

    return solve_nae2


# =============================================================================
# SECTION 4: 3D MFS VACUUM SOLVER, DOP853 POINCARE NORMAL & 3D BOOZER FFT
# =============================================================================
def build_surface_evaluators(nae2):
    nfp = nae2["nfp"]
    p_ext = np.append(nae2["phi"], 2 * np.pi / nfp)
    mk = lambda a: CubicSpline(p_ext, np.append(a, a[0]), bc_type="periodic")
    cs = {k: mk(nae2[k]) for k in ["R_ax", "Z_ax", "kap", "sig", "X20", "X2c", "X2s",
                                   "Y20", "Y2c", "Y2s", "Z20", "Z2c", "Z2s"]}
    cs["dvp"] = mk(nae2["vp"] - nae2["phi"])
    for nm in ["t_cyl", "n_cyl", "b_cyl"]:
        cs[nm] = tuple(mk(a) for a in nae2[nm])
    eta = nae2["eta_bar"]

    def ev_raw(rv, cq, pq):
        p = np.mod(pq, 2 * np.pi / nfp)
        vpq = pq + cs["dvp"](p)
        c, s = np.cos(vpq), np.sin(vpq)
        vec = lambda nm: np.stack([cs[nm][0](p) * c - cs[nm][1](p) * s,
                                   cs[nm][0](p) * s + cs[nm][1](p) * c,
                                   cs[nm][2](p)], axis=-1)
        r0 = np.stack([cs["R_ax"](p) * c, cs["R_ax"](p) * s, cs["Z_ax"](p)], axis=-1)
        kv, sv = cs["kap"](p), cs["sig"](p)
        X = rv * (eta / kv) * np.cos(cq) + (rv**2) * (cs["X20"](p) + cs["X2c"](p) * np.cos(2 * cq) + cs["X2s"](p) * np.sin(2 * cq))
        Y = rv * (kv / eta) * (sv * np.cos(cq) + np.sin(cq)) + (rv**2) * (cs["Y20"](p) + cs["Y2c"](p) * np.cos(2 * cq) + cs["Y2s"](p) * np.sin(2 * cq))
        Z = (rv**2) * (cs["Z20"](p) + cs["Z2c"](p) * np.cos(2 * cq) + cs["Z2s"](p) * np.sin(2 * cq))
        return r0 + X[..., None] * vec("n_cyl") + Y[..., None] * vec("b_cyl") + Z[..., None] * vec("t_cyl")

    def ev_tube(R_src, cq, pq):
        p = np.mod(pq, 2 * np.pi / nfp)
        vpq = pq + cs["dvp"](p)
        c, s = np.cos(vpq), np.sin(vpq)
        vec = lambda nm: np.stack([cs[nm][0](p) * c - cs[nm][1](p) * s,
                                   cs[nm][0](p) * s + cs[nm][1](p) * c,
                                   cs[nm][2](p)], axis=-1)
        r0 = np.stack([cs["R_ax"](p) * c, cs["R_ax"](p) * s, cs["Z_ax"](p)], axis=-1)
        return r0 + R_src * (np.cos(cq)[..., None] * vec("n_cyl") + np.sin(cq)[..., None] * vec("b_cyl"))

    return ev_raw, ev_tube


def solve_3d_mfs(nae2, r_b, R_src=0.11, mode="feedback", n_iter=3,
                 nc_b=24, np_b=48, nc_s=20, np_s=44, reg=1e-10):
    ev_r, ev_t = build_surface_evaluators(nae2)
    nfp, G0_f = nae2["nfp"], nae2["R0"]
    phi_g = nae2["phi"]
    p_ext = np.append(phi_g, 2 * np.pi / nfp)

    if mode == "ana_area":
        alpha_area = 2.0 * (nae2["X2c"] * nae2["Y2s"] - nae2["X2s"] * nae2["Y2c"])
        scale_g = 1.0 / np.sqrt(np.maximum(1.0 + (r_b**2) * alpha_area, 0.2))
        n_loops = 1
    elif mode == "raw":
        scale_g = np.ones_like(phi_g)
        n_loops = 1
    else:
        scale_g = np.ones_like(phi_g)
        n_loops = n_iter

    CC, PP = np.meshgrid(np.linspace(0, 2 * np.pi, nc_b, endpoint=False),
                         np.linspace(0, 2 * np.pi / nfp, np_b, endpoint=False), indexing="ij")
    CCs, PPs = np.meshgrid(np.linspace(0, 2 * np.pi, nc_s, endpoint=False) + np.pi / nc_s,
                           np.linspace(0, 2 * np.pi / nfp, np_s, endpoint=False) + np.pi / (nfp * np_s), indexing="ij")
    src_1fp = ev_t(R_src, CCs, PPs).reshape(-1, 3)
    src_all = np.stack([
        src_1fp @ np.array([[np.cos(2 * np.pi * p / nfp), np.sin(2 * np.pi * p / nfp), 0],
                            [-np.sin(2 * np.pi * p / nfp), np.cos(2 * np.pi * p / nfp), 0],
                            [0, 0, 1]])
        for p in range(nfp)
    ], axis=0)
    sf = src_all.reshape(-1, 3)
    sx, sy, sz = sf[:, 0].copy(), sf[:, 1].copy(), sf[:, 2].copy()

    for it in range(n_loops):
        cs_sc = CubicSpline(p_ext, np.append(scale_g, scale_g[0]), bc_type="periodic")
        def ev_sc(rv, cq, pq, _cs=cs_sc):
            r0 = ev_r(0.0, cq, pq)
            sc = _cs(np.mod(pq, 2 * np.pi / nfp))
            return r0 + sc[..., None] * (ev_r(rv, cq, pq) - r0)

        pts_b = ev_sc(r_b, CC, PP)
        eps = 1e-6
        nrm_b = np.cross((ev_sc(r_b, CC + eps, PP) - ev_sc(r_b, CC - eps, PP)) / (2 * eps),
                         (ev_sc(r_b, CC, PP + eps) - ev_sc(r_b, CC, PP - eps)) / (2 * eps))
        nrm_b /= np.linalg.norm(nrm_b, axis=-1, keepdims=True)
        if np.mean(np.sum(nrm_b * (pts_b - ev_r(0.0, CC, PP)), axis=-1)) < 0:
            nrm_b = -nrm_b
        pb, nb = pts_b.reshape(-1, 3), nrm_b.reshape(-1, 3)
        R2b = pb[:, 0]**2 + pb[:, 1]**2
        rhs = -np.sum(nb * (G0_f * np.stack([-pb[:, 1] / R2b, pb[:, 0] / R2b, np.zeros(len(pb))], axis=-1)), axis=-1)

        A = np.zeros((len(pb), len(src_1fp)))
        for p in range(nfp):
            df = pb[:, None, :] - src_all[p][None, :, :]
            A += -np.sum(nb[:, None, :] * df, axis=-1) / (np.sum(df**2, axis=-1)**1.5)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        q1 = Vt.T @ ((s / (s**2 + reg**2)) * (U.T @ rhs))
        rms_e = float(np.sqrt(np.mean((A @ q1 - rhs)**2)))
        max_e = float(np.max(np.abs(A @ q1 - rhs)))
        qf = np.tile(q1, nfp)

        def B_gB(x, _qf=qf):
            xx, yy, zz = x[0], x[1], x[2]
            R2 = xx * xx + yy * yy
            iR2 = 1.0 / R2
            GR4 = G0_f * iR2 * iR2
            dx, dy, dz = xx - sx, yy - sy, zz - sz
            r2 = dx * dx + dy * dy + dz * dz
            ir3 = 1.0 / (r2 * np.sqrt(r2))
            q3 = _qf * ir3
            q5 = 3.0 * q3 / r2
            sq3 = np.sum(q3)
            Bx = -G0_f * yy * iR2 - np.dot(q3, dx)
            By = G0_f * xx * iR2 - np.dot(q3, dy)
            Bz = -np.dot(q3, dz)
            q5x, q5y, q5z = q5 * dx, q5 * dy, q5 * dz
            gxx = 2 * GR4 * xx * yy + np.dot(q5x, dx) - sq3
            gyy = -2 * GR4 * xx * yy + np.dot(q5y, dy) - sq3
            gzz = np.dot(q5z, dz) - sq3
            gxy = GR4 * (yy * yy - xx * xx) + np.dot(q5x, dy)
            gxz = np.dot(q5x, dz)
            gyz = np.dot(q5y, dz)
            return np.array([Bx, By, Bz]), np.array([[gxx, gxy, gxz], [gxy, gyy, gyz], [gxz, gyz, gzz]])

        bax = np.array([np.linalg.norm(B_gB(ev_r(0.0, 0.0, p))[0]) for p in phi_g])
        bax_v = float((np.max(bax) - np.min(bax)) / np.mean(bax))
        if mode == "feedback" and it < n_loops - 1:
            scale_g = scale_g * np.sqrt(bax / np.mean(bax))

    return {"B_gB": B_gB, "ev_sc": ev_sc, "ev_raw": ev_r, "rms_Bn": rms_e, "max_Bn": max_e,
            "bax": bax, "bax_var": bax_v, "G0": G0_f}


def reconstruct_poincare_normal(mfs, nae2, x0_in_phi0, n_fp_transits=60, n_harm=6):
    """Exact 8th-order DOP853 dense_output + brentq Poincare normal (zero sagitta error)."""
    B_gB = mfs["B_gB"]
    nfp, R0 = nae2["nfp"], nae2["R0"]
    fp_ang = 2.0 * np.pi / nfp
    L_tot = n_fp_transits * (2.0 * np.pi * R0 / nfp)

    def rhs_x(s, x):
        B, _ = B_gB(x)
        return B / np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2])

    sol = solve_ivp(rhs_x, (0.0, L_tot), x0_in_phi0, method="DOP853", rtol=1e-10, atol=1e-11, dense_output=True)
    ts, Xt = sol.t, sol.y.T
    phi_c = np.unwrap(np.arctan2(Xt[:, 1], Xt[:, 0]))
    k0, k1 = int(np.ceil(phi_c[0] / fp_ang)), int(np.floor(phi_c[-1] / fp_ang))
    Rp, Zp = [np.hypot(x0_in_phi0[0], x0_in_phi0[1])], [x0_in_phi0[2]]
    for k in range(k0, k1 + 1):
        targ = k * fp_ang
        idx = np.searchsorted(phi_c, targ) - 1
        if 0 <= idx < len(phi_c) - 1:
            p_base = phi_c[idx]
            try:
                t_hit = brentq(
                    lambda tq: p_base + np.angle(np.exp(1j * (np.arctan2(sol.sol(tq)[1], sol.sol(tq)[0]) - p_base))) - targ,
                    ts[idx], ts[idx + 1], xtol=1e-12, rtol=1e-12
                )
                pt = sol.sol(t_hit)
                Rp.append(np.hypot(pt[0], pt[1]))
                Zp.append(pt[2])
            except ValueError:
                pass
    Rp, Zp = np.array(Rp), np.array(Zp)
    Rc, Zc = float(np.mean(Rp)), float(np.mean(Zp))
    th = np.arctan2(Zp - Zc, Rp - Rc)

    cols = [np.ones_like(th)]
    for m in range(1, n_harm + 1):
        cols.append(np.cos(m * th))
        cols.append(np.sin(m * th))
    F = np.column_stack(cols)
    cR, _, _, _ = np.linalg.lstsq(F, Rp, rcond=None)
    cZ, _, _, _ = np.linalg.lstsq(F, Zp, rcond=None)
    fit_rms = float(np.sqrt(np.mean((F @ cR - Rp)**2 + (F @ cZ - Zp)**2)))

    th0 = th[0]
    dR = sum(m * (-cR[2 * m - 1] * np.sin(m * th0) + cR[2 * m] * np.cos(m * th0)) for m in range(1, n_harm + 1))
    dZ = sum(m * (-cZ[2 * m - 1] * np.sin(m * th0) + cZ[2 * m] * np.cos(m * th0)) for m in range(1, n_harm + 1))
    t_poinc = np.array([dR, 0.0, dZ])
    B0v, _ = B_gB(x0_in_phi0)
    P0_exact = np.cross(t_poinc, B0v)
    P0_exact /= np.linalg.norm(P0_exact)
    return P0_exact, fit_rms


def real_space_nemov_mfs(mfs, nae2, r_eval, n_wells=28, n_bprime=28,
                         chi0=0.0, use_poincare_normal=True, n_poinc_transits=60):
    B_gB, ev_sc = mfs["B_gB"], mfs["ev_sc"]
    R0, iN = nae2["R0"], nae2["iota_N"]
    x0 = ev_sc(r_eval, chi0, 0.0)
    B0v, _ = B_gB(x0)
    b0h = B0v / np.linalg.norm(B0v)

    P0_nae = np.cross((ev_sc(r_eval, chi0 + 1e-6, 0.0) - ev_sc(r_eval, chi0 - 1e-6, 0.0)) / 2e-6,
                      (ev_sc(r_eval, chi0, 1e-6) - ev_sc(r_eval, chi0, -1e-6)) / 2e-6)
    P0_nae = P0_nae - np.dot(P0_nae, b0h) * b0h
    P0_nae /= np.linalg.norm(P0_nae)

    p_angle_deg = 0.0
    if use_poincare_normal and abs(x0[1]) < 1e-10:
        P0, _ = reconstruct_poincare_normal(mfs, nae2, x0, n_fp_transits=n_poinc_transits)
        cos_ang = np.clip(abs(np.dot(P0, P0_nae)), 0.0, 1.0)
        p_angle_deg = float(np.degrees(np.arccos(cos_ang)))
    else:
        P0 = P0_nae

    L_s = n_wells * (2 * np.pi * R0 / abs(iN))
    n_eval = n_wells * 48 + 1
    s_grid = np.linspace(0.0, L_s, n_eval)

    def rhs(s, y):
        B, gB = B_gB(y[:3])
        invB = 1.0 / np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2])
        return np.concatenate([B * invB, -(gB @ y[3:]) * invB])

    sol = solve_ivp(rhs, (0.0, L_s), np.concatenate([x0, P0]), t_eval=s_grid,
                    method="RK45", rtol=1e-9, atol=1e-10)
    assert sol.success, f"ODE failed: {sol.message}"
    Xt, Pt = sol.y[:3].T, sol.y[3:].T

    Barr, Parr, PkG = np.empty(n_eval), np.empty(n_eval), np.empty(n_eval)
    bdotp_max = 0.0
    for i in range(n_eval):
        B, gB = B_gB(Xt[i])
        Bm = np.linalg.norm(B); bh = B / Bm; gBm = gB @ bh
        P = Pt[i]; Pm = np.linalg.norm(P)
        Barr[i], Parr[i] = Bm, Pm
        PkG[i] = np.dot(np.cross(bh, gBm), P) / Bm
        bdotp_max = max(bdotp_max, abs(np.dot(bh, P)) / Pm)

    ds = s_grid[1] - s_grid[0]
    phi_B = np.concatenate([[0.0], np.cumsum(0.5 * (Barr[:-1] + Barr[1:])) * (ds / mfs["G0"])])

    Bref = float(np.mean(Barr))
    barr = Barr / Bref
    cs_b = CubicSpline(s_grid, barr)
    cs_iB = CubicSpline(s_grid, 1.0 / Barr)
    cs_Pk = CubicSpline(s_grid, PkG / Barr)
    int_dsB = float(_trapz(1.0 / Barr, s_grid))
    gpsi_avg = float(_trapz(Parr / Barr, s_grid) / int_dsB)

    bmin, bmax = float(np.min(barr)), float(np.max(barr))
    bpn, bpw = np.polynomial.legendre.leggauss(n_bprime)
    em = 1e-4 * (bmax - bmin)
    bpa, bpb = bmin + em, bmax - em
    bp_grid = 0.5 * (bpb - bpa) * bpn + 0.5 * (bpb + bpa)
    bp_w = 0.5 * (bpb - bpa) * bpw

    tot_bp = 0.0
    for bp, wbp in zip(bp_grid, bp_w):
        diff = barr - bp
        cidx = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
        roots = []
        for idx in cidx:
            if diff[idx] == 0.0 and idx > 0:
                continue
            try:
                roots.append(brentq(lambda s: float(cs_b(s)) - bp, s_grid[idx], s_grid[idx + 1], xtol=1e-11))
            except ValueError:
                pass
        sh = 0.0
        for j in range(len(roots) - 1):
            s1, s2 = roots[j], roots[j + 1]
            if s2 - s1 < 1e-10:
                continue
            sm = 0.5 * (s1 + s2)
            if float(cs_b(sm)) >= bp:
                continue
            dh = 0.5 * (s2 - s1)
            sq = sm + dh * np.sin(_T_N)
            jq = dh * np.cos(_T_N) * _T_W
            bq = cs_b(sq)
            st = np.sqrt(np.maximum(bp - bq, 0.0))
            Ij = np.sum(jq * cs_iB(sq) * (st / np.sqrt(bp)))
            Hj = (1.0 / bp) * np.sum(jq * cs_Pk(sq) * st * (4.0 / bq - 1.0 / bp))
            if Ij > 1e-30:
                sh += (Hj * Hj) / Ij
        tot_bp += wbp * sh

    eps32 = (np.pi * R0**2 / (8.0 * np.sqrt(2.0))) * (tot_bp / (int_dsB * gpsi_avg**2))
    return {
        "eps_eff": float(eps32**(2.0 / 3.0)), "eps_eff_32": float(eps32),
        "bdotp_max": float(bdotp_max), "p_ratio": float(np.max(Parr) / np.min(Parr)),
        "p_angle_deg": p_angle_deg, "phi_B": phi_B, "b_arr": barr, "Xt": Xt,
    }


def extract_3d_boozer_spectrum_and_decompose(res_mfs, nae2, r_eval, n_max=3, m_max=3):
    phi_B, b_arr = res_mfs["phi_B"], res_mfs["b_arr"]
    nfp, iN_guess = nae2["nfp"], nae2["iota_N"]

    def fit_loss(iN_try):
        th = iN_try * phi_B
        F = np.column_stack([np.ones_like(th), np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)])
        coef, _, _, _ = np.linalg.lstsq(F, b_arr, rcond=None)
        return float(np.mean((F @ coef - b_arr)**2))

    opt_iN = minimize_scalar(fit_loss, bounds=(iN_guess - 0.15, iN_guess + 0.15), method="bounded", options={"xatol": 1e-8})
    iN_surf = float(opt_iN.x)

    th0 = iN_surf * phi_B
    F0 = np.column_stack([np.ones_like(th0), np.cos(th0), np.sin(th0), np.cos(2 * th0), np.sin(2 * th0)])
    c0, _, _, _ = np.linalg.lstsq(F0, b_arr, rcond=None)
    c1, s1 = c0[1], c0[2]
    eps1 = float(np.hypot(c1, s1))
    chi_B0 = float(np.arctan2(s1, -c1))
    chi_B = chi_B0 + iN_surf * phi_B

    cols = [np.ones_like(phi_B)]
    labels = [(0, 0, "c")]
    for m in range(1, m_max + 1):
        cols.append(np.cos(m * chi_B)); labels.append((m, 0, "c"))
        cols.append(np.sin(m * chi_B)); labels.append((m, 0, "s"))
    for n in range(1, n_max + 1):
        wn = n * nfp
        for m in range(-m_max, m_max + 1):
            arg = m * chi_B - wn * phi_B
            cols.append(np.cos(arg)); labels.append((m, n, "c"))
            cols.append(np.sin(arg)); labels.append((m, n, "s"))

    F_full = np.column_stack(cols)
    coefs, _, _, _ = np.linalg.lstsq(F_full, b_arr, rcond=None)
    fit_rms = float(np.sqrt(np.mean((F_full @ coefs - b_arr)**2)))

    by_n = {n: {} for n in range(1, n_max + 1)}
    for val, (m, n, kind) in zip(coefs, labels):
        if n >= 1:
            by_n[n].setdefault(m, [0.0, 0.0])
            by_n[n][m][0 if kind == "c" else 1] = float(val)

    R0, Gg = nae2["R0"], nae2["G_geom"]
    r_eff = eps1 / abs(nae2["eta_bar"])
    pref = (9.0 / 8.0) * (R0**2) / (Gg**2 * iN_surf**2 * r_eff**2) * (eps1**1.5)

    S_m0, S_mneq0, S_cross = 0.0, 0.0, 0.0
    for n in range(1, n_max + 1):
        wn = n * nfp
        C0_cos, C0_sin = by_n[n].get(0, [0.0, 0.0])
        Ck0 = C_of_nu(-wn / iN_surf)
        Cs_0, Cc_0 = C0_cos * Ck0, -C0_sin * Ck0

        Cs_h, Cc_h = np.zeros_like(_K_N), np.zeros_like(_K_N)
        for m, (cmn, smn) in by_n[n].items():
            if m == 0:
                continue
            Ckm = C_of_nu(m - wn / iN_surf)
            Cs_h += cmn * Ckm
            Cc_h += -smn * Ckm

        w_fac = pref * (wn**2)
        S_m0 += w_fac * float(np.sum(_KDK_W * np.where(_I0_K > 1e-30, (Cs_0**2 + Cc_0**2) / _I0_K, 0.0)))
        S_mneq0 += w_fac * float(np.sum(_KDK_W * np.where(_I0_K > 1e-30, (Cs_h**2 + Cc_h**2) / _I0_K, 0.0)))
        S_cross += w_fac * float(np.sum(_KDK_W * np.where(_I0_K > 1e-30, 2.0 * (Cs_0 * Cs_h + Cc_0 * Cc_h) / _I0_K, 0.0)))

    S_tot = max(S_m0 + S_mneq0 + S_cross, 0.0)
    return {
        "iN_surf": iN_surf, "eps1": eps1, "r_eff": r_eff, "fit_rms": fit_rms,
        "S_m0": S_m0, "S_mneq0": S_mneq0, "S_cross": S_cross, "S_tot": S_tot,
        "eps_spec_3d": float(S_tot**(2.0 / 3.0)),
    }


def trace_poincare_mfs(mfs, nae2, r_list, n_fp_transits=110):
    B_gB, ev_sc = mfs["B_gB"], mfs["ev_sc"]
    nfp, R0 = nae2["nfp"], nae2["R0"]
    fp_ang = 2.0 * np.pi / nfp
    L_tot = n_fp_transits * (2.0 * np.pi * R0 / nfp)

    def rhs_x(s, x):
        B, _ = B_gB(x)
        return B / np.sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2])

    surfaces = []
    for rv in r_list:
        x0 = ev_sc(rv, 0.0, 0.0)
        sol = solve_ivp(rhs_x, (0.0, L_tot), x0, method="DOP853", rtol=1e-10, atol=1e-11, dense_output=True)
        ts, Xt = sol.t, sol.y.T
        phi_c = np.unwrap(np.arctan2(Xt[:, 1], Xt[:, 0]))
        k0, k1 = int(np.ceil(phi_c[0] / fp_ang)), int(np.floor(phi_c[-1] / fp_ang))
        Rp, Zp = [], []
        for k in range(k0, k1 + 1):
            targ = k * fp_ang
            idx = np.searchsorted(phi_c, targ) - 1
            if 0 <= idx < len(phi_c) - 1:
                p_base = phi_c[idx]
                try:
                    t_hit = brentq(
                        lambda tq: p_base + np.angle(np.exp(1j * (np.arctan2(sol.sol(tq)[1], sol.sol(tq)[0]) - p_base))) - targ,
                        ts[idx], ts[idx + 1], xtol=1e-12, rtol=1e-12
                    )
                    pt = sol.sol(t_hit)
                    Rp.append(np.hypot(pt[0], pt[1]))
                    Zp.append(pt[2])
                except ValueError:
                    pass
        surfaces.append((rv, np.array(Rp), np.array(Zp)))
    return surfaces


# =============================================================================
# SECTION 5: COMPUTE ENGINE (PRODUCES TXT REPORT + PICKLE DATA FOR PLOTTING)
# =============================================================================
def run_all_experiments(quick=False):
    os.makedirs("outputs", exist_ok=True)
    log = DualLogger("outputs/paper_results_summary_v4.txt")
    t_global = time.time()
    data = {}

    log.log("=" * 94)
    log.log("NEAR-AXIS SPECTRAL THEORY OF EFFECTIVE RIPPLE IN QUASISYMMETRIC STELLARATORS [v4]")
    log.log(f"Mode: {'QUICK PREVIEW' if quick else 'FULL PUBLICATION QUALITY'}")
    log.log("=" * 94)

    log.log("\n[INIT] Compiling exact 2nd-order vacuum Garren-Boozer equations via SymPy...")
    t_sym = time.time()
    f_Z2, f_X2cs, f_B20, f_ODE, f_Y2cs, b2c_coeff = compile_sympy_nae2()
    solve_nae2 = make_nae2_solver((f_Z2, f_X2cs, f_B20, f_ODE, f_Y2cs))
    log.log(f"  SymPy compilation succeeded in {time.time() - t_sym:.2f}s.")
    log.log(f"  Analytical constant-curvature benchmark: d(B20)/d(B2c) = {b2c_coeff}")

    # -------------------------------------------------------------------------
    # EXPERIMENT 1
    # -------------------------------------------------------------------------
    log.log("\n" + "=" * 94)
    log.log("EXPERIMENT 1 (Fig. 1): Universal Kernel, Regular m=1,3 Scaling & Peak-Shift Verification")
    log.log("=" * 94)

    W0, W20 = universal_W(0.0), universal_W(20.0)
    log.log(f"  W(0)      = {W0:.15f}, Exact 8/9 = {8/9:.15f}, AbsErr = {abs(W0 - 8/9):.2e}")
    log.log(f"  Small-nu  : c2_exact = {C2_ANALYTICAL:.12f}, quad = {C2_QUADRATURE:.12f}, err = {abs(C2_ANALYTICAL - C2_QUADRATURE):.2e}")
    log.log(f"  Large-nu  : c_inf_exact = {C_INF_ANALYTICAL:.8f}, W(20)*20^3 = {W20 * 20**3:.8f} (ratio = {(W20 * 20**3)/C_INF_ANALYTICAL:.5f})")

    nae_qa_ref = solve_nae2([1.0, 0.08], [0.0, 0.08], nfp=2, eta_bar=-0.85, B2c=-0.5, N_hel=0, nphi=65)
    nae_exp1 = dict(nae_qa_ref, iota0=-0.634024, iota_N=-0.634024, R0=1.056941, G_geom=1.601779, eta_bar=-0.9)
    nw1, nbp1 = (30, 26) if quick else (60, 36)

    null_32 = exact_nemov_boozer(0.05, nae_exp1, [], n_wells=20, n_bprime=20)
    log.log(f"  Exact QS null test (delta B = 0): eps_eff^(3/2) = {null_32:.3e}")

    r_vals = np.array([0.005, 0.01, 0.02, 0.04, 0.08])
    modes_2 = [(2, 0, 1, 0.4, -0.2), (2, 0, 2, -0.3, -0.1)]
    modes_3 = [(3, 1, 1, 1.5, 0.5), (3, 3, 1, 1.0, 0.0)]
    modes_mix = [(2, 0, 1, 0.05, 0.0), (3, 1, 1, -2.5, 0.0)]

    ea2, en2, ea3, en3, eam, enm = [], [], [], [], [], []
    log.log(f"\n  {'r':>7s} | {'2nd-Ana':>10s} {'2nd-Nemov':>10s} {'Err':>7s} | {'3rd(m=1,3)':>10s} {'3rd-Nemov':>10s} {'Err':>7s} | {'Mix-Ana':>10s} {'Mix-Nemov':>10s} {'Err':>7s}")
    log.log("  " + "-" * 98)
    for rv in r_vals:
        a2 = analytical_eps_eff_32_modes(rv, nae_exp1, modes_2)**(2 / 3)
        n2 = exact_nemov_boozer(rv, nae_exp1, modes_2, n_wells=nw1, n_bprime=nbp1)**(2 / 3)
        a3 = analytical_eps_eff_32_modes(rv, nae_exp1, modes_3)**(2 / 3)
        n3 = exact_nemov_boozer(rv, nae_exp1, modes_3, n_wells=nw1, n_bprime=nbp1)**(2 / 3)
        am = analytical_eps_eff_32_modes(rv, nae_exp1, modes_mix)**(2 / 3)
        nm = exact_nemov_boozer(rv, nae_exp1, modes_mix, n_wells=nw1, n_bprime=nbp1)**(2 / 3)
        ea2.append(a2); en2.append(n2); ea3.append(a3); en3.append(n3); eam.append(am); enm.append(nm)
        log.log(f"  {rv:7.4f} | {a2:10.3e} {n2:10.3e} {abs(a2-n2)/n2:6.2%} | "
                f"{a3:10.3e} {n3:10.3e} {abs(a3-n3)/n3:6.2%} | {am:10.3e} {nm:10.3e} {abs(am-nm)/nm:6.2%}")

    sl2 = float(np.polyfit(np.log(r_vals[:3]), np.log(en2[:3]), 1)[0])
    sl3 = float(np.polyfit(np.log(r_vals[:3]), np.log(en3[:3]), 1)[0])
    log.log(f"  Empirical slopes: 2nd-order B20 = {sl2:.4f} (7/3={7/3:.4f}), 3rd-order m=1,3 = {sl3:.4f} (11/3={11/3:.4f})")

    db3_res = [(3, 3, 1, 1.0, 0.0)]
    r_res, iota_zero = 0.015, 2.0 / 3.0
    opt_pk = minimize_scalar(
        lambda x: -analytical_eps_eff_32_modes(r_res, dict(nae_exp1, iota0=float(x)), db3_res)**(2 / 3),
        bounds=(0.40, 0.85), method="bounded"
    )
    iota_peak = float(opt_pk.x)
    eps_at_zero = analytical_eps_eff_32_modes(r_res, dict(nae_exp1, iota0=iota_zero), db3_res)**(2 / 3)
    eps_at_peak = analytical_eps_eff_32_modes(r_res, dict(nae_exp1, iota0=iota_peak), db3_res)**(2 / 3)

    def is_irrational_m3(x, tol=0.02):
        for q in range(1, 4):
            if abs((2.0 * q / x) - round(2.0 * q / x)) < tol * q:
                return False
        return abs(x - iota_zero) > 0.02

    iota_scan = np.array([x for x in np.linspace(0.36, 1.38, 16 if quick else 26) if is_irrational_m3(x)])
    res_ana, res_num = [], []
    for iot in iota_scan:
        nm_mod = dict(nae_exp1, iota0=float(iot))
        res_ana.append(analytical_eps_eff_32_modes(r_res, nm_mod, db3_res)**(2 / 3))
        res_num.append(exact_nemov_boozer(r_res, nm_mod, db3_res, n_wells=nw1, n_bprime=nbp1)**(2 / 3))
    res_errs = np.abs(np.array(res_ana) - np.array(res_num)) / np.array(res_num)
    log.log(f"  Regular 3rd-order peak (m=3, n=1, Nfp=2): iota_zero={iota_zero:.4f}, iota_peak={iota_peak:.4f} ({eps_at_peak/eps_at_zero:.3f}x higher)")
    log.log(f"  Resonance scan ({len(iota_scan)} irrational pts): mean err={np.mean(res_errs):.2%}, max err={np.max(res_errs):.2%}")

    nu_p = np.linspace(0.0, 8.0, 320)
    W_p = np.array([universal_W(v) for v in nu_p])
    iot_fine = np.linspace(0.35, 1.40, 260)
    res_fine = np.array([analytical_eps_eff_32_modes(r_res, dict(nae_exp1, iota0=float(x)), db3_res)**(2 / 3) for x in iot_fine])
    data["exp1"] = {
        "nu_p": nu_p, "W_p": W_p, "r_vals": r_vals, "ea2": np.array(ea2), "en2": np.array(en2),
        "ea3": np.array(ea3), "en3": np.array(en3), "sl2": sl2, "sl3": sl3,
        "iot_fine": iot_fine, "res_fine": res_fine, "iota_scan": iota_scan, "res_num": np.array(res_num),
        "iota_zero": iota_zero, "iota_peak": iota_peak,
    }

    # -------------------------------------------------------------------------
    # EXPERIMENT 2
    # -------------------------------------------------------------------------
    log.log("\n" + "=" * 94)
    log.log("EXPERIMENT 2 (Fig. 2): Cross-Order Destructive Bounce Interference (QH vs QA, regular m=1)")
    log.log("=" * 94)

    regimes = [
        ("QA (iota=0.42, Nfp=2, m=1)",  0.42, 2, 1),
        ("QA (iota=-0.634, Nfp=2, m=-1)", -0.634, 2, -1),
        ("QH (|iota-N|=3.2, Nfp=4, m=1)", 3.2, 4, 1),
        ("QH (|iota-N|=4.5, Nfp=4, m=1)", 4.5, 4, 1),
        ("QH (|iota-N|=5.2, Nfp=4, m=1)", 5.2, 4, 1),
    ]
    log.log(f"  {'Regime':34s} | {'nu0':>5s} {'nu1':>5s} | {'rho':>8s} | {'Max eps_eff reduction'}")
    log.log("  " + "-" * 76)
    for lbl, iN_v, nfp_v, m_v in regimes:
        nu0, nu1 = nfp_v / iN_v, m_v - nfp_v / iN_v
        rho = universal_W_cross(nu0, nu1) / np.sqrt(universal_W(nu0) * universal_W(nu1))
        log.log(f"  {lbl:34s} | {abs(nu0):5.2f} {abs(nu1):5.2f} | {rho:+8.4f} | {(1.0 - rho**2)**(-2.0/3.0):6.2f}x")

    r_int, c3_int = 0.04, 3.0
    s_grid = np.unique(np.sort(np.append(np.linspace(-0.5, 2.1, 10 if quick else 15), [0.0, 1.0])))
    nae_qh_int = dict(nae_exp1, nfp=4, N_hel=-4, iota0=1.2, R0=1.0, G_geom=1.5, eta_bar=-1.2)
    a1_opt_qh = -r_int * c3_int * (universal_W_cross(-4.0 / 5.2, 1.0 - 4.0 / 5.2) / universal_W(-4.0 / 5.2))
    nae_qa_int = dict(nae_exp1, nfp=2, N_hel=0, iota0=0.423, R0=1.0, G_geom=1.5, eta_bar=-0.9)
    a1_opt_qa = -r_int * c3_int * (universal_W_cross(-2.0 / 0.423, 1.0 - 2.0 / 0.423) / universal_W(-2.0 / 0.423))

    qh_ana_sw, qh_num_sw, qa_ana_sw, qa_num_sw = [], [], [], []
    for s_val in s_grid:
        ms_q = [(2, 0, 1, float(s_val * a1_opt_qh), 0.0), (3, 1, 1, c3_int, 0.0)]
        qh_ana_sw.append(analytical_eps_eff_32_modes(r_int, nae_qh_int, ms_q)**(2 / 3))
        qh_num_sw.append(exact_nemov_boozer(r_int, nae_qh_int, ms_q, n_wells=nw1, n_bprime=nbp1)**(2 / 3))
        ms_a = [(2, 0, 1, float(s_val * a1_opt_qa), 0.0), (3, 1, 1, c3_int, 0.0)]
        qa_ana_sw.append(analytical_eps_eff_32_modes(r_int, nae_qa_int, ms_a)**(2 / 3))
        qa_num_sw.append(exact_nemov_boozer(r_int, nae_qa_int, ms_a, n_wells=nw1, n_bprime=nbp1)**(2 / 3))

    i0, i1 = int(np.argmin(np.abs(s_grid))), int(np.argmin(np.abs(s_grid - 1.0)))
    log.log(f"\n  QH Sweep (a1^*={a1_opt_qh:.5f}): Nemov reduction = {qh_num_sw[i0]/qh_num_sw[i1]:.2f}x (Ana: {qh_ana_sw[i0]/qh_ana_sw[i1]:.2f}x)")
    log.log(f"  QA Sweep (a1^*={a1_opt_qa:.5f}): Nemov reduction = {qa_num_sw[i0]/qa_num_sw[i1]:.2f}x (Ana: {qa_ana_sw[i0]/qa_ana_sw[i1]:.2f}x)")

    nu_1d = np.linspace(0.02, 5.5, 50 if quick else 100)
    C_cache = [C_of_nu(v) for v in nu_1d]
    W_diag = [float(np.sum(_KDK_W * np.where(_I0_K > 1e-30, c * c / _I0_K, 0.0))) for c in C_cache]
    rho_map = np.zeros((len(nu_1d), len(nu_1d)))
    for i in range(len(nu_1d)):
        for j in range(len(nu_1d)):
            wij = float(np.sum(_KDK_W * np.where(_I0_K > 1e-30, C_cache[i] * C_cache[j] / _I0_K, 0.0)))
            rho_map[i, j] = abs(wij) / np.sqrt(W_diag[i] * W_diag[j])
    s_fine = np.linspace(-0.5, 2.1, 200)
    qh_f = np.array([analytical_eps_eff_32_modes(r_int, nae_qh_int, [(2, 0, 1, float(s * a1_opt_qh), 0.0), (3, 1, 1, c3_int, 0.0)])**(2 / 3) for s in s_fine])
    qa_f = np.array([analytical_eps_eff_32_modes(r_int, nae_qa_int, [(2, 0, 1, float(s * a1_opt_qa), 0.0), (3, 1, 1, c3_int, 0.0)])**(2 / 3) for s in s_fine])
    data["exp2"] = {
        "nu_1d": nu_1d, "rho_map": rho_map, "s_grid": s_grid, "s_fine": s_fine,
        "qh_f_norm": qh_f / qh_ana_sw[i0], "qa_f_norm": qa_f / qa_ana_sw[i0],
        "qh_num_norm": np.array(qh_num_sw) / qh_num_sw[i0], "qa_num_norm": np.array(qa_num_sw) / qa_num_sw[i0],
        "qh_red": qh_num_sw[i0] / qh_num_sw[i1], "qa_red": qa_num_sw[i0] / qa_num_sw[i1],
    }

    # -------------------------------------------------------------------------
    # EXPERIMENT 3 (QH + UPGRADED CONVERGED QA 3D MFS!)
    # -------------------------------------------------------------------------
    log.log("\n" + "=" * 94)
    log.log("EXPERIMENT 3 (Fig. 3): SymPy Maxwell Orders, QH Area-Fix Comparison & Upgraded QA 3D MFS")
    log.log("=" * 94)

    qh_ref = solve_nae2([1.0, 0.17, -0.018], [0.0, 0.158, -0.015], nfp=4, eta_bar=-2.0, B2c=0.0, N_hel=-4, nphi=65)
    r_maxw = np.array([4e-3, 2e-3, 1e-3, 5e-4])
    res_maxw = {k: [] for k in ["V.er", "V.echi", "|B|^2", "Jac"]}
    nphi_r = len(qh_ref["phi"])
    kf_r = np.fft.fftfreq(nphi_r, d=1.0 / nphi_r) * qh_ref["nfp"]
    d_dp = lambda a: np.fft.ifft(1j * kf_r * np.fft.fft(a)).real
    vp_r = qh_ref["vp"]; c_r, s_r = np.cos(vp_r), np.sin(vp_r)
    dvp_dp = d_dp(vp_r - qh_ref["phi"]) + 1.0

    def pos_3d(rv, cv):
        X = rv * (qh_ref["eta_bar"] / qh_ref["kap"]) * np.cos(cv) + rv**2 * (qh_ref["X20"] + qh_ref["X2c"] * np.cos(2 * cv) + qh_ref["X2s"] * np.sin(2 * cv))
        Y = rv * (qh_ref["kap"] / qh_ref["eta_bar"]) * (qh_ref["sig"] * np.cos(cv) + np.sin(cv)) + rv**2 * (qh_ref["Y20"] + qh_ref["Y2c"] * np.cos(2 * cv) + qh_ref["Y2s"] * np.sin(2 * cv))
        Z = rv**2 * (qh_ref["Z20"] + qh_ref["Z2c"] * np.cos(2 * cv) + qh_ref["Z2s"] * np.sin(2 * cv))
        return qh_ref["r0_cart"] + X * qh_ref["n_cart"] + Y * qh_ref["b_cart"] + Z * qh_ref["t_cart"]

    for rv in r_maxw:
        dr, dc = 1e-6 * rv, 1e-6
        er_v = (pos_3d(rv + dr, 0.73) - pos_3d(rv - dr, 0.73)) / (2 * dr)
        ec_v = (pos_3d(rv, 0.73 + dc) - pos_3d(rv, 0.73 - dc)) / (2 * dc)
        rc = pos_3d(rv, 0.73)
        rR, rvp, rZ = rc[0] * c_r + rc[1] * s_r, -rc[0] * s_r + rc[1] * c_r, rc[2]
        epR, epvp, epZ = d_dp(rR) - rvp * dvp_dp, d_dp(rvp) + rR * dvp_dp, d_dp(rZ)
        ep_v = np.vstack([epR * c_r - epvp * s_r, epR * s_r + epvp * c_r, epZ])
        Vv = ep_v + qh_ref["iota_N"] * ec_v
        bv = 1.0 + rv * qh_ref["eta_bar"] * np.cos(0.73) + rv**2 * (qh_ref["B20"] + qh_ref["B2c"] * np.cos(1.46))
        res_maxw["V.er"].append(float(np.max(np.abs(np.sum(Vv * er_v, axis=0)))))
        res_maxw["V.echi"].append(float(np.max(np.abs(np.sum(Vv * ec_v, axis=0)))))
        res_maxw["|B|^2"].append(float(np.max(np.abs(np.sum(Vv * ep_v, axis=0) - qh_ref["R0"]**2 / bv**2))))
        res_maxw["Jac"].append(float(np.max(np.abs(np.sum(er_v * np.cross(ec_v, ep_v, axis=0), axis=0) - qh_ref["R0"] * rv / bv**2))))

    ord_maxw = {}
    log.log("  [3A] 3D Cartesian Maxwell Residual Convergence Orders:")
    for k, vals in res_maxw.items():
        ord_maxw[k] = float(np.polyfit(np.log(r_maxw[-3:]), np.log(vals[-3:]), 1)[0])
        log.log(f"    {k:>6s}: r=4e-3 -> {vals[0]:.2e}, r=5e-4 -> {vals[-1]:.2e} | order = r^{ord_maxw[k]:.2f}")

    # 3B: QH MFS Scan
    mfs_res_cfg = (24, 48, 20, 44)
    nw3 = 20 if quick else 28
    rb_scan = [0.0020, 0.0035, 0.0060] if quick else [0.0020, 0.0030, 0.0045, 0.0065]
    raw_mfs_eps, ana_fix_eps, fb_mfs_eps, ana_mfs_eps = [], [], [], []
    log.log("\n  [3B] 3D MFS QH Scan: Raw O(r^2) vs Analytical Area Fix vs MFS Feedback Fix:")
    log.log(f"  {'r_b':>6s} {'r_ev':>6s} | {'Ana eps':>9s} | {'Raw MFS':>9s} {'dBax':>8s} | {'AnaArea':>9s} {'dBax':>8s} | {'Feedback':>9s} {'Err':>6s} {'dBax':>8s} {'RMS(Bn)':>8s}")
    log.log("  " + "-" * 106)

    b_mfs_diff_p, b_nae_p, b_ax_raw_p, b_ax_ana_p, b_ax_fb_p, area_pred_p = [None] * 6
    corr_b20, corr_area = 0.0, 0.0
    for idx_rb, rb in enumerate(rb_scan):
        rev = 0.75 * rb
        ea = analytical_eps_eff_b20(rev, qh_ref)
        m_raw = solve_3d_mfs(qh_ref, rb, R_src=0.11, mode="raw", nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
        m_ana = solve_3d_mfs(qh_ref, rb, R_src=0.11, mode="ana_area", nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
        m_fb  = solve_3d_mfs(qh_ref, rb, R_src=0.11, mode="feedback", n_iter=3, nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
        r_raw = real_space_nemov_mfs(m_raw, qh_ref, rev, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
        r_ana = real_space_nemov_mfs(m_ana, qh_ref, rev, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
        r_fb  = real_space_nemov_mfs(m_fb,  qh_ref, rev, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
        ana_mfs_eps.append(ea); raw_mfs_eps.append(r_raw["eps_eff"])
        ana_fix_eps.append(r_ana["eps_eff"]); fb_mfs_eps.append(r_fb["eps_eff"])
        log.log(f"  {rb:6.4f} {rev:6.4f} | {ea:9.3e} | {r_raw['eps_eff']:9.3e} {m_raw['bax_var']:8.2e} | "
                f"{r_ana['eps_eff']:9.3e} {m_ana['bax_var']:8.2e} | {r_fb['eps_eff']:9.3e} {abs(ea-r_fb['eps_eff'])/r_fb['eps_eff']:5.2%} "
                f"{m_fb['bax_var']:8.2e} {m_fb['rms_Bn']:8.2e}")
        if idx_rb == 0:
            chi_a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            B_surf = np.array([np.mean([np.linalg.norm(m_raw["B_gB"](m_raw["ev_raw"](rev, c, p))[0]) for c in chi_a]) for p in qh_ref["phi"]])
            b_ax_raw_p, b_ax_ana_p, b_ax_fb_p = m_raw["bax"] - np.mean(m_raw["bax"]), m_ana["bax"] - np.mean(m_ana["bax"]), m_fb["bax"] - np.mean(m_fb["bax"])
            b_mfs_diff_p = (B_surf - np.mean(B_surf)) - b_ax_raw_p
            b_nae_p = (rev**2) * (qh_ref["B20"] - np.mean(qh_ref["B20"]))
            area_c2 = 2.0 * (qh_ref["X2c"] * qh_ref["Y2s"] - qh_ref["X2s"] * qh_ref["Y2c"])
            area_pred_p = -(rb**2) * (area_c2 - np.mean(area_c2))
            corr_b20 = float(np.corrcoef(b_mfs_diff_p, b_nae_p)[0, 1])
            corr_area = float(np.corrcoef(b_ax_raw_p, area_pred_p)[0, 1])
            _, gB_t = m_fb["B_gB"](m_fb["ev_raw"](0.0, 0.0, 0.0))
            r_fb_nae = real_space_nemov_mfs(m_fb, qh_ref, rev, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=False)
            r_fb_2x  = real_space_nemov_mfs(m_fb, qh_ref, rev, n_wells=2 * nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
            r_fb_sh  = real_space_nemov_mfs(m_fb, qh_ref, rev, n_wells=nw3, n_bprime=26, chi0=1.7, use_poincare_normal=False)
            log.log(f"    -> Interior Maxwell: |div B|/||grad B|| = {abs(np.trace(gB_t))/np.linalg.norm(gB_t):.2e}, |curl B| = {np.linalg.norm(gB_t-gB_t.T):.2e}")
            log.log(f"    -> Profile check: corr(B_MFS-B_ax, r^2*B20)={corr_b20:+.5f}, corr(B_ax_raw, -r_b^2*area)={corr_area:+.5f}")
            log.log(f"    -> QH Convergence (r_b={rb}): Poincare-normal={r_fb['eps_eff']:.4e} (angle={r_fb['p_angle_deg']:.3f} deg), "
                    f"NAE-normal={r_fb_nae['eps_eff']:.4e}, 2x-length={r_fb_2x['eps_eff']:.4e}, chi0=1.7={r_fb_sh['eps_eff']:.4e}")

    # 3C: Upgraded Well-Conditioned 3D QA (Nfp=2, N=0) Benchmark!
    # Smooth Nfp=2 QA with larger |iota0| ~ 0.30 and O(1) std(B20), fixed spacing-safe R_src = 0.14!
    log.log("\n  [3C] Upgraded 3D QA (Nfp=2, N=0) Radius Scan & Convergence Suite (spacing-safe R_src=0.14):")
    qa_3d = solve_nae2([1.0, 0.11], [0.0, 0.11], nfp=2, eta_bar=-0.75, B2c=0.5, N_hel=0, nphi=65)
    log.log(f"    QA Config: R0={qa_3d['R0']:.5f}, iota0={qa_3d['iota0']:+.5f}, G_geom={qa_3d['G_geom']:.5f}, "
            f"min(kap)={np.min(qa_3d['kap']):.3f}, std(B20)={np.std(qa_3d['B20']):.4f}, max|X20|={np.max(np.abs(qa_3d['X20'])):.2f}")
    rb_qa_list = [0.0030, 0.0050, 0.0080] if quick else [0.0030, 0.0045, 0.0065, 0.0095]
    nw_qa = 16 if quick else 24
    log.log(f"    {'r_b':>6s} {'r_ev':>6s} | {'Ana eps':>9s} | {'Raw MFS':>9s} | {'Fix MFS':>9s} | {'RelErr':>7s} | {'dBax_raw -> fix':>18s} | {'RMS(Bn)':>8s}")
    log.log("    " + "-" * 96)
    qa_fix_list, qa_rev_list = [], []
    m_qa_first, rev_qa_first = None, None
    for iq, rbq in enumerate(rb_qa_list):
        revq = 0.75 * rbq
        eaq = analytical_eps_eff_b20(revq, qa_3d)
        mq_raw = solve_3d_mfs(qa_3d, rbq, R_src=0.14, mode="raw", nc_b=24, np_b=48, nc_s=20, np_s=44, reg=1e-10)
        mq_fix = solve_3d_mfs(qa_3d, rbq, R_src=0.14, mode="feedback", n_iter=4, nc_b=24, np_b=48, nc_s=20, np_s=44, reg=1e-10)
        rq_raw = real_space_nemov_mfs(mq_raw, qa_3d, revq, n_wells=nw_qa, n_bprime=24, chi0=0.0, use_poincare_normal=True, n_poinc_transits=70)
        rq_fix = real_space_nemov_mfs(mq_fix, qa_3d, revq, n_wells=nw_qa, n_bprime=24, chi0=0.0, use_poincare_normal=True, n_poinc_transits=70)
        qa_fix_list.append(rq_fix["eps_eff"]); qa_rev_list.append(revq)
        if iq == 0:
            m_qa_first, rev_qa_first = mq_fix, revq
        log.log(f"    {rbq:6.4f} {revq:6.4f} | {eaq:9.3e} | {rq_raw['eps_eff']:9.3e} | {rq_fix['eps_eff']:9.3e} | "
                f"{abs(eaq-rq_fix['eps_eff'])/rq_fix['eps_eff']:6.2%} | {mq_raw['bax_var']:8.2e} -> {mq_fix['bax_var']:8.2e} | {mq_fix['rms_Bn']:8.2e}")

    sl_qa = float(np.polyfit(np.log(qa_rev_list[:3]), np.log(qa_fix_list[:3]), 1)[0])
    log.log(f"    QA Flux-Fixed MFS empirical slope: {sl_qa:.3f} (Theory 7/3 = {7/3:.3f})")
    rq_p0 = real_space_nemov_mfs(m_qa_first, qa_3d, rev_qa_first, n_wells=nw_qa, n_bprime=24, chi0=0.0, use_poincare_normal=True, n_poinc_transits=70)
    rq_nae = real_space_nemov_mfs(m_qa_first, qa_3d, rev_qa_first, n_wells=nw_qa, n_bprime=24, chi0=0.0, use_poincare_normal=False)
    rq_2x = real_space_nemov_mfs(m_qa_first, qa_3d, rev_qa_first, n_wells=2 * nw_qa, n_bprime=24, chi0=0.0, use_poincare_normal=True, n_poinc_transits=70)
    rq_sh = real_space_nemov_mfs(m_qa_first, qa_3d, rev_qa_first, n_wells=nw_qa, n_bprime=24, chi0=1.7, use_poincare_normal=False)
    log.log(f"    QA Convergence (r_b={rb_qa_list[0]}): Poincare-normal={rq_p0['eps_eff']:.4e} (angle={rq_p0['p_angle_deg']:.3f} deg), "
            f"NAE-normal={rq_nae['eps_eff']:.4e}, 2x-length={rq_2x['eps_eff']:.4e}, chi0=1.7={rq_sh['eps_eff']:.4e}")

    data["exp3"] = {
        "r_maxw": r_maxw, "res_maxw": res_maxw, "ord_maxw": ord_maxw,
        "phi_norm": qh_ref["phi"] / (2 * np.pi / qh_ref["nfp"]),
        "b_mfs_diff": b_mfs_diff_p, "b_nae": b_nae_p, "corr_b20": corr_b20,
        "b_ax_raw": b_ax_raw_p, "b_ax_ana": b_ax_ana_p, "b_ax_fb": b_ax_fb_p,
        "area_pred": area_pred_p, "corr_area": corr_area,
        "rev_arr": 0.75 * np.array(rb_scan), "ana_mfs": np.array(ana_mfs_eps),
        "raw_mfs": np.array(raw_mfs_eps), "ana_fix": np.array(ana_fix_eps), "fb_mfs": np.array(fb_mfs_eps),
    }

    # -------------------------------------------------------------------------
    # EXPERIMENT 4
    # -------------------------------------------------------------------------
    log.log("\n" + "=" * 94)
    log.log("EXPERIMENT 4 (Fig. 4): Spectral Bounce-Filter Optimization vs Traditional std(B20)")
    log.log("=" * 94)

    x_init = np.array([0.17, -0.018, 0.158, -0.015, -2.0, 0.0])
    blo = np.array([0.08, -0.06, 0.08, -0.06, -2.6, -5.0])
    bhi = np.array([0.28,  0.04, 0.28,  0.04, -1.2,  5.0])
    r_opt = 0.015

    def unpack_solve(x, nphi=35, nd=1024):
        return solve_nae2([1.0, x[0], x[1]], [0.0, x[2], x[3]], nfp=4, eta_bar=x[4], B2c=x[5], B2s=0.0, N_hel=-4, nphi=nphi, nd=nd)

    def eng_res(c):
        x2r = np.sqrt(np.mean(c["X20"]**2 + c["X2c"]**2 + c["X2s"]**2))
        y2r = np.sqrt(np.mean(c["Y20"]**2 + c["Y2c"]**2 + c["Y2s"]**2))
        return np.array([0.35 * x2r, 0.35 * y2r, 1.5 * max(0.0, c["elong"] - 3.2), 2.0 * max(0.0, 1.0 - abs(c["iota0"]))])

    def res_trad(x):
        c = unpack_solve(x, nphi=35, nd=512)
        if c is None: return np.full(14, 1e3)
        bf = np.fft.rfft(c["B20"]) / len(c["B20"])
        return np.concatenate([[2.0 * bf[n].real for n in range(1, 11)], eng_res(c)])

    def res_spec(x):
        c = unpack_solve(x, nphi=35, nd=512)
        if c is None: return np.full(14, 1e3)
        bf = np.fft.rfft(c["B20"]) / len(c["B20"])
        R0, Gg, iN, eta, nfp = c["R0"], c["G_geom"], c["iota_N"], c["eta_bar"], c["nfp"]
        ps = np.sqrt((9.0 / 8.0) * (R0**2) / (Gg**2 * iN**2) * (abs(eta)**1.5))
        br = [2.5 * ps * (n * nfp) * np.sqrt(fast_W((n * nfp) / abs(iN))) * (2.0 * bf[n].real) for n in range(1, 11)]
        return np.concatenate([br, eng_res(c)])

    t_opt = time.time()
    nfev_opt = 45 if quick else 80
    sol_A = least_squares(res_trad, x_init, bounds=(blo, bhi), max_nfev=nfev_opt, ftol=1e-7)
    sol_B = least_squares(res_spec, x_init, bounds=(blo, bhi), max_nfev=nfev_opt, ftol=1e-7)
    log.log(f"  Optimizations converged in {time.time() - t_opt:.2f}s.")

    cfg_0 = unpack_solve(x_init, nphi=65, nd=4096)
    cfg_A = unpack_solve(sol_A.x, nphi=65, nd=4096)
    cfg_B = unpack_solve(sol_B.x, nphi=65, nd=4096)

    log.log(f"  {'Design':>20s} | {'iota0':>7s} {'Elong':>5s} {'X2rms':>6s} | {'std(B20)':>8s} | {'Ana eps(0.011)':>14s} | {'|a1| / |a2| / |a3|'}")
    log.log("  " + "-" * 90)
    spec_dict, cs_dict = {}, {}
    chi_c = np.linspace(0, 2 * np.pi, 240)
    for nm, c in [("0: Initial QH", cfg_0), ("A: Trad std(B20)", cfg_A), ("B: Spectral Opt", cfg_B)]:
        x2r = np.sqrt(np.mean(c["X20"]**2 + c["X2c"]**2 + c["X2s"]**2))
        ea = analytical_eps_eff_b20(0.75 * r_opt, c)
        bf = np.fft.rfft(c["B20"]) / len(c["B20"])
        amps = [2.0 * abs(bf[n]) for n in range(1, 7)]
        spec_dict[nm] = amps
        ev_r, _ = build_surface_evaluators(c)
        pts = ev_r(0.04, chi_c, np.zeros_like(chi_c))
        cs_dict[nm] = (np.hypot(pts[:, 0], pts[:, 1]) - c["R_ax"][0], pts[:, 2])
        log.log(f"  {nm:>20s} | {c['iota0']:+7.3f} {c['elong']:5.2f} {x2r:6.2f} | {np.std(c['B20']):8.4f} | {ea:14.4e} | "
                f"{amps[0]:.4f} / {amps[1]:.4f} / {amps[2]:.4f}")

    data["exp4"] = {
        "spec_dict": spec_dict, "phi_norm": cfg_0["phi"] / (2 * np.pi / 4),
        "b20_0": cfg_0["B20"] - np.mean(cfg_0["B20"]),
        "b20_A": cfg_A["B20"] - np.mean(cfg_A["B20"]),
        "b20_B": cfg_B["B20"] - np.mean(cfg_B["B20"]),
        "cs_dict": cs_dict,
    }

    # -------------------------------------------------------------------------
    # EXPERIMENT 5
    # -------------------------------------------------------------------------
    log.log("\n" + "=" * 94)
    log.log("EXPERIMENT 5 (Fig. 5): Direct 3D Boozer Spectral Decomposition of B2c Sweep & Config C Poincare")
    log.log("=" * 94)

    mfs_0 = solve_3d_mfs(cfg_0, r_opt, R_src=0.11, mode="feedback", n_iter=3, nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
    mfs_A = solve_3d_mfs(cfg_A, r_opt, R_src=0.11, mode="feedback", n_iter=3, nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
    mfs_B = solve_3d_mfs(cfg_B, r_opt, R_src=0.11, mode="feedback", n_iter=3, nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])

    r0 = real_space_nemov_mfs(mfs_0, cfg_0, 0.75 * r_opt, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
    rA = real_space_nemov_mfs(mfs_A, cfg_A, 0.75 * r_opt, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
    rB = real_space_nemov_mfs(mfs_B, cfg_B, 0.75 * r_opt, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
    em0, emA, emB = r0["eps_eff"], rA["eps_eff"], rB["eps_eff"]
    log.log(f"  3D MFS Verification (r_b={r_opt}, r_eval={0.75*r_opt:.5f}): 0={em0:.4e}, A={emA:.4e}, B={emB:.4e} (A/B={emA/emB:.3f})")

    db2c_list = ([-1.5, 0.0, +0.75, +1.35, +1.5, +2.0, +2.5] if quick
                 else [-2.0, -1.25, -0.5, 0.0, +0.5, +1.0, +1.35, +1.5, +1.75, +2.0, +2.5, +3.0])

    b2c_vals, std_b20_sw, ana_sw, mfs_sw, spec3d_sw = [], [], [], [], []
    Sm0_sw, Smh_sw, Scross_sw, mfs_objs, cfg_objs = [], [], [], [], []
    log.log(f"\n  {'B2c':>7s} {'stdB20':>7s} | {'2ndAna':>9s} {'3D-Spec':>9s} {'TRUE-MFS':>9s} | {'S_{m=0}':>10s} {'S_{m!=0}':>10s} {'S_cross':>11s} | {'fit_rms':>8s}")
    log.log("  " + "-" * 102)
    for db in db2c_list:
        xt = sol_B.x.copy(); xt[5] = sol_B.x[5] + db
        ct = unpack_solve(xt, nphi=65, nd=4096)
        ea = analytical_eps_eff_b20(0.75 * r_opt, ct)
        mt = solve_3d_mfs(ct, r_opt, R_src=0.11, mode="feedback", n_iter=3, nc_b=mfs_res_cfg[0], np_b=mfs_res_cfg[1], nc_s=mfs_res_cfg[2], np_s=mfs_res_cfg[3])
        rt = real_space_nemov_mfs(mt, ct, 0.75 * r_opt, n_wells=nw3, n_bprime=26, chi0=0.0, use_poincare_normal=True)
        dec = extract_3d_boozer_spectrum_and_decompose(rt, ct, 0.75 * r_opt, n_max=3, m_max=3)
        b2c_vals.append(xt[5]); std_b20_sw.append(np.std(ct["B20"])); ana_sw.append(ea)
        mfs_sw.append(rt["eps_eff"]); spec3d_sw.append(dec["eps_spec_3d"])
        Sm0_sw.append(dec["S_m0"]); Smh_sw.append(dec["S_mneq0"]); Scross_sw.append(dec["S_cross"])
        mfs_objs.append(mt); cfg_objs.append(ct)
        log.log(f"  {xt[5]:+7.3f} {np.std(ct['B20']):7.4f} | {ea:9.3e} {dec['eps_spec_3d']:9.3e} {rt['eps_eff']:9.3e} | "
                f"{dec['S_m0']:10.3e} {dec['S_mneq0']:10.3e} {dec['S_cross']:+11.3e} | {dec['fit_rms']:8.2e}")

    imin_mfs, imin_spec = int(np.argmin(mfs_sw)), int(np.argmin(spec3d_sw))
    cfg_C, mfs_C = cfg_objs[imin_mfs], mfs_objs[imin_mfs]
    frac_c = Scross_sw[imin_mfs] / (Sm0_sw[imin_mfs] + Smh_sw[imin_mfs])
    sign_txt = f"constructive addition of +{frac_c:.1%}" if frac_c > 0 else f"destructive cancellation of {-frac_c:.1%}"
    # Max destructive cancellation across the whole sweep
    cancel_fracs = [-sc / (s0 + sh) for s0, sh, sc in zip(Sm0_sw, Smh_sw, Scross_sw)]
    imax_can = int(np.argmax(cancel_fracs))
    log.log(f"\n  >>> Lowest sampled TRUE 3D MFS (Config C): B2c={b2c_vals[imin_mfs]:+.3f}, eps_eff={mfs_sw[imin_mfs]:.4e} "
            f"(3D-Spec min at B2c={b2c_vals[imin_spec]:+.3f}, {spec3d_sw[imin_spec]:.4e})")
    log.log(f"  >>> At Config C: S_{{m=0}}={Sm0_sw[imin_mfs]:.3e}, S_{{m!=0}}={Smh_sw[imin_mfs]:.3e}, S_cross={Scross_sw[imin_mfs]:+.3e} ({sign_txt})")
    log.log(f"  >>> Max destructive cross-order cancellation in sweep: {cancel_fracs[imax_can]:.1%} at B2c={b2c_vals[imax_can]:+.3f}")
    log.log(f"  >>> Gains: single-param B->C = {emB/mfs_sw[imin_mfs]:.2f}x, combined 0->C = {em0/mfs_sw[imin_mfs]:.2f}x")

    r_poinc = [0.003, 0.006, 0.009, 0.012]
    n_trans_p = 45 if quick else 110
    poinc_surfs = trace_poincare_mfs(mfs_C, cfg_C, r_poinc, n_fp_transits=n_trans_p)

    data["exp5"] = {
        "poinc_surfs": poinc_surfs, "R_ax_C": float(cfg_C["R_ax"][0]),
        "em0": em0, "emB": emB, "B2c_B": float(sol_B.x[5]),
        "b2c_vals": np.array(b2c_vals), "ana_sw": np.array(ana_sw),
        "spec3d_sw": np.array(spec3d_sw), "mfs_sw": np.array(mfs_sw),
        "Sm0_sw": np.array(Sm0_sw), "Smh_sw": np.array(Smh_sw), "Scross_sw": np.array(Scross_sw),
        "imin_mfs": imin_mfs,
    }

    with open("outputs/paper_plot_data_v4.pkl", "wb") as f:
        pickle.dump(data, f)

    log.log("\n" + "=" * 94)
    log.log(f"COMPUTATION COMPLETE in {time.time() - t_global:.1f}s! Data saved to outputs/paper_plot_data_v4.pkl")
    log.log("=" * 94)
    log.close()
    return data


# =============================================================================
# SECTION 6: AIP PHYSICS OF PLASMAS (PoP) PUBLICATION FIGURE GENERATOR
# =============================================================================
def style_ax(ax):
    ax.tick_params(direction="in", top=True, right=True, which="both", length=4.5, width=0.9)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=2.5, width=0.7)
    for sp_edge in ax.spines.values():
        sp_edge.set_linewidth(0.95)


def generate_all_figures(data):
    os.makedirs("outputs", exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.5,
        "legend.fontsize": 8.4,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
    })

    # Okabe-Ito / Academic PoP colorblind-safe palette
    C_NAVY = "#1b4f72"
    C_VERM = "#d55e00"
    C_TEAL = "#009e73"
    C_PURP = "#6c3483"
    C_MAG  = "#cc3377"
    C_GRAY = "#666666"

    # -------------------------------------------------------------------------
    # FIG. 1: Universal Kernel, Regular Scaling Laws, Shifted Peak
    # -------------------------------------------------------------------------
    e1 = data["exp1"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.35))
    for ax in axes:
        style_ax(ax)

    # (a) Universal Kernel & Exact Asymptotics
    axes[0].semilogy(e1["nu_p"], e1["W_p"], color=C_NAVY, lw=2.3, label=r"Exact $\mathcal{W}(\nu)$")
    nu_sm = np.linspace(0.0, 0.88, 60)
    axes[0].semilogy(nu_sm, 8.0 / 9.0 - C2_ANALYTICAL * nu_sm**2, "--", color=C_VERM, lw=1.8,
                     label=r"$\frac{8}{9} - c_2\nu^2$ ($\nu\ll 1$)")
    nu_lg = np.linspace(2.2, 8.0, 120)
    axes[0].semilogy(nu_lg, C_INF_ANALYTICAL / nu_lg**3, ":", color=C_TEAL, lw=2.2,
                     label=rf"${C_INF_ANALYTICAL:.3f}\,\nu^{{-3}}$ ($\nu\gg 1$)")
    axes[0].set_xlim(0.0, 8.0); axes[0].set_ylim(5e-4, 1.45)
    axes[0].set_xlabel(r"Dimensionless bounce frequency $\nu$")
    axes[0].set_ylabel(r"Universal filter kernel $\mathcal{W}(\nu)$")
    axes[0].set_title(r"(a) Universal Kernel $\mathcal{W}(\nu)$ & Asymptotics")
    axes[0].grid(True, which="major", alpha=0.25); axes[0].legend(loc="lower left")

    # (b) Near-QS Scaling Laws (with slope callouts)
    axes[1].loglog(e1["r_vals"], e1["ea2"], "-", color=C_VERM, lw=2.2, label=r"Theory: $B_{20}$ ($\propto r^{7/3}$)")
    axes[1].loglog(e1["r_vals"], e1["en2"], "o", ms=7.2, mfc="white", mew=1.8, color=C_VERM, label=r"Exact Nemov ($B_{20}$)")
    axes[1].loglog(e1["r_vals"], e1["ea3"], "-", color=C_TEAL, lw=2.2, label=r"Theory: regular $\delta B_3$ ($m=1,3$, $\propto r^{11/3}$)")
    axes[1].loglog(e1["r_vals"], e1["en3"], "s", ms=7.0, mfc="white", mew=1.8, color=C_TEAL, label=r"Exact Nemov ($\delta B_3, m=1,3$)")
    axes[1].text(0.011, 8.5e-6, rf"slope $= {e1['sl2']:.2f}$ ($7/3$)", color=C_VERM, fontsize=9.0, rotation=24)
    axes[1].text(0.018, 2.2e-8, rf"slope $= {e1['sl3']:.2f}$ ($11/3$)", color=C_TEAL, fontsize=9.0, rotation=35)
    axes[1].set_xlabel(r"Effective minor radius $r$")
    axes[1].set_ylabel(r"Effective ripple $\epsilon_{\mathrm{eff}}$")
    axes[1].set_title(r"(b) Near-QS Scaling Laws ($r^{7/3}$ vs $r^{11/3}$)")
    axes[1].grid(True, which="major", alpha=0.25); axes[1].legend(loc="lower right", fontsize=7.6)

    # (c) Regular 3rd-Order Peak (m=3, n=1, Nfp=2) - legend cleanly in upper right!
    axes[2].semilogy(e1["iot_fine"], e1["res_fine"], "-", color=C_PURP, lw=2.3, label="Analytical Theory")
    axes[2].semilogy(e1["iota_scan"], e1["res_num"], "o", ms=6.2, mfc="white", mew=1.6, color=C_MAG, label="Exact Nemov (irrational)")
    axes[2].axvline(e1["iota_zero"], ls="--", color="k", lw=1.1, label=r"Zero-detuning $\iota=2/3$")
    axes[2].axvline(e1["iota_peak"], ls=":", color=C_TEAL, lw=1.8, label=rf"Transport peak $\iota_{{\mathrm{{peak}}}}={e1['iota_peak']:.3f}$")
    axes[2].set_xlim(0.35, 1.40)
    axes[2].set_xlabel(r"Rotational transform $\iota_0$")
    axes[2].set_ylabel(r"Effective ripple $\epsilon_{\mathrm{eff}}$")
    axes[2].set_title(r"(c) Regular 3rd-Order Peak ($m=3, n=1, N_{\mathrm{fp}}=2$)")
    axes[2].grid(True, which="major", alpha=0.25); axes[2].legend(loc="upper right", fontsize=7.6)

    plt.tight_layout()
    fig.savefig("outputs/fig1_spectral_theory_verify.png", dpi=300)
    fig.savefig("outputs/fig1_spectral_theory_verify.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG. 2: Cross-Order Coherence Map (with labeled contours) & QH vs QA Sweep
    # -------------------------------------------------------------------------
    e2 = data["exp2"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.55))
    for ax in axes:
        style_ax(ax)

    im = axes[0].contourf(e2["nu_1d"], e2["nu_1d"], e2["rho_map"], levels=24, cmap="viridis")
    cs_l = axes[0].contour(e2["nu_1d"], e2["nu_1d"], e2["rho_map"], levels=[0.5, 0.8, 0.95, 0.99],
                           colors="white", linewidths=0.75, alpha=0.75)
    axes[0].clabel(cs_l, inline=True, fontsize=7.5, fmt="%.2f")
    cbar = plt.colorbar(im, ax=axes[0], pad=0.02)
    cbar.set_label(r"Bounce coherence $|\rho(\nu_0, \nu_1)|$")
    nu_line = np.linspace(0.02, 5.5, 200)
    axes[0].plot(nu_line, np.abs(1.0 - nu_line), "w--", lw=1.7, label=r"$m=1$ sideband $\nu_1 = |1 - \nu_0|$")
    axes[0].scatter([0.77, 0.89], [0.23, 0.11], color="#ff3b30", s=72, zorder=5, edgecolor="w", lw=1.1, label=r"QH regime ($>10\times$)")
    axes[0].scatter([4.73, 3.15], [3.73, 2.15], color="#ffd60a", s=72, zorder=5, edgecolor="k", lw=1.0, label=r"QA regime ($\sim 1.2\times$)")
    axes[0].set_xlim(0.0, 5.5); axes[0].set_ylim(0.0, 5.5)
    axes[0].set_xlabel(r"2nd-order frequency $|\nu_0| = N_{\mathrm{fp}}/|\iota - N|$")
    axes[0].set_ylabel(r"3rd-order sideband $|\nu_1| = |m - N_{\mathrm{fp}}/(\iota - N)|$")
    axes[0].set_title(r"(a) Cross-Order Bounce Coherence $|\rho(\nu_0, \nu_1)|$")
    axes[0].legend(loc="upper left", fontsize=8.0)

    axes[1].semilogy(e2["s_fine"], e2["qa_f_norm"], "--", color=C_VERM, lw=2.0, label=r"QA Theory ($\iota=0.423, \rho=0.51$)")
    axes[1].semilogy(e2["s_grid"], e2["qa_num_norm"], "s", ms=6.2, mfc="white", mew=1.6, color=C_VERM, label="QA Exact Nemov")
    axes[1].semilogy(e2["s_fine"], e2["qh_f_norm"], "-", color=C_NAVY, lw=2.3, label=r"QH Theory ($\iota-N=5.2, \rho=0.99$)")
    axes[1].semilogy(e2["s_grid"], e2["qh_num_norm"], "o", ms=6.6, mfc="white", mew=1.7, color=C_NAVY, label="QH Exact Nemov")
    axes[1].axvline(0.0, ls=":", color=C_GRAY, lw=1.1)
    axes[1].axvline(1.0, ls="--", color=C_TEAL, lw=1.2)
    axes[1].annotate(rf"QA: only ${e2['qa_red']:.2f}\times$", xy=(1.0, 1.0 / e2["qa_red"]),
                     xytext=(1.22, 0.42), arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.3),
                     fontsize=9.2, color=C_VERM, fontweight="bold")
    axes[1].annotate(rf"QH: ${e2['qh_red']:.1f}\times$ reduction", xy=(1.0, 1.0 / e2["qh_red"]),
                     xytext=(1.18, 0.13), arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.5),
                     fontsize=9.4, color=C_NAVY, fontweight="bold")
    axes[1].set_xlim(-0.55, 2.15)
    axes[1].set_xlabel(r"Normalized detuning $a_1 / a_1^*$ ($0$: exact 2nd-order QS)")
    axes[1].set_ylabel(r"Normalized ripple $\epsilon_{\mathrm{eff}}(a_1) / \epsilon_{\mathrm{eff}}(0)$")
    axes[1].set_title(r"(b) QH vs QA Cross-Order Cancellation ($m=1$)")
    axes[1].grid(True, which="major", alpha=0.25); axes[1].legend(loc="lower left", fontsize=7.9)

    plt.tight_layout()
    fig.savefig("outputs/fig2_cross_order_interference.png", dpi=300)
    fig.savefig("outputs/fig2_cross_order_interference.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG. 3 (2x2): SymPy Maxwell Orders & Equilibrium-Free 3D MFS Verification
    # -------------------------------------------------------------------------
    e3 = data["exp3"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.7))
    ax0, ax1, ax2, ax3 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    for ax in [ax0, ax1, ax2, ax3]:
        style_ax(ax)

    for k, col, mk, lbl in [
        ("V.er",   C_NAVY, "o", r"$\mathbf{V}\cdot\mathbf{e}_r$"),
        ("V.echi", C_VERM, "s", r"$\mathbf{V}\cdot\mathbf{e}_\chi$"),
        ("|B|^2",  C_TEAL, "^", r"$|\mathbf{B}|^2$"),
        ("Jac",    C_MAG,  "d", r"$\sqrt{g}$"),
    ]:
        ax0.loglog(e3["r_maxw"], e3["res_maxw"][k], f"-{mk}", ms=6.2, mfc="white", mew=1.6, color=col,
                   label=rf"{lbl} ($r^{{{e3['ord_maxw'][k]:.2f}}}$)")
    ax0.loglog(e3["r_maxw"], 2.8e2 * e3["r_maxw"]**2, "k--", lw=1.0, alpha=0.65, label=r"$\propto r^2$")
    ax0.loglog(e3["r_maxw"], 9.0e2 * e3["r_maxw"]**3, "k:", lw=1.2, alpha=0.65, label=r"$\propto r^3$")
    ax0.set_xlabel(r"Minor radius $r$"); ax0.set_ylabel("Max 3D Maxwell Residual")
    ax0.set_title("(a) SymPy 2nd-Order 3D Maxwell Convergence")
    ax0.grid(True, which="major", alpha=0.25); ax0.legend(fontsize=7.9, ncol=2, loc="lower right")

    ax1.plot(e3["phi_norm"], 1e4 * e3["b_mfs_diff"], "-", color=C_NAVY, lw=2.4, label=r"3D MFS: $\langle B\rangle_\chi - B_{\mathrm{ax}}$")
    ax1.plot(e3["phi_norm"], 1e4 * e3["b_nae"], "--", color=C_VERM, lw=2.1, label=r"SymPy NAE: $r^2 \tilde{B}_{20}(\phi)$")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_xlabel(r"Normalized toroidal angle $\phi / (2\pi/N_{\mathrm{fp}})$")
    ax1.set_ylabel(r"Differential ripple ($\times 10^{-4}$)")
    ax1.set_title(rf"(b) 3D MFS vs SymPy $\tilde{{B}}_{{20}}$ ($R={e3['corr_b20']:.5f}$)")
    ax1.grid(True, alpha=0.25); ax1.legend(loc="upper center")

    ax2.plot(e3["phi_norm"], 1e4 * e3["b_ax_raw"], "-", color=C_VERM, lw=2.1, label=r"Raw $O(r^2)$ MFS: $\delta B_{\mathrm{ax}}^{\mathrm{raw}}$")
    ax2.plot(e3["phi_norm"], 1e4 * e3["area_pred"], "--", color=C_PURP, lw=1.8, label=rf"Area defect $-r_b^2\tilde{{\alpha}}_{{\mathrm{{area}}}}$ ($R={e3['corr_area']:.4f}$)")
    ax2.plot(e3["phi_norm"], 1e4 * e3["b_ax_ana"], "-.", color=C_TEAL, lw=2.0, label=r"Analytical area fix $s_{\mathrm{ana}}(\phi)$")
    ax2.plot(e3["phi_norm"], 1e4 * e3["b_ax_fb"], "-", color=C_NAVY, lw=2.3, label=r"MFS feedback fix $O(r_b^3)$")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel(r"Normalized toroidal angle $\phi / (2\pi/N_{\mathrm{fp}})$")
    ax2.set_ylabel(r"On-axis ripple $\delta B_{\mathrm{ax}}$ ($\times 10^{-4}$)")
    ax2.set_title(r"(c) On-Axis Ripple: Raw vs Analytical vs Feedback ($r_b=0.002$)")
    ax2.grid(True, alpha=0.25); ax2.legend(fontsize=7.8, loc="lower center", ncol=2)

    ax3.loglog(e3["rev_arr"], e3["ana_mfs"], "-", color=C_TEAL, lw=2.4, label=r"Analytical Theory ($\propto r^{7/3}$)")
    ax3.loglog(e3["rev_arr"], e3["raw_mfs"], "s--", ms=6.6, mfc="white", mew=1.6, color=C_VERM, label=r"3D MFS: Raw $O(r^2)$ boundary")
    ax3.loglog(e3["rev_arr"], e3["ana_fix"], "^-.", ms=6.6, mfc="white", mew=1.6, color=C_PURP, label=r"3D MFS: Analytical area fix")
    ax3.loglog(e3["rev_arr"], e3["fb_mfs"], "o-", ms=7.2, mfc="white", mew=1.9, color=C_NAVY, label=r"3D MFS: MFS feedback fix")
    rel0 = abs(e3["ana_mfs"][0] - e3["fb_mfs"][0]) / e3["fb_mfs"][0]
    ax3.annotate(rf"{rel0:.2%} err at $r_b=0.002$", xy=(e3["rev_arr"][0], e3["fb_mfs"][0]),
                 xytext=(e3["rev_arr"][0] * 1.45, e3["fb_mfs"][0] * 0.42),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.4), fontsize=9.0, color=C_NAVY, fontweight="bold")
    ax3.set_xlabel(r"Evaluation radius $r_{\mathrm{eval}} = 0.75\,r_b$")
    ax3.set_ylabel(r"Effective ripple $\epsilon_{\mathrm{eff}}$")
    ax3.set_title("(d) True 3D Vacuum MFS Convergence (QH)")
    ax3.grid(True, which="major", alpha=0.25); ax3.legend(fontsize=7.9, loc="upper left")

    plt.tight_layout()
    fig.savefig("outputs/fig3_sympy_and_mfs_flux_fix.png", dpi=300)
    fig.savefig("outputs/fig3_sympy_and_mfs_flux_fix.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG. 4: Spectral Bounce-Filter Optimization
    # -------------------------------------------------------------------------
    e4 = data["exp4"]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.35))
    for ax in axes:
        style_ax(ax)

    n_idx = np.arange(1, 7)
    w_bar = 0.26
    s0, sA, sB = e4["spec_dict"]["0: Initial QH"], e4["spec_dict"]["A: Trad std(B20)"], e4["spec_dict"]["B: Spectral Opt"]
    axes[0].bar(n_idx - w_bar, s0, width=w_bar, color="#b2babb", edgecolor="#666666", lw=0.6, label="Initial QH")
    axes[0].bar(n_idx, sA, width=w_bar, color=C_VERM, edgecolor="k", lw=0.5, label=r"Trad $\mathrm{std}(B_{20})$ Opt")
    axes[0].bar(n_idx + w_bar, sB, width=w_bar, color=C_NAVY, edgecolor="k", lw=0.5, label=r"Our Spectral $\mathcal{W}(\nu)$ Opt")
    axes[0].annotate(rf"${sA[0]/sB[0]:.1f}\times$", xy=(1 + w_bar, sB[0]), xytext=(1.55, sB[0] * 0.48),
                     arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.3), fontsize=9.0, color=C_NAVY, fontweight="bold")
    axes[0].set_yscale("log"); axes[0].set_xticks(n_idx); axes[0].set_ylim(2e-2, 25.0)
    axes[0].set_xlabel(r"Toroidal harmonic index $n$ ($\omega_n = n N_{\mathrm{fp}}$)")
    axes[0].set_ylabel(r"$|B_{20,n}|$ harmonic amplitude")
    axes[0].set_title(r"(a) Spectral Filtering of $B_{20}(\phi)$")
    axes[0].grid(True, which="major", alpha=0.25); axes[0].legend(fontsize=7.9, loc="upper right")

    axes[1].plot(e4["phi_norm"], e4["b20_0"], "--", color=C_GRAY, lw=1.8, label="Initial QH")
    axes[1].plot(e4["phi_norm"], e4["b20_A"], "-.", color=C_VERM, lw=2.0, label=r"Trad $\mathrm{std}(B_{20})$ Opt")
    axes[1].plot(e4["phi_norm"], e4["b20_B"], "-", color=C_NAVY, lw=2.3, label=r"Our Spectral Opt")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_xlabel(r"Normalized toroidal angle $\phi / (2\pi/N_{\mathrm{fp}})$")
    axes[1].set_ylabel(r"$\tilde{B}_{20}(\phi) = B_{20}(\phi) - \langle B_{20}\rangle$")
    axes[1].set_title(r"(b) Symmetry-Breaking $\tilde{B}_{20}(\phi)$ Profile")
    axes[1].grid(True, alpha=0.25); axes[1].legend(fontsize=8.0, loc="lower center")

    for nm, col, ls in [("0: Initial QH", C_GRAY, "--"), ("A: Trad std(B20)", C_VERM, "-."), ("B: Spectral Opt", C_NAVY, "-")]:
        dR_cs, Z_cs = e4["cs_dict"][nm]
        lbl_short = nm.split(": ")[1]
        axes[2].plot(dR_cs, Z_cs, ls=ls, color=col, lw=2.1, label=lbl_short)
    axes[2].scatter([0.0], [0.0], marker="+", s=65, color="k", lw=1.4, zorder=5)
    axes[2].set_aspect("equal")
    axes[2].set_xlabel(r"$R - R_{\mathrm{axis}}(0)$"); axes[2].set_ylabel(r"$Z$")
    axes[2].set_title(r"(c) Flux-Surface Cross-Sections ($\phi=0, r=0.04$)")
    axes[2].grid(True, alpha=0.25); axes[2].legend(fontsize=8.0, loc="upper right")

    plt.tight_layout()
    fig.savefig("outputs/fig4_spectral_optimization.png", dpi=300)
    fig.savefig("outputs/fig4_spectral_optimization.pdf")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIG. 5: Config C Poincare, 3D MFS vs 3D-Spec, Zoomed Budget Decomposition
    # -------------------------------------------------------------------------
    e5 = data["exp5"]
    imin = e5["imin_mfs"]
    b2c_opt = e5["b2c_vals"][imin]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.55))
    for ax in axes:
        style_ax(ax)

    # (a) Config C Poincare cross-sections (110 field periods)
    cols_p = [C_NAVY, C_TEAL, C_VERM, C_MAG]
    for (rv, Rp, Zp), col in zip(e5["poinc_surfs"], cols_p):
        axes[0].scatter(Rp, Zp, s=6.5, color=col, alpha=0.88, edgecolors="none", label=rf"$r={rv:.3f}$")
    axes[0].scatter([e5["R_ax_C"]], [0.0], marker="+", s=90, color="k", lw=1.6, zorder=5, label="Magnetic axis")
    axes[0].set_aspect("equal")
    axes[0].xaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_xlabel(r"$R$"); axes[0].set_ylabel(r"$Z$")
    axes[0].set_title(rf"(a) Config C Poincar$\acute{{\mathrm{{e}}}}$ ($\varphi=0, B_{{2c}}={b2c_opt:+.3f}$)")
    axes[0].grid(True, alpha=0.25); axes[0].legend(fontsize=7.6, markerscale=1.9, loc="upper right")

    # (b) True 3D MFS vs 3D-Extracted Spectral Reconstruction
    axes[1].axhline(e5["em0"], ls="-.", color=C_GRAY, lw=1.3, label=rf"Initial QH (${e5['em0']:.2e}$)")
    axes[1].semilogy(e5["b2c_vals"], e5["ana_sw"], "s--", ms=5.5, mfc="white", mew=1.4, color=C_TEAL, label=r"2nd-order NAE ($B_{20}$ only)")
    axes[1].semilogy(e5["b2c_vals"], e5["spec3d_sw"], "^-.", ms=6.2, mfc="white", mew=1.5, color=C_VERM, lw=1.9, label=r"3D-extracted spectral Eq. (7)")
    axes[1].semilogy(e5["b2c_vals"], e5["mfs_sw"], "o-", ms=6.6, mfc="white", mew=1.8, color=C_NAVY, lw=2.3, label=r"True 3D MFS $\epsilon_{\mathrm{eff}}$")
    axes[1].axvline(e5["B2c_B"], ls=":", color=C_GRAY, lw=1.2)
    axes[1].axvline(b2c_opt, ls="--", color=C_MAG, lw=1.3)
    axes[1].annotate(rf"${e5['em0']/e5['mfs_sw'][imin]:.1f}\times$ vs Init." + "\n" + rf"(${e5['emB']/e5['mfs_sw'][imin]:.2f}\times$ vs B)",
                     xy=(b2c_opt, e5["mfs_sw"][imin]), xytext=(b2c_opt - 0.55, 1.3e-5),
                     arrowprops=dict(arrowstyle="->", color=C_MAG, lw=1.4), fontsize=8.4, color=C_MAG, fontweight="bold")
    axes[1].set_ylim(2.2e-6, 4.0e-3)
    axes[1].set_xlabel(r"2nd-order shaping parameter $B_{2c}$")
    axes[1].set_ylabel(r"Effective ripple $\epsilon_{\mathrm{eff}}$")
    axes[1].set_title(r"(b) True 3D MFS vs 3D-Extracted Theory")
    axes[1].grid(True, which="major", alpha=0.25); axes[1].legend(fontsize=7.3, loc="lower left")

    # (c) Zoomed Direct 3D Budget Decomposition with Shaded Destructive-Interference Zone!
    sc = 1e6
    Stot = e5["Sm0_sw"] + e5["Smh_sw"] + e5["Scross_sw"]
    axes[2].axhspan(-2.2, 0.0, color="#fdebd0", alpha=0.55, zorder=0)
    axes[2].axhline(0.0, color="k", lw=0.9, alpha=0.75)
    axes[2].plot(e5["b2c_vals"], sc * e5["Sm0_sw"], "s--", ms=5.5, mfc="white", mew=1.4, color=C_TEAL, label=r"$S_{m=0}$ (2nd-order self)")
    axes[2].plot(e5["b2c_vals"], sc * e5["Smh_sw"], "^--", ms=5.8, mfc="white", mew=1.4, color=C_PURP, label=r"$S_{m\neq 0}$ (helical/3rd-order self)")
    axes[2].plot(e5["b2c_vals"], sc * e5["Scross_sw"], "d-", ms=6.0, mfc="white", mew=1.5, color=C_VERM, lw=2.2, label=r"$S_{\mathrm{cross}}$ (cross-order term)")
    axes[2].plot(e5["b2c_vals"], sc * Stot, "o-", ms=6.0, mfc="white", mew=1.6, color=C_NAVY, lw=2.3, label=r"$S_{\mathrm{tot}} = S_{m=0}+S_{m\neq 0}+S_{\mathrm{cross}}$")
    axes[2].axvline(b2c_opt, ls="--", color=C_MAG, lw=1.25)
    axes[2].text(-1.80, -1.65, r"Destructive ($S_{\mathrm{cross}} < 0$)", color="#a04000", fontsize=8.4, style="italic")
    axes[2].set_xlim(-2.05, 1.78)
    axes[2].set_ylim(-2.0, 3.2)
    axes[2].set_xlabel(r"2nd-order shaping parameter $B_{2c}$")
    axes[2].set_ylabel(r"Contribution to $\epsilon_{\mathrm{eff}}^{3/2}$ ($\times 10^{-6}$)")
    axes[2].set_title(r"(c) Direct 3D Spectral Budget Decomposition")
    axes[2].grid(True, alpha=0.25); axes[2].legend(fontsize=7.3, loc="upper center")

    plt.tight_layout()
    fig.savefig("outputs/fig5_mfs_poincare_and_detuning.png", dpi=300)
    fig.savefig("outputs/fig5_mfs_poincare_and_detuning.pdf")
    plt.close(fig)
    print("All 5 PoP-grade figures successfully rendered to ./outputs/fig1..fig5.{png,pdf}!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast preview simulation")
    parser.add_argument("--replot", action="store_true", help="Re-render figures in 2s from saved pickle")
    args = parser.parse_args()

    if args.replot:
        with open("outputs/paper_plot_data_v4.pkl", "rb") as f:
            data = pickle.load(f)
        generate_all_figures(data)
    else:
        data = run_all_experiments(quick=args.quick)
        generate_all_figures(data)


if __name__ == "__main__":
    main()