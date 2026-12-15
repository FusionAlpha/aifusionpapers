"""
rzf_mxh_paper_suite.py (v4 — Publication-Grade Final Suite)
===========================================================
Complete SymPy symbolic derivation, universal elliptic-integral constant table,
analytical vs. exact unexpanded numerical benchmark, and 5 publication figure
generator for:

  "Collisionless residual zonal flows at arbitrary radial wavelengths
   in Miller extended harmonic tokamak geometry"

Outputs:
  - rzf_mxh_results.txt
  - rzf_fig1_shapes_conv_eps.{png,pdf}
  - rzf_fig2_pt_nt_and_shafranov.{png,pdf}
  - rzf_fig3_squareness_and_asymmetry.{png,pdf}
  - rzf_fig4_wavelength_crossover.{png,pdf}
  - rzf_fig5_2d_maps.{png,pdf}

Requirements: numpy, scipy, sympy, matplotlib
"""

import sys
import warnings
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')  # Safe headless backend; remove if interactive GUI desired
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import j0, i0e, ellipk

warnings.filterwarnings("ignore")

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 11.5,
    'legend.fontsize': 8.3,
    'xtick.labelsize': 10.5,
    'ytick.labelsize': 10.5,
    'lines.linewidth': 2.0,
    'lines.markersize': 5.0,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})


# ==============================================================================
# 0. UNIFIED SHARED PARAMETER OBJECTS & HELPERS
# ==============================================================================
BASE_CONV_14 = {
    'kappa': 1.6,
    's_k': 0.3, 'eps': 0.2, 'dR0': -0.2, 'dZ0': 0.1,
    'c0': 0.1, 'rc0p': 0.1,
    'c1': 0.15, 'rc1p': 0.15,
    's1': 0.3, 'rs1p': 0.3,
    'c2': 0.1, 'rc2p': 0.1,
    's2': -0.15, 'rs2p': -0.15,
}

NT_CONV_14 = {
    'kappa': 1.4,
    's_k': 0.25, 'eps': 0.22, 'dR0': -0.18, 'dZ0': -0.08,
    'c0': -0.08, 'rc0p': -0.12,
    'c1': -0.12, 'rc1p': -0.10,
    's1': -0.32, 'rs1p': -0.25,
    'c2': -0.08, 'rc2p': 0.06,
    's2': 0.18, 'rs2p': 0.14,
}

# Single-source-of-truth Single-Null MXH equilibrium shared across Fig. 1, Table III, Table IV
SINGLE_NULL_MXH = {
    'kappa': 1.5, 'eps': 0.2, 'dR0': -0.15, 'dZ0': 0.05,
    's1': 0.30, 'rs1p': 0.30,
    's2': -0.10, 'rs2p': -0.10,
    'c0': 0.06, 'c1': 0.15, 'rc1p': 0.15,
    'c2': 0.08, 'rc2p': 0.08,
}


def fmt_s(val, nd=4):
    """Clean signed float formatter avoiding '-0.0000'."""
    if abs(val) < 0.5 * 10**(-nd):
        return f" {0.0:.{nd}f}"
    return f"{val:+.{nd}f}"


class TeeLogger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# ==============================================================================
# PART 1: SYMPY SYMBOLIC DERIVATION OF C_q^2 * M_pol AND alpha_tilde_m TO O(lam^2)
# ==============================================================================
def lp_add(a, b, sign=1):
    res = dict(a)
    for m, v in b.items():
        nv = sp.expand(res.get(m, sp.Integer(0)) + sign * v)
        if nv == 0:
            res.pop(m, None)
        else:
            res[m] = nv
    return res

def lp_scale(a, s):
    if s == 0:
        return {}
    return {m: sp.expand(v * s) for m, v in a.items() if sp.expand(v * s) != 0}

def lp_mul(a, b):
    res = {}
    for m1, v1 in a.items():
        for m2, v2 in b.items():
            m = m1 + m2
            res[m] = res.get(m, sp.Integer(0)) + v1 * v2
    return {m: sp.expand(v) for m, v in res.items() if sp.expand(v) != 0}

def lp_dth(a): return {m: sp.expand(sp.I * m * v) for m, v in a.items() if m != 0}
def lp_avg(a): return sp.expand(a.get(0, sp.Integer(0)))
def cos_lp(m): return {m: sp.Rational(1, 2), -m: sp.Rational(1, 2)}
def sin_lp(m): return {m: -sp.I / 2, -m: sp.I / 2}
def const_lp(c):
    c = sp.sympify(c)
    return {0: c} if c != 0 else {}

def t_add(a, b): return tuple(lp_add(a[k], b[k], 1) for k in range(3))
def t_sub(a, b): return tuple(lp_add(a[k], b[k], -1) for k in range(3))
def t_scale(a, s): return tuple(lp_scale(a[k], s) for k in range(3))
def t_mul(a, b):
    return (
        lp_mul(a[0], b[0]),
        lp_add(lp_mul(a[0], b[1]), lp_mul(a[1], b[0])),
        lp_add(lp_add(lp_mul(a[0], b[2]), lp_mul(a[1], b[1])), lp_mul(a[2], b[0])),
    )
def t_inv(a):
    inv0 = 1 / a[0][0]
    u1, u2 = lp_scale(a[1], inv0), lp_scale(a[2], inv0)
    return (const_lp(inv0), lp_scale(u1, -inv0), lp_scale(lp_add(lp_mul(u1, u1), u2, -1), inv0))
def t_div(a, b): return t_mul(a, t_inv(b))
def t_avg(a): return tuple(const_lp(lp_avg(x)) for x in a)
def t_dth(a): return tuple(lp_dth(x) for x in a)


def derive_symbolic_rzf_mxh():
    print("=" * 78)
    print("PART 1: SYMPY DERIVATION OF C_q^2 * M_pol AND alpha_tilde_m (N = 2)")
    print("=" * 78)

    kappa, eps = sp.symbols('kappa eps', positive=True)
    s_k, dR0, dZ0 = sp.symbols('s_k dR0 dZ0', real=True)
    c0, rc0p, c1, rc1p, s1, rs1p, c2, rc2p, s2, rs2p = sp.symbols(
        'c0 rc0p c1 rc1p s1 rs1p c2 rc2p s2 rs2p', real=True
    )
    all_small = [eps, dR0, dZ0, s_k, c0, rc0p, c1, rc1p, s1, rs1p, c2, rc2p, s2, rs2p]

    dth1 = lp_add(const_lp(c0), lp_add(
        lp_add(lp_scale(cos_lp(1), c1), lp_scale(sin_lp(1), s1)),
        lp_add(lp_scale(cos_lp(2), c2), lp_scale(sin_lp(2), s2)),
    ))
    rdth1 = lp_add(const_lp(rc0p), lp_add(
        lp_add(lp_scale(cos_lp(1), rc1p), lp_scale(sin_lp(1), rs1p)),
        lp_add(lp_scale(cos_lp(2), rc2p), lp_scale(sin_lp(2), rs2p)),
    ))
    dth1_sq = lp_mul(dth1, dth1)

    cos_thR = (cos_lp(1), lp_scale(lp_mul(sin_lp(1), dth1), -1), lp_scale(lp_mul(cos_lp(1), dth1_sq), -sp.Rational(1, 2)))
    sin_thR = (sin_lp(1), lp_mul(cos_lp(1), dth1), lp_scale(lp_mul(sin_lp(1), dth1_sq), -sp.Rational(1, 2)))

    R_th_r = t_dth(cos_thR)
    Z_th_kr = (cos_lp(1), {}, {})
    R_r = t_sub(t_add(({}, const_lp(dR0), {}), cos_thR), t_mul(sin_thR, ({}, rdth1, {})))
    Z_r_k = (sin_lp(1), lp_add(const_lp(dZ0 / kappa), lp_scale(sin_lp(1), s_k)), {})

    j = t_sub(t_mul(R_r, Z_th_kr), t_mul(R_th_r, Z_r_k))
    R_norm = (const_lp(1), lp_scale(cos_thR[0], eps), lp_scale(cos_thR[1], eps))

    C_q_k = t_avg(t_div(j, R_norm))
    Vol   = t_avg(t_mul(R_norm, j))

    Zth_sq = (lp_mul(cos_lp(1), cos_lp(1)), {}, {})
    Rth_sq_k2 = t_scale(t_mul(R_th_r, R_th_r), 1 / kappa**2)
    R_norm3 = t_mul(R_norm, t_mul(R_norm, R_norm))
    M_pol = t_div(t_avg(t_div(t_mul(R_norm3, t_add(Zth_sq, Rth_sq_k2)), j)), Vol)

    Cq2_Mpol = t_scale(t_mul(t_mul(C_q_k, C_q_k), M_pol), kappa**2)
    Cq2_Mpol_0 = sp.factor(lp_avg(Cq2_Mpol[0]))
    Cq2_Mpol_1 = sp.factor(lp_avg(Cq2_Mpol[1]) / Cq2_Mpol_0)
    Cq2_Mpol_2 = sp.expand(lp_avg(Cq2_Mpol[2]) / Cq2_Mpol_0)

    print("C_q^2 * M_pol = [(kappa^2+1)/2] * (1 + delta_pol^(1) + delta_pol^(2)):")
    print("  [0]        =", Cq2_Mpol_0)
    print("  delta^(1)  =", Cq2_Mpol_1)

    c0_only = sp.simplify(Cq2_Mpol_2.subs({v: 0 for v in all_small if v != c0}))
    assert c0_only == 0, f"Pure c0 failed invariance in C_q^2 M_pol: {c0_only}"
    print("  [PASS] Pure-c0 invariance in C_q^2 * M_pol through O(lambda^2) (c0^2 coeff == 0)!")

    Vol_expr = sp.expand(lp_avg(Vol[0]) + lp_avg(Vol[1]) + lp_avg(Vol[2]))
    Vol_eps0 = sp.expand(Vol_expr.subs(eps, 0))
    assert sp.simplify((Vol_expr - Vol_eps0) - (eps*dR0/2 - 3*eps*s1/8 - eps*rs1p/8)) == 0
    print("  [PASS] Exact flux-surface volume eps-shift: Vol - Vol(0) = eps*dR0/2 - 3*eps*s1/8 - eps*rs1p/8!")

    alpha_funcs = {}
    args_tup = (kappa, eps, dR0, dZ0, s_k, c0, rc0p, c1, rc1p, s1, rs1p, c2, rc2p, s2, rs2p)
    for m in [1, 2, 3, 4]:
        cos_mthR = (
            cos_lp(m),
            lp_scale(lp_mul(sin_lp(m), dth1), -m),
            lp_scale(lp_mul(cos_lp(m), dth1_sq), -sp.Rational(m**2, 2)),
        )
        am = t_scale(t_div(t_avg(t_mul(t_mul(R_norm, j), cos_mthR)), Vol), 2)
        a1, a2 = sp.expand(lp_avg(am[1])), sp.expand(lp_avg(am[2]))
        alpha_funcs[m] = sp.lambdify(args_tup, a1 + a2, 'numpy')

    Cq2_Mpol_expr = sp.expand(lp_avg(Cq2_Mpol[0]) + lp_avg(Cq2_Mpol[1]) + lp_avg(Cq2_Mpol[2]))
    Cq_expr = sp.expand(kappa * (lp_avg(C_q_k[0]) + lp_avg(C_q_k[1]) + lp_avg(C_q_k[2])))
    Mpol_expr = sp.expand(lp_avg(M_pol[0]) + lp_avg(M_pol[1]) + lp_avg(M_pol[2]))

    return {
        'Cq2_Mpol_fn': sp.lambdify(args_tup, Cq2_Mpol_expr, 'numpy'),
        'Cq_fn':       sp.lambdify(args_tup, Cq_expr, 'numpy'),
        'Mpol_fn':     sp.lambdify(args_tup, Mpol_expr, 'numpy'),
        'alpha_fns':   alpha_funcs,
    }


# ==============================================================================
# PART 2: EXACT UNIVERSAL CONSTANTS (TRUE CIRCULAR BASELINE + TRUE f_t BASIS)
# ==============================================================================
def compute_universal_tables():
    print("\n" + "=" * 78)
    print("PART 2: UNIVERSAL ELLIPTIC CONSTANTS (TRUE CIRCULAR BASELINE + f_t BASIS)")
    print("=" * 78)

    def eval_weights_at_eps(alpha_dict, eps_val):
        s_nodes, s_wts = np.polynomial.legendre.leggauss(192)
        gam = 10.0; sh_g = np.sinh(gam)
        thR = np.pi + np.pi * np.sinh(gam * s_nodes) / sh_g
        dth = s_wts * (np.pi * gam * np.cosh(gam * s_nodes) / sh_g) / (2.0 * np.pi)

        w = 1.0 + eps_val * np.cos(thR)
        for m, am in alpha_dict.items():
            w += am * np.cos(m * thR)
        wt = dth * w
        wt /= np.sum(wt)

        B = 1.0 / (1.0 + eps_val * np.cos(thR))
        B_max, B_min = 1.0 / (1.0 - eps_val), 1.0 / (1.0 + eps_val)
        inv_B2, B2_avg = float(np.sum(wt / B**2)), float(np.sum(wt * B**2))

        def p_rh(u):
            lam = (1.0 - u*u) / B_max
            den = np.sum(wt * B / np.sqrt(np.maximum(1.0 - lam * B, 1e-30)))
            return (2.0 * u / B_max) / den
        def p_ft(u):
            lam = (1.0 - u*u) / B_max
            den = np.sum(wt * np.sqrt(np.maximum(1.0 - lam * B, 1e-30)))
            return (2.0 * u / B_max) * lam / den

        I_RH = inv_B2 - 1.5 * quad(p_rh, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=250)[0]
        f_t  = 1.0 - 0.75 * B2_avg * quad(p_ft, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=250)[0]

        psi_nodes, psi_wts = np.polynomial.legendre.leggauss(64)
        psi_g, psi_w = 0.5*np.pi*psi_nodes, 0.5*np.pi*psi_wts
        sin_p, cos_p = np.sin(psi_g), np.cos(psi_g)

        def fbw_pass(u):
            lam = (1.0 - u*u) / B_max
            sq = np.sqrt(np.maximum(1.0 - lam * B, 1e-30))
            wloc = wt * B / sq; tb = np.sum(wloc); wn = wloc / tb; q = sq / B
            q1, q2 = np.sum(wn * q), np.sum(wn * q**2)
            q3, q4 = np.sum(wn * q**3), np.sum(wn * q**4)
            return (2.0 * u / B_max) * tb * (q4/12.0 + 0.25*q2**2 - q1*q3/3.0)

        def fbw_trap(u):
            lam = 1.0/B_max + (1.0/B_min - 1.0/B_max)*(u*u)
            th_tp = np.arccos(np.clip((lam - 1.0)/eps_val, -1.0, 1.0))
            th_t = th_tp * sin_p
            w_t = 1.0 + eps_val * np.cos(th_t)
            for m, am in alpha_dict.items():
                w_t += am * np.cos(m * th_t)
            B_t = 1.0 / (1.0 + eps_val * np.cos(th_t))
            sq_t = np.sqrt(np.maximum(1.0 - lam * B_t, 1e-30))
            meas = (psi_w * th_tp * cos_p / (2.0 * np.pi)) * w_t * B_t / sq_t
            tb = np.sum(meas); wn = meas / tb
            q2, q4 = np.sum(wn*(sq_t/B_t)**2), np.sum(wn*(sq_t/B_t)**4)
            return 2.0*(1.0/B_min - 1.0/B_max)*u * tb * (q4/12.0 + 0.25*q2**2)

        I_FBW = (15.0/8.0) * (
            quad(fbw_pass, 0.0, 1.0, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
            + quad(fbw_trap, 0.0, 1.0, epsabs=1e-13, epsrel=1e-11, limit=200)[0]
        )
        return I_RH / eps_val**1.5, f_t / np.sqrt(eps_val), I_FBW / eps_val**2.5

    eps_pts = np.array([1e-4, 4e-4, 1.6e-3])
    V_rh = np.vstack([np.ones(3), np.sqrt(eps_pts), eps_pts]).T
    vals_rh = np.array([eval_weights_at_eps({}, ep) for ep in eps_pts])
    c_rh_eps = np.linalg.solve(V_rh, vals_rh[:, 0])
    b_fb_eps = np.linalg.solve(V_rh, vals_rh[:, 2])

    eps_ft = np.array([1e-3, 4e-3, 1.6e-2])
    V_ft = np.vstack([np.ones(3), eps_ft, eps_ft**1.5]).T
    vals_ft = np.array([eval_weights_at_eps({}, ep)[1] for ep in eps_ft])
    d_t_eps = np.linalg.solve(V_ft, vals_ft)

    print(f"  Circular I_RH  / eps^(3/2) = {c_rh_eps[0]:.6f} + ({fmt_s(c_rh_eps[1], 6)})*sqrt(eps) + ({fmt_s(c_rh_eps[2], 6)})*eps")
    print(f"  Circular f_t   / eps^(1/2) = {d_t_eps[0]:.6f} + ({fmt_s(d_t_eps[1], 6)})*eps + ({fmt_s(d_t_eps[2], 6)})*eps^(3/2)")
    print(f"  Circular I_FBW / eps^(5/2) = {b_fb_eps[0]:.6f} + ({fmt_s(b_fb_eps[1], 6)})*sqrt(eps) + ({fmt_s(b_fb_eps[2], 6)})*eps")

    da = 2e-3
    c_m_poly, d_m_poly, b_m_poly = {}, {}, {}
    c_mm, d_mm = {}, {}
    print("\n  Harmonic sensitivities (I_RH in [1, sqrt(e), e]; f_t in [1, e, e^1.5]):")
    for m in [1, 2, 3, 4]:
        s_rh, s_fb, q_rh = [], [], []
        for idx, ep in enumerate(eps_pts):
            rp = eval_weights_at_eps({m: +da}, ep)
            rm = eval_weights_at_eps({m: -da}, ep)
            s_rh.append((rp[0] - rm[0]) / (2 * da))
            s_fb.append((rp[2] - rm[2]) / (2 * da))
            if idx < 2:
                q_rh.append(0.5 * (rp[0] + rm[0] - 2*vals_rh[idx, 0]) / da**2)
        s_ft, q_ft = [], []
        for idx, ep in enumerate(eps_ft):
            rp_f = eval_weights_at_eps({m: +da}, ep)[1]
            rm_f = eval_weights_at_eps({m: -da}, ep)[1]
            s_ft.append((rp_f - rm_f) / (2 * da))
            if idx < 2:
                q_ft.append(0.5 * (rp_f + rm_f - 2*vals_ft[idx]) / da**2)

        c_m_poly[m] = np.linalg.solve(V_rh, s_rh)
        b_m_poly[m] = np.linalg.solve(V_rh, s_fb)
        d_m_poly[m] = np.linalg.solve(V_ft, s_ft)
        c_mm[m] = 2.0 * q_rh[0] - q_rh[1]
        d_mm[m] = (4.0 * q_ft[0] - q_ft[1]) / 3.0
        print(f"    m={m}: c_m^RH=({fmt_s(c_m_poly[m][0],5)}, {fmt_s(c_m_poly[m][1],4)}, {fmt_s(c_m_poly[m][2],4)}) c_mm={fmt_s(c_mm[m],4)} | "
              f"d_m^t=({fmt_s(d_m_poly[m][0],5)}, {fmt_s(d_m_poly[m][1],4)}, {fmt_s(d_m_poly[m][2],4)}) d_mm={fmt_s(d_mm[m],4)} | "
              f"b_m^FBW={fmt_s(b_m_poly[m][0],5)}")

    rpp = eval_weights_at_eps({1: +da, 2: +da}, 1e-4)
    rpm = eval_weights_at_eps({1: +da, 2: -da}, 1e-4)
    rmp = eval_weights_at_eps({1: -da, 2: +da}, 1e-4)
    rmm = eval_weights_at_eps({1: -da, 2: -da}, 1e-4)
    c12 = (rpp[0] - rpm[0] - rmp[0] + rmm[0]) / (4 * da**2)
    d12 = (rpp[1] - rpm[1] - rmp[1] + rmm[1]) / (4 * da**2)
    print(f"    Cross (m=1,2): c_12^RH = {fmt_s(c12,5)}, d_12^t = {fmt_s(d12,5)}")

    print("\n  Small-shaping relative sensitivity d(ln S_neo)/d(param) at kappa=1, eps->0:")
    print(f"    d(ln S_neo)/d(kappa)        = -1.0000")
    print(f"    d(ln S_neo)/d(R_0')         = {fmt_s(c_m_poly[1][0]/c_rh_eps[0], 4)}")
    print(f"    d(ln S_neo)/d(s_1) [rs1'=s1]= {fmt_s(-c_m_poly[1][0]/c_rh_eps[0], 4)}")
    print(f"    d(ln S_neo)/d(s_1) [rs1'=0] = {fmt_s(-0.75*c_m_poly[1][0]/c_rh_eps[0], 4)}")

    return {
        'c_rh_eps': c_rh_eps, 'd_t_eps': d_t_eps, 'b_fb_eps': b_fb_eps,
        'c_m_poly': c_m_poly, 'd_m_poly': d_m_poly, 'b_m_poly': b_m_poly,
        'c_mm': c_mm, 'd_mm': d_mm, 'c12': c12, 'd12': d12,
    }


# ==============================================================================
# PART 3: CANCELLATION-FREE, DESINGULARIZED NUMERICAL MXH RZF SOLVER
# ==============================================================================
def one_minus_j0(x):
    x2 = x * x
    return np.where(x2 < 2.5e-3, x2*(0.25 - x2*(1.0/64.0 - x2/2304.0)), 1.0 - j0(x))

def one_minus_gamma0(b):
    return np.where(b < 1e-3, b*(1.0 - b*(0.75 - b*(5.0/12.0 - b*35.0/192.0))), 1.0 - i0e(b))

class MXHEquilibrium:
    def __init__(self, params, q=2.0, include_Bp=True):
        self.p = params
        self.kappa = params.get('kappa', 1.0); self.s_k = params.get('s_k', 0.0)
        self.eps   = params.get('eps', 0.15);  self.dR0 = params.get('dR0', 0.0); self.dZ0 = params.get('dZ0', 0.0)
        self.c0    = params.get('c0', 0.0);    self.rc0p = params.get('rc0p', 0.0)
        self.c1    = params.get('c1', 0.0);    self.rc1p = params.get('rc1p', 0.0)
        self.s1    = params.get('s1', 0.0);    self.rs1p = params.get('rs1p', 0.0)
        self.c2    = params.get('c2', 0.0);    self.rc2p = params.get('rc2p', 0.0)
        self.s2    = params.get('s2', 0.0);    self.rs2p = params.get('rs2p', 0.0)
        self.q = q; self.include_Bp = include_Bp

        th_f = np.linspace(0.0, 2.0*np.pi, 4096, endpoint=False)
        R_n, J_r, _, _ = self._raw_geom(th_f)
        if np.any(J_r <= 0.0):
            raise ValueError("Invalid MXH equilibrium (J_RZ <= 0)!")
        self.C_q = float(np.mean(J_r / R_n))
        self.Vol = float(np.mean(R_n * J_r))

        B_f = self.B_field(th_f)
        i_min, i_max = int(np.argmin(B_f)), int(np.argmax(B_f))
        dth_f = 2.0*np.pi / len(th_f)
        rmin = minimize_scalar(lambda t: float(self.B_field(t)),
                               bounds=(th_f[i_min]-2*dth_f, th_f[i_min]+2*dth_f), method='bounded', options={'xatol': 1e-13})
        rmax = minimize_scalar(lambda t: -float(self.B_field(t)),
                               bounds=(th_f[i_max]-2*dth_f, th_f[i_max]+2*dth_f), method='bounded', options={'xatol': 1e-13})
        self.th_min = float(rmin.x % (2.0*np.pi)); self.B_min = float(rmin.fun)
        th_mx = float(rmax.x % (2.0*np.pi)); self.B_max = float(-rmax.fun)
        self.th_max_right = th_mx if th_mx > self.th_min else th_mx + 2.0*np.pi
        self.th_max_left  = self.th_max_right - 2.0*np.pi

    def _raw_geom(self, th):
        dth = self.c0 + self.c1*np.cos(th) + self.s1*np.sin(th) + self.c2*np.cos(2*th) + self.s2*np.sin(2*th)
        dth_dth = -self.c1*np.sin(th) + self.s1*np.cos(th) - 2*self.c2*np.sin(2*th) + 2*self.s2*np.cos(2*th)
        rdth_dr = self.rc0p + self.rc1p*np.cos(th) + self.rs1p*np.sin(th) + self.rc2p*np.cos(2*th) + self.rs2p*np.sin(2*th)
        th_R = th + dth
        R_norm = 1.0 + self.eps * np.cos(th_R)
        R_th_r = -np.sin(th_R) * (1.0 + dth_dth)
        Z_th_r = self.kappa * np.cos(th)
        R_r    = self.dR0 + np.cos(th_R) - np.sin(th_R) * rdth_dr
        Z_r    = self.dZ0 + self.kappa * (1.0 + self.s_k) * np.sin(th)
        J_r    = R_r * Z_th_r - R_th_r * Z_r
        grad_r = np.sqrt((Z_th_r**2 + R_th_r**2) / (J_r**2))
        return R_norm, J_r, grad_r, th_R

    def contour_RZ(self, N_pts=512):
        th = np.linspace(0.0, 2.0*np.pi, N_pts + 1)
        dth = self.c0 + self.c1*np.cos(th) + self.s1*np.sin(th) + self.c2*np.cos(2*th) + self.s2*np.sin(2*th)
        return np.cos(th + dth), self.kappa * np.sin(th)

    def eval_fields(self, th):
        R_norm, J_r, grad_r, _ = self._raw_geom(th)
        Bt = 1.0 / R_norm
        B = np.sqrt(Bt**2 + ((self.eps*self.C_q/self.q)*grad_r/R_norm)**2) if self.include_Bp else Bt
        return B, grad_r, (R_norm * J_r) / self.Vol

    def B_field(self, th):
        return self.eval_fields(th)[0]

    def exact_long_wavelength(self):
        s_nodes, s_wts = np.polynomial.legendre.leggauss(192)
        gam = 10.0; sh_g = np.sinh(gam)
        th_p = self.th_max_right + np.pi * np.sinh(gam*s_nodes)/sh_g
        dth_p = s_wts * (np.pi*gam*np.cosh(gam*s_nodes)/sh_g)/(2.0*np.pi)
        B_p, gr_p, w_p = self.eval_fields(th_p)
        wt_fs = dth_p * w_p
        M_pol = float(np.sum(wt_fs * (gr_p**2)/(B_p**2)))
        M_inv1 = float(np.sum(wt_fs * B_p / gr_p))
        inv_B2, B2_avg = float(np.sum(wt_fs/B_p**2)), float(np.sum(wt_fs*B_p**2))

        def pass_rh(u):
            lam = (1.0 - u*u)/self.B_max
            return (2.0*u/self.B_max) / np.sum(wt_fs*B_p/np.sqrt(np.maximum(1.0-lam*B_p, 1e-30)))
        def pass_ft(u):
            lam = (1.0 - u*u)/self.B_max
            return (2.0*u/self.B_max)*lam / np.sum(wt_fs*np.sqrt(np.maximum(1.0-lam*B_p, 1e-30)))

        I_RH = inv_B2 - 1.5*quad(pass_rh, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=250)[0]
        f_t  = 1.0 - 0.75*B2_avg*quad(pass_ft, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12, limit=250)[0]
        S_neo = (self.q**2 / (self.eps**2 * self.C_q**2 * M_pol)) * I_RH
        return {'R_ZF0': 1.0/(1.0+S_neo), 'S_neo0': S_neo, 'I_RH': I_RH, 'f_t': f_t,
                'M_pol': M_pol, 'M_inv1': M_inv1, 'C_q': self.C_q, 'Cq2_Mpol': self.C_q**2*M_pol}

    def exact_arbitrary_kr(self, kr_list, N_s_pass=128, N_psi_trap=56, N_lam_p=48, N_lam_t=48, N_u=36):
        s_nodes, s_wts = np.polynomial.legendre.leggauss(N_s_pass)
        gam = 10.0; sh_g = np.sinh(gam)
        th_p = self.th_max_right + np.pi * np.sinh(gam*s_nodes)/sh_g
        dth_p = s_wts * (np.pi*gam*np.cosh(gam*s_nodes)/sh_g)/(2.0*np.pi)
        B_p, gr_p, w_p = self.eval_fields(th_p)
        wt_fs_p = dth_p * w_p

        u_nodes, u_wts = np.polynomial.legendre.leggauss(N_u)
        u_grid = 3.0*(u_nodes + 1.0)
        u_w = 3.0*u_wts*(4.0/np.sqrt(np.pi))*(u_grid**2)*np.exp(-u_grid**2)

        gl_p, gw_p = np.polynomial.legendre.leggauss(N_lam_p)
        up = 0.5*(gl_p + 1.0); lam_p = (1.0 - up**2)/self.B_max; dlam_p = 0.5*gw_p*(2.0*up/self.B_max)
        gl_t, gw_t = np.polynomial.legendre.leggauss(N_lam_t)
        ut = 0.5*(gl_t + 1.0); lam_t = 1.0/self.B_max + (1.0/self.B_min - 1.0/self.B_max)*(ut**2)
        dlam_t = 0.5*gw_t*2.0*(1.0/self.B_min - 1.0/self.B_max)*ut

        psi_n, psi_w_raw = np.polynomial.legendre.leggauss(N_psi_trap)
        psi_g, psi_w = 0.5*np.pi*psi_n, 0.5*np.pi*psi_w_raw
        sin_psi, cos_psi = np.sin(psi_g), np.cos(psi_g)

        trap_cache = []
        for lam, dl in zip(lam_t, dlam_t):
            f_tp = lambda t: 1.0 - lam*float(self.B_field(t))
            th1 = brentq(f_tp, self.th_max_left, self.th_min, xtol=1e-13, rtol=1e-13)
            th2 = brentq(f_tp, self.th_min, self.th_max_right, xtol=1e-13, rtol=1e-13)
            mid, half = 0.5*(th1+th2), 0.5*(th2-th1)
            th_t = mid + half*sin_psi
            B_t, gr_t, w_t = self.eval_fields(th_t)
            sq_t = np.sqrt(np.maximum(1.0 - lam*B_t, 1e-30))
            meas = (psi_w*half*cos_psi/(2.0*np.pi))*w_t*B_t/sq_t
            tb = float(np.sum(meas))
            trap_cache.append((lam, dl, tb, meas/tb, B_t, gr_t, sq_t))

        out = []
        for kr in kr_list:
            b_i = 0.5*(kr**2)*(gr_p**2)/(B_p**2)
            chi_cl = float(np.sum(wt_fs_p * one_minus_gamma0(b_i)))
            kr_pol_Cq = (kr * self.q / self.eps) / self.C_q
            chi_tot = 0.0
            for lam, dl in zip(lam_p, dlam_p):
                sq = np.sqrt(np.maximum(1.0 - lam*B_p, 1e-30))
                wt = wt_fs_p*B_p/sq; tb = float(np.sum(wt)); wn = wt/tb
                qh = kr_pol_Cq*sq/B_p; qt = qh - float(np.sum(wn*qh))
                bh = kr*gr_p*np.sqrt(lam*B_p)/B_p
                dJ0 = one_minus_j0(u_grid[:, None]*bh[None, :]); J0v = 1.0 - dJ0
                Qarg = u_grid[:, None]*qt[None, :]
                dR = np.sum(wn[None, :]*(dJ0 + 2.0*J0v*np.sin(0.5*Qarg)**2), axis=1)
                dI = np.sum(wn[None, :]*(J0v*np.sin(Qarg)), axis=1)
                chi_tot += 0.5*dl*tb*float(np.sum(u_w*(2.0*dR - dR**2 - dI**2)))
            for lam, dl, tb, wn, B_t, gr_t, sq_t in trap_cache:
                qh = kr_pol_Cq*sq_t/B_t; bh = kr*gr_t*np.sqrt(lam*B_t)/B_t
                dJ0 = one_minus_j0(u_grid[:, None]*bh[None, :]); J0v = 1.0 - dJ0
                Qarg = u_grid[:, None]*qh[None, :]
                dR = np.sum(wn[None, :]*(dJ0 + 2.0*J0v*np.sin(0.5*Qarg)**2), axis=1)
                chi_tot += 0.5*dl*tb*float(np.sum(u_w*(2.0*dR - dR**2)))
            out.append(chi_cl / chi_tot)
        return np.array(out)


# ==============================================================================
# PART 4: UNIFIED CLOSED-FORM ANALYTICAL MXH RZF MODEL (WITH EXACT M_{-1})
# ==============================================================================
def analytical_rzf_mxh(params, q, sym_fns, univ, kr_list=None):
    kappa = params.get('kappa', 1.0); s_k = params.get('s_k', 0.0)
    eps   = params.get('eps', 0.15);  dR0 = params.get('dR0', 0.0); dZ0 = params.get('dZ0', 0.0)
    c0    = params.get('c0', 0.0);    rc0p = params.get('rc0p', 0.0)
    c1    = params.get('c1', 0.0);    rc1p = params.get('rc1p', 0.0)
    s1    = params.get('s1', 0.0);    rs1p = params.get('rs1p', 0.0)
    c2    = params.get('c2', 0.0);    rc2p = params.get('rc2p', 0.0)
    s2    = params.get('s2', 0.0);    rs2p = params.get('rs2p', 0.0)

    args = (kappa, eps, dR0, dZ0, s_k, c0, rc0p, c1, rc1p, s1, rs1p, c2, rc2p, s2, rs2p)
    Cq2_Mpol = float(sym_fns['Cq2_Mpol_fn'](*args))
    C_q      = float(sym_fns['Cq_fn'](*args))
    M_pol    = float(sym_fns['Mpol_fn'](*args))
    am = {m: float(sym_fns['alpha_fns'][m](*args)) for m in [1, 2, 3, 4]}

    am_shape = dict(am)
    am_shape[1] = am[1] - eps

    se = np.sqrt(eps)
    def eval_rh(p3): return p3[0] + p3[1]*se + p3[2]*eps
    def eval_ft(p3): return p3[0] + p3[1]*eps + p3[2]*(eps**1.5)

    I_RH_fac = (eval_rh(univ['c_rh_eps'])
                + sum(eval_rh(univ['c_m_poly'][m])*am_shape[m] + univ['c_mm'][m]*am_shape[m]**2 for m in [1, 2, 3, 4])
                + univ['c12']*am_shape[1]*am_shape[2])
    ft_fac   = (eval_ft(univ['d_t_eps'])
                + sum(eval_ft(univ['d_m_poly'][m])*am_shape[m] + univ['d_mm'][m]*am_shape[m]**2 for m in [1, 2, 3, 4])
                + univ['d12']*am_shape[1]*am_shape[2])
    FBW_fac  = (eval_rh(univ['b_fb_eps'])
                + sum(eval_rh(univ['b_m_poly'][m])*am_shape[m] for m in [1, 2, 3, 4]))

    I_RH  = (eps**1.5) * I_RH_fac
    f_t   = se * ft_fac
    I_FBW = (eps**2.5) * FBW_fac

    S_neo0 = (q**2 / (eps**2 * Cq2_Mpol)) * I_RH
    R_ZF0  = 1.0 / (1.0 + S_neo0)

    # Exact eps-separated short-wavelength factor M_{-1} = <B/(B0*|grad r|)>_FS
    m_ell = 1.0 - 1.0/(kappa**2) if kappa >= 1.0 else 1.0 - kappa**2
    M_inv1_ell = (2.0/np.pi) * ellipk(m_ell) * (1.0 if kappa >= 1.0 else 1.0/kappa)
    M_pol_ell = (kappa**2 + 1.0) / (2.0 * kappa**2)
    args_eps0 = (kappa, 0.0, dR0, dZ0, s_k, c0, rc0p, c1, rc1p, s1, rs1p, c2, rc2p, s2, rs2p)
    M_pol_eps0 = float(sym_fns['Mpol_fn'](*args_eps0))
    vol_ratio_eps = 1.0 - 0.5*eps*dR0 + 0.375*eps*s1 + 0.125*eps*rs1p
    M_inv1 = M_inv1_ell * np.sqrt(M_pol_ell / M_pol_eps0) * vol_ratio_eps

    out = {'R_ZF0': R_ZF0, 'S_neo0': S_neo0, 'I_RH': I_RH, 'f_t': f_t, 'I_FBW': I_FBW,
           'Cq2_Mpol': Cq2_Mpol, 'C_q': C_q, 'M_pol': M_pol, 'M_inv1': M_inv1, 'am': am}

    if kr_list is not None:
        gam_flr = M_inv1 * np.sqrt(M_pol)
        R_kr = []
        for kr in kr_list:
            b_bar = 0.5 * (kr**2) * M_pol
            chi_cl = gam_flr * one_minus_gamma0(b_bar) + (1.0 - gam_flr) * (1.0 - np.exp(-b_bar))
            one_m_cl = 1.0 - chi_cl
            kr_pol_Cq = (kr * q / eps) / C_q
            chi_n2 = 0.5 * (kr_pol_Cq**2) * I_RH
            fbw_ratio = max(2.0 * I_FBW / I_RH - 0.5 * I_RH, 0.0) * (kr_pol_Cq**2)
            chi_neo = (one_m_cl * chi_n2) / (one_m_cl * (1.0 + fbw_ratio) + chi_n2)
            R_kr.append(chi_cl / (chi_cl + chi_neo))
        out['R_ZF_kr'] = np.array(R_kr)
    return out


def find_crossover_kr(kr_arr, diff_arr):
    """Finds log-linearly interpolated k_r where diff_arr crosses 0.0."""
    for i in range(len(diff_arr) - 1):
        if diff_arr[i] * diff_arr[i + 1] <= 0.0:
            t = abs(diff_arr[i]) / (abs(diff_arr[i]) + abs(diff_arr[i + 1]) + 1e-30)
            return float(np.exp((1.0 - t) * np.log(kr_arr[i]) + t * np.log(kr_arr[i + 1])))
    return np.nan


def save_fig(fig, name):
    fig.savefig(f"{name}.png")
    fig.savefig(f"{name}.pdf")
    plt.close(fig)
    print(f"Generated {name}.png and {name}.pdf")


# ==============================================================================
# PART 5: MAIN EXECUTION (BENCHMARKS + ALL 5 PUBLICATION FIGURES)
# ==============================================================================
def main():
    sym_fns = derive_symbolic_rzf_mxh()
    univ = compute_universal_tables()

    # --- TABLE III: Long-wavelength Analytical vs Exact (Bp OFF & Bp ON) ---
    print("\n" + "=" * 78)
    print("PART 3: ANALYTICAL vs EXACT LONG-WAVELENGTH BENCHMARK (eps=0.2, q=2.0)")
    print("=" * 78)
    cfgs = [
        ("Circular (k=1)",         {'kappa': 1.0, 'eps': 0.2}),
        ("Pure Ellipse (k=1.5)",   {'kappa': 1.5, 'eps': 0.2}),
        ("Pure Ellipse (k=2.0)",   {'kappa': 2.0, 'eps': 0.2}),
        ("Elong. shear (s_k=0.3)", {'kappa': 1.5, 'eps': 0.2, 's_k': 0.3}),
        ("Shafranov (dR0=-0.2)",   {'kappa': 1.5, 'eps': 0.2, 'dR0': -0.2}),
        ("PT (s1=+0.30)",          {'kappa': 1.5, 'eps': 0.2, 's1': +0.30, 'rs1p': +0.30}),
        ("NT (s1=-0.30)",          {'kappa': 1.5, 'eps': 0.2, 's1': -0.30, 'rs1p': -0.30}),
        ("Squareness (s2=-0.20)",  {'kappa': 1.5, 'eps': 0.2, 's2': -0.20, 'rs2p': -0.20}),
        ("Pure Tilt (c0=+0.20)",   {'kappa': 1.5, 'eps': 0.2, 'c0': +0.20}),
        ("Up-Down Asym (c1=0.25)", {'kappa': 1.5, 'eps': 0.2, 'c1': 0.25, 'rc1p': 0.25}),
        ("Single-Null Full MXH",   SINGLE_NULL_MXH),
    ]
    print(f"{'Config':24s} | {'RZF(Bt)':>7s} {'RZF(Bp)':>7s} {'RZF(An)':>7s} {'ErrBt%':>6s} | "
          f"{'ft(Bt)':>6s} {'ft(An)':>6s} {'Errft%':>6s} | {'M-1(Ex)':>7s} {'M-1(An)':>7s}")
    print("-" * 108)
    for name, p in cfgs:
        lw_bt = MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()
        lw_bp = MXHEquilibrium(p, q=2.0, include_Bp=True).exact_long_wavelength()
        an = analytical_rzf_mxh(p, 2.0, sym_fns, univ)
        err_r = 100.0 * abs(an['R_ZF0'] - lw_bt['R_ZF0']) / lw_bt['R_ZF0']
        err_f = 100.0 * abs(an['f_t'] - lw_bt['f_t']) / lw_bt['f_t']
        print(f"{name:24s} | {lw_bt['R_ZF0']:7.4f} {lw_bp['R_ZF0']:7.4f} {an['R_ZF0']:7.4f} {err_r:5.2f}% | "
              f"{lw_bt['f_t']:6.4f} {an['f_t']:6.4f} {err_f:5.2f}% | {lw_bt['M_inv1']:7.4f} {an['M_inv1']:7.4f}")

    # --- TABLE II: O(lambda^3) Convergence (All 14 Small Parameters) ---
    print("\n" + "=" * 78)
    print("PART 4: O(lambda^3) CONVERGENCE TABLE (ALL 14 SMALL PARAMETERS)")
    print("=" * 78)
    for sc in [1.0, 0.5, 0.25, 0.1, 0.05]:
        p = {k: (v if k == 'kappa' else sc*v) for k, v in BASE_CONV_14.items()}
        ex = MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()
        an = analytical_rzf_mxh(p, 2.0, sym_fns, univ)
        print(f"  lam={sc:4.2f} | |d(Cq^2*Mpol)|={abs(an['Cq2_Mpol']-ex['Cq2_Mpol']):.2e} | "
              f"|dC_q|={abs(an['C_q']-ex['C_q']):.2e} | |dM_pol|={abs(an['M_pol']-ex['M_pol']):.2e}")

    # --- TABLE IV: Arbitrary-k_r Unified Pade Benchmark + k_r=1e-4 Consistency Check ---
    print("\n" + "=" * 78)
    print("PART 5: ARBITRARY-k_r UNIFIED PADE BENCHMARK (eps=0.2, q=2.0, Bp OFF)")
    print("=" * 78)
    kr_bench = [0.001, 0.05, 0.15, 0.4, 1.0, 3.0]
    print("  k_r*rho_ti0 :", " | ".join(f"{v:6.3g}" for v in kr_bench))
    for name, p in [
        ("Circular (k=1)",         {'kappa': 1.0, 'eps': 0.2}),
        ("Pure Ellipse (k=1.5)",   {'kappa': 1.5, 'eps': 0.2}),
        ("PT (s1=+0.35)",          {'kappa': 1.5, 'eps': 0.2, 's1': +0.35, 'rs1p': +0.35}),
        ("NT (s1=-0.35)",          {'kappa': 1.5, 'eps': 0.2, 's1': -0.35, 'rs1p': -0.35}),
        ("Squareness (s2=-0.20)",  {'kappa': 1.5, 'eps': 0.2, 's2': -0.20, 'rs2p': -0.20}),
        ("Pure Tilt (c0=+0.20)",   {'kappa': 1.5, 'eps': 0.2, 'c0': +0.20}),
        ("Single-Null Full MXH",   SINGLE_NULL_MXH),
    ]:
        eq_i = MXHEquilibrium(p, q=2.0, include_Bp=False)
        lw_i = eq_i.exact_long_wavelength()['R_ZF0']
        ex_1e4 = eq_i.exact_arbitrary_kr([1e-4])[0]
        ex_kr = eq_i.exact_arbitrary_kr(kr_bench)
        an_kr = analytical_rzf_mxh(p, 2.0, sym_fns, univ, kr_list=kr_bench)['R_ZF_kr']
        rel_err = 100.0 * np.abs(an_kr - ex_kr) / ex_kr
        print(f"  {name:22s} Ex : " + " | ".join(f"{v:6.4f}" for v in ex_kr) + f"  (|R(1e-4)-R0|={abs(ex_1e4-lw_i):.1e})")
        print(f"  {name:22s} An : " + " | ".join(f"{v:6.4f}" for v in an_kr) + f"  (max={np.max(rel_err):.1f}%)")

    # ==========================================================================
    # PART 6: GENERATE ALL 5 POLISHED PUBLICATION FIGURES
    # ==========================================================================
    print("\n" + "=" * 78)
    print("PART 6: GENERATING ALL 5 PUBLICATION FIGURES (PNG + PDF)")
    print("=" * 78)

    # --- FIG 1 (3-PANEL): MXH Flux Surfaces + O(lam^3) Convergence + Finite-eps ---
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.6, 4.6))

    shape_cfgs = [
        (r'Pure Ellipse ($\kappa=1.5$)',   {'kappa': 1.5}, '#444444', '--'),
        (r'Positive Triang. ($s_1=+0.35$)',{'kappa': 1.5, 's1': +0.35}, '#1f77b4', '-'),
        (r'Negative Triang. ($s_1=-0.35$)',{'kappa': 1.5, 's1': -0.35}, '#d62728', '-'),
        (r'Squareness ($s_2=-0.20$)',      {'kappa': 1.5, 's2': -0.20}, '#2ca02c', '-.'),
        (r'Pure Tilt ($c_0=+0.20$)',       {'kappa': 1.5, 'c0': +0.20}, '#ff7f0e', ':'),
        ('Single-Null Full MXH',           SINGLE_NULL_MXH, '#9467bd', '-'),
    ]
    ax0.axhline(0.0, color='k', lw=0.6, alpha=0.3)
    ax0.axvline(0.0, color='k', lw=0.6, alpha=0.3)
    for lbl, p, col, ls in shape_cfgs:
        R_rel, Z_rel = MXHEquilibrium(p, q=2.0, include_Bp=False).contour_RZ()
        ax0.plot(R_rel, Z_rel, color=col, linestyle=ls, label=lbl)
    ax0.set_aspect('equal')
    ax0.set_xlabel(r'$(R - R_0)/r$'); ax0.set_ylabel(r'$(Z - Z_0)/r$')
    ax0.set_xlim(-1.35, 1.35); ax0.set_ylim(-1.65, 3.45)
    ax0.legend(loc='upper center', frameon=True, framealpha=0.96, fontsize=7.5)
    ax0.set_title('(a) Representative MXH flux surfaces ($N=2$)')

    scales = np.logspace(-1.7, 0.0, 12)
    e_cm, e_cm_nt, e_cq, e_mp = [], [], [], []
    for sc in scales:
        p1 = {k: (v if k == 'kappa' else sc*v) for k, v in BASE_CONV_14.items()}
        p2 = {k: (v if k == 'kappa' else sc*v) for k, v in NT_CONV_14.items()}
        ex1 = MXHEquilibrium(p1, q=2.0, include_Bp=False).exact_long_wavelength()
        an1 = analytical_rzf_mxh(p1, 2.0, sym_fns, univ)
        ex2 = MXHEquilibrium(p2, q=2.0, include_Bp=False).exact_long_wavelength()
        an2 = analytical_rzf_mxh(p2, 2.0, sym_fns, univ)
        e_cm.append(abs(an1['Cq2_Mpol'] - ex1['Cq2_Mpol']))
        e_cm_nt.append(abs(an2['Cq2_Mpol'] - ex2['Cq2_Mpol']))
        e_cq.append(abs(an1['C_q'] - ex1['C_q']))
        e_mp.append(abs(an1['M_pol'] - ex1['M_pol']))
    ax1.loglog(scales, e_cm,    'o-',  color='#1f77b4', label=r'$|\Delta(C_q^2 M_{\rm pol})|$ (PT/SN)')
    ax1.loglog(scales, e_cm_nt, 'o--', color='#17becf', mfc='none', label=r'$|\Delta(C_q^2 M_{\rm pol})|$ (NT)')
    ax1.loglog(scales, e_cq,    's-',  color='#2ca02c', label=r'$|\Delta C_q|$ (PT/SN)')
    ax1.loglog(scales, e_mp,    '^-',  color='#d62728', label=r'$|\Delta M_{\rm pol}|$ (PT/SN)')
    ax1.loglog(scales, 0.50*scales**3, 'k--', lw=1.5, label=r'Reference $\propto \lambda^3$')
    ax1.set_ylim(1e-7, 1.2)
    ax1.set_xlabel(r'Shaping scaling factor $\lambda$'); ax1.set_ylabel('Absolute truncation error')
    ax1.set_title(r'(b) $\mathcal{O}(\lambda^3)$ convergence (all 14 parameters)')
    ax1.legend(loc='lower right', frameon=True, framealpha=0.95, fontsize=7.5)

    eps_scan = np.linspace(0.02, 0.32, 16)
    for k_v, col, lbl in [(1.0, '#444444', r'$\kappa=1.0$'), (1.5, '#1f77b4', r'$\kappa=1.5$'), (2.0, '#d62728', r'$\kappa=2.0$')]:
        r_ex, r_an, r_rh = [], [], []
        for ep in eps_scan:
            p = {'kappa': k_v, 'eps': ep}
            r_ex.append(MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()['R_ZF0'])
            r_an.append(analytical_rzf_mxh(p, 2.0, sym_fns, univ)['R_ZF0'])
            r_rh.append(1.0 / (1.0 + (2.0/(k_v**2+1.0))*1.635*4.0/np.sqrt(ep)))
        ax2.plot(eps_scan, r_ex, '-', color=col, label=lbl + ' (Exact)')
        ax2.plot(eps_scan[::2], r_an[::2], 'o', color=col, mfc='none')
        if k_v == 1.0:
            ax2.plot(eps_scan, r_rh, ':', color='#444444', lw=1.5, label=r'RH98 ($\kappa=1$, $1.635 q^2/\sqrt{\epsilon}$)')
    ax2.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax2.set_xlabel(r'Inverse aspect ratio $\epsilon = r/R_0$')
    ax2.set_ylabel(r'Long-wavelength residual $\mathcal{R}_{\rm ZF}(0)$')
    ax2.set_title(r'(c) Elongation & finite-$\epsilon$ scaling ($q=2.0$)')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=7.6)
    plt.tight_layout(); save_fig(fig, 'rzf_fig1_shapes_conv_eps')

    # --- FIG 2: PT vs NT & Shafranov Shift ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    s1_g = np.linspace(-0.42, 0.42, 29)
    for dr, col in [(0.0, '#2ca02c'), (-0.15, '#1f77b4'), (-0.30, '#d62728')]:
        rz_ex, rz_an, ft_ex, ft_an = [], [], [], []
        for s1v in s1_g:
            p = {'kappa': 1.5, 'eps': 0.2, 'dR0': dr, 's1': s1v, 'rs1p': s1v}
            ex = MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()
            an = analytical_rzf_mxh(p, 2.0, sym_fns, univ)
            rz_ex.append(ex['R_ZF0']); rz_an.append(an['R_ZF0'])
            ft_ex.append(ex['f_t']);   ft_an.append(an['f_t'])
        ax1.plot(s1_g, rz_ex, '-', color=col, label=rf"$R_0'={dr:.2f}$ (Exact)")
        ax1.plot(s1_g[::3], rz_an[::3], 'o', color=col, mfc='none')
        ax2.plot(s1_g, ft_ex, '-', color=col, label=rf"$R_0'={dr:.2f}$ (Exact)")
        ax2.plot(s1_g[::3], ft_an[::3], 'o', color=col, mfc='none')
    ax1.axvline(0, color='k', lw=0.8, alpha=0.4); ax2.axvline(0, color='k', lw=0.8, alpha=0.4)
    ax1.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax2.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax1.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)'); ax1.set_ylabel(r'Long-wavelength residual $\mathcal{R}_{\rm ZF}(0)$')
    ax1.set_title(r'(a) Residual zonal flow: NT suppression vs. PT enhancement')
    ax1.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=8.2)
    ax2.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)'); ax2.set_ylabel(r'Effective trapped fraction $f_t$')
    ax2.set_title(r'(b) Trapped particle fraction ($\kappa=1.5, \epsilon=0.2, q=2$)')
    ax2.legend(loc='lower left', frameon=True, framealpha=0.95, fontsize=8.2)
    plt.tight_layout(); save_fig(fig, 'rzf_fig2_pt_nt_and_shafranov')

    # --- FIG 3: Squareness s2, Up-Down Asymmetry (c0, c1, c2) & Bp^2 Effect ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    s2_g = np.linspace(-0.25, 0.25, 21)
    for sk_v, col in [(0.0, '#1f77b4'), (0.3, '#d62728')]:
        r_bt, r_bp, r_an = [], [], []
        for s2v in s2_g:
            p = {'kappa': 1.5, 'eps': 0.2, 's_k': sk_v, 's2': s2v, 'rs2p': s2v}
            r_bt.append(MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()['R_ZF0'])
            r_bp.append(MXHEquilibrium(p, q=2.0, include_Bp=True).exact_long_wavelength()['R_ZF0'])
            r_an.append(analytical_rzf_mxh(p, 2.0, sym_fns, univ)['R_ZF0'])
        ax1.plot(s2_g, r_bt, '-', color=col, label=rf'$s_\kappa={sk_v:.1f}$ (Exact $B_t$)')
        ax1.plot(s2_g, r_bp, '--', color=col, alpha=0.75, label=rf'$s_\kappa={sk_v:.1f}$ (Exact $B_t+B_p$)')
        ax1.plot(s2_g[::2], r_an[::2], 'o', color=col, mfc='none')
    ax1.axvline(0, color='k', lw=0.8, alpha=0.4)
    ax1.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax1.set_xlabel(r'Squareness $s_2$ ($r s_2^\prime = s_2$)'); ax1.set_ylabel(r'$\mathcal{R}_{\rm ZF}(0)$')
    ax1.set_title(r'(a) Squareness, elongation shear & $B_p^2$ effect')
    ax1.legend(loc='upper right', frameon=True, framealpha=0.95, fontsize=7.6)

    asym_g = np.linspace(-0.30, 0.30, 21)
    for key, col, ls, lbl in [('c0', '#2ca02c', '-.', r'Pure tilt $c_0$'),
                              ('c1', '#1f77b4', '-',  r'Asym. $c_1$ ($rc_1^\prime=c_1$)'),
                              ('c2', '#d62728', '--', r'Asym. $c_2$ ($rc_2^\prime=c_2$)')]:
        r_ex, r_an = [], []
        for a in asym_g:
            p = {'kappa': 1.5, 'eps': 0.2, key: a}
            if key in ('c1', 'c2'):
                p[f'r{key}p'] = a
            r_ex.append(MXHEquilibrium(p, q=2.0, include_Bp=False).exact_long_wavelength()['R_ZF0'])
            r_an.append(analytical_rzf_mxh(p, 2.0, sym_fns, univ)['R_ZF0'])
        ax2.plot(asym_g, r_ex, ls, color=col, label=lbl)
        ax2.plot(asym_g[::2], r_an[::2], 'o', color=col, mfc='none')
    ax2.axvline(0, color='k', lw=0.8, alpha=0.4)
    ax2.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax2.set_ylim(0.0885, 0.1030)  # Clean headroom below c0=0.095 for unobstructed legend!
    ax2.set_xlabel(r'Up-down asymmetry amplitude ($c_0, c_1, c_2$)'); ax2.set_ylabel(r'$\mathcal{R}_{\rm ZF}(0)$')
    ax2.set_title(r'(b) Parity selection rule: $\mathcal{O}(\lambda^2)$ asym. & $c_0$ invariance')
    ax2.legend(loc='lower center', ncol=2, frameon=True, framealpha=0.95, fontsize=7.8)
    plt.tight_layout(); save_fig(fig, 'rzf_fig3_squareness_and_asymmetry')

    # --- FIG 4: ARBITRARY-WAVELENGTH R_ZF(k_r) & SHAPING REVERSAL (CROSSOVER) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    kr_plot = np.logspace(-2.5, 0.6, 37)  # Denser 37-point grid for sharp crossover accuracy
    ex_curves, an_curves = {}, {}
    for key_id, name, p, col, ls in [
        ('cir', r'Circular ($\kappa=1$)',    {'kappa': 1.0, 'eps': 0.2}, '#444444', '--'),
        ('ell', r'Ellipse ($\kappa=1.5$)',   {'kappa': 1.5, 'eps': 0.2}, '#2ca02c', '-'),
        ('pt',  r'PT ($s_1=+0.35$)',         {'kappa': 1.5, 'eps': 0.2, 's1': +0.35, 'rs1p': +0.35}, '#1f77b4', '-'),
        ('nt',  r'NT ($s_1=-0.35$)',         {'kappa': 1.5, 'eps': 0.2, 's1': -0.35, 'rs1p': -0.35}, '#d62728', '-'),
        ('sq',  r'Squareness ($s_2=-0.20$)', {'kappa': 1.5, 'eps': 0.2, 's2': -0.20, 'rs2p': -0.20}, '#9467bd', '-.'),
    ]:
        ex_k = MXHEquilibrium(p, q=2.0, include_Bp=False).exact_arbitrary_kr(kr_plot)
        an_k = analytical_rzf_mxh(p, 2.0, sym_fns, univ, kr_list=kr_plot)['R_ZF_kr']
        ex_curves[key_id], an_curves[key_id] = ex_k, an_k
        ax1.semilogx(kr_plot, ex_k, ls, color=col, label=name)
        ax1.semilogx(kr_plot[::3], an_k[::3], 'o', color=col, mfc='none', ms=4.6)

    kr_x_ptnt_ex = find_crossover_kr(kr_plot, ex_curves['pt'] / ex_curves['nt'] - 1.0)
    kr_x_ptnt_an = find_crossover_kr(kr_plot, an_curves['pt'] / an_curves['nt'] - 1.0)
    kr_x_elcr_ex = find_crossover_kr(kr_plot, ex_curves['ell'] / ex_curves['cir'] - 1.0)
    kr_x_elcr_an = find_crossover_kr(kr_plot, an_curves['ell'] / an_curves['cir'] - 1.0)
    kr_x_sqel_ex = find_crossover_kr(kr_plot, ex_curves['sq'] / ex_curves['ell'] - 1.0)
    kr_x_sqel_an = find_crossover_kr(kr_plot, an_curves['sq'] / an_curves['ell'] - 1.0)
    print("  Crossover Wavenumbers (k_r*rho_ti0)* [Exact vs. Analytical Pade] (37-pt grid):")
    print(f"    PT/NT crossover       : Exact = {kr_x_ptnt_ex:.4f} | Pade = {kr_x_ptnt_an:.4f}")
    print(f"    Ellipse/Circ crossover: Exact = {kr_x_elcr_ex:.4f} | Pade = {kr_x_elcr_an:.4f}")
    print(f"    Square/Ellip crossover: Exact = {kr_x_sqel_ex:.4f} | Pade = {kr_x_sqel_an:.4f}")

    ax1.plot([], [], 'ko', mfc='none', label='Unified MXH Padé')
    ax1.set_xlabel(r'Normalized radial wavenumber $k_r \rho_{ti0}$')
    ax1.set_ylabel(r'Residual zonal flow $\mathcal{R}_{\rm ZF}(k_r)$')
    ax1.set_title(r'(a) Full-wavelength $\mathcal{R}_{\rm ZF}(k_r)$ ($\epsilon=0.2, q=2$)')
    ax1.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=7.8)

    ax2.semilogx(kr_plot, ex_curves['pt'] / ex_curves['nt'], '-',  color='#1f77b4',
                 label=rf'PT / NT ($k_r^*\rho_{{ti0}}={kr_x_ptnt_ex:.2f}$)')
    ax2.semilogx(kr_plot, ex_curves['ell'] / ex_curves['cir'], '--', color='#2ca02c',
                 label=rf'Ellipse / Circ. ($k_r^*\rho_{{ti0}}={kr_x_elcr_ex:.2f}$)')
    ax2.semilogx(kr_plot, ex_curves['sq'] / ex_curves['ell'], '-.', color='#9467bd',
                 label=rf'Square. / Ellip. ($k_r^*\rho_{{ti0}}={kr_x_sqel_ex:.2f}$)')
    ax2.axhline(1.0, color='k', lw=1.2, ls=':')
    # Mark exact crossover points on the ratio = 1 line
    ax2.plot([kr_x_ptnt_ex, kr_x_elcr_ex, kr_x_sqel_ex], [1.0, 1.0, 1.0],
             'ko', ms=5.5, mfc='white', mew=1.5, zorder=5)
    ax2.set_xlabel(r'Normalized radial wavenumber $k_r \rho_{ti0}$')
    ax2.set_ylabel(r'Residual zonal flow ratio')
    ax2.set_title(r'(b) Long- vs. short-wavelength shaping reversal')
    ax2.legend(loc='upper right', frameon=True, framealpha=0.95, fontsize=8.0)
    plt.tight_layout(); save_fig(fig, 'rzf_fig4_wavelength_crossover')

    # --- FIG 5: (a) 2D MAP IN (s1, s2); (b) PT-vs-NT ASYMMETRY MAP IN (|s1|, k_r*rho_ti0) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))
    s1_2d = np.linspace(-0.35, 0.35, 25); s2_2d = np.linspace(-0.22, 0.22, 21)
    R2D_ss = np.zeros((len(s2_2d), len(s1_2d)))
    for i, s2v in enumerate(s2_2d):
        for j, s1v in enumerate(s1_2d):
            p = {'kappa': 1.5, 'eps': 0.2, 'dR0': -0.15, 's1': s1v, 'rs1p': s1v, 's2': s2v, 'rs2p': s2v}
            R2D_ss[i, j] = analytical_rzf_mxh(p, 2.0, sym_fns, univ)['R_ZF0']
    S1m, S2m = np.meshgrid(s1_2d, s2_2d)
    cf1 = ax1.contourf(S1m, S2m, R2D_ss, levels=16, cmap='viridis')
    cs1 = ax1.contour(S1m, S2m, R2D_ss, levels=[0.09, 0.10, 0.11, 0.12, 0.13, 0.14],
                      colors='white', linewidths=0.75, alpha=0.75)
    ax1.clabel(cs1, fmt='%.2f', fontsize=8.0, inline=True)
    fig.colorbar(cf1, ax=ax1, label=r'$\mathcal{R}_{\rm ZF}(0)$')
    ax1.axvline(0, color='w', ls='--', lw=0.9, alpha=0.65)
    ax1.axhline(0, color='w', ls='--', lw=0.9, alpha=0.65)
    ax1.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)')
    ax1.set_ylabel(r'Squareness $s_2$ ($r s_2^\prime = s_2$)')
    ax1.set_title(r'(a) Long-wavelength $\mathcal{R}_{\rm ZF}(0)$ in $(s_1, s_2)$')

    abs_s1 = np.linspace(0.05, 0.40, 22)
    kr_2d = np.logspace(-2.0, 0.6, 28)
    R0_k = analytical_rzf_mxh({'kappa': 1.5, 'eps': 0.2}, 2.0, sym_fns, univ, kr_list=kr_2d)['R_ZF_kr']
    ASYM_2D = np.zeros((len(kr_2d), len(abs_s1)))
    for j, sv in enumerate(abs_s1):
        r_pt = analytical_rzf_mxh({'kappa': 1.5, 'eps': 0.2, 's1': +sv, 'rs1p': +sv}, 2.0, sym_fns, univ, kr_list=kr_2d)['R_ZF_kr']
        r_nt = analytical_rzf_mxh({'kappa': 1.5, 'eps': 0.2, 's1': -sv, 'rs1p': -sv}, 2.0, sym_fns, univ, kr_list=kr_2d)['R_ZF_kr']
        ASYM_2D[:, j] = 100.0 * (r_pt - r_nt) / R0_k

    S1a, KRa = np.meshgrid(abs_s1, kr_2d)
    norm = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=45.0)
    levels = [-10, -6, -3, -1, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
    cf2 = ax2.contourf(S1a, KRa, ASYM_2D, levels=levels, cmap='RdBu_r', norm=norm, extend='both')
    cs0 = ax2.contour(S1a, KRa, ASYM_2D, levels=[0.0], colors='k', linewidths=2.2)
    ax2.clabel(cs0, fmt={0.0: 'Padé 0%'}, fontsize=8.5, inline=True)

    # Full-width exact 2D numerical 0% crossover contour (8 points from 0.05 to 0.40)
    s1_ex_pts = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    kr_ex_probe = np.logspace(-0.1, 0.5, 14)  # targeted band [0.79, 3.16]
    kr_x_ex_list = []
    for sv in s1_ex_pts:
        e_pt = MXHEquilibrium({'kappa': 1.5, 'eps': 0.2, 's1': +sv, 'rs1p': +sv}, q=2.0, include_Bp=False).exact_arbitrary_kr(kr_ex_probe)
        e_nt = MXHEquilibrium({'kappa': 1.5, 'eps': 0.2, 's1': -sv, 'rs1p': -sv}, q=2.0, include_Bp=False).exact_arbitrary_kr(kr_ex_probe)
        kr_x_ex_list.append(find_crossover_kr(kr_ex_probe, e_pt - e_nt))
    print("  Fig. 5(b) Exact numerical PT/NT crossover vs |s1|:")
    for sv, kv in zip(s1_ex_pts, kr_x_ex_list):
        print(f"    |s1| = {sv:.2f} : (k_r*rho_ti0)* = {kv:.4f}")

    ax2.plot(s1_ex_pts, kr_x_ex_list, 'w--', marker='o', ms=4.8, mfc='none', lw=1.8, label='Exact numerical 0%')
    ax2.set_yscale('log')
    fig.colorbar(cf2, ax=ax2, label=r'$[\mathcal{R}_{\rm ZF}(+|s_1|) - \mathcal{R}_{\rm ZF}(-|s_1|)] / \mathcal{R}_{\rm ZF}(0)$ (%)')
    ax2.text(0.21, 0.06, 'PT > NT\n(neoclassical\ndominated)', fontsize=8.4, fontweight='bold',
             color='#5a0000', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.78))
    ax2.text(0.07, 2.55, 'NT > PT (FLR dominated)', fontsize=8.2, fontweight='bold',
             color='#08306b', bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=0.82))
    ax2.set_xlabel(r'Triangularity magnitude $|s_1|$ ($r s_1^\prime = s_1$)')
    ax2.set_ylabel(r'Normalized radial wavenumber $k_r \rho_{ti0}$')
    ax2.set_title(r'(b) PT vs. NT wavelength reversal boundary')
    ax2.legend(loc='lower left', frameon=True, framealpha=0.92, fontsize=8.0)
    plt.tight_layout(); save_fig(fig, 'rzf_fig5_2d_maps')

    print("\nALL RZF v4 DERIVATIONS, BENCHMARKS, AND FIGURES COMPLETED SUCCESSFULLY!")


if __name__ == '__main__':
    logger = TeeLogger('rzf_mxh_results.txt')
    sys.stdout = logger
    try:
        main()
    finally:
        sys.stdout = logger.terminal
        logger.close()
        print("All results saved to rzf_mxh_results.txt")