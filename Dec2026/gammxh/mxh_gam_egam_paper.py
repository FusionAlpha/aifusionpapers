"""
mxh_gam_egam_paper.py (v3 — Publication-Grade Final Suite)
==========================================================
Complete reproducible solver, independent verification suite, and 5 publication
figure generator for:

  "Geodesic acoustic modes and EGAMs in Miller extended harmonic tokamak geometry"

Outputs:
  - gam_mxh_results.txt  (complete verification & benchmark log)
  - fig1_mxh_shapes_and_convergence.{png,pdf}
  - fig2_gam_triangularity_interference.{png,pdf}
  - fig3_gam_squareness_asymmetry.{png,pdf}
  - fig4_egam_pt_vs_nt_and_shaping.{png,pdf}
  - fig5_m2_geometric_egam.{png,pdf}

Requirements: numpy, scipy, matplotlib
"""

import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Safe headless backend; remove for interactive GUI window
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.special import wofz, erfc
from scipy.optimize import root

warnings.filterwarnings("ignore")

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 11.5,
    'legend.fontsize': 8.4,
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
# 0. UNIFIED SHARED PARAMETER OBJECTS & TEE LOGGER
# ==============================================================================
BASE_CONV_PARAMS_14 = {
    'kappa': 1.6,
    's_k': 0.3, 'eps': 0.2, 'dR0': -0.2, 'dZ0': 0.1,
    'c0': 0.1, 'rc0p': 0.1,
    'c1': 0.15, 'rc1p': 0.15,
    's1': 0.3, 'rs1p': 0.3,
    'c2': 0.1, 'rc2p': 0.1,
    's2': -0.15, 'rs2p': -0.15,
}

NT_CONV_PARAMS_14 = {
    'kappa': 1.4,
    's_k': 0.25, 'eps': 0.22, 'dR0': -0.18, 'dZ0': -0.08,
    'c0': -0.08, 'rc0p': -0.12,
    'c1': -0.12, 'rc1p': -0.10,
    's1': -0.32, 'rs1p': -0.25,
    'c2': -0.08, 'rc2p': 0.06,
    's2': 0.18, 'rs2p': 0.14,
}

# Single-source-of-truth Single-Null MXH equilibrium shared across Table II & Fig. 4
SINGLE_NULL_EGAM = {
    'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 'dZ0': 0.05,
    's1': 0.2, 'rs1p': 0.2, 's2': -0.1, 'rs2p': -0.1,
    'c0': 0.05, 'c1': 0.1, 'rc1p': 0.1, 'c2': 0.05, 'rc2p': 0.05,
}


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
# 1. UNEXPANDED NUMERICAL MXH GEOMETRY SOLVER
# ==============================================================================
def exact_mxh_geometry(params, N_th=2048, M_max=12):
    """
    Computes exact MXH local equilibrium geometric factors without any
    small-lambda expansion:
      - M_pol = <(R/R0)^2 |grad r|^2>_FS
      - G_sq_FS = <G^2>_FS,  F_geom = 2 * G_sq_FS / M_pol
      - q_eff / q = C_eta / C_q
      - Symmetrized curvature Fourier harmonics Gcal_m and weights w_m = 2*W_m/M_pol
        in the exact 2*pi-periodic transit-time angle eta(theta) with eta(0)=0.
    """
    kappa = params.get('kappa', 1.0)
    s_k   = params.get('s_k', 0.0)
    eps   = params.get('eps', 0.0)
    dR0   = params.get('dR0', 0.0)
    dZ0   = params.get('dZ0', 0.0)
    c0    = params.get('c0', 0.0);  rc0p = params.get('rc0p', 0.0)
    c1    = params.get('c1', 0.0);  rc1p = params.get('rc1p', 0.0)
    s1    = params.get('s1', 0.0);  rs1p = params.get('rs1p', 0.0)
    c2    = params.get('c2', 0.0);  rc2p = params.get('rc2p', 0.0)
    s2    = params.get('s2', 0.0);  rs2p = params.get('rs2p', 0.0)

    th = np.linspace(0.0, 2.0 * np.pi, N_th, endpoint=False)
    dth = c0 + c1*np.cos(th) + s1*np.sin(th) + c2*np.cos(2*th) + s2*np.sin(2*th)
    dth_dth = -c1*np.sin(th) + s1*np.cos(th) - 2*c2*np.sin(2*th) + 2*s2*np.cos(2*th)
    rdth_dr = rc0p + rc1p*np.cos(th) + rs1p*np.sin(th) + rc2p*np.cos(2*th) + rs2p*np.sin(2*th)

    th_R = th + dth
    R_norm = 1.0 + eps * np.cos(th_R)

    R_th_r = -np.sin(th_R) * (1.0 + dth_dth)
    Z_th_r = kappa * np.cos(th)
    R_r    = dR0 + np.cos(th_R) - np.sin(th_R) * rdth_dr
    Z_r    = dZ0 + kappa * (1.0 + s_k) * np.sin(th)

    J_r = R_r * Z_th_r - R_th_r * Z_r
    if np.any(J_r <= 0.0):
        raise ValueError("Invalid MXH flux surface: Jacobian J_RZ <= 0.")

    C_eta = np.mean(J_r)
    C_q   = np.mean(J_r / R_norm)
    q_eff_ratio = C_eta / C_q
    Vol = np.mean(R_norm * J_r)
    R_avg_eta = Vol / C_eta

    grad_r_sq = (Z_th_r**2 + R_th_r**2) / (J_r**2)
    M_pol = np.mean(R_norm**3 * grad_r_sq * J_r) / Vol

    G_th = -R_th_r / J_r
    G_sq_FS = np.mean(R_norm * G_th**2 * J_r) / Vol

    deta_dth = J_r / C_eta
    k_fft = np.fft.fftfreq(N_th, d=1.0 / N_th)
    deta_hat = np.fft.fft(deta_dth - 1.0)
    eta_osc_hat = np.zeros_like(deta_hat, dtype=complex)
    nz = (k_fft != 0)
    eta_osc_hat[nz] = deta_hat[nz] / (1j * k_fft[nz])
    eta_osc = np.real(np.fft.ifft(eta_osc_hat))
    eta = th + eta_osc - eta_osc[0]

    base = np.sqrt(R_norm / R_avg_eta) * (-R_th_r / C_eta)
    Gcal_m = np.zeros(M_max + 1, dtype=complex)
    W_m = np.zeros(M_max + 1)
    for m in range(M_max + 1):
        Gcal_m[m] = np.mean(base * np.exp(-1j * m * eta))
        if m >= 1:
            W_m[m] = 2.0 * np.abs(Gcal_m[m])**2

    w_m = 2.0 * W_m / M_pol
    return {
        'M_pol': M_pol,
        'G_sq_FS': G_sq_FS,
        'F_geom': 2.0 * G_sq_FS / M_pol,
        'q_eff_ratio': q_eff_ratio,
        'Gcal_m': Gcal_m,
        'W_m': W_m,
        'w_m': w_m,
        'th': th,
        'eta': eta,
        'R_rel': np.cos(th_R),
        'Z_rel': kappa * np.sin(th),
    }


# ==============================================================================
# 2. ANALYTICAL O(lambda^2) MXH GEOMETRY FORMULAS (ARBITRARY kappa, N=2)
# ==============================================================================
def analytical_mxh_geometry(params, include_sk_a2=True):
    """
    Closed-form O(lambda^2) analytical MXH geometric factors for arbitrary kappa.
    """
    kappa = params.get('kappa', 1.0)
    s_k   = params.get('s_k', 0.0)
    eps   = params.get('eps', 0.0)
    dR0   = params.get('dR0', 0.0)
    dZ0   = params.get('dZ0', 0.0)
    c0    = params.get('c0', 0.0);  rc0p = params.get('rc0p', 0.0)
    c1    = params.get('c1', 0.0);  rc1p = params.get('rc1p', 0.0)
    s1    = params.get('s1', 0.0);  rs1p = params.get('rs1p', 0.0)
    c2    = params.get('c2', 0.0);  rc2p = params.get('rc2p', 0.0)
    s2    = params.get('s2', 0.0);  rs2p = params.get('rs2p', 0.0)

    k2 = kappa**2
    q_eff_ratio = 1.0 + 0.5*dR0*eps - 0.5*eps**2 - 0.375*eps*s1 - 0.125*eps*rs1p

    delta_elong = -k2/(2*(k2 + 1))*s_k + k2*(3*k2 + 1)/(8*(k2 + 1)**2)*s_k**2
    delta_tor = (
        -3*(3*k2 + 1)/(4*(k2 + 1))*eps**2
        + (4*k2 + 1)/(2*(k2 + 1))*eps*dR0
        - k2/(2*(k2 + 1))*dR0**2
        + (5*k2 - 1)/(4*(k2 + 1))*eps*s1
        - 0.25*eps*rs1p
        - k2/(k2 + 1)*dR0*s1
    )
    delta_sym = (k2/(k2 + 1)) * (
        (17*s1**2 + 14*s1*rs1p + rs1p**2)/32.0
        + (2*s2**2 + s2*rs2p)/4.0
        + 0.75*s2*s_k
    )
    delta_asym = (
        -(k2/(k2 + 1)) * (
            (17*c1**2 + 14*c1*rc1p + rc1p**2)/32.0
            + (2*c2**2 + c2*rc2p)/4.0
            + 2*c0*c2 + 0.5*c0*rc2p + 1.25*c2*rc0p + 0.125*rc0p*rc2p
        )
        + (dZ0**2 + 2*kappa*dZ0*c1)/(2*(k2 + 1))
    )
    F_geom = (2.0 / (k2 + 1.0)) * (1.0 + delta_elong + delta_tor + delta_sym + delta_asym)

    a2 = (-12*dR0 + 3*eps + 8*s1 + 4*rs1p) / (12.0 * kappa)
    b2 = (6*dZ0 + kappa*(c1 - rc1p)) / (6.0 * k2)
    M_pol_denom = (k2 + 1.0) / (2.0 * k2)
    if include_sk_a2 and s_k != 0.0:
        a2 += s_k * (288*dR0 - 24*eps - 140*s1 - 84*rs1p) / (192.0 * kappa)
        M_pol_denom = (k2 + 1.0)/(2.0*k2) - (3*k2 + 5)*s_k/(8.0*k2)
    W2 = 0.5 * (a2**2 + b2**2)

    a3 = 3.0 * (6*s2 + rs2p + 4*s_k) / (32.0 * kappa)
    b3 = 3.0 * (6*c2 - 4*rc0p + rc2p) / (32.0 * kappa)
    W3 = 0.5 * (a3**2 + b3**2)

    a4 = (s1 - rs1p) / (6.0 * kappa)
    b4 = (c1 - rc1p) / (6.0 * kappa)
    W4 = 0.5 * (a4**2 + b4**2)

    a5 = 5.0 * (2*s2 - rs2p) / (32.0 * kappa)
    b5 = 5.0 * (2*c2 - rc2p) / (32.0 * kappa)
    W5 = 0.5 * (a5**2 + b5**2)

    M_pol_0 = (k2 + 1.0) / (2.0 * k2)
    w_m = np.zeros(6)
    w_m[2] = 2.0 * W2 / M_pol_denom
    w_m[3] = 2.0 * W3 / M_pol_0
    w_m[4] = 2.0 * W4 / M_pol_0
    w_m[5] = 2.0 * W5 / M_pol_0
    w_m[1] = F_geom - np.sum(w_m[2:])

    alpha1_mid = c0 + 2*c1/3.0 + c2/8.0 - dZ0/kappa + 3*rc0p/8.0 + rc1p/3.0 + rc2p/16.0
    return {
        'F_geom': F_geom,
        'q_eff_ratio': q_eff_ratio,
        'w_m': w_m,
        'alpha1_mid': alpha1_mid,
    }


# ==============================================================================
# 3. UNIFIED THERMAL GAM + PASSING SLOWING-DOWN EGAM DISPERSION SOLVER
# ==============================================================================
def Z_func(zeta):
    """Plasma dispersion function Z(zeta) = i*sqrt(pi)*w(zeta)."""
    return 1j * np.sqrt(np.pi) * wofz(zeta)


def thermal_moments(zeta_m):
    Z = Z_func(zeta_m)
    P0 = -1.0 - zeta_m * Z
    P1 = -zeta_m - (zeta_m**2 + 0.5) * Z
    P2 = -zeta_m**3 - 1.5*zeta_m - (zeta_m**4 + zeta_m**2 + 0.5) * Z
    return P0, P1, P2


def E_thermal_m(zeta_m, tau):
    P0, P1, P2 = thermal_moments(zeta_m)
    return P2 / zeta_m + (P1**2) / (1.0/tau - P0)


def F_ep_m(Om_m, L0, sigma_b=1):
    """
    Passing slowing-down EP response F_h(Om_m, L0; sigma_b):
      sigma_b = 1: exact derivative of H(Eb - E) (narrow-cutoff erfc limit)
      sigma_b = 0: omits delta(E - Eb) step term (recovers Qiu et al. 2010 Eq. 15)
    """
    z_arg = 1.0 - 1.0 / (Om_m**2)
    log_val = np.log(z_arg)
    if np.imag(Om_m) <= 0.0 and 0.0 < np.real(Om_m) < 1.0 and np.imag(log_val) < 0.0:
        log_val += 2j * np.pi
    pole_fac = L0 + sigma_b * (1.0 - L0)
    return (3.0 * (2.0 - L0) / (8.0 * (1.0 - L0)**2)) * (
        2.0 * pole_fac * (2.0 - L0) / (Om_m**2 - 1.0) + (5.0 * L0 - 2.0) * log_val
    )


def solve_dispersion(w_m, q_eff, tau=1.0, ep_params=None, om_guess=1.3-0.02j,
                     sigma_b=1, ep_m_mask=None):
    """Solves D(Omega) = 0 for normalized complex frequency Omega = omega*R0/v_ti."""
    M_len = len(w_m)

    def D_func(Om_c):
        val = -1.0 + 0.0j
        for m in range(1, M_len):
            if w_m[m] <= 1e-16:
                continue
            zeta_m = q_eff * Om_c / m
            term = E_thermal_m(zeta_m, tau)
            if ep_params is not None and ep_params.get('nh_n0', 0.0) > 0.0:
                if ep_m_mask is None or m in ep_m_mask:
                    om_tb_norm = ep_params['v_bh'] * np.sqrt(1.0 - ep_params['L0']) / q_eff
                    term += 0.5 * (ep_params['nh_n0'] / ep_params['L_b']) * F_ep_m(
                        Om_c / (m * om_tb_norm), ep_params['L0'], sigma_b=sigma_b
                    )
            val += w_m[m] * (q_eff**2 / m**2) * term
        return val

    sol = root(
        lambda x: [np.real(D_func(x[0] + 1j*x[1])), np.imag(D_func(x[0] + 1j*x[1]))],
        [np.real(om_guess), np.imag(om_guess)],
        tol=1e-12
    )
    Om_root = sol.x[0] + 1j * sol.x[1]
    return Om_root, abs(D_func(Om_root))


def compute_true_sideband_phi(params, q_val, tau_val, eta_arr, M_terms=10):
    """
    Computes the physical normalized sideband potential delta_phi_tilde(eta)
    directly from Eq. (18) at the exact complex GAM eigenvalue Omega
    (phase convention: real phi_0 > 0 at t = 0).
    """
    ex = exact_mxh_geometry(params)
    qeff = q_val * ex['q_eff_ratio']
    Om_root, _ = solve_dispersion(ex['w_m'], qeff, tau_val, om_guess=1.35-0.01j)

    phi_total = np.zeros_like(eta_arr)
    phi_m1 = np.zeros_like(eta_arr)
    for m in range(1, min(M_terms, len(ex['Gcal_m']) - 1) + 1):
        zeta_m = qeff * Om_root / m
        P0, P1, _ = thermal_moments(zeta_m)
        resp_m = P1 / (1.0 / tau_val - P0)
        spatial_m = 2.0 * np.real(ex['Gcal_m'][m] * np.exp(1j * m * eta_arr))
        contrib_m = np.real(resp_m) * (1.0 / m) * spatial_m
        phi_total += contrib_m
        if m == 1:
            phi_m1 = contrib_m

    return (
        phi_total / np.max(np.abs(phi_total)),
        phi_m1 / np.max(np.abs(phi_m1)),
        Om_root,
        ex,
    )


# ==============================================================================
# 4. INDEPENDENT VERIFICATION & BENCHMARK PRINTOUTS
# ==============================================================================
def run_verification_suite():
    print("=" * 78)
    print("VERIFICATION 1: DIRECT QUADRATURE OF SMOOTHED ERFC SLOWING-DOWN F_h")
    print("=" * 78)
    x = np.linspace(1e-7, 1.01, 200000)
    dE_frac, Ec_frac = 1e-3, 1e-4
    cutoff = 0.5 * erfc((x - 1.0) / dE_frac)
    dcutoff_dx = -np.exp(-((x - 1.0) / dE_frac)**2) / (np.sqrt(np.pi) * dE_frac)
    denom = x**1.5 + Ec_frac**1.5
    f = cutoff / denom
    df_full = dcutoff_dx / denom - 1.5 * np.sqrt(x) * cutoff / (denom**2)
    df_nocliff = -1.5 * np.sqrt(x) * cutoff / (denom**2)

    for L0_v in [0.0, 0.65]:
        Om_v = 0.75 + 0.05j
        K_L0 = x**2.5 * (1.0 - 0.5*L0_v)**2 / (1.0 - x / Om_v**2)
        def g_of_L(Lv):
            return Lv * (1.0 - 0.5*Lv)**2 * np.sqrt(1.0 - L0_v) / (
                np.sqrt(1.0 - Lv) * (1.0 - x*(1.0 - Lv)/(Om_v**2*(1.0 - L0_v)))
            )
        dL = 1e-7
        dg_dL = (g_of_L(L0_v + dL) - g_of_L(L0_v - dL)) / (2.0 * dL)
        Fh_num_1 = (3.0/(1.0 - L0_v))/Om_v**2 * np.trapz(K_L0*(-df_full) - x**1.5*dg_dL*f, x)
        Fh_num_0 = (3.0/(1.0 - L0_v))/Om_v**2 * np.trapz(K_L0*(-df_nocliff) - x**1.5*dg_dL*f, x)
        Fh_ana_1 = F_ep_m(Om_v, L0_v, sigma_b=1)
        Fh_ana_0 = F_ep_m(Om_v, L0_v, sigma_b=0)
        print(f"  L0={L0_v:.2f}: |num(full) - F_h(sb=1)|={abs(Fh_num_1-Fh_ana_1):.2e}, "
              f"|num(no-cliff) - F_h(sb=0)|={abs(Fh_num_0-Fh_ana_0):.2e}")

    print("\n" + "=" * 78)
    print("VERIFICATION 2: PURE-c0 INVARIANCE, FINITE-q s1/c1 & PT/NT DAMPING CONTRAST")
    print("=" * 78)
    O0, _ = solve_dispersion(exact_mxh_geometry({'kappa': 1.5, 'c0': 0.0})['w_m'], 3.5, 1.0)
    O4, _ = solve_dispersion(exact_mxh_geometry({'kappa': 1.5, 'c0': 0.4})['w_m'], 3.5, 1.0)
    print(f"  Pure-c0 (eps=0, q=3.5): Om(0)={O0:.10f}, |Om(0.4)-Om(0)|={abs(O4-O0):.2e}")

    Os1, _ = solve_dispersion(exact_mxh_geometry({'kappa': 1.5, 's1': 0.20})['w_m'], 3.5, 1.0, om_guess=O0)
    Oc1, _ = solve_dispersion(exact_mxh_geometry({'kappa': 1.5, 'c1': 0.20})['w_m'], 3.5, 1.0, om_guess=O0)
    print(f"  Finite-q (q=3.5): base={O0.real:.6f}, dOm(s1=0.20)={Os1.real-O0.real:+.6f}, dOm(c1=0.20)={Oc1.real-O0.real:+.6f}")

    # Fig. 2 PT/NT damping contrast at R0'=-0.30, s1=+/-0.35
    ex_nt35 = exact_mxh_geometry({'kappa': 1.5, 's_k': 0.2, 'eps': 0.18, 'dR0': -0.30, 's1': -0.35, 'rs1p': -0.35})
    ex_pt35 = exact_mxh_geometry({'kappa': 1.5, 's_k': 0.2, 'eps': 0.18, 'dR0': -0.30, 's1': +0.35, 'rs1p': +0.35})
    O_nt35, _ = solve_dispersion(ex_nt35['w_m'], 3.0*ex_nt35['q_eff_ratio'], 1.0, om_guess=1.24-0.002j)
    O_pt35, _ = solve_dispersion(ex_pt35['w_m'], 3.0*ex_pt35['q_eff_ratio'], 1.0, om_guess=1.48-0.15j)
    print(f"  Fig. 2 (R0'=-0.30, q=3): |gam(s1=-0.35)|={-O_nt35.imag:.6f}, |gam(s1=+0.35)|={-O_pt35.imag:.6f}, "
          f"ratio={O_pt35.imag/O_nt35.imag:.1f}x")

    # Small-asymmetry phase check
    p_sm = {'kappa': 1.5, 'c0': 0.08, 'rc0p': 0.08, 'c1': 0.10, 'c2': 0.06}
    ex_sm = exact_mxh_geometry(p_sm)
    an_sm = analytical_mxh_geometry(p_sm)
    al_ex_sm = np.arctan2(2.0*np.real(ex_sm['Gcal_m'][1]), -2.0*np.imag(ex_sm['Gcal_m'][1]))
    print(f"  Small-asym phase check: exact={al_ex_sm:.6f} rad, analyt={an_sm['alpha1_mid']:.6f} rad, "
          f"diff={abs(al_ex_sm-an_sm['alpha1_mid']):.2e} rad")

    print("\n" + "=" * 78)
    print("TABLE I: ASYMPTOTIC O(lambda^3) ERRORS (ALL 14 SMALL PARAMETERS)")
    print("=" * 78)
    for sc in [1.0, 0.5, 0.25, 0.1, 0.05]:
        p = {k: (v if k == 'kappa' else sc * v) for k, v in BASE_CONV_PARAMS_14.items()}
        ex = exact_mxh_geometry(p)
        an = analytical_mxh_geometry(p, include_sk_a2=False)
        print(f"  lam={sc:4.2f} | dF={abs(an['F_geom']-ex['F_geom']):.2e} | "
              f"dq={abs(an['q_eff_ratio']-ex['q_eff_ratio']):.2e} | "
              f"dw1={abs(an['w_m'][1]-ex['w_m'][1]):.2e} | "
              f"dw2={abs(an['w_m'][2]-ex['w_m'][2]):.2e} | "
              f"dw3={abs(an['w_m'][3]-ex['w_m'][3]):.2e}")

    print("\n" + "=" * 78)
    print("TABLE II: EGAM BENCHMARK AT nh/n0=0.10 (BOTH sigma_b=1 AND sigma_b=0)")
    print("=" * 78)
    ep_t2 = {'nh_n0': 0.10, 'L0': 0.65, 'v_bh': 5.5, 'L_b': 3.0}
    t2_cfgs = [
        ("Circular (ref.)",         {'kappa': 1.0}),
        ("Pure ellipse (k=1.5)",    {'kappa': 1.5}),
        ("Shaped ellipse (base)",   {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1}),
        ("NT (s1=-0.25)",           {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's1': -0.25, 'rs1p': -0.25}),
        ("PT (s1=+0.25)",           {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's1': +0.25, 'rs1p': +0.25}),
        ("Squareness (s2=+0.15)",   {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's2': +0.15, 'rs2p': +0.15}),
        ("Up-down asym. (c1=+0.25)",{'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 'c1': +0.25, 'rc1p': +0.25}),
        ("Single-null MXH",         SINGLE_NULL_EGAM),
    ]
    for sb in [1, 0]:
        print(f"  [sigma_b = {sb}]")
        for name, p in t2_cfgs:
            ex = exact_mxh_geometry(p)
            an = analytical_mxh_geometry(p, include_sk_a2=True)
            Oe, _ = solve_dispersion(ex['w_m'], 2.5*ex['q_eff_ratio'], 1.0, ep_t2, om_guess=1.0+0.05j, sigma_b=sb)
            Oa, _ = solve_dispersion(an['w_m'], 2.5*an['q_eff_ratio'], 1.0, ep_t2, om_guess=Oe, sigma_b=sb)
            err_g = 100.0 * abs(Oa.imag - Oe.imag) / abs(Oe.imag)
            print(f"    {name:26s} | Ex: {Oe.real:.4f}, {Oe.imag:+.4f} | "
                  f"An: {Oa.real:.4f}, {Oa.imag:+.4f} | err={err_g:.2f}%")

    print("\n" + "=" * 78)
    print("FIG. 5 HARMONIC-ABLATION & LOW-FREQ m=1 ROOT CHECK (q=4.5, v_bh=7.2)")
    print("=" * 78)
    ep_ab = {'nh_n0': 0.08, 'L0': 0.70, 'v_bh': 7.2, 'L_b': 2.5}
    ex_ell = exact_mxh_geometry({'kappa': 1.5})
    for sb in [1, 0]:
        O_lf, res_lf = solve_dispersion(ex_ell['w_m'], 4.5, 1.0, ep_ab, om_guess=0.6+0.1j, sigma_b=sb)
        print(f"  [sigma_b={sb}] Pure Ellipse low-freq m=1 root: Om={O_lf.real:.5f}{O_lf.imag:+.5f}i (|D|={res_lf:.1e})")
        for name, p in [
            ("NT (s1=-0.20)",  {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': -0.20, 'rs1p': -0.20}),
            ("PT (s1=+0.25)",  {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': +0.25, 'rs1p': +0.25}),
            ("PT (s1=+0.35)",  {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': +0.35, 'rs1p': +0.35}),
        ]:
            ex = exact_mxh_geometry(p)
            qeff = 4.5 * ex['q_eff_ratio']
            r_all, _  = solve_dispersion(ex['w_m'], qeff, 1.0, ep_ab, om_guess=1.50+0.05j, sigma_b=sb)
            r_m2, _   = solve_dispersion(ex['w_m'], qeff, 1.0, ep_ab, om_guess=r_all, sigma_b=sb, ep_m_mask={1, 2})
            r_nom2, _ = solve_dispersion(ex['w_m'], qeff, 1.0, ep_ab, om_guess=r_all, sigma_b=sb,
                                         ep_m_mask={1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
            print(f"    {name:14s}: all={r_all.imag:+.6f} | no EP m>=3: {r_m2.imag:+.6f} | no EP m=2: {r_nom2.imag:+.6f}")


def save_fig(fig, basename):
    fig.savefig(f"{basename}.png")
    fig.savefig(f"{basename}.pdf")
    plt.close(fig)
    print(f"Generated {basename}.png and {basename}.pdf")


# ==============================================================================
# 5. GENERATE ALL 5 POLISHED PUBLICATION FIGURES
# ==============================================================================
def generate_all_figures():
    print("\n" + "=" * 78)
    print("GENERATING ALL 5 PUBLICATION FIGURES (PNG + PDF)")
    print("=" * 78)

    # --- FIGURE 1: MXH Flux Surfaces & Multi-Direction O(lambda^3) Convergence ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7))
    shape_configs = [
        (r'Pure Ellipse ($\kappa=1.5$)', {'kappa': 1.5}, '#444444', '--'),
        (r'Positive Triang. ($s_1=+0.35$)', {'kappa': 1.5, 's1': +0.35}, '#1f77b4', '-'),
        (r'Negative Triang. ($s_1=-0.35$)', {'kappa': 1.5, 's1': -0.35}, '#d62728', '-'),
        (r'Squareness ($s_2=-0.20$)', {'kappa': 1.5, 's2': -0.20}, '#2ca02c', '-.'),
        ('Single-Null Asym. MXH',
         {'kappa': 1.5, 's1': 0.30, 's2': -0.10, 'c0': 0.06, 'c1': 0.15, 'c2': 0.08},
         '#9467bd', '-'),
    ]
    ax1.axhline(0.0, color='k', lw=0.6, alpha=0.3)
    ax1.axvline(0.0, color='k', lw=0.6, alpha=0.3)
    for label, p, col, ls in shape_configs:
        ex = exact_mxh_geometry(p, N_th=512)
        ax1.plot(np.append(ex['R_rel'], ex['R_rel'][0]),
                 np.append(ex['Z_rel'], ex['Z_rel'][0]),
                 color=col, linestyle=ls, label=label)
    ax1.set_aspect('equal')
    ax1.set_xlabel(r'$(R - R_0)/r$')
    ax1.set_ylabel(r'$(Z - Z_0)/r$')
    ax1.set_xlim(-1.35, 1.35)
    ax1.set_ylim(-1.65, 3.25)
    ax1.legend(loc='upper center', frameon=True, framealpha=0.96, fontsize=8.2)
    ax1.set_title('(a) Representative MXH flux surfaces ($N=2$)')

    scales = np.logspace(-1.7, 0.0, 14)
    err_F, err_q, err_w1, err_w2, err_w3, err_F_nt = [], [], [], [], [], []
    for sc in scales:
        p1 = {k: (v if k == 'kappa' else sc * v) for k, v in BASE_CONV_PARAMS_14.items()}
        p2 = {k: (v if k == 'kappa' else sc * v) for k, v in NT_CONV_PARAMS_14.items()}
        ex1, an1 = exact_mxh_geometry(p1), analytical_mxh_geometry(p1, include_sk_a2=False)
        ex2, an2 = exact_mxh_geometry(p2), analytical_mxh_geometry(p2, include_sk_a2=False)
        err_F.append(abs(an1['F_geom'] - ex1['F_geom']))
        err_q.append(abs(an1['q_eff_ratio'] - ex1['q_eff_ratio']))
        err_w1.append(abs(an1['w_m'][1] - ex1['w_m'][1]))
        err_w2.append(abs(an1['w_m'][2] - ex1['w_m'][2]))
        err_w3.append(abs(an1['w_m'][3] - ex1['w_m'][3]))
        err_F_nt.append(abs(an2['F_geom'] - ex2['F_geom']))

    ax2.loglog(scales, err_F,    'o-',  color='#1f77b4', label=r'$|\Delta\mathcal{F}_{\rm geom}|$ (PT/SN dir.)')
    ax2.loglog(scales, err_F_nt, 'o--', color='#17becf', mfc='none', label=r'$|\Delta\mathcal{F}_{\rm geom}|$ (NT dir.)')
    ax2.loglog(scales, err_w1,   's-',  color='#ff7f0e', label=r'$|\Delta w_1|$ (PT/SN)')
    ax2.loglog(scales, err_w2,   '^-',  color='#d62728', label=r'$|\Delta w_2|$ (PT/SN)')
    ax2.loglog(scales, err_w3,   'v-',  color='#2ca02c', label=r'$|\Delta w_3|$ (PT/SN)')
    ax2.loglog(scales, err_q,    'd-',  color='#9467bd', label=r'$|\Delta q_{\rm eff}|/q$ (PT/SN)')
    ax2.loglog(scales, 0.25 * scales**3, 'k--', lw=1.6, label=r'Reference $\propto \lambda^3$')
    ax2.set_ylim(1e-8, 0.6)
    ax2.set_xlabel(r'Shaping amplitude scaling factor $\lambda$')
    ax2.set_ylabel('Absolute truncation error')
    ax2.legend(loc='lower right', frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.set_title(r'(b) Asymptotic $\mathcal{O}(\lambda^3)$ convergence (all 14 parameters)')
    plt.tight_layout()
    save_fig(fig, 'fig1_mxh_shapes_and_convergence')

    # --- FIGURE 2: Thermal GAM PT vs NT & Shafranov-Shift Interference ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))
    s1_grid = np.linspace(-0.42, 0.42, 43)
    dR0_list = [0.0, -0.15, -0.30]
    colors = ['#2ca02c', '#1f77b4', '#d62728']
    q_gam, tau_gam = 3.0, 1.0

    for dR0_val, col in zip(dR0_list, colors):
        Om_ex_arr, gam_ex_arr, Om_an_arr, gam_an_arr = [], [], [], []
        guess_ex = 1.3 - 0.01j
        for s1_val in s1_grid:
            p = {'kappa': 1.5, 's_k': 0.2, 'eps': 0.18, 'dR0': dR0_val, 's1': s1_val, 'rs1p': s1_val}
            ex = exact_mxh_geometry(p)
            an = analytical_mxh_geometry(p, include_sk_a2=True)
            O_ex, _ = solve_dispersion(ex['w_m'], q_gam*ex['q_eff_ratio'], tau_gam, om_guess=guess_ex)
            O_an, _ = solve_dispersion(an['w_m'], q_gam*an['q_eff_ratio'], tau_gam, om_guess=O_ex)
            guess_ex = O_ex
            Om_ex_arr.append(O_ex.real); gam_ex_arr.append(-O_ex.imag)
            Om_an_arr.append(O_an.real); gam_an_arr.append(-O_an.imag)
        lbl = rf"$R_0' = {dR0_val:.2f}$"
        ax1.plot(s1_grid, Om_ex_arr, '-', color=col, label=lbl + ' (Exact)')
        ax1.plot(s1_grid[::3], Om_an_arr[::3], 'o', color=col, mfc='none', ms=5.5)
        ax2.semilogy(s1_grid, gam_ex_arr, '-', color=col, label=lbl)
        ax2.semilogy(s1_grid[::3], gam_an_arr[::3], 'o', color=col, mfc='none', ms=5.5)
        s1_star = (12.0 * dR0_val - 3.0 * 0.18) / 12.0
        if -0.42 <= s1_star <= 0.42:
            ax2.axvline(s1_star, color=col, linestyle=':', alpha=0.65, lw=1.4)

    ax1.axvline(0, color='k', lw=0.8, alpha=0.4)
    ax1.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)')
    ax1.set_ylabel(r'Normalized GAM frequency $\omega_r R_0 / v_{ti}$')
    ax1.set_title(r'(a) Real frequency ($\kappa=1.5, s_\kappa=0.2, \epsilon=0.18, q=3$)')
    ax1.plot([], [], 'ko', mfc='none', label='Analytical MXH')
    ax1.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=8.6)

    ax2.axvline(0, color='k', lw=0.8, alpha=0.4)
    ax2.text(-0.40, 1.5e-1, 'NT: Destructive\ninterference ($w_2 \\to 0$)', fontsize=8.5,
             color='#222222', bbox=dict(boxstyle='round,pad=0.3', fc='#f8f9fa', ec='#cccccc', alpha=0.93))
    ax2.text(0.06, 4.5e-3, 'PT: Constructive\ninterference\n(strong $m=2$ damping)', fontsize=8.2,
             color='#222222', bbox=dict(boxstyle='round,pad=0.3', fc='#f8f9fa', ec='#cccccc', alpha=0.93))
    ax2.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)')
    ax2.set_ylabel(r'Collisionless damping $|\gamma_d| R_0 / v_{ti}$')
    ax2.set_ylim(5e-4, 4.5e-1)
    ax2.set_title(r'(b) $m=2$ geometric Landau damping (lines: exact; circles: analyt.)')
    ax2.legend(loc='lower right', frameon=True, framealpha=0.95, fontsize=8.5)
    plt.tight_layout()
    save_fig(fig, 'fig2_gam_triangularity_interference')

    # --- FIGURE 3: Opposite-Sign Shifts, Squareness Damping & True Eq. (18) Sideband ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.3))
    amp_grid = np.linspace(-0.28, 0.28, 29)
    Om0, _ = solve_dispersion(exact_mxh_geometry({'kappa': 1.5})['w_m'], 3.5, 1.0)
    Om0_r = Om0.real

    for key, lbl, col, ls in [
        ('s1', r'$s_1$ (Triang.)', '#1f77b4', '-'),
        ('c1', r'$c_1$ (Asym. $n=1$)', '#1f77b4', '--'),
        ('s2', r'$s_2$ (Squareness)', '#d62728', '-'),
        ('c2', r'$c_2$ (Asym. $n=2$)', '#d62728', '--'),
        ('c0', r'$c_0$ (Pure tilt)', '#2ca02c', '-.'),
    ]:
        dOm_ex, dOm_an = [], []
        for a in amp_grid:
            p = {'kappa': 1.5, key: a}
            ex = exact_mxh_geometry(p); an = analytical_mxh_geometry(p, include_sk_a2=False)
            O_e, _ = solve_dispersion(ex['w_m'], 3.5*ex['q_eff_ratio'], 1.0, om_guess=Om0_r-0.01j)
            O_a, _ = solve_dispersion(an['w_m'], 3.5*an['q_eff_ratio'], 1.0, om_guess=O_e)
            dOm_ex.append(100.0*(O_e.real - Om0_r)/Om0_r)
            dOm_an.append(100.0*(O_a.real - Om0_r)/Om0_r)
        ax1.plot(amp_grid, dOm_ex, ls, color=col, label=lbl)
        ax1.plot(amp_grid[::4], dOm_an[::4], 'o', color=col, mfc='none', ms=4.5)
    ax1.axhline(0, color='k', lw=0.7, alpha=0.4)
    ax1.axvline(0, color='k', lw=0.7, alpha=0.4)
    ax1.set_xlabel(r'MXH shaping amplitude ($s_n, c_n$)')
    ax1.set_ylabel(r'Relative frequency shift $\Delta\omega_r / \omega_{r0}$ (%)')
    ax1.set_ylim(-2.15, 2.25)
    ax1.set_title(r'(a) Opposite-sign shifts ($q=3.5$) & $c_0$ invariance')
    ax1.legend(loc='lower center', ncol=2, frameon=True, framealpha=0.95, fontsize=7.8)

    s2_grid = np.linspace(-0.24, 0.24, 25)
    for q_v, col in [(3.5, '#1f77b4'), (4.0, '#d62728')]:
        g_ex, g_an = [], []
        for s2v in s2_grid:
            p = {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.1, 's2': s2v, 'rs2p': s2v}
            ex = exact_mxh_geometry(p); an = analytical_mxh_geometry(p, include_sk_a2=False)
            O_e, _ = solve_dispersion(ex['w_m'], q_v*ex['q_eff_ratio'], 1.0, om_guess=1.33-0.01j)
            O_a, _ = solve_dispersion(an['w_m'], q_v*an['q_eff_ratio'], 1.0, om_guess=O_e)
            g_ex.append(-O_e.imag); g_an.append(-O_a.imag)
        ax2.semilogy(s2_grid, g_ex, '-', color=col, label=rf'$q={q_v:.1f}$ (Exact)')
        ax2.semilogy(s2_grid[::2], g_an[::2], 'o', color=col, mfc='none', ms=5.0, label=rf'$q={q_v:.1f}$ (Analyt.)')
    ax2.axvline(0, color='k', lw=0.7, alpha=0.4)
    ax2.set_xlabel(r'Squareness $s_2$ ($r s_2^\prime = s_2$)')
    ax2.set_ylabel(r'Collisionless damping $|\gamma_d| R_0 / v_{ti}$')
    ax2.set_ylim(1.2e-3, 7.0e-2)
    ax2.set_title(r'(b) Squareness-induced $m=3$ Landau damping')
    ax2.legend(loc='upper center', ncol=2, frameon=True, framealpha=0.95, fontsize=7.9)

    eta_plot = np.linspace(0, 2*np.pi, 400)
    p_sym = {'kappa': 1.5}
    p_asym = {'kappa': 1.5, 'c0': 0.10, 'rc0p': 0.10, 'c1': 0.15, 'rc1p': 0.15, 'c2': 0.08, 'rc2p': 0.08}
    phi_sym, _, _, _ = compute_true_sideband_phi(p_sym, 3.5, 1.0, eta_plot)
    phi_asym_tot, phi_asym_m1, Om_asym, ex_asym = compute_true_sideband_phi(p_asym, 3.5, 1.0, eta_plot)
    alpha_an = analytical_mxh_geometry(p_asym)['alpha1_mid']
    a1_ex = -2.0*np.imag(ex_asym['Gcal_m'][1]); b1_ex = 2.0*np.real(ex_asym['Gcal_m'][1])
    alpha_ex_m1 = np.arctan2(b1_ex, a1_ex)
    peak_shift = np.pi/2.0 - eta_plot[np.argmax(phi_asym_tot)]
    print(f"  Fig. 3(c) Eq.(18) sideband: Om={Om_asym:.4f}, m=1 exact={alpha_ex_m1:.4f} rad, "
          f"analyt={alpha_an:.4f} rad, total peak shift={peak_shift:.4f} rad")

    ax3.plot(eta_plot/np.pi, phi_sym, '--', color='#555555', label=r'Symmetric ($c_n=0$): Eq. (18)')
    ax3.plot(eta_plot/np.pi, phi_asym_tot, '-', color='#9467bd', label='Asym. MXH: full Eq. (18)')
    ax3.plot(eta_plot/np.pi, phi_asym_m1, ':', color='#1f77b4', lw=1.8, label=r'Asym. MXH: $m=1$ harmonic')
    ax3.plot(eta_plot[::18]/np.pi, np.sin(eta_plot[::18] + alpha_an), 'o', color='#d62728', mfc='none', ms=4.5,
             label=rf'Analyt. $\sin(\eta+\alpha_1^{{\rm mid}})$, $\alpha_1={alpha_an:.3f}$')
    ax3.axhline(0, color='k', lw=0.7, alpha=0.4)
    ax3.set_xlabel(r'Transit-time poloidal angle $\eta / \pi$')
    ax3.set_ylabel(r'Normalized sideband $\delta\tilde{\phi}(\eta)$')
    ax3.set_xlim(0, 2); ax3.set_ylim(-1.28, 1.18)
    ax3.set_title(r'(c) Sideband potential Eq. (18) ($q=3.5, \tau=1$)')
    ax3.legend(loc='lower left', frameon=True, framealpha=0.95, fontsize=7.3)
    plt.tight_layout()
    save_fig(fig, 'fig3_gam_squareness_asymmetry')

    # --- FIGURE 4: EGAM Excitation (PT vs NT) & 2D Stability Map (with Analyt. gamma=0!) ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 4.4))
    nh_grid = np.linspace(0.03, 0.12, 19)
    q_eg, tau_eg = 2.5, 1.0
    ep_base = {'L0': 0.65, 'v_bh': 5.5, 'L_b': 3.0}

    egam_cfgs = [
        ('Circular', {'kappa': 1.0}, '#555555', '--'),
        (r'Shaped ellipse ($\kappa=1.5$)', {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1}, '#2ca02c', '-'),
        (r'NT ($s_1=-0.25$)', {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's1': -0.25, 'rs1p': -0.25}, '#d62728', '-'),
        (r'PT ($s_1=+0.25$)', {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's1': +0.25, 'rs1p': +0.25}, '#1f77b4', '-'),
        ('Single-Null MXH', SINGLE_NULL_EGAM, '#9467bd', '-.'),
    ]

    for label, p, col, ls in egam_cfgs:
        ex = exact_mxh_geometry(p)
        an = analytical_mxh_geometry(p, include_sk_a2=True)
        Om_ex_l, g_ex_l, Om_an_l, g_an_l, nh_ex, nh_an = [], [], [], [], [], []
        guess_e = 0.95 + 0.06j; guess_a = 0.95 + 0.06j
        for nh in nh_grid[::-1]:
            ep_cur = dict(ep_base, nh_n0=nh)
            O_e, r_e = solve_dispersion(ex['w_m'], q_eg*ex['q_eff_ratio'], tau_eg, ep_params=ep_cur, om_guess=guess_e, sigma_b=1)
            O_a, r_a = solve_dispersion(an['w_m'], q_eg*an['q_eff_ratio'], tau_eg, ep_params=ep_cur, om_guess=guess_a, sigma_b=1)
            if r_e < 1e-8 and O_e.real < 1.25:
                guess_e = O_e; nh_ex.append(nh); Om_ex_l.append(O_e.real); g_ex_l.append(O_e.imag)
            if r_a < 1e-8 and O_a.real < 1.25:
                guess_a = O_a; nh_an.append(nh); Om_an_l.append(O_a.real); g_an_l.append(O_a.imag)
        ax1.plot(nh_ex[::-1], Om_ex_l[::-1], ls, color=col, label=label)
        ax1.plot(nh_an[::-1][::2], Om_an_l[::-1][::2], 'o', color=col, mfc='none', ms=4.8)
        ax2.plot(nh_ex[::-1], g_ex_l[::-1], ls, color=col, label=label)
        ax2.plot(nh_an[::-1][::2], g_an_l[::-1][::2], 'o', color=col, mfc='none', ms=4.8)

    ax1.set_xlabel(r'Energetic particle density $n_h / n_0$')
    ax1.set_ylabel(r'EGAM frequency $\omega_r R_0 / v_{ti}$')
    ax1.set_title(r'(a) EGAM real frequency ($q=2.5, \Lambda_0=0.65$)')
    ax1.legend(loc='lower left', frameon=True, framealpha=0.95, fontsize=7.8)

    ax2.axhline(0, color='k', lw=1.0, ls=':')
    ax2.set_xlabel(r'Energetic particle density $n_h / n_0$')
    ax2.set_ylabel(r'EGAM growth rate $\gamma R_0 / v_{ti}$')
    ax2.set_ylim(-0.015, 0.065)
    ax2.set_title('(b) EGAM growth rate (lines: exact; circles: analyt.)')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=7.8)

    # 2D Stability Map: Exact contourf + Exact gamma=0 (black) + Analytical gamma=0 (white dashed)!
    s1_2d = np.linspace(-0.35, 0.35, 29)
    nh_2d = np.linspace(0.02, 0.12, 26)
    GAMMA_2D = np.full((len(nh_2d), len(s1_2d)), np.nan)
    GAMMA_2D_AN = np.full((len(nh_2d), len(s1_2d)), np.nan)
    for j, s1v in enumerate(s1_2d):
        p = {'kappa': 1.5, 's_k': 0.2, 'eps': 0.15, 'dR0': -0.1, 's1': s1v, 'rs1p': s1v}
        ex = exact_mxh_geometry(p)
        an = analytical_mxh_geometry(p, include_sk_a2=True)
        g_cur_e = 0.95 + 0.06j
        g_cur_a = 0.95 + 0.06j
        for i in range(len(nh_2d) - 1, -1, -1):
            ep_cur = dict(ep_base, nh_n0=nh_2d[i])
            O_e, r_e = solve_dispersion(ex['w_m'], q_eg*ex['q_eff_ratio'], tau_eg, ep_params=ep_cur, om_guess=g_cur_e, sigma_b=1)
            O_a, r_a = solve_dispersion(an['w_m'], q_eg*an['q_eff_ratio'], tau_eg, ep_params=ep_cur, om_guess=g_cur_a, sigma_b=1)
            if r_e < 1e-8 and O_e.real < 1.25:
                g_cur_e = O_e
                GAMMA_2D[i, j] = O_e.imag
            if r_a < 1e-8 and O_a.real < 1.25:
                g_cur_a = O_a
                GAMMA_2D_AN[i, j] = O_a.imag

    S1_M, NH_M = np.meshgrid(s1_2d, nh_2d)
    norm = TwoSlopeNorm(vmin=-0.02, vcenter=0.0, vmax=0.045)
    levels = [-0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045]
    cf = ax3.contourf(S1_M, NH_M, GAMMA_2D, levels=levels, cmap='RdBu_r', norm=norm, extend='both')
    cs0 = ax3.contour(S1_M, NH_M, GAMMA_2D, levels=[0.0], colors='k', linewidths=2.2)
    ax3.contour(S1_M, NH_M, GAMMA_2D_AN, levels=[0.0], colors='white', linestyles='--', linewidths=1.8)
    ax3.clabel(cs0, fmt={0.0: r'$\gamma=0$'}, fontsize=9.0, inline=True)
    cbar = fig.colorbar(cf, ax=ax3, pad=0.02)
    cbar.set_label(r'$\gamma R_0 / v_{ti}$')
    ax3.axvline(0, color='k', lw=0.8, ls='--', alpha=0.5)
    ax3.plot([], [], 'k-', lw=2.0, label=r'Exact $\gamma=0$')
    ax3.plot([], [], 'w--', lw=1.8, label=r'Analyt. $\gamma=0$')
    ax3.legend(loc='upper right', frameon=True, facecolor='#cccccc', framealpha=0.82, fontsize=7.6)
    ax3.text(-0.32, 0.095, 'NT: Unstable\n(lower threshold)', fontsize=8.4, fontweight='bold',
             color='#5a0000', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.75))
    ax3.text(0.04, 0.025, 'PT: Stable\n($m=2$ damping)', fontsize=8.2, fontweight='bold',
             color='#08306b', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.84))
    ax3.set_xlabel(r'Triangularity $s_1$ ($r s_1^\prime = s_1$)')
    ax3.set_ylabel(r'Energetic particle density $n_h / n_0$')
    ax3.set_title(r'(c) EGAM stability map in $(s_1, n_h/n_0)$')
    plt.tight_layout()
    save_fig(fig, 'fig4_egam_pt_vs_nt_and_shaping')

    # --- FIGURE 5: m=2-Dominated High-Frequency Geometric-Resonance EGAM Branch ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    vbh_grid = np.linspace(4.4, 7.2, 29)
    q_m2, tau_m2 = 4.5, 1.0
    ep_m2_base = {'nh_n0': 0.08, 'L0': 0.70, 'L_b': 2.5}

    m2_cfgs = [
        (r'Pure Ellipse ($w_{m\geq 2}=0$)', {'kappa': 1.5, 'eps': 0.0, 'dR0': 0.0}, '#444444', '--'),
        (r'NT ($s_1=-0.20, R_0^\prime=-0.15$)', {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': -0.20, 'rs1p': -0.20}, '#2ca02c', '-.'),
        (r'PT ($s_1=+0.25, R_0^\prime=-0.15$)', {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': +0.25, 'rs1p': +0.25}, '#1f77b4', '-'),
        (r'Strong PT ($s_1=+0.35, R_0^\prime=-0.15$)', {'kappa': 1.5, 'eps': 0.15, 'dR0': -0.15, 's1': +0.35, 'rs1p': +0.35}, '#d62728', '-'),
    ]

    qeff_ratios = {}
    for label, p, col, ls in m2_cfgs:
        ex = exact_mxh_geometry(p)
        an = analytical_mxh_geometry(p, include_sk_a2=True)
        qeff_ratios[label] = ex['q_eff_ratio']
        Om_ex_l, g_ex_l, Om_an_l, g_an_l = [], [], [], []
        guess_e = 1.55 + 0.02j
        for vbh in vbh_grid[::-1]:
            ep_cur = dict(ep_m2_base, v_bh=vbh)
            O_e, _ = solve_dispersion(ex['w_m'], q_m2*ex['q_eff_ratio'], tau_m2, ep_params=ep_cur, om_guess=guess_e, sigma_b=1)
            O_a, _ = solve_dispersion(an['w_m'], q_m2*an['q_eff_ratio'], tau_m2, ep_params=ep_cur, om_guess=O_e, sigma_b=1)
            guess_e = O_e
            Om_ex_l.append(O_e.real); g_ex_l.append(O_e.imag)
            Om_an_l.append(O_a.real); g_an_l.append(O_a.imag)
        ax1.plot(vbh_grid, Om_ex_l[::-1], ls, color=col, label=label)
        ax1.plot(vbh_grid[::3], Om_an_l[::-1][::3], 'o', color=col, mfc='none', ms=5.0)
        ax2.plot(vbh_grid, g_ex_l[::-1], ls, color=col, label=label)
        ax2.plot(vbh_grid[::3], g_an_l[::-1][::3], 'o', color=col, mfc='none', ms=5.0)

    om_tb_ell = vbh_grid * np.sqrt(1.0 - 0.70) / q_m2
    om_tb_pt  = vbh_grid * np.sqrt(1.0 - 0.70) / (q_m2 * qeff_ratios[m2_cfgs[3][0]])
    ax1.plot(vbh_grid, om_tb_ell, 'k:', lw=1.3, label=r'$\bar{\omega}_{tb}(q)$ ($m=1$ cutoff)')
    ax1.plot(vbh_grid, 2.0*om_tb_ell, color='#555555', ls=':', lw=1.5, label=r'$2\bar{\omega}_{tb}(q)$ (Ellipse)')
    ax1.plot(vbh_grid, 2.0*om_tb_pt,  color='#d62728', ls=':', lw=1.5, label=r'$2\bar{\omega}_{tb}(q_{\rm eff})$ (Strong PT)')
    ax1.set_xlabel(r'Normalized EP birth velocity $v_{bh} / v_{ti}$')
    ax1.set_ylabel(r'Mode frequency $\omega_r R_0 / v_{ti}$')
    ax1.set_ylim(0.5, 1.92)
    ax1.set_title(r'(a) High-frequency branch vs. $q_{\rm eff}$ transit cutoffs ($q=4.5$)')
    ax1.legend(loc='lower right', frameon=True, framealpha=0.95, fontsize=7.4)

    ax2.axhline(0, color='k', lw=1.0, ls=':')
    ax2.set_xlabel(r'Normalized EP birth velocity $v_{bh} / v_{ti}$')
    ax2.set_ylabel(r'Growth rate $\gamma R_0 / v_{ti}$')
    ax2.set_title(r'(b) $m=2$-dominated geometric-resonance EGAM branch')
    ax2.legend(loc='upper left', frameon=True, framealpha=0.95, fontsize=8.0)
    plt.tight_layout()
    save_fig(fig, 'fig5_m2_geometric_egam')


def main():
    run_verification_suite()
    generate_all_figures()
    print("\nALL GAM/EGAM v3 VERIFICATIONS AND FIGURES COMPLETED SUCCESSFULLY!")


if __name__ == '__main__':
    logger = TeeLogger('gam_mxh_results.txt')
    sys.stdout = logger
    try:
        main()
    finally:
        sys.stdout = logger.terminal
        logger.close()
        print("All results saved to gam_mxh_results.txt")