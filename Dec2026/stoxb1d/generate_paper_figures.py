"""
generate_paper_figures.py (v3 — Publication-Grade PoP Visual Polish)
====================================================================
Generates all 7 publication-quality figures (300 DPI PNG + vector PDF) AND
exports a complete numerical verification report (`results_summary_v3.txt`)
for the revised Physics of Plasmas manuscript:
"Efficient 1D spectral full-wave modeling of O-X-B coupling in high-beta
 spherical tokamaks: Effects of steep pedestals and nonlocal magnetic shear"

Requires:
    oxb_solver.py (v2) in the same directory.

Usage:
    python generate_paper_figures.py

Outputs:
    ./results_summary_v3.txt
    ./figures_v3/fig1_verification.{png,pdf}
    ./figures_v3/fig2_wavelength_transformation.{png,pdf}
    ./figures_v3/fig3_steep_pedestal.{png,pdf}
    ./figures_v3/fig4_magnetic_shear_2d.{png,pdf}
    ./figures_v3/fig5_nonlocal_shear_polarization.{png,pdf}
    ./figures_v3/fig6_diamagnetic_well_and_filament.{png,pdf}
    ./figures_v3/fig7_st_gaussian_beam.{png,pdf}
"""

import os
import sys
import time
import platform
import numpy as np
from scipy.optimize import minimize, brentq
import matplotlib.pyplot as plt

from oxb_solver import (
    OXBSpectralSolver,
    solve_oxb_fd2,
    local_booker_branches,
    mjolhus_T,
    make_linear_profile,
    make_st_tanh_profile,
    gaussian_beam_efficiency,
)

# ==============================================================================
# AIP / Physics of Plasmas Publication-Quality Matplotlib Styling
# ==============================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['STIXGeneral', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 10.5,
    'axes.labelsize': 11.0,
    'axes.titlesize': 11.2,
    'legend.fontsize': 8.6,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '0.78',
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 4.5,
    'ytick.major.size': 4.5,
    'xtick.minor.size': 2.5,
    'ytick.minor.size': 2.5,
    'lines.linewidth': 1.7,
    'axes.linewidth': 0.95,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '-',
    'grid.linewidth': 0.6,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
})

OUT_DIR = "figures_v3"
os.makedirs(OUT_DIR, exist_ok=True)
REPORT_PATH = "results_summary_v3.txt"


class ReportLogger:
    def __init__(self, filepath):
        self.filepath = filepath
        self.lines = []

    def log(self, text=""):
        print(text)
        self.lines.append(text)

    def save(self):
        with open(self.filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
        print(f"\n==> Full quantitative v3 report saved to: {self.filepath}")


def style_twin(ax_left, ax_right):
    """Prevent tick-mark clashes between left and right axes on twinx panels."""
    ax_left.tick_params(axis='y', right=False, which='both')
    ax_right.tick_params(axis='y', left=False, which='both')
    ax_right.tick_params(axis='x', top=False, bottom=False, which='both')
    ax_right.grid(False)


def save_fig(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"))
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"))
    plt.close(fig)
    print(f"  -> Saved {OUT_DIR}/{name}.{{png,pdf}}")


# ==============================================================================
# FIGURE 1: Verification, Convergence & Benchmarks (Y = 0.65)
# ==============================================================================
def make_fig1(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 1 / FIG. 1: VERIFICATION & BENCHMARKS (Y=0.65, AWAY FROM 2*w_ce)")
    rep.log("=" * 78)

    k0Ln, Y0, xi_edge = 25.0, 0.65, 2.0
    prof_lin, info_lin = make_linear_profile(k0Ln=k0Ln, Y0=Y0, xi_edge=xi_edge)
    xi_max = info_lin['xi_max_rec']
    Nz_opt = np.sqrt(Y0 / (1.0 + Y0))

    sol_ref = OXBSpectralSolver(
        prof_lin, 0.0, xi_max, N_per_dom=26, nu_over_w=1e-4, extra_pts=[xi_edge]
    )
    T_ref = sol_ref.solve(0.0, Nz_opt)['T_max']

    N_list = [6, 8, 10, 12, 14, 16, 18]
    dof_sp, err_sp, time_sp = [], [], []
    rep.log(f"\n[1.1] Multi-domain Chebyshev Spectral Convergence (k0Ln={k0Ln}, Y={Y0}, nu/w=1e-4):")
    rep.log(f"{'N':>4s} | {'K':>4s} | {'DOF':>6s} | {'T_UHR':>14s} | {'AbsError':>10s} | {'Time(ms)':>9s}")
    for Nv in N_list:
        s = OXBSpectralSolver(
            prof_lin, 0.0, xi_max, N_per_dom=Nv, nu_over_w=1e-4, extra_pts=[xi_edge]
        )
        _ = s.solve(0.0, Nz_opt)
        t0 = time.perf_counter()
        for _ in range(15):
            Tv = s.solve(0.0, Nz_opt)['T_max']
        dt = (time.perf_counter() - t0) / 15 * 1000
        err = max(abs(Tv - T_ref), 1e-15)
        dof_sp.append(4 * s.n_nodes)
        err_sp.append(err)
        time_sp.append(dt)
        rep.log(f"{Nv:4d} | {s.K:4d} | {4*s.n_nodes:6d} | {Tv:14.11f} | {err:10.2e} | {dt:9.2f}")

    ngrid_list = [1000, 2000, 4000, 8000, 16000]
    dof_fd, err_fd, time_fd = [], [], []
    rep.log("\n[1.2] Uniform 2nd-Order Finite Difference Benchmark (nu/w=1e-4):")
    rep.log(f"{'n_grid':>7s} | {'DOF':>7s} | {'T_UHR':>14s} | {'AbsError':>10s} | {'Time(ms)':>9s}")
    for ng in ngrid_list:
        t0 = time.perf_counter()
        Tv = solve_oxb_fd2(prof_lin, 0.0, xi_max, ng, 0.0, Nz_opt, nu_over_w=1e-4)
        dt = (time.perf_counter() - t0) * 1000
        err = abs(Tv - T_ref)
        dof_fd.append(4 * (ng + 1))
        err_fd.append(err)
        time_fd.append(dt)
        rep.log(f"{ng:7d} | {4*(ng+1):7d} | {Tv:14.11f} | {err:10.2e} | {dt:9.2f}")

    nu_vals = np.array([1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 1e-7])
    T_nu, cons_nu = [], []
    rep.log("\n[1.3] Collisionless Limit Convergence & Energy Conservation (N=16, Y=0.65):")
    rep.log(f"{'nu/w':>8s} | {'K':>3s} | {'Nodes':>5s} | {'T_UHR':>13s} | {'A_UHR':>13s} | {'ConsErr':>10s}")
    for nu in nu_vals:
        s = OXBSpectralSolver(
            prof_lin, 0.0, xi_max, N_per_dom=16, nu_over_w=nu, extra_pts=[xi_edge]
        )
        r = s.solve_with_fields(0.0, Nz_opt)
        T_nu.append(r['T_max'])
        cons_nu.append(r['cons_err'])
        rep.log(f"{nu:8.1e} | {s.K:3d} | {s.n_nodes:5d} | {r['T_max']:13.10f} | {r['A_uhr']:13.10f} | {r['cons_err']:10.2e}")

    pf_deep, _ = make_st_tanh_profile(
        X_core=15.0, w_ped=6.0, xi_ped=15.0, Y_edge=0.65, well_depth=0.12,
        alpha_0=np.deg2rad(35.0), shear=0.04, L_shear=10.0
    )
    sd1 = OXBSpectralSolver(pf_deep, 0.0, 35.0, N_per_dom=14, nu_over_w=1e-5)
    sd2 = OXBSpectralSolver(pf_deep, 0.0, 65.0, N_per_dom=14, nu_over_w=1e-5)
    Td1 = sd1.solve(0.35, 0.50)['T_max']
    Td2 = sd2.solve(0.35, 0.50)['T_max']
    rep.log(f"\n[1.4] Overdense Core Stability Test (X_core=15, Y_edge=0.65): "
            f"T(xi_max=35, K={sd1.K})={Td1:.12f}, T(xi_max=65, K={sd2.K})={Td2:.12f}, "
            f"|diff|={abs(Td1-Td2):.2e}")

    sol_mj = OXBSpectralSolver(
        prof_lin, 0.0, xi_max, N_per_dom=14, nu_over_w=1e-5, extra_pts=[xi_edge]
    )
    Nz_scan = np.linspace(Nz_opt - 0.25, Nz_opt + 0.25, 45)
    T_fw_0 = np.array([sol_mj.solve(0.0, nz)['T_max'] for nz in Nz_scan])
    T_fw_y = np.array([sol_mj.solve(0.12, nz)['T_max'] for nz in Nz_scan])
    T_ana_0 = mjolhus_T(0.0, Nz_scan, k0Ln, Y0)
    T_ana_y = mjolhus_T(0.12, Nz_scan, k0Ln, Y0)
    rep.log(f"\n[1.5] Mjolhus Benchmark (k0Ln=25, Y=0.65, nu/w=1e-5):")
    rep.log(f"  At Nz_opt={Nz_opt:.5f}, Ny=0:    T_fullwave={sol_mj.solve(0.0, Nz_opt)['T_max']:.8f}, T_Mjolhus=1.00000000")
    rep.log(f"  At Nz_opt={Nz_opt:.5f}, Ny=0.12: T_fullwave={sol_mj.solve(0.12, Nz_opt)['T_max']:.8f}, T_Mjolhus={mjolhus_T(0.12, Nz_opt, k0Ln, Y0):.8f}")
    rep.log(f"  Max |T_fw - T_Mjolhus| across scan (Ny=0): {np.max(np.abs(T_fw_0 - T_ana_0)):.4e}")

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    # (a) Accuracy vs DOF + O(DOF^-2) slope guide
    ax = axs[0, 0]
    ax.loglog(dof_sp, err_sp, 'o-', color='#0072B2', ms=5.5, label='Multi-domain Chebyshev (this work)')
    ax.loglog(dof_fd, err_fd, 's--', color='#D55E00', ms=5.0, label='Uniform 2nd-order FD')
    dof_guide = np.array([1.2e4, 6.0e4])
    ax.loglog(dof_guide, 0.25 * (dof_guide / 1.2e4)**(-2.0), ':', color='0.35', lw=1.3, label=r'$\propto \mathrm{DOF}^{-2}$ guide')
    ax.set_xlabel('Total degrees of freedom (DOF)')
    ax.set_ylabel(r'Absolute error $|T - T_{\mathrm{ref}}|$')
    ax.set_title(r'(a) Convergence vs. DOF ($Y = 0.65,\ \nu/\omega = 10^{-4}$)')
    ax.legend(loc='lower left')

    # (b) Pareto Runtime vs Error
    ax = axs[0, 1]
    ax.loglog(time_sp, err_sp, 'o-', color='#0072B2', ms=5.5, label='Static-condensed Chebyshev')
    ax.loglog(time_fd, err_fd, 's--', color='#D55E00', ms=5.0, label='Uniform 2nd-order FD')
    ax.annotate(fr'$N=12$ ({time_sp[3]:.2f} ms)',
                xy=(time_sp[3], err_sp[3]), xytext=(time_sp[3]*2.2, err_sp[3]*15.0),
                arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.1),
                fontsize=8.8, color='#0072B2')
    ax.set_xlabel('Single-core CPU runtime per solve (ms)')
    ax.set_ylabel(r'Absolute error $|T - T_{\mathrm{ref}}|$')
    ax.set_title(r'(b) Benchmark runtime vs. accuracy ($\nu/\omega = 10^{-4}$)')
    ax.legend(loc='lower left')

    # (c) Collisionless limit & energy conservation (clean upper/lower visual separation)
    ax = axs[1, 0]
    ax2 = ax.twinx()
    style_twin(ax, ax2)
    l1, = ax.semilogx(nu_vals, T_nu, 'o-', color='#0072B2', ms=5.0, label=r'$T_{\mathrm{UHR}}(\nu/\omega)$')
    l2, = ax2.loglog(nu_vals, cons_nu, 's--', color='#009E73', ms=4.8, label=r'Energy error $\Delta E_{\mathrm{cons}}$')
    ax.invert_xaxis()
    ax.set_ylim(0.99945, 1.00008)
    ax2.set_ylim(1e-12, 1e-6)
    ax.set_xlabel(r'Artificial collision rate $\nu/\omega$')
    ax.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$', color='#0072B2')
    ax2.set_ylabel(r'Energy conservation error $\Delta E_{\mathrm{cons}}$', color='#009E73')
    ax.set_title('(c) Collisionless limit & energy conservation')
    ax.legend(handles=[l1, l2], loc='center left')

    # (d) Mjolhus validation
    ax = axs[1, 1]
    ax.plot(Nz_scan, T_ana_0, '-', color='black', lw=2.0, label=r'Mjølhus (1984), $N_y=0$')
    ax.plot(Nz_scan[::2], T_fw_0[::2], 'o', color='#D55E00', ms=4.8, label=r'1D full-wave, $N_y=0$')
    ax.plot(Nz_scan, T_ana_y, '--', color='0.40', lw=1.7, label=r'Mjølhus (1984), $N_y=0.12$')
    ax.plot(Nz_scan[::2], T_fw_y[::2], 's', color='#0072B2', ms=4.4, label=r'1D full-wave, $N_y=0.12$')
    ax.axvline(Nz_opt, color='0.55', ls=':', lw=1.1)
    ax.set_xlabel(r'Parallel refractive index $N_z$')
    ax.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$')
    ax.set_ylim(-0.03, 1.06)
    ax.set_title(r'(d) Linear-profile benchmark ($k_0 L_n = 25,\ Y = 0.65$)')
    ax.legend(loc='upper right')

    save_fig(fig, "fig1_verification")


# ==============================================================================
# FIGURE 2: O-to-Slow-X Wavelength Transformation (Exact Node + Dual-nu Proof)
# ==============================================================================
def make_fig2_wavelength(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 2 / FIG. 2: O-TO-SLOW-X WAVELENGTH TRANSFORMATION APPROACHING UHR")
    rep.log("=" * 78)

    k0Ln, Y0, xi_edge = 35.0, 0.65, 6.0
    nu = 1e-5
    prof_w, info_w = make_linear_profile(k0Ln=k0Ln, Y0=Y0, xi_edge=xi_edge)
    xi_max = info_w['xi_max_rec']
    Nz_opt = np.sqrt(Y0 / (1.0 + Y0))

    xi_rcut = info_w['xi_rcut_oblique']
    xi_uhr = info_w['xi_uhr_ref']
    xi_ocut = info_w['xi_ocut_ref']

    # Place exact breakpoint at xi_uhr + 0.2 so nu-invariance check has ZERO grid offset!
    extra_w = [xi_edge, xi_uhr + 0.2]

    sol_w = OXBSpectralSolver(
        prof_w, 0.0, xi_max, N_per_dom=18, nu_over_w=nu, ratio=3.5, max_h=3.0,
        extra_pts=extra_w
    )
    wf = sol_w.solve_with_fields(0.0, Nz_opt)

    # Second solve at nu/w = 1e-4 for Panel (d) dual-nu visual proof!
    sol_w4 = OXBSpectralSolver(
        prof_w, 0.0, xi_max, N_per_dom=18, nu_over_w=1e-4, ratio=3.5, max_h=3.0,
        extra_pts=extra_w
    )
    wf4 = sol_w4.solve_with_fields(0.0, Nz_opt)

    xi = wf['xi']
    Ex, Ey, Ez = wf['Ex'], wf['Ey'], wf['Ez']
    Sx = wf['Sx']
    E_perp = np.sqrt(np.abs(Ey)**2 + np.abs(Ez)**2)
    es_ratio = np.abs(Ex) / np.maximum(E_perp, 1e-12)

    E_perp4 = np.sqrt(np.abs(wf4['Ey'])**2 + np.abs(wf4['Ez'])**2)
    es_ratio4 = np.abs(wf4['Ex']) / np.maximum(E_perp4, 1e-12)

    xi_disp = np.linspace(0.0, 48.0, 6000)
    X_d, Y_d, _ = prof_w(xi_disp)
    Nx_O, Nx_fX, Nx_sX = local_booker_branches(X_d, Y_d, Nz_opt)

    def _disc_fn(t):
        Xv = (t - xi_edge) / k0Ln
        S = 1.0 - Xv / (1.0 - Y0**2)
        D = Xv * Y0 / (1.0 - Y0**2)
        P = 1.0 - Xv
        Bc = (S**2 - D**2 + P * S) - (P + S) * Nz_opt**2
        Cc = P * ((S - Nz_opt**2)**2 - D**2)
        return Bc**2 - 4.0 * S * Cc
    xi_turn = brentq(_disc_fn, xi_ocut + 0.1, xi_ocut + 10.0)

    lam_vac = 1.0 / np.sqrt(1.0 - Nz_opt**2)

    def exact_sX(dxi):
        X_pt, Y_pt, _ = prof_w(np.array([xi_uhr + dxi]))
        _, _, nx_val = local_booker_branches(X_pt, Y_pt, Nz_opt)
        return float(nx_val[0]), float(1.0 / nx_val[0])

    nx_5, lm_5 = exact_sX(5.0)
    nx_1, lm_1 = exact_sX(1.0)
    nx_01, lm_01 = exact_sX(0.01)

    rep.log(f"Parameters: k0Ln={k0Ln}, Y={Y0}, Nz_opt={Nz_opt:.5f}, nu/w={nu:.0e}")
    rep.log(f"Exact critical layers: xi_edge={xi_edge:.4f}, xi_Rcut(oblique)={xi_rcut:.4f}, "
            f"xi_UHR={xi_uhr:.4f}, xi_Ocut={xi_ocut:.4f}, xi_turn={xi_turn:.4f}")
    rep.log(f"Full-wave T_UHR={wf['T_max']:.8f}, EnergyConsErr={wf['cons_err']:.2e}")
    rep.log(f"Vacuum radial wavelength:   lambda_x/lambda_0 = {lam_vac:.4f} (Nx = {1/lam_vac:.4f})")
    rep.log(f"Exact Slow-X at xi_UHR+5.00: Nx = {nx_5:.4f}, lambda_x/lambda_0 = {lm_5:.4f}")
    rep.log(f"Exact Slow-X at xi_UHR+1.00: Nx = {nx_1:.4f}, lambda_x/lambda_0 = {lm_1:.4f}")
    rep.log(f"Exact Slow-X at xi_UHR+0.01: Nx = {nx_01:.4f}, lambda_x/lambda_0 = {lm_01:.5f} "
            f"(compression vs vacuum: {lam_vac/lm_01:.2f}x)")

    rep.log("\n[2.1] Exact-coordinate nu/w check (breakpoint fixed at xi_UHR + 0.2000):")
    for nu_chk in [1e-4, 1e-5, 1e-6]:
        sc = OXBSpectralSolver(
            prof_w, 0.0, xi_max, N_per_dom=18, nu_over_w=nu_chk, ratio=3.5, max_h=3.0,
            extra_pts=extra_w
        )
        wfc = sc.solve_with_fields(0.0, Nz_opt)
        ep = np.sqrt(np.abs(wfc['Ey'])**2 + np.abs(wfc['Ez'])**2)
        rat = np.abs(wfc['Ex']) / np.maximum(ep, 1e-12)
        idx_02 = np.argmin(np.abs(wfc['xi'] - (xi_uhr + 0.2)))
        rep.log(f"  nu/w={nu_chk:.0e} | T_UHR={wfc['T_max']:.8f} | peak |Ex|/|E_perp|={np.max(rat):7.1f} | "
                f"exact |Ex|/|E_perp| at xi_UHR+0.2 (dxi_err={abs(wfc['xi'][idx_02]-(xi_uhr+0.2)):.1e}) = {rat[idx_02]:.4f}")

    mask_z = (xi > xi_uhr + 5e-4) & (xi < xi_uhr + 10.0)
    re_ex_norm = np.real(Ex) / np.maximum(np.abs(Ex), 1e-12)
    zc_idx = np.where(np.diff(np.sign(np.real(Ex[mask_z]))))[0]
    half_wl = np.diff(xi[mask_z][zc_idx])
    rep.log(f"Full-wave Re(Ex) local half-wavelengths approaching UHR (dxi): {np.round(half_wl[:6], 3)}")

    fig, axs = plt.subplots(2, 2, figsize=(11.8, 8.6), constrained_layout=True)

    # (a) Full-slab spatial oscillations with auto-padded ylim
    ax = axs[0, 0]
    y_max = max(2.2, 1.32 * float(np.max(np.abs(np.real(Ey)))))
    ax.plot(xi, np.real(Ey), color='#0072B2', lw=1.6, label=r'$\mathrm{Re}(E_y)$ (transverse O-mode)')
    ex_vis = np.real(Ex) / (1.0 + 0.15 * np.abs(Ex))
    ax.plot(xi, 0.22 * y_max * ex_vis, color='#D55E00', lw=1.1, alpha=0.85,
            label=r'Soft-compressed $\mathrm{Re}(E_x)$ (slow-X)')
    for xv, ls in [(xi_edge, ':'), (xi_rcut, ':'), (xi_uhr, '--'), (xi_ocut, '-.'), (xi_turn, ':')]:
        ax.axvline(xv, color='0.45', ls=ls, lw=1.0)
    ax.axvspan(0, xi_edge, color='0.88', alpha=0.35)
    ax.axvspan(xi_uhr, xi_ocut, color='#D55E00', alpha=0.06)
    y_lbl = 0.87 * y_max
    ax.text(3.0, y_lbl, 'Vac.', ha='center', fontsize=8.5, color='0.35')
    ax.text(xi_rcut + 0.6, y_lbl, 'R-cut', fontsize=8.2, color='0.35')
    ax.text(33.5, y_lbl, 'O + slow-X overlap', ha='center', fontsize=8.5, color='#B23A00')
    ax.set_xlim(0, 48)
    ax.set_ylim(-y_max, y_max)
    ax.set_xlabel(r'Normalized coordinate $\xi = k_0 x$')
    ax.set_ylabel('Normalized real electric field')
    ax.set_title('(a) Full-wave spatial oscillations across the slab')
    ax.legend(loc='lower left', fontsize=8.3)

    # (b) Zoom near UHR: slow-X wavelength compression
    ax = axs[0, 1]
    ax_r = ax.twinx()
    style_twin(ax, ax_r)
    m_zoom = (xi >= xi_uhr - 0.4) & (xi <= xi_uhr + 8.0)
    xi_z = xi[m_zoom]
    l1, = ax.plot(xi_z - xi_uhr, re_ex_norm[m_zoom], color='#D55E00', lw=1.45,
                  label=r'Phase waveform $\mathrm{Re}(E_x)/|E_x|$')
    l2, = ax_r.semilogy(xi_z - xi_uhr, np.abs(Ex[m_zoom]) + 1e-10, color='black', ls='--', lw=1.6,
                        label=r'Envelope $|E_x|$ ($\nu/\omega=10^{-5}$)')
    ax.axvline(0.0, color='0.40', ls='--', lw=1.2)
    ax.annotate(r'Wavelength compression ($\lambda_x \to 0$)',
                xy=(0.25, 0.88), xytext=(2.4, 1.20),
                arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.4),
                fontsize=8.8, color='#B23A00', fontweight='bold')
    ax.set_xlim(-0.4, 8.0)
    ax.set_ylim(-1.42, 1.48)
    ax_r.set_ylim(0.5, 5e4)
    ax.set_xlabel(r'Distance from UHR $\xi - \xi_{\mathrm{UHR}}$')
    ax.set_ylabel(r'Normalized oscillation $\mathrm{Re}(E_x)/|E_x|$', color='#D55E00')
    ax_r.set_ylabel(r'Electric field envelope $|E_x|$', color='black')
    ax.set_title('(b) Zoom near UHR: slow-X wavelength compression')
    ax.legend(handles=[l1, l2], loc='lower right', fontsize=8.2)

    # (c) Local Booker dispersion & normalized radial wavelength
    ax = axs[1, 0]
    ax_r = ax.twinx()
    style_twin(ax, ax_r)
    ax.semilogy(xi_disp, Nx_O, color='#0072B2', lw=2.0, label=r'O-mode $N_x$ (stretching)')
    ax.semilogy(xi_disp, Nx_sX, color='#D55E00', lw=2.0, label=r'Slow X-mode $N_x$ (compressing)')
    ax.semilogy(xi_disp, Nx_fX, color='0.45', ls=':', lw=1.6, label=r'Fast X-mode (cuts off at $R=N_\parallel^2$)')
    ax.set_xlim(0, 48)
    ax.set_ylim(0.03, 55.0)
    ax_r.set_yscale('log')
    ax_r.set_ylim(1.0 / 0.03, 1.0 / 55.0)
    for xv, ls in [(xi_rcut, ':'), (xi_uhr, '--'), (xi_ocut, '-.'), (xi_turn, ':')]:
        ax.axvline(xv, color='0.45', ls=ls, lw=1.0)
    ax.annotate('', xy=(37.0, 0.22), xytext=(22.0, 0.55),
                arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.5))
    ax.annotate('', xy=(28.0, 3.8), xytext=(38.0, 1.05),
                arrowprops=dict(arrowstyle='->', color='#D55E00', lw=1.5))
    ax.text(xi_rcut - 4.5, 0.055, 'R-cut', fontsize=8.2, color='0.35')
    ax.text(xi_uhr + 0.6, 22.0, 'UHR\n($\\lambda_x \\to 0$)', fontsize=8.2, color='#B23A00')
    ax.text(xi_ocut - 7.0, 0.055, 'O-cut\n($\\lambda_x \\to \\infty$)', fontsize=8.2, color='#0072B2')
    ax.set_xlabel(r'Normalized coordinate $\xi = k_0 x$')
    ax.set_ylabel(r'Local radial refractive index $N_x(\xi)$')
    ax_r.set_ylabel(r'Local radial wavelength $\lambda_x / \lambda_0 = 1/N_x$')
    ax.set_title('(c) Local Booker dispersion & wavelength trajectory')
    ax.legend(loc='upper left', fontsize=8.0)

    # (d) Dual-nu electrostatic buildup & Poynting flux transfer
    ax = axs[1, 1]
    ax_r = ax.twinx()
    style_twin(ax, ax_r)
    l1, = ax.semilogy(xi, es_ratio + 1e-6, color='#7B3294', lw=1.8,
                      label=r'$|E_x|/|E_\perp|$ ($\nu/\omega=10^{-5}$)')
    l2, = ax.semilogy(wf4['xi'], es_ratio4 + 1e-6, color='#C2A5CF', ls='--', lw=1.5,
                      label=r'$|E_x|/|E_\perp|$ ($\nu/\omega=10^{-4}$)')
    l3, = ax_r.plot(xi, Sx, color='black', lw=2.0, label=r'Radial Poynting flux $S_x$')
    ax.axvline(xi_uhr, color='0.45', ls='--', lw=1.1)
    ax.axvline(xi_ocut, color='0.45', ls='-.', lw=1.1)
    ax.set_xlim(0, 48)
    ax.set_ylim(0.1, 1e4)
    ax_r.set_ylim(-0.08, 1.18)
    ax.set_xlabel(r'Normalized coordinate $\xi = k_0 x$')
    ax.set_ylabel(r'Longitudinal ratio $|E_x| / |E_\perp|$', color='#7B3294')
    ax_r.set_ylabel(r'Normalized Poynting flux $S_x$', color='black')
    ax.set_title('(d) Quasi-electrostatic buildup & UHR power transfer')
    ax.legend(handles=[l1, l2, l3], loc='center left', fontsize=8.2)

    save_fig(fig, "fig2_wavelength_transformation")


# ==============================================================================
# FIGURE 3: Steep Pedestal — O-X-B (Ny=0) vs Direct X-B (Nz=0)
# ==============================================================================
def make_fig3(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 3 / FIG. 3: STEEP PEDESTAL — O-X-B (Ny=0) VS DIRECT X-B (Nz=0)")
    rep.log("=" * 78)

    Y0 = 0.60
    Nz_opt = np.sqrt(Y0 / (1.0 + Y0))

    w_ped_list = np.geomspace(1.0, 32.0, 18)
    k0Ln_vals, T_mj_ang, T_ny0_pk, Nz_pk_vals, T_xb_pk, Ny_xb_vals = [], [], [], [], [], []
    rep.log(f"Parameters: X_core=4.5, Y={Y0}, Nz_Mj={Nz_opt:.5f}, alpha=0")
    rep.log(f"{'w_ped':>6s} | {'k0Ln':>6s} | {'T(0,Nz_Mj)':>10s} | {'T_pk(Ny=0)':>10s} | {'Nz_pk':>7s} | {'T_XB(Nz=0)':>10s} | {'Ny_XB':>6s}")

    for wp in w_ped_list:
        pf, info = make_st_tanh_profile(X_core=4.5, w_ped=wp, Y_edge=Y0, alpha_0=0.0, shear=0.0)
        sol = OXBSpectralSolver(pf, 0.0, info['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)

        t_mj = sol.solve(0.0, Nz_opt)['T_max']
        nz_s = np.linspace(max(0.05, Nz_opt - 0.20), min(0.92, Nz_opt + 0.16), 11)
        nz0 = nz_s[np.argmax([sol.solve(0.0, nz)['T_max'] for nz in nz_s])]
        opt_o = minimize(lambda x: -sol.solve(0.0, float(x[0]))['T_max'], [nz0],
                         bounds=[(0.02, 0.95)], method='L-BFGS-B', options={'eps': 1e-4})

        ny_s = np.linspace(0.0, 0.65, 14)
        ny0 = ny_s[np.argmax([sol.solve(ny, 0.0)['T_max'] for ny in ny_s])]
        opt_x = minimize(lambda x: -sol.solve(float(x[0]), 0.0)['T_max'], [ny0],
                         bounds=[(0.0, 0.85)], method='L-BFGS-B', options={'eps': 1e-4})

        k0Ln_vals.append(info['k0Ln_loc'])
        T_mj_ang.append(t_mj)
        T_ny0_pk.append(float(-opt_o.fun))
        Nz_pk_vals.append(float(opt_o.x[0]))
        T_xb_pk.append(float(-opt_x.fun))
        Ny_xb_vals.append(float(opt_x.x[0]))
        rep.log(f"{wp:6.2f} | {info['k0Ln_loc']:6.2f} | {t_mj:10.5f} | {-opt_o.fun:10.5f} | "
                f"{opt_o.x[0]:7.4f} | {-opt_x.fun:10.5f} | {opt_x.x[0]:6.3f}")

    Nz_grid = np.linspace(0.10, 0.92, 65)
    windows = {}
    for label, wp in [('Steep', 1.2), ('Moderate', 12.0)]:
        pf, info = make_st_tanh_profile(X_core=4.5, w_ped=wp, Y_edge=Y0, alpha_0=0.0, shear=0.0)
        sol = OXBSpectralSolver(pf, 0.0, info['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
        T_fw = np.array([sol.solve(0.0, nz)['T_max'] for nz in Nz_grid])
        T_ana = mjolhus_T(0.0, Nz_grid, info['k0Ln_loc'], Y0)
        windows[label] = (info['k0Ln_loc'], T_fw, T_ana)

    # Upgraded 41x41 2D map with symmetric Nz range [-0.25, 0.85] around direct X-B (Nz=0)
    pf_u, info_u = make_st_tanh_profile(X_core=4.5, w_ped=1.0, Y_edge=Y0, alpha_0=0.0, shear=0.0)
    sol_u = OXBSpectralSolver(pf_u, 0.0, info_u['xi_max_rec'], N_per_dom=14, max_h=3.0, nu_over_w=1e-5)
    ny_2d = np.linspace(-0.55, 0.55, 41)
    nz_2d = np.linspace(-0.25, 0.85, 41)
    T_2d_steep = np.zeros((len(ny_2d), len(nz_2d)))
    for i, ny in enumerate(ny_2d):
        for j, nz in enumerate(nz_2d):
            if ny**2 + nz**2 < 0.96:
                T_2d_steep[i, j] = sol_u.solve(ny, nz)['T_max']

    rep.log(f"\n[3.2] Ultra-steep pedestal 2D map (41x41, k0Ln={info_u['k0Ln_loc']:.2f}, Y={Y0}):")
    rep.log(f"  O-X-B (Ny=0, Nz={Nz_opt:.4f}): T_UHR={sol_u.solve(0.0, Nz_opt)['T_max']:.5f}")
    rep.log(f"  Direct X-B peak (Ny={Ny_xb_vals[0]:.4f}, Nz=0): T_UHR={T_xb_pk[0]:.5f}")

    fig, axs = plt.subplots(1, 3, figsize=(13.8, 4.4), constrained_layout=True)

    # (a) O-X-B vs Direct X-B crossover
    ax = axs[0]
    ax.semilogx(k0Ln_vals, T_ny0_pk, 'o-', color='#0072B2', ms=4.5, label=r'In-plane O-X-B peak ($N_y=0$)')
    ax.semilogx(k0Ln_vals, T_mj_ang, 's--', color='#D55E00', ms=4.0, label=r'At $N_{z,\mathrm{opt}}^{\mathrm{Mj\o lhus}}$ ($N_y=0$)')
    ax.semilogx(k0Ln_vals, T_xb_pk, '^-.', color='#009E73', ms=4.5, label=r'Direct X-B peak ($N_z=0$)')
    ax.axhline(1.0, color='black', ls=':', lw=1.3)
    ax.axvline(0.90, color='0.45', ls='--', lw=1.1)
    ax.axvspan(0.55, 0.90, color='#009E73', alpha=0.09)
    ax.text(0.96, 0.16, r'Crossover $k_0 L_n \approx 0.9$', fontsize=8.2, color='0.30')
    ax.set_xlim(0.55, 25.0)
    ax.set_ylim(-0.03, 1.06)
    ax.set_xlabel(r'Local scale length $k_0 L_n$ at O-cutoff')
    ax.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$')
    ax.set_title(r'(a) O-X-B vs. direct X-B ($Y = 0.60$)')
    ax.legend(loc='center right', fontsize=8.0)

    # (b) 1D in-plane windows with zero-overlap top legend
    ax = axs[1]
    cols = {'Steep': '#D55E00', 'Moderate': '#0072B2'}
    for lbl, (kln, T_fw, T_ana) in windows.items():
        ax.plot(Nz_grid, T_fw, '-', color=cols[lbl], label=fr'Full-wave ($k_0 L_n={kln:.2f}$)')
        ax.plot(Nz_grid, T_ana, '--', color=cols[lbl], alpha=0.72, label=fr'Mjølhus ($k_0 L_n={kln:.2f}$)')
    ax.axvline(Nz_opt, color='0.45', ls=':', lw=1.2)
    ax.set_xlabel(r'Parallel refractive index $N_z$ ($N_y = 0$)')
    ax.set_ylabel(r'$T_{\mathrm{UHR}}$')
    ax.set_ylim(-0.03, 1.25)
    ax.set_title('(b) In-plane ($N_y=0$) angular windows')
    ax.legend(loc='upper center', ncol=2, fontsize=7.6, columnspacing=0.9)

    # (c) 2D contour map showing symmetric direct X-B peak + oblique O-X-B window
    ax = axs[2]
    cf = ax.contourf(nz_2d, ny_2d, T_2d_steep, levels=np.linspace(0.05, 1.0, 20), cmap='inferno')
    ax.contour(nz_2d, ny_2d, T_2d_steep, levels=[0.5, 0.8, 0.95], colors='white', linewidths=0.85, linestyles='--')
    ax.axvline(0.0, color='white', ls=':', lw=0.8, alpha=0.65)
    ax.plot(Nz_opt, 0.0, 'c+', ms=10, mew=2.0, label='O-X-B ($N_y=0$)')
    ax.plot(0.0, Ny_xb_vals[0], '*', color='#00FF7F', ms=10.5, mec='black', mew=0.6, label='Direct X-B ($N_z=0$)')
    ax.set_xlabel(r'Toroidal $N_z$')
    ax.set_ylabel(r'Poloidal $N_y$')
    ax.set_title(fr'(c) 2D $T_{{\mathrm{{UHR}}}}^{{\max}}$ at $k_0 L_n = {info_u["k0Ln_loc"]:.2f}$')
    ax.legend(loc='lower right', fontsize=8.0)
    ax.grid(False)
    cbar = fig.colorbar(cf, ax=ax, shrink=0.95)
    cbar.set_label(r'$T_{\mathrm{UHR}}^{\max}$')

    save_fig(fig, "fig3_steep_pedestal")


# ==============================================================================
# FIGURE 4: Bounded Magnetic Shear (L_alpha = 10) & 2D Window Distortion
# ==============================================================================
def make_fig4(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 4 / FIG. 4: BOUNDED MAGNETIC SHEAR (L_alpha=10) & 2D WINDOW")
    rep.log("=" * 78)

    w_ped = 11.0
    Y_edge = 0.65
    alpha0 = np.deg2rad(35.0)
    well_depth = 0.12
    L_sh = 10.0

    pf_ref, info_ref = make_st_tanh_profile(
        X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=well_depth,
        alpha_0=alpha0, shear=0.0, L_shear=L_sh
    )
    Y_oc = pf_ref(info_ref['xi_ocut_ref'])[1]
    Np0 = np.sqrt(Y_oc / (1.0 + Y_oc))
    Ny_mj, Nz_mj = Np0 * np.sin(alpha0), Np0 * np.cos(alpha0)
    rep.log(f"Base profile: k0Ln={info_ref['k0Ln_loc']:.2f}, Y(Ocut)={Y_oc:.3f}, alpha0=35.0 deg, L_alpha={L_sh}")
    rep.log(f"Local Mjolhus opt=(Ny={Ny_mj:.4f}, Nz={Nz_mj:.4f})")

    n_g = 35
    Ny_grid = np.linspace(Ny_mj - 0.35, Ny_mj + 0.35, n_g)
    Nz_grid = np.linspace(Nz_mj - 0.35, Nz_mj + 0.35, n_g)

    cases = [
        ('(a) Zero shear ($s_\\alpha = 0$)', 0.0),
        ('(b) Positive shear ($s_\\alpha = +0.06, L_\\alpha=10$)', +0.06),
        ('(c) Negative shear ($s_\\alpha = -0.06, L_\\alpha=10$)', -0.06),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.3), sharey=True, constrained_layout=True)
    levels = np.linspace(0.05, 1.0, 20)

    # Reference line along b_hat(xi_Ocut) direction through Mjolhus optimum
    t_b = np.linspace(-0.22, 0.22, 20)
    nz_bline = Nz_mj + t_b * np.cos(alpha0)
    ny_bline = Ny_mj + t_b * np.sin(alpha0)

    for ax, (title, sh) in zip(axs, cases):
        pf, info = make_st_tanh_profile(
            X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=well_depth,
            alpha_0=alpha0, shear=sh, L_shear=L_sh
        )
        a_edge = np.rad2deg(pf(0.0)[2])
        a_core = np.rad2deg(pf(info['xi_max_rec'])[2])
        sol = OXBSpectralSolver(pf, 0.0, info['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
        t0 = time.perf_counter()
        T_map = np.zeros((n_g, n_g))
        for i, ny in enumerate(Ny_grid):
            for j, nz in enumerate(Nz_grid):
                T_map[i, j] = sol.solve(ny, nz)['T_max']
        dt = time.perf_counter() - t0

        idx_best = np.unravel_index(np.argmax(T_map), T_map.shape)
        opt = minimize(
            lambda x: -sol.solve(float(x[0]), float(x[1]))['T_max'],
            [Ny_grid[idx_best[0]], Nz_grid[idx_best[1]]],
            bounds=[(Ny_grid[0], Ny_grid[-1]), (Nz_grid[0], Nz_grid[-1])],
            method='L-BFGS-B', options={'eps': 1e-4}
        )
        Ny_best, Nz_best = float(opt.x[0]), float(opt.x[1])
        T_best = float(-opt.fun)
        T_at_mj = sol.solve(Ny_mj, Nz_mj)['T_max']
        rep.log(f"  shear={sh:+.2f} (alpha_edge={a_edge:+.1f} deg, alpha_core={a_core:+.1f} deg): "
                f"2D ({n_g}x{n_g}) in {dt:.2f}s | opt=({Ny_best:.4f}, {Nz_best:.4f}), T_opt={T_best:.4f} | "
                f"shift=({Ny_best-Ny_mj:+.4f}, {Nz_best-Nz_mj:+.4f}), T(Mj)={T_at_mj:.4f}")

        cf = ax.contourf(Nz_grid, Ny_grid, T_map, levels=levels, cmap='inferno')
        ax.contour(Nz_grid, Ny_grid, T_map, levels=[0.5, 0.8, 0.95], colors='white', linewidths=0.85, linestyles='--')
        ax.plot(nz_bline, ny_bline, ':', color='cyan', lw=1.1, alpha=0.8, label=r'$\hat{\mathbf{b}}(\xi_{\mathrm{O}})$ dir.')
        ax.plot(Nz_mj, Ny_mj, 'c+', ms=10, mew=2.0, label='Local Mjølhus opt.')
        ax.plot(Nz_best, Ny_best, 'wo', ms=6.5, mec='black', mew=1.2, label='Full-wave opt.')
        ax.set_xlabel(r'Toroidal $N_z$')
        ax.set_title(title, fontsize=10.5)
        ax.grid(False)
        if ax is axs[0]:
            ax.set_ylabel(r'Poloidal $N_y$')
            ax.legend(loc='lower left', fontsize=8.1)

    cbar = fig.colorbar(cf, ax=axs, shrink=0.92, pad=0.015)
    cbar.set_label(r'Optimal UHR absorption $T_{\mathrm{UHR}}^{\max}$')
    save_fig(fig, "fig4_magnetic_shear_2d")


# ==============================================================================
# FIGURE 5 (FLAGSHIP 2x2): Nonlocal Edge Magnetic Shear vs Local Window Shift
# ==============================================================================
def make_fig5_nonlocal_shear(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 5 / FIG. 5: NONLOCAL EDGE MAGNETIC SHEAR & POLARIZATION SENSITIVITY")
    rep.log("=" * 78)

    w_ped = 12.0
    Y_edge = 0.65
    alpha0 = np.deg2rad(35.0)
    well_depth = 0.12

    pf0, info0 = make_st_tanh_profile(
        X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=well_depth,
        alpha_0=alpha0, shear=0.0, L_shear=10.0
    )
    sol0 = OXBSpectralSolver(pf0, 0.0, info0['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
    Y_oc0 = pf0(info0['xi_ocut_ref'])[1]
    Np0 = np.sqrt(Y_oc0 / (1.0 + Y_oc0))
    Ny_mj, Nz_mj = Np0 * np.sin(alpha0), Np0 * np.cos(alpha0)
    p_ref_noshear = sol0.solve(Ny_mj, Nz_mj)['p_opt']
    xu0, xo0 = sol0.uhr_roots[0], sol0.ocut_roots[0]

    rep.log(f"Base profile: k0Ln={info0['k0Ln_loc']:.2f}, Y(Ocut)={Y_oc0:.3f}, alpha0=35.0 deg, "
            f"xi_UHR={xu0:.2f}, xi_Ocut={xo0:.2f}, Mjolhus=(Ny={Ny_mj:.4f}, Nz={Nz_mj:.4f})")

    shears = np.linspace(-0.06, 0.06, 17)
    L_cases = [
        (5.0,    r'Bounded $L_\alpha = 5$',       '#0072B2', 'o-'),
        (10.0,   r'Bounded $L_\alpha = 10$',      '#009E73', 's--'),
        (20.0,   r'Bounded $L_\alpha = 20$',      '#E69F00', '^-.'),
        (np.inf, r'Linear ($L_\alpha\to\infty$)', '#D55E00', 'd:'),
    ]

    results_L = {}
    for Ls, lbl, col, sty in L_cases:
        T_svd_arr, T_unc_arr, psi_arr, chi_arr, a0_arr = [], [], [], [], []
        for sh in shears:
            pf, info = make_st_tanh_profile(
                X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=well_depth,
                alpha_0=alpha0, shear=sh, L_shear=Ls
            )
            sol = OXBSpectralSolver(pf, 0.0, info['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
            r_mj = sol.solve(Ny_mj, Nz_mj, p_in=p_ref_noshear)
            T_svd_arr.append(r_mj['T_max'])
            T_unc_arr.append(r_mj['T_pin'])
            psi_arr.append(r_mj['psi_opt'])
            chi_arr.append(r_mj['chi_opt'])
            a0_arr.append(np.rad2deg(pf(0.0)[2]))

        psi_unw = np.rad2deg(0.5 * np.unwrap(2.0 * np.deg2rad(psi_arr)))
        results_L[Ls] = {
            'T_svd': np.array(T_svd_arr),
            'T_unc': np.array(T_unc_arr),
            'psi': psi_unw,
            'chi': np.array(chi_arr),
            'a_edge': np.array(a0_arr),
            'label': lbl, 'color': col, 'style': sty
        }
        dpol_m = (T_svd_arr[0] - T_unc_arr[0]) * 100
        dpol_p = (T_svd_arr[-1] - T_unc_arr[-1]) * 100
        rep.log(f"\n[L_alpha = {Ls}]:")
        rep.log(f"  s=-0.06: alpha(0)={a0_arr[0]:+6.1f} deg | T_svd={T_svd_arr[0]:.4f} | T_uncomp={T_unc_arr[0]:.4f} | dT_pol={dpol_m:.2f}% | psi={psi_unw[0]:+6.1f}, chi={chi_arr[0]:+5.1f}")
        rep.log(f"  s= 0.00: alpha(0)={a0_arr[8]:+6.1f} deg | T_svd={T_svd_arr[8]:.4f} | T_uncomp={T_unc_arr[8]:.4f} | psi={psi_unw[8]:+6.1f}, chi={chi_arr[8]:+5.1f}")
        rep.log(f"  s=+0.06: alpha(0)={a0_arr[-1]:+6.1f} deg | T_svd={T_svd_arr[-1]:.4f} | T_uncomp={T_unc_arr[-1]:.4f} | dT_pol={dpol_p:.2f}% | psi={psi_unw[-1]:+6.1f}, chi={chi_arr[-1]:+5.1f}")
        rep.log(f"  Unwrapped psi span = {psi_unw[-1]-psi_unw[0]:.1f} deg; chi span = [{np.min(chi_arr):.1f}, {np.max(chi_arr):.1f}] deg")

    fig, axs = plt.subplots(2, 2, figsize=(11.4, 8.4), constrained_layout=True)

    # (a) Pitch-angle profiles alpha(xi) at s_alpha = -0.06 (same local value & slope at O-cut!)
    ax = axs[0, 0]
    xi_p = np.linspace(0.0, 62.0, 400)
    for Ls, lbl, col, sty in L_cases:
        pf_s, _ = make_st_tanh_profile(
            X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=well_depth,
            alpha_0=alpha0, shear=-0.06, L_shear=Ls
        )
        ls_only = sty[1:] if len(sty) > 1 else '-'
        ax.plot(xi_p, np.rad2deg(pf_s(xi_p)[2]), ls=ls_only, color=col, lw=1.9, label=lbl)
    ax.axvspan(xu0, xo0, color='0.65', alpha=0.25, label='UHR to O-cutoff')
    ax.axhline(90.0, color='0.35', ls='--', lw=1.0)
    ax.text(2.0, 94.0, r'$\alpha = 90^\circ$ ($B_t$ reversal)', fontsize=8.2, color='0.30')
    ax.plot(xo0, 35.0, 'ko', ms=5.5, zorder=5)
    ax.set_xlim(0, 62)
    ax.set_ylim(-25, 205)
    ax.set_xlabel(r'Normalized coordinate $\xi = k_0 x$')
    ax.set_ylabel(r'Magnetic pitch angle $\alpha(\xi)$ (deg)')
    ax.set_title(r'(a) Shear profiles at $s_\alpha = -0.06$ (same local $\alpha_0, s_\alpha$)')
    ax.legend(loc='upper right', fontsize=8.0)

    # (b) Scale separation: local T_svd vs nonlocal T_uncomp
    ax = axs[0, 1]
    ax.plot(shears, results_L[5.0]['T_svd'], '-', color='black', lw=2.2,
            label=r'SVD opt. pol. ($L_\alpha=5\text{--}\infty$, overlaps)')
    for Ls, lbl, col, sty in L_cases:
        ax.plot(shears, results_L[Ls]['T_unc'], sty, color=col, ms=4.3, label=fr'Uncomp. pol.: {lbl}')
    ax.set_xlabel(r'Local O-cutoff shear $s_\alpha = d\alpha/d\xi|_{\mathrm{O}}$')
    ax.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$')
    ax.set_ylim(0.73, 1.02)
    ax.set_title(r'(b) Local $T_{\mathrm{SVD}}$ vs. nonlocal polarization loss')
    ax.legend(loc='lower left', fontsize=7.8)

    # (c) Unwrapped optimal orientation psi_opt
    ax = axs[1, 0]
    for Ls, lbl, col, sty in L_cases:
        ax.plot(shears, results_L[Ls]['psi'], sty, color=col, ms=4.3, label=lbl)
    ax.set_xlabel(r'Local O-cutoff shear $s_\alpha = d\alpha/d\xi|_{\mathrm{O}}$')
    ax.set_ylabel(r'Unwrapped orientation $\psi_{\mathrm{opt}}$ (deg)')
    ax.set_title('(c) Nonlocal sensitivity of ellipse orientation')
    ax.legend(loc='upper left', fontsize=8.1)

    # (d) Optimal ellipticity chi_opt
    ax = axs[1, 1]
    for Ls, lbl, col, sty in L_cases:
        ax.plot(shears, results_L[Ls]['chi'], sty, color=col, ms=4.3, label=lbl)
    ax.set_xlabel(r'Local O-cutoff shear $s_\alpha = d\alpha/d\xi|_{\mathrm{O}}$')
    ax.set_ylabel(r'Ellipticity angle $\chi_{\mathrm{opt}}$ (deg)')
    ax.set_title('(d) Nonlocal sensitivity of ellipticity')
    ax.legend(loc='lower right', fontsize=8.1)

    save_fig(fig, "fig5_nonlocal_shear_polarization")


# ==============================================================================
# FIGURE 6: High-Beta Diamagnetic Well (+ Inset) & Converged Filament Sweep
# ==============================================================================
def make_fig6(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 6 / FIG. 6: DIAMAGNETIC WELL & CONVERGED FILAMENT SWEEP (Y=0.65)")
    rep.log("=" * 78)

    w_ped = 10.0
    Y_edge = 0.65

    Nz_scan = np.linspace(0.32, 0.88, 57)
    well_depths = [0.0, 0.15, 0.30]
    well_curves, well_Y_profs = {}, {}
    xi_well_plot = np.linspace(0.0, 75.0, 300)
    rep.log("[6.1] High-beta Diamagnetic Well Effect (Y_edge=0.65, w_ped=10):")
    for wd in well_depths:
        pf, info = make_st_tanh_profile(X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=wd)
        sol = OXBSpectralSolver(pf, 0.0, info['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
        T_arr = np.array([sol.solve(0.0, nz)['T_max'] for nz in Nz_scan])
        well_curves[wd] = T_arr
        well_Y_profs[wd] = pf(xi_well_plot)[1]
        Y_oc = pf(info['xi_ocut_ref'])[1]
        gap = sol.ocut_roots[0] - sol.uhr_roots[0]
        Nz_pk = Nz_scan[np.argmax(T_arr)]
        rep.log(f"  well={int(wd*100):2d}% | Y(Ocut)={Y_oc:.3f} | UHR-Ocut gap={gap:.2f} | "
                f"Nz_peak~{Nz_pk:.3f}, T_peak={np.max(T_arr):.4f}")

    # Strictly converged 121-point radial sweep
    pf_b, info_b = make_st_tanh_profile(X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=0.12)
    sol_b = OXBSpectralSolver(pf_b, 0.0, info_b['xi_max_rec'], N_per_dom=16, max_h=2.0, nu_over_w=1e-5)
    xu0, xo0 = sol_b.uhr_roots[0], sol_b.ocut_roots[0]
    Y_oc = pf_b(xo0)[1]
    Nz_opt = np.sqrt(Y_oc / (1.0 + Y_oc))

    xi_sweep = np.linspace(xu0 - 6.0, xo0 + 4.5, 121)
    T_fil_opt, T_fil_off, T_cav_opt = [], [], []
    max_uhr_cnt = 1
    t0_sw = time.perf_counter()
    for xp in xi_sweep:
        extra_f = [xp - 1.5, xp, xp + 1.5]
        pf_p, info_p = make_st_tanh_profile(
            X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=0.12,
            pert_amp=+0.35, pert_xi=xp, pert_w=1.5
        )
        sp = OXBSpectralSolver(
            pf_p, 0.0, info_p['xi_max_rec'], N_per_dom=18, max_h=1.5, nu_over_w=1e-5,
            extra_pts=extra_f
        )
        max_uhr_cnt = max(max_uhr_cnt, len(sp.uhr_roots))
        T_fil_opt.append(sp.solve(0.0, Nz_opt)['T_max'])
        T_fil_off.append(sp.solve(0.0, Nz_opt + 0.08)['T_max'])

        pf_m, info_m = make_st_tanh_profile(
            X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=0.12,
            pert_amp=-0.30, pert_xi=xp, pert_w=1.5
        )
        sm = OXBSpectralSolver(
            pf_m, 0.0, info_m['xi_max_rec'], N_per_dom=18, max_h=1.5, nu_over_w=1e-5,
            extra_pts=extra_f
        )
        T_cav_opt.append(sm.solve(0.0, Nz_opt)['T_max'])
    dt_sw = time.perf_counter() - t0_sw

    T_fil_opt = np.array(T_fil_opt)
    T_fil_off = np.array(T_fil_off)
    T_cav_opt = np.array(T_cav_opt)

    idx_min = int(np.argmin(T_fil_off))
    xp_min = float(xi_sweep[idx_min])
    pf_chk, info_chk = make_st_tanh_profile(
        X_core=4.5, w_ped=w_ped, Y_edge=Y_edge, well_depth=0.12,
        pert_amp=+0.35, pert_xi=xp_min, pert_w=1.5
    )
    extra_c = [xp_min - 1.5, xp_min, xp_min + 1.5]
    s_c1 = OXBSpectralSolver(pf_chk, 0.0, info_chk['xi_max_rec'], N_per_dom=18, max_h=1.5, nu_over_w=1e-5, extra_pts=extra_c)
    s_c2 = OXBSpectralSolver(pf_chk, 0.0, info_chk['xi_max_rec'], N_per_dom=22, max_h=0.75, nu_over_w=1e-5, extra_pts=extra_c)
    r_c1 = s_c1.solve_with_fields(0.0, Nz_opt + 0.08)
    r_c2 = s_c2.solve_with_fields(0.0, Nz_opt + 0.08)

    rep.log(f"\n[6.2] Converged 121-Point Edge Filament/Cavity Sweep (computed in {dt_sw:.2f} s):")
    rep.log(f"  Unperturbed: xi_UHR={xu0:.2f}, xi_Ocut={xo0:.2f}, T(Nz_opt)={sol_b.solve(0.0, Nz_opt)['T_max']:.4f}, "
            f"T(Nz_opt+0.08)={sol_b.solve(0.0, Nz_opt+0.08)['T_max']:.4f}")
    rep.log(f"  Max simultaneous UHR crossings detected: {max_uhr_cnt}")
    rep.log(f"  Filament (+0.35) at Nz_opt:      min T = {np.min(T_fil_opt):.4f} at xi_p-xi_Ocut = {xi_sweep[np.argmin(T_fil_opt)]-xo0:+.2f}")
    rep.log(f"  Cavity   (-0.30) at Nz_opt:      min T = {np.min(T_cav_opt):.4f} at xi_p-xi_Ocut = {xi_sweep[np.argmin(T_cav_opt)]-xo0:+.2f}")
    rep.log(f"  Filament (+0.35) at Nz_opt+0.08: min/max T = {np.min(T_fil_off):.6f} / {np.max(T_fil_off):.6f} "
            f"(swing = {(np.max(T_fil_off)-np.min(T_fil_off))*100:.2f} pp) at xi_p-xi_Ocut = {xp_min-xo0:+.2f}")
    rep.log(f"  Mesh convergence at deepest dip (xi_p={xp_min:.3f}):")
    rep.log(f"    N=18, max_h=1.50 (K={s_c1.K:3d}): T={r_c1['T_max']:.10f}, ConsErr={r_c1['cons_err']:.2e}")
    rep.log(f"    N=22, max_h=0.75 (K={s_c2.K:3d}): T={r_c2['T_max']:.10f}, ConsErr={r_c2['cons_err']:.2e}")
    rep.log(f"    |T(N=18) - T(N=22)| = {abs(r_c1['T_max'] - r_c2['T_max']):.2e}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # (a) Diamagnetic well shift + inset showing Y(xi) well profiles
    styles = {0.0: ('-', 'black'), 0.15: ('--', '#0072B2'), 0.30: ('-.', '#D55E00')}
    for wd in well_depths:
        ls, col = styles[wd]
        ax1.plot(Nz_scan, well_curves[wd], ls=ls, color=col,
                 label=fr'$\Delta B/B_0 = {int(wd*100)}\%$')
    ax1.set_xlabel(r'Parallel refractive index $N_z$ ($N_y = 0$)')
    ax1.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$')
    ax1.set_ylim(-0.03, 1.08)
    ax1.set_title('(a) Window shift from high-$\\beta$ diamagnetic well')
    ax1.legend(loc='upper right')

    ax_ins = ax1.inset_axes([0.08, 0.50, 0.36, 0.40])
    for wd in well_depths:
        ls, col = styles[wd]
        ax_ins.plot(xi_well_plot, well_Y_profs[wd], ls=ls, color=col, lw=1.3)
    ax_ins.axvline(xo0, color='0.45', ls=':', lw=0.9)
    ax_ins.set_xlim(20, 72)
    ax_ins.set_ylim(0.42, 0.68)
    ax_ins.set_xlabel(r'$\xi$', fontsize=8.0, labelpad=1)
    ax_ins.set_ylabel(r'$Y(\xi)$', fontsize=8.0, labelpad=1)
    ax_ins.tick_params(labelsize=7.5)
    ax_ins.set_title('Magnetic well', fontsize=8.0, pad=2)

    # (b) Converged 121-point filament/cavity sweep
    rel_x = xi_sweep - xo0
    ax2.plot(rel_x, T_fil_opt, '-', color='#D55E00', lw=1.8, label=r'Filament $\delta X=+0.35$ (at $N_{z,\mathrm{opt}}$)')
    ax2.plot(rel_x, T_cav_opt, '--', color='#0072B2', lw=1.8, label=r'Cavity $\delta X=-0.30$ (at $N_{z,\mathrm{opt}}$)')
    ax2.plot(rel_x, T_fil_off, '-.', color='#009E73', lw=1.8, label=r'Filament $\delta X=+0.35$ (off-opt $+0.08$)')
    ax2.axvspan(xu0 - xo0, 0.0, color='0.65', alpha=0.22, label='UHR to O-cutoff zone')
    ax2.plot(xp_min - xo0, T_fil_off[idx_min], 'ko', ms=5.0, zorder=5)
    ax2.annotate(fr'Min $T={T_fil_off[idx_min]:.3f}$' + '\n' + r'(conv. $<4\times 10^{-12}$)',
                 xy=(xp_min - xo0, T_fil_off[idx_min]),
                 xytext=(xp_min - xo0 - 5.2, T_fil_off[idx_min] + 0.08),
                 arrowprops=dict(arrowstyle='->', color='black', lw=1.0),
                 fontsize=8.0)
    ax2.set_xlabel(r'Perturbation center $\xi_p - \xi_{\mathrm{O\text{-}cut}}$')
    ax2.set_ylabel(r'UHR absorption efficiency $T_{\mathrm{UHR}}$')
    ax2.set_ylim(0.26, 1.05)
    ax2.set_title('(b) Converged sensitivity to edge density perturbations')
    ax2.legend(loc='lower right', fontsize=8.0)

    save_fig(fig, "fig6_diamagnetic_well_and_filament")


# ==============================================================================
# FIGURE 7: Exact 3D Finite Gaussian Beam Synthesis (61x61 Grid + Tolerance Bars)
# ==============================================================================
def make_fig7(rep):
    rep.log("\n" + "=" * 78)
    rep.log("SECTION 7 / FIG. 7: EXACT 3D FINITE GAUSSIAN BEAM (Y_edge=0.65, L_alpha=10)")
    rep.log("=" * 78)

    alpha0 = np.deg2rad(35.0)
    L_sh = 10.0
    pf_st, info_st = make_st_tanh_profile(
        X_core=5.0, w_ped=7.5, Y_edge=0.65, well_depth=0.12,
        alpha_0=alpha0, shear=0.05, L_shear=L_sh
    )
    sol_st = OXBSpectralSolver(pf_st, 0.0, info_st['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)

    Y_oc = pf_st(info_st['xi_ocut_ref'])[1]
    Np0 = np.sqrt(Y_oc / (1.0 + Y_oc))
    Ny_mj, Nz_mj = Np0 * np.sin(alpha0), Np0 * np.cos(alpha0)

    opt = minimize(
        lambda x: -sol_st.solve(float(x[0]), float(x[1]))['T_max'],
        [Ny_mj, Nz_mj], bounds=[(-0.85, 0.85), (-0.85, 0.85)],
        method='L-BFGS-B', options={'eps': 1e-4}
    )
    Ny_opt, Nz_opt = float(opt.x[0]), float(opt.x[1])
    res_opt = sol_st.solve(Ny_opt, Nz_opt)
    p_opt_beam = res_opt['p_opt']

    pf_ns, info_ns = make_st_tanh_profile(
        X_core=5.0, w_ped=7.5, Y_edge=0.65, well_depth=0.12,
        alpha_0=alpha0, shear=0.0, L_shear=L_sh
    )
    sol_ns = OXBSpectralSolver(pf_ns, 0.0, info_ns['xi_max_rec'], N_per_dom=14, max_h=4.0, nu_over_w=1e-5)
    p_uncomp = sol_ns.solve(Ny_mj, Nz_mj)['p_opt']

    r2_max = 0.96
    t0 = time.perf_counter()
    n_g = 61
    Ny_grid = np.linspace(-0.30, 0.90, n_g)
    Nz_grid = np.linspace(-0.20, 0.95, n_g)
    T_map_optpol = np.zeros((n_g, n_g))
    T_map_uncomp = np.zeros((n_g, n_g))
    for i, ny in enumerate(Ny_grid):
        for j, nz in enumerate(Nz_grid):
            if ny**2 + nz**2 >= r2_max:
                continue
            r = sol_st.solve(ny, nz, p_in=p_opt_beam)
            T_map_optpol[i, j] = r['T_pin']
            T_map_uncomp[i, j] = float(1.0 - np.linalg.norm(r['R_mat'] @ p_uncomp)**2)
    dt_map = time.perf_counter() - t0

    w0_list = np.linspace(0.6, 5.0, 25)
    T_beam_opt = [gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map_optpol, Ny_opt, Nz_opt, w0, r2_max) for w0 in w0_list]
    T_beam_mj = [gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map_uncomp, Ny_mj, Nz_mj, w0, r2_max) for w0 in w0_list]

    th_opt_deg = np.rad2deg(np.arcsin(Ny_opt))
    ph_opt_deg = np.rad2deg(np.arcsin(Nz_opt / np.cos(np.deg2rad(th_opt_deg))))
    th_mj_deg = np.rad2deg(np.arcsin(Ny_mj))
    ph_mj_deg = np.rad2deg(np.arcsin(Nz_mj / np.cos(np.deg2rad(th_mj_deg))))

    def eval_steer(ph_d, th_d, w0=2.5):
        th_r, ph_r = np.deg2rad(th_d), np.deg2rad(ph_d)
        return gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map_optpol,
                                        np.sin(th_r), np.cos(th_r) * np.sin(ph_r), w0, r2_max)

    ph_fine = np.linspace(ph_opt_deg - 15.0, ph_opt_deg + 15.0, 301)
    T_ph = np.array([eval_steer(ph, th_opt_deg, 2.5) for ph in ph_fine])
    ph_ok = ph_fine[T_ph >= 0.80]
    dph_minus, dph_plus = ph_ok[0] - ph_opt_deg, ph_ok[-1] - ph_opt_deg

    th_fine = np.linspace(th_opt_deg - 15.0, th_opt_deg + 15.0, 301)
    T_th = np.array([eval_steer(ph_opt_deg, th, 2.5) for th in th_fine])
    th_ok = th_fine[T_th >= 0.80]
    dth_minus, dth_plus = th_ok[0] - th_opt_deg, th_ok[-1] - th_opt_deg

    rep.log(f"ST H-mode profile: X_core=5.0, k0Ln={info_st['k0Ln_loc']:.2f}, Y(Ocut)={Y_oc:.3f}, "
            f"alpha0=35 deg, shear=+0.05, L_alpha={L_sh}, well=12%")
    rep.log(f"2D map ({n_g}x{n_g}, exact 3D beam distance, r2_max={r2_max}) computed in {dt_map:.2f} s")
    rep.log(f"Full-wave optimal: (Ny={Ny_opt:.4f}, Nz={Nz_opt:.4f}) -> (phi_tor={ph_opt_deg:.2f} deg, theta_pol={th_opt_deg:.2f} deg)")
    rep.log(f"Optimal polarization: psi={res_opt['psi_opt']:+.1f} deg, chi={res_opt['chi_opt']:+.1f} deg")
    rep.log(f"Local Mjolhus:     (Ny={Ny_mj:.4f}, Nz={Nz_mj:.4f}) -> (phi_tor={ph_mj_deg:.2f} deg, theta_pol={th_mj_deg:.2f} deg)")
    rep.log(f"Exact single-axis T_beam >= 0.80 tolerances at w0=2.5*lambda0:")
    rep.log(f"  Toroidal delta_phi:   [{dph_minus:+.2f}, {dph_plus:+.2f}] deg")
    rep.log(f"  Poloidal delta_theta: [{dth_minus:+.2f}, {dth_plus:+.2f}] deg")

    rep.log("\nFinite Gaussian Beam Efficiency Table (exact 3D distance, 61x61 grid):")
    rep.log(f"{'w0/lambda0':>10s} | {'T_beam(opt)':>11s} | {'T_beam(Mj+uncomp)':>17s} | {'Gain(%)':>8s}")
    for w_chk in [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
        to = gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map_optpol, Ny_opt, Nz_opt, w_chk, r2_max)
        tu = gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map_uncomp, Ny_mj, Nz_mj, w_chk, r2_max)
        rep.log(f"{w_chk:10.2f} | {to:11.4f} | {tu:17.4f} | {(to-tu)*100:+8.2f}")

    # Smooth 41x41 steering map at w0 = 2.5 lambda0
    phi_deg = np.linspace(8.0, 56.0, 41)
    theta_deg = np.linspace(-4.0, 44.0, 41)
    T_steer = np.zeros((len(theta_deg), len(phi_deg)))
    for i, th in enumerate(theta_deg):
        for j, ph in enumerate(phi_deg):
            T_steer[i, j] = eval_steer(ph, th, 2.5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5), constrained_layout=True)

    # (a) Beam efficiency vs waist
    ax1.plot(w0_list, T_beam_opt, 'o-', color='#0072B2', ms=4.5,
             label='Full-wave opt. angle & SVD pol.')
    ax1.plot(w0_list, T_beam_mj, 's--', color='#D55E00', ms=4.3,
             label='Mjølhus angle & uncompensated pol.')
    ax1.axhline(0.90, color='0.45', ls=':', lw=1.1)
    ax1.axvline(2.5, color='0.45', ls=':', lw=1.1)
    ax1.text(2.60, 0.42, r'$w_0 = 2.5\,\lambda_0$ ($T=0.905$)', fontsize=8.4, color='0.30')
    ax1.set_xlabel(r'Gaussian beam waist $w_0 / \lambda_0$')
    ax1.set_ylabel(r'Beam-averaged coupling $T_{\mathrm{beam}}$')
    ax1.set_ylim(0.35, 1.03)
    ax1.set_title(fr'(a) Finite Gaussian beam ($k_0 L_n = {info_st["k0Ln_loc"]:.2f},\ L_\alpha=10$)')
    ax1.legend(loc='lower right')

    # (b) Steering map with exact T >= 0.80 tolerance crosshairs
    cf = ax2.contourf(phi_deg, theta_deg, T_steer, levels=np.linspace(0.05, 1.0, 20), cmap='viridis')
    ax2.contour(phi_deg, theta_deg, T_steer, levels=[0.5, 0.8, 0.9], colors='white', linewidths=0.9, linestyles='--')
    ax2.errorbar(ph_opt_deg, th_opt_deg,
                 xerr=[[-dph_minus], [dph_plus]], yerr=[[-dth_minus], [dth_plus]],
                 fmt='none', ecolor='white', elinewidth=1.5, capsize=3.5, zorder=4,
                 label=r'$T_{\mathrm{beam}} \ge 0.80$ tol.')
    ax2.plot(ph_mj_deg, th_mj_deg, 'c+', ms=10, mew=2.0, zorder=5, label='Local Mjølhus')
    ax2.plot(ph_opt_deg, th_opt_deg, 'r*', ms=11, mec='white', mew=0.7, zorder=6, label='Optimal steering')
    ax2.set_xlabel(r'Toroidal launch angle $\phi_{\mathrm{tor}}$ (deg)')
    ax2.set_ylabel(r'Poloidal launch angle $\theta_{\mathrm{pol}}$ (deg)')
    ax2.set_title(r'(b) Launcher steering map ($w_0 = 2.5\,\lambda_0$)')
    ax2.legend(loc='lower left', fontsize=8.0)
    ax2.grid(False)
    cbar = fig.colorbar(cf, ax=ax2, shrink=0.95)
    cbar.set_label(r'$T_{\mathrm{beam}}$')

    save_fig(fig, "fig7_st_gaussian_beam")


if __name__ == "__main__":
    rep = ReportLogger(REPORT_PATH)
    rep.log("=" * 78)
    rep.log("O-X-B 1D FULL-WAVE SOLVER (v3) — QUANTITATIVE RESULTS SUMMARY")
    rep.log("=" * 78)
    rep.log(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    rep.log(f"Platform:  {platform.platform()}")
    rep.log(f"Processor: {platform.processor() or platform.machine()}")
    rep.log(f"Python:    {sys.version.split()[0]}, NumPy: {np.__version__}")

    t_start = time.perf_counter()
    make_fig1(rep)
    make_fig2_wavelength(rep)
    make_fig3(rep)
    make_fig4(rep)
    make_fig5_nonlocal_shear(rep)
    make_fig6(rep)
    make_fig7(rep)
    total_s = time.perf_counter() - t_start

    rep.log("\n" + "=" * 78)
    rep.log(f"ALL 7 v3 FIGURES GENERATED SUCCESSFULLY IN {total_s:.2f} s")
    rep.log("=" * 78)
    rep.save()