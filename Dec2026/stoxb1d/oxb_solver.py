"""
oxb_solver.py (v2 — Major Revision Edition)
===========================================
High-accuracy 1D full-wave cold-plasma solver for UHR resonant absorption
and EBW (O-X-B / X-B) coupling in high-beta spherical tokamaks using
Driscoll-Hale multi-domain rectangular Chebyshev spectral collocation with
batched static condensation.

Key v2 upgrades addressing peer-review findings:
  1. Bounded realistic tanh magnetic shear profile alpha(xi) = alpha0 + s*L*tanh((xi-xi_O)/L)
     enabling rigorous study of nonlocal edge magnetic shear effects.
  2. Exact oblique fast-X R-cutoff formula X_R = (1 - Y)*(1 - N_par^2).
  3. Exact 3D unit-vector Gaussian beam angular spectrum integrator with
     consistent propagating-mode domain masking (Ny^2 + Nz^2 < r2_max).
  4. High-resolution critical-layer scanner (n_scan=4000) for multi-UHR filaments.
"""

import numpy as np
from scipy.linalg import solve_banded, svd
from scipy.optimize import brentq


# ==============================================================================
# 1. Chebyshev Spectral Collocation & Quadrature Matrices
# ==============================================================================
def rect_cheb_matrices(N):
    """
    Driscoll-Hale rectangular spectral collocation matrices mapping from
    N+1 Chebyshev-Gauss-Lobatto (CGL) nodes on [-1, 1] to N interior
    Chebyshev-Gauss (CG) nodes on (-1, 1).
    """
    x_cgl = -np.cos(np.pi * np.arange(N + 1) / N)
    z_cg = -np.cos(np.pi * (2 * np.arange(N) + 1) / (2 * N))

    c = np.ones(N + 1)
    c[0] = c[-1] = 2.0
    c *= (-1.0) ** np.arange(N + 1)
    dX = x_cgl[:, None] - x_cgl[None, :]
    D_sq = np.outer(c, 1.0 / c) / (dX + np.eye(N + 1))
    D_sq -= np.diag(np.sum(D_sq, axis=1))

    w = np.ones(N + 1)
    w[0] = w[-1] = 0.5
    w *= (-1.0) ** np.arange(N + 1)
    ratio = w[None, :] / (z_cg[:, None] - x_cgl[None, :])
    P = ratio / np.sum(ratio, axis=1, keepdims=True)
    return x_cgl, z_cg, P, P @ D_sq


def clenshaw_curtis_weights(N):
    """Clenshaw-Curtis quadrature weights on [-1, 1] for N+1 CGL nodes."""
    theta = np.pi * np.arange(N + 1) / N
    w = np.zeros(N + 1)
    v = np.ones(N - 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N**2 - 1)
        for k in range(1, N // 2):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k**2 - 1)
        v -= np.cos(N * theta[1:-1]) / (N**2 - 1)
    else:
        w[0] = w[N] = 1.0 / (N**2)
        for k in range(1, (N - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * k * theta[1:-1]) / (4 * k**2 - 1)
    w[1:-1] = 2.0 * v / N
    return w


# ==============================================================================
# 2. Cold-Plasma Rotated Dielectric Tensor & 4x4 Berreman System
# ==============================================================================
def build_dielectric_and_M(X, Y, alpha, Ny, Nz, nu_over_w):
    """
    Construct the lab-frame rotated cold-plasma dielectric tensor eps(xi) and
    the 4x4 Berreman matrix M(xi) for:
        du/dxi = i * M(xi) * u,   u = [Ey, Ez, c*By, c*Bz]^T,   xi = k0 * x
    with time factor exp(-i*omega*t), Y = e*B/(m_e*omega) > 0, and
        b_hat(xi) = (0, sin(alpha(xi)), cos(alpha(xi))).
    """
    U = 1.0 + 1j * nu_over_w
    denom = U**2 - Y**2
    S = 1.0 - X * U / denom
    D = X * Y / denom
    P = 1.0 - X / U

    ca, sa = np.cos(alpha), np.sin(alpha)
    eps_xx = S
    eps_xy = 1j * D * ca
    eps_yx = -eps_xy
    eps_xz = -1j * D * sa
    eps_zx = -eps_xz
    eps_yy = S * ca**2 + P * sa**2
    eps_yz = (P - S) * sa * ca
    eps_zy = eps_yz
    eps_zz = S * sa**2 + P * ca**2

    inv_exx = 1.0 / eps_xx
    c_Ey = -eps_xy * inv_exx
    c_Ez = -eps_xz * inv_exx
    c_By = Nz * inv_exx
    c_Bz = -Ny * inv_exx

    n = len(X)
    M = np.zeros((n, 4, 4), dtype=np.complex128)
    M[:, 0, 0] = Ny * c_Ey
    M[:, 0, 1] = Ny * c_Ez
    M[:, 0, 2] = Ny * c_By
    M[:, 0, 3] = Ny * c_Bz + 1.0

    M[:, 1, 0] = Nz * c_Ey
    M[:, 1, 1] = Nz * c_Ez
    M[:, 1, 2] = Nz * c_By - 1.0
    M[:, 1, 3] = Nz * c_Bz

    M[:, 2, 0] = -eps_zx * c_Ey - (eps_zy + Ny * Nz)
    M[:, 2, 1] = -eps_zx * c_Ez - (eps_zz - Ny**2)
    M[:, 2, 2] = -eps_zx * c_By
    M[:, 2, 3] = -eps_zx * c_Bz

    M[:, 3, 0] = eps_yx * c_Ey + (eps_yy - Nz**2)
    M[:, 3, 1] = eps_yx * c_Ez + (eps_yz + Ny * Nz)
    M[:, 3, 2] = eps_yx * c_By
    M[:, 3, 3] = eps_yx * c_Bz

    eps = np.zeros((n, 3, 3), dtype=np.complex128)
    eps[:, 0, 0] = eps_xx
    eps[:, 0, 1] = eps_xy
    eps[:, 0, 2] = eps_xz
    eps[:, 1, 0] = eps_yx
    eps[:, 1, 1] = eps_yy
    eps[:, 1, 2] = eps_yz
    eps[:, 2, 0] = eps_zx
    eps[:, 2, 1] = eps_zy
    eps[:, 2, 2] = eps_zz
    return M, eps


def local_booker_branches(X, Y, Npar):
    """
    Exact collisionless cold-plasma local dispersion branches for Nx(xi) at N_perp_t = 0:
        S * Nx^4 - B_cal * Nx^2 + C_cal = 0
    Returns (Nx_O_loop, Nx_fastX, Nx_slowX), with NaN in evanescent zones.
    Note: Fast-X cuts off at oblique R-cutoff R = Npar^2 => X_R = (1 - Y)*(1 - Npar^2).
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    S = 1.0 - X / (1.0 - Y**2)
    D = X * Y / (1.0 - Y**2)
    P = 1.0 - X
    B_cal = (S**2 - D**2 + P * S) - (P + S) * Npar**2
    C_cal = P * ((S - Npar**2)**2 - D**2)
    disc = B_cal**2 - 4.0 * S * C_cal

    valid = (disc >= 0.0) & (np.abs(S) > 1e-12)
    sqrt_disc = np.where(valid, np.sqrt(np.maximum(0.0, disc)), np.nan)
    S_safe = np.where(np.abs(S) > 1e-12, S, np.nan)

    Nx2_1 = (B_cal + sqrt_disc) / (2.0 * S_safe)
    Nx2_2 = (B_cal - sqrt_disc) / (2.0 * S_safe)

    Nx_O_loop = np.where(valid & (Nx2_1 > 0.0), np.sqrt(np.maximum(0.0, Nx2_1)), np.nan)
    Nx_2 = np.where(valid & (Nx2_2 > 0.0), np.sqrt(np.maximum(0.0, Nx2_2)), np.nan)

    Nx_fastX = np.where(S > 0.0, Nx_2, np.nan)
    Nx_slowX = np.where(S < 0.0, Nx_2, np.nan)
    return Nx_O_loop, Nx_fastX, Nx_slowX


def vacuum_basis_and_inv(Ny, Nz):
    """
    Analytical, singularity-free, Poynting-flux-orthonormal vacuum eigenbasis.
    Satisfies W^H J W = diag(+1, +1, -1, -1), hence W^{-1} = Sigma W^H J.
    """
    Nx = np.sqrt(1.0 - Ny**2 - Nz**2)
    W = np.zeros((4, 4), dtype=np.complex128)
    fwd_basis = None
    for idx, sgn in enumerate([+1.0, -1.0]):
        Nvec = np.array([sgn * Nx, Ny, Nz])
        e1 = np.array([Ny, -sgn * Nx, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(Nvec, e1)
        if idx == 0:
            fwd_basis = (e1, e2, Nvec)
        for k, ek in enumerate([e1, e2]):
            E = ek / np.sqrt(Nx)
            B = np.cross(Nvec, E)
            W[:, 2 * idx + k] = [E[1], E[2], B[1], B[2]]

    J = np.array([[0, 0, 0, 1],
                  [0, 0, -1, 0],
                  [0, -1, 0, 0],
                  [1, 0, 0, 0]], dtype=np.complex128) * 0.5
    W_inv = np.diag([1.0, 1.0, -1.0, -1.0]) @ W.conj().T @ J
    return W, W_inv, fwd_basis


def polarization_to_ellipse(p_vec):
    """
    Convert normalized complex polarization vector p = [p1, p2] in the right-handed
    vacuum basis (e1+, e2+) into orientation angle psi (deg, in [-90, 90]) and
    ellipticity angle chi (deg, in [-45, 45]) via Stokes parameters.
    """
    p = np.asarray(p_vec, dtype=np.complex128)
    p = p / np.linalg.norm(p)
    S1 = np.abs(p[0])**2 - np.abs(p[1])**2
    S2 = 2.0 * np.real(p[0].conj() * p[1])
    S3 = 2.0 * np.imag(p[0].conj() * p[1])
    psi_deg = np.rad2deg(0.5 * np.arctan2(S2, S1))
    chi_deg = np.rad2deg(0.5 * np.arcsin(np.clip(S3, -1.0, 1.0)))
    return float(psi_deg), float(chi_deg)


# ==============================================================================
# 3. Automatic Critical-Layer Detection & Adaptive Geometric Mesh
# ==============================================================================
def find_critical_layers(profile_fn, xi_min, xi_max, n_scan=4000):
    """
    Find all UHR (X + Y^2 = 1) and O-cutoff (X = 1) crossings in [xi_min, xi_max].
    Supports non-monotonic profiles (e.g., density filaments/cavities).
    """
    xs = np.linspace(xi_min, xi_max, n_scan)
    X, Y, _ = profile_fn(xs)
    f_uhr = X + Y**2 - 1.0
    f_ocut = X - 1.0

    uhr_roots, ocut_roots = [], []
    for i in range(n_scan - 1):
        if f_uhr[i] * f_uhr[i + 1] <= 0 and (f_uhr[i] != 0 or f_uhr[i + 1] != 0):
            try:
                r = brentq(
                    lambda t: profile_fn(np.array([t]))[0][0]
                    + profile_fn(np.array([t]))[1][0]**2 - 1.0,
                    xs[i], xs[i + 1]
                )
                uhr_roots.append(r)
            except ValueError:
                pass
        if f_ocut[i] * f_ocut[i + 1] <= 0 and (f_ocut[i] != 0 or f_ocut[i + 1] != 0):
            try:
                r = brentq(
                    lambda t: profile_fn(np.array([t]))[0][0] - 1.0,
                    xs[i], xs[i + 1]
                )
                ocut_roots.append(r)
            except ValueError:
                pass
    return np.array(uhr_roots), np.array(ocut_roots)


def make_adaptive_breakpoints(profile_fn, xi_min, xi_max, nu_over_w,
                              ratio=4.0, max_h=6.0, extra_pts=()):
    """
    Build geometrically graded subdomain breakpoints clustering exponentially
    around every UHR singularity (down to Lorentzian width ~ nu/w) and O-cutoff.
    """
    uhr_roots, ocut_roots = find_critical_layers(profile_fn, xi_min, xi_max)
    pts = [xi_min, xi_max] + list(ocut_roots) + list(uhr_roots) + [
        p for p in extra_pts if xi_min < p < xi_max
    ]

    eps_d = 1e-4
    for xu in uhr_roots:
        x1, x2 = max(xi_min, xu - eps_d), min(xi_max, xu + eps_d)
        X1, Y1, _ = profile_fn(np.array([x1]))
        X2, Y2, _ = profile_fn(np.array([x2]))
        S1 = 1.0 - X1[0] / (1.0 - Y1[0]**2)
        S2 = 1.0 - X2[0] / (1.0 - Y2[0]**2)
        dS_dxi = max(abs((S2 - S1) / (x2 - x1)), 1e-3)
        Yu = profile_fn(np.array([xu]))[1][0]
        w_uhr = max(nu_over_w * (1.0 + Yu**2) / (1.0 - Yu**2) / dS_dxi, 1e-8)

        d = 1.5 * w_uhr
        while d < max_h:
            if xu - d > xi_min + 1e-3:
                pts.append(xu - d)
            if xu + d < xi_max - 1e-3:
                pts.append(xu + d)
            d *= ratio

    pts = np.sort(np.unique(pts))
    refined = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < 1e-11:
            continue
        if b - a > max_h:
            n_sub = int(np.ceil((b - a) / max_h))
            for k in range(1, n_sub):
                refined.append(a + k * (b - a) / n_sub)
        refined.append(b)
    return np.array(refined), uhr_roots, ocut_roots


# ==============================================================================
# 4. Main Multi-Domain Static-Condensed Spectral Full-Wave Solver
# ==============================================================================
class OXBSpectralSolver:
    """
    Multi-domain static-condensed Chebyshev spectral solver for 1D full-wave
    cold-plasma UHR resonant absorption / EBW coupling. Precomputes adaptive
    mesh and plasma profile values once so 2D (Ny, Nz) scans run at ~1.5-2.5 ms/pt.
    """
    def __init__(self, profile_fn, xi_min, xi_max, N_per_dom=14, nu_over_w=1e-5,
                 ratio=4.0, max_h=6.0, extra_pts=()):
        self.profile_fn = profile_fn
        self.xi_min = xi_min
        self.xi_max = xi_max
        self.N = N_per_dom
        self.nu = nu_over_w

        self.breakpoints, self.uhr_roots, self.ocut_roots = make_adaptive_breakpoints(
            profile_fn, xi_min, xi_max, nu_over_w,
            ratio=ratio, max_h=max_h, extra_pts=extra_pts
        )
        self.K = len(self.breakpoints) - 1
        self.x_cgl, self.z_cg, self.P, self.D_rect = rect_cheb_matrices(self.N)
        self.h = np.diff(self.breakpoints)

        mid = 0.5 * (self.breakpoints[:-1] + self.breakpoints[1:])
        self.xi_cg = mid[:, None] + 0.5 * self.h[:, None] * self.z_cg[None, :]
        self.X_cg, self.Y_cg, self.alpha_cg = profile_fn(self.xi_cg.ravel())

        self.n_nodes = self.K * self.N + 1
        self.xi_cgl = np.empty(self.n_nodes)
        for m in range(self.K):
            self.xi_cgl[m * self.N : (m + 1) * self.N] = (
                mid[m] + 0.5 * self.h[m] * self.x_cgl[:-1]
            )
        self.xi_cgl[-1] = self.breakpoints[-1]

        I4 = np.eye(4, dtype=np.complex128)
        self.D_term = (
            (2.0 / self.h)[:, None, None, None, None]
            * self.D_rect[None, :, :, None, None]
            * I4
        )

    def solve(self, Ny, Nz, p_in=None):
        """
        Fast static-condensed solve returning reflection matrix R, maximum total
        UHR absorption efficiency T_max = 1 - sigma_min(R)^2, optimal vacuum launch
        polarization (p_opt, psi_opt, chi_opt), and optionally T_pin for fixed p_in.
        """
        if Ny**2 + Nz**2 >= 0.999:
            return {
                'T_max': 0.0, 'p_opt': np.array([1.0, 0.0], dtype=np.complex128),
                'R_mat': np.eye(2, dtype=np.complex128),
                'psi_opt': 0.0, 'chi_opt': 0.0, 'T_pin': 0.0
            }

        M_all, _ = build_dielectric_and_M(
            self.X_cg, self.Y_cg, self.alpha_cg, Ny, Nz, self.nu
        )
        M_all = M_all.reshape(self.K, self.N, 4, 4)

        blocks = self.D_term - 1j * self.P[None, :, :, None, None] * M_all[:, :, None, :, :]
        blocks = blocks.transpose(0, 1, 3, 2, 4).reshape(self.K, 4 * self.N, 4 * (self.N + 1))

        Y_sol = np.linalg.solve(blocks[:, :, :4 * self.N], -blocks[:, :, 4 * self.N:])
        T_mats = Y_sol[:, :4, :]

        n_if = 4 * (self.K + 1)
        kl = ku = 5
        ab = np.zeros((kl + ku + 1, n_if), dtype=np.complex128)
        rhs = np.zeros((n_if, 2), dtype=np.complex128)

        _, W_inv, fwd_basis = vacuum_basis_and_inv(Ny, Nz)
        for r in range(2):
            for c in range(4):
                ab[ku + r - c, c] = W_inv[r, c]
        rhs[0, 0] = rhs[1, 1] = 1.0

        idx_m = np.arange(self.K)
        for j in range(4):
            rr = 2 + 4 * idx_m + j
            cc = 4 * idx_m + j
            ab[ku + rr - cc, cc] = 1.0
        for r in range(4):
            for c in range(4):
                rr = 2 + 4 * idx_m + r
                cc = 4 * (idx_m + 1) + c
                ab[ku + rr - cc, cc] = -T_mats[:, r, c]

        # Deep overdense core BC (X > 1+Y, purely evanescent): Ey = Ez = 0
        ab[ku + (n_if - 2) - (n_if - 4), n_if - 4] = 1.0
        ab[ku + (n_if - 1) - (n_if - 3), n_if - 3] = 1.0

        u_if = solve_banded((kl, ku), ab, rhs)
        R_mat = (W_inv @ u_if[:4, :])[2:, :]

        H = R_mat.conj().T @ R_mat
        trH = np.real(H[0, 0] + H[1, 1])
        disc = np.sqrt(np.real(H[0, 0] - H[1, 1])**2 + 4.0 * np.abs(H[0, 1])**2)
        T_max = float(1.0 - 0.5 * (trH - disc))

        _, _, Vh = svd(R_mat)
        p_opt = Vh[-1, :].conj()
        psi_opt, chi_opt = polarization_to_ellipse(p_opt)

        out = {
            'T_max': T_max,
            'p_opt': p_opt,
            'R_mat': R_mat,
            'psi_opt': psi_opt,
            'chi_opt': chi_opt,
            'fwd_basis': fwd_basis,
        }
        if p_in is not None:
            p_n = p_in / np.linalg.norm(p_in)
            out['T_pin'] = float(1.0 - np.linalg.norm(R_mat @ p_n)**2)
        return out

    def solve_with_fields(self, Ny, Nz, p_in=None):
        """
        Reconstruct full spatial wavefields (Ex, Ey, Ez, By, Bz), Poynting flux Sx,
        local UHR dissipation rate q_abs, and exact Clenshaw-Curtis energy balance.
        """
        res = self.solve(Ny, Nz, p_in=p_in)
        p_use = res['p_opt'] if p_in is None else (p_in / np.linalg.norm(p_in))

        n_dof = 4 * self.n_nodes
        kl = ku = 4 * self.N + 1
        ab = np.zeros((kl + ku + 1, n_dof), dtype=np.complex128)
        rhs = np.zeros(n_dof, dtype=np.complex128)

        _, W_inv, _ = vacuum_basis_and_inv(Ny, Nz)
        for r in range(2):
            for c in range(4):
                ab[ku + r - c, c] = W_inv[r, c]
        rhs[0], rhs[1] = p_use[0], p_use[1]

        M_all, _ = build_dielectric_and_M(
            self.X_cg, self.Y_cg, self.alpha_cg, Ny, Nz, self.nu
        )
        M_all = M_all.reshape(self.K, self.N, 4, 4)
        blocks = self.D_term - 1j * self.P[None, :, :, None, None] * M_all[:, :, None, :, :]
        blocks = blocks.transpose(0, 1, 3, 2, 4).reshape(self.K, 4 * self.N, 4 * (self.N + 1))

        for m in range(self.K):
            r0, c0 = 2 + 4 * m * self.N, 4 * m * self.N
            rr = np.arange(r0, r0 + 4 * self.N)[:, None]
            cc = np.arange(c0, c0 + 4 * (self.N + 1))[None, :]
            ab[ku + rr - cc, cc] += blocks[m]

        ab[ku + (n_dof - 2) - (n_dof - 4), n_dof - 4] = 1.0
        ab[ku + (n_dof - 1) - (n_dof - 3), n_dof - 3] = 1.0

        u = solve_banded((kl, ku), ab, rhs).reshape(self.n_nodes, 4)
        X_n, Y_n, a_n = self.profile_fn(self.xi_cgl)
        _, eps_n = build_dielectric_and_M(X_n, Y_n, a_n, Ny, Nz, self.nu)

        Ey, Ez, By, Bz = u[:, 0], u[:, 1], u[:, 2], u[:, 3]
        Ex = -(eps_n[:, 0, 1] * Ey + eps_n[:, 0, 2] * Ez - Nz * By + Ny * Bz) / eps_n[:, 0, 0]
        Sx = np.real(Ey.conj() * Bz - Ez.conj() * By)

        Evec = np.stack([Ex, Ey, Ez], axis=-1)
        eps_E = np.einsum('nij,nj->ni', eps_n, Evec)
        q_abs = np.imag(np.einsum('ni,ni->n', Evec.conj(), eps_E))

        w_cc = clenshaw_curtis_weights(self.N)
        A_uhr = 0.0
        for m in range(self.K):
            idx = slice(m * self.N, (m + 1) * self.N + 1)
            A_uhr += 0.5 * self.h[m] * np.dot(w_cc, q_abs[idx])

        res.update({
            'xi': self.xi_cgl, 'Ex': Ex, 'Ey': Ey, 'Ez': Ez, 'By': By, 'Bz': Bz,
            'Sx': Sx, 'q_abs': q_abs, 'A_uhr': float(A_uhr),
            'cons_err': float(abs(Sx[0] - Sx[-1] - A_uhr)),
        })
        return res


# ==============================================================================
# 5. Benchmark 2nd-Order Finite-Difference Solver (Uniform Grid)
# ==============================================================================
def solve_oxb_fd2(profile_fn, xi_min, xi_max, n_grid, Ny, Nz, nu_over_w=1e-5):
    """2nd-order midpoint finite-difference solver on a uniform grid."""
    xi = np.linspace(xi_min, xi_max, n_grid + 1)
    h = xi[1] - xi[0]
    xi_mid = 0.5 * (xi[:-1] + xi[1:])
    X_m, Y_m, a_m = profile_fn(xi_mid)
    M_m, _ = build_dielectric_and_M(X_m, Y_m, a_m, Ny, Nz, nu_over_w)

    n_dof = 4 * (n_grid + 1)
    kl = ku = 5
    ab = np.zeros((kl + ku + 1, n_dof), dtype=np.complex128)
    rhs = np.zeros((n_dof, 2), dtype=np.complex128)

    _, W_inv, _ = vacuum_basis_and_inv(Ny, Nz)
    for r in range(2):
        for c in range(4):
            ab[ku + r - c, c] = W_inv[r, c]
    rhs[0, 0] = rhs[1, 1] = 1.0

    I4 = np.eye(4, dtype=np.complex128)
    L_blk = -(1.0 / h) * I4[None, :, :] - 0.5j * M_m
    R_blk = +(1.0 / h) * I4[None, :, :] - 0.5j * M_m

    idx = np.arange(n_grid)
    for r in range(4):
        for c in range(4):
            rr = 2 + 4 * idx + r
            cc_l = 4 * idx + c
            cc_r = 4 * (idx + 1) + c
            ab[ku + rr - cc_l, cc_l] = L_blk[:, r, c]
            ab[ku + rr - cc_r, cc_r] = R_blk[:, r, c]

    ab[ku + (n_dof - 2) - (n_dof - 4), n_dof - 4] = 1.0
    ab[ku + (n_dof - 1) - (n_dof - 3), n_dof - 3] = 1.0

    u_sol = solve_banded((kl, ku), ab, rhs)
    R_mat = (W_inv @ u_sol[:4, :])[2:, :]
    H = R_mat.conj().T @ R_mat
    trH = np.real(H[0, 0] + H[1, 1])
    disc = np.sqrt(np.real(H[0, 0] - H[1, 1])**2 + 4.0 * np.abs(H[0, 1])**2)
    return float(1.0 - 0.5 * (trH - disc))


# ==============================================================================
# 6. Analytical Mjolhus Formula, High-Beta ST Profiles & Exact 3D Gaussian Beam
# ==============================================================================
def mjolhus_T(Ny, Nz, k0Ln, Y, alpha=0.0):
    """Rotated Mjolhus (1984) analytical O-X mode conversion efficiency."""
    N_par = Ny * np.sin(alpha) + Nz * np.cos(alpha)
    N_perp_t = Ny * np.cos(alpha) - Nz * np.sin(alpha)
    N_par_opt = np.sqrt(Y / (1.0 + Y))
    arg = -np.pi * k0Ln * np.sqrt(Y / 2.0) * (
        2.0 * (1.0 + Y) * (N_par_opt - N_par)**2 + N_perp_t**2
    )
    return np.exp(arg)


def make_linear_profile(k0Ln=25.0, Y0=0.65, xi_edge=2.0, alpha_0=0.0, shear=0.0):
    """Ideal linear density profile with exact oblique R-cutoff formula."""
    xi_ocut = xi_edge + k0Ln
    Npar_opt = np.sqrt(Y0 / (1.0 + Y0))
    # Exact oblique fast-X R-cutoff: R = Npar^2 => X_R = (1 - Y)*(1 - Npar^2)
    X_rcut_oblique = (1.0 - Y0) * (1.0 - Npar_opt**2)

    def profile(xi):
        xi = np.asarray(xi, dtype=np.float64)
        X = np.maximum(0.0, (xi - xi_edge) / k0Ln)
        Y = np.full_like(xi, Y0)
        alpha = alpha_0 + shear * (xi - xi_ocut)
        return X, Y, alpha

    info = {
        'xi_edge': xi_edge,
        'xi_ocut_ref': xi_ocut,
        'xi_uhr_ref': xi_edge + k0Ln * (1.0 - Y0**2),
        'xi_rcut_oblique': xi_edge + k0Ln * X_rcut_oblique,
        'k0Ln_loc': k0Ln,
        'xi_max_rec': xi_edge + (1.0 + Y0 + 0.8) * k0Ln,
    }
    return profile, info


def make_st_tanh_profile(X_core=4.5, w_ped=5.0, xi_ped=None, Y_edge=0.65,
                         well_depth=0.0, well_width=8.0, alpha_0=0.0,
                         shear=0.0, L_shear=10.0,
                         pert_amp=0.0, pert_xi=None, pert_w=1.5):
    """
    Smooth high-beta spherical tokamak H-mode edge profile (v2):
      - Nonlinear tanh pedestal vanishing cleanly at xi = 0
      - High-beta diamagnetic magnetic well in Y(xi)
      - Physically realistic BOUNDED tanh magnetic shear profile:
            alpha(xi) = alpha_0 + shear * L_shear * tanh((xi - xi_ocut_ref) / L_shear)
        (set L_shear=None or np.inf to recover unbounded linear shear for comparison)
      - Optional localized 1D edge density filament / cavity
    """
    if xi_ped is None:
        xi_ped = max(12.0, 4.5 * w_ped)

    raw0 = 0.5 * (1.0 + np.tanh((0.0 - xi_ped) / w_ped))
    raw_target = raw0 + (1.0 - raw0) / X_core
    xi_ocut_ref = xi_ped + w_ped * np.arctanh(2.0 * raw_target - 1.0)

    def profile(xi):
        xi = np.asarray(xi, dtype=np.float64)
        raw = 0.5 * (1.0 + np.tanh((xi - xi_ped) / w_ped))
        X = X_core * np.maximum(0.0, (raw - raw0) / (1.0 - raw0))
        if pert_amp != 0.0 and pert_xi is not None:
            X = np.maximum(0.0, X + pert_amp * np.exp(-((xi - pert_xi) / pert_w)**2))
        Y = Y_edge * (1.0 - well_depth * np.exp(-((xi - (xi_ped + 2.0)) / well_width)**2))
        if L_shear is None or np.isinf(L_shear):
            alpha = alpha_0 + shear * (xi - xi_ocut_ref)
        else:
            alpha = alpha_0 + shear * L_shear * np.tanh((xi - xi_ocut_ref) / L_shear)
        return X, Y, alpha

    eps = 1e-4
    dX = (profile(xi_ocut_ref + eps)[0] - profile(xi_ocut_ref - eps)[0]) / (2 * eps)
    info = {
        'xi_ped': xi_ped,
        'xi_ocut_ref': xi_ocut_ref,
        'k0Ln_loc': 1.0 / abs(dX),
        'xi_max_rec': xi_ped + max(3.5 * w_ped, 16.0),
    }
    return profile, info


def gaussian_beam_efficiency(Ny_grid, Nz_grid, T_map, Ny0, Nz0, w0_over_lambda, r2_max=0.96):
    """
    Exact 3D unit-vector Gaussian beam angular-spectrum synthesis with unified
    propagating-mode domain mask (Ny^2 + Nz^2 < r2_max):
        Delta N_b^2 = |N - N_0|^2 = (Nx - Nx0)^2 + (Ny - Ny0)^2 + (Nz - Nz0)^2
    """
    if Ny0**2 + Nz0**2 >= r2_max:
        return 0.0
    k0w0 = 2.0 * np.pi * w0_over_lambda
    NY, NZ = np.meshgrid(Ny_grid, Nz_grid, indexing='ij')
    mask = (NY**2 + NZ**2) < r2_max
    Nx = np.where(mask, np.sqrt(np.maximum(0.0, 1.0 - NY**2 - NZ**2)), 0.0)
    Nx0 = np.sqrt(1.0 - Ny0**2 - Nz0**2)
    dN_sq = (Nx - Nx0)**2 + (NY - Ny0)**2 + (NZ - Nz0)**2
    W = np.where(mask, np.exp(-0.5 * (k0w0**2) * dN_sq), 0.0)
    norm = np.sum(W)
    return float(np.sum(W * T_map) / norm) if norm > 0 else 0.0