import os
import time
import pickle
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import brentq
from concurrent.futures import ProcessPoolExecutor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ==============================================================================
# 0. 运行与画图控制配置
# ==============================================================================
MODE = "HIGH_RES"            # 可选: "FAST_TEST", "HIGH_RES" (论文推荐 48x144), "ULTRA_RES" (64x192)
FORCE_RERUN = False          # 首次运行自动计算并保存缓存；设为 False 时若缓存存在则 2 秒直接重绘全部图片！
USE_MULTIPROCESSING = True   # 多核并行加速
MAX_WORKERS = min(8, os.cpu_count() or 1)
EXPORT_PDF = True            # 同时输出 300 DPI PNG 与矢量 PDF（LaTeX 投稿推荐 PDF）
CACHE_FILE = f"frc_v3_cache_{MODE.lower()}.pkl"
REPORT_FILE = "frc_simulation_report_v3.txt"

PRESETS = {
    "FAST_TEST": {
        "conv_grids": [(16, 48), (20, 60), (24, 72)],
        "main_grid":  (24, 72),
        "floor_grid": (20, 60),
        "scan_grid":  (18, 54),
        "MA_vals":    [0.40, 0.70, 1.00, 1.30],
        "eta_vals":   [0.0005, 0.002, 0.006, 0.015],
        "t_end_main": 3.2,
        "t_end_scan": 2.2,
    },
    "HIGH_RES": {
        "conv_grids": [(24, 72), (36, 108), (48, 144)],
        "main_grid":  (48, 144),
        "floor_grid": (36, 108),
        "scan_grid":  (28, 84),
        "MA_vals":    [0.40, 0.65, 0.90, 1.15, 1.40],
        "eta_vals":   [0.0005, 0.002, 0.006, 0.015],
        "t_end_main": 3.2,
        "t_end_scan": 2.2,
    },
    "ULTRA_RES": {
        "conv_grids": [(32, 96), (48, 144), (64, 192)],
        "main_grid":  (64, 192),
        "floor_grid": (48, 144),
        "scan_grid":  (32, 96),
        "MA_vals":    [0.40, 0.65, 0.90, 1.15, 1.40],
        "eta_vals":   [0.0005, 0.002, 0.006, 0.015],
        "t_end_main": 3.2,
        "t_end_scan": 2.2,
    },
}
CFG = PRESETS[MODE]

# ==============================================================================
# 1. 物理常数与归一化
# ==============================================================================
MU0  = 4.0 * np.pi * 1e-7
EPS0 = 8.854187817e-12
ME   = 9.1093837e-31
MP   = 1.6726219e-27
EV   = 1.6021766e-19
MI   = 2.5 * MP               # D-T 平均离子质量

R_W_SI  = 0.5                 # 腔室半径 [m]
B0_SI   = 2.5                 # 初始外部引导磁场 [T]
N0_SI   = 5.0e21              # 初始芯部峰值密度 [m^-3]
RHO0_SI = N0_SI * MI
VA0_SI  = B0_SI / np.sqrt(MU0 * RHO0_SI)       # ~487.73 km/s
T0_SI   = R_W_SI / VA0_SI                      # ~1.0252 us
P0_SI   = B0_SI**2 / MU0                       # ~4.9736 MPa
E_UNIT_MJ       = P0_SI * (R_W_SI**3) / 1e6    # ~0.6217 MJ
TEMP_UNIT_KEV   = (P0_SI / N0_SI) / (1e3 * EV) # ~6.209 keV
FLUX_UNIT_MWB   = (2.0 * np.pi * B0_SI * R_W_SI**2) * 1e3
POWER_DENS_UNIT = P0_SI / T0_SI                # [W/m^3]
ETA_UNIT_SI     = MU0 * R_W_SI * VA0_SI        # ~0.30645 Ohm*m
BETA_GS_PROF    = 38.0


# ==============================================================================
# 2. Bosch-Hale 聚变反应率、Spitzer 弛豫与经典电阻率
# ==============================================================================
def sv_DT(T_kev):
    T = np.clip(T_kev, 0.2, 100.0)
    theta = T / (1.0 - (T * (1.51361e-2 + T * (4.60643e-3 + T * (-1.06750e-4))) /
                       (1.0 + T * (7.51886e-2 + T * (1.35000e-2 + T * (1.36600e-5))))))
    xi = (34.3827**2 / (4.0 * theta))**(1.0 / 3.0)
    return 1.17302e-9 * theta * np.sqrt(xi / (1124656.0 * T**3)) * np.exp(-3.0 * xi) * 1e-6


def sv_DHe3(T_kev):
    T = np.clip(T_kev, 0.5, 190.0)
    theta = T / (1.0 - (T * (6.41918e-3 + T * (-1.91080e-5)) /
                       (1.0 + T * (-2.02896e-3 + T * (1.35776e-4)))))
    xi = (68.7508**2 / (4.0 * theta))**(1.0 / 3.0)
    return 5.51036e-10 * theta * np.sqrt(xi / (1124572.0 * T**3)) * np.exp(-3.0 * xi) * 1e-6


def tau_ie_dimless(rho, Te_kev, lnL=15.0):
    n_si = np.maximum(rho * N0_SI, 1e18)
    kTe = np.maximum(Te_kev, 0.05) * 1e3 * EV
    tau_si = (3.0 * np.sqrt(2.0) * np.pi**1.5 * EPS0**2 * MI * kTe**1.5) / (np.sqrt(ME) * n_si * EV**4 * lnL)
    return tau_si / T0_SI


def eta_spitzer_perp_si(Te_kev, Z_eff=1.0, lnL=15.0):
    return 1.03e-4 * Z_eff * lnL / ((np.maximum(Te_kev, 0.05) * 1e3)**1.5)


# ==============================================================================
# 3. 二维 Grad-Shafranov 平衡求解器
# ==============================================================================
def solve_twin_frc_gs(Nr=48, Nz=144, Rw=1.0, Lz=5.0, psi_min_target=-0.055, beta_prof=BETA_GS_PROF):
    Nz_half = Nz // 2
    Lz_half = Lz / 2.0
    dr, dz = Rw / Nr, Lz_half / Nz_half
    r_node = np.linspace(0.0, Rw, Nr + 1)
    z_node = np.linspace(0.0, Lz_half, Nz_half + 1)
    R, Z = np.meshgrid(r_node, z_node, indexing='ij')
    N_tot = (Nr + 1) * (Nz_half + 1)

    def idx(i, j):
        return i * (Nz_half + 1) + j

    rows, cols, vals = [], [], []
    b_bc = np.zeros(N_tot)
    for i in range(Nr + 1):
        for j in range(Nz_half + 1):
            k = idx(i, j)
            if i == 0:
                rows.append(k); cols.append(k); vals.append(1.0); b_bc[k] = 0.0
            elif i == Nr:
                rows.append(k); cols.append(k); vals.append(1.0); b_bc[k] = 0.5
            elif j == 0:
                rows.extend([k, k]); cols.extend([k, idx(i, 1)]); vals.extend([1.0, -1.0])
            elif j == Nz_half:
                rows.extend([k, k]); cols.extend([k, idx(i, Nz_half - 1)]); vals.extend([1.0, -1.0])
            else:
                ri = r_node[i]
                cp = 1.0 / dr**2 - 1.0 / (2.0 * ri * dr)
                cm = 1.0 / dr**2 + 1.0 / (2.0 * ri * dr)
                cz = 1.0 / dz**2
                cd = -2.0 / dr**2 - 2.0 / dz**2
                rows.extend([k, k, k, k, k])
                cols.extend([k, idx(i + 1, j), idx(i - 1, j), idx(i, j + 1), idx(i, j - 1)])
                vals.extend([cd, cp, cm, cz, cz])

    lu = spla.splu(sp.csc_matrix((vals, (rows, cols)), shape=(N_tot, N_tot)))
    psi_vac = lu.solve(b_bc).reshape(Nr + 1, Nz_half + 1)
    psi = psi_vac - 0.55 * (R**2) * (1.0 - R**2) * np.exp(-((Z - 0.5 * Lz_half) / 0.7)**2)

    for _ in range(200):
        psi_neg = np.maximum(-psi, 0.0)
        ex = np.exp(-beta_prof * psi_neg)
        S0 = np.zeros_like(psi)
        S0[1:-1, 1:-1] = np.where(
            psi[1:-1, 1:-1] < 0.0,
            (R[1:-1, 1:-1]**2) * 2.0 * beta_prof * (1.0 - ex[1:-1, 1:-1]) * ex[1:-1, 1:-1], 0.0
        )
        psi_p = lu.solve(S0.ravel()).reshape(Nr + 1, Nz_half + 1)
        lo, hi = 0.0, 2.0 / max(abs(np.min(psi_p)), 1e-12)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if np.min(psi_vac + mid * psi_p) > psi_min_target:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        psi_new = psi_vac + lam * psi_p
        diff = np.max(np.abs(psi_new - psi))
        psi = 0.5 * psi + 0.5 * psi_new
        if diff < 1e-8:
            break

    ex = np.exp(-beta_prof * np.maximum(-psi, 0.0))
    p_half = np.where(psi < 0.0, lam * (1.0 - ex)**2, 0.0)
    psi_full = np.concatenate([psi[:, :0:-1], psi], axis=1)
    p_full = np.concatenate([p_half[:, :0:-1], p_half], axis=1)
    psi_full[0, :] = 0.0
    return psi_full, p_full


# ==============================================================================
# 4. 2.5D 双温扩展 MHD 求解器（分区积分 + 精确 RK2 地板审计）
# ==============================================================================
class ReactorFRCSolverV2:
    def __init__(self, Nr=48, Nz=144, Rw=1.0, Lz=5.0, gamma=5.0 / 3.0,
                 eta0=2e-4, eta_anom=6e-3, j_crit=3.0, v_merge=0.90,
                 rho_bg=0.10, p_bg=0.04, rho_floor_fac=0.25, p_floor_fac=0.15,
                 comp_ratio=1.0, t_comp_start=1.6, t_comp_end=3.0,
                 gs_cache=None):
        self.Nr, self.Nz = Nr, Nz
        self.Rw, self.Lz = Rw, Lz
        self.dr, self.dz = Rw / Nr, Lz / Nz
        self.gamma = gamma
        self.eta0, self.eta_anom, self.j_crit = eta0, eta_anom, j_crit
        self.rho_bg, self.p_bg = rho_bg, p_bg
        self.rho_min = rho_floor_fac * rho_bg
        self.p_min   = p_floor_fac * p_bg
        self.comp_ratio = comp_ratio
        self.t_comp_start = t_comp_start
        self.t_comp_end = t_comp_end

        self.r_f = np.linspace(0.0, Rw, Nr + 1)
        self.r_c = (np.arange(Nr) + 0.5) * self.dr
        self.z_c = -0.5 * Lz + (np.arange(Nz) + 0.5) * self.dz
        self.R_c, self.Z_c = np.meshgrid(self.r_c, self.z_c, indexing='ij')
        self.R_f = self.r_f[:, None]
        self.R_cc = self.r_c[:, None]
        self.dV = 2.0 * np.pi * self.R_c * self.dr * self.dz

        psi_init, p_node = gs_cache if gs_cache is not None else solve_twin_frc_gs(Nr=Nr, Nz=Nz, Rw=Rw, Lz=Lz)
        self.psi = psi_init.copy()
        self.Br, self.Bz = self.psi_to_B_faces(self.psi)

        p_frc = 0.25 * (p_node[:-1, :-1] + p_node[1:, :-1] + p_node[:-1, 1:] + p_node[1:, 1:])
        p_tot = p_bg + p_frc
        pe = 0.5 * p_tot
        p_max = np.max(p_frc)
        rho = rho_bg + (1.0 - rho_bg) * (p_frc / p_max)
        self.Te0_ref = 0.5 * p_max

        frc_mask = np.tanh(3.0 * p_frc / (0.2 * p_max))
        vz = -v_merge * np.tanh(self.Z_c / 0.30) * frc_mask
        vr = np.zeros((Nr, Nz))
        vt = np.zeros((Nr, Nz))
        Bt = np.zeros((Nr, Nz))

        Br_c = 0.5 * (self.Br[:-1, :] + self.Br[1:, :])
        Bz_c = 0.5 * (self.Bz[:, :-1] + self.Bz[:, 1:])
        E = 0.5 * rho * (vr**2 + vz**2 + vt**2) + p_tot / (gamma - 1.0) + 0.5 * (Br_c**2 + Bz_c**2 + Bt**2)
        Qe = pe * (rho**(1.0 - gamma))

        self.U = np.stack([rho, rho * vr, rho * vz, self.R_cc * rho * vt, E, Qe, Bt], axis=0)
        self.t = 0.0
        self.M0 = np.sum(rho * self.dV)
        self.E0 = np.sum(E * self.dV)
        self.E_coil_in = 0.0
        self.E_rad_out = 0.0

        self.E_fus_DT_core_MJ  = 0.0
        self.E_fus_DT_open_MJ  = 0.0
        self.E_fus_DT_inner_MJ = 0.0

        self.M_floor_core = 0.0; self.M_floor_open = 0.0
        self.E_floor_core = 0.0; self.E_floor_open = 0.0
        self.t_first_floor_us = None
        self.floor_r_min = 1e9; self.floor_r_max = -1e9
        self.floor_z_min = 1e9; self.floor_z_max = -1e9

        self._W = np.empty((9, Nr + 4, Nz + 4))
        self._s_r0 = np.array([1, -1,  1, -1, 1, 1, -1, 1, -1])[:, None]
        self._s_rw = np.array([1, -1,  1, -1, 1, 1, -1, 1, -1])[:, None]
        self._s_z  = np.array([1,  1, -1,  1, 1, 1, -1, 1,  1])[:, None]

    def wall_E_theta(self, t):
        if self.comp_ratio <= 1.0 or t <= self.t_comp_start or t >= self.t_comp_end:
            return 0.0
        tau = (t - self.t_comp_start) / (self.t_comp_end - self.t_comp_start)
        dB_dt = (self.comp_ratio - 1.0) * (0.5 * np.pi) * np.sin(np.pi * tau) / (self.t_comp_end - self.t_comp_start)
        return -0.5 * self.Rw * dB_dt

    def psi_to_B_faces(self, psi):
        Br = np.zeros((self.Nr + 1, self.Nz))
        Br[1:, :] = -(psi[1:, 1:] - psi[1:, :-1]) / (self.r_f[1:, None] * self.dz)
        Bz = (psi[1:, :] - psi[:-1, :]) / (self.R_cc * self.dr)
        return Br, Bz

    def get_primitives(self, U, Br, Bz):
        rho = U[0]
        vr, vz, vt = U[1] / rho, U[2] / rho, U[3] / (self.R_cc * rho)
        Bt = U[6]
        Br_c = 0.5 * (Br[:-1, :] + Br[1:, :])
        Bz_c = 0.5 * (Bz[:, :-1] + Bz[:, 1:])
        B2 = Br_c**2 + Bz_c**2 + Bt**2
        p_tot = np.maximum((self.gamma - 1.0) * (U[4] - 0.5 * rho * (vr**2 + vz**2 + vt**2) - 0.5 * B2), self.p_min)
        pe = np.clip(U[5] * (rho**(self.gamma - 1.0)), 0.05 * p_tot, 0.95 * p_tot)
        return rho, vr, vz, vt, p_tot, p_tot - pe, pe, Br_c, Bz_c, Bt

    def enforce_floors(self, U, psi, weight=1.0):
        Br, Bz = self.psi_to_B_faces(psi)
        Br_c = 0.5 * (Br[:-1, :] + Br[1:, :])
        Bz_c = 0.5 * (Bz[:, :-1] + Bz[:, 1:])
        psi_c = 0.25 * (psi[:-1, :-1] + psi[1:, :-1] + psi[:-1, 1:] + psi[1:, 1:])
        core = psi_c < 0.0

        dM = np.maximum(self.rho_min - U[0], 0.0)
        U[0] = U[0] + dM
        rho = U[0]
        kin = 0.5 * (U[1]**2 + U[2]**2 + (U[3] / self.R_cc)**2) / rho
        mag = 0.5 * (Br_c**2 + Bz_c**2 + U[6]**2)
        e_min = self.p_min / (self.gamma - 1.0)
        dE = np.maximum((kin + mag + e_min) - U[4], 0.0)
        U[4] = U[4] + dE

        if weight > 0.0 and (np.any(dM > 0.0) or np.any(dE > 0.0)):
            self.M_floor_core += weight * np.sum(dM[core] * self.dV[core])
            self.M_floor_open += weight * np.sum(dM[~core] * self.dV[~core])
            self.E_floor_core += weight * np.sum(dE[core] * self.dV[core])
            self.E_floor_open += weight * np.sum(dE[~core] * self.dV[~core])
            hit = (dM > 0.0) | (dE > 0.0)
            if self.t_first_floor_us is None:
                self.t_first_floor_us = self.t * T0_SI * 1e6
            self.floor_r_min = min(self.floor_r_min, float(np.min(self.R_c[hit]) * R_W_SI))
            self.floor_r_max = max(self.floor_r_max, float(np.max(self.R_c[hit]) * R_W_SI))
            self.floor_z_min = min(self.floor_z_min, float(np.min(self.Z_c[hit]) * R_W_SI))
            self.floor_z_max = max(self.floor_z_max, float(np.max(self.Z_c[hit]) * R_W_SI))

        p_tot = (self.gamma - 1.0) * (U[4] - kin - mag)
        pe = np.clip(U[5] * (rho**(self.gamma - 1.0)), 0.05 * p_tot, 0.95 * p_tot)
        U[5] = pe * (rho**(1.0 - self.gamma))
        return U

    def compute_rhs(self, U, psi, t_stage):
        Br, Bz = self.psi_to_B_faces(psi)
        rho, vr, vz, vt, p_tot, pi, pe, Br_c, Bz_c, Bt = self.get_primitives(U, Br, Bz)
        g = self.gamma

        W = self._W
        W[0, 2:-2, 2:-2] = rho;  W[1, 2:-2, 2:-2] = vr;    W[2, 2:-2, 2:-2] = vz
        W[3, 2:-2, 2:-2] = vt;   W[4, 2:-2, 2:-2] = p_tot; W[5, 2:-2, 2:-2] = U[5]
        W[6, 2:-2, 2:-2] = Br_c; W[7, 2:-2, 2:-2] = Bz_c;  W[8, 2:-2, 2:-2] = Bt

        W[:, 1, 2:-2]  = self._s_r0 * W[:, 2, 2:-2];  W[:, 0, 2:-2]  = self._s_r0 * W[:, 3, 2:-2]
        W[:, -2, 2:-2] = self._s_rw * W[:, -3, 2:-2]; W[:, -1, 2:-2] = self._s_rw * W[:, -4, 2:-2]
        W[:, :, 1]     = self._s_z  * W[:, :, 2];     W[:, :, 0]     = self._s_z  * W[:, :, 3]
        W[:, :, -2]    = self._s_z  * W[:, :, -3];    W[:, :, -1]    = self._s_z  * W[:, :, -4]

        # 径向 MUSCL + HLL
        Wr = W[:, :, 2:-2]
        dql, dqr = Wr[:, 1:-1, :] - Wr[:, :-2, :], Wr[:, 2:, :] - Wr[:, 1:-1, :]
        sl = np.where(dql * dqr > 0.0, np.sign(dql) * np.minimum(np.abs(dql), np.abs(dqr)), 0.0)
        WL, WR = Wr[:, 1:-2, :] + 0.5 * sl[:, :-1, :], Wr[:, 2:-1, :] - 0.5 * sl[:, 1:, :]

        rhoL, vrL, vzL, vtL, pL, QeL, _, BzL, BtL = WL
        rhoR, vrR, vzR, vtR, pR, QeR, _, BzR, BtR = WR
        B2L, B2R = Br**2 + BzL**2 + BtL**2, Br**2 + BzR**2 + BtR**2
        ptL, ptR = pL + 0.5 * B2L, pR + 0.5 * B2R
        cfL = np.sqrt(np.maximum((g * pL + B2L) / rhoL, 1e-8))
        cfR = np.sqrt(np.maximum((g * pR + B2R) / rhoR, 1e-8))
        SL, SR = np.minimum(vrL - cfL, vrR - cfR), np.maximum(vrL + cfL, vrR + cfR)
        EL = 0.5 * rhoL * (vrL**2 + vzL**2 + vtL**2) + pL / (g - 1.0) + 0.5 * B2L
        ER = 0.5 * rhoR * (vrR**2 + vzR**2 + vtR**2) + pR / (g - 1.0) + 0.5 * B2R
        vBL, vBR = vrL * Br + vzL * BzL + vtL * BtL, vrR * Br + vzR * BzR + vtR * BtR
        UL = np.array([rhoL, rhoL*vrL, rhoL*vzL, rhoL*vtL, EL, QeL, BtL, BzL])
        UR = np.array([rhoR, rhoR*vrR, rhoR*vzR, rhoR*vtR, ER, QeR, BtR, BzR])
        FL = np.array([rhoL*vrL, rhoL*vrL**2+ptL-Br**2, rhoL*vzL*vrL-BzL*Br, rhoL*vtL*vrL-BtL*Br,
                       (EL+ptL)*vrL-Br*vBL, QeL*vrL, vrL*BtL-vtL*Br, vrL*BzL-vzL*Br])
        FR = np.array([rhoR*vrR, rhoR*vrR**2+ptR-Br**2, rhoR*vzR*vrR-BzR*Br, rhoR*vtR*vrR-BtR*Br,
                       (ER+ptR)*vrR-Br*vBR, QeR*vrR, vrR*BtR-vtR*Br, vrR*BzR-vzR*Br])
        Fr = np.where(SL >= 0.0, FL, np.where(SR <= 0.0, FR, (SR*FL - SL*FR + SL*SR*(UR - UL)) / np.maximum(SR - SL, 1e-12)))

        E_wall = self.wall_E_theta(t_stage)
        Fr[[0, 2, 3, 4, 5, 7], 0, :] = 0.0
        Fr[[0, 2, 3, 5], -1, :] = 0.0
        Fr[7, -1, :] = E_wall
        Fr[4, -1, :] = E_wall * Bz_c[-1, :]

        # 轴向 MUSCL + HLL
        Wz = W[:, 2:-2, :]
        dql, dqr = Wz[:, :, 1:-1] - Wz[:, :, :-2], Wz[:, :, 2:] - Wz[:, :, 1:-1]
        sl = np.where(dql * dqr > 0.0, np.sign(dql) * np.minimum(np.abs(dql), np.abs(dqr)), 0.0)
        WL, WR = Wz[:, :, 1:-2] + 0.5 * sl[:, :, :-1], Wz[:, :, 2:-1] - 0.5 * sl[:, :, 1:]

        rhoL, vrL, vzL, vtL, pL, QeL, BrL, _, BtL = WL
        rhoR, vrR, vzR, vtR, pR, QeR, BrR, _, BtR = WR
        B2L, B2R = BrL**2 + Bz**2 + BtL**2, BrR**2 + Bz**2 + BtR**2
        ptL, ptR = pL + 0.5 * B2L, pR + 0.5 * B2R
        cfL = np.sqrt(np.maximum((g * pL + B2L) / rhoL, 1e-8))
        cfR = np.sqrt(np.maximum((g * pR + B2R) / rhoR, 1e-8))
        SL, SR = np.minimum(vzL - cfL, vzR - cfR), np.maximum(vzL + cfL, vzR + cfR)
        EL = 0.5 * rhoL * (vrL**2 + vzL**2 + vtL**2) + pL / (g - 1.0) + 0.5 * B2L
        ER = 0.5 * rhoR * (vrR**2 + vzR**2 + vtR**2) + pR / (g - 1.0) + 0.5 * B2R
        vBL, vBR = vrL * BrL + vzL * Bz + vtL * BtL, vrR * BrR + vzR * Bz + vtR * BtR
        UL = np.array([rhoL, rhoL*vrL, rhoL*vzL, rhoL*vtL, EL, QeL, BtL, BrL])
        UR = np.array([rhoR, rhoR*vrR, rhoR*vzR, rhoR*vtR, ER, QeR, BtR, BrR])
        FL = np.array([rhoL*vzL, rhoL*vrL*vzL-BrL*Bz, rhoL*vzL**2+ptL-Bz**2, rhoL*vtL*vzL-BtL*Bz,
                       (EL+ptL)*vzL-Bz*vBL, QeL*vzL, vzL*BtL-vtL*Bz, vzL*BrL-vrL*Bz])
        FR = np.array([rhoR*vzR, rhoR*vrR*vzR-BrR*Bz, rhoR*vzR**2+ptR-Bz**2, rhoR*vtR*vzR-BtR*Bz,
                       (ER+ptR)*vzR-Bz*vBR, QeR*vzR, vzR*BtR-vtR*Bz, vzR*BrR-vrR*Bz])
        Fz = np.where(SL >= 0.0, FL, np.where(SR <= 0.0, FR, (SR*FL - SL*FR + SL*SR*(UR - UL)) / np.maximum(SR - SL, 1e-12)))
        Fz[[0, 1, 3, 4, 5, 7], :, 0] = 0.0
        Fz[[0, 1, 3, 4, 5, 7], :, -1] = 0.0

        J_th = np.zeros((self.Nr + 1, self.Nz + 1))
        J_th[1:-1, 1:-1] = (Br[1:-1, 1:] - Br[1:-1, :-1]) / self.dz - (Bz[1:, 1:-1] - Bz[:-1, 1:-1]) / self.dr
        rho_c = np.full((self.Nr + 1, self.Nz + 1), self.rho_bg)
        rho_c[1:-1, 1:-1] = np.maximum(0.25 * (rho[:-1, :-1] + rho[1:, :-1] + rho[:-1, 1:] + rho[1:, 1:]), self.rho_bg)
        Te_dl = pe / rho
        Te_c = np.full((self.Nr + 1, self.Nz + 1), self.Te0_ref)
        Te_c[1:-1, 1:-1] = np.maximum(0.25 * (Te_dl[:-1, :-1] + Te_dl[1:, :-1] + Te_dl[:-1, 1:] + Te_dl[1:, 1:]), 0.1 * self.Te0_ref)
        eta_sp = self.eta0 * np.clip((self.Te0_ref / Te_c)**1.5, 0.05, 5.0)
        vd = np.abs(J_th) / rho_c
        v_th = np.sqrt(Te_c / self.Te0_ref)
        eta = eta_sp + self.eta_anom * np.maximum(0.0, (vd - self.j_crit * v_th) / (vd + self.j_crit * v_th))

        E_th = np.zeros((self.Nr + 1, self.Nz + 1))
        E_th[1:-1, 1:-1] = (
            0.25 * (Fr[7, 1:-1, :-1] + Fr[7, 1:-1, 1:] - Fz[7, :-1, 1:-1] - Fz[7, 1:, 1:-1])
            + eta[1:-1, 1:-1] * J_th[1:-1, 1:-1]
        )
        E_th[-1, :] = E_wall
        E_th[1:-1, 0]  = (self.r_f[1:-1] / self.Rw) * E_wall
        E_th[1:-1, -1] = (self.r_f[1:-1] / self.Rw) * E_wall
        dpsi_dt = -self.R_f * E_th

        etaJ = eta * J_th
        Fr[4, 1:-1, :] += 0.5 * (etaJ[1:-1, :-1] + etaJ[1:-1, 1:]) * 0.5 * (Bz_c[:-1, :] + Bz_c[1:, :])
        Fz[4, :, 1:-1] -= 0.5 * (etaJ[:-1, 1:-1] + etaJ[1:, 1:-1]) * 0.5 * (Br_c[:, :-1] + Br_c[:, 1:])

        dU_dt = np.zeros_like(U)
        for k in (0, 1, 2, 4, 5):
            dU_dt[k] = -((self.R_f[1:] * Fr[k, 1:, :] - self.R_f[:-1] * Fr[k, :-1, :]) / (self.R_cc * self.dr)
                       + (Fz[k, :, 1:] - Fz[k, :, :-1]) / self.dz)
        dU_dt[3] = -((self.R_f[1:]**2 * Fr[3, 1:, :] - self.R_f[:-1]**2 * Fr[3, :-1, :]) / (self.R_cc * self.dr)
                   + self.R_cc * (Fz[3, :, 1:] - Fz[3, :, :-1]) / self.dz)
        dU_dt[6] = -((Fr[6, 1:, :] - Fr[6, :-1, :]) / self.dr + (Fz[6, :, 1:] - Fz[6, :, :-1]) / self.dz)

        p_star = p_tot + 0.5 * (Br_c**2 + Bz_c**2 + Bt**2)
        dU_dt[1] += (p_star + rho * vt**2 - Bt**2) / self.R_cc

        etaJ2 = eta * J_th**2
        etaJ2_c = 0.25 * (etaJ2[:-1, :-1] + etaJ2[1:, :-1] + etaJ2[:-1, 1:] + etaJ2[1:, 1:])
        dU_dt[5] += (g - 1.0) * (rho**(1.0 - g)) * etaJ2_c

        Te_kev = np.maximum(Te_dl * TEMP_UNIT_KEV, 0.01)
        P_brem_dl = (5.35e-37 * ((rho * N0_SI)**2) * np.sqrt(Te_kev)) / POWER_DENS_UNIT
        dU_dt[4] -= P_brem_dl
        dU_dt[5] -= (g - 1.0) * (rho**(1.0 - g)) * P_brem_dl

        P_coil_in = -np.sum(2.0 * np.pi * self.Rw * self.dz * Fr[4, -1, :])
        P_rad_tot = np.sum(P_brem_dl * self.dV)
        return dU_dt, dpsi_dt, P_coil_in, P_rad_tot

    def apply_equilibration(self, dt):
        rho, _, _, _, p_tot, _, pe, _, _, _ = self.get_primitives(self.U, self.Br, self.Bz)
        tau_ie = tau_ie_dimless(rho, (pe / rho) * TEMP_UNIT_KEV)
        p_eq = 0.5 * p_tot
        pe_new = p_eq + (pe - p_eq) * np.exp(-2.0 * dt / np.maximum(tau_ie, 1e-6))
        self.U[5] = pe_new * (rho**(1.0 - self.gamma))

    def compute_dt(self, cfl=0.42):
        rho, vr, vz, _, p_tot, _, _, Br_c, Bz_c, Bt = self.get_primitives(self.U, self.Br, self.Bz)
        cf = np.sqrt(np.maximum((self.gamma * p_tot + Br_c**2 + Bz_c**2 + Bt**2) / rho, 1e-8))
        dt_hyp = cfl / (np.max(np.abs(vr) + cf) / self.dr + np.max(np.abs(vz) + cf) / self.dz)
        dt_res = 0.20 * min(self.dr**2, self.dz**2) / max(self.eta0 + self.eta_anom, 1e-12)
        return min(dt_hyp, dt_res)

    def step_rk2(self, dt):
        dU1, dpsi1, Pc1, Pr1 = self.compute_rhs(self.U, self.psi, self.t)
        psi1 = self.psi + dt * dpsi1
        U1 = self.enforce_floors(self.U + dt * dU1, psi1, weight=0.5)
        dU2, dpsi2, Pc2, Pr2 = self.compute_rhs(U1, psi1, self.t + dt)
        self.psi = 0.5 * (self.psi + psi1 + dt * dpsi2)
        self.U = self.enforce_floors(0.5 * (self.U + U1 + dt * dU2), self.psi, weight=1.0)
        self.Br, self.Bz = self.psi_to_B_faces(self.psi)
        self.apply_equilibration(dt)
        self.E_coil_in += 0.5 * (Pc1 + Pc2) * dt
        self.E_rad_out += 0.5 * (Pr1 + Pr2) * dt
        self.t += dt

        rho, _, _, _, _, pi, _, _, _, _ = self.get_primitives(self.U, self.Br, self.Bz)
        psi_c = 0.25 * (self.psi[:-1, :-1] + self.psi[1:, :-1] + self.psi[:-1, 1:] + self.psi[1:, 1:])
        core  = psi_c < 0.0
        inner = psi_c < -0.002
        Ti_kev = (pi / rho) * TEMP_UNIT_KEV
        n_si = rho * N0_SI
        dV_si = self.dV * (R_W_SI**3)
        p_dt_cell_MW = 0.25 * (n_si**2) * sv_DT(Ti_kev) * (17.6e6 * EV) * dV_si / 1e6
        dt_si = dt * T0_SI
        self.E_fus_DT_core_MJ  += np.sum(p_dt_cell_MW[core]) * dt_si
        self.E_fus_DT_open_MJ  += np.sum(p_dt_cell_MW[~core]) * dt_si
        self.E_fus_DT_inner_MJ += np.sum(p_dt_cell_MW[inner]) * dt_si

    def diagnostics(self):
        Br, Bz = self.Br, self.Bz
        rho, vr, vz, vt, p_tot, pi, pe, Br_c, Bz_c, Bt = self.get_primitives(self.U, Br, Bz)
        psi_c = 0.25 * (self.psi[:-1, :-1] + self.psi[1:, :-1] + self.psi[:-1, 1:] + self.psi[1:, 1:])
        core  = psi_c < 0.0
        inner = psi_c < -0.002

        E_kin_tot = np.sum(0.5 * rho * (vr**2 + vz**2 + vt**2) * self.dV)
        E_thi_tot = np.sum((pi / (self.gamma - 1.0)) * self.dV)
        E_the_tot = np.sum((pe / (self.gamma - 1.0)) * self.dV)
        E_mag_tot = np.sum(0.5 * (Br_c**2 + Bz_c**2 + Bt**2) * self.dV)
        E_tot     = E_kin_tot + E_thi_tot + E_the_tot + E_mag_tot

        Ti_kev = (pi / rho) * TEMP_UNIT_KEV
        Te_kev = (pe / rho) * TEMP_UNIT_KEV
        n_si = rho * N0_SI
        dV_si = self.dV * (R_W_SI**3)
        p_dt_cell_MW   = 0.25 * (n_si**2) * sv_DT(Ti_kev) * (17.6e6 * EV) * dV_si / 1e6
        p_brem_cell_MW = 5.35e-37 * (n_si**2) * np.sqrt(np.maximum(Te_kev, 0.01)) * dV_si / 1e6

        if np.any(core):
            w = rho[core] * self.dV[core]
            Ti_core = np.sum(Ti_kev[core] * w) / np.sum(w)
            Te_core = np.sum(Te_kev[core] * w) / np.sum(w)
            n_core_max = np.max(n_si[core])
            n_core_avg = np.sum(n_si[core] * dV_si[core]) / np.sum(dV_si[core])
            r_sep = np.max(self.R_c[core]) * R_W_SI
            z_sep = 0.5 * (np.max(self.Z_c[core]) - np.min(self.Z_c[core])) * R_W_SI
            V_core_m3 = np.sum(dV_si[core])
            E_th_core = np.sum((p_tot[core] / (self.gamma - 1.0)) * self.dV[core])
            P_DT_core_MW   = np.sum(p_dt_cell_MW[core])
            P_brem_core_MW = np.sum(p_brem_cell_MW[core])
        else:
            Ti_core = Te_core = n_core_max = n_core_avg = r_sep = z_sep = V_core_m3 = 0.0
            E_th_core = P_DT_core_MW = P_brem_core_MW = 0.0

        P_DT_open_MW   = np.sum(p_dt_cell_MW[~core])
        P_brem_open_MW = np.sum(p_brem_cell_MW[~core])
        P_DT_inner_MW  = np.sum(p_dt_cell_MW[inner]) if np.any(inner) else 0.0
        E_th_open      = np.sum((p_tot[~core] / (self.gamma - 1.0)) * self.dV[~core])

        flux_mWb     = abs(np.min(self.psi)) * FLUX_UNIT_MWB
        flux_mid_mWb = max(0.0, -np.min(self.psi[:, self.Nz // 2])) * FLUX_UNIT_MWB
        divB = (self.R_f[1:] * Br[1:, :] - self.R_f[:-1] * Br[:-1, :]) / (self.R_cc * self.dr) + (Bz[:, 1:] - Bz[:, :-1]) / self.dz

        denom_E = self.E0 + self.E_coil_in
        E_bal_raw_pct = 100.0 * (E_tot + self.E_rad_out - self.E_coil_in - self.E0) / denom_E
        E_bal_net_pct = 100.0 * (E_tot + self.E_rad_out - self.E_coil_in - self.E_floor_core - self.E_floor_open - self.E0) / denom_E

        return {
            't_us': self.t * T0_SI * 1e6,
            'B_wall_T': 2.0 * self.psi[-1, self.Nz // 2] * B0_SI,
            'Ti_core': Ti_core, 'Te_core': Te_core,
            'n_core_max': n_core_max, 'n_core_avg': n_core_avg, 'n_tot_max': np.max(n_si),
            'r_sep': r_sep, 'z_sep': z_sep, 'V_core_m3': V_core_m3,
            'flux_mWb': flux_mWb, 'flux_mid_mWb': flux_mid_mWb,
            'P_DT_core_MW': P_DT_core_MW, 'P_DT_open_MW': P_DT_open_MW,
            'P_DT_tot_MW': P_DT_core_MW + P_DT_open_MW, 'P_DT_inner_MW': P_DT_inner_MW,
            'P_brem_core_MW': P_brem_core_MW, 'P_brem_open_MW': P_brem_open_MW,
            'P_brem_tot_MW': P_brem_core_MW + P_brem_open_MW,
            'E_fus_core_MJ': self.E_fus_DT_core_MJ, 'E_fus_open_MJ': self.E_fus_DT_open_MJ,
            'E_fus_tot_MJ': self.E_fus_DT_core_MJ + self.E_fus_DT_open_MJ,
            'E_fus_inner_MJ': self.E_fus_DT_inner_MJ,
            'E_th_core_MJ': E_th_core * E_UNIT_MJ, 'E_th_open_MJ': E_th_open * E_UNIT_MJ,
            'E_th_tot_MJ': (E_thi_tot + E_the_tot) * E_UNIT_MJ,
            'E_mag_tot_MJ': E_mag_tot * E_UNIT_MJ, 'E_coil_MJ': self.E_coil_in * E_UNIT_MJ,
            'E_floor_core_MJ': self.E_floor_core * E_UNIT_MJ,
            'E_floor_open_MJ': self.E_floor_open * E_UNIT_MJ,
            'M_floor_core_pct': 100.0 * self.M_floor_core / self.M0,
            'M_floor_open_pct': 100.0 * self.M_floor_open / self.M0,
            'E_bal_raw_pct': E_bal_raw_pct, 'E_bal_net_pct': E_bal_net_pct,
            'max_divB': np.max(np.abs(divB)),
        }


# ==============================================================================
# 5. 并行化任务包装函数（统一快照元数据字典）
# ==============================================================================
def run_single_case(args):
    tag, Nr, Nz, comp_ratio, v_merge, eta_anom, t_end, rho_ff, p_ff, snap_times = args
    t0 = time.time()
    sim = ReactorFRCSolverV2(Nr=Nr, Nz=Nz, comp_ratio=comp_ratio,
                             v_merge=v_merge, eta_anom=eta_anom,
                             rho_floor_fac=rho_ff, p_floor_fac=p_ff,
                             t_comp_start=1.6, t_comp_end=3.0)
    hist, snaps = [], {}
    next_rec, snap_idx, step = 0.0, 0, 0
    best_p_core = -1.0
    peak_core_snap = None

    while sim.t < t_end:
        if snap_times is not None and snap_idx < len(snap_times) and sim.t >= snap_times[snap_idx] - 1e-9:
            d_s = sim.diagnostics()
            rho, _, _, _, _, pi, _, _, _, _ = sim.get_primitives(sim.U, sim.Br, sim.Bz)
            snaps[snap_times[snap_idx]] = (
                d_s['t_us'], d_s['B_wall_T'], sim.psi.copy(), rho.copy(), (pi / rho) * TEMP_UNIT_KEV, d_s
            )
            snap_idx += 1

        if sim.t >= next_rec - 1e-9:
            d = sim.diagnostics()
            hist.append(d)
            if snap_times is not None and d['flux_mWb'] > 15.0 and d['P_DT_core_MW'] > best_p_core:
                best_p_core = d['P_DT_core_MW']
                rho, _, _, _, _, pi, _, _, _, _ = sim.get_primitives(sim.U, sim.Br, sim.Bz)
                peak_core_snap = (
                    d['t_us'], d['B_wall_T'], sim.psi.copy(), rho.copy(), (pi / rho) * TEMP_UNIT_KEV, d
                )
            next_rec += 0.05

        sim.step_rk2(sim.compute_dt(cfl=0.42))
        step += 1

    d = sim.diagnostics()
    hist.append(d)
    if snap_times is not None and peak_core_snap is not None:
        snaps['peak_core'] = peak_core_snap

    floor_info = {
        't_first_us': sim.t_first_floor_us,
        'r_box': (sim.floor_r_min, sim.floor_r_max),
        'z_box': (sim.floor_z_min, sim.floor_z_max),
    }
    elapsed = time.time() - t0
    print(f"  [完成] {tag:14s} | {Nr:2d}x{Nz:3d} | steps={step:5d} | {elapsed:6.1f}s | "
          f"P_core={max(x['P_DT_core_MW'] for x in hist):6.1f} MW, P_tot={max(x['P_DT_tot_MW'] for x in hist):7.1f} MW", flush=True)
    return tag, hist, snaps, (sim.Nr, sim.Nz, sim.Z_c, sim.R_c), step, elapsed, floor_info


def execute_tasks(task_list):
    if USE_MULTIPROCESSING and len(task_list) > 1:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            return list(ex.map(run_single_case, task_list))
    return [run_single_case(t) for t in task_list]


# ==============================================================================
# 6. 独立期刊级画图模块（可直接加载缓存 2 秒重绘全部 4 张图）
# ==============================================================================
def save_fig(fig, stem):
    fig.savefig(f"{stem}.png", dpi=300)
    if EXPORT_PDF:
        fig.savefig(f"{stem}.pdf")
    plt.close(fig)


def plot_all_paper_figures(data):
    """根据完整计算数据绘制 4 张期刊出版级图表 (300 DPI PNG + 矢量 PDF)。"""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10.0,
        'axes.titlesize': 11.0,
        'axes.labelsize': 10.0,
        'legend.fontsize': 7.8,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'axes.linewidth': 1.0,
        'lines.linewidth': 2.0,
    })

    conv_grids   = data['conv_grids']
    conv_res     = data['conv_res']
    comp_results = data['comp_results']
    snaps4       = data['snaps4']
    geom4        = data['geom4']
    MA_vals      = data['MA_vals']
    eta_vals     = data['eta_vals']
    scan_TiTe    = data['scan_TiTe_end']
    scan_flux    = data['scan_flux_ret']
    scan_rec     = data['scan_rec_pct']
    scan_dt_hot  = data['scan_dt_hot_us']
    anchor       = data['anchor']
    audit15      = data['audit15']
    crossovers   = data['crossovers']

    t_c1, t_c2 = 1.6 * T0_SI * 1e6, 3.0 * T0_SI * 1e6

    # ==========================================================================
    # FIG 0 (Paper Fig. 1): 旗舰 4x 完整终点网格收敛图
    # ==========================================================================
    fig0, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), constrained_layout=True)
    g_cols = ['#4575b4', '#fc8d59', '#d73027']
    g_ls   = ['--', '-.', '-']

    for (nr, nz), col, ls in zip(conv_grids, g_cols, g_ls):
        gname = f"{nr}x{nz}"
        h = conv_res[gname]
        t = np.array([x['t_us'] for x in h])
        ti = np.array([x['Ti_core'] if x['Ti_core'] > 0.1 else np.nan for x in h])
        phi = np.array([x['flux_mWb'] for x in h])
        p_cor = np.array([x['P_DT_core_MW'] for x in h])
        p_tot = np.array([x['P_DT_tot_MW'] for x in h])

        axes[0].plot(t, ti, color=col, ls=ls, label=f"Grid {gname}")
        axes[1].plot(t, phi, color=col, ls=ls, label=f"Grid {gname}")
        axes[2].plot(t, p_cor, color=col, ls=ls, label=f"{gname} (Core $\\psi<0$)")
        axes[2].plot(t, p_tot, color=col, ls=':', lw=1.35, alpha=0.80)

    axes[2].plot([], [], color='k', ls='-', lw=1.8, label=r"Solid/Dash: Core ($\psi<0$)")
    axes[2].plot([], [], color='k', ls=':', lw=1.4, label=r"Dotted: Full Domain")

    titles0 = [
        r"(a) Closed-Core Ion Temperature $\langle T_i \rangle_c$",
        r"(b) Trapped Poloidal Magnetic Flux $\Phi$",
        r"(c) D–T Power: Closed Core vs. Full Domain"
    ]
    ylabels0 = [r"$\langle T_i \rangle_c$ [keV]", r"$\Phi$ [mWb]", r"$P_{\mathrm{DT}}$ [MW]"]
    for ax, ttl, ylbl in zip(axes, titles0, ylabels0):
        ax.axvspan(t_c1, t_c2, color='gray', alpha=0.11)
        ax.set_title(ttl)
        ax.set_xlabel(r"Time $t$ [$\mu$s]")
        ax.set_ylabel(ylbl)
        ax.set_xlim(0.0, 3.28)
        ax.grid(True, alpha=0.28)
        ax.legend(loc='upper left', fontsize=7.6, framealpha=0.92)

    save_fig(fig0, "fig0_grid_convergence")

    # ==========================================================================
    # FIG 1 (Paper Fig. 2): 2D 时空演化图 (Panel d 严格锁定闭合芯部峰值锚点)
    # ==========================================================================
    nr4, nz4, Zc4, Rc4 = geom4
    fig1, axes = plt.subplots(2, 2, figsize=(11.8, 6.4), constrained_layout=True)
    r_m = np.linspace(0.0, R_W_SI, nr4 + 1)
    z_m = np.linspace(-2.5 * R_W_SI, 2.5 * R_W_SI, nz4 + 1)
    Z_g, R_g = np.meshgrid(z_m, r_m)

    snap_keys = [0.0, 1.0, 1.7, 'peak_core']
    p_lbls = [
        "(a) Initial Twin FRCs",
        "(b) X-Point Reconnection",
        "(c) Coalesced Target FRC",
        "(d) Peak Core-Power Anchor"
    ]

    for ax, tk, lbl in zip(axes.flat, snap_keys, p_lbls):
        t_us, Bw_T, psi_s, rho_s, Ti_kev, d_s = snaps4[tk]
        Ti_vis = np.where(rho_s > 0.18, Ti_kev, np.nan)
        ax.set_facecolor('#0b0719')
        im = ax.pcolormesh(Zc4 * R_W_SI, Rc4 * R_W_SI, Ti_vis,
                           shading='auto', cmap='inferno', vmin=0.0, vmax=25.0)
        if np.min(psi_s) < -0.002:
            ax.contour(Z_g, R_g, psi_s, levels=np.linspace(np.min(psi_s) * 0.9, -0.002, 6),
                       colors='cyan', linewidths=1.0)
        ax.contour(Z_g, R_g, psi_s, levels=[0.0], colors='white', linewidths=1.8)
        ax.contour(Z_g, R_g, psi_s, levels=np.linspace(0.08, np.max(psi_s) * 0.92, 7),
                   colors='lightgray', linestyles='--', linewidths=0.75, alpha=0.75)
        ax.set_title(f"{lbl}  ($t={t_us:.2f}\\ \\mu\\mathrm{{s}},\\ B_{{\\mathrm{{wall}}}}={Bw_T:.2f}\\ \\mathrm{{T}}$)")
        ax.set_xlabel(r"$z$ [m]")
        ax.set_ylabel(r"$r$ [m]")
        ax.set_ylim(0.0, R_W_SI)

        if tk == 'peak_core':
            cor_pct = 100.0 * d_s['P_DT_core_MW'] / max(d_s['P_DT_tot_MW'], 1e-6)
            opn_pct = 100.0 - cor_pct
            info_txt = (
                f"Core ($\\psi<0$): {d_s['P_DT_core_MW']:.0f} MW ({cor_pct:.0f}%)\n"
                f"Open ($\\psi\\geq 0$): {d_s['P_DT_open_MW']:.0f} MW ({opn_pct:.0f}%)\n"
                f"$r_s={d_s['r_sep']:.2f}$ m, $\\Phi={d_s['flux_mWb']:.1f}$ mWb"
            )
            ax.text(0.025, 0.94, info_txt, transform=ax.transAxes, va='top', ha='left',
                    color='white', fontsize=7.9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.28', fc='#0b0719', ec='cyan', alpha=0.82, lw=0.9))

    cbar = fig1.colorbar(im, ax=axes, pad=0.02, aspect=28, extend='max')
    cbar.set_label(r"Ion Temperature $T_i$ [keV]")
    save_fig(fig1, "fig1_merging_compression_2d")

    # ==========================================================================
    # FIG 2 (Paper Fig. 3): 分区压缩动力学对比 + 完整不截断能量误差图
    # ==========================================================================
    fig2, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), constrained_layout=True)
    colors = {1.0: '#4575b4', 2.0: '#74add1', 3.0: '#f46d43', 4.0: '#d73027'}
    labels = {
        1.0: r"$C_B=1\times$ (2.5 T)",
        2.0: r"$C_B=2\times$ (5.0 T)",
        3.0: r"$C_B=3\times$ (7.5 T)",
        4.0: r"$C_B=4\times$ (10.0 T)"
    }

    # (a) Closed-Core <Ti>_c & <Te>_c
    ax = axes[0, 0]
    ax.axvspan(t_c1, t_c2, color='gray', alpha=0.11, label='Comp. Ramp')
    for cb in [1.0, 2.0, 3.0, 4.0]:
        h = comp_results[cb]; t = [x['t_us'] for x in h]
        ti = [x['Ti_core'] if x['Ti_core'] > 0.1 else np.nan for x in h]
        te = [x['Te_core'] if x['Te_core'] > 0.1 else np.nan for x in h]
        ax.plot(t, ti, color=colors[cb], ls='-', lw=2.0, label=labels[cb])
        ax.plot(t, te, color=colors[cb], ls='--', lw=1.35, alpha=0.85)
    ax.plot([], [], color='k', ls='-', lw=1.8, label=r"Solid: $\langle T_i \rangle_c$, Dash: $\langle T_e \rangle_c$")
    ax.set_title(r"(a) Closed-Core ($\psi<0$) Ion & Electron Temperatures")
    ax.set_xlabel(r"Time $t$ [$\mu$s]"); ax.set_ylabel(r"Temperature [keV]")
    ax.set_xlim(0.0, 3.28); ax.set_ylim(0.0, 24.0)
    ax.grid(True, alpha=0.28); ax.legend(loc='upper left', fontsize=7.8, framealpha=0.92)

    # (b) Core Peak Density & Trapped Poloidal Flux
    ax = axes[0, 1]
    ax.axvspan(t_c1, t_c2, color='gray', alpha=0.11)
    ax2 = ax.twinx()
    for cb in [1.0, 2.0, 3.0, 4.0]:
        h = comp_results[cb]; t = [x['t_us'] for x in h]
        ax.plot(t, [x['n_core_max'] / 1e21 for x in h], color=colors[cb], ls='-', lw=2.0)
        ax2.plot(t, [x['flux_mWb'] for x in h], color=colors[cb], ls=':', lw=1.9)
    ax.plot([], [], color='k', ls='-', lw=1.8, label=r"Solid (left): $n_{c,\max}$")
    ax.plot([], [], color='k', ls=':', lw=1.8, label=r"Dotted (right): $\Phi$")
    ax.set_title(r"(b) Core Peak Density $n_{c,\max}$ & Trapped Flux $\Phi$")
    ax.set_xlabel(r"Time $t$ [$\mu$s]")
    ax.set_ylabel(r"$n_{c,\max}$ [$10^{21}\ \mathrm{m}^{-3}$]")
    ax2.set_ylabel(r"Trapped Flux $\Phi$ [mWb]")
    ax.set_xlim(0.0, 3.28); ax2.set_ylim(0.0, 235.0)
    ax.grid(True, alpha=0.28); ax.legend(loc='lower left', fontsize=7.8, framealpha=0.92)

    # (c) Partitioned D-T Power: Closed Core vs Full Domain vs Core Bremsstrahlung
    ax = axes[1, 0]
    ax.axvspan(t_c1, t_c2, color='gray', alpha=0.11)
    for cb in [1.0, 2.0, 3.0, 4.0]:
        h = comp_results[cb]; t = [x['t_us'] for x in h]
        ax.semilogy(t, [max(x['P_DT_core_MW'], 1e-2) for x in h], color=colors[cb], ls='-', lw=2.0,
                    label=f"$C_B={int(cb)}\\times$ Core")
        if cb in (1.0, 4.0):
            ax.semilogy(t, [max(x['P_DT_tot_MW'], 1e-2) for x in h], color=colors[cb], ls='--', lw=1.45,
                        label=f"$C_B={int(cb)}\\times$ Total")
            ax.semilogy(t, [max(x['P_brem_core_MW'], 1e-2) for x in h], color=colors[cb], ls=':', lw=1.55,
                        label=f"$C_B={int(cb)}\\times$ $P_{{\\mathrm{{br,c}}}}$")
    ax.set_title(r"(c) D–T Power: Closed Core ($\psi<0$) vs. Full Domain")
    ax.set_xlabel(r"Time $t$ [$\mu$s]"); ax.set_ylabel(r"Power [MW]")
    ax.set_xlim(0.0, 3.28); ax.set_ylim(0.8, 6000.0)
    ax.grid(True, which='both', alpha=0.26)
    ax.legend(loc='upper left', ncol=2, fontsize=7.5, framealpha=0.92)

    # (d) Cumulative Yield (Decluttered) + UNCROPPED Full-Range Raw Energy Error + 0% Floor-Corrected Line
    ax = axes[1, 1]
    ax.axvspan(t_c1, t_c2, color='gray', alpha=0.11)
    ax_err = ax.twinx()
    max_err_all = 5.0
    for cb in [1.0, 2.0, 3.0, 4.0]:
        h = comp_results[cb]; t = [x['t_us'] for x in h]
        ax.plot(t, [x['E_fus_core_MJ'] * 1e3 for x in h], color=colors[cb], ls='-', lw=2.0,
                label=f"$C_B={int(cb)}\\times$ Core $E_{{\\mathrm{{f,c}}}}$")
        if cb == 4.0:
            ax.plot(t, [x['E_fus_tot_MJ'] * 1e3 for x in h], color=colors[cb], ls=':', lw=1.7,
                    label=r"$C_B=4\times$ Total $E_{\mathrm{f,t}}$")
        eb = [x['E_bal_raw_pct'] for x in h]
        max_err_all = max(max_err_all, max(abs(v) for v in eb))
        ax_err.plot(t, eb, color=colors[cb], ls='-.', alpha=0.82, lw=1.35)
    ax_err.axhline(0.0, color='black', ls='-', lw=1.0, alpha=0.75)
    ax.plot([], [], color='k', ls='-.', lw=1.35, label=r"Dash-Dot (right): Raw $\Delta E_{\mathrm{raw}}$")
    ax.plot([], [], color='k', ls='-', lw=1.0, label=r"Black 0\% line: Net $\Delta E_{\mathrm{net}}=0.00\%$")
    ax.set_title(r"(d) Cumulative Yield $E_{\mathrm{fus}}$ & Uncropped Energy Error")
    ax.set_xlabel(r"Time $t$ [$\mu$s]"); ax.set_ylabel(r"Cumulative Yield $E_{\mathrm{fus}}$ [kJ]")
    ax_err.set_ylabel(r"Global Energy Balance Error [%]")
    ax.set_xlim(0.0, 3.28)
    ax_err.set_ylim(-2.5, max_err_all * 1.15)
    ax.grid(True, alpha=0.28)
    ax.legend(loc='upper left', fontsize=7.3, framealpha=0.92)

    save_fig(fig2, "fig2_compression_gain_dynamics")

    # ==========================================================================
    # FIG 3 (Paper Fig. 4): 同时参数相图、燃料辐射裕度与闭合芯部必要驻留时间缺口
    # ==========================================================================
    fig3, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), constrained_layout=True)

    # --- (a) Simultaneous End-State Merging Regime Map ---
    ax = axes[0]
    MA_g, ETA_g = np.meshgrid(MA_vals, eta_vals * 1e3)
    vmin_r = min(0.75, float(np.min(scan_TiTe)))
    vmax_r = max(2.50, float(np.max(scan_TiTe)))
    im_a = ax.contourf(MA_g, ETA_g, scan_TiTe, levels=np.linspace(vmin_r, vmax_r, 15), cmap='viridis')

    cs_rec = ax.contour(MA_g, ETA_g, scan_rec, levels=[50, 85, 99], colors='white', linewidths=1.5)
    ax.clabel(cs_rec, fmt='Rec=%d%%', fontsize=7.9, colors='white', inline_spacing=3)

    flx_lvls = [lv for lv in [25, 45, 60] if np.min(scan_flux) < lv < np.max(scan_flux)]
    if flx_lvls:
        cs_flx = ax.contour(MA_g, ETA_g, scan_flux, levels=flx_lvls, colors='#ffe66d', linestyles='--', linewidths=1.35)
        ax.clabel(cs_flx, fmt='Flux=%d%%', fontsize=7.7, colors='#ffe66d', inline_spacing=3)

    if np.max(scan_dt_hot) > 0.80:
        ax.contour(MA_g, ETA_g, scan_dt_hot, levels=[0.80], colors='#ff4d4d', linestyles='-.', linewidths=1.8)
        ax.annotate(r"$\Delta t_{\mathrm{hot}}\geq 0.8\ \mu\mathrm{s}$" + "\n" + r"(High $T_i/T_e$, Full Merge)",
                    xy=(1.25, 1.3), xytext=(0.74, 0.72), color='white', fontsize=7.7, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.22', fc='black', ec='#ff4d4d', alpha=0.58, lw=1.0),
                    arrowprops=dict(arrowstyle='->', color='#ff4d4d', lw=1.4))

    ax.text(0.51, 3.6, "Incomplete\nMerging", color='white', fontsize=7.9, ha='center', fontweight='bold')
    ax.text(0.95, float(eta_vals[-1] * 1e3 * 0.78), "Ohmic $e^-$ Burnout", color='#ffcccc', fontsize=7.9, ha='center', fontweight='bold')

    ax.set_yscale('log')
    yt = [float(v * 1e3) for v in eta_vals]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_title(r"(a) Simultaneous End-State Map ($t = 2.2\,t_{A0}$)")
    ax.set_xlabel(r"Alfvén Mach Number $M_A = v_z / v_{A0}$")
    ax.set_ylabel(r"Anomalous Resistivity $\eta_{\mathrm{anom}}$ [$10^{-3}$]")
    fig3.colorbar(im_a, ax=ax, pad=0.02).set_label(r"End-State Hot-Ion Ratio $T_i / T_e$")

    # --- (b) Fuel Radiation Margin (D-T Total & Alpha-Only vs D-3He + Exact Crossovers) ---
    ax = axes[1]
    Ti_arr = np.geomspace(3.0, 120.0, 250)
    p_dt = 0.25 * sv_DT(Ti_arr) * 17.6e6 * EV
    p_dh = 0.25 * sv_DHe3(Ti_arr) * 18.3e6 * EV
    p_br_dt_iso, p_br_dt_hot = 5.35e-37 * np.sqrt(Ti_arr), 5.35e-37 * np.sqrt(0.5 * Ti_arr)
    p_br_dh_iso, p_br_dh_hot = 5.35e-37 * (1.5**2 * 5.0 / 3.0) * np.sqrt(Ti_arr), 5.35e-37 * (1.5**2 * 5.0 / 3.0) * np.sqrt(0.5 * Ti_arr)

    ax.loglog(Ti_arr, p_dt / p_br_dt_iso, color='#d73027', ls='--', lw=1.8, label=r"D–T Total ($T_i = T_e$)")
    ax.loglog(Ti_arr, p_dt / p_br_dt_hot, color='#d73027', ls='-',  lw=2.2, label=r"D–T Total ($T_i = 2 T_e$)")
    ax.loglog(Ti_arr, 0.20 * p_dt / p_br_dt_iso, color='#f46d43', ls=':', lw=1.75, label=r"D–T $\alpha$-Only ($T_i = T_e$)")
    ax.loglog(Ti_arr, p_dh / p_br_dh_iso, color='#4575b4', ls='--', lw=1.8, label=r"D–$^3$He ($T_i = T_e$)")
    ax.loglog(Ti_arr, p_dh / p_br_dh_hot, color='#4575b4', ls='-',  lw=2.2, label=r"D–$^3$He ($T_i = 2 T_e$)")

    ax.axhline(1.0, color='black', ls=':', lw=1.2)
    ax.fill_between(Ti_arr, 0.03, 1.0, color='gray', alpha=0.14)
    ax.text(3.3, 0.10, "Radiation-Dominated\n($P_{\\mathrm{fus}} < P_{\\mathrm{brem}}$)", fontsize=7.6, color='#333333')

    T_dh_iso, T_dh_hot, T_dh_3x = crossovers['T_dh_iso'], crossovers['T_dh_hot'], crossovers['T_dh_3x']
    ax.scatter([T_dh_iso, T_dh_hot], [1.0, 1.0], s=32, color='#4575b4', edgecolor='k', zorder=5)
    ax.annotate(f"{T_dh_iso:.1f} keV\n({T_dh_hot:.1f} hot)", xy=(T_dh_iso, 1.0), xytext=(37.0, 0.27),
                fontsize=7.3, color='#1f4e78', arrowprops=dict(arrowstyle='->', color='#4575b4', lw=1.0))
    ax.scatter([T_dh_3x], [3.0], s=36, marker='D', color='#4575b4', edgecolor='k', zorder=5)
    ax.annotate(f"{T_dh_3x:.1f} keV\n($3\\times$ margin)", xy=(T_dh_3x, 3.0), xytext=(62.0, 1.15),
                fontsize=7.3, color='#1f4e78', arrowprops=dict(arrowstyle='->', color='#4575b4', lw=1.0))

    h1_pk = max([x for x in comp_results[1.0] if x['flux_mWb'] > 15.0], key=lambda x: x['P_DT_core_MW'])
    ax.scatter([h1_pk['Ti_core']], [h1_pk['P_DT_core_MW'] / max(h1_pk['P_brem_core_MW'], 1e-6)],
               s=65, color='#fc8d59', edgecolor='k', zorder=6, label="MHD Core: 2.5 T")
    ax.scatter([anchor['Ti_ref']], [anchor['P_core_ref'] / max(anchor['P_brem_core_ref'], 1e-6)],
               s=95, marker='*', color='#ffd700', edgecolor='k', zorder=7, label=f"MHD Core: {anchor['B_ref']:.1f} T")

    ax.set_title(r"(b) Fuel Radiation Margin $P_{\mathrm{fus}} / P_{\mathrm{brem}}$")
    ax.set_xlabel(r"Ion Temperature $T_i$ [keV]")
    ax.set_ylabel(r"Power Ratio $P_{\mathrm{fus}} / P_{\mathrm{brem}}$")
    ax.set_xlim(3.0, 120.0); ax.set_ylim(0.05, 450.0)
    ax.grid(True, which='both', alpha=0.28)
    ax.legend(loc='upper left', fontsize=7.0, framealpha=0.92)

    # --- (c) Idealized Necessary Dwell Time (Closed-Core Basis) & Confinement Gap ---
    ax = axes[2]
    B_arr = np.linspace(2.5, 25.0, 200)
    B_ref, Ti_ref, P_core_ref = anchor['B_ref'], anchor['Ti_ref'], anchor['P_core_ref']
    Em_str_ref, Em_tap_ref, Eth_c_ref = anchor['E_mag_str_ref'], anchor['E_mag_tap_ref'], anchor['E_th_core_ref']

    C_s = B_arr / B_ref
    Ti_B = Ti_ref * (C_s**0.8)
    P_B  = P_core_ref * (C_s**1.2) * (sv_DT(Ti_B) / sv_DT(Ti_ref))
    Em_s_arr = Em_str_ref * (C_s**2.0)
    Em_t_arr = Em_tap_ref * (C_s**0.8)
    Eth_arr  = Eth_c_ref  * (C_s**0.8)

    tau_str0  = (((1.0 - 0.00) * Em_s_arr + 0.6 * Eth_arr) / (0.4 * P_B)) * 1e3
    tau_str95 = (((1.0 - 0.95) * Em_s_arr + 0.6 * Eth_arr) / (0.4 * P_B)) * 1e3
    tau_tap90 = (((1.0 - 0.90) * Em_t_arr + 0.6 * Eth_arr) / (0.4 * P_B)) * 1e3
    tau_tap95 = (((1.0 - 0.95) * Em_t_arr + 0.6 * Eth_arr) / (0.4 * P_B)) * 1e3

    ax.semilogy(B_arr, tau_str0,  color='#d73027', ls='--', lw=1.8, label=r"Straight ($\eta_{\mathrm{rec}}=0\%$)")
    ax.semilogy(B_arr, tau_str95, color='#fc8d59', ls='-.', lw=1.9, label=r"Straight ($\eta_{\mathrm{rec}}=95\%$)")
    ax.semilogy(B_arr, tau_tap90, color='#4575b4', ls='-',  lw=1.9, label=r"Tapered ($x_s=0.6,\ 90\%$)")
    ax.semilogy(B_arr, tau_tap95, color='#1a9850', ls='-',  lw=2.3, label=r"Tapered ($x_s=0.6,\ 95\%$)")
    ax.fill_between(B_arr, 0.55 * tau_tap95, 1.8 * tau_tap95, color='#1a9850', alpha=0.14,
                    label=r"$\sim 2\times$ Scaling Uncertainty")

    # 动态绘制实测经验约束带与 15 T 缺口双向箭头
    tau_emp_lo, tau_emp_hi = audit15['tau_emp_lo'], audit15['tau_emp_hi']
    tau_req_10 = audit15['tau_req_10']
    tau_req_15 = audit15['tau_req_15']
    ax.axhspan(tau_emp_lo, tau_emp_hi, color='#d95f02', alpha=0.18)
    ax.text(13.5, np.sqrt(tau_emp_lo * tau_emp_hi),
            f"Empirical $\\tau_N^{{\\mathrm{{emp}}}}$ ({tau_emp_lo:.2f}–{tau_emp_hi:.2f} ms)",
            fontsize=7.5, color='#8c2d04', ha='center', va='center', fontweight='bold')

    ax.scatter([B_ref, 15.0], [tau_req_10, tau_req_15], s=48, color='#1a9850', edgecolor='k', zorder=6)
    ax.annotate("", xy=(15.0, tau_req_15 * 0.94), xytext=(15.0, tau_emp_hi * 1.08),
                arrowprops=dict(arrowstyle='<->', color='#b2182b', lw=1.6))
    gap_lo = tau_req_15 / max(tau_emp_hi, 1e-6)
    gap_hi = tau_req_15 / max(tau_emp_lo, 1e-6)
    ax.text(15.6, np.sqrt(tau_req_15 * tau_emp_hi), f"{gap_lo:.0f}–{gap_hi:.0f}$\\times$\nConfinement\nGap",
            fontsize=7.6, color='#b2182b', fontweight='bold', va='center')

    ax.set_title(r"(c) Necessary $\tau_{\mathrm{dwell}}^{\mathrm{nec}}$ (Closed-Core $\psi<0$ Basis)")
    ax.set_xlabel(r"Peak Compression Field $B_{\mathrm{peak}}$ [T]")
    ax.set_ylabel(r"Necessary Dwell Time $\tau_{\mathrm{dwell}}^{\mathrm{nec}}$ [ms]")
    ax.set_xlim(2.5, 25.0); ax.set_ylim(0.04, 3000.0)
    ax.grid(True, which='both', alpha=0.28)
    ax.legend(loc='upper right', fontsize=7.0, framealpha=0.92)

    save_fig(fig3, "fig3_feasibility_assessment")
    fmt_str = "PNG + PDF" if EXPORT_PDF else "PNG"
    print(f">>> 全部 4 张期刊级图表已更新 ({fmt_str}): fig0~fig3")


# ==============================================================================
# 7. 主程序：自动判断读缓存秒出图 vs. 全量仿真 + 报告 + 存缓存
# ==============================================================================
if __name__ == "__main__":
    if (not FORCE_RERUN) and os.path.exists(CACHE_FILE):
        print(f">>> 检测到已有缓存 {CACHE_FILE}，跳过仿真直接秒速重绘图表...")
        with open(CACHE_FILE, "rb") as f:
            plot_data = pickle.load(f)
        plot_all_paper_figures(plot_data)
    else:
        t_global = time.time()
        lines = []
        def log(msg=""):
            print(msg, flush=True)
            lines.append(msg)

        eta0_si = 2e-4 * ETA_UNIT_SI
        eta_anom_si = 6e-3 * ETA_UNIT_SI
        eta_sp_46 = eta_spitzer_perp_si(4.61, Z_eff=1.0, lnL=15.0)
        cs0_core = np.sqrt((5.0 / 3.0) * (2.0 * 4.61e3 * EV) / MI)
        cs0_edge = np.sqrt((5.0 / 3.0) * (0.04 / 0.10) * P0_SI / RHO0_SI)
        v_base = 0.90 * VA0_SI
        T_dh_iso = brentq(lambda T: (0.25 * sv_DHe3(T) * 18.3e6 * EV) / (5.35e-37 * 1.5**2 * (5.0 / 3.0) * np.sqrt(T)) - 1.0, 5.0, 100.0)
        T_dh_hot = brentq(lambda T: (0.25 * sv_DHe3(T) * 18.3e6 * EV) / (5.35e-37 * 1.5**2 * (5.0 / 3.0) * np.sqrt(0.5 * T)) - 1.0, 5.0, 100.0)
        T_dh_3x  = brentq(lambda T: (0.25 * sv_DHe3(T) * 18.3e6 * EV) / (5.35e-37 * 1.5**2 * (5.0 / 3.0) * np.sqrt(T)) - 3.0, 5.0, 100.0)
        T_dt_ign = brentq(lambda T: (0.25 * sv_DT(T) * 3.5e6 * EV) / (5.35e-37 * np.sqrt(T)) - 1.0, 1.0, 20.0)

        log("=" * 116)
        log(f"FRC MERGING & MAGNETIC COMPRESSION FEASIBILITY STUDY REPORT V3 (MODE = {MODE})")
        log("=" * 116)
        log(f"Normalization: R_w={R_W_SI} m, L_z={5.0*R_W_SI} m, B0={B0_SI} T, n0={N0_SI:.2e} m^-3, v_A0={VA0_SI/1e3:.2f} km/s, t_A0={T0_SI*1e6:.4f} us")
        log(f"Mach Audit (v={v_base/1e3:.1f} km/s, M_A=0.90): Core c_s0={cs0_core/1e3:.1f} km/s => M_s(single)={v_base/cs0_core:.2f}, M_s(rel)={2*v_base/cs0_core:.2f}; Edge M_s={v_base/cs0_edge:.2f}")
        log(f"Resistivity Audit: Sim eta0={eta0_si:.3e} Ohm*m vs Classical Spitzer(4.61keV)={eta_sp_46:.3e} Ohm*m (Ratio={eta0_si/eta_sp_46:.2e})")
        log(f"Radiation Crossovers: D-T alpha={T_dt_ign:.2f} keV | D-3He={T_dh_iso:.2f} keV (iso), {T_dh_hot:.2f} keV (2x hot), 3x={T_dh_3x:.2f} keV")

        # --- SECTION 1A: 旗舰 4x 完整网格收敛 ---
        log("\n[SECTION 1A] FLAGSHIP C_B = 4.0x FULL-ENDTIME GRID CONVERGENCE")
        conv_tasks = [(f"conv4x_{nr}x{nz}", nr, nz, 4.0, 0.90, 6e-3, CFG["t_end_main"], 0.25, 0.15, None) for nr, nz in CFG["conv_grids"]]
        conv_raw = execute_tasks(conv_tasks)
        conv_res = {}
        for tag, hist, _, _, steps, elap, _ in conv_raw:
            gname = tag.replace("conv4x_", "")
            conv_res[gname] = hist
            pk_c = max(hist, key=lambda x: x['P_DT_core_MW']); end = hist[-1]
            log(f"  {gname:>8s} | P_cor={pk_c['P_DT_core_MW']:6.1f} MW, Ef_c={end['E_fus_core_MJ']*1e3:.3f} kJ, "
                f"Phi_ed={end['flux_mWb']:5.1f} mWb, FlEc={end['E_floor_core_MJ']:.4f}, Eraw/net={max(abs(x['E_bal_raw_pct']) for x in hist):.2f}%/{max(abs(x['E_bal_net_pct']) for x in hist):.2f}%")

        # --- SECTION 1B: 数值地板敏感性测试 ---
        log("\n[SECTION 1B] POSITIVITY FLOOR SENSITIVITY TEST (C_B = 4.0x)")
        nr_f, nz_f = CFG["floor_grid"]
        fl_raw = execute_tasks([
            ("floor_default", nr_f, nz_f, 4.0, 0.90, 6e-3, CFG["t_end_main"], 0.25, 0.15, None),
            ("floor_tight",   nr_f, nz_f, 4.0, 0.90, 6e-3, CFG["t_end_main"], 0.10, 0.05, None),
        ])
        for tag, hist, _, _, _, _, _ in fl_raw:
            pk_c = max(hist, key=lambda x: x['P_DT_core_MW']); end = hist[-1]
            log(f"  {tag:14s}: P_cor={pk_c['P_DT_core_MW']:6.1f} MW, Ef_c={end['E_fus_core_MJ']*1e3:.3f} kJ, Phi_ed={end['flux_mWb']:5.1f} mWb, FlM_o={end['M_floor_open_pct']:.2f}%")

        # --- SECTION 2: 主网格分区压缩扫描 ---
        log("\n[SECTION 2] PARTITIONED COMPRESSION SWEEP ON MAIN GRID")
        nr_m, nz_m = CFG["main_grid"]
        comp_tasks = [
            (f"CB_{cb:.1f}", nr_m, nz_m, cb, 0.90, 6e-3, CFG["t_end_main"], 0.25, 0.15, [0.0, 1.0, 1.7] if cb == 4.0 else None)
            for cb in [1.0, 2.0, 3.0, 4.0]
        ]
        comp_raw = execute_tasks(comp_tasks)
        comp_results, snaps4, geom4 = {}, {}, None
        for tag, hist, snaps, geom, _, _, _ in comp_raw:
            cb = float(tag.replace("CB_", ""))
            comp_results[cb] = hist
            if cb == 4.0:
                snaps4, geom4 = snaps, geom
            intact = [x for x in hist if x['flux_mWb'] > 15.0 and x['Ti_core'] > 1.0]
            pk = max(intact, key=lambda x: x['P_DT_core_MW']) if intact else max(hist, key=lambda x: x['P_DT_core_MW'])
            end = hist[-1]
            log(f"  {cb:4.1f}x | P_cor={pk['P_DT_core_MW']:6.1f} ({100*pk['P_DT_core_MW']/max(pk['P_DT_tot_MW'],1e-6):4.1f}%), P_opn={pk['P_DT_open_MW']:6.1f}, "
                f"Ef_c={end['E_fus_core_MJ']*1e3:.3f} kJ, Eth_c={pk['E_th_core_MJ']:.2f} MJ, Phi={pk['flux_mWb']:.1f} mWb")

        # --- SECTION 4: 2D 参数扫描 ---
        log("\n[SECTION 4] 2D PARAMETRIC MERGING SCAN")
        MA_vals, eta_vals = np.array(CFG["MA_vals"]), np.array(CFG["eta_vals"])
        nr_s, nz_s = CFG["scan_grid"]
        scan_raw = execute_tasks([
            (f"scan_{ie}_{im}", nr_s, nz_s, 1.0, float(ma), float(ea), CFG["t_end_scan"], 0.25, 0.15, None)
            for ie, ea in enumerate(eta_vals) for im, ma in enumerate(MA_vals)
        ])
        scan_TiTe_end = np.zeros((len(eta_vals), len(MA_vals)))
        scan_flux_ret = np.zeros((len(eta_vals), len(MA_vals)))
        scan_rec_pct  = np.zeros((len(eta_vals), len(MA_vals)))
        scan_dt_hot   = np.zeros((len(eta_vals), len(MA_vals)))
        for tag, hist, _, _, _, _, _ in scan_raw:
            _, ie_s, im_s = tag.split("_"); ie, im = int(ie_s), int(im_s)
            Phi0 = hist[0]['flux_mWb']; end = hist[-1]
            scan_TiTe_end[ie, im] = end['Ti_core'] / max(end['Te_core'], 0.1) if end['Ti_core'] > 0 else 0.0
            scan_flux_ret[ie, im] = 100.0 * end['flux_mWb'] / max(Phi0, 1e-6)
            scan_rec_pct[ie, im]  = 100.0 * end['flux_mid_mWb'] / max(end['flux_mWb'], 1e-6)
            dt_hot = 0.0
            for k in range(1, len(hist)):
                xk = hist[k]
                if (100.0 * xk['flux_mid_mWb'] / max(xk['flux_mWb'], 1e-6) >= 85.0 and
                        xk['Ti_core'] / max(xk['Te_core'], 0.1) >= 1.30):
                    dt_hot += (xk['t_us'] - hist[k - 1]['t_us'])
            scan_dt_hot[ie, im] = dt_hot

        # --- SECTION 5: 锚点与四重时间尺度审计打包 ---
        intact_h4 = [x for x in comp_results[4.0] if x['flux_mWb'] > 15.0 and x['Ti_core'] > 1.0]
        h4_pk = max(intact_h4, key=lambda x: x['P_DT_core_MW'])
        B_ref, Ti_ref, Te_ref = h4_pk['B_wall_T'], h4_pk['Ti_core'], h4_pk['Te_core']
        P_core_ref, E_th_core_ref = h4_pk['P_DT_core_MW'], h4_pk['E_th_core_MJ']
        E_mag_str_ref = h4_pk['E_mag_tot_MJ']
        r_s_ref, z_s_ref = h4_pk['r_sep'], h4_pk['z_sep']
        x_s_taper = 0.60
        V_mag_tap_ref = np.pi * (r_s_ref / x_s_taper)**2 * (2.4 * z_s_ref) * (1.0 - 0.5 * x_s_taper**2)
        E_mag_tap_ref = ((B_ref**2 / (2.0 * MU0)) * V_mag_tap_ref) / 1e6

        # 10 T 与 15 T 经验约束带与必要驻留时间（用于 Fig. 3c 动态箭头）
        def eval_audit(Bp):
            C = Bp / B_ref
            Ti_a = Ti_ref * (C**0.8)
            rs_a = r_s_ref * (C**-0.4)
            rho_i0_a = MI * np.sqrt(2.0 * Ti_a * 1e3 * EV / MI) / (EV * Bp)
            P_a = P_core_ref * (C**1.2) * (sv_DT(Ti_a) / sv_DT(Ti_ref))
            Em_t = E_mag_tap_ref * (C**0.8); Eth_a = E_th_core_ref * (C**0.8)
            tau_req = (((1.0 - 0.95) * Em_t + 0.60 * Eth_a) / (0.40 * P_a)) * 1e3
            return tau_req, 2e-5 * (rs_a**2 / rho_i0_a) * 1e3, 5e-5 * (rs_a**2 / rho_i0_a) * 1e3

        tau_req_10, emp_lo_10, emp_hi_10 = eval_audit(B_ref)
        tau_req_15, emp_lo_15, emp_hi_15 = eval_audit(15.0)

        plot_data = {
            'conv_grids': CFG['conv_grids'],
            'conv_res': conv_res,
            'comp_results': comp_results,
            'snaps4': snaps4,
            'geom4': geom4,
            'MA_vals': MA_vals,
            'eta_vals': eta_vals,
            'scan_TiTe_end': scan_TiTe_end,
            'scan_flux_ret': scan_flux_ret,
            'scan_rec_pct': scan_rec_pct,
            'scan_dt_hot_us': scan_dt_hot,
            'anchor': {
                'B_ref': B_ref, 'Ti_ref': Ti_ref, 'Te_ref': Te_ref,
                'P_core_ref': P_core_ref, 'P_brem_core_ref': h4_pk['P_brem_core_MW'],
                'E_th_core_ref': E_th_core_ref, 'E_mag_str_ref': E_mag_str_ref,
                'E_mag_tap_ref': E_mag_tap_ref,
            },
            'audit15': {
                'tau_req_10': tau_req_10, 'tau_req_15': tau_req_15,
                'tau_emp_lo': min(emp_lo_10, emp_lo_15), 'tau_emp_hi': max(emp_hi_10, emp_hi_15),
            },
            'crossovers': {'T_dh_iso': T_dh_iso, 'T_dh_hot': T_dh_hot, 'T_dh_3x': T_dh_3x, 'T_dt_ign': T_dt_ign},
        }

        with open(CACHE_FILE, "wb") as f:
            pickle.dump(plot_data, f)
        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f">>> 仿真完成（耗时 {time.time()-t_global:.1f} s），已保存缓存 {CACHE_FILE} 与报告 {REPORT_FILE}")

        plot_all_paper_figures(plot_data)