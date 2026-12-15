"""Miller electrostatic/electromagnetic Wigner dispersion for Ti=Te, Zi=1."""

from time import perf_counter
from math import factorial

import numpy as np
from scipy.linalg import eigh
from scipy.special import (
    wofz,
    j0,
    eval_hermite,
    eval_genlaguerre,
    roots_legendre,
    roots_hermite,
)
from mgk.internal.geometry import evaluate_geometry
from ._root import solve_root


def z0_real_contour(z):
    sign = np.where(z.imag > 0.0, 1.0, -1.0)
    return sign * 1j * np.sqrt(np.pi) * wofz(sign * z)


def cpu_flr_weight(argument, prefactor, scale):
    return prefactor * j0(argument * scale) ** 2


def basis(x, orders):
    return np.stack(
        [
            np.exp(-x * x / 2) * eval_hermite(m, x) / np.sqrt(2**m * factorial(m))
            for m in orders
        ],
        axis=-1,
    )


class MillerApar:
    solve = solve_root

    def __init__(
        self,
        cfg,
        width=2.5,
        n=24,
        cuda=False,
        count=3,
        profile=False,
        ky_scan=False,
        precision="double",
        cpu_threads=0,
    ):
        self.orbit_current = None
        self.profile = profile
        single = precision == "single"
        self.complex_type = np.complex64 if single else np.complex128
        self.root_tolerance = 1e-6 if single else 1e-9
        self.derivative_step = 1e-3 if single else 1e-6
        self.timing = {}
        self.matrix_calls = 0
        self.phase_start = perf_counter()
        self.beta = cfg.betaElectron if cfg.aparallel else 0.0
        self.count = count
        self.orders = list(range(0, 2 * count, 2))
        if self.beta:
            self.orders.extend(range(1, 2 * count, 2))
        self.phi = slice(0, count)
        self.apar = slice(count, 2 * count)
        self.size = len(self.orders)
        self.width = width
        panels = int(np.ceil(9 * width / np.pi))
        node, w = roots_legendre(n)
        t = (np.arange(panels)[:, None] * np.pi + (1 + node) * np.pi / 2).ravel()
        geom = evaluate_geometry(t, cfg)
        B, G = geom.fieldStrength, geom.parallelGradient
        measure = np.tile(np.pi * w, panels) / (B * G)
        X = t / width
        raw = basis(X, self.orders)
        self.transform = np.zeros((self.size, self.size))
        self.base = np.zeros_like(self.transform)
        for sl in [self.phi] + ([self.apar] if self.beta else []):
            f = raw[:, sl]
            d, v = eigh(f.T @ (measure[:, None] * f))
            self.transform[sl, sl] = (v / np.sqrt(d)) @ v.T
            background = (
                -2 if sl.start == 0 else 2 * geom.kPerpendicularSquared / self.beta
            )
            self.base[sl, sl] = f.T @ ((measure * background)[:, None] * f)
        Bmax = evaluate_geometry(np.array([np.pi]), cfg).fieldStrength[0]
        cutoff = np.sqrt(np.maximum(0, 1 - B / Bmax))[:, None]
        xp, wp = roots_legendre(n // 2)
        xe, we = roots_legendre(2 * n)
        E = (3 * (xe + 1)) ** 2
        we = 12 * we * E * np.exp(-E) / np.sqrt(np.pi)
        self.passing = []
        passing_flr = []
        for sp in cfg.species.items:
            if not sp.kinetic:
                continue
            xi = cutoff + (1 - cutoff) * (xp + 1) / 2
            vpar = np.sqrt(2 * E) * xi[..., None] * sp.thermalSpeedRatio
            gyro_arg = (
                sp.gyroradiusRatio
                * np.sqrt(geom.gyroWaveNumberSquared)[:, None, None]
                * np.sqrt(2 * E * (1 - xi**2)[..., None])
            )
            drift = (
                sp.driftFrequencyScale
                * E
                * (
                    geom.driftCurvature[:, None, None] * (1 + xi**2)[..., None]
                    + 2
                    * geom.driftParallelCorrection[:, None, None]
                    * (xi**2)[..., None]
                )
            )
            drive = sp.gradientFrequency * (1 + sp.temperatureGradientRatio * (E - 1.5))
            prefactor = ((1 - cutoff) * wp / 2)[..., None] * we
            weights = prefactor * j0(gyro_arg) ** 2
            if ky_scan:
                passing_flr.append((gyro_arg, prefactor))
            self.passing.append(
                (drift, drive, vpar * G[:, None, None] / (width * cfg.q), vpar, weights)
            )
            if sp.chargeNumber > 0:
                xi = cutoff * (xp + 1) / 2
                gyro_arg = (
                    sp.gyroradiusRatio
                    * np.sqrt(geom.gyroWaveNumberSquared)[:, None, None]
                    * np.sqrt(2 * E * (1 - xi**2)[..., None])
                )
                drift = (
                    sp.driftFrequencyScale
                    * E
                    * (
                        geom.driftCurvature[:, None, None] * (1 + xi**2)[..., None]
                        + 2
                        * geom.driftParallelCorrection[:, None, None]
                        * (xi**2)[..., None]
                    )
                )
                prefactor = (cutoff * wp / 2)[..., None] * we
                self.trapped_i = (
                    drift,
                    drive,
                    prefactor * j0(gyro_arg) ** 2,
                    2 * E * (xi**2)[..., None],
                )
                if ky_scan:
                    trapped_flr = (gyro_arg, prefactor)
        self.raw, self.measure = raw, measure
        self.stamp("geometryAndVelocityGrid")
        self.degree = 2 * max(self.orders)
        k, wk = roots_hermite(self.degree + 1)
        h = np.polynomial.hermite.hermvander(k, self.degree)
        self.pairs = []
        # Real marginal for same-parity blocks, imaginary marginal for density-current blocks.
        for a, row_order in enumerate(self.orders):
            for b in range(a, self.size):
                column_order = self.orders[b]
                low, high = sorted((row_order, column_order))
                u = X[:, None] + (-1j if column_order >= row_order else 1j) * k
                poly = (
                    (-1) ** low
                    * np.sqrt(factorial(low) / factorial(high))
                    * (np.sqrt(2) * u) ** (high - low)
                    * eval_genlaguerre(low, high - low, 2 * abs(u) ** 2)
                )
                power = int(a >= count) + int(b >= count)
                parity = power % 2
                indices = np.arange(parity, self.degree + 1, 2)
                c = ((poly * wk) @ h[:, indices]) / np.sqrt(np.pi)
                c *= (measure * np.exp(-(X**2)))[:, None] / np.array(
                    [2.0**j * factorial(j) for j in indices]
                )
                self.pairs.append((a, b, power, indices, c))
        self.stamp("wignerProjection")
        self.fk, fw = roots_hermite(48)
        self.fh = (
            np.polynomial.hermite.hermvander(self.fk, self.degree)
            * fw[:, None]
            / np.sqrt(np.pi)
        )
        self.bounce = []
        self.edrive = np.zeros_like(E)
        (electron,) = [sp for sp in cfg.species.items if sp.chargeNumber < 0]
        if electron.kinetic:
            # Bounce averages over the actual Miller mirror; regularize the turning endpoints.
            turn = (1 + node[:, None]) * np.pi / 2
            gt = evaluate_geometry(turn.ravel(), cfg)
            lam = 1 / gt.fieldStrength
            dl = w * np.pi / 2 * lam * gt.logFieldDerivative
            if np.any(dl <= 0):
                raise ValueError("requires a symmetric single-well Miller mirror")
            angle = turn * np.sin(np.pi / 2 * node)
            gb = evaluate_geometry(angle, cfg)
            par = np.maximum(0, 1 - lam[:, None] * gb.fieldStrength)
            dt = (
                turn
                * np.cos(np.pi / 2 * node)
                * (np.pi * w / 2)
                / (gb.parallelGradient * np.sqrt(par))
            )
            period = dt.sum(axis=1)
            sp = electron
            self.edrive = sp.gradientFrequency * (
                1 + sp.temperatureGradientRatio * (E - 1.5)
            )
            for j in range(-panels // 2 - 1, panels // 2 + 2):
                theta = angle + 2 * np.pi * j
                g = evaluate_geometry(theta, cfg)
                drift = (
                    sp.driftFrequencyScale
                    * (
                        (
                            dt
                            * (
                                g.driftCurvature * (1 + par)
                                + 2 * g.driftParallelCorrection * par
                            )
                        ).sum(axis=1)
                        / period
                    )[:, None]
                    * E
                )
                f = basis(theta / width, self.orders[self.phi])
                # Electron FLR neglected in fast-bounce term.
                avg = (dt[..., None] * f).sum(axis=1) / period[:, None]
                self.bounce.append((drift, avg, dl * period / 2))
        self.we = we

        self.stamp("bounceSetup")
        self.xp = np
        self.plasma = z0_real_contour
        self.openmp = None
        if cpu_threads:
            from ._openmp import OpenMPMoments

            self.openmp = OpenMPMoments(cpu_threads)
        if cuda:
            import cupy as cp
            from ._cuda import far_moments, near_response, plasma_kernel

            poly, _ = plasma_kernel()
            self.xp = cp

            self.near_response = near_response
            self.plasma_coefficients = poly
            self.far_moments = far_moments

        def upload(array):
            if single:
                dtype = np.complex64 if np.iscomplexobj(array) else np.float32
                return self.xp.asarray(array, dtype=dtype, order="C")
            return self.xp.asarray(array, order="C")

        if cuda or self.openmp:
            for name in (
                "raw",
                "measure",
                "transform",
                "base",
                "fk",
                "fh",
                "we",
                "edrive",
            ):
                setattr(self, name, upload(getattr(self, name)))
            self.passing = [tuple(map(upload, row)) for row in self.passing]
            self.trapped_i = tuple(map(upload, self.trapped_i))
            self.bounce = [tuple(map(upload, row)) for row in self.bounce]
        if cuda:
            projected = []
            for power in range(3 if self.beta else 1):
                entries = [
                    (a, b, idx, c) for a, b, p, idx, c in self.pairs if p == power
                ]
                targets = cp.asarray([(a, b) for a, b, _, _ in entries]).T
                coeff = upload(np.stack([c.ravel() for _, _, _, c in entries]))
                indices = cp.asarray(entries[0][2])
                projected.append((targets, coeff, indices))
            self.projected = projected
            cp.cuda.get_current_stream().synchronize()
            self.stamp("deviceSetup")

        if ky_scan:
            self.anchor_kt = cfg.kt
            self.anchor_base = self.base.copy()
            self.anchor_passing = self.passing
            self.anchor_trapped = self.trapped_i
            self.anchor_bounce = self.bounce
            self.anchor_edrive = self.edrive
            storage = upload
            self.passing_flr = [tuple(map(storage, row)) for row in passing_flr]
            self.trapped_flr = tuple(map(storage, trapped_flr))
            if cuda:
                from ._cuda import _flr_single, _flr_weight

                self.scan_flr_weight = _flr_single if single else _flr_weight
                # Compile and exercise the update in the anchor setup.
                setup_timing = self.timing
                self.update_ky(cfg.kt)
                self.timing.update(setup_timing)
            elif self.openmp:
                self.scan_flr_weight = self.openmp.flr_weight
            else:
                self.scan_flr_weight = cpu_flr_weight

    def update_ky(self, kt):
        """Change only k_y in a fixed-equilibrium scan."""
        started = perf_counter()
        self.timing = {}
        self.matrix_calls = 0
        self.phase_start = started
        ratio = float(kt / self.anchor_kt)
        self.passing = [
            (
                drift * ratio,
                drive * ratio,
                stream,
                vpar,
                self.scan_flr_weight(arg, prefactor, ratio),
            )
            for (drift, drive, stream, vpar, _), (arg, prefactor) in zip(
                self.anchor_passing, self.passing_flr
            )
        ]
        drift, drive, _, v2 = self.anchor_trapped
        self.trapped_i = (
            drift * ratio,
            drive * ratio,
            self.scan_flr_weight(*self.trapped_flr, ratio),
            v2,
        )
        self.bounce = [(drift * ratio, avg, w) for drift, avg, w in self.anchor_bounce]
        self.edrive = self.anchor_edrive * ratio
        if self.beta:
            self.base[self.apar, self.apar] = (
                self.anchor_base[self.apar, self.apar] * ratio**2
            )
        if self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()
        self.stamp("wavenumberUpdate")

    def stamp(self, name, *, matrix=False):
        if matrix and not self.profile:
            return
        if matrix and self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()
        now = perf_counter()
        self.timing[name] = self.timing.get(name, 0.0) + now - self.phase_start
        self.phase_start = now

    def matrix(self, z):
        self.matrix_calls += 1
        if self.profile:
            self.phase_start = perf_counter()
        z = self.complex_type(z)
        out = self.base.astype(self.complex_type)
        for drift, drive, stream, vpar, weight in self.passing:
            pole = (z - drift) / stream
            terms = 3 if self.beta else 1
            weighted = -weight * (z - drive) / stream
            if self.openmp:
                moments = self.openmp(pole, weighted, vpar, self.fk, self.fh, terms)
            else:
                if self.xp is np:
                    near = abs(pole) < 4
                    v = pole[near]
                    vals = np.empty(pole.shape + (self.degree + 1,), complex)
                    vals[~near] = (1 / (self.fk - pole[~near, None])) @ self.fh
                    a = self.plasma(v)
                    vals[near, 0] = a
                    if self.degree:
                        b = 2 * (1 + v * a)
                        vals[near, 1] = b
                    for j in range(2, self.degree + 1):
                        a, b = b, 2 * v * b - 2 * (j - 1) * a
                        vals[near, j] = b
                else:
                    far = self.far_moments(
                        pole, weighted, vpar, self.fk, self.fh, terms
                    )
                    vals = self.near_response(
                        pole, self.plasma_coefficients, self.degree
                    )
                moments = [
                    self.xp.einsum("tpe,tpeh->th", weighted * (-vpar) ** p, vals)
                    for p in range(terms)
                ]
                if self.xp is not np:
                    moments = [moment + tail for moment, tail in zip(moments, far)]
            self.stamp("passingVelocity", matrix=True)
            if self.xp is np:
                for a, b, p, idx, c in self.pairs:
                    val = np.sum(c * moments[p][:, idx], dtype=self.complex_type)
                    out[a, b] += val
                    if a != b:
                        out[b, a] += (-1) ** (p % 2) * val
            else:
                for p, ((a, b), coeff, idx) in enumerate(self.projected):
                    value = coeff @ moments[p][:, idx].ravel()
                    out[a, b] += value
                    out[b, a] += self.xp.where(
                        a != b, (-1) ** (p % 2) * value, self.complex_type(0)
                    )
            self.stamp("passingProjection", matrix=True)
        drift, drive, w, v2 = self.trapped_i
        r = w * (z - drive) / (z - drift)
        for sl, response in [(self.phi, r)] + (
            [(self.apar, r * v2)] if self.beta else []
        ):
            f = self.raw[:, sl]
            out[sl, sl] += f.T @ (
                (self.measure * response.sum(axis=(1, 2)))[:, None] * f
            )
        self.stamp("trappedIon", matrix=True)
        for drift, avg, w in self.bounce:
            out[self.phi, self.phi] += avg.T @ (
                (w * (((z - self.edrive) / (z - drift)) @ self.we))[:, None] * avg
            )
        self.stamp("trappedElectron", matrix=True)
        result = self.transform.T @ out @ self.transform
        host = result if self.xp is np else result.get()
        if self.orbit_current is not None:
            current = self.orbit_current.matrix(z)
            current[self.phi, self.phi] = 0
            host += current.astype(self.complex_type, copy=False)
        self.stamp("matrixFinalize", matrix=True)
        return host
