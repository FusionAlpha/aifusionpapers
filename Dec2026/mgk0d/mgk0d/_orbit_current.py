"""Projected MGK orbit response for the electromagnetic reference closure."""

import numpy as np
from scipy.linalg import block_diag, schur, solve_triangular
from mgk.internal import orbit
from mgk.internal.geometry import evaluate_geometry
from ._model import basis


class OrbitResponse:
    def __init__(self, group, left, right):
        self.equilibrium = left @ group.fieldResponse @ right
        coupling = (
            group.fieldCouplingBase
            + group.temperatureGradientRatio * group.fieldCouplingTemperatureGradient
        )
        self.pages = []
        for j in range(group.numBlocks):
            triangular, unitary = schur(group.kinetic[:, :, j], output="complex")
            moment = left @ group.momentCoupling[:, :, j] @ unitary
            source = unitary.conj().T @ (coupling[:, :, j] @ right)
            self.pages.append((triangular, moment, source))

    def matrix(self, z):
        result = self.equilibrium.copy()
        for triangular, moment, source in self.pages:
            shift = -triangular
            shift.flat[:: len(shift) + 1] += z
            result += moment @ solve_triangular(shift, source, check_finite=False)
        return result


def passing_electron_current(cfg, model):
    theta = orbit.build_theta_operators(cfg)
    boundary = orbit.build_orbit_boundary(cfg, theta)
    orbits = orbit.build_orbit_kinematics(cfg, theta.theta)
    layout = orbit.build_orbit_layout(cfg, orbits)
    electron = cfg.species.items[1]
    group = orbit._build_passing_group(
        cfg, electron, theta, boundary, orbits, layout, 0
    )
    fields = basis(boundary.fieldTheta / model.width, model.orders)
    transform = model.transform if model.xp is np else model.transform.get()
    right = block_diag(fields[:, model.phi], fields[:, model.apar]) @ transform
    geometry = evaluate_geometry(boundary.fieldTheta, cfg)
    measure = boundary.fieldWeights / (
        geometry.fieldStrength * geometry.parallelGradient
    )
    return OrbitResponse(group, right.T * np.tile(measure, 2), right)
