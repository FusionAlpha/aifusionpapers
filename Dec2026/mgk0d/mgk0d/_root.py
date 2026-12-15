"""Damped singular-value iteration for the unstable dispersion roots."""

import numpy as np


def solve_root(self, seed, derivative=None):
    # Reuse the accepted residual and estimate the next slope from two
    # evaluated matrices. Refresh the finite difference if damping fails.
    z = seed
    matrix = self.matrix(z)
    u, s, vh = np.linalg.svd(matrix)
    tolerance = getattr(self, "root_tolerance", 1e-9)
    derivative_step = getattr(self, "derivative_step", 1e-6)
    for _ in range(45):
        v = vh[-1].conj()
        if s[-1] < tolerance:
            self.last_derivative = derivative
            return z, v, s[-1]
        for refresh in range(2):
            if derivative is None or refresh:
                derivative = (
                    self.matrix(z + derivative_step) - matrix
                ) / derivative_step
            slope = u[:, -1].conj() @ derivative @ v
            if abs(slope) == 0 or not np.isfinite(slope):
                continue
            step = s[-1] / slope
            for _ in range(15):
                trial = z - step
                if trial.imag > 1e-4 and trial != z:
                    candidate = self.matrix(trial)
                    factors = np.linalg.svd(candidate)
                    if factors[1][-1] < s[-1]:
                        derivative = (candidate - matrix) / (trial - z)
                        z, matrix = trial, candidate
                        u, s, vh = factors
                        break
                step *= 0.5
            else:
                continue
            break
        else:
            break
    raise ValueError("local search failed")
