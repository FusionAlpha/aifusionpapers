"""Cross-check production pair kernels against a Fourier multiplier in a flat metric."""

import csv
import json
from math import factorial
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import eval_hermite, roots_legendre
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar

from paper_paths import DATA

data = DATA
cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["physical"]["electronBeta"] = 0.01
cfg["model"].update(mirrorConvention="physical", aparallel=True)
cfg["solver"].update(useGpu=False, eigenBackend="eigs", frequencyGuess=0j)
_, norm, _ = build_config(cfg)
m = MillerApar(norm, n=32, width=2.5, count=3)
_, w = roots_legendre(32)
flat = np.tile(np.pi * w, len(m.measure) // 32)
pole = 0.85 + 0.42j
moments = [m.plasma(np.array([pole]))[0]]
moments.append(2 * (1 + pole * moments[0]))
for j in range(2, m.degree + 1):
    moments.append(2 * pole * moments[-1] - 2 * (j - 1) * moments[-2])
with (data / "uniform_symbol.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "m",
            "n",
            "projected_re",
            "projected_im",
            "fourier_re",
            "fourier_im",
            "abs_delta",
        ]
    )
    for a, b, p, idx, c in m.pairs:
        low, high = m.orders[a], m.orders[b]
        projected = (
            np.sum(c * (flat / m.measure)[:, None] * np.array(moments)[idx]) / m.width
        )
        coeff = (-1j) ** (high - low) / np.sqrt(
            2.0 ** (high + low) * factorial(low) * factorial(high)
        )

        def integrand(k):
            return (
                coeff
                * np.exp(-k * k)
                * eval_hermite(low, k)
                * eval_hermite(high, k)
                / (k - pole)
            )

        ref, _ = quad_vec(integrand, -12.0, 12.0, epsabs=1e-12, epsrel=1e-12)
        writer.writerow(
            [
                low,
                high,
                projected.real,
                projected.imag,
                ref.real,
                ref.imag,
                abs(projected - ref),
            ]
        )
