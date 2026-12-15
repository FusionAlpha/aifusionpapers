"""Regenerate paired electrostatic field-space and passing-response controls."""

import csv
import json
from pathlib import Path

import numpy as np
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar, basis

from paper_paths import DATA

data = DATA
cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["model"].update(mirrorConvention="physical", aparallel=False)
cfg["solver"].update(useGpu=False, eigenBackend="eigs", frequencyGuess=0j)
unit_k = cfg["physical"]["binormalWavenumber"]
theta = np.linspace(-20 * np.pi, 20 * np.pi, 1001)
weight = 1 + 0.18 * np.cos(theta)
cases = [
    ("ITG", 0.3, -0.89 + 0.52j),
    ("TEM", 0.3, 0.49 + 0.19j),
    ("TEM", 1.0, 1.82 + 0.44j),
]
with (data / "projection_controls.csv").open("w") as output, (
    data / "field_profiles.csv"
).open("w") as profiles:
    writer = csv.writer(output)
    writer.writerow(
        [
            "branch",
            "ky",
            "basis",
            "order",
            "width",
            "passing",
            "omega",
            "gamma",
            "residual",
            "shape_overlap",
        ]
    )
    fields = csv.writer(profiles)
    fields.writerow(["branch", "ky", "basis", "theta", "phi_real", "phi_imag"])
    for branch, k, seed in cases:
        cfg["physical"]["binormalWavenumber"] = unit_k * k
        _, normalized, _ = build_config(cfg)
        for count, order, width, kind in [
            (3, 32, 2.5, "all"),
            (3, 32, 2.5, "diagonal"),
            (3, 16, 2.5, "all"),
            (3, 24, 2.5, "all"),
            (5, 24, 2.5, "all"),
            (5, 32, 2.5, "all"),
            (3, 32, 2.0, "all"),
            (3, 32, 3.0, "all"),
        ]:
            model = MillerApar(normalized, width=width, n=order, count=count)
            if kind == "diagonal":
                model.pairs = [p for p in model.pairs if p[0] == p[1]]
            try:
                z, v, res = model.solve(seed)
            except ValueError:
                writer.writerow(
                    [branch, k, count, order, width, kind, *[float("nan")] * 4]
                )
                continue
            phi = basis(theta / width, model.orders) @ model.transform @ v
            phi /= np.max(abs(phi))
            if (count, order, width, kind) == (3, 32, 2.5, "all"):
                reference = phi * np.exp(-1j * np.angle(phi[np.argmax(abs(phi))]))
            inner = np.vdot(reference * weight, phi)
            overlap = abs(inner) / np.sqrt(
                np.vdot(reference * weight, reference).real
                * np.vdot(phi * weight, phi).real
            )
            phi *= np.exp(-1j * np.angle(inner))
            writer.writerow(
                [branch, k, count, order, width, kind, z.real, z.imag, res, overlap]
            )
            if order == 32 and width == 2.5 and kind == "all":
                fields.writerows(
                    (branch, k, count, t, f.real, f.imag) for t, f in zip(theta, phi)
                )
            output.flush()
