"""Adiabatic ITG at fixed ky and width; vary ion drive and shear independently."""

import csv
import json
from pathlib import Path
import mgk
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar

from paper_paths import DATA

root = DATA
cfg = json.loads((root / "adiabatic_input.json").read_text())
cfg["model"]["mirrorConvention"] = "physical"
cfg["solver"].update(useGpu=False, eigenBackend="eigs", frequencyGuess=0j)
cfg["species"] = {
    "enabled": True,
    "items": [{"kind": "electron", "kinetic": False, "temperature": 1000.0}],
}
with (root / "gradient_shear.csv").open("w") as output:
    w = csv.writer(output)
    w.writerow(
        [
            "R_LTi",
            "shear",
            "red_omega",
            "red_gamma",
            "orbit_omega",
            "orbit_gamma",
            "orbit_residual",
        ]
    )
    for grad, shear in [
        (6.9, 0.8),
        (6, 0.8),
        (7.8, 0.8),
        (6.9, 0.4),
        (6.9, 1.2),
        (6, 0.4),
    ]:
        cfg["physical"]["ionTemperatureGradientLength"] = (
            cfg["physical"]["majorRadius"] / grad
        )
        cfg["geometry"]["magneticShear"] = shear
        _, norm, scale = build_config(cfg)
        model = MillerApar(norm, n=32, count=3, width=2.5)
        z, _, res = model.solve(-0.8 + 0.25j)
        cfg["solver"]["frequencyGuess"] = z * scale.frequency
        orb = mgk.solve(cfg)
        w.writerow(
            [
                grad,
                shear,
                z.real,
                z.imag,
                orb.omega.real,
                orb.omega.imag,
                orb.eigenResidual,
            ]
        )
        output.flush()
