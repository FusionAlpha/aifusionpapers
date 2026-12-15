"""Independent Miller scans at fixed beta. Solve each branch outwards from the anchor."""

import csv
import json
from pathlib import Path

import mgk
import numpy as np
from mgk.internal.configuration import build_config
from mgk0d import solve

from paper_paths import DATA

data = DATA
cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["physical"]["binormalWavenumber"] *= 0.3
cfg["physical"]["electronBeta"] = 0.01
cfg["model"].update(mirrorConvention="physical", aparallel=True, bparallel=False)
cfg["solver"].update(
    useGpu=False,
    eigenBackend="eigs",
    frequencyGuess=0j,
    modeSelection="nearest",
    eigenTolerance=1e-8,
    eigenSubspaceDimension=24,
    blockPrecision="double",
)
cfg["geometry"].update(model="miller", elongation=1.5, triangularity=0.3, alpha=0.0)
anchors = list(csv.DictReader((data / "miller_mgk.csv").open()))
with (data / "miller_shape_scan.csv").open("w") as output:
    w = csv.writer(output)
    w.writerow(
        ["axis", "branch", "kappa", "delta", "model", "omega", "gamma", "residual"]
    )
    for branch, red_seed in [("ITG", -0.48 + 0.40j), ("TEM", 0.255 + 0.197j)]:
        row = next(
            r for r in anchors if r["branch"] == branch and float(r["beta"]) == 0.01
        )
        full_seed = complex(float(row["omega"]), float(row["gamma"]))
        for axis, points in [
            ("kappa", [(1.25, 0.3), (1.75, 0.3)]),
            ("delta", [(1.5, 0.1), (1.5, 0.5)]),
        ]:
            for k, d in [(1.5, 0.3)] + points:
                cfg["geometry"].update(elongation=k, triangularity=d)
                unit = build_config(cfg)[2].frequency
                for label, seed in [("MGK0D", red_seed), ("MGK1D", full_seed)]:
                    cfg["solver"]["frequencyGuess"] = seed * unit
                    if label == "MGK1D" and k == 1.5 and d == 0.3:
                        z, res = full_seed, float(row["residual"])
                    else:
                        r = (
                            mgk.solve(cfg)
                            if label == "MGK1D"
                            else solve(
                                dict(
                                    cfg,
                                    reduced=dict(
                                        basisCount=3, quadratureOrder=32, width=2.5
                                    ),
                                )
                            )
                        )
                        z, res = r.omega, r.get("eigenResidual", r.get("residual"))
                    w.writerow([axis, branch, k, d, label, z.real, z.imag, res])
                    output.flush()
