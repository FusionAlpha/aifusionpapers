"""Archived CGYRO CBC input, physical mirror in MGK0D; separate electron controls."""

import csv
import json
from pathlib import Path
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar

from paper_paths import DATA

data = DATA
with (data / "closure_controls.csv").open("w") as out:
    w = csv.writer(out)
    w.writerow(["case", "ky", "basis", "order", "omega", "gamma", "residual"])
    cfg = json.loads((data / "adiabatic_input.json").read_text())
    cfg["model"]["mirrorConvention"] = "physical"
    cfg["solver"]["frequencyGuess"] = 0j
    cfg["species"] = {
        "enabled": True,
        "items": [{"kind": "electron", "kinetic": False, "temperature": 1000.0}],
    }
    base = cfg["physical"]["binormalWavenumber"] / 0.3
    for i in range(1, 12):
        k = i * 0.05
        cfg["physical"]["binormalWavenumber"] = base * k
        _, norm, _ = build_config(cfg)
        model = MillerApar(norm, width=2.5, n=32, count=3)
        seed = complex(-2.65 * k, 0.27 * min(k / 0.3, 1))
        try:
            z, _, res = model.solve(seed)
        except ValueError:
            z, res = complex("nan+nanj"), float("nan")
        w.writerow(["external CBC", k, 3, 32, z.real, z.imag, res])
        out.flush()
    cfg = json.loads((data / "cbc_input.json").read_text())["config"]
    cfg["physical"]["binormalWavenumber"] *= 0.3
    cfg["model"]["mirrorConvention"] = "physical"
    cfg["solver"].update(frequencyGuess=0j, eigenBackend="eigs", useGpu=False)
    cfg["species"]["items"] = [cfg["species"]["items"]]
    for closure in ["all", "trapped only", "adiabatic"]:
        cfg["model"]["electronClosure"] = (
            "adiabatic" if closure == "adiabatic" else "kinetic"
        )
        cfg["species"]["items"][0]["kinetic"] = closure != "adiabatic"
        _, norm, _ = build_config(cfg)
        model = MillerApar(norm, width=2.5, n=32, count=5)
        if closure == "trapped only":
            model.passing = model.passing[:1]
        for branch, seed in [("ITG", -0.88 + 0.50j), ("TEM", 0.48 + 0.19j)]:
            if closure == "adiabatic" and branch == "TEM":
                continue
            try:
                z, _, res = model.solve(seed)
            except ValueError:
                z, res = complex("nan+nanj"), float("nan")
            w.writerow([closure + " " + branch, 0.3, 5, 32, z.real, z.imag, res])
            out.flush()
