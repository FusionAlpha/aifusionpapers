"""Solve the Fig. 2 ion-direction mode at ky*rho_s=0.30 with the public CPU API."""
import json
from math import sqrt
from scipy.constants import elementary_charge
from mgk0d import solve
from paper_paths import DATA

cfg = json.loads((DATA / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["model"].update(mirrorConvention="physical", aparallel=False, bparallel=False)
p = cfg["physical"]
p["binormalWavenumber"] *= 0.30
frequency_unit = sqrt(p["ionTemperature"] * elementary_charge / p["ionMass"]) / p["majorRadius"]
cfg["solver"].update(useGpu=False, eigenBackend="eigs", frequencyGuess=(-0.89 + 0.52j)*frequency_unit)
cfg["reduced"] = dict(basisCount=3, quadratureOrder=32, width=2.5)
result = solve(cfg)
print(f"omega R0/vti = {result.omega:.8f}, residual = {result.residual:.3g}")
