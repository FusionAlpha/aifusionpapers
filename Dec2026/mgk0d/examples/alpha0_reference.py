"""Track the orbit-resolved CBC ITG upwards and the growing KBM downwards in beta."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import mgk
from mgk.internal.configuration import build_config

from paper_paths import DATA

data = DATA
branch = sys.argv[1]
cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["physical"]["binormalWavenumber"] *= .30
cfg["geometry"].update(model="s-alpha", alpha=0.)
cfg["model"].update(mirrorConvention="physical", bparallel=False)
cfg["solver"].update(useGpu=False, blockPrecision="double", eigenBackend="eigs",
                     frequencyGuess=0j, eigenTolerance=1e-9, modeSelection="nearest",
                     eigenSubspaceDimension=24)
_, _, scale = build_config(cfg)
past = []
phi_last = None
with (data / f"alpha0_reference_{branch}.csv").open("w") as out:
    writer = csv.writer(out)
    writer.writerow(["beta_percent","branch","omega","gamma","residual","overlap","even","A_over_phi"])
    grid = ([0,.2,.4,.6,.8,1.,1.2,1.4,1.45,1.5,1.55,1.6,1.65,1.7,1.75,1.8,1.85,1.9,1.95,2.]
            if branch == "ITG" else [2.,1.8,1.6,1.4,1.2,1.])
    last_p = None
    step = None
    for p in grid:
        cfg["physical"]["electronBeta"] = p / 100
        cfg["model"]["aparallel"] = bool(p)
        seed = (-.87+.50j if branch == "ITG" else -2.142+1.495j)
        if past:
            seed = past[-1] if len(past)==1 else past[-1]+(past[-1]-past[-2])*(p-last_p)/step
            if branch == "KBM" and len(past)==1:
                seed += -.25-.20j
        cfg["solver"]["frequencyGuess"] = complex(seed.real,max(.01,seed.imag))*scale.frequency
        result = mgk.solve(cfg)
        phi = np.asarray(result.phi)
        phi = phi/np.linalg.norm(phi)
        overlap = abs(np.vdot(phi_last,phi)) if phi_last is not None else np.nan
        z = result.omega
        even = np.linalg.norm(phi+phi[::-1])**2/4
        writer.writerow([p,branch,z.real,z.imag,result.eigenResidual,overlap,even,
                         np.linalg.norm(result.aparallel)/np.linalg.norm(result.phi) if p else 0])
        out.flush()
        if even < .9 or overlap < .8 or z.imag <= 0:
            break
        phi_last = phi
        if last_p is not None:
            step = p-last_p
        last_p = p
        past.append(z)
