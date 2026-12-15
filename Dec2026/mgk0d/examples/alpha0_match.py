"""Match growing reduced roots to the fixed-alpha orbit references in complex frequency."""
import csv
import json
from pathlib import Path
import numpy as np
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar
from mgk0d._orbit_current import passing_electron_current

from paper_paths import DATA

data = DATA

def rows(name):
    with (data / name).open() as f:
        return list(csv.DictReader(f))

cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["physical"]["binormalWavenumber"] *= .30
cfg["geometry"].update(model="s-alpha", alpha=0.)
cfg["model"].update(mirrorConvention="physical", bparallel=False)
cfg["solver"].update(frequencyGuess=0j, useGpu=False, eigenBackend="eigs")
tracked = {(r["branch"],float(r["beta_percent"])):complex(float(r["omega"]),float(r["gamma"]))
           for r in rows("alpha0_reduced.csv") if r["status"]=="tracked"}
reference = {}
for branch in ["ITG","KBM"]:
    for r in rows(f"alpha0_reference_{branch}.csv"):
        p = float(r["beta_percent"])
        if float(r["residual"]) > 1e-7 or float(r["even"]) < .9 or float(r["overlap"]) < .8:
            continue
        if float(r["gamma"]) <= 0:
            continue
        reference[branch,p] = complex(float(r["omega"]),float(r["gamma"]))

with (data / "alpha0_matched.csv").open("w") as out:
    writer = csv.writer(out)
    writer.writerow(["beta_percent","branch","omega_1d","gamma_1d","omega_0d","gamma_0d","residual","field_overlap"])
    for i in range(11):
        p = i/5
        beta = p/100
        if i < 2:
            cfg["physical"]["electronBeta"] = beta
            cfg["model"]["aparallel"] = bool(beta)
            _, norm, _ = build_config(cfg)
            model = MillerApar(norm,width=2.5,n=48,count=3)
            if beta:
                model.orbit_current = passing_electron_current(norm,model)
                drift, drive, stream, vpar, weight = model.passing[1]
                model.passing[1] = drift,drive,stream,np.zeros_like(vpar),weight
                vacuum = model.base[model.apar,model.apar].copy()
        elif beta:
            model.base[model.apar,model.apar] = vacuum/i
            model.beta = beta
        for branch in ["ITG","KBM"]:
            key = branch,p
            if key not in reference:
                continue
            ref = reference[key]
            if key not in tracked:
                writer.writerow([p,branch,ref.real,ref.imag,"","","",""])
                continue
            z,v,res = model.solve(tracked[key])
            choices = [(z,res,1.)]
            try:
                other,u,e = model.solve(ref)
                overlap = abs(np.vdot(v,u))
                if overlap >= .85 and e <= 1e-7:
                    choices.append((other,e,overlap))
            except ValueError:
                pass
            z,res,overlap = min(choices,key=lambda item:abs(item[0]-ref))
            writer.writerow([p,branch,ref.real,ref.imag,z.real,z.imag,res,overlap])
        out.flush()
