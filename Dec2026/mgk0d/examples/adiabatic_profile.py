"""Evaluate the CBC potential on the MGK1D benchmark grid and align its phase."""
import csv
import json
from pathlib import Path

import numpy as np
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar, basis

from paper_paths import DATA

data = DATA
cfg = json.loads((data/"adiabatic_input.json").read_text())
cfg["model"]["mirrorConvention"] = "physical"
cfg["solver"].update(frequencyGuess=0j,useGpu=False,eigenBackend="eigs")
cfg["species"] = {"enabled":True,"items":[{"kind":"electron","kinetic":False,"temperature":1000.}]}
_,norm,_=build_config(cfg)
model=MillerApar(norm,width=2.5,n=32,count=3)
z,v,res=model.solve(-.8+.25j)
r=np.genfromtxt(data/"adiabatic_mgk_profile.csv",delimiter=",",names=True)
theta=r["theta"]
weight=r["field_weight"]
full=r["phi_real"]+1j*r["phi_imag"]
full=full/np.max(abs(full))*np.exp(-1j*np.angle(full[np.argmin(abs(theta))]))
phi=basis(theta/model.width,model.orders)@model.transform@v
phi=phi/np.max(abs(phi))*np.exp(-1j*np.angle(np.vdot(full*weight,phi)))
np.savetxt(data/"adiabatic_mode_comparison.csv",np.c_[theta,phi.real,phi.imag,full.real,full.imag],delimiter=",",header="theta,red_re,red_im,full_re,full_im",comments="")
print(z,res)
