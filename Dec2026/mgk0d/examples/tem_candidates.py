"""Resolve nearby growing, even-potential electron-direction modes on the CBC grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs
from mgk.internal import orbit
from mgk.internal.configuration import build_config
from mgk.internal.eigensolver import _candidate_diagnostics, apply_mass
from mgk0d._model import MillerApar

def orbit_roots(cfg, shift):
    system, _ = orbit.assemble_orbit_grouped_system(
        cfg, cfg.numBouncePoints, orbit.resolve_kinetic_species(cfg)
    )
    solver = orbit.GroupedOrbitShiftSolver(system, shift, "double")
    def action(x):
        return solver.solve(apply_mass(x,solver.nf))
    n=solver.num_unknowns
    op=LinearOperator((n,n),matvec=action,dtype=np.complex128)
    rng=np.random.default_rng(129)
    values,vectors=eigs(op,k=4,ncv=20,tol=1e-9,v0=rng.normal(size=n)+1j*rng.normal(size=n))
    for i,value in enumerate(values):
        z=shift+1/value
        v=vectors[:,i]
        phi=v[-solver.nf:]
        even=np.linalg.norm((phi+phi[::-1])/2)**2/np.linalg.norm(phi)**2
        res=_candidate_diagnostics(solver,shift,z,v).eigenResidual
        yield shift,z,res,even

def reduced_roots(cfg,k,seed,previous):
    model=MillerApar(cfg,width=2.5,n=32,count=3)
    starts=[seed,*previous]
    starts += [k*a+1j*b for a in [1.35,1.65,1.9,2.15]
               for b in [min(.12,k*.7),max(.10,seed.imag*1.25)]]
    for guess in starts:
        try:
            z,_,res=model.solve(guess)
        except ValueError:
            continue
        yield guess,z,res,1.

def main():
    a=argparse.ArgumentParser();a.add_argument("model",choices=["MGK1D","MGK0D"]);a.add_argument("data",type=Path);args=a.parse_args()
    cfg=json.loads((args.data/"cbc_input.json").read_text())["config"]
    cfg["species"]["items"]=[cfg["species"]["items"]]
    cfg["model"].update(mirrorConvention="physical",aparallel=False,bparallel=False)
    cfg["solver"].update(useGpu=False,eigenBackend="eigs",frequencyGuess=0j,blockPrecision="double")
    if args.model == "MGK1D":
        cfg["grid"].update(numTheta=193, thetaMin=-20*np.pi, thetaMax=20*np.pi)
    scale=cfg["physical"]["binormalWavenumber"]
    old=list(csv.DictReader((args.data/"paper_ref_v2.csv").open()))
    previous=[]
    with (args.data/("tem_candidates_"+args.model+".csv")).open("w") as out:
        writer=csv.writer(out);writer.writerow(["ky","seed_re","seed_im","omega","gamma","residual","even_fraction"])
        for r in old:
            if r["case"]!="TEM":continue
            k=float(r["ky"]);cfg["physical"]["binormalWavenumber"]=k*scale
            _,norm,_=build_config(cfg)
            if args.model == "MGK1D":
                theta = orbit.build_theta_operators(norm).theta
                assert theta.size == 193 and np.allclose(theta[[0,-1]], [-20*np.pi,20*np.pi])
            seed=complex(float(r["omega"]),float(r["gamma"]))
            rows=orbit_roots(norm,seed+.015+.025j) if args.model=="MGK1D" else reduced_roots(norm,k,seed,previous)
            accepted=[]
            for guess,z,res,even in rows:
                if res>1e-7 or even<.95 or z.real<=0 or z.imag<1e-4:continue
                if any(abs(z-other)<1e-5 for other in accepted):continue
                accepted.append(z);writer.writerow([k,guess.real,guess.imag,z.real,z.imag,res,even])
            if not accepted:raise RuntimeError(f"No even growing root at {k}")
            previous=sorted(accepted,key=lambda z:z.imag,reverse=True)[:3]
            out.flush()
if __name__=="__main__":main()
