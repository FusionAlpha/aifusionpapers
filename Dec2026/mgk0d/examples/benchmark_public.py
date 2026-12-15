"""Paired branch scans. Run in the server mgk0d project root with mgk on PYTHONPATH."""

import argparse, csv, json
from pathlib import Path
from time import perf_counter
import numpy as np
from mgk0d import solve, solve_ky
import mgk
from scipy.constants import elementary_charge

args = argparse.ArgumentParser()
args.add_argument("method", choices=["full", "fast"])
args.add_argument("source")
args.add_argument("seeds")
args.add_argument("out")
a = args.parse_args()
cfg = json.loads(Path(a.source).read_text())["config"]
p = cfg["physical"]
kyr = p["binormalWavenumber"]
unit = (
    np.sqrt(p["ionTemperature"] * elementary_charge / p["ionMass"]) / p["majorRadius"]
)
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["model"].update(mirrorConvention="physical", aparallel=False, bparallel=False)
cfg["solver"].update(
    useGpu=a.method == "fast",
    modeSelection="nearest",
    blockPrecision="double",
    eigenBackend="gpu_arnoldi" if a.method == "fast" else "eigs",
    eigenTolerance=1e-8,
    eigenSubspaceDimension=24,
    enableGpuResultCache=False,
    singleShiftTimeLimit=60,
)
cfg["reduced"] = dict(
    basisCount=3,
    quadratureOrder=32,
    width=2.5,
    precision="single" if a.method == "fast" else "double",
)
seeds = list(csv.DictReader(open(a.seeds)))
f = open(a.out, "w")
out = csv.writer(f)
out.writerow(
    [
        "case",
        "ky",
        "rep",
        "omega",
        "gamma",
        "residual",
        "point_ms",
        "sweep_ms",
        "construction_ms",
        "solve_ms",
        "calls",
        "anchor",
        "overlap",
    ]
)


def write(case, ky, rep, r, ms, overlap=np.nan, total=np.nan, anchor=False):
    out.writerow(
        [
            case,
            ky,
            rep,
            r.omega.real,
            r.omega.imag,
            r.get("eigenResidual", r.get("residual")),
            ms,
            total,
            r.get("timing", {}).get("construction", np.nan) * 1000,
            r.get("timing", {}).get("solve", np.nan) * 1000,
            r.get("matrixEvaluations", 0),
            anchor,
            overlap,
        ]
    )
    f.flush()


for label in (
    ["ITG", "TEM"] if a.method == "full" else ["ITG", "TEM", "Miller ITG", "Miller TEM"]
):
    branch = label.split()[-1]
    shaped = label.startswith("Miller")
    cfg["geometry"].update(
        model="miller" if shaped else "s-alpha",
        elongation=1.5 if shaped else 1.0,
        triangularity=0.3 if shaped else 0.0,
        alpha=0.0,
    )
    p["electronBeta"] = 0.01 if shaped else 0.0
    cfg["model"]["aparallel"] = shaped
    rr = sorted(
        [r for r in seeds if r["branch"] == branch], key=lambda r: float(r["ky_rhos"])
    )
    if not rr:
        continue
    grid = (
        np.arange(28, 33) / 100
        if shaped
        else np.array([float(r["ky_rhos"]) for r in rr])
    )
    anchor = int(np.argmin(abs(grid - (0.3 if shaped or branch == "ITG" else 1))))
    if a.method == "full":
        for r, k in zip(rr, grid):
            p["binormalWavenumber"] = k * kyr
            cfg["solver"]["frequencyGuess"] = (
                complex(float(r["omega_r"]), float(r["gamma"])) * unit
            )
            reduced = solve(cfg)
            try:
                start = perf_counter()
                ref = mgk.solve(
                    {key: value for key, value in cfg.items() if key != "reduced"}
                )
                dt = 1000 * (perf_counter() - start)
            except (ValueError, TimeoutError, RuntimeError) as exc:
                print(label, k, str(exc), flush=True)
                continue
            w = np.gradient(ref.theta) * (1 + 0.18 * np.cos(ref.theta))
            phi = np.interp(ref.theta, reduced.theta, reduced.phi)
            ov = abs(np.vdot(w * ref.phi, phi)) / np.sqrt(
                np.dot(w, abs(ref.phi) ** 2) * np.dot(w, abs(phi) ** 2)
            )
            write(label, k, 0, ref, dt, ov)
    else:
        seed = (
            complex(float(rr[anchor]["omega_r"]), float(rr[anchor]["gamma"]))
            if not shaped
            else (-0.52 + 0.43j if branch == "ITG" else 0.25 + 0.20j)
        )
        cfg["solver"]["frequencyGuess"] = seed * unit
        for rep in range(6):
            start = perf_counter()
            rs = solve_ky(cfg, grid * kyr, anchor=anchor)
            wall = (perf_counter() - start) * 1000
            for i, (k, r) in enumerate(zip(grid, rs)):
                write(
                    label, k, rep, r, r.runtime * 1000, total=wall, anchor=i == anchor
                )
f.close()
