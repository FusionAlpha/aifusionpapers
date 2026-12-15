"""Isolate velocity integration reuse with identical double-precision pole tables."""

import csv
import json
import platform
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from mgk.internal.configuration import build_config
from mgk0d._model import MillerApar

from paper_paths import DATA

data = DATA
cfg = json.loads((data / "cbc_input.json").read_text())["config"]
cfg["physical"]["binormalWavenumber"] *= 0.3
cfg["species"]["items"] = [cfg["species"]["items"]]
cfg["model"].update(mirrorConvention="physical", aparallel=False)
cfg["solver"].update(useGpu=False, frequencyGuess=0j, eigenBackend="eigs")
_, norm, _ = build_config(cfg)
z = -0.888606 + 0.522107j


def pole_tables(m):
    tables = []
    for drift, drive, stream, vpar, weight in m.passing:
        pole = (z - drift) / stream
        near = abs(pole) < 4
        v = pole[near]
        vals = np.empty(pole.shape + (m.degree + 1,), complex)
        vals[~near] = (1 / (m.fk - pole[~near, None])) @ m.fh
        vals[near, 0] = a = m.plasma(v)
        vals[near, 1] = b = 2 * (1 + v * a)
        for j in range(2, m.degree + 1):
            a, b = b, 2 * v * b - 2 * (j - 1) * a
            vals[near, j] = b
        tables.append((-weight * (z - drive) / stream, vals))
    return tables


def assemble(model, tables, shared):
    out = np.zeros((model.size, model.size), complex)
    for weight, vals in tables:
        if shared:
            moments = np.einsum("tpe,tpeh->th", weight, vals)
        for a, b, _, idx, c in model.pairs:
            if not shared:
                moments = np.einsum("tpe,tpeh->th", weight, vals)
            out[a, b] += np.sum(c * moments[:, idx])
            out[b, a] = out[a, b]
    return out


with (data / "moment_cost.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["basis", "repeat", "shared", "ms", "relative_difference", "machine"])
    for n in [3, 5]:
        model = MillerApar(norm, n=32, count=n, width=2.5)
        tables = pole_tables(model)
        ref = assemble(model, tables, False)
        for rep in range(8):
            for shared in ([True, False] if rep % 2 == 0 else [False, True]):
                t = perf_counter_ns()
                result = assemble(model, tables, shared)
                dt = (perf_counter_ns() - t) / 1e6
                w.writerow(
                    [
                        n,
                        rep,
                        shared,
                        dt,
                        np.linalg.norm(result - ref) / np.linalg.norm(ref),
                        platform.machine(),
                    ]
                )
