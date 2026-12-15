"""Render the seven paper figures without using the numerical solver."""

import os
from pathlib import Path
from shutil import copyfile

import figures
import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    data = folder / "plot-data"
    output = folder.parent / "redrawn"
    output.mkdir(exist_ok=True)
    os.chdir(output)

    ref = np.genfromtxt(data / "reference.csv", delimiter=",", names=True).reshape(3, 8, 9)
    scan = np.genfromtxt(data / "scan.csv", delimiter=",", names=True)
    scan = scan.reshape(3, len(figures.ORDERS), 3, 8, 9)
    if not np.all(scan["order"] == np.array(figures.ORDERS)[None, :, None, None, None]):
        raise ValueError("Unexpected scan order")
    runs = np.stack([scan[q] for q in figures.QUANTITIES], axis=-1)
    if not np.all(runs == runs[:, :, :1]):
        raise ValueError("Trials disagree")
    values = runs[:, :, 0]
    summary = np.genfromtxt(
        data / "summary.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
    ).reshape(3, len(figures.ORDERS))
    worst = np.stack([summary["E_" + q] for q in figures.QUANTITIES], axis=-1)

    figures.draw_pitch_weights()
    figures.draw_structure()
    figures.plot_signs(ref, values)
    figures.plot_profiles(ref[:, 0], values[:, figures.ORDERS.index(5), 0])
    figures.plot_convergence(worst)
    copyfile(data / "rotation.csv", "rotation.csv")
    profiles, carbon = figures.rotation_data()
    figures.plot_rotation(profiles)
    figures.plot_resolution(profiles, carbon)
    print(f"Seven figures written to {output}")


if __name__ == "__main__":
    main()
