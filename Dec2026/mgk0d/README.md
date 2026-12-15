# MGK0D

MGK0D computes local linear gyrokinetic eigenfrequencies and field structures in a small Hermite field basis. The passing-particle response uses pairwise cross-Wigner projection. The solver supports collisionless electrostatic and parallel-vector-potential calculations in circular and Miller geometry. Its primary use is continuation of known unstable branches.

**Paper:** [A fast reduced linear gyrokinetic eigensolver based on cross-Wigner projection](paper/article.pdf) · [LaTeX source](paper/main.tex) · [original vector figures](paper/figures/)

## Installation and first solve

Use Python 3.10 or later and Git. The install pins the MGK1D configuration, geometry and orbit routines to a public source revision. Run the following from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[plots]'
python examples/solve_one.py
```

This calculates the Fig. 2 ITG mode at `ky*rho_s=0.30` with three functions, order 32 and a width of 2.5 radians. The real frequency is negative and the growth rate is positive. The public API is `mgk0d.solve(config)` for a single root and `mgk0d.solve_ky(config, ky_grid, anchor=index)` for continuation. Supply a frequency guess in rad/s and a sorted wave-number grid in inverse metres. The returned complex frequency is in units of the ion thermal speed divided by the major radius. The result includes the field-line coordinates, complex potentials, residual and timing.

The default CPU backend uses NumPy/SciPy. With an OpenMP-capable C++17 compiler on Linux, run `python -m mgk0d.build_cpu` and set `reduced.cpuThreads` to a positive integer. For CUDA 12 or 13 install the matching `cuda12` or `cuda13` extra and set `solver.useGpu=True`. The portable distribution includes the C++ and CUDA kernel sources. Single-precision assembly requires OpenMP or CUDA.

## Plot the paper from CSV

Plotting requires only Python, NumPy and Matplotlib. It runs without MGK1D, CUDA, CGYRO or QuaLiKiz.

```bash
python -m pip install 'numpy>=2' 'matplotlib>=3.8'
python examples/plot_paper.py --output results/figures
```

All five regenerated PDFs are written to the output directory. Publication originals are in `paper/figures/`. The [data guide](data/README.md) maps each panel to its inputs and explains the normalizations. The [examples guide](examples/README.md) gives the solver commands for each figure.

## Compile the English manuscript

With pdfLaTeX, REVTeX 4.2 and latexmk installed:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

This produces `paper/main.pdf`. The compiled publication copy is `paper/article.pdf`. All figures referenced by the manuscript are included as PDFs.
