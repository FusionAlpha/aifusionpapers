# Reproducibility notes

## Artifact types

| Type | Meaning | Location |
|---|---|---|
| Manuscript | Compiled PDF | `Dec2026/<study>/<study>261215.pdf` (`mgk0d` at `paper/article.pdf`) |
| TeX source | Editable manuscript | `Dec2026/<study>/*.tex` or `TeX/` · `paper/` |
| Solver | Core numerical code | See "entry point" table below |
| Figures | PDF + PNG copies | `Fig/` · `figures/` · `outputs/` · `figures_v3/` |
| Data | CSV / JSON / TXT | `data/` · `plot-data/` · `results_summary*.txt` |
| Caches | Intermediate results, not authoritative | `*.pkl` · `__pycache__/` · `solver_run_*/` |

> For reproduction, use `results_summary*.txt` and `data/` as the numeric baseline; `*.pkl` and `__pycache__` are runtime caches and are not results.

## Entry points by study

| Code | Entry point | Dependency hints |
|---|---|---|
| `gssolution` | `gs_unified_solver.py` | Python; `solver_run_*/run_output.txt` is a sample run log |
| `stellaxis` | `run_paper_pipeline_v4_replot.py` | Python; `outputs/paper_results_summary_v4.txt` |
| `gpdfnew` | `run_local_benchmarks_v3_plotfix.py` | Python; `figures/` |
| `neonew` | `reproduction/run.sh` | Fortran; `cases.f90` `reference.f90` `rotation.f90` `scan.f90` |
| `mgk0d` | `pyproject.toml` → `examples/solve_one.py` | Python 3.13; `_cuda.py` / `_openmp.cpp` are optional acceleration backends |
| `gammxh` | `mxh_gam_egam_paper.py` | Python; `gam_mxh_results.txt` |
| `rzonalf` | `rzf_mxh_paper_suite.py` | Python; `rzf_mxh_results.txt` |
| `stoxb1d` | `oxb_solver.py` + `generate_paper_figures.py` | Python; `results_summary_v3.txt` |
| `fastvde` | `Code.zip` | Unzip before running; `TeX/inputs/xpoint_target_currents.csv` |
| `mh2dfrc` | `frc_paper_revision_v3_plotfix.py` | Python; `frc_simulation_report_v3.txt` |

## Quick start

```bash
# neonew: Fortran reproduction script
cd Dec2026/neonew/reproduction
bash run.sh

# mgk0d: Python package + example
cd Dec2026/mgk0d
python -m pip install -e .
python examples/solve_one.py

# stoxb1d: solve first, then plot
cd Dec2026/stoxb1d
python oxb_solver.py
python generate_paper_figures.py
```

## Environment notes

- Python code was generated on 3.13; other versions have not been verified individually.
- `mgk0d` CUDA / OpenMP backends are optional; the CPU path is provided by `build_cpu.py`.
- `neonew` needs a Fortran compiler; `reproduction/NOTICES.txt` records provenance and dependency notes.
- `fastvde` code is packaged as a zip and must be extracted first.
- `solver_run_*/mpl/fontlist-v3.11.0.json` is a Matplotlib font cache and can be safely ignored.
- `__pycache__/` and `.pyc` files are kept in the repository as generated files; they do not affect reproduction.

## Verification priority

For external checking, the following order is recommended:

1. `mgk0d` — explicit error numbers with a benchmark-code (`MGK1D`) comparison.
2. `neonew` — NEO comparison and a complete Fortran reproduction script.
3. `gssolution` — derivation checkable equation by equation, plus field-line tracing cross-check.
4. `stoxb1d` / `gammxh` / `rzonalf` — complete plotting scripts; numerical trends can be rechecked.
5. `mh2dfrc` — grid-sensitive; conclusions require the most caution.

## Known incompleteness

- Not every study has its own `README`; entry points are inferred from filenames and result summaries.
- Some plotting scripts sit at the study root, others in `outputs/` or `figures_v3/`; paths are not unified.
- This repository prioritizes preserving original artifacts; no destructive restructuring of study directories was performed.
