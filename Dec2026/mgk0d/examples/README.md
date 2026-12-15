# Reproduce the paper calculations

Run these commands at the repository root after installing MGK0D. For numerical recomputation, make a working copy of the reference data first. Most drivers write their output CSVs as they run. The environment variable below directs them and the plotting script to the working copy.

```bash
mkdir -p results
cp -R data results/paper-data
export MGK0D_DATA="$PWD/results/paper-data"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

**Fig. 1 — adiabatic Cyclone benchmark**

```bash
python examples/closure_benchmark.py
python examples/adiabatic_profile.py
```

The first driver computes the adiabatic ion spectrum and electron-closure controls. The second reconstructs the ion-mode potential at 0.30 on the supplied MGK1D field grid and aligns its global phase. CGYRO and the reference MGK1D spectrum and profile are supplied in CSV form.

**Fig. 2 — kinetic-electron ITG and TEM**

```bash
python examples/solve_one.py
python examples/tem_candidates.py MGK0D "$MGK0D_DATA"
python examples/qualikiz_comparison.py
```

The first command is a quick CPU single-root test. The second computes the 19-point TEM grid using multiple seeds in the three-function, order-32 model. The third pairs results by wave number and propagation sign and prints the frequency and growth-rate error statistics. The MGK1D ITG and TEM spectra, the GPU continuation outputs and native QuaLiKiz roots used in the paper are supplied. To repeat the full-orbit TEM search or the GPU continuation benchmark:

```bash
python examples/tem_candidates.py MGK1D "$MGK0D_DATA"
python examples/benchmark_public.py fast "$MGK0D_DATA/cbc_input.json" "$MGK0D_DATA/initial_guesses.csv" "$MGK0D_DATA/paper_fast_v2.csv"
python examples/qualikiz_comparison.py
```

The MGK1D TEM calculation uses 193 nodes over ±20π and can be substantially more expensive than the reduced calculation. The GPU benchmark also times the two shaped cases. Its first repetition includes startup; the archived nonanchor GPU statistic is for a warmed process.

**Fig. 3 — complex field profiles**

```bash
python examples/projection_controls.py
```

Computes ITG at 0.30 and TEM at 0.30 and 1.00, including the three- and five-basis order-32 profiles and basis, width and projection controls.

**Fig. 4 — electromagnetic CBC at fixed alpha**

```bash
python examples/alpha0_match.py
```

This recalculates the three-function, order-48 MGK0D modes using the supplied branch seeds and MGK1D references. It replaces the mixed and current blocks of passing electrons with their projected orbit values. The output covers 0–2% in increments of 0.2 percentage points, with KBM values where a growing branch was identified. To recompute the reference first, run `python examples/alpha0_reference.py ITG` and `python examples/alpha0_reference.py KBM`. The ITG continuation uses additional intermediate steps near marginality.

**Fig. 5 — Miller elongation and triangularity**

```bash
python examples/shaping_benchmark.py
```

The paired MGK0D/MGK1D scan varies one shaping parameter at a time about (1.5, 0.3) at electron beta 1%. The reference center roots are read from the supplied CSV. The remaining reference points are recomputed.

After recomputation, run `python examples/plot_paper.py` to plot the working tables. Unset `MGK0D_DATA` to plot the distributed tables again. Additional drivers in this directory reproduce the constant-symbol check, gradient/shear controls and shared velocity-moment timings.
