# Results overview: 10 research artifacts

> The following are manuscript-reported results, not peer reviewed. Numbers are traceable to each study's `results_summary*.txt`, `data/`, or plotting scripts.

## Per-study summaries (中文 / English)

Each study directory contains a `SUMMARY.md` with a concise technical-progress-and-results brief in both Chinese and English:

| # | Study | Chinese / English summary |
|---:|---|---|
| 01 | `gssolution` | [SUMMARY.md](../Dec2026/gssolution/SUMMARY.md) |
| 02 | `stellaxis` | [SUMMARY.md](../Dec2026/stellaxis/SUMMARY.md) |
| 03 | `gpdfnew` | [SUMMARY.md](../Dec2026/gpdfnew/SUMMARY.md) |
| 04 | `neonew` | [SUMMARY.md](../Dec2026/neonew/SUMMARY.md) |
| 05 | `mgk0d` | [SUMMARY.md](../Dec2026/mgk0d/SUMMARY.md) |
| 06 | `gammxh` | [SUMMARY.md](../Dec2026/gammxh/SUMMARY.md) |
| 07 | `rzonalf` | [SUMMARY.md](../Dec2026/rzonalf/SUMMARY.md) |
| 08 | `stoxb1d` | [SUMMARY.md](../Dec2026/stoxb1d/SUMMARY.md) |
| 09 | `fastvde` | [SUMMARY.md](../Dec2026/fastvde/SUMMARY.md) |
| 10 | `mh2dfrc` | [SUMMARY.md](../Dec2026/mh2dfrc/SUMMARY.md) |

## Summary table

| # | Code | Area | Method | Main reported result | Explicitly stated limitation |
|---:|---|---|---|---|---|
| 01 | `gssolution` | Equilibria & geometry | Analytic | 5D Laplacian mapping + special functions at discrete separation constants build a generalized Grad–Shafranov solution family; fits X-point and zero-edge-current boundaries | Residual does not equal boundary accuracy; cross-check with field-line tracing required |
| 02 | `stellaxis` | Equilibria & geometry | Analytic + numerical | Near-axis spectral theory gives distinct radial scalings for second- vs third-order symmetry breaking | The second-order-favored design loses its advantage at finite radius due to higher-order harmonics |
| 03 | `gpdfnew` | Kinetic & transport | Numerical algorithm | Adaptive poles + least-squares rational approximation turn non-Maxwellian dispersion relations into a matrix eigenvalue problem | Recovery accuracy limited for sharp-cutoff distributions and noisy sampling |
| 04 | `neonew` | Kinetic & transport | Numerical algorithm | Higher moments eliminated but retained in their effect on lower moments; compared with NEO on 216 flux surfaces; refining higher moments reverses carbon momentum transport into agreement | Relies on synthetic profiles and a rotating DIII-D profile |
| 05 | `mgk0d` | Kinetic & transport | Reduced model | Cross-Wigner projection; 5.8% median growth-rate error vs MGK1D in a circular tokamak | Opposite elongation trend to MGK1D in shaped plasmas |
| 06 | `gammxh` | Shaping, oscillations & flows | Analytic + numerical | Triangularity and the Shafranov-shift gradient interfere constructively or destructively in the second harmonic of geodesic curvature | Uses a reduced kinetic model |
| 07 | `rzonalf` | Shaping, oscillations & flows | Analytic + orbit integrals | Positive triangularity gives a larger long-wavelength response; negative triangularity a larger short-wavelength one | Finite-wavelength interpretation as a residual requires specifying the initial particle distribution |
| 08 | `stoxb1d` | Waves, stability & dynamics | Numerical | Edge field rotation shifts the preferred O-X-B launch polarization even with fixed local cutoff conditions | Cold-plasma resonant absorption estimates coupling, not deposited power |
| 09 | `fastvde` | Waves, stability & dynamics | Reduced model | Deformable plasma model jointly optimizes passive ring positions and divertor coil currents | Grid refinement can change design ranking when coils are readjusted to hold the X-point |
| 10 | `mh2dfrc` | Waves, stability & dynamics | 2.5D MHD | Two-temperature MHD follows merging and magnetic compression; in one case ~58% of peak instantaneous fusion power comes from outside the core | Grid-sensitive; sustained confinement not established |

## 01 · gssolution

A new analytic solution family for the generalized Grad–Shafranov equation. A 5D Laplacian mapping provides the skeleton; special functions evaluated at discrete separation constants are combined into building blocks that fit shaped boundaries, including X-points and zero edge current. Beyond the equation residual, field-line tracing independently checks boundary accuracy.

- Manuscript: `Dec2026/gssolution/gssolution261215.pdf`
- Code: `Dec2026/gssolution/gs_unified_solver.py` · TeX chapters in `TeX/`

## 02 · stellaxis

Near-axis spectral theory relates small departures from magnetic symmetry to effective ripple, predicting different radial scalings depending on whether second- or third-order symmetry breaking dominates. A 3D vacuum calculation shows the design favored by second-order theory loses its advantage at finite radius, traced to higher-order magnetic field harmonics.

- Manuscript: `Dec2026/stellaxis/stellnearaxis261215.pdf`
- Figures and data: `Dec2026/stellaxis/outputs/`

## 03 · gpdfnew

Wave frequency and damping for non-Maxwellian velocity distributions. Adaptive pole selection and least-squares fitting turn the dispersion relation into a matrix eigenvalue problem. Separate tests cover sharp-cutoff distributions and the limits on damped-wave recovery imposed by noisy sampling.

- Manuscript: `Dec2026/gpdfnew/gpdfnew261215.pdf`
- Benchmark: `Dec2026/gpdfnew/run_local_benchmarks_v3_plotfix.py`

## 04 · neonew

A fast multifidelity moment solver for multispecies neoclassical transport: higher moments are eliminated while their influence on the lower moments is retained. Accuracy and compute time are compared with NEO on 216 flux surfaces. In a rotating DIII-D profile, refining only the higher moments reverses the direction of carbon momentum transport and brings it into agreement with NEO.

- Manuscript: `Dec2026/neonew/neonew261215.pdf`
- Reproduce: `Dec2026/neonew/reproduction/run.sh`

## 05 · mgk0d

A reduced linear gyrokinetic eigensolver based on cross-Wigner projection: a small set of field functions, each pair sampling a different range of parallel wave numbers while sharing velocity integrals. In a circular tokamak benchmark the median growth-rate error relative to MGK1D is 5.8%; in shaped plasmas the two models predict opposite trends with elongation.

- Manuscript: `Dec2026/mgk0d/paper/article.pdf`
- Package: `Dec2026/mgk0d/mgk0d/` · benchmarks: `Dec2026/mgk0d/examples/` · data: `Dec2026/mgk0d/data/`

## 06 · gammxh

GAMs and EGAMs in Miller extended harmonic geometry. Triangularity and the radial gradient of the Shafranov shift can reinforce or cancel each other in the second harmonic of geodesic curvature, changing damping rates and excitation thresholds.

- Manuscript: `Dec2026/gammxh/gammxh261215.pdf`
- Script: `Dec2026/gammxh/mxh_gam_egam_paper.py`

## 07 · rzonalf

Collisionless residual zonal flows at arbitrary radial wavelengths. Analytic expansions combined with particle orbit integrals show positive triangularity gives a larger response at long wavelengths, negative triangularity at short wavelengths. Interpreting the finite-wavelength result as a residual from an initial perturbation requires specifying the initial particle distribution.

- Manuscript: `Dec2026/rzonalf/rezonalflow261215.pdf`
- Script: `Dec2026/rzonalf/rzf_mxh_paper_suite.py`

## 08 · stoxb1d

A 1D spectral full-wave model of O-X-B coupling in high-β spherical tokamaks. Changing how the magnetic field rotates across the edge shifts the preferred launch polarization even when local conditions at the cutoff are fixed. Coupling is estimated by cold-plasma resonant absorption, not equal to deposited heating power.

- Manuscript: `Dec2026/stoxb1d/stoxb1d261215.pdf`
- Solver: `Dec2026/stoxb1d/oxb_solver.py` · figures: `generate_paper_figures.py`

## 09 · fastvde

A fast deformable plasma model for tokamak vertical stability: total current is fixed while current is allowed to redistribute during a displacement. The response is used to jointly optimize passive conducting ring positions and divertor coil currents, with selected designs checked against the full model. Grid refinement can change the design ranking when coils are readjusted to maintain the X-point.

- Manuscript: `Dec2026/fastvde/fastvde261215.pdf`
- Code: `Dec2026/fastvde/Code.zip` · TeX: `Dec2026/fastvde/TeX/`

## 10 · mh2dfrc

Two-temperature MHD simulation of two field-reversed configurations colliding, merging, and undergoing magnetic compression. Fusion power is separated between the closed-flux core and the surrounding open-field plasma; in one case about 58% of peak instantaneous fusion power comes from outside the core. Results are grid-sensitive and do not establish sustained confinement.

- Manuscript: `Dec2026/mh2dfrc/frc2dfeasibility261215.pdf`
- Script: `Dec2026/mh2dfrc/frc_paper_revision_v3_plotfix.py`

## Cross-cutting observations

1. **Quantitatively verifiable artifacts** (`mgk0d`, `neonew`) report explicit error numbers and are easiest to audit externally.
2. **Boundary findings are equally valuable** (`stellaxis`, `mgk0d`, `mh2dfrc`): model failure regions are written down, not just favorable results.
3. **Artifact completeness exceeds the manuscript alone**: TeX sources, plotting scripts, data tables, and result summaries are kept together so numbers are traceable.
4. **Speed is not the only metric**: without human spot-checks and feedback, a one-week output would not be credible. The workflow's quality gates are the precondition for acceleration.
