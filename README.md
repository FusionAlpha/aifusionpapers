# AIFusionPapers | Can AI do fusion physics research?

**Ten manuscripts, their source code, and the calculations behind them** · December 2026 · First research snapshot

At one plasma shape, two models predict almost exactly the same growth rate for an instability. Stretch the plasma vertically, and one model predicts faster growth while the other predicts slower growth. Both curves are in [the archive](mgk0d/data/miller_shape_scan.csv). Which part of the approximation changed the answer?

That is the kind of question we want readers to be able to ask of AI-generated research.

## The experiment

We gave generative AI systems research directions in fusion physics. We wanted to see how far they could get in **proposing a physical model, developing an algorithm, or identifying a physical effect**. The tasks ranged from finding analytic equilibria to simulating two merging plasmas. We chose problems broad enough to test different research skills, but narrow enough that a specialist could inspect an important result without rebuilding an entire fusion research program.

The target for each project was a paper of the standard expected by a mainstream research journal. **Whether any particular manuscript meets that standard is an open question.**

- **Human role:** selecting the research directions, preliminary reading, and spot checks.
- **AI role:** developing the analyses and writing the research code and LaTeX manuscripts. The declarations in the individual papers describe AI use. Existing scientific software and external inputs are identified in the relevant projects.
- **What is preserved:** the ten manuscripts as they stood at this stage, including their limitations and unresolved discrepancies. We have not revised the papers in response to subsequent review. The archive does not include prompting histories or a controlled comparison of AI systems.

> **Research status:** These are unreviewed working manuscripts. Their derivations, claims of novelty, numerical results, and references have not been comprehensively verified. The studies below report what the manuscripts found, not independently established results. This collection cannot be used to estimate an AI success rate.

## Where to start

| If you want to examine… | Start with… | What to look for |
| --- | --- | --- |
| A proposed physical model | [MGK0D](mgk0d/) | Figure 5: agreement at one shape, opposite trends as the shape changes |
| A numerical algorithm | [Multispecies transport](neonew/) | Figure 7: terms absent from a flux formula can reverse the predicted flux |
| A candidate physical mechanism | [Stellarator ripple](stellaxis/) | Figures 4–5: why a better near-axis objective can give a worse result at finite radius |

## The ten manuscripts

### Equilibria and magnetic geometry

#### 01 · [A new family of fast analytic solutions to the generalized Grad–Shafranov equation](gssolution/gssolution261215.pdf)

Can an analytic equilibrium accommodate both a shaped plasma boundary and a current density that vanishes at the edge? The paper constructs basis functions using a five-dimensional Laplacian mapping and discrete special-function solutions. It fits boundaries with and without X-points and traces the resulting separatrices. The examples distinguish how accurately a solution satisfies the differential equation from how closely its boundary matches the target.

[Project](gssolution/) · [LaTeX](gssolution/gssolution261215.tex) · [Solver](gssolution/gs_unified_solver.py)

#### 02 · [Near-axis spectral theory of effective ripple in quasisymmetric stellarators](stellaxis/stellnearaxis261215.pdf)

Which small departures from magnetic symmetry matter most for particle transport? The analysis predicts two radial scalings for effective ripple, *r*<sup>7/3</sup> and *r*<sup>11/3</sup>, depending on which order of symmetry breaking dominates. In a three-dimensional vacuum example, the design favored by the second-order theory loses its advantage at finite radius. A spectral decomposition helps explain why.

[Project](stellaxis/) · [LaTeX](stellaxis/stellnearaxis261215.tex) · [Numerical results](stellaxis/outputs/paper_results_summary_v4.txt)

### Kinetic theory and transport algorithms

#### 03 · [Adaptive Rational Approximation for Generalized Plasma Dispersion Functions and Matrix-Eigenvalue Dispersion Solvers](gpdfnew/gpdfnew261215.pdf)

How can we calculate wave frequencies and damping when the particle velocity distribution is far from Maxwellian? The study combines adaptive pole selection, least-squares reconstruction, and a matrix eigenvalue formulation. It also treats sharp cutoffs and tests how far a fit to synthetic noisy data can be continued into the damped half-plane. Candidate eigenvalues still need to be checked against the original dispersion relation.

[Project](gpdfnew/) · [LaTeX](gpdfnew/gpdfnew261215.tex) · [Benchmarks](gpdfnew/run_local_benchmarks_v3_plotfix.py)

#### 04 · [A fast multifidelity moment solver for multispecies neoclassical transport](neonew/neonew261215.pdf)

The solver eliminates higher Legendre moments while retaining their feedback on the lower moments that determine transport. The study compares several levels of approximation with NEO on 216 synthetic magnetic surfaces. In a separate rotating DIII-D case, refining the energy representation of just the higher moments reverses the predicted direction of carbon momentum transport. The comparison is with a reference calculation, not a direct measurement.

[Project](neonew/) · [LaTeX](neonew/neonew261215.tex) · [Reproduction guide](neonew/reproduction/REPRODUCE.txt) · [Third-party notices](neonew/reproduction/NOTICES.txt)

#### 05 · [A fast reduced linear gyrokinetic eigensolver based on cross-Wigner projection](mgk0d/mgk0d261214.pdf)

Can a handful of field functions capture a drift-wave instability? MGK0D lets different pairs of functions sample different parallel wave numbers while sharing the costly velocity integrals. It reports a median growth-rate error of 5.8% against orbit-resolved MGK1D in a circular benchmark. A separate shaped-plasma test reveals the disagreement about elongation that opens this page.

[Project](mgk0d/) · [LaTeX](mgk0d/paper/main.tex) · [Examples](mgk0d/examples/README.md) · [Figure data](mgk0d/data/README.md)

### Plasma shaping, oscillations, and flows

#### 06 · [Geodesic acoustic modes and EGAMs in Miller extended harmonic tokamak geometry](gammxh/gammxh261215.pdf)

The paper asks how plasma shape changes the damping of geodesic acoustic modes and their excitation by energetic particles. In its reduced model, triangularity and the radial variation of the magnetic-axis shift can reinforce or cancel each other in the second harmonic. The study also isolates the contribution of the energetic-particle birth-energy cutoff. The kinetic closure assumes deeply passing particles and neglects finite orbit width.

[Project](gammxh/) · [LaTeX](gammxh/gammxh261215.tex) · [Numerical results](gammxh/gam_mxh_results.txt)

#### 07 · [Collisionless residual zonal flows at arbitrary radial wavelengths in Miller extended harmonic tokamak geometry](rzonalf/rezonalflow261215.pdf)

Does a shape that supports a larger zonal-flow response at long wavelengths retain that advantage at short wavelengths? The study combines analytic expansions, orbit integrals, and an interpolation formula. It reports a reversal in the ordering of positive and negative triangularity as the radial wavelength decreases. At finite wavelength, interpreting this shielding response as an initial-value residual requires specifying the initial particle perturbation.

[Project](rzonalf/) · [LaTeX](rzonalf/rezonalflow261215.tex) · [Numerical results](rzonalf/rzf_mxh_results.txt)

### Wave heating, stability, and plasma dynamics

#### 08 · [Efficient 1D spectral full-wave modeling of O-X-B coupling in high-β spherical tokamaks: Effects of steep pedestals and nonlocal magnetic shear](stoxb1d/stoxb1d261215.pdf)

How much of the edge magnetic field must be known to choose the launch polarization of a microwave beam? A spectral full-wave solver resolves the upper hybrid resonance. In the cases studied, changing the magnetic-field rotation farther out in the plasma edge affects the preferred polarization even when local cutoff parameters are fixed. Cold-plasma resonant absorption serves as a proxy for electron Bernstein wave coupling, not a prediction of deposited heating power.

[Project](stoxb1d/) · [LaTeX](stoxb1d/stoxb1d261215.tex) · [Solver](stoxb1d/oxb_solver.py) · [Numerical results](stoxb1d/results_summary_v3.txt)

#### 09 · [A fast deformable plasma model for tokamak vertical stability](fastvde/fastvde261215.pdf)

Moving a passive conducting ring changes its electrical coupling to the plasma. Adjusting a divertor coil can also move the plasma equilibrium. This study uses a reduced, deformable plasma response to optimize both together. It checks selected designs with the full model and asks whether their ranking survives grid refinement. The model describes the onset of vertical motion, not the subsequent nonlinear event.

[Project](fastvde/) · [LaTeX](fastvde/TeX/main.tex) · [Code](fastvde/Code/) · [Verification](fastvde/Code/verification/)

#### 10 · [Short-Pulse Fusion Yield Amplification and Confinement Bottlenecks in High-Velocity Colliding-Merging FRCs Under Magnetic Compression: A 2.5D Dual-Temperature MHD Analysis](mh2dfrc/frc2dfeasibility261215.pdf)

When two field-reversed configurations merge and undergo magnetic compression, where does the calculated fusion power come from? The simulation accounts separately for the closed-flux core and the surrounding open-field plasma. In one compression case, more than half the instantaneous power at peak core output comes from outside the core. The results remain sensitive to grid resolution; the short simulation does not establish sustained confinement or reactor feasibility.

[Project](mh2dfrc/) · [LaTeX](mh2dfrc/frc2dfeasibility261215.tex) · [Simulation report](mh2dfrc/frc_simulation_report_v3.txt)

## Inspecting the archive

Each title opens the manuscript PDF. Each **Project** link opens the corresponding directory, which contains the source and supporting files available for that study. The projects have different dependencies and directory layouts. For example, [MGK0D](mgk0d/README.md) separates plotting from solving, and [the neoclassical transport study](neonew/reproduction/REPRODUCE.txt) requires an external GACODE revision for a fresh computation. Use the links above to locate the archived files if an older filename appears in a local instruction.

Redrawing a plot from stored numbers, recomputing those numbers, and testing the physics with an independent method answer different questions. Please say which one you tried. If reporting a discrepancy, include the **project name, equation or figure, inputs, observed result, and expected result**. References to earlier work that changes a novelty claim are equally welcome.

**Project:** [FusionAlpha](https://github.com/FusionAlpha) · **Correspondence:** [huashengxie@gmail.com](mailto:huashengxie@gmail.com)
