# AIFusionPapers: AI in Fusion Physics Research

## The December 2026 experiment (Dec 09th - Dec 15th)

How far can generative AI take a fusion physics problem if a researcher supplies the initial direction? In this first FusionAlpha experiment, we asked AI systems to develop physical models, devise numerical algorithms, and look for physical effects that might warrant further investigation.

We chose ten problems spanning analytic theory, computational physics, and applications to fusion devices. Each was narrow enough for a specialist to examine the main argument or calculation in detail. Together, they test different aspects of research, from finding an analytic solution to explaining why a numerical prediction changes when a physical approximation is relaxed.

The human researcher selected the topics, read the drafts, and performed spot checks. Generative AI systems developed the analyses and wrote the research code and English manuscripts. The goal was to produce work of the standard expected by mainstream plasma physics journals. How closely each study approaches that standard is itself part of the experiment.

**The ten manuscripts in `Dec2026` are preserved as interim research results.** They have not been peer reviewed. The derivations, numerical results, references, and claims of originality have not been fully verified. The summaries below describe what the manuscripts report, including several cases where a model falls short.

## The ten manuscripts

### Equilibria and magnetic geometry

#### 01 · A new family of fast analytic solutions to the generalized Grad–Shafranov equation

`gssolution` — The study constructs analytic building blocks for tokamak equilibria using a five-dimensional Laplacian mapping and special functions evaluated at discrete separation constants. It combines these solutions to fit shaped plasma boundaries, including configurations with an X-point and vanishing edge current. Tracing the resulting magnetic surfaces provides a separate check on boundary accuracy beyond the residual of the equilibrium equation.

#### 02 · Near-axis spectral theory of effective ripple in quasisymmetric stellarators

`stellaxis` — The paper relates small departures from magnetic symmetry to effective ripple, a measure of neoclassical transport in stellarators. It predicts different radial scalings depending on whether second- or third-order symmetry breaking dominates. In a three-dimensional vacuum calculation, the design favored by second-order theory loses its advantage at finite radius. The analysis traces this reversal to higher-order magnetic field harmonics.

### Kinetic theory and transport algorithms

#### 03 · Adaptive Rational Approximation for Generalized Plasma Dispersion Functions and Matrix-Eigenvalue Dispersion Solvers

`gpdfnew` — The study develops methods for calculating wave frequencies and damping when particle velocities do not follow a Maxwellian distribution. It combines adaptive pole selection and least-squares fitting to turn a dispersion relation into a matrix eigenvalue problem. Separate tests address distributions with sharp cutoffs and examine how noise in sampled data limits the recovery of damped waves.

#### 04 · A fast multifidelity moment solver for multispecies neoclassical transport

`neonew` — The solver eliminates higher moments of the particle distribution while retaining their influence on the lower moments that determine transport. The study compares accuracy and computing time with the NEO code on 216 magnetic surfaces from synthetic profiles. In a separate calculation using a rotating DIII-D plasma profile, refining only the higher moments reverses the predicted direction of carbon momentum transport and brings it into agreement with NEO.

#### 05 · A fast reduced linear gyrokinetic eigensolver based on cross-Wigner projection

`mgk0d` — The proposed model represents a drift-wave instability with a small set of field functions. Cross-Wigner projection lets each pair of functions sample a different range of parallel wave numbers while sharing the same velocity integrals. In a circular tokamak benchmark, the median growth-rate error relative to the orbit-resolved MGK1D code is 5.8%. In a shaped plasma, however, the two models predict opposite trends as elongation increases.

### Plasma shaping, oscillations, and flows

#### 06 · Geodesic acoustic modes and EGAMs in Miller extended harmonic tokamak geometry

`gammxh` — The paper examines how tokamak shape affects the damping of geodesic acoustic modes and their excitation by energetic particles. In the reduced kinetic model, triangularity and the radial gradient of the Shafranov shift can reinforce or cancel each other in the second harmonic of the geodesic curvature. The study explores how this interference changes damping rates and excitation thresholds.

#### 07 · Collisionless residual zonal flows at arbitrary radial wavelengths in Miller extended harmonic tokamak geometry

`rzonalf` — The study combines analytic expansions and particle orbit integrals to examine how plasma shape affects the zonal-flow response across radial wavelengths. In the shielding calculation, positive triangularity gives a larger response at long wavelengths, while negative triangularity gives a larger response at short wavelengths. Interpreting the finite-wavelength result as a residual from an initial perturbation also requires specifying the initial particle distribution.

### Wave heating, stability, and plasma dynamics

#### 08 · Efficient 1D spectral full-wave modeling of O-X-B coupling in high-β spherical tokamaks: Effects of steep pedestals and nonlocal magnetic shear

`stoxb1d` — A one-dimensional full-wave solver examines how microwaves couple to electron Bernstein waves in the steep edge of a spherical tokamak. The calculations show that changing how the magnetic field rotates across the edge can alter the preferred launch polarization even when local conditions at the cutoff are held fixed. The model uses cold-plasma resonant absorption as an estimate of wave coupling, not of deposited heating power.

#### 09 · A fast deformable plasma model for tokamak vertical stability

`fastvde` — The model allows plasma current to redistribute during a vertical displacement while keeping the total current fixed. The study uses this response to optimize passive conducting ring positions and divertor coil currents together. It checks selected designs against the full model and shows that refining the computational grid can change the ranking of designs when the coil currents are readjusted to maintain the X-point position.

#### 10 · Short-Pulse Fusion Yield Amplification and Confinement Bottlenecks in High-Velocity Colliding-Merging FRCs Under Magnetic Compression: A 2.5D Dual-Temperature MHD Analysis

`mh2dfrc` — A two-temperature magnetohydrodynamic simulation follows two field-reversed configurations as they collide, merge, and undergo magnetic compression. The study separates fusion power in the closed-flux core from that in the surrounding open-field plasma. In one case, about 58% of the instantaneous fusion power comes from outside the core when core power peaks. The calculation remains sensitive to grid resolution and does not establish sustained confinement.
