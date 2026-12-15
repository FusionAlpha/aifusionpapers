# Paper data

Frequencies are signed. In the manuscript convention ITG has negative real frequency and the electron-direction branch has positive real frequency. Growth corresponds to positive imaginary frequency. CSV column names identify the solver or component.

| Figure | Tables and interpretation |
|---|---|
| 1. Adiabatic CBC | `closure_controls.csv` gives MGK0D in major-radius units. Multiply the external CBC rows by 0.36 for the minor-radius plot. In `adiabatic_external.csv`, left denotes MGK1D and right CGYRO, already in minor-radius units. `adiabatic_mgk_profile.csv` is the orbit profile. `adiabatic_mode_comparison.csv` stores phase-aligned real and imaginary components on the same grid. |
| 2. Electrostatic spectrum | `paper_fast_v2.csv` and `paper_ref_v2.csv` supply the MGK0D and MGK1D ITG rows. `tem_candidates_MGK0D.csv` and `tem_candidates_MGK1D.csv` store the accepted TEM roots. Use the highest accepted growth per wave number. `qualikiz_cbc.csv` gives the three native QuaLiKiz root slots converted from sound-speed/minor-radius to sound-speed/major-radius units. `qualikiz_comparison.csv` gives the resulting 31 paired observations. |
| 3. Field space | `field_profiles.csv` gives theta in radians and the real and imaginary potential for the two basis sizes. `projection_controls.csv` records eigenvalue and field sensitivity. |
| 4. Electromagnetic CBC | `alpha0_reference_ITG.csv` and `alpha0_reference_KBM.csv` are the MGK1D branch traces. `alpha0_reduced.csv` supplies the archived MGK0D starting roots. The plotted pairs are in `alpha0_matched.csv`; beta is expressed in percent. |
| 5. Miller shaping | `miller_shape_scan.csv` contains each model and branch for each one-parameter scan. The center is shared. `miller_mgk.csv` supplies MGK1D center anchors. |

`process_wall_times.csv` contains same-host fresh-process timings in seconds; run 0 is the initial run. GPU continuation point/sweep timings are in `paper_fast_v2.csv` in milliseconds. Each sweep time is repeated across the rows of its sweep. The OpenMP and CUDA dense-grid timing CSVs cover a different workload. `gorler_full_table_v.csv` is an auxiliary transcription of published global GENE results (Görler et al., Phys. Plasmas 23, 072503, Table V), in the ion-positive frequency convention.

Configuration files are JSON; numerical spectra, fields, controls and timing measurements are CSV. CBC uses a physical mirror convention in the kinetic-electron comparisons. The independent CGYRO-compatible adiabatic reference uses the convention described in the paper.
