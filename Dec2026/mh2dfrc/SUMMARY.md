# 10 · 2.5D two-temperature MHD of FRC merging and compression

## 技术进展与结果（中文）

场反位形（FRC）高速碰撞合并加脉冲磁压缩是紧凑型高 β 聚变路线之一。关键问题是聚变功率有多少来自真正约束的闭合磁通核心，多少来自不能假定维持的开放场区。

本工作构建 2.5D 轴对称双温电阻磁流体求解器，含磁通约束输运、Spitzer 标度电阻率、轫致辐射冷却、离子电子能量交换和随时间变化的压缩边界，所有功率、产额与热能积分严格区分闭合磁通核心（ψ < 0）与开放场区（ψ ≥ 0）。48×144 网格、B₀ = 2.5 T、n₀ = 5×10²¹ m⁻³、合并速度 ±439 km/s、M_A = 0.90：仅合并时核心聚变功率 29.4 MW、3.28 μs 内核心产额 0.055 kJ；4 倍磁压缩（2.5 T → 10 T）使核心聚变功率放大 19.9 倍至 584.6 MW、核心产额放大 7.6 倍至 0.416 kJ。

同时得到负面结论：瞬时全域功率的 57.7%（796.7 MW）与总热能的 88%（13.08 MJ 对 1.72 MJ）来自被压缩的开放场等离子体，这些等离子体不能假定维持毫秒级燃烧。即便采用最有利的后处理假设，闭合核心的理想必要驻留时间在 10 T 仍需 5.02 ms、15 T 需 2.96 ms，比经验 FRC 粒子约束估计（0.08–0.22 ms）高出一个量级以上。

已知局限：结果对网格敏感，未建立持续约束。

工件：`frc2dfeasibility261215.pdf` · `frc_paper_revision_v3_plotfix.py`

## Technical progress and results (English)

High-speed colliding-merging field-reversed configurations (FRCs) with pulsed magnetic compression are a compact high-β fusion route. The open question is how much fusion power comes from the confined closed-flux core versus the surrounding open-field plasma, which cannot be assumed to persist.

This work builds a 2.5D axisymmetric two-temperature resistive MHD solver with flux-constrained transport, Spitzer-scaled resistivity, bremsstrahlung cooling, ion-electron energy exchange, and a time-dependent compressing boundary. All power, yield, and thermal-energy integrals strictly separate the closed-flux core (ψ < 0) from the open-field region (ψ ≥ 0). On a 48×144 grid with B₀ = 2.5 T, n₀ = 5×10²¹ m⁻³, merging speed ±439 km/s, and M_A = 0.90, merging alone gives 29.4 MW core fusion power and 0.055 kJ core yield in 3.28 μs. Fourfold magnetic compression (2.5 T → 10 T) amplifies core fusion power 19.9× to 584.6 MW and core yield 7.6× to 0.416 kJ.

The study also reports a negative result: 57.7% of peak instantaneous global power (796.7 MW) and 88% of total thermal energy (13.08 MJ vs 1.72 MJ) come from compressed open-field plasma, which cannot be assumed to sustain millisecond-scale burn. Even under the most favorable post-processing assumptions, the ideal required confinement time on the closed core is 5.02 ms at 10 T and 2.96 ms at 15 T — more than an order of magnitude above empirical FRC particle-confinement estimates (0.08–0.22 ms).

Stated limitation: results are grid-sensitive and sustained confinement is not established.

Artifacts: `frc2dfeasibility261215.pdf` · `frc_paper_revision_v3_plotfix.py`
