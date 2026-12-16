# 01 · Generalized Grad–Shafranov analytic solutions

## 技术进展与结果（中文）

广义 Grad–Shafranov 方程长期缺少可直接用于校验高阶磁流体代码的解析解。既有构造要么边界电流不为零，要么分离常数连续、无法精确对准 X 点。

本工作用五维 Laplacian 同构给出解族骨架，在离散分离常数处用 Laguerre–Fresnel 模与 Infeld–Hull 实 Bessel 不规则塔组合基块，构造出可拟合成形边界、X 点和零边界电流的解析解族。非齐次 5 维算例（含 M0 = 1.5 超声速流）PDE 残差 1e-10 至 1e-15，单次求解 0.40–1.28 ms；ITER 单零算例 30.3 ms，X 点约束残差 1e-10，交叉角 90.0000°。除方程残差外，另用磁力线追踪独立核验边界精度。

已知局限：残差不等于边界精度，二者需分别核验。

工件：`gssolution261215.pdf` · `gs_unified_solver.py` · `TeX/`

## Technical progress and results (English)

Analytic equilibria for the generalized Grad–Shafranov equation are scarce. Earlier constructions either carried nonzero edge current or used continuous separation constants, so an exact X-point could not be imposed.

This work builds a solution family from a five-dimensional Laplacian mapping, with Laguerre–Fresnel modes and Infeld–Hull irregular real-Bessel towers evaluated at discrete separation constants. The family fits shaped boundaries, X-points, and zero edge current. A 5D inhomogeneous case (M0 = 1.5 supersonic flow) reaches PDE residuals of 1e-10 to 1e-15 in 0.40–1.28 ms; an ITER single-null case takes 30.3 ms with an X-point residual of 1e-10 and a 90.0000° X-point angle. Field-line tracing independently checks boundary accuracy.

Stated limitation: the equation residual is not the same as boundary accuracy; the two must be checked separately.

Artifacts: `gssolution261215.pdf` · `gs_unified_solver.py` · `TeX/`
