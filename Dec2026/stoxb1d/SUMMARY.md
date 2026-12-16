# 08 · 1D spectral full-wave O-X-B coupling

## 技术进展与结果（中文）

电子伯恩斯坦波是过密、高 β 球形托卡马克加热与电流驱动的主要路线。经典 Mjølhus 公式假设密度梯度平缓、磁场均匀，遇到真实 H 模边缘的陡峭台基、大磁俯仰角、磁剪切与高 β 抗磁阱即失效。

本工作基于 4×4 Berreman 方程，用 Driscoll–Hale 多域矩形 Chebyshev 谱配置在几何分级网格上离散，构建紧凑的一维冷等离子体全波求解器。每模 1.64 ms，Y = 0.65 基准精度 7.4e-9；相对均匀二阶有限差分快 30 倍、精度高 1.5×10⁴ 倍、自由度少 58 倍；能量守恒约 1e-11 至 1e-9，直到 ν/ω = 1e-7。物理上：陡峭台基（k₀L_n ≲ 1.5）使面内 O-X-B 峰值退化到 0.883，k₀L_n ≈ 0.9 以下直接 X-B 耦合反超至 0.9996；对局域 O 截止层参数相同的 tanh 剪切剖面，最优发射偏振强烈且非局域地依赖边缘磁场的积分旋转。

已知局限：耦合由冷等离子体共振吸收估计，不等于实际沉积功率。

工件：`stoxb1d261215.pdf` · `oxb_solver.py` · `generate_paper_figures.py`

## Technical progress and results (English)

Electron Bernstein waves are the main heating and current-drive route for overdense, high-β spherical tokamaks. The classical Mjølhus formula assumes gentle density gradients and a uniform field, and fails at real H-mode edges with steep pedestals, large magnetic pitch, shear, and high-β diamagnetic wells.

This work builds a compact 1D cold-plasma full-wave solver from the 4×4 Berreman equation, discretized with Driscoll–Hale multidomain rectangular Chebyshev spectral collocation on a geometrically graded mesh. It runs at 1.64 ms per mode with 7.4e-9 accuracy on the Y = 0.65 benchmark, giving 30× speedup, 1.5×10⁴× higher accuracy, and 58× fewer degrees of freedom than uniform second-order finite differences. Energy is conserved to about 1e-11–1e-9 up to ν/ω = 1e-7. Steep pedestals (k₀L_n ≲ 1.5) degrade in-plane O-X-B peak coupling to 0.883, while direct X-B coupling overtakes to 0.9996 below k₀L_n ≈ 0.9. For tanh shear profiles with identical local O-cutoff conditions, the optimal launch polarization depends strongly and non-locally on the integrated rotation of the edge field.

Stated limitation: coupling is estimated by cold-plasma resonant absorption and is not equal to deposited heating power.

Artifacts: `stoxb1d261215.pdf` · `oxb_solver.py` · `generate_paper_figures.py`
