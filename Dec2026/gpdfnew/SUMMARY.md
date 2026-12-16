# 03 · Adaptive rational approximation of the plasma dispersion function

## 技术进展与结果（中文）

非麦克斯韦速度分布下波频与阻尼的计算缺少通用高精度方法。Xie 2013 的固定尺度有理 Fourier 展开对光滑分布有效，但遇到多尺度、重尾、不连续分布以及带噪声的 PIC 数据时失效。

本工作针对三类输入分别给出算法：光滑解析分布用 Cayley 映射的自适应 Antoulas–Anderson 最小二乘（CM-AAA-LS），把无穷速度轴紧化到单位圆、在下半平面自动布极点；噪声 PIC 表格用零空间 QR 投影的正则化 AAA-LS；不连续分布与超相对论边界层用自适应分段 Chebyshev–Cauchy 谱求解器。J = 14–24 个极点即达 1e-12 至 1e-14 精度，批量求值比 Xie 2013 快 1.6–6.3 倍；50 个随机种子下根分支误选 0/50；超相对论 Maxwell–Jüttner 等离子体（μ ∈ [0.05, 50]）达 5.6e-17 至 1.8e-15 机器精度。

已知局限：锐截断分布与噪声采样下的阻尼波恢复精度受限。

工件：`gpdfnew261215.pdf` · `run_local_benchmarks_v3_plotfix.py`

## Technical progress and results (English)

No general high-accuracy method exists for wave frequency and damping under non-Maxwellian velocity distributions. The fixed-scale rational Fourier expansion of Xie (2013) works for smooth distributions but fails for multiscale, heavy-tailed, discontinuous, and noisy PIC data.

Three algorithms are provided: CM-AAA-LS for smooth analytic distributions (Cayley compactification of the infinite velocity axis, adaptive poles in the lower half-plane); a null-space QR-projected regularized AAA-LS solver for noisy PIC tables; and an adaptive piecewise Chebyshev–Cauchy spectral solver for discontinuous distributions and ultrarelativistic boundary layers. J = 14–24 poles reach 1e-12 to 1e-14 accuracy, with 1.6–6.3× faster batch evaluation than Xie (2013). Root-branch selection is correct in 0/50 mis-selections across 50 seeds. Ultrarelativistic Maxwell–Jüttner plasmas (μ ∈ [0.05, 50]) reach 5.6e-17 to 1.8e-15 machine precision.

Stated limitation: recovery accuracy is limited for sharp-cutoff distributions and noisy sampling.

Artifacts: `gpdfnew261215.pdf` · `run_local_benchmarks_v3_plotfix.py`
