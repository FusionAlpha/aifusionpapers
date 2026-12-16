# 05 · Cross-Wigner reduced gyrokinetic eigensolver

## 技术进展与结果（中文）

集成输运计算需要在大量半径和时刻反复求解局域漂移波谱，全轨道分辨代码（如 MGK1D）精度高但单次成本使扫描不现实。

本工作提出降阶线性回旋动力学本征求解器：把局域通行粒子传播子与每对场函数的交叉 Wigner 核配对，每个核对平行波数赋予不同权重、共享同一组共振速度矩，俘获电子用弹跳平均响应处理。圆形动理学电子基准下，相对轨道分辨 MGK1D 的中位绝对相对增长率误差 5.8%；单 GPU 热启动延拓已知静电分支达中位 12.8 毫秒/波数；有限 β 计算能跟随 ITG 减弱与动理学气球模增长。

已知局限：Miller 扫描显示模型在伸长率响应上与 MGK1D 趋势相反，预测存在偏差，已写入摘要。

工件：`paper/article.pdf` · `mgk0d/` · `examples/` · `data/`

## Technical progress and results (English)

Integrated transport modeling requires local drift-wave spectra at many radii and times. Orbit-resolving codes such as MGK1D are accurate but too costly per solve for practical scans.

This work proposes a reduced linear gyrokinetic eigensolver: the local passing-particle propagator is paired with cross-Wigner kernels for each pair of field functions. Each kernel weights a different range of parallel wave number while all share one set of resonant velocity moments; trapped electrons use a bounce-averaged response. In a circular kinetic-electron benchmark the median absolute relative growth-rate error against orbit-resolving MGK1D is 5.8%. A warm-started branch continuation on one GPU takes a median of 12.8 ms per wavenumber. Finite-β calculations follow ITG stabilization and the growth of kinetic ballooning modes.

Stated limitation: a Miller scan shows the model predicts an opposite elongation trend to MGK1D; the discrepancy is stated in the abstract.

Artifacts: `paper/article.pdf` · `mgk0d/` · `examples/` · `data/`
