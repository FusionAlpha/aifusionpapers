# 02 · Near-axis spectral theory of effective ripple

## 技术进展与结果（中文）

有效波纹 εeff 是仿星器新经典输运的核心指标。准对称设计中"偏离对称多少"与"输运恶化多少"的关系长期只有数值结果，缺少解析标度律。

本工作在 Garren–Boozer 近轴展开框架内，从精确的非微扰 Boozer 坐标恒等式出发，证明 Nemov 径向漂移弹跳积分只依赖对称破缺导数 ∂φB|χ，把弹跳阱求和坍缩为闭式双线性谱泛函。给出普适滤波核渐近（小 ν：8/9 − c₂ν²；大 ν：c∞/ν³，c∞ ≈ 0.372）与两条径向标度律 εeff ∝ r^(7/3)、r^(11/3)。准螺旋对称区 B20 失谐使 εeff 降低 17.25 倍，准轴对称区仅 1.30 倍。零 VMEC、零 NEO 的纯 Python 三维真空验证与直接 Boozer Nemov 积分吻合 0.18%–0.95%。

已知局限：二阶理论偏好的设计在有限半径因高阶磁场谐波失去优势。

工件：`stellnearaxis261215.pdf` · `outputs/`

## Technical progress and results (English)

The link between symmetry breaking and effective ripple εeff in quasisymmetric stellarators has been established numerically but lacked an analytic scaling law.

Starting from an exact non-perturbative Boozer-coordinate identity, this work shows that the Nemov radial-drift bounce integral depends only on the symmetry-breaking derivative ∂φB|χ. The sum over bounce wells collapses to a closed bilinear spectral functional. Universal kernel asymptotics are derived (small ν: 8/9 − c₂ν²; large ν: c∞/ν³, c∞ ≈ 0.372), together with two radial scalings εeff ∝ r^(7/3) and r^(11/3). B20 detuning reduces εeff by 17.25× in quasi-helical symmetry but only 1.30× in quasiaxisymmetry. A VMEC-free, NEO-free 3D vacuum calculation agrees with direct Boozer Nemov integration to 0.18%–0.95%.

Stated limitation: the design favored by second-order theory loses its advantage at finite radius because of higher-order field harmonics.

Artifacts: `stellnearaxis261215.pdf` · `outputs/`
