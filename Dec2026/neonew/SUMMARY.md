# 04 · Fast multifidelity moment solver for neoclassical transport

## 技术进展与结果（中文）

新经典输运决定托卡马克的粒子约束与自举电流。NEO 类高阶代码精度足够但难以做参数扫描，降阶模型在旋转等离子体和多组分耦合上长期失准。

本工作提出多保真矩求解器：固定速度空间分辨率，改变极向谐波数与组分间场粒子耦合范围，用 Schur 补消去高阶 Legendre 矩但保留其对低阶矩的影响，全阶时严格恢复 NEO 离散解。24 个非旋转合成剖面在 5 阶时最大峰值归一化误差 0.194%，相对 NEO + UMFPACK 中位加速 62.6–101.0 倍；216 个磁面上粒子通量、能量通量、自举电流符号全部一致，最大逐点相对误差 1.46%。旋转 DIII-D 算例中，仅在高阶细化能量基后，最内侧 3 个磁面的碳动量通量由内向外翻转并与 NEO 一致——矩截断阶数会改变物理结论的方向。

已知局限：验证依赖合成剖面与单个旋转 DIII-D 剖面。

工件：`neonew261215.pdf` · `reproduction/run.sh`

## Technical progress and results (English)

Neoclassical transport sets particle confinement and bootstrap current in tokamaks. High-fidelity codes such as NEO are accurate but too slow for scans, while reduced models lose accuracy for rotating, multispecies plasmas.

This work proposes a multifidelity moment solver: at fixed velocity-space resolution, the poloidal harmonic count and inter-species field-particle coupling range are varied; Schur complements eliminate higher Legendre moments while retaining their effect on lower ones. The full-order limit exactly recovers the NEO discrete solution. On 24 non-rotating synthetic profiles, order 5 gives a maximum peak-normalized error of 0.194% and a 62.6–101.0× median speedup over NEO + UMFPACK. Particle flux, energy flux, and bootstrap current agree in sign with NEO on all 216 flux surfaces, with 1.46% maximum pointwise error. In a rotating DIII-D case, refining only the higher energy moments reverses carbon momentum transport in the innermost three surfaces into agreement with NEO — the truncation order can flip a physical conclusion.

Stated limitation: validation relies on synthetic profiles and a single rotating DIII-D profile.

Artifacts: `neonew261215.pdf` · `reproduction/run.sh`
