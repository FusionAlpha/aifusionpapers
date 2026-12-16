# 09 · Fast deformable-plasma model for vertical stability

## 技术进展与结果（中文）

垂直位移事件（VDE）是托卡马克破裂的主要诱因之一。移动被动导体环只改变感应涡流，调节偏滤器线圈电流则同时改变平衡与涡流；设计者需要二者联合优化，但全阶模型太慢。

本工作提出可变形模型：扰动期间等离子体电流可重新分布而总电流保持固定，用该模型联合优化被动环位置与偏滤器线圈电流。MAST-U 导体几何、600 kA、12 个有源电路 + 150 个被动电路 + 2 个被动环，感生电流投影到 36 或 38 个电路坐标。留出测试的 36 个设置中 35 个返回垂直模，最大增长率相对误差 0.05068%；单核计算本征值与电流扰动中位 91.9–131.8 μs；254 个设置同时算新平衡、模式和打击点耗时 0.405–0.491 ms。

已知局限：更细网格下，为恢复下 X 点半径重新调整补偿电流时，两个常规设计的排名会互换。

工件：`fastvde261215.pdf` · `Code.zip` · `TeX/`

## Technical progress and results (English)

Vertical displacement events (VDEs) are a leading cause of tokamak disruptions. Moving passive conducting rings changes induced eddy currents without altering the equilibrium, while divertor coil currents change both; designers need joint optimization, but full models are too slow.

This work proposes a deformable model in which the plasma current may redistribute during a displacement while the total current stays fixed, and uses it to jointly optimize passive-ring positions and divertor coil currents. The MAST-U conductor geometry at 600 kA includes 12 active circuits, 150 passive circuits, and 2 passive rings, with induced currents projected onto 36 or 38 circuit coordinates. Of 36 holdout settings, 35 return a vertical mode with a maximum relative growth-rate error of 0.05068%. Single-core eigenvalue and current-perturbation solves take a median of 91.9–131.8 μs; 254 settings with new equilibrium, mode, and strike point computed together take 0.405–0.491 ms.

Stated limitation: on a finer grid, readjusting compensation currents to restore the lower X-point radius swaps the ranking of two conventional designs.

Artifacts: `fastvde261215.pdf` · `Code.zip` · `TeX/`
