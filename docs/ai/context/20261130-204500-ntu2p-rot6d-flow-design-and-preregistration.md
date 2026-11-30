<!-- prune:keep -->

# 关节旋转（rot6d）输入输出的 JiT 流 R6：设计与预登记

用户 2026-11-30："你开一个新的分支，把输入输出都修改为rot6d，你来修改一些当前模型架构，来尝试一下，开始训练"。本文在训练开始前写成；代码在分支 `feat/ntu2p-rot6d-flow`（独立 worktree `/home/rpartx3080/CodeSpace/NTU2PForecast-wt-rot6d`，不动主工作区）。

## 1. 动机

- 导师 11-29 指出 FID 偏高，建议直接用 ReGenNet 公布的识别网络（SMPL-X rot6d 输入）测。现有方法只输出 xyz，要用官方网络得先 IK，误差难以解释（`20261126-105120` D1）。
- 数据本身就是 SMPL-X 参数（`dataset/ntu120/smplx/conditioned/xsub.*.h5`），真值旋转现成。模型若直接输入、输出 rot6d，生成结果可以不经 IK 送进官方识别网络，同时骨长由骨架保证。
- 本轮只回答：在与 BR 相同的数据、训练配方与预算下，把表示换成 rot6d，精度和交互、自然度护栏是否不差于 BR。FID（官方权重）不在本轮判定里：H-val 247 窗少于特征维数 256，FID 不可靠。

## 2. 数据与 FK（已实现并核对）

- **rot6d 缓存** `data/caches/rot6d_seq_subjval/{train,val}_rot6d_seq.pt`（`scripts/build_ntu2p_rot6d_seq_cache.py`）：从 h5 原始 axis-angle 转 rot6d（`matrix_to_rotation_6d`），身体 22 个关节（全局朝向 + 21 个身体关节）float32，下颌、双眼、手指 33 个关节 float16；序列顺序、offsets、长度与同 manifest 的 xyz 缓存逐帧相同（构建时核对）。
- **关节 FK** `utils/ntu2p_smplx_fk.py`：xyz 缓存的 FK 是 betas=0 的 SMPL-X 前向后减骨盆再加平移，所以骨盆位置就是平移、其余关节只取决于旋转与静息骨架。只走关节链（不算顶点），静息骨架取自同一模型文件。
- **核对**：用 FK 从平移 + 旋转重建全部帧，与 xyz 缓存比较：train 最大 0.58 mm、平均 0.07 mm，val 最大 0.55 mm、平均 0.07 mm（差异来自缓存构建时 GPU 浮点求和，远小于 mpjpe 量级 0.16 m）。构建脚本门限 1 mm。

## 3. 模型 R6（`model/forecasting_ntu2p_rot6d_flow.py`）

沿用 BR（`CANDIDATES["BR"]`）的流匹配与读出：JiT x 预测、t 分布与 `t_uniform_mix 0.5`、自条件、ramp-DCT 正交基（骨盆 8 阶、旋转 11 阶，与 BR 的 root 8 / local 11 相同）、按两组系数 RMS 中位数归一化、ode0 读出（温度 0 的 Heun 20 步）。

改动：

| 项 | BR | R6 |
|---|---|---|
| 状态（每人每帧） | 骨盆 + 28 个关节相对骨盆的 xyz | 骨盆位置 3 + 22 个关节 rot6d 132（0 号为全局朝向，已转到场景规范系；其余为局部旋转，与坐标系无关） |
| 观测输入 | 10 帧 55 关节 xyz | 10 帧骨盆位置 + rot6d；静态条件为两人相对几何 + 末帧完整状态 |
| 解码 | 残差 → xyz → 骨架投影（骨长、刚体手） | 残差 → rot6d → Gram–Schmidt 旋转矩阵 → SMPL-X 关节 FK → 55 关节 xyz；手指、下颌、双眼保持观测末帧局部旋转（对应 BR 的刚体手） |
| 去噪器 | 时空图 Transformer，5 个部位按关节划分 | 同结构（宽 192、4 头、6 块、5 帧块），5 个部位按关节旋转通道划分（躯干含骨盆位置与全局朝向） |
| 腿 | 条件化腿流（个人朝向系腿关节 xyz） | 去掉，由主干给出（腿流的输入是 xyz） |
| 人物系 | "朝向对方"镜像 | 去掉（镜像会把 rot6d 变成非法旋转），只靠角色嵌入区分两人 |

- 参数量 3.61M（BR 4.57M，差在腿流）。
- 规范系仍由观测骨盆与朝向按 BR 的同一规则决定（`canonical_frame`，`camera_x` 回退）。

训练（`train/train_ntu2p_rot6d_flow.py`）：与 BR 相同的 S2_5 + FD2 配方（端点与高 t 分支的全部 xyz 损失作用在 FK 输出上，v-loss 在 rot6d 系数上），batch 8、lr 3e-4、10000 步、EMA 0.999，`--kin_proj` 的 free_aux_mse 此时就是同一份 FK 输出上的 MSE。BR 之后的开关（预训练、联合训练、短序列、PGait 联合、窗口筛选）本入口拒绝。

冒烟：30 步损失轨迹与同 seed 的 BR 起点几乎相同（采样器与 t 抽样相同）；0.18 s/步，10000 步约 30 分钟；评价入口按 (sample_id, start) 从 rot6d 缓存取观测窗口。

## 4. 对照与判定（看结果前写定，与 11-29 以来各轮相同）

- **对照 C**：11-29 同配置重训的 BR 3 seed（`runs/20261129_turnstart-C_subjval_s{0,1,2}`，CBR / CPG），mpjpe .16859。
- **R6** 3 seed（0/1/2），H-val，ode0；另评"接同 seed 的 PGait v4b"行（R6PG）用于 G4。
- **主指标 P1**：mpjpe；**次指标 P2**：无伪迹 209 窗 mpjpe。
- **护栏**：G1 `decide(·, C, 1.003)`（mpjpe ≤ 1.003×C、xyz_mse ≤ 1.02×、jerk ≤ 24.5、穿地 ≤ C+0.01、骨长 ≤ 1e-5、摆动 gate、超额后退与漏接触 ≤ 1.1×C）；G4（R6 + PGait）：滑行 ≤ .06、步数 ≥ 1.9、左右交替 ≤ −.25、穿地 ≤ .03。
- **判定**：有效 = P1 ≤ 0.992×C 且 3 seed 都低于同 seed 的 C、护栏全过；只在无伪迹窗有效 = P2 同条件；其余无效。
- **只报告**：R6 主体自身的步态（滑行、步数、左右交替），因为它的腿第一次由旋转经 FK 给出；腿关节误差；逐 seed 数字。

**解读规则（事先写定）**

- R6 有效：rot6d 表示不损精度，下一步是原协议复训 3 seed、评一次 test，并用官方识别网络直接测 FID（须用户确认）。
- R6 无效但 P1 ≤ 1.003×C（精度持平）且只差步态或交互护栏：表示可用，可作为官方口径 FID 的生成器；是否以它替换主线由用户决定，不擅自放宽护栏。
- R6 的 P1 > 1.003×C：rot6d 在本结构下精度更差；先看是腿（去掉腿流）还是全身，再决定是否补回旋转版腿流，须新预登记。

## 5. 运行安排

- run：`runs/20261130_rot6d-R6_subjval_s{0,1,2}/{train,eval/subjval_rot6d,logs/subjval_rot6d}`，写在主工作区 `/home/rpartx3080/CodeSpace/NTU2PForecast/runs/`；汇总写 `experiments/20261130_rot6d/`。代码从 worktree 运行（驱动按绝对路径定位 run 与对照）。
- 驱动：`scripts/run_ntu2p_rot6d_flow.py`，3 个 seed 依次训练，每个训练开始前要求空闲显存 ≥ 3 GB（显卡与 ReGenNet 复现、联合训练切分点扫描共用）。
- 耗时：每 seed 训练约 30 分钟（显卡空闲时），评价两行约 5 分钟。

## 6. 风险

- 去掉腿流是本轮最大的结构差异；若 R6 主体步态差，但 PGait 行能补回，结论仍成立。
- 规范系镜像去掉后两人不对称，可能需要更多数据学到对称性；不做数据增广（本轮不改其它变量）。
- rot6d 残差相加后再做 Gram–Schmidt，未来帧的旋转只在 11 阶 DCT 子空间内变化，与 BR 的局部轨迹一致。
