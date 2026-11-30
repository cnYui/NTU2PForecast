<!-- prune:keep -->

# 路线 A 第二版（A2）：不增加总步数的联合训练（预登记）

承接 `20261116-145510-ntu2p-route-a-joint-gait-finetune-result.md`。第一版（A1，再微调 3000 step）按预登记判"无效"，但控制组 C0 单独就比 BR:ode0 差 1.04%，说明**多训本身会让主体变差**，把联合项的效果淹没了。联合项本身（J − C0）是有效的：mpjpe −0.32%、腿误差 −4.1%，且步态模块相对其自身主体的 mpjpe 代价从 +0.30% 变为 −0.05%。

A2 去掉混杂：**总步数不变（10000 step）**，不再有"多训"的副作用。这是看到 A1 结果之后设计的第二次尝试，在结果文档里要如实标注，不能当作一次性预登记的第一次实验；因此判定改用 3 seed，不看单 seed。只用 H-val，不碰 test。

## 方法

- 从随机初始化重训 BR，**配置与原 BR 完全相同**（`run_ntu2p_bandflow.py` 的 `CANDIDATES["BR"]` + S2_5 配方 + FD2 附加项，lr 3e-4，10000 step，EMA 0.999，seed 沿用 0/1/2）。
- 前 5000 step 与原 BR 完全一样（主体单独训练，步态模块 F 无梯度）；第 5001 步起加联合项：`PGait(obs, x̂ 解码的 pred)` 的腿 L2（权重 3.0）与穿地（权重 10.0），梯度同时流回主体和 F，G 冻结。F、G 的初值取同 seed 的 PGait v4b（`ntu2p_phase_gait_v4b_subjval_s{s}/phase_gait.pt`，它们只依赖真实窗口，不依赖 BR）。取 5000 是让主体先学到合理的 x̂，再让 F 适配；该值不扫。
- 新训练参数：`--gait_start_step 5000`（`train/train_ntu2p_jitflow.py`），其余联合项参数与 A1 相同。
- 评价与主线相同：`--flow_readout sample --flow_temperature 0 --gait_head <phase_gait.pt>`，使用 `ema/` 终点的主体权重与配对的 F（也是 EMA），不加后处理。
- 三个 seed 并行，每个约 40–70 分钟。驱动 `scripts/run_ntu2p_gait_joint2.py`，输出 `results/forecasting/ntu120_label/ntu2p_jitflow/subjval/gaitjoint2_s{0,1,2}/` 与 3 seed 汇总 `gaitjoint2_summary.{md,json}`。
- 参照：同 seed 的 BR:ode0 与 BR + PGait v4b（已有）。

## 判定（3 seed 均值，看结果前写定）

护栏、额外步态条件与路线 A 预登记相同，全部按 3 seed 均值计算：
- `decide(tol=1.0)` 的全部护栏（xyz_mse ≤ 1.02×BR、jerk ≤ 24.5、穿地 ≤ BR + 0.01、骨长 ≤ 1e-5、摆动 gate、超额后退与漏接触 ≤ 1.1×BR）；
- 滑行 ≤ .06、步数 ≥ 1.9、左右交替 ≤ −.25、穿地 ≤ .03。

等级：
- **达标**：护栏与步态条件全过，且 3 seed 均值 mpjpe ≤ BR:ode0 均值，且至少 2 个 seed 单独不高于各自的 BR:ode0。仍不进 test，须用户确认。
- **部分改善**：护栏与步态条件全过，3 seed 均值 mpjpe 比 BR + PGait v4b 均值低 ≥ 0.15 个百分点，但高于 BR:ode0 均值。
- **无效**：其余。

## 已知风险

- STG 去噪器训练在 GPU 上不是逐位确定的，重训的主体与原 BR 之间有 run 间噪声（H-val 3 seed 的标准差约 0.3%）。J2 的主体（不换腿）与原 BR 的差异会单独报告，若超过 0.3% 要在结论里说明。
- 联合项没有 PAE 相位监督，F 可能偏离相位流形；步数、左右交替已在护栏里。
- 判定相对 BR:ode0 的下限是 mpjpe 不高于它；如果联合训练的"自身代价 −0.05%"在 3 seed 上复现，最理想结果是与 BR:ode0 持平，不一定低于它。
