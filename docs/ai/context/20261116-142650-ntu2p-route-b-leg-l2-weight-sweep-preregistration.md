<!-- prune:keep -->

# 路线 B：步态模块 F 阶段腿部 L2 权重扫描（预登记）

承接 `20261116-142346-ntu2p-route-a-joint-gait-finetune-design-and-preregistration.md`。路线 A（联合微调）跑完后做路线 B。只用 H-val seed 0，不碰 test。

## 动机与预期

v4a（腿部 L2 权重 1）→ v4b（权重 3）使 H-val seed 0 的 mpjpe 相对 BR:ode0 由 1.0041× 降到 1.0038×，权重放大 3 倍只换来 0.03 个百分点，滑行与步数几乎不变。据此**预期更大的权重也补不上 0.38% 的差距**（A 的诊断：差距全在 6 个腿关节，腿误差 .1274 → .1332）。做这个扫描是为了把"权重不是杠杆"这件事用数据确认，而不是凭上一轮 2 个点外推。

## 方法

- 只改 `train/train_ntu2p_phase_gait.py` 的 `--leg_l2_weight`：10、30（v4b 为 3，已有结果）。其余参数与 v4b 完全相同：`--ground_aware --penetration_weight 10 --obs_recon_weight 1.0 --f_steps 12000 --obs_pose_input --anchor_tau 4 --vel_lowpass_order 8`，seed 0，H-val 协议，每个约 10 分钟。
- 主体用同 seed 的 BR EMA 终点，评价与主线相同：`--flow_readout sample --flow_temperature 0 --gait_head <phase_gait.pt>`，不加任何后处理。
- 驱动：`scripts/run_ntu2p_gait_l2sweep.py`，输出 `results/forecasting/ntu120_label/ntu2p_jitflow/subjval/gait_l2sweep_s0/`。

## 判定（看结果前写定，与路线 A 相同）

- **达标**：mpjpe ≤ BR:ode0（.16911）且 `run_ntu2p_footloss.decide(tol=1.0)` 的全部护栏与额外步态条件（滑行 ≤ .06、步数 ≥ 1.9、左右交替 ≤ −.25、穿地 ≤ .03）都过。
- **部分改善**：护栏与步态条件全过，mpjpe 比 v4b（权重 3）低 ≥ 0.15 个百分点，仍高于 BR:ode0。
- **无效**：其余。步态条件不过（例如步数掉到 1.9 以下）也算无效，即使 mpjpe 更低：那是用迈步换分，与用户 2026-11-07 的要求（mpjpe 低、同时脚步自然）相反。
- 不放宽门限、不加权重档位补测；两个档位都只是对 v4b 的单因子对照。
