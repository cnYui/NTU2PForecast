# 20261130_ihjoint：InterHuman + NTU 混合联合训练大主干 JL（H-val 3 seed）

- 预登记 `docs/ai/context/20261130-103055-ntu2p-interhuman-ntu-joint-training-design-and-preregistration.md`；结果 `docs/ai/context/20261130-145500-ntu2p-interhuman-ntu-joint-training-result.md`。
- 驱动 `scripts/run_ntu2p_ih_joint.py`（`driver.log` 为训练期输出，`summary_run.log` 为汇总重跑输出）。
- 用到的 run：`runs/20261130_ihjoint-JL_subjval_s{0,1,2}`（新训）、`runs/20261129_turnstart-C_subjval_s{0,1,2}`（对照 C）、`runs/20261129_ihpre-PL_subjval_s{0,1,2}`（PL，只报告）、`runs/20261107_phase-gait-v4b_subjval_s{0,1,2}`（PGait 读出）。
- `summary.{md,json}`：判定、逐 seed、按动作漏接触；`videos_s0/`：C / PL / JL（接 PGait）固定 6 例 + 漏接触 3 例视频与 4 帧拼图；`train_gap_jl.py`：train/H-val 差距（只报告）。
- 判定：**无效**（漏接触护栏未过）。
