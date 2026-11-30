# 20261107_phase-gait-v4b_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | phase-gait-v4b |
| 划分 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_phase_gait_v4b_subjval_s0` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`phase_gait.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`subjval_phase_gait_v4b_s0`。
- `logs/<组>/`：驱动打印的训练、评价标准输出。

## 相关文档

- `docs/ai/context/20261116-145543-ntu2p-route-a2-joint-from-scratch-preregistration.md`
- `docs/ai/context/20261116-142346-ntu2p-route-a-joint-gait-finetune-design-and-preregistration.md`
- `docs/ai/context/20261107-114111-ntu2p-mainline-adoption-br-ode0-pgait-v4b.md`
- `docs/ai/context/20261107-105943-ntu2p-phase-gait-v4-3seed-result.md`
