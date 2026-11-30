# 20261104_bandflow-BR_original_s2

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | bandflow-BR |
| 划分 | original |
| 种子 | 2 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_bandflow_original_BR_s2_10000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`ema/model000010000.pt`、`model000010000.pt`、`opt000010000.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`original_bandflow_test`。

## 相关文档

- `docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md`
- `docs/ai/context/20261107-114111-ntu2p-mainline-adoption-br-ode0-pgait-v4b.md`
- `docs/ai/context/20261107-110135-ntu2p-phase-gait-v4b-original-protocol-test-plan.md`
- `docs/ai/context/20261104-172527-ntu2p-mainline-adoption-br-ode0-foot-planner.md`
