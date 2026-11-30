# 20261116_gaitjoint2-A2_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | gaitjoint2-A2 |
| 划分 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_gaitjoint2_subjval_s0_10000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`ema/model000010000.pt`、`ema/phase_gait.pt`、`model000010000.pt`、`opt000010000.pt`、`phase_gait.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`subjval_gaitjoint2_s0`。
- `logs/<组>/`：驱动打印的训练、评价标准输出。

## 相关文档

- `docs/ai/context/20261116-161813-ntu2p-route-a2-joint-result-and-four-route-summary.md`
