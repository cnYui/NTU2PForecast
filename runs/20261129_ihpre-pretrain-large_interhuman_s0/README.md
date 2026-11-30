# 20261129_ihpre-pretrain-large_interhuman_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | ihpre-pretrain-large |
| 划分 | interhuman |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_ihpre_large_s0_20000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`ema/model000005000.pt`、`ema/model000010000.pt`、`ema/model000015000.pt`、`ema/model000020000.pt`、`model000005000.pt`、`model000010000.pt`、`model000015000.pt`、`model000020000.pt`、`opt000005000.pt`、`opt000010000.pt`、`opt000015000.pt`、`opt000020000.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`subjval_ihpre`。
- `logs/<组>/`：驱动打印的训练、评价标准输出。

## 相关文档

- （未找到直接引用）
