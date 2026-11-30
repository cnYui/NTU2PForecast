# 20260926_v2-FD2_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | v2-FD2 |
| 划分 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_v2subj_A6-F-A5f0.05-A4-GH0.5-FD2_s0_10000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`ema/model000010000.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`subjval_bandflow_s0`。

## 相关文档

- `docs/ai/context/20260926-192241-ntu2p-trackb-residual-diffusion-result.md`
- `docs/ai/context/20260926-165932-ntu2p-finger-dedup-result.md`
