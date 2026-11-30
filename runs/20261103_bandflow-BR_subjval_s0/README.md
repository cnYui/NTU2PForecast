# 20261103_bandflow-BR_subjval_s0

由 scripts/reorganize_workspace.py 于 2026-11-30 迁移时生成，可手动补充。

| 项 | 值 |
|---|---|
| 实验-配置 | bandflow-BR |
| 划分 | subjval |
| 种子 | 0 |
| 旧路径 | `save/forecasting/ntu120_label/ntu2p_bandflow_subjval_BR_s0_10000` |

## 目录

- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：`ema/model000010000.pt`、`model000010000.pt`、`opt000010000.pt`。
- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `results/forecasting/ntu120_label/ntu2p_jitflow/<划分>/<组>`：`subjval_bandflow_s0`、`subjval_footloss2_s0`、`subjval_footloss_s0`、`subjval_footloss_sample_s0`、`subjval_fullband_s0`、`subjval_jointgraph_s0`。
- `logs/<组>/`：驱动打印的训练、评价标准输出。

## 相关文档

- `docs/ai/context/20261116-142346-ntu2p-route-a-joint-gait-finetune-design-and-preregistration.md`
- `docs/ai/context/20261107-114111-ntu2p-mainline-adoption-br-ode0-pgait-v4b.md`
- `docs/ai/context/20261105-100258-ntu2p-fullband-diffusion-control-preregistration.md`
- `docs/ai/context/20261104-172527-ntu2p-mainline-adoption-br-ode0-foot-planner.md`
- `docs/ai/context/20261104-095145-ntu2p-bandflow-br-ode0-3seed-result.md`
