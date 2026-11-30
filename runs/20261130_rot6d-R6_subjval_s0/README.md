# 20261130_rot6d-R6_subjval_s0

| 项 | 值 |
|---|---|
| 实验-配置 | rot6d-R6 |
| 划分 | subjval |
| 种子 | 0 |
| 预登记 | `docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md` |
| 驱动 | `scripts/run_ntu2p_rot6d_flow.py` |
| 代码分支 | `feat/ntu2p-rot6d-flow` |

目的：把 BR 的输入输出从关节 xyz 换成 SMPL-X 关节旋转（rot6d + 骨盆位置，经关节 FK 得 xyz），其余配方与 BR 相同，看精度与护栏是否不差于 BR（对照 `runs/20261129_turnstart-C_subjval_s0`）。

训练命令（在代码分支的仓库根目录运行，PYTHONPATH 为仓库根）：

```
/home/rpartx3080/.local/micromamba/envs/regennet/bin/python train/train_ntu2p_rot6d_flow.py --save_dir /home/rpartx3080/CodeSpace/NTU2PForecast/runs/20261130_rot6d-R6_subjval_s0/train --num_steps 10000 --seed 0 --save_interval 10000 --baseline_checkpoint /home/rpartx3080/CodeSpace/NTU2PForecast/runs/20260926_single-person-baseline_subjval_s0/train/model000005000.pt --loss_scale_normalize --local_velocity_loss_weight 1.0 --ramp_mode saturate --ramp_saturate_frames 5 --dct_low_amplitude_loss_weight 1.0 --dct_mid_amplitude_loss_weight 1.0 --root_loss_weight 0.1 --inter_loss_weight 0.01 --ema_decay 0.999 --batch_size 8 --log_interval 100 --canonical_ab_fallback camera_x --foot_loss_weight 0.05 --kin_proj --leg_gait_loss_weight 0.5 --dct_mid_exclude_legs --loss_joint_subset hand2 --denoiser stg --self_cond --t_uniform_mix 0.5 --flow_kwargs {"local_k": 11} --flow_recipe_weight 1.0 --flow_recipe_t_min 0.5 --manifest_path data/manifests/subjval/manifest_subjval_seed0.json --cache_dir data/caches/xyz_seq_subjval --rot_cache_dir data/caches/rot6d_seq_subjval --device cuda:0
```

依赖：rot6d 缓存 `data/caches/rot6d_seq_subjval`；单人 baseline（只记录、算 base 指标）`runs/20260926_single-person-baseline_subjval_s0`；R6PG 行接 `runs/20261107_phase-gait-v4b_subjval_s0`。

- `train/`：`args.json`、`train_log.jsonl`、`ema/model000010000.pt`
- `eval/subjval_rot6d/`：`R6BR_ode0`（主体）与 `R6PG_ode0`（接同 seed PGait v4b）
- `logs/subjval_rot6d/`：训练与评价输出

结论：见 `experiments/20261130_rot6d/summary.md`（训练结束后补一句）。
