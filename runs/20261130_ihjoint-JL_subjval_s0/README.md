# 20261130_ihjoint-JL_subjval_s0

| 项 | 值 |
|---|---|
| 实验-配置 | ihjoint-JL |
| 划分 | subjval |
| 种子 | 0 |
| 预登记 | `docs/ai/context/20261130-103055-ntu2p-interhuman-ntu-joint-training-design-and-preregistration.md` |
| 驱动 | `scripts/run_ntu2p_ih_joint.py` |

大主干（BR 配方，宽 384 / 8 头 / 8 块）从头训练 10000 步：每步 NTU 批 8（带动作标签）+ InterHuman 批 16（无标签类），两批完整损失相加（权重 1.0）。

- `train/`：`args.json`、`train_log.jsonl`、`ema/model000010000.pt`
- `eval/subjval_ihjoint/`：`JLBR_ode0`（主体）与 `JLPG_ode0`（接同 seed PGait v4b）
- `logs/subjval_ihjoint/`：训练与评价输出

汇总与判定：`experiments/20261130_ihjoint/summary.md`

## 训练命令

```bash
PYTHONPATH=. /home/rpartx3080/.local/micromamba/envs/regennet/bin/python train/train_ntu2p_jitflow.py --save_dir runs/20261130_ihjoint-JL_subjval_s0/train --num_steps 10000 --seed 0 --save_interval 10000 --baseline_checkpoint runs/20260926_single-person-baseline_subjval_s0/train/model000005000.pt --num_actions 27 --joint_cache_dir data/caches/interhuman_xyz --joint_batch_size 16 --joint_loss_weight 1.0 --loss_scale_normalize --local_velocity_loss_weight 1.0 --ramp_mode saturate --ramp_saturate_frames 5 --dct_low_amplitude_loss_weight 1.0 --dct_mid_amplitude_loss_weight 1.0 --root_loss_weight 0.1 --inter_loss_weight 0.01 --ema_decay 0.999 --batch_size 8 --log_interval 100 --canonical_ab_fallback camera_x --foot_loss_weight 0.05 --kin_proj --leg_gait_loss_weight 0.5 --dct_mid_exclude_legs --loss_joint_subset hand2 --denoiser stg --self_cond --t_uniform_mix 0.5 --flow_kwargs {"local_k": 11, "stg_width": 384, "stg_heads": 8, "stg_blocks": 8} --flow_recipe_weight 1.0 --flow_recipe_t_min 0.5 --manifest_path data/manifests/subjval/manifest_subjval_seed0.json --cache_dir data/caches/xyz_seq_subjval --device cuda:0
```

- 依赖：NTU 归一化基准 `runs/20260926_single-person-baseline_subjval_s0/train/model000005000.pt`；PGait 读出用同 seed 的 `runs/20261107_phase-gait-v4b_subjval_s0/train/phase_gait.pt`；对照 C 为 `runs/20261129_turnstart-C_subjval_s0`，PL 为 `runs/20261129_ihpre-PL_subjval_s0`。

## 结论

- H-val mpjpe（ode0）.16460（C .16844）；train/H-val 差距 train .13383 → H-val .16460（+23.0%）。
- 3 seed 合判（按预登记）：**无效**——mpjpe −2.2%、3 seed 全赢，但漏接触 52.3 > 1.1×C（41.3）；出拳手臂比 C、PL 更收。结果 `docs/ai/context/20261130-145500-ntu2p-interhuman-ntu-joint-training-result.md`。
