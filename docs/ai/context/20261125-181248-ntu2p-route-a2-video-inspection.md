# 路线 A2 视频目视检查（H-val seed 0，固定审查例）

用户 2026-11-25 要求查看本轮结果视频。只读已有导出数组，用 `scripts/render_ntu2p_compare_video.py` 渲染，无训练、无新评价。

## 产物

`results/forecasting/ntu120_label/ntu2p_jitflow/subjval/gaitjoint2_s0/videos/`（mp4 不入库），四栏依次为 GT、BR:ode0、BR + PGait v4b、J2 + 联合 PGait；审查例同 `phase_gait_v4b_s0/cases.json`。数组来源：`footloss_s0/BR_ode0_arrays.pt`、`phase_gait_v4b_s0/PG_ode0_arrays.pt`、`gaitjoint2_s0/J2PG_ode0_arrays.pt`（三者样本顺序一致）。

## 逐例（每例抽第 10/20/30/40/50/60 帧目视，未逐帧看完整运动）

| 例 | mpjpe（BR / v4b / A2） | 目视 |
|---|---|---|
| #010 走开 | .175 / .175 / .160 | v4b 与 A2 很接近；蓝方三者都走得不够远 |
| #216 一起搬东西 | .179 / .177 / .181 | BR 红方大弓步拖线；v4b、A2 脚在身体下方；A2 红方脚印更集中，脚动得比 v4b 和 GT 少 |
| #194 跟随 | .333 / .334 / .354 | 三者都失败：领头者几乎不前进，结尾两人重叠；A2 未改善 |
| #028 推人 | .201 / .201 / .199 | 三者被推者都不后仰、膝不弯；BR 脚拖连续线，v4b、A2 部分成点 |

## 结论

- A2 在画面上没有看出优于当前第 4 项；#216 脚部活动更少，与步数 2.10 → 1.86 方向一致（单例目视，不能代替全体指标）。
- seed 0 是 A2 唯一低于 BR:ode0 的 seed（整体 .16880 vs .16911；s1、s2 高 0.48%、0.11%），不能据本组视频或 seed 0 数字认为 A2 更好。
- 主线与 A2 的"无效"判定不变。
