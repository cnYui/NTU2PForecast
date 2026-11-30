# 会话上下文：NTU2P MPJPE + FID 评估（2026-11-26，交接用）

## 起因与用户决定

- 2026-11-25 导师回复：认可"3 BR:ode0 脚滑、4 BR:ode0 + PGait 迈步但 MPJPE 略高"的取舍解释，必要时可牺牲一些自然度换精度；要求同时报告 MPJPE 与 ReGenNet 也用过的 FID，以数值确认博弈，各比较方法都要给出。
- 用户依次决定："写 FID 方案" → "开工，重训 1" → "发给老师" → "提交并开 PR" → 公开仓库里导师原话"改为转述后提交" → "先不合并"。

## 做了什么

1. 设计与预登记：`docs/ai/context/20261126-105120-ntu2p-fid-evaluation-design-and-plan.md`。
2. 方法 1（ReGenNet 移植版 rot6d 扩散）权重 8 月已清理，在 ReGenNet 仓库按原 `args.json` 重训（seed 0、5000 step），取 step 4000、DDIM50 导出 test：mpjpe .5797（原 .5307，+9%，训练非逐位确定）。
3. FID 识别网络：ReGenNet 同款 STGCN 结构，输入换成 29 关节 xyz（身体 25 + 每手 index1/pinky1），观测 10 + 预测 50 帧，场景规范系；受试者留出 train 训练、H-val 选 checkpoint，AdamW lr 1e-4 batch 64。3 个种子 test GT top1 .895/.897/.910，全部过门槛后冻结。
4. 敏感性检查（先于方法 FID 记录）：`20261126-151545-ntu2p-fid-recognizer-and-sensitivity-result.md`。GT 腿随骨盆滑行时 FID 只增加 2.8–6.8（3 个识别网络中 2 个判为可见），1 cm 抖动看不出，copy-last 约 300；FID 对脚步只弱敏感。
5. 结果：`20261126-153704-ntu2p-fid-evaluation-result.md`。原协议 test、识别网络 s0：

| 方法 | MPJPE | FID | 滑行帧比 | 步数 |
|---|---:|---:|---:|---:|
| 1 ReGenNet 移植版（重训） | .5797 | 252 | .490 | .08 |
| 2 FD2 | .1805 | 38.7 ± 3.5 | .203 | 1.46 |
| 3 BR:ode0 | .1791 | 43.1 ± 1.3 | .194 | 1.38 |
| 4 BR:ode0 + PGait v4b | .1799 | 36.1 ± 1.0 | .035 | 2.09 |
| 独立单人 baseline | .2397 | 121 | .587 | .03 |
| copy-last | .2960 | 318 | — | — |
| GT（训练集对 test FID 23.1） | 0 | 0 | .030 | 2.19 |

   - 4 相对 3：MPJPE +0.46%，FID −16%；3 种子配对 bootstrap CI 全 < 0，另两个识别网络 −10%/−13%，判为 FID 确认博弈（差异全来自 6 个腿关节）。
   - 3 的 FID 比 2 高（稳健）；2 与 4 先后随识别网络变化，分不出。
6. 2026-11-26 21:41 JST 已把上表、结论和散点图发给导师。
7. 提交与 PR：分支 `feat/ntu2p-fid-eval`，提交 d06af4a（18 文件），PR https://github.com/cnYui/NTU2PForecast/pull/5 ，OPEN、可干净合并、无 CI；用户决定先不合并。公开仓库中老师原话与回复全文已改为转述。

## 产物位置

- NTU2PForecast 代码：`model/ntu2p_stgcn.py`、`train/train_ntu2p_fid_recognizer.py`、`eval/eval_ntu2p_fid.py`、`scripts/plot_ntu2p_fid.py`。
- 识别网络权重（不入库）：`save/forecasting/ntu120_label/ntu2p_fid_recognizer_stgcn_s{0,1,2}/recognizer.pt`（sha256 见各 `metrics.json`）。
- 结果：`results/forecasting/ntu120_label/ntu2p_fid/`（json/md 已入库；散点图 `mpjpe_vs_fid_rec_s0.png` 与日志不入库）。完整命令参数 `methods_cli_args.txt`。
- 方法 1（ReGenNet，git 忽略）：权重 `save/forecasting/ntu120_label/ntu2p_diffusion_o10_p50_ldm_inter_fidretrain_s0_5000/`，test 指标与 800 MB 数组 `results/forecasting/ntu120_label/ntu2p_diffusion_o10_p50_ldm_inter_fidretrain_s0_5000_test_step4000_ddim50/`。
- 2/3/4 的 test 预测数组：`results/forecasting/ntu120_label/ntu2p_jitflow/original/{bandflow_test,phase_gait_test}/`。

## 本地状态（2026-11-30 查看）

- NTU2PForecast 检出在 `feat/ntu2p-fid-eval`（不是 main）。工作区还有其它会话的未提交改动：`AGENTS.md`（+26 行，含 11-16 与 11-29 的条目）、`data_loaders/forecasting/ntu2p_xyz_seq_cache.py`（11-29 改）、`eval/eval_ntu2p_v2.py`、`train/train_ntu2p_jitflow.py`，以及约 89 个未跟踪文件（11-13～11-29 的文档、脚本、结果，最新为 11-29 InterHuman 预训练与短序列实验）。这些不属于 PR #5，须由对应工作另建分支提交；切回 main 时会随工作区带走。
- ReGenNet：`main`、干净，最新 230c321。

## 待办 / 注意

- PR #5 合并时机由用户决定；合并后本地切回 main 并同步。
- 若导师追问：FID 绝对值不能与 ReGenNet 论文比较；方法 1 是重训版；FID 对脚滑只弱敏感，自然度需同时看滑行帧比与步数。
- 联合训练 A2 只有 H-val（247 < 特征维 256），未纳入 FID。
