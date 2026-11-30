# 工作区目录整理：设计与计划（按"每次训练一个文件夹"）

本文只是方案，尚未移动任何文件。

## 起因

用户 2026-11-30："当前项目的文件夹你看下应该如何进行整理，我需要是直观的，规范的文件夹，每一次的训练的全部内容都要存放在不同的文件夹中"。

## 现状（2026-11-30 盘点）

- **代码**：`data_loaders/ model/ train/ eval/ utils/ scripts/`，结构清楚，不在整理范围内。
- **一次训练的内容分散在 3–4 处**，例如原协议 BR seed 0：
  - 权重、参数、训练日志：`save/forecasting/ntu120_label/ntu2p_bandflow_original_BR_s0_10000/`
  - 评价 json 与预测数组：`results/forecasting/ntu120_label/ntu2p_jitflow/original/bandflow_test/BR_ode0_s0{.json,_arrays.pt}`
  - 驱动日志、多种子汇总：同级的 `*_driver.log`、`*_summary.{json,md}`
  - 结论：`docs/ai/context/` 下的时间戳文档
- `save/forecasting/ntu120_label/` 下有 84 个 run，平铺在一起；命名风格不统一（`_s0_10000`、`_subjval_s0`、`_K6_subjval`），没有日期。
- `results/forecasting/ntu120_label/ntu2p_jitflow/`（16 GB）名字是历史遗留：后来所有实验（bandflow、步态、FID 以外）的评价都放在这里，其 `subjval/` 下有 41 个子目录和 37 个散落的 json/md/log。一个评价目录常包含多个 run 的结果（如 `subjval/bandflow_s0/` 同时有 B、BR、J3、FD2ref 的评价）。
- 数据缓存、manifest 与评价结果混在 `results/` 里（`ntu2p_xyz_seq_cache*`、`ntu2p_subjval/`、`ntu2p_interhuman_xyz_cache/` 等）。
- 说明页（html、视频封面）在 `results/forecasting/ntu120_label/ntu2p_bandflow/*_page/`，部分已入库（`results/` 下共 452 个已跟踪文件）。
- 路径硬编码：约 30 个 `.py` 文件中共 66 处 `"save/forecasting…"` / `"results/forecasting…"`；文档中约 175 处路径引用。
- 当前没有正在运行的训练或评价进程。工作区里有其它会话（11-13～11-29）的未提交改动，其中的驱动脚本也写死了旧路径。

## 目标结构

```text
NTU2PForecast/
├── README.md                 新增：目录说明、命名规则、去哪里找什么
├── AGENTS.md / CLAUDE.md
├── data_loaders/ model/ train/ eval/ utils/ scripts/      代码，不动
├── dataset/  body_models/    外部原始数据（指向 ReGenNet 的软链接），不动
├── data/                     本项目生成的只读输入
│   ├── manifests/            original_seed0.json、subjval_seed0.json
│   └── caches/               xyz_seq、xyz_seq_subjval、short_seq_subjval、interhuman_xyz
├── runs/                     每次训练一个文件夹（核心）
│   ├── INDEX.md              全部 run 一览（自动生成）
│   └── 20261104_bandflow-BR_original_s0/
│       ├── README.md         目的、训练命令、依赖的 run、结论与文档链接（自动生成，可手补）
│       ├── train/            训练脚本的 --save_dir：args.json、train_log.jsonl、model*.pt、opt*.pt、ema/
│       └── eval/             这个 run 的全部评价：<划分>_<读出>.json、预测数组、图、视频
├── experiments/              跨多个 run 的工作：多种子汇总、对比、诊断、说明页
│   └── 20261126_fid-evaluation/
│       ├── README.md
│       ├── summary.md / *.json
│       ├── figures/  pages/  logs/
└── docs/ai/context/          设计、预登记、结果文档（不动）
```

### 规则

1. **run 命名**：`<训练开始日期 YYYYMMDD>_<实验>-<配置>_<划分>_s<种子>`。划分只有 `original` / `subjval` 两种；步数等写在 `train/args.json` 里，不再放进名字。例：
   - `20261104_bandflow-BR_original_s0`
   - `20261107_phase-gait-v4b_original_s0`
   - `20261126_fid-recognizer-stgcn_subjval_s0`
   - 从 ReGenNet 复制来的参照权重保留原训练日期：`20260926_v2-FD2_original_s0`
2. **一个 run 的东西只放在它自己的文件夹**：权重、参数、训练日志在 `train/`，评价在 `eval/`。
3. **依赖多个 run 的评价**（如 BR 主体 + PGait 步态模块）放在后训练的那个 run（PGait）的 `eval/`，README 写明依赖的 BR run。
4. **跨 run 的东西**（多种子汇总、方法对比、FID、诊断、说明页、驱动日志）放 `experiments/<日期>_<名称>/`，README 列出用到的 run。
5. **`train/` 内部布局不改**：训练脚本只换 `--save_dir`，`ema/model*.pt` 等相对位置不变，加载代码不受影响。
6. **入库规则**：`runs/*/README.md`、`runs/INDEX.md`、`runs/*/eval/*.json|*.md`、`experiments/**` 的 md/json/html 入库；`*.pt`、`*.png`、`*.mp4`、`train/` 下的日志与权重不入库（沿用现有 `.gitignore` 规则）。

## 迁移方式

1. **先出映射表，不移动**：新增 `scripts/reorganize_workspace.py`，默认只做 dry run，输出 `docs/ai/context/<时间戳>-workspace-reorganization-mapping.csv`（旧路径 → 新路径 → 依据）。
   - run 名字由 `args.json` 的创建时间与原目录名解析。
   - 评价文件按文件名前缀（B / BR / J3 / FD2ref / PG 等）和种子分配到对应 run 的 `eval/`。
   - 无法自动判断的进 `experiments/<日期>_<原目录名>/`，并在映射表里标出，请用户过目。
2. **用户确认映射表后执行**：同一文件系统内 `mv`（瞬间完成，不复制 23 GB）；已入库文件用 `git mv`。执行前确认没有训练/评价进程在跑。
3. **代码改路径**：新增 `utils/paths.py`（`DATA`、`RUNS`、`EXPERIMENTS` 常量和 `run_dir(name)`），把 66 处硬编码换成它；驱动脚本按新规则命名 run。
4. **历史文档不改**（仓库规则禁止修改历史文件）：`runs/INDEX.md` 和映射表提供"旧路径 → 新路径"查找；AGENTS.md 只更新路径说明与主线权重路径。
5. **不在旧位置留软链接**：留了 `save/`、`results/` 就还在，达不到"直观"的目的。
6. **验证**：
   - 映射表覆盖原 `save/`、`results/` 的每个文件，移动后两个目录为空才删除。
   - 每个 run 都有 `train/args.json` 与终点权重。
   - 用新路径重跑一次主线评价（PGait v4b 原协议 seed 0），mpjpe 应与记录的 .17935 一致。

## 风险与前提

- **其它会话的未提交改动**：11-13～11-29 的驱动脚本写死旧路径，迁移后它们按旧路径找不到权重。建议先把那些工作在各自分支提交，再迁移；迁移时一并改它们的路径（这些文件需要它们的主人确认）。
- 历史文档、旧命令里的路径会失效，只能靠映射表查。
- ReGenNet 仓库（`save/` 47 GB、`results/` 12 GB）不在本方案范围内。NTU2P 研究已迁出，那边属于存档；需要的话另做方案。

## 待用户决定

- 整理范围：只整理 NTU2PForecast（推荐），还是连 ReGenNet 一起。
- 历史产物：全部按新规则迁移（推荐），还是只对今后的新训练用新规则、旧的整体放进 `archive/`。
- 时机：先等其它会话的未提交工作提交后再迁移（推荐），还是现在就迁移。
