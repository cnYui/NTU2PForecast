# 工作区目录整理结果（NTU2PForecast + ReGenNet）

设计 `20261130-094625-workspace-reorganization-design-and-plan.md`；ReGenNet 侧设计与盘点见 ReGenNet `docs/ai/context/20261130-104500-workspace-reorganization-design-regennet.md`、`20261130-102000-workspace-reorganization-inventory-regennet.md`。

## 用户决定（2026-11-30）

- 两个仓库都整理，历史产物全部按新规则迁移。
- 先提交其它会话在 NTU2PForecast 的未提交工作再迁移。已提交到 `chore/ntu2p-research-20261113-20261129`（453d6b1，叠在 PR #5 分支上）。其中的导师称呼与原话改为转述；预测数组、视频封面、派生缓存与两个一次性分析脚本不入库，按该工作所属会话的说明处理。
- ReGenNet 2026-11-27 09:52 删除 120 个 run 的 model 权重：用户确认是有意删除。只剩的 opt*.pt（1080 个，约 42 GB）在迁移时删除，磁盘可用空间从 93 GB 增加到 134 GB。
- NTU2P 的 xyz 序列缓存留在 ReGenNet `data/caches/`，NTU2PForecast 的软链接改指新位置。

## 结果

| 仓库 | runs | experiments | data | 说明 |
|---|---:|---:|---|---|
| NTU2PForecast | 84 个 run（22 GB） | 35 个（1.6 GB） | manifests 2 份、caches 4 个（其中 2 个为指向 ReGenNet 的软链接） | 486 个评价文件归入各 run 的 `eval/`、`logs/`；590 个文件归入实验；640 个已跟踪文件以重命名入库 |
| ReGenNet | 324 个 run（13 GB） | 24 个（1.5 GB） | 13 项（3.3 GB） | 459 条评价归入各 run；git 只跟踪各 README 与两个索引 |

- 每个 run 有自动生成的 `README.md`，内容包括实验-配置、划分、种子、旧路径、权重清单、评价组和相关文档。`runs/INDEX.md`、`experiments/INDEX.md` 为总索引。
- NTU2PForecast 的 `results/verify/`（11-03 提取项目时的 3 个验证 json）不在规则内，单独移到 `experiments/20261103_extraction-verify/`。

## 代码

- 新增 `utils/paths.py`（两个仓库各一份）：
  - 定义新目录约定。
  - `resolve_legacy` 把旧路径解析到新位置：NTU2PForecast 按迁移规则，ReGenNet 按逐文件映射表；NTU2PForecast 也能解析 ReGenNet 的旧绝对路径。
  - `resolve_legacy_args` 在命令行入口统一解析参数里的旧路径。
  - `LegacyPath` 让旧驱动的 `BASE / ...`、`SAVE / ...` 在使用时才解析。
- NTU2PForecast 共改 54 个文件：
  - manifest、缓存默认值换成常量。
  - `run_ntu2p_jitflow` 的 `BASE`、`SAVE` 换成 `LegacyPath`，23 个驱动从它导入，因此无需逐行改写。
  - 所有入口解析参数后再解析旧路径。
- ReGenNet 共改 82 个文件，都是机械替换：纯字符串常量改为解析后使用，`Path("save|results/…")` 根路径改为 `LegacyPath`，入口统一解析参数。带 `{}` 的模板路径只出现在已停止研究线的检查脚本里，保持原样。
- 迁移脚本：两个仓库的 `scripts/reorganize_workspace.py`（默认只检查，`--apply` 执行）。ReGenNet 另有只读盘点脚本 `scripts/inventory_workspace_for_reorganization.py`。

## 验证

- **旧命令重跑主线评价**：在 NTU2PForecast 用 11-07 日志里的原始命令重跑原协议 test 的 BR:ode0 + PGait v4b seed 0，命令中全部是旧路径。mpjpe、xyz_mse、xyz_mae 与迁移前记录逐位相同（.17935081、.02874409、.08673756），而且没有重新建出 `save/`、`results/`。
- **映射覆盖**：两个仓库的映射都覆盖全部文件，无未匹配项、无目标冲突，迁移后旧目录为空并已删除。
- **代码与路径**：所有改过的 `.py` 都能编译；主要驱动与入口能导入；`PROTOCOLS` 等路径解析到新位置。NTU2PForecast 的全部软链接有效。

## 已知限制

- 历史文档里的旧路径不改写（仓库规则），靠映射表与 `resolve_legacy` 查找。AGENTS.md 已把环境、数据、参照权重、主线权重改为新路径；历史条目中剩余的旧路径由解析器处理。
- ReGenNet 中 254 个 args.json、310 处存档内部记录的旧路径未改写。graphdiff 与 trackb 会逐字比较这些路径，这两条已停止的研究线若要加载旧 checkpoint，需要另行处理。
- 少数脚本引用的产物本仓库从未有过（NTU2PForecast 里的 J1 / J4-5000、refiner 等 ReGenNet 时期的路径），改前改后都找不到，保持原样。
- 新训练建议直接用 `run_dir(配置, 划分, 种子)` 建目录、把评价写进该 run 的 `eval/`。旧驱动经解析也会落到 `runs/<今天>_…`，但它们写组级评价的目录会落到 `experiments/`。
