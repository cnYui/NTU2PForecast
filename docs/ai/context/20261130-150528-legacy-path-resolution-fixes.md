# 旧路径解析修复（NTU2PForecast，PR #7 的跟进）

接 `20261130-102909-workspace-reorganization-result.md`。ReGenNet 的同类改动经过三轮本机审查（ReGenNet PR #44、#45，记录见 ReGenNet `docs/ai/context/20261130-134713-…`、`20261130-140006-…`、`20261130-145506-…`）。按其中查出的问题逐类排查本仓库后，用户 2026-11-30 要求一并修复。

## 问题

1. **旧目录被整体解析。**
   - `save/forecasting/ntu120_label` 被解析成 `runs/`，`results/forecasting/ntu120_label` 被解析成 `experiments/`。
   - 多个 run 共用的评价组目录（如 `ntu2p_jitflow/subjval/bandflow_s0`）被整体解析到实验目录，而组里的文件按规则分别迁到了各 run 的 `eval/`。
   - 命令行参数在入口处就被整体解析了，之后再在它下面拼文件名或 glob，就找不到已迁走的文件。
2. **规则外旧名的兜底命名违反规范，且日期不稳定。**
   - 划分记为 `legacy`、种子固定为 0、步数混进配置名。
   - 日期每次解析都取当天，跨午夜后同一个旧路径会落到两个 run。
   - 规则内的名字会丢弃步数，于是同配置但步数不同的新版本会写进旧 run。
3. **`run_dir()` 遇到同名 run 直接复用，并且训练脚本不拒绝已有 run，可能覆盖历史记录。**
4. **存档里记录的旧路径不会被解析，`train_ntu2p_v2.py`、`train_ntu2p_jitflow.py` 也没有接入命令行参数解析。**
5. **零碎问题。**
   - 新加的 `utils.paths` 导入让 5 个原本可以直接运行的脚本依赖 PYTHONPATH。
   - README 的权重清单把 `opt*.pt`（优化器状态）也列了进去。
   - 一次性脚本 `ih_missed.py`、`train_gap2.py` 随迁移入了库；按其所属会话的说明，它们不应入库。

## 修复

- **`resolve_legacy` 先查迁移对照表，表外的新路径再按迁移规则落位。**
  - 对照表是 `20261130-094625-…-mapping-ntu2pforecast.csv`，kind 为 run/data 的条目按目录处理。代码依赖这张表，须长期保留。
  - 以下目录整体解析时抛 `LegacyAmbiguousError`：两个旧根、对照表里内容分散到多处的目录、匹配评价组规则的目录。
  - `resolve_legacy_args` 遇到这类目录参数时保留旧写法。
  - 新增 `legacy_join`、`legacy_listdir`、`legacy_glob`，用于拼出完整旧路径后再解析。
  - `LegacyPath` 新增 `mkdir`、`exists`、`joinpath`；对分散目录 `mkdir` 时，目录建在按规则的落位处。
- **旧 run 名的命名。**
  - 规则外的名字按 `<配置>_s<种子>[_<步数>][_<后缀>]` 解析：取最后一个 `_s<种子>`，步数和后缀保留为区分后缀，划分按名字判断。
  - 规则内的名字，如果同配置的已有 run 在 args.json 里记录的步数不同，就加步数后缀。
  - 新 run 的日期在进程内只取一次；同名 run 已存在（任意日期）时复用。
- **防止覆盖已有 run。**
  - `run_dir()` 默认报错，续训或补评价时传 `exist_ok=True`。
  - 新增 `refuse_existing_run`，已接入 v2、jitflow、jitflow_grpo、residual_refiner_xyz、fid_recognizer 五个训练入口。phase_gait、root_intent 不写 args.json，没有接入。
- **底层加载函数解析存档里的旧路径。**
  - 涉及 manifest、xyz 缓存、检索库，以及 v2、canon refiner、InterMixer、jitflow、residual refiner 的 checkpoint。
  - `analyze_ntu2p_graphdiff_results` 改用 `legacy_glob` 和 `same_path`；`analyze_ntu2p_jitflow_results` 改用 `LegacyPath`。
- **驱动。**
  - v2_screen 的汇总改为逐文件解析，并从上一次汇总里补回迁移后新训练的配置（排除免训练参考行）。
  - articulation stage1 的汇总在新表行数少于已有表时不再覆盖。
  - diag、plot 脚本里写死的旧路径改为先解析再用。
- **其它。**
  - `train_ntu2p_v2.py`、`train_ntu2p_jitflow.py` 接入 `resolve_legacy_args`。
  - 5 个脚本在导入前把仓库根目录加入 `sys.path`。
  - README 生成器不再把 `opt*.pt` 算作权重，并重写了 53 个 run README 的权重行。runs/INDEX.md 的“有/无”权重列不受影响，没有改。
  - 两个一次性脚本取消跟踪，文件仍留在磁盘上。
- **AGENTS.md** 同步更新目录规范中 `run_dir` 与旧路径解析两条。

暂存时只放本修复的改动。进度回顾会话在 AGENTS.md、两个 INDEX.md、`train_ntu2p_jitflow.py` 里留有未提交的改动，它们留在工作区，由用户决定是否提交。

## 验证

- `utils/paths.py` 功能检查 28/28 通过，覆盖：
  - 对照表命中。
  - 6 种分散目录整体解析报错。
  - 评价组内已迁的文件和新文件。
  - 规则外命名、规则内的步数后缀。
  - 跨午夜与隔天续跑（在临时副本里模拟）。
  - `run_dir` 的报错与复用、`refuse_existing_run`。
  - 参数解析、`same_path`、`legacy_glob`、`LegacyPath`、ReGenNet 旧绝对路径。
- 50 个入口用 PYTHONPATH=. 跑 `--help` 全部正常。另有 4 个脚本不设 PYTHONPATH 直接运行也正常。
- bandflow 驱动在进程内算出的 run 权重，以及 subjval/original 各评价、日志、汇总的路径，都指向已迁移的现有文件。
- 用 11-07 的原命令（参数全是旧路径）重跑原协议 test 的 BR:ode0 + PGait v4b seed 0：mpjpe .17935081、xyz_mse .02874409、xyz_mae .08673756，与迁移前、迁移后两次结果逐位相同。
- 全程未重建 `save/`、`results/`。

## 独立审查后的修订（同日）

提交前请独立子代理审查暂存的 diff。它报告 1 个阻断、3 个主要、9 个次要问题，每条都附了实测复现。修订如下：

- **`run_dir()` 恢复为“已有则返回”（阻断）。**
  - 默认报错时，`scripts/run_ntu2p_ih_joint.py` 这类驱动每用一次路径就调一次 `run_dir`，第二次调用就失败。
  - 防止覆盖改由训练入口负责。
- **`refuse_existing_run(save_dir, args)` 改为核对配置。**
  - 一律拒绝时，中断后重训、v2_screen 的“未完成 run 从头重训”、冒烟测试重跑都会卡住。
  - 现在只比较本次命令行里的参数。路径参数按迁移前后的同一文件比较，训练中才追加进 args.json 的统计量不参与比较。配置不同就拒绝，相同则视为重跑同一 run。
  - `fid_recognizer --overwrite` 跳过这项检查。
- **分散目录参数改为 `LegacyStr`。**
  - 之前保持纯旧写法，写输出的脚本拿去 `mkdir` 就会重建 `results/`。
  - 现在取值为按迁移规则的落位处，`legacy_text` 保留旧写法，供逐文件解析。
  - 命令行里的绝对旧路径（本仓库的和 ReGenNet 的）也会解析。
- **`LegacyPath` 的副作用与 `exists`。**
  - 解析时只在 run 目录已存在时补建 eval/logs 子目录，只读检查不再造出空 run。
  - `exists()` 不再建目录；对分散目录，看其下有没有条目。
- **命名。**
  - 判断步数后缀时，看同配置、同划分的任一种子：新种子 s3 跑 5000 步会得到 `-5k`，不会和 10000 步的同名配置混在一起。
  - 规则外的旧名去掉 `ntu2p_` 前缀和划分名，只在需要区分版本时才加步数后缀。
  - 参照权重的原训练日期不再套到新种子上。
- **整体平移的目录**（如 `ntu2p_fid`、`ntu2p_gait`）整体解析时，查找也包含目录自身，结果与逐文件解析一致。
- **`legacy_listdir` 与 `legacy_glob`。**
  - 评价组目录会列出迁移后按规则写进各 run `eval/`、`logs/` 的新文件。
  - `legacy_glob` 匹配到分散子目录时返回 `LegacyStr`，不再报错。
- **articulation stage1 的汇总**改为与已有表按 `(run, step)` 合并。之前行数少于已有表就不写，导致新结果进不去。

修订后的验证：
- 功能检查 39/39 通过，新增项覆盖以上每条修订。
- `run_ntu2p_ih_joint.paths(0)` 反复调用都返回同一个 run。
- stage1 合并只替换同键行。
- ReGenNet 的同类问题另行修复，见 ReGenNet PR #46。

## 第二轮复核后的修订（同日）

同一审查子代理按修订后的暂存区复核：上一轮的问题大多已修好，但修订又引入 2 个主要、4 个次要问题。修复如下：

- **恢复解析时为 eval/logs 文件补建父目录（主要）。**
  - 问题：上一版只在 run 目录已存在时才补建。可旧驱动往往在训练前就打开日志，于是 bandflow、turnstart、labelclean、shortseq、ihpre、footloss 等驱动对新种子都会直接报 FileNotFoundError。
  - 只读的 `exists()` 仍不建目录。
- **`refuse_existing_run` 拒绝已训完的 run（主要）。**
  - 问题：v2_screen 判断“训完”要求 raw 与 ema 终点权重都在，而 v2-FD2 参照 run 只有 ema，于是会被当作未完成；配置又相同，上一版会放行重训，覆盖参照权重。
  - 修复：args.json 记录的步数对应的终点权重（`model<步数>.pt` 或 `ema/` 下）只要已存在，就一律拒绝。
- **参数在旧记录里缺失时，取值等于解析器默认值即视为相同。**
  - 问题：后来新加的选项在旧 args.json 里没有，上一版会因此误拒。
  - 修复：训练入口把自己的 `build_arg_parser()` 传进来做比较。
- **允许重跑时，上次的 `train_log.jsonl` 改名为 `.interrupted-<时间>`**，不与本次的日志混在一起。
- **新增 `legacy_text()`。** `LegacyStr` 经 `os.path.join`、`Path` 拼接或 `str()` 会丢失旧写法，在分散目录下拼子路径前要先取出旧写法。
- **AGENTS.md 中前后矛盾的一句已改正。**

验证：
- 功能检查 42/42，新增的检查项：
  - 已训完的 run 即使配置相同也拒绝。
  - 用较早的 turnstart 记录、按当前代码的解析器重建参数，同配置重跑被允许，旧日志改名留存。
  - 路径写法不同视为同配置；配置不同则拒绝。
  - 新种子的日志能直接打开（在临时目录里做）。
- 50 个入口的 `--help` 全部正常；测试没有在仓库里留下目录。
