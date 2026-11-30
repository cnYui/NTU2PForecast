<!-- prune:keep -->

# 入口精简：删除 AGENTS.md，CLAUDE.md 只留目录与命名规范（NTU2PForecast）

## 起因

2026-11-30 用户先让 ReGenNet 删除 AGENTS.md、只保留最简的目录与命名规范（ReGenNet PR #48），随后要求“NTU2PForecast 的入口也同样精简”。ReGenNet 那次精简后，审查提醒提交流程等约束只剩在归档里；用户确认保持最简，不再加回。

## 决定

- **入口**：删除 `AGENTS.md`；`CLAUDE.md` 由指向它的软链接改为普通文件，只写最简的目录与命名规范。
- **归档**：原入口全文照抄在本文末尾。项目定位、稳定约束、环境与数据、实验协议、当前研究入口等节，以后只在这里查。
- **原 AGENTS.md 取哪一版**：#8（JL 联合训练）从 #7 的 2e29b25 切出，没有 #7 后来的 d2d3f0d。本分支先合并两者，以合并后的 AGENTS.md 为准，这样本 PR 合入时不会与 #7、#8 对 AGENTS.md 的修改冲突。合并后的版本与主工作区中两者叠加的 AGENTS.md 逐字节相同。
- **其它引用**：`.gitignore` 注释里“参照权重可按 AGENTS.md 重新复制”改为指向本文。本仓库没有 CI 和每日清理脚本，不需要改别的代码。

## 验证

- 本文末尾代码块与删除前的 AGENTS.md 逐字节一致（`diff` 无差异）。
- 合并 #7、#8 后的 AGENTS.md 与 `train/train_ntu2p_jitflow.py`，都与主工作区里两者叠加后的文件逐字节相同。
- 除历史 context 文档外，仓库里已没有引用 AGENTS.md 的文件（`git grep`）。
- 本提交只改 `CLAUDE.md`、`AGENTS.md`、`.gitignore` 与本文，不含数据、权重或密钥。

## 原 AGENTS.md 全文（删除前，#8 ece7c7d 合并 #7 d2d3f0d 后，112 行）

````markdown
# NTU2PForecast AI 入口

> **只修改 `AGENTS.md`。** `CLAUDE.md` 是指向本文件的软链接（Claude Code 读 `CLAUDE.md`，Codex 等读 `AGENTS.md`）；不要编辑、删除或替换 `CLAUDE.md`。

## 项目定位

从 `/home/rpartx3080/CodeSpace/ReGenNet`（2026-11-03，分支 `feat/ntu2p-jit-flow-rl` 工作区）提取的 **NTU120 双人 xyz 动作预测**训练代码：观测 10 帧 → 预测未来 50 帧（20 fps），条件为 26 类动作标签，paired 双人 55 关节 xyz。只保留当前主线 v2+FD2 与 JiT 流的训练/评价链路；InterHuman、CMDM、旧 rot6d 扩散、接触图纠正器（graphdiff）等未提取，需要时回 ReGenNet 查。提取记录见 `docs/ai/context/20261103-214547-project-extraction-from-regennet.md`。

## 稳定约束

- 默认使用中文；文档、计划、总结和代码注释均使用中文，除非用户明确要求英文。
- 实现前必须先完成 design / plan；把上下文、决策、取舍和结果写入 `docs/ai/context/`，新增文件只建 `YYYYMMDD-HHMMSS-文件名.md`，不修改、不重命名历史文件。
- 代码注释写原因，不写过程；优先函数式、复用现有模块，保持 KISS/DRY。
- 训练、评价与分析产物一律按下方「目录与命名规范」存放和命名（每次训练一个 `runs/` 文件夹），不得写回 `save/`、`results/`。
- 训练必须显式 `--device cuda:0`，禁止 CUDA 不可用时静默回退 CPU。GPU 是与其它会话共享的单张 RTX 3080 10GB，启动前先看 `nvidia-smi` 上的外部进程。
- 等待后台进程用 PID 或完成标记，**不要用 `pgrep -f` 模式**（曾因此死锁 3.5 h）。
- 不声称 multi-person forecasting、interaction-aware、DCT+扩散、接触图或 RL 微调扩散首创。
- 代码托管：GitHub **公开**仓库 https://github.com/cnYui/NTU2PForecast （用户 2026-11-05 选择公开）。在 feature 分支提交后向 `main` 提 PR，没有自动合并 CI；提交前确认不含密钥与数据。上游 ReGenNet 的 MIT 许可证见 `LICENSE`。记录 `docs/ai/context/20261105-092449-github-public-repo-and-pr.md`。

## 目录与命名规范（训练与评价必须遵守；用户 2026-11-30 确认）

- **每次训练一个文件夹**：`runs/<YYYYMMDD>_<实验-配置>_<划分>_s<种子>/`。
  - 日期是训练开始日期。`实验-配置` 由小写实验族加配置代号组成，内部只用 `-`，不用 `_`，例：`bandflow-BR`、`phase-gait-v4b`、`fid-recognizer-stgcn`。
  - 划分：`original`（原协议）或 `subjval`（受试者留出 H-val）；其它数据用数据集名，如 `interhuman`。种子写 `s0`、`s1`……
  - 步数和超参数不进名字，记在 `train/args.json`。同一配置、划分、种子要再训不同版本时，配置名加区分后缀（如 `bandflow-BR-20k`），不得覆盖已有 run。
  - 用 `utils.paths.run_dir(配置, 划分, 种子)` 建目录，训练脚本的 `--save_dir` 指向 `runs/<run>/train`。同名 run 已存在时它返回该 run（同一 run 的训练、续训、评价可反复调用）；训练新版本须在配置后加区分后缀。写 `args.json` 的训练入口开训前用 `refuse_existing_run` 核对已有记录：命令行配置不同即拒绝，相同则视为重跑同一 run（如中断后重训）。
- **run 文件夹里只放这次训练的东西**：
  - `README.md`（必须）：目的一句、完整训练命令、依赖的 run（如主体 checkpoint、步态模块）、预登记与结果文档路径、结论一句。训练开始时写，有结果后补结论。
  - `train/`：训练脚本 `--save_dir` 的原样内容（`args.json`、训练日志、`model*.pt`、`opt*.pt`、`ema/`），不改内部布局。
  - `eval/<评价名>/`：这个 run 的全部评价（json、预测数组、图、视频）。评价名写清划分与读出，如 `test_ode0`、`subjval_ode0`。
  - `logs/`：驱动打印的训练、评价输出。
  - 依赖多个 run 的评价（如 BR 主体 + PGait 模块）放在最后训练的那个 run 的 `eval/` 里，README 写明依赖了哪些 run。
- **跨 run 的内容**放 `experiments/<YYYYMMDD>_<实验族>/`：多种子汇总、方法对比、诊断、说明页、驱动总日志。它的 `README.md` 列出用到的 run 和对应文档。
- **数据**在 `data/`（`data/manifests/`、`data/caches/`），只读。新缓存放 `data/caches/<名称>/`，并在 `utils/paths.py` 里加常量，代码里不写散落的路径。
- **索引**：新增 run 或实验后，在 `runs/INDEX.md` 或 `experiments/INDEX.md` 追加一行（名称、实验-配置、划分、种子、有无权重、评价/说明）。
- **不再写 `save/`、`results/`**：新代码不得出现这两个前缀（`utils/paths.py` 负责解析旧路径，除外）。旧驱动和历史文档里的旧路径（`save/forecasting/ntu120_label/...`、`results/forecasting/ntu120_label/...`，以及 ReGenNet 的旧绝对路径）由 `utils/paths.py` 的 `resolve_legacy` 解析：先查逐文件对照表 `docs/ai/context/20261130-094625-workspace-reorganization-mapping-ntu2pforecast.csv`（代码依赖，须长期保留），表外的新路径再按迁移规则落位。入口脚本自动解析命令行参数（含绝对旧路径；内容分散的旧目录得到 `LegacyStr`：取值为新位置，并保留旧写法供逐文件解析），checkpoint、manifest、缓存与检索库的加载函数也会解析其中记录的旧路径；比较新旧两种写法的路径用 `same_path`。内容迁到多个新位置的旧目录（两个旧根、多个 run 共用的评价目录）不能整体解析：命令行参数里的两个旧根保持旧写法，其它分散目录得到 `LegacyStr`（见上）；在其下拼子路径要先拼出完整旧路径再解析（`legacy_join`、`LegacyPath(目录) / 名称`、`legacy_glob`），`LegacyStr` 经 `os.path.join` 会丢失旧写法，需先 `legacy_text()`。不要恢复旧目录。
- **冒烟测试和调试输出**不建 run，放会话临时目录；只有正式训练进 `runs/`。
- **入库**：`runs/*/train/`、`data/caches/`、`*.pt`、`*.png`、`*.mp4`、`*.jpg` 不入库；README、索引、`eval/` 下的小 json/md 入库。
- **删除、移动或改名 `runs/`、`experiments/` 下已有内容，须先得到用户确认。** 整理工具 `scripts/reorganize_workspace.py`；设计与结果见 `docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md`、`docs/ai/context/20261130-102909-workspace-reorganization-result.md`。

## 环境与数据

- Python：`/home/rpartx3080/.local/micromamba/envs/regennet/bin/python`（系统 python3 没有 torch）。所有命令在项目根目录运行。
- `dataset/`、`body_models/` 与两个 xyz 序列缓存（`data/caches/xyz_seq_original`、`data/caches/xyz_seq_subjval`）是指向 ReGenNet 的软链接，只读；不要在本项目里重建或改写它们。manifest 已复制：
  - 受试者留出 H-val（选型用）：`data/manifests/subjval/manifest_subjval_seed0.json` + 缓存 `data/caches/xyz_seq_subjval`（train 1709 / val 247）。
  - 原协议（采纳后复训 + 一次 test）：`data/manifests/original/manifest_seed0.json` + 缓存 `data/caches/xyz_seq_original`（train 1758，test 1253）。
- 参照权重（从 ReGenNet 复制）在 `runs/` 下：FD2 H-val 与原协议各 3 seed（`runs/20260926_v2-FD2_{subjval,original}_s{0,1,2}/train/ema/`）、JiT 流 J3/J4 H-val 3 seed（`runs/20261018_jitflow-J{3,4}-tmix_subjval_s{0,1,2}/train/ema/`）、独立单人 baseline 两份（`runs/20260926_single-person-baseline_subjval_s0/train/`、`runs/20261012_single-person-baseline_original_s0/train/`；训练/评价入口需要 `--baseline_checkpoint`）。

## 实验协议

- 选型只看 H-val；采纳后在原协议上训练 3 seed、**只评估一次 test**，不在 test 上选型。
- 预算：筛选 5000 step（单 seed 噪声约 0.8%，结论须谨慎），最终数字 10000 step × 3 seed；`--ema_decay 0.999`，报告 `ema/` 终点，不在 val 上挑 checkpoint。
- 主指标 paired `xyz_mse / xyz_mae / mpjpe`，同时报告摆动（dct_low/mid/high）、自然度/步态（滑行帧比、步数、相位、穿地、jerk、骨长）、交互时序（`primary_excess_antic`、漏接触），并看审查图；新方案的采纳规则须在看结果前预登记。
- H-val 参照（FD2 EMA 10000 × 3 seed，`experiments/20261103_jitflow-rep10000/subjval/rep10000_summary.md`）：mpjpe .17220 ± .00056，xyz_mse .01938，xyz_mae .08412，jerk 20.40，穿地 .0669，excess_antic .0247。原协议 test：FD2 mpjpe .1805 ± .0005。

## 当前研究入口

- **当前主线（用户 2026-11-07 "并入主线"）：BR:ode0 + 相位流形步态模块 PGait v4b，全部组件参与训练，评价不加任何后处理**。主体为扩散 BR（STG 去噪器 + JiT 流，局部 DCT 11 阶 + 高 t 配方分支，`scripts/run_ntu2p_bandflow.py` 的 `CANDIDATES["BR"]`，读出 ode0），给出 root、髋与上半身；PGait v4b 生成膝/踝/脚掌（`model/ntu2p_phase_gait.py`，`train/train_ntu2p_phase_gait.py --ground_aware --penetration_weight 10 --obs_recon_weight 1.0 --f_steps 12000 --obs_pose_input --anchor_tau 4 --vel_lowpass_order 8 --leg_l2_weight 3.0`，每 seed 约 10 分钟）。评价 `eval/eval_ntu2p_v2.py --flow_readout sample --flow_temperature 0 --gait_head <phase_gait.pt>`，主体与模块同 seed 配对。**原协议 test 3 seed：mpjpe .17989 ± .0005**（BR:ode0 不加模块 .17906，FD2 .18052）、xyz_mse .0290、滑行帧比 .035（GT .030）、步数 2.09（GT 2.19）、左右交替相关 −.30、穿地 .011、jerk 21.0；H-val 3 seed：mpjpe .16894、滑行 .029、步数 2.10。权重：`runs/2026110{3,4}_bandflow-BR_{subjval,original}_s{0,1,2}/train/ema/model000010000.pt` + `runs/20261107_phase-gait-v4b_{subjval,original}_s{0,1,2}/train/phase_gait.pt`。采纳记录与已知局限见 `docs/ai/context/20261107-114111-ntu2p-mainline-adoption-br-ode0-pgait-v4b.md`。**用户 2026-11-07 要求永久去除落脚规划层，之后不得用任何不参与训练的方法（规则后处理、评价时修正等）提分或改善观感**，mpjpe 越低越好、同时视觉自然、脚不漂移，须靠模型架构与损失学到；`utils/ntu2p_foot_planner.py` 与 `--foot_planner` 已删除（git 历史可查），历史驱动中带 `--foot_planner` 的读出不能重跑，只作历史记录（规划层历史：`docs/ai/context/20261104-172527-ntu2p-mainline-adoption-br-ode0-foot-planner.md`、`20261104-182659-ntu2p-mainline-test-result.md`）。新方案以本主线为对照，须报告自然度/步态指标、抽帧目视。
- 上一代主线 v2+FD2（InterMixer 端到端 DCT 回归），入口 `train/train_ntu2p_v2.py`、`scripts/run_ntu2p_v2_screen.py`；H-val mpjpe .1722，原协议 test .1805 ± .0005；结果见 `docs/ai/context/20260926-165932-ntu2p-finger-dedup-result.md`、`20260926-162912-ntu2p-subject-holdout-val-result.md`。
- 上一轮 JiT 流（ReGenNet 2026-10-19，不采纳）：时空图 Transformer 去噪器的确定性端点 mpjpe −3.3% 但 jerk 1.26×；16 样本中位数/均值读出 mpjpe −1.09%/−0.73%（10000 × 3 seed），但 jerk 1.7–2.9×、dct_high 超护栏；单样本 +22%。见 `docs/ai/context/20261019-034335-ntu2p-jitflow-rl-final-result.md` 及其引用文档。
- 用户 2026-11-03 要求：**以扩散网络替换 FD2 的 Mixer 主干与输出头（③④），最终预测由扩散采样生成**，保留规范化、观测编码、DCT 表示、IDCT×ramp 解码、腿流、刚体手与骨架投影。只有多步采样读出（ode0 / median16 / median16t05）可作最终预测，endpoint 与单样本只作参照。设计 `docs/ai/context/20261103-215324-ntu2p-diffusion-full-prediction-design-and-plan.md`。
- 2026-11-03 第 1 阶段（seed0 × 10000）**负结果，未采纳**：局部 DCT 带限到 11 阶（≤2 Hz）使单样本 jerk 55 → 29；再加高 t 配方分支（BR）后，BR:ode0 mpjpe −1.81%、mae −2.6%、jerk 15.4（FD2 20.4）、护栏全过，**只有 xyz_mse +4.4%**（容许 +0.5%）。mse 增量的 86% 来自最差 10 个窗口（采样读出押错整体走向），去掉后只差 +0.68%。J3 新读出 3 seed 全部过不了 jerk；J3:ode0 seed0 −2.12% 而 seed1/2 −0.65/−1.02%，单 seed 结果偏乐观。是否接受 mse 取舍待用户决定，不能自行放宽。结果 `docs/ai/context/20261103-224829-ntu2p-diffusion-full-prediction-result.md`。
- 2026-11-04 用户授权（原话"接受，补 3 seed"）只对 BR:ode0 把 xyz_mse 门限放宽到 1.05×（`docs/ai/context/20261104-090141-ntu2p-bandflow-mse-tolerance-amendment.md`）。**BR:ode0 3 seed 均值在修订规则下通过，H-val 采纳**：mpjpe .16835（−2.24%，逐 seed −1.81/−2.42/−2.47）、mae −2.7%、mse +2.8%、jerk 15.8（FD2 20.4）；原规则下不通过。审查图显示步行以弓步 + 滑行完成、194 号窗两人重叠，1.2–2 Hz 摆动只有 GT 的 26%（FD2 64%），交互时序未改善。BR:endpoint 按原规则全过但不算扩散生成。**原协议复训与 test 尚未执行，须用户确认**。结果 `docs/ai/context/20261104-095145-ntu2p-bandflow-br-ode0-3seed-result.md`；权重 `save/forecasting/ntu120_label/ntu2p_bandflow_subjval_BR_s{0,1,2}_10000/ema/`。
- 2026-11-04 用户要求"腿真正迈步、不漂移，视频效果优先，评价要自己抽帧看"。诊断：GT 经 11 阶 DCT 编解码仍正常迈步，表示不是瓶颈；模型把步相位平均掉，脚随骨盆平移。新增**落脚规划层**（`utils/ntu2p_foot_planner.py`，`eval/eval_ntu2p_v2.py --foot_planner`，不训练，只改双腿膝/踝/脚掌，参数全部来自 train GT）。v1（摆动固定 21 帧，来自带抖动的接触判定）抽帧可见一字马弓步，不通过；v2 摆动按步长自适应（5–12 帧）。BR:ode0 + v2 在 H-val 3 seed：滑行帧比 .191 → .032（GT .034）、步数 1.37 → 1.69、穿地 .067 → .028、mpjpe +0.3%，抽帧目视通过；预登记的"左右交替相关 ≤ −0.25"差一点（−0.245），是否接受待用户决定，参数不再调。结果 `docs/ai/context/20261104-172148-ntu2p-foot-planner-result.md`。规划层不改骨盆走向，194/216 号窗的走错方向、过宽站姿仍在。对比页 `results/forecasting/ntu120_label/ntu2p_bandflow/compare_page/index.html`。
- 2026-11-04 关节级交互图（用户要求"不同关节之间的图神经网络"，让"A 的手碰到 B 的肩之后 B 才后退"）**负结果**：G1（13 个关节组 + 跨人距离边 + 跨人因果）与 G2（再加手—躯干距离曲线、两人最近距离曲线损失）在 H-val seed0 都不过预登记交互判定；推人接触—后退曲线与抽帧显示三者反应时机几乎相同，194 号窗两人重叠仍在。副发现（seed0 上 G1 mpjpe −2.2%、xyz_mse −4.4%）经预登记补 seed1/2 验证**未复现**：seed1/2 均值 mpjpe +0.60%、xyz_mse +2.9%，精度四条全不过，判为 seed 噪声（G1 的 seed 间标准差是 BR 的 2.3–2.6 倍）；不再补 seed，G1 不进 test。结果 `docs/ai/context/20261104-193546-ntu2p-joint-interaction-graph-result.md`、验证 `docs/ai/context/20261104-225520-ntu2p-g1-accuracy-verification-result.md`；设计 `docs/ai/context/20261104-173254-ntu2p-joint-interaction-graph-design-and-plan.md`。单 seed 副发现一律另立预登记、以新 seed 判定。
- 2026-11-05 对照实验"不做 DCT 截断"（BRfull：root/局部均 49 阶 ≈ 直接在 xyz 残差上扩散，H-val seed0）：按预登记**全频更差**——mpjpe 持平（+0.32%）、xyz_mse −0.8%，但 ode0 jerk 15 → 127、单样本 jerk 34 → 590、单样本 2 Hz 以上能量 23×；抽帧可见样本逐帧跳动。DCT 截断的作用是去抖，保留。见 `docs/ai/context/20261105-104346-ntu2p-fullband-diffusion-control-result.md`。
- 2026-11-05 跨人腿部时间 Transformer（XL：两人双腿 × 5 帧块全连接注意力，零初始化修正腿流输出，H-val seed0）**无增量且变差**：ode0+规划 mpjpe +1.95%、xyz_mse +6.4%、接触前超额后退 +53%、漏接触 43→51、左右交替相关 .68→.60；抽帧 #194 两人交叉穿过。跨人腿部连接不是瓶颈，不补 seed。见 `docs/ai/context/20261105-225809-ntu2p-cross-person-leg-transformer-result.md`。
- 2026-11-06 两个单因子图对照（H-val seed0）：**F13 只细分部位**（13 组，无距离边/因果）按预登记"有增量"但只靠精度一条且仅过线 0.12 个百分点（mpjpe −0.92%、mse −0.64%），漏接触 43→51、左右交替相关 .68→.50，补 seed1/2 后**不通过**（seed1/2 均值 mpjpe +1.60%、mse +4.7%，两个 seed 都比 BR 差，见 `docs/ai/context/20261106-125717-ntu2p-f13-seed-verification-result.md`），细分本身无增量；**SK 骨架邻接硬掩码**（GCN 式）无增量，mpjpe +2.5%、超额后退 +30%。见 `docs/ai/context/20261106-100630-ntu2p-fine-parts-and-skeleton-graph-result.md`。
- 2026-11-06 用户要求去掉落脚规划层、把落脚融入训练损失。FS（GT 锁脚权重 0.05→1.0）与 FC（着地概率头 + GT 着地 BCE + 自洽锁脚）H-val seed0、不加规划：滑行帧比 .199 → .056 / .067（规划层 .030），FC 着地帧脚速与 GT 相同；但步数 1.39 → 1.21 / 0.88、站立占比偏高，mpjpe +1.4% / +1.2%，按预登记均"无效"。锁脚学会了，迈步没学会；下一步候选：脚部损失只加在高 t 分支、或加摆动监督（须另立预登记）。主线仍为 BR + 规划层。见 `docs/ai/context/20261106-193836-ntu2p-foot-planting-in-training-result.md`。
- 2026-11-06 落脚融入训练第二版：FH（落脚项只加在高 t 分支）/ FHS（再加 GT 摆动帧脚速度监督）。精度恢复（FHS mpjpe −0.2%），滑行帧比 .065，但步数 0.92 / 0.95、站立占比偏高、漏接触 50 / 57，按预登记均"无效"；目视为脚慢速挪动而非迈步。结论：损失能让脚不跟骨盆平移，但确定性读出学不会离散迈步，问题在读出而非损失（该解读已被 11-07 随机读出轮否定）。见 `docs/ai/context/20261106-210627-ntu2p-foot-planting-v2-result.md`。训练曾因同卡另一会话 TTS 占 5.7 GB 显存中断，已重跑。
- 2026-11-07 随机读出 + 落脚损失：已有 BR/FS/FC/FH/FHS 权重单样本 τ0.3/0.5 × 3 采样种子、不加规划，10 个配置全部"无效"（mpjpe +1.8–6.3%；带落脚损失的模型步数 0.86–1.20 与 τ 无关，BR τ0.5 步数 1.61 但滑行 .149）。否定上一轮"问题在读出"的解读：落脚损失把踝速整体缩小（步行窗支撑底 .13→.06–.08 m/s，摆动峰 1.09→.74–.85；规划层 .008 / 1.62），腿对采样噪声的响应少约 38%；交替相位本来就有，缺的是"支撑停到 0、摆动快速迈出"的形状；表示不是瓶颈（GT 经 K11 编解码步数 2.22）。候选下一步（未做）：可微落脚门端到端训练，或先以 GT 着地序列为条件做 oracle 诊断。主线不变。见 `docs/ai/context/20261107-092638-ntu2p-foot-planting-stochastic-readout-result.md`。
- **2026-11-07 相位流形步态模块 PGait v4b（H-val 通过、原协议 test 已评；用户 2026-11-07 并入主线）**：用户要求去掉规划层、靠架构与损失让脚自然迈步。参照 DeepPhase/PFNN 相位流形、EDGE 接触一致性、Mao 2022 先接触后姿态。结构上用学到的模块替换 BR 的腿：周期自编码器（train GT 腿部特征 → 逐帧相位）；解码器 G 用 GT 相位训练（相位坐标 + 骨盆速度 + 骨盆离观测地面高度 + 观测末帧腿姿 → 6 段骨方向，FK 保骨长，输出着地），带髋下降增强与穿地损失；相位预测器 F（观测 + 主体给出的未来骨盆速度 → 当前相位与未来频率/振幅/偏置，相位由频率积分），用圆周相位、量值、自洽支撑、观测重建、腿部 L2（权重 3，经冻结 G）训练；输出经观测锚定（骨方向残差按 exp(−Δt/4) 衰减）。不加任何后处理。H-val 3 seed 相对 BR:ode0：mpjpe .16835 → .16894（+0.35%，逐 seed +0.38/+0.36/+0.32%）、xyz_mse +0.1%、滑行帧比 .191 → .029、步数 1.37 → 2.10、左右交替相关 −.08 → −.31、穿地 .067 → .023、jerk 20.8，交互指标不变；步态全面优于已删除的规划层。mpjpe 没有下降。模块训练只需约 10 分钟/seed（`train/train_ntu2p_phase_gait.py`），评价 `eval/eval_ntu2p_v2.py --gait_head`。下一步：原协议 test（须用户确认）、主体与步态端到端联合训练以降低 mpjpe、扩展到全身相位。见 `docs/ai/context/20261107-105943-ntu2p-phase-gait-v4-3seed-result.md`（设计 `20261107-095645`，各轮预登记 `101025`/`102015`/`103021`）。**原协议 test（用户授权，3 seed 各评一次）**：mpjpe .17906 → .17989（+0.46%，逐 seed +0.52/+0.42/+0.45%；仍比 FD2 .18052 低 0.35%），xyz_mse +0.3%，滑行帧比 .194 → .035（GT .030）、步数 1.38 → 2.09（GT 2.19）、左右交替相关 −.10 → −.30（GT −.40）、穿地 .038 → .011、jerk 21.0；3 seed 均值通过原判定（seed0 单独 +0.52% 略超）。见 `docs/ai/context/20261107-112431-ntu2p-phase-gait-v4b-original-protocol-test-result.md`。
- 2026-11-13 主线说明页（两泳道架构流程、9 代 test mpjpe 演进、步态小多图、7 例 GT/BR:ode0/当前三栏视频与逐例目视结论）：私有 Artifact https://claude.ai/artifact/PWVE9K98X6AJeXiNWa7J3A ，本地 `results/forecasting/ntu120_label/ntu2p_bandflow/mainline_pgait_page/`（mp4 不入库）；见 `docs/ai/context/20261113-104008-ntu2p-mainline-architecture-and-scores-page-result.md`。
- **2026-11-13 走向诊断与骨盆意图模块 RootIntent v1（负结果，主线不变）**：用户指出 #194 跟随两人走向错、撞到一起，要求解决。诊断（只读已有数组，test BR:ode0 3 seed）：骨盆轨迹全对时 mpjpe −28%，是最大误差源；方向完全错不常见（>45° 占移动者 7%，重叠窗 0.19%），普遍问题是走不够远（速度比中位 0.87，15% 不到一半），且集中在观测中还站着、之后才起步的人（错向者 74–80%）；随机样本里也很少有对的走向。RootIntent v1（独立 Transformer 两人联合 K 模态速度剖面 + 朝向，BR 身体刚体组装到预测轨迹后由 PGait 重生成腿）H-val seed 0 四个候选全部无效（mpjpe +13%~+46%）：初速度基线放大观测跟踪跳变（3 窗偏出 9–29 m），且去掉后独立模块仍弱于 BR 的骨盆（末误差 .348 vs .307，速度比 0.78 vs 0.91，作弊 best-of-6 也只好约 6%，明显过拟合）。#194 的本质是起步时机不可观测，L2 确定性模型把领头者对冲成不动。不补 seed、不继续 v1 结构；下一步候选为 BR 训练加个人空间损失（推荐）或交叉拟合 BR 骨盆 + 精修，待用户选择并另写预登记。见 `docs/ai/context/20261113-111641-ntu2p-root-direction-diagnosis.md`、`20261113-112125-ntu2p-root-intent-design-and-preregistration.md`、`20261113-113750-ntu2p-root-intent-v1-result.md`。
- **2026-11-16 追平 BR:ode0 mpjpe 的四条路线（H-val，全部按预登记判"无效"，主线不变）**：起因是导师问能否让 4（BR:ode0 + PGait）的 mpjpe 成为最低（test 高 0.46%）。诊断：差距全在 6 个腿关节（H-val seed 0 腿误差 .1274 → .1332），近端（预测前 10 帧）更差；步态模块接真实主体时腿误差 .083，BR 的骨盆误差是更大的来源。A1 再微调 3000 step 加联合项（BR 与相位预测器 F 同训，G 冻结）：控制组 C0 多训就比 BR:ode0 差 1.04%，联合项相对 C0 −0.32%、腿误差 −4.1%。A2 总步数不变（第 5001 步起联合，3 seed）：mpjpe 均值 .16858，比 BR:ode0 高 0.14%（v4b 高 0.35%），腿误差 .1249 低于 BR 自己的腿，但步数 2.10 → 1.86 跌破预登记的 1.9（迈步与 L2 的权衡），主体本身比原 BR 高 0.28%，只有 1/3 个 seed 单独不高于 BR:ode0。B 腿 L2 权重 10 / 30 只降 0.06 / 0.14 个百分点，不是杠杆。C 个人空间损失把 #194 最小距离 .189 → .246 m（真实 .615）仍重叠，接触前超额后退 +19%。须用户决定的事见汇总文档（是否放宽步数下限接受 A2、交叉拟合骨盆精修器、BR 重跑对照）；不进 test。见 `docs/ai/context/20261116-161813-ntu2p-route-a2-joint-result-and-four-route-summary.md`，各路线预登记与结果 `20261116-142346` / `145510` / `145543` / `142650` / `151126` / `142802` / `152403`。
- **2026-11-26 MPJPE 与 FID 同时报告（导师建议同时报告，以数值确认准确度与自然度的取舍，并覆盖所有比较方法）**：FID 用 ReGenNet 同款 STGCN 结构与 Fréchet 距离，输入换成 29 关节 xyz（身体 25 + 每手 index1/pinky1）、观测 10 + 预测 50 帧、场景规范系；识别网络只用受试者留出 train 训练、H-val 选 checkpoint，3 个种子在 test GT 上 top1 .89–.91，全部过门槛后冻结（`save/forecasting/ntu120_label/ntu2p_fid_recognizer_stgcn_s{0,1,2}/`）。绝对值不能与 ReGenNet 论文比较。原协议 test、识别网络 s0：1 ReGenNet 移植版（权重已清理，按原设置重训，mpjpe .5797，原版 .5307）FID 252；2 FD2 .1805 / 38.7 ± 3.5；3 BR:ode0 .1791 / 43.1 ± 1.3；**4 BR:ode0 + PGait v4b .1799 / 36.1 ± 1.0**；单人 baseline .2397 / 121；copy-last .2960 / 318；训练集 GT 对 test GT 23.1。**4 相对 3：mpjpe +0.46%，FID −16%**，3 个种子的配对 bootstrap 置信区间全 < 0，另外两个识别网络上也是 −10% / −13%，按预登记判为 FID 确认博弈（差异全部来自 6 个腿关节）。3 的 FID 也比 2 高（稳健）；2 与 4 的先后随识别网络变化，分不出来。敏感性：GT 腿改为随骨盆滑行时 FID 只增加 2.8–6.8（3 个识别网络中 2 个判为可见），1 cm 抖动看不出，所以脚步自然度仍需同时报滑行帧比与步数。代码 `model/ntu2p_stgcn.py`、`train/train_ntu2p_fid_recognizer.py`、`eval/eval_ntu2p_fid.py`、`scripts/plot_ntu2p_fid.py`。见 `docs/ai/context/20261126-153704-ntu2p-fid-evaluation-result.md`（设计 `20261126-105120`，识别网络与敏感性 `20261126-151545`）。
- **2026-11-29 转向起步窗口过采样（H-val 3 seed，按预登记判"无效"，主线不变）**：起因是 #194 跟随红方走向偏约 95°。训练中转向起步窗口占比 9.8% → 27.8%（`--focus_turn_start_prob 0.2`，默认关闭）。对当天重训对照：转向起步者末位置误差 −5.6%（达标需 −10%，seed 2 无改善），错向人次 17 → 19，#194 红方仍偏 99–118°；已在走末位置误差、全体错向与重叠、漏接触（1.16×）护栏未过；mpjpe 相同。事后分析：30 人次里固定 4 个在 6 次训练中全错，占错误的 24/36。同配置重训逐 seed mpjpe 波动约 ±0.6%（GPU 不逐位确定）。结果 `docs/ai/context/20261129-123612-ntu2p-turn-start-sampling-result.md`，预登记 `docs/ai/context/20261129-104700-ntu2p-turn-start-sampling-design-and-preregistration.md`。**该实验被标注跳变污染**（见下条），只能说明按这个判定直接过采样无效。
- **2026-11-29 数据质量问题：双人 SMPL-X 标注有瞬间跳变（只读排查，未改任何数据或协议）**：按骨盆相邻帧位移 > 0.25 m（> 5 m/s），train 11.4% 的序列、12.8% 的窗口受影响，转向起步过采样集合高达 32.7%；H-val 247 窗中 24 窗含跳变，占总误差 14.6%。抽查确认原始 h5 平移量就在跳。固定走错的 4 个转向起步人次：#237 A 标注坏，#190 B、#232 B 同类起步在 train 里大多不动，只有 #194 B 像是模型没用上线索（样本少）。test 未检查；是否清理数据或改评价口径待用户决定。解释任何走向类或单例结论前先查跳变。另有逐帧复制的"冻结"伪迹（全身与上一帧完全相同，train 人·帧 4.0%、窗口 19.2%，拥抱、走开、相向走最多）。训练时剔除伪迹的预登记：`docs/ai/context/20261129-125555-ntu2p-label-artifact-filter-design-and-preregistration.md`（K1 只剔瞬移、K2 再剔冻结，评价口径不变；结果见下条）。见 `docs/ai/context/20261129-124506-ntu2p-stuck-cases-and-label-jump-diagnosis-result.md`（计划 `docs/ai/context/20261129-123905-ntu2p-stuck-direction-cases-diagnosis-plan.md`）。
- **2026-11-29 训练时剔除标注伪迹（H-val 3 seed，按预登记 K1、K2 均判"无效"，主线不变）**：
  - 全部窗口 mpjpe 相对对照 C：K1 +3.8%、K2 +3.4%，逐 seed 全差。
  - 无伪迹 209 窗：K1 +1.2%，K2 −0.13%，在噪声内。
  - xyz_mse、超额后退、漏接触、不移动者末位置、全体错向护栏未过。
  - #194 红方仍偏 43–123°；6 个审查视频与 C 无质的差别。
  - 事后拆解：变差几乎全来自观测就已损坏的伪迹窗，主要是 5 个相向走窗。这些窗里 B 在观测末冻结在过期位置，真值随后瞬移 1–2 m。C 学会让 B 面朝 A 却往后滑，更贴近被污染的真值；K 让 B 朝 A 走，与真值夹角约 180°。
  - 现行全部窗口 mpjpe 会奖励学会伪迹的模型；是否改评价口径待用户决定（须对所有方法一致重算，test 伪迹未查）。
  - 开关 `--drop_label_artifacts` 默认关闭，代码未提交。
  - 结果 `docs/ai/context/20261129-145640-ntu2p-label-artifact-filter-result.md`。
- **2026-11-29 扩大数据：InterHuman 预训练 × 主干容量、未用短序列（H-val 3 seed，按预登记 P/L/PL/S 均判"无效"，主线不变）**：
  - 依据：train/val 差约 35%，3 seed 平均 −2.8%，多训变差，判断瓶颈是数据量。
  - InterHuman：7810 条动捕，60→20 fps，用与 NTU 相同的 FK，得 3005 条、57 万帧；预训练 2 万步后在 NTU 上微调 1 万步。
  - **PL（宽 384、8 层、1721 万参数 + 预训练）mpjpe .16115，相对 C −4.4%**（逐 seed −4.4/−6.0/−2.8%），无伪迹窗、xyz_mse 同降，步态护栏全过，是迄今 H-val 最大的单项改善。
  - PL 只因漏接触 51 vs 41.3 判无效。这是真实退化：配对 39 比 15，集中在出拳/搀扶/拍背；抽帧可见出拳手臂收小、打不到。根因推测为 InterHuman 无击打类、预训练时动作标签统一为"无标签"。
  - 其余：P（小主干 + 预训练）−2.1%，同样漏接触；只加容量的 L 无收益。
  - S：短于 60 帧的 1665 条训练受试者序列做变长未来遮罩辅助项，−0.97%，但无伪迹窗仅 −0.2%，超额后退/漏接触未过。
  - 下一步候选：InterHuman 与 NTU 混合成批、从头联合训练大主干（须新预登记）。
  - 开关 `--pretrain_cache_dir`、`--short_cache_dir` 默认关闭，代码未提交。
  - 结果 `docs/ai/context/20261129-220551-ntu2p-interhuman-pretrain-and-short-seq-result.md`。
- **2026-11-30 InterHuman + NTU 混合联合训练大主干 JL（H-val 3 seed，按预登记判"无效"，主线不变）**：
  - 做法：大主干从头训练 1 万步；每步 NTU 8 窗（带动作标签）+ InterHuman 16 窗（无标签类），两批完整损失 1:1 相加。
  - 结果：mpjpe .16485，相对 C −2.2%，逐 seed −2.3/−3.2/−1.2%；无伪迹窗、xyz_mse 同降，接 PGait 后步态护栏全过。
  - 判无效的原因：漏接触 52.3 vs C 41.3，未过护栏。出拳的漏接触 9.0（C 5.0，PL 8.3）；抽帧可见出拳手臂比 PL 更收，#58 完全没有出拳。
  - 按预登记的解读：动作标签从第一步就在，击打仍变弱，所以"预训练顺序 / 无标签先验"不是主因；更可能是 InterHuman 数据分布本身拉低了伸手幅度。之后不再在训练顺序上试。
  - 只报告：
    - train/H-val 差距 +23–29%，为本项目最小（C 约 35%，PL 约 52%），联合训练起正则作用；
    - 主体自身的腿更不迈步（滑行 .41），由 PGait 补回。
  - 下一步候选（须新预登记）：只取 InterHuman 中有接触的片段，或加粗动作类；另一来源是 CHI3D 的击打数据。是否接受"PL −4.4%、漏接触 1.23×"的取舍由用户决定。
  - 开关 `--joint_cache_dir` 默认关闭，代码未提交。
  - 结果 `docs/ai/context/20261130-145500-ntu2p-interhuman-ntu-joint-training-result.md`；run `runs/20261130_ihjoint-JL_subjval_s{0,1,2}`；汇总 `experiments/20261130_ihjoint/`。
- NTU2P 说明页（Artifact）链接索引：11 个页面的链接、内容、本地副本与记录文档，发布时均为私有，公开需用户在页面分享菜单设置：`docs/ai/context/20261114-203737-ntu2p-artifact-pages-index.md`。
- 2026-11-07 ~ 11-14 会话的完整上下文（用户原话、PGait 并入主线、PR #2–#4 与 ReGenNet #38、说明页与视频、BR 含义答疑、走向诊断、RootIntent v1、待办）：`docs/ai/context/20261114-203409-session-context-20261107-20261114.md`。
- 2026-11-02 ~ 11-04 会话的完整上下文（用户原话、决定、数字、产物、待办）：`docs/ai/context/20261104-173814-session-context-20261102-20261104.md`。
- STG 去噪器（J3/J4/B/BR）的训练在 GPU 上不是逐位确定的（FD2 是），见提取记录。
````
