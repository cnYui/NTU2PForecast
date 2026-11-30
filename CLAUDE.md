# NTU2PForecast

## 目录与命名规范

- 每次训练一个文件夹：`runs/<YYYYMMDD>_<实验-配置>_<划分>_s<种子>/`。
  - 用 `utils.paths.run_dir(配置, 划分, 种子)` 取目录（同名 run 已存在时返回它），训练脚本的 `--save_dir` 指向其中的 `train/`。
  - 日期是训练开始日期；`实验-配置` 全小写，内部只用 `-`（如 `bandflow-BR`）；划分为 `original`、`subjval` 或数据集名（如 `interhuman`）；种子写 `s0`、`s1`……
  - 步数和超参数不进名字，记在 `train/args.json`。同一配置再训新版本时加区分后缀（如 `-20k`），不得覆盖已有 run。
- run 文件夹里放：`README.md`（目的、完整命令、依赖的 run、结论）、`train/`、`eval/<评价名>/`、`logs/`。依赖多个 run 的评价放在最后训练的那个 run 里。
- 跨 run 的汇总与对比放 `experiments/<YYYYMMDD>_<实验族>/`；数据放 `data/`，只读。
- 新增 run 或实验后，在 `runs/INDEX.md` 或 `experiments/INDEX.md` 追加一行。
- 不再写 `save/`、`results/`；旧路径交给 `utils/paths.py` 解析。
- 冒烟测试和调试输出不建 run，放临时目录。
- 不入库：`runs/*/train/`、`data/caches/`、`*.pt`、`*.png`、`*.mp4`、`*.jpg`；README、索引和 `eval/` 下的小 json/md 入库。
- 删除、移动或改名 `runs/`、`experiments/` 下已有内容，须先得到用户确认。
