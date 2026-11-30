<!-- prune:keep -->

# NTU2P 说明页（Artifact）链接索引

用户 2026-11-14："你看一下我这里的artifacts这里的文档，然后全部修改为所有人可读，然后把文档链接也写入到docs/ai/context中"。

## 共享状态

- 发布时全部是**私有**页面。Claude 的 Artifact 工具不能修改共享范围。
- 改为所有人可读需要用户逐个打开页面，在**分享（Share）菜单**里设置。改完之前，这些链接只有用户本人能打开。
- 公开前扫描过下列页面的本地副本：没有 IP、邮箱、密钥。只有"本轮研究记录"含服务器本地路径 `/home/rpartx3080/...`，同样的路径已出现在公开仓库的 AGENTS.md 中。
- 11-07 之前的页面展示的是当时的版本，含已删除的落脚规划层。当前主线以"NTU2P 主线与分数"页和 AGENTS.md 为准。

## 页面列表（按首发时间）

本地副本都在 `results/forecasting/ntu120_label/ntu2p_bandflow/` 下。

| 首发 | 标题 | 链接 | 内容 | 本地副本 | 记录文档 |
|---|---|---|---|---|---|
| 11-04 | NTU2P 扩散预测对比 | https://claude.ai/artifact/Csh1PeSj5inzf5BiHGSghK | FD2 与扩散 BR:ode0（当时带落脚规划）的架构流程图和渲染视频对比 | `compare_page/` | `20261104-173814-session-context-20261102-20261104.md`（第 5 节） |
| 11-05 | NTU2P 本轮研究记录 | https://claude.ai/artifact/JATFz1FVwe5Xrw2eyrq5iF | 11-02 ~ 11-04 一轮的工作总结，含 3 段四栏视频 | `work_summary/` | `20261105-091250-ntu2p-work-summary-html-result.md` |
| 11-05 | NTU2P 两代模型架构 | https://claude.ai/artifact/S8SuoBo8xa2SrL9bcgw74E | FD2 与扩散主线的完整动画架构图，输入输出骨架动画和采样过程 | `arch_page/` | `20261105-094452-ntu2p-animated-architecture-page-result.md`、`20261105-100740-ntu2p-architecture-page-foot-locking-section.md` |
| 11-05 | DCT 低通去抖 | https://claude.ai/artifact/M6a3hHRJzYVb72twm9cXP5 | 为什么 DCT 截断到 11 阶能滤掉拟合抖动，用 4 条真实轨迹演示 | `dct_page/` | `20261105-095958-ntu2p-dct-lowpass-explainer-page-result.md` |
| 11-05 | STG 去噪器内部 | https://claude.ai/artifact/Cp8TvAxufEYSarxKAoquEw | STG Transformer 去噪器内部：条件 c、token 嵌入、逐层门控随 t 的变化 | `denoiser_page/` | `20261105-105506-ntu2p-denoiser-and-band-compare-pages-result.md` |
| 11-05 | DCT 截断前后对比 | https://claude.ai/artifact/XxjKfRtXBBNeukdRvcoKNU | 带限（11 阶）与全频扩散的分数和抖动对比 | `band_compare_page/` | 同上 |
| 11-06 | 跨人腿部 Transformer 对照 | https://claude.ai/artifact/WFDyB69HMLRN81igiptJGV | XL（跨人腿部注意力）与 BR、FD2 的 14 项指标对比，负结果 | `legx_compare_page/` | `20261106-090246-ntu2p-legx-score-comparison-page.md` |
| 11-06 | NTU2P 图结构实验汇总 | https://claude.ai/artifact/8zAwDp7tnVTZRG6Q8jfrhz | 五次图结构尝试（STG、接触图、关节级交互图等）的汇总与判断 | `graph_summary_page/` | `20261106-091211-ntu2p-graph-experiments-summary-page-result.md` |
| 11-06 | 图结构各版本视频对照 | https://claude.ai/artifact/VHLX6RKEoCFQNJ6g8XunZ6 | FD2、BR、F13、G1、SK、XL 六个版本在固定审查例上的四栏视频 | `graph_videos_page/` | `20261106-120931-ntu2p-graph-versions-video-page-result.md` |
| 11-07 | 随机读出落脚实验 | https://claude.ai/artifact/RtNxVCVTxe1WVoe6QmofZ3 | 随机读出 + 落脚损失一轮（全部无效）的数字、六栏视频和中文说明卡 | `footloss_sample_page/` | `20261107-092638-ntu2p-foot-planting-stochastic-readout-result.md`；页面见 `20261114-203409-session-context-20261107-20261114.md` |
| 11-13 | NTU2P 主线与分数 | https://claude.ai/artifact/PWVE9K98X6AJeXiNWa7J3A | **当前主线** BR:ode0 + PGait v4b 的架构流程、训练分段、9 代 test mpjpe 演进、步态指标，以及 7 例三栏视频 | `mainline_pgait_page/`（mp4 不入库） | `20261113-104008-ntu2p-mainline-architecture-and-scores-page-result.md`、`20261114-203409-session-context-20261107-20261114.md`（第 6 节） |

用户的 Artifacts 里另有 4 个与本项目无关的页面（两个三阶魔方教程、芙莉莲魔法像素图鉴、坐牢游戏设计构思），未列入本索引。
