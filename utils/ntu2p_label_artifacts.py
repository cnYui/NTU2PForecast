"""双人 SMPL-X 标注伪迹的判定：训练剔除、自检与评价子集共用同一口径。

设计与预登记：docs/ai/context/20261129-125555-ntu2p-label-artifact-filter-design-and-preregistration.md。
- 瞬移：骨盆相邻帧位移 > 0.25 m（> 5 m/s）；train 帧间步长 99% 分位仅 0.059 m。
- 冻结：某人全身 22 个关节与上一帧完全相同，连续 ≥ 5 个帧间隔。逐帧最大位移要么 < 1e-7 m、要么 ≥ 1e-3 m，
  中间没有样本，所以是复制帧而非真实静止；阈值取在空档里，结果与具体取值无关。
全部在 CPU double 上算：阈值附近若在不同设备上舍入不同，各次训练会选到不同的窗口。
"""

from collections import OrderedDict

import torch

PELVIS = 0
BODY = 22
JUMP_M = 0.25
FROZEN_M = 1e-4
FROZEN_RUN = 5
MODES = ("none", "jump", "jump_frozen")


def _interval_flags(xyz):
    """xyz [...,T,2,55,3] -> (瞬移, 全身不变)，均为 [...,T-1,2] bool。"""
    xyz = xyz.cpu().double()
    step = xyz[..., 1:, :, :, :] - xyz[..., :-1, :, :, :]
    jump = step[..., PELVIS, :].norm(dim=-1) > JUMP_M
    still = step[..., :BODY, :].norm(dim=-1).max(dim=-1).values < FROZEN_M
    return jump, still


def _frozen_runs(still):
    """[...,T-1,2] -> [...,T-FROZEN_RUN,2]：从该帧间隔起连续 FROZEN_RUN 个都不变。"""
    time_dim = still.dim() - 2
    return still.double().unfold(time_dim, FROZEN_RUN, 1).sum(dim=-1) >= FROZEN_RUN


def window_artifacts(windows):
    """windows [B,T,2,55,3]（整段即一个窗口）-> 逐人 [B,2] 的 jump / frozen。"""
    jump, still = _interval_flags(windows)
    return OrderedDict([("jump", jump.any(dim=1)), ("frozen", _frozen_runs(still).any(dim=1))])


def sequence_window_artifacts(sequence, window_len):
    """sequence [T,2,55,3] -> 每个起点的窗口 [N,2] 的 jump / frozen，N = T - window_len + 1。"""
    jump, still = _interval_flags(sequence)
    intervals = int(window_len) - 1
    return OrderedDict(
        [
            ("jump", jump.unfold(0, intervals, 1).any(dim=-1)),
            ("frozen", _frozen_runs(still).unfold(0, intervals - FROZEN_RUN + 1, 1).any(dim=-1)),
        ]
    )


def is_artifact(flags, mode):
    """flags 为上面两个函数的输出 -> 按 mode 判定的窗口伪迹 [N]（任一人）。"""
    if mode not in MODES:
        raise ValueError("mode 必须是 {}，当前为 {}".format(MODES, mode))
    bad = torch.zeros(flags["jump"].shape[:-1], dtype=torch.bool)
    if mode in ("jump", "jump_frozen"):
        bad |= flags["jump"].any(dim=-1)
    if mode == "jump_frozen":
        bad |= flags["frozen"].any(dim=-1)
    return bad


def clean_windows(cache, mode, window_len):
    """缓存里按 mode 无伪迹的全部窗口 [M,2]（seq_index, start），按序列、起点升序。"""
    keep = []
    for index in range(len(cache)):
        good = ~is_artifact(sequence_window_artifacts(cache.sequence(index), window_len), mode)
        start = torch.nonzero(good).flatten()
        keep.append(torch.stack((torch.full_like(start, index), start), dim=1))
    return torch.cat(keep)
