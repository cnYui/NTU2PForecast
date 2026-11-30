"""转向起步过采样的自检（CPU，只读缓存与已有 H-val 导出数组）。

预登记：docs/ai/context/20261129-104700-ntu2p-turn-start-sampling-design-and-preregistration.md 第 5 节第 4 项。
1. 用判定函数复现预登记第 1 节：train 转向起步窗口自然占比 9.8%、321 条序列、占移动人次 21.8%；H-val 分组人次 46 / 69 / 30。
2. focus_prob = 0 时抽样与改动前（git HEAD 版本）逐 batch 相同。
3. focus_prob = 0.2 时未替换槽位与原抽样相同、替换槽位全部合格、实测占比约 27.8%。
"""

import importlib.util
import subprocess
import tempfile
from collections import OrderedDict

import torch

from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache, NTU2PXYZTrainSampler
from scripts.run_ntu2p_jitflow import BASE, PROTOCOLS
from utils.ntu2p_turn_start import start_flags, turn_start_windows

PROTOCOL = PROTOCOLS["subjval"]
CACHE_PY = "data_loaders/forecasting/ntu2p_xyz_seq_cache.py"
Q = 0.2


def head_sampler_class():
    source = subprocess.check_output(["git", "show", "HEAD:" + CACHE_PY]).decode()
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write(source)
    spec = importlib.util.spec_from_file_location("ntu2p_seq_cache_head", handle.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NTU2PXYZTrainSampler


def train_stats(cache, focus):
    counts = (cache.lengths_cpu - 59).double()
    share = torch.bincount(focus[:, 0], minlength=len(cache)).double() / counts
    moving, turned = 0.0, 0.0
    for index in range(len(cache)):
        sequence = cache.sequence(index)
        windows = sequence.unfold(0, 60, 1).permute(0, 4, 1, 2, 3)  # [N,60,2,55,3]
        flags = start_flags(windows[:, list(range(10)) + [59]])
        moving += float(flags["moving"].double().mean(0).sum())
        turned += float(flags["turn_start"].double().mean(0).sum())
    return OrderedDict([("window_share", float(share.mean())), ("sequences", int((share > 0).sum())), ("mover_share", turned / moving)])


def hval_counts():
    arrays = torch.load(str(BASE / "ntu2p_jitflow/subjval/footloss_s0/BR_ode0_arrays.pt"))
    flags = start_flags(torch.cat((arrays["obs_xyz"], arrays["target_xyz"]), dim=1))
    return OrderedDict((key, int(flags[key].sum())) for key in ("moving", "walking", "facing_start", "turn_start"))


def main():
    cache = NTU2PXYZSeqCache.load(PROTOCOL["cache"], "train", manifest_path=PROTOCOL["manifest"], device="cpu")
    focus = turn_start_windows(cache)
    stats, counts = train_stats(cache, focus), hval_counts()
    print("train:", dict(stats), "focus 窗口数", int(focus.shape[0]))
    print("H-val:", dict(counts))
    assert abs(stats["window_share"] - 0.098) < 0.001 and stats["sequences"] == 321 and abs(stats["mover_share"] - 0.218) < 0.001
    assert (counts["moving"], counts["walking"], counts["facing_start"], counts["turn_start"]) == (145, 46, 69, 30)

    old_class = head_sampler_class()
    for seed in (0, 1, 2):
        old, new = old_class(cache, 8, seed=seed), NTU2PXYZTrainSampler(cache, 8, seed=seed, focus=focus, focus_prob=0.0)
        for _ in range(600):  # 约 2.8 个 epoch，覆盖跨 epoch 拼接
            a, b = old.sample(), new.sample()
            for key in ("seq_index", "start", "obs_xyz", "target_xyz", "action"):
                assert torch.equal(a[key], b[key]), (seed, key)
    print("focus_prob=0：与 HEAD 版本逐 batch 相同（seed 0/1/2 各 600 batch）")

    keys = set((int(s), int(t)) for s, t in focus.tolist())
    base, mixed = NTU2PXYZTrainSampler(cache, 8, seed=0), NTU2PXYZTrainSampler(cache, 8, seed=0, focus=focus, focus_prob=Q)
    total = qualified = replaced = 0
    for _ in range(10000):  # 与一次完整训练的步数相同
        a, b = base.sample(), mixed.sample()
        for s0, t0, s1, t1 in zip(a["seq_index"].tolist(), a["start"].tolist(), b["seq_index"].tolist(), b["start"].tolist()):
            hit = (s1, t1) in keys
            qualified += hit
            total += 1
            if (s0, t0) != (s1, t1):
                assert hit, "替换槽位必须是合格窗口"
                replaced += 1
    expected = (1 - Q) * stats["window_share"] + Q
    print("focus_prob={}：替换占比 {:.4f}，合格窗口占比 {:.4f}（期望约 {:.4f}）".format(Q, replaced / total, qualified / total, expected))
    assert abs(replaced / total - Q) < 0.006 and abs(qualified / total - expected) < 0.008
    print("全部通过")


if __name__ == "__main__":
    main()
