"""训练时剔除标注伪迹的自检（CPU，只读缓存与已有 H-val 导出数组）。

预登记：docs/ai/context/20261129-125555-ntu2p-label-artifact-filter-design-and-preregistration.md 第 6 节第 4 项。
1. 复现第 1 节：train 剔除 12.8% / 21.2% 的窗口、109 / 197 条序列全剔除、采样器口径 9.1% / 16.0%；H-val 24 / 38 个伪迹窗。
2. 规则关闭时采样与 git HEAD 版本逐 batch 相同。
3. 规则打开时抽到的窗口全部可用；被全剔除的序列不出现；其余序列每 epoch 各出现一次（出现次数最多差 1）。
"""

from collections import Counter

import torch

from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache, NTU2PXYZTrainSampler
from scripts.check_ntu2p_turn_start import head_sampler_class
from scripts.run_ntu2p_jitflow import BASE, PROTOCOLS
from utils.ntu2p_label_artifacts import clean_windows, is_artifact, window_artifacts

PROTOCOL = PROTOCOLS["subjval"]
WINDOW = 60
EXPECTED = {"jump": (0.128, 109, 0.091, 24), "jump_frozen": (0.212, 197, 0.160, 38)}


def main():
    cache = NTU2PXYZSeqCache.load(PROTOCOL["cache"], "train", manifest_path=PROTOCOL["manifest"], device="cpu")
    counts = cache.lengths_cpu - WINDOW + 1
    arrays = torch.load(str(BASE / "ntu2p_jitflow/subjval/turnstart_s0/CBR_ode0_arrays.pt"))
    hval = window_artifacts(torch.cat((arrays["obs_xyz"], arrays["target_xyz"]), dim=1))
    allowed = {}
    for mode, (removed, empty, sampler_share, hval_bad) in EXPECTED.items():
        windows = clean_windows(cache, mode, WINDOW)
        kept = torch.bincount(windows[:, 0], minlength=len(cache))
        stats = (1 - windows.shape[0] / float(counts.sum()), int((kept == 0).sum()), float((1 - kept.double() / counts.double()).mean()),
                 int(is_artifact(hval, mode).sum()))
        print("{}：剔除窗口 {:.4f}，全剔除序列 {}，采样器口径 {:.4f}，H-val 伪迹窗 {}".format(mode, *stats))
        assert abs(stats[0] - removed) < 0.001 and stats[1] == empty and abs(stats[2] - sampler_share) < 0.001 and stats[3] == hval_bad
        allowed[mode] = windows

    old_class = head_sampler_class()
    for seed in (0, 1, 2):
        old, new = old_class(cache, 8, seed=seed), NTU2PXYZTrainSampler(cache, 8, seed=seed)
        for _ in range(600):  # 约 2.8 个 epoch，覆盖跨 epoch 拼接
            a, b = old.sample(), new.sample()
            for key in ("seq_index", "start", "obs_xyz", "target_xyz", "action"):
                assert torch.equal(a[key], b[key]), (seed, key)
    print("规则关闭：与 HEAD 版本逐 batch 相同（seed 0/1/2 各 600 batch）")

    for mode, windows in allowed.items():
        keys = set(map(tuple, windows.tolist()))
        sequences = set(windows[:, 0].tolist())
        sampler = NTU2PXYZTrainSampler(cache, 8, seed=0, allowed=windows)
        seen = Counter()
        for _ in range(10000):  # 与一次完整训练的步数相同
            batch = sampler.sample()
            for pair in zip(batch["seq_index"].tolist(), batch["start"].tolist()):
                assert pair in keys, (mode, pair)
                seen[pair[0]] += 1
        assert set(seen) == sequences, mode
        print("{}：10000 batch 全部可用，覆盖 {} 条序列，出现次数 {}–{}".format(mode, len(seen), min(seen.values()), max(seen.values())))
        assert max(seen.values()) - min(seen.values()) <= 1
    print("全部通过")


if __name__ == "__main__":
    main()
