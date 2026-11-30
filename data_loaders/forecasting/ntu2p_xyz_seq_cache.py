"""NTU 双人完整序列 xyz 缓存的加载、GPU 常驻随机截窗采样与 val/test 中心窗口复现。

缓存由 `scripts/build_ntu2p_xyz_seq_cache.py` 生成。训练时整份 train 帧常驻 GPU（约 178MB），
每步只做一次索引 gather，省掉逐 batch 的 SMPL-X FK（含 10475 顶点 LBS）与 h5 读取。

用法：
    cache = NTU2PXYZSeqCache.load(DEFAULT_CACHE_DIR, "train", manifest_path=manifest, device="cuda:0")
    sampler = NTU2PXYZTrainSampler(cache, batch_size=32, seed=0)
    batch = sampler.sample()  # obs_xyz [B,10,2,55,3], target_xyz [B,50,2,55,3], action [B]

    val = NTU2PXYZSeqCache.load(DEFAULT_CACHE_DIR, "val", manifest_path=manifest, device="cuda:0")
    for batch in iter_eval_batches(eval_windows(val), batch_size=16):
        ...
"""

import os
from collections import OrderedDict

import torch

from data_loaders.forecasting.ntu_2p_diffusion import (
    DEFAULT_OBS_LEN,
    DEFAULT_PRED_LEN,
    load_ntu_2p_diffusion_manifest,
)
from utils.paths import CACHE_ORIGINAL, resolve_legacy


CACHE_FORMAT_VERSION = 1
CACHE_REPRESENTATION = "two_person_rot6d_fk_xyz_full_sequence"
DEFAULT_CACHE_DIR = CACHE_ORIGINAL
# 增广用独立随机流，保证开关增广时序列与起点的抽样顺序不变（可配对比较）。
AUGMENT_SEED_OFFSET = 7919
# 聚焦过采样同样独立：关闭时不消耗任何随机数，开启时未被替换的槽位仍与原抽样一致。
FOCUS_SEED_OFFSET = 15485


def cache_file_path(cache_dir, split):
    return os.path.join(str(cache_dir), "{}_xyz_seq.pt".format(split))


def _check_against_manifest(payload, manifest, split):
    entries = manifest["splits"][split]
    if payload["config"].get("manifest_hash") != manifest.get("manifest_hash"):
        raise ValueError(
            "缓存 manifest_hash={} 与 manifest {} 不一致，需重新构建缓存".format(
                payload["config"].get("manifest_hash"), manifest.get("manifest_hash")
            )
        )
    expected_ids = [str(item["sample_id"]) for item in entries]
    if list(payload["sample_ids"]) != expected_ids:
        raise ValueError("缓存 sample_id 顺序与 manifest split={} 不一致".format(split))
    expected_lengths = torch.as_tensor([int(item["length"]) for item in entries], dtype=torch.long)
    expected_actions = torch.as_tensor([int(item["action"]) for item in entries], dtype=torch.long)
    if not torch.equal(payload["lengths"].cpu(), expected_lengths):
        raise ValueError("缓存 length 与 manifest split={} 不一致".format(split))
    if not torch.equal(payload["actions"].cpu(), expected_actions):
        raise ValueError("缓存 action 与 manifest split={} 不一致".format(split))


class NTU2PXYZSeqCache(object):
    """一个 split 的全部序列：xyz [F,2,55,3] 扁平帧 + offsets/lengths/actions，均在同一 device。"""

    def __init__(self, payload, device="cpu"):
        config = payload["config"]
        if int(config.get("format_version", -1)) != CACHE_FORMAT_VERSION:
            raise ValueError("缓存 format_version={} 不受支持".format(config.get("format_version")))
        if config.get("representation") != CACHE_REPRESENTATION:
            raise ValueError("缓存 representation={} 不正确".format(config.get("representation")))
        self.device = torch.device(device)
        self.config = config
        self.split = str(config["split"])
        self.manifest_hash = config.get("manifest_hash")
        self.sample_ids = list(payload["sample_ids"])
        self.action_codes = list(payload["action_codes"])
        self.xyz = payload["xyz"].to(self.device, dtype=torch.float32).contiguous()
        self.offsets = payload["offsets"].to(self.device, dtype=torch.long)
        self.lengths = payload["lengths"].to(self.device, dtype=torch.long)
        self.actions = payload["actions"].to(self.device, dtype=torch.long)
        # CPU 副本用于在 CPU generator 上计算起点，避免每步 device->host 同步。
        self.offsets_cpu = payload["offsets"].cpu().long()
        self.lengths_cpu = payload["lengths"].cpu().long()
        if int(self.xyz.shape[0]) != int(self.lengths_cpu.sum().item()):
            raise ValueError("缓存帧数与 lengths 之和不一致")
        if tuple(self.xyz.shape[1:]) != (2, 55, 3):
            raise ValueError("缓存 xyz 必须是 [F,2,55,3]，当前为 {}".format(tuple(self.xyz.shape)))

    @classmethod
    def load(cls, cache_dir, split, manifest_path=None, device="cpu"):
        payload = torch.load(cache_file_path(str(resolve_legacy(cache_dir)), split), map_location="cpu")
        if str(payload["config"]["split"]) != split:
            raise ValueError("缓存文件 split={} 与请求 {} 不一致".format(payload["config"]["split"], split))
        if manifest_path is not None:
            _check_against_manifest(payload, load_ntu_2p_diffusion_manifest(manifest_path), split)
        return cls(payload, device=device)

    def __len__(self):
        return len(self.sample_ids)

    def sequence(self, index):
        start = int(self.offsets_cpu[index].item())
        return self.xyz[start : start + int(self.lengths_cpu[index].item())]

    def gather_windows(self, seq_index, start, window_len):
        """seq_index/start 为 [B] long（任意 device），返回 [B,window_len,2,55,3]。"""
        first = self.offsets[seq_index.to(self.device)] + start.to(self.device)
        frames = first.unsqueeze(1) + torch.arange(int(window_len), device=self.device).unsqueeze(0)
        return self.xyz[frames]


def _split_window(window, obs_len):
    return window[:, :obs_len].contiguous(), window[:, obs_len:].contiguous()


def _group_windows(windows, name):
    """[N,2] 的 (seq_index, start)，须按序列分组 -> (序列, 每序列窗口数, 偏移, 起点)。"""
    if windows is None or int(windows.shape[0]) == 0:
        raise ValueError("{} 窗口不能为空".format(name))
    sequences, counts = torch.unique_consecutive(windows[:, 0], return_counts=True)
    if int(torch.unique(sequences).numel()) != int(sequences.numel()):
        raise ValueError("{} 窗口须按序列分组".format(name))
    return sequences, counts, counts.cumsum(0) - counts, windows[:, 1].clone()


class NTU2PXYZTrainSampler(object):
    """GPU 常驻随机截窗采样器。

    序列按"逐 epoch 随机排列、跨 epoch 首尾拼接"抽取：每条序列出现频率与 DataLoader(shuffle=True)
    相同，但每步都是满 batch；起点在 [0, length-window_len] 上均匀。全部随机数来自独立的 CPU
    `torch.Generator`（torch 1.7.1 的 CUDA generator 调 randperm 会段错误），不消耗全局 RNG，
    因此模型初始化与 dropout 的随机流和数据采样解耦。

    focus_prob > 0 时，每个槽位再以该概率换成 focus（[N,2] 的 (seq_index, start)，按序列分组）里的窗口：
    先在含合格窗口的序列里均匀抽序列，再在其合格起点里均匀抽起点，长序列不因窗口多而占更大比例。

    allowed（同样格式）给定时只抽其中的窗口：逐 epoch 打乱的只是含可用窗口的序列，起点在该序列的可用起点里
    均匀抽，随机数的消耗与不限制时相同；用于剔除标注伪迹。focus 须是 allowed 的子集。
    """

    def __init__(self, cache, batch_size, seed=0, obs_len=DEFAULT_OBS_LEN, pred_len=DEFAULT_PRED_LEN, augment=None,
                 focus=None, focus_prob=0.0, allowed=None):
        self.cache = cache
        self.batch_size = int(batch_size)
        self.obs_len = int(obs_len)
        self.pred_len = int(pred_len)
        self.window_len = self.obs_len + self.pred_len
        self.augment = augment
        self.seed = int(seed)
        if int(cache.lengths_cpu.min().item()) < self.window_len:
            raise ValueError("缓存中存在短于 window_len={} 的序列".format(self.window_len))
        self.generator = torch.Generator()
        self.generator.manual_seed(self.seed)
        self.augment_generator = torch.Generator()
        self.augment_generator.manual_seed(self.seed + AUGMENT_SEED_OFFSET)
        self.focus_generator = torch.Generator()
        self.focus_generator.manual_seed(self.seed + FOCUS_SEED_OFFSET)
        self.focus_prob = float(focus_prob)
        if not 0.0 <= self.focus_prob <= 1.0:
            raise ValueError("focus_prob 必须在 [0,1]")
        if self.focus_prob > 0:
            self._focus_sequences, self._focus_counts, self._focus_offsets, self._focus_starts = _group_windows(focus, "focus")
        self._allowed_sequences = None
        if allowed is not None:
            grouped = _group_windows(allowed, "allowed")
            self._allowed_sequences, self._allowed_counts, self._allowed_offsets, self._allowed_starts = grouped
            self._allowed_position = torch.full((len(cache),), -1, dtype=torch.long)
            self._allowed_position[grouped[0]] = torch.arange(int(grouped[0].numel()))
            if self.focus_prob > 0:
                keys = set(map(tuple, allowed.tolist()))
                if not all(tuple(item) in keys for item in focus.tolist()):
                    raise ValueError("focus 窗口须是 allowed 的子集")
        self._queue = torch.zeros(0, dtype=torch.long)
        self.epoch = 0

    def _next_sequences(self):
        while int(self._queue.numel()) < self.batch_size:
            if self._allowed_sequences is None:
                perm = torch.randperm(len(self.cache), generator=self.generator)
            else:
                perm = self._allowed_sequences[torch.randperm(int(self._allowed_sequences.numel()), generator=self.generator)]
            self._queue = torch.cat((self._queue, perm))
            self.epoch += 1
        seq_index = self._queue[: self.batch_size]
        self._queue = self._queue[self.batch_size :]
        return seq_index

    def _apply_focus(self, seq_index, start):
        # 无论是否替换都抽满三组随机数，随机流只取决于步数。
        draw = torch.rand(3, self.batch_size, generator=self.focus_generator)
        replace = draw[0] < self.focus_prob
        total = int(self._focus_sequences.numel())
        pick = (draw[1] * total).long().clamp_max(total - 1)
        counts = self._focus_counts[pick]
        within = torch.min((draw[2] * counts.float()).long(), counts - 1)
        focus_start = self._focus_starts[self._focus_offsets[pick] + within]
        return torch.where(replace, self._focus_sequences[pick], seq_index), torch.where(replace, focus_start, start)

    def sample(self):
        seq_index = self._next_sequences()
        uniform = torch.rand(self.batch_size, generator=self.generator)
        if self._allowed_sequences is None:
            max_start = self.cache.lengths_cpu[seq_index] - self.window_len
            start = torch.min((uniform * (max_start + 1).float()).long(), max_start)
        else:
            position = self._allowed_position[seq_index]
            counts = self._allowed_counts[position]
            within = torch.min((uniform * counts.float()).long(), counts - 1)
            start = self._allowed_starts[self._allowed_offsets[position] + within]
        if self.focus_prob > 0:
            seq_index, start = self._apply_focus(seq_index, start)
        # 打包成一次 host->device 拷贝；non_blocking 避免与上一步 GPU 计算串行。
        packed = torch.stack((seq_index, start)).to(self.cache.device, non_blocking=True)
        window = self.cache.gather_windows(packed[0], packed[1], self.window_len)
        obs_xyz, target_xyz = _split_window(window, self.obs_len)
        if self.augment is not None:
            obs_xyz, target_xyz = self.augment(obs_xyz, target_xyz, self.augment_generator)
        return OrderedDict(
            [
                ("obs_xyz", obs_xyz),
                ("target_xyz", target_xyz),
                ("action", self.cache.actions[packed[0]]),
                ("seq_index", seq_index),
                ("start", start),
            ]
        )

    def __iter__(self):
        while True:
            yield self.sample()

    def state_dict(self):
        return OrderedDict(
            [
                ("generator", self.generator.get_state()),
                ("augment_generator", self.augment_generator.get_state()),
                ("focus_generator", self.focus_generator.get_state()),
                ("queue", self._queue.clone()),
                ("epoch", int(self.epoch)),
            ]
        )

    def load_state_dict(self, state):
        self.generator.set_state(state["generator"])
        self.augment_generator.set_state(state["augment_generator"])
        if "focus_generator" in state:
            self.focus_generator.set_state(state["focus_generator"])
        self._queue = state["queue"].clone()
        self.epoch = int(state["epoch"])


SHORT_SEED_OFFSET = 104729


class NTU2PShortWindowSampler(object):
    """短于完整窗口的序列 -> 变长未来窗口（设计 20261129-175500 第 2 节）。

    序列逐 epoch 打乱；起点在 [0, L−obs−min_future] 上均匀，可用未来 h = min(pred_len, L−s−obs)。
    第 h 帧之后用序列末帧填充，返回的 mask [B,pred_len] 标出可监督的帧。独立 CPU generator，不影响主采样器。
    """

    def __init__(self, cache, batch_size, seed=0, obs_len=DEFAULT_OBS_LEN, pred_len=DEFAULT_PRED_LEN, min_future=20):
        self.cache = cache
        self.batch_size = int(batch_size)
        self.obs_len, self.pred_len, self.min_future = int(obs_len), int(pred_len), int(min_future)
        if int(cache.lengths_cpu.min().item()) < self.obs_len + self.min_future:
            raise ValueError("短序列缓存中存在短于 obs_len+min_future 的序列")
        self.generator = torch.Generator()
        self.generator.manual_seed(int(seed) + SHORT_SEED_OFFSET)
        self._queue = torch.zeros(0, dtype=torch.long)

    def sample(self):
        while int(self._queue.numel()) < self.batch_size:
            self._queue = torch.cat((self._queue, torch.randperm(len(self.cache), generator=self.generator)))
        seq_index, self._queue = self._queue[: self.batch_size], self._queue[self.batch_size :]
        lengths = self.cache.lengths_cpu[seq_index]
        max_start = lengths - self.obs_len - self.min_future
        start = torch.min((torch.rand(self.batch_size, generator=self.generator) * (max_start + 1).float()).long(), max_start)
        horizon = torch.clamp(lengths - start - self.obs_len, max=self.pred_len)
        local = start.unsqueeze(1) + torch.arange(self.obs_len + self.pred_len).unsqueeze(0)
        local = torch.min(local, (lengths - 1).unsqueeze(1))
        frames = (self.cache.offsets_cpu[seq_index].unsqueeze(1) + local).to(self.cache.device, non_blocking=True)
        window = self.cache.xyz[frames]
        mask = (torch.arange(self.pred_len).unsqueeze(0) < horizon.unsqueeze(1)).to(self.cache.device, dtype=torch.float32)
        obs_xyz, target_xyz = _split_window(window, self.obs_len)
        return OrderedDict([("obs_xyz", obs_xyz), ("target_xyz", target_xyz), ("mask", mask),
                            ("action", self.cache.actions[seq_index.to(self.cache.device)])])


def center_starts(lengths, window_len):
    """与 NTU2PDiffusionForecastDataset 的 val/test 取窗一致：start = (length - window_len) // 2。"""
    return (lengths - int(window_len)) // 2


def eval_windows(cache, obs_len=DEFAULT_OBS_LEN, pred_len=DEFAULT_PRED_LEN):
    """按 manifest 顺序返回全部中心窗口；样本顺序与原数据集 shuffle=False 的 DataLoader 相同。"""
    window_len = int(obs_len) + int(pred_len)
    if int(cache.lengths_cpu.min().item()) < window_len:
        raise ValueError("缓存中存在短于 window_len={} 的序列".format(window_len))
    seq_index = torch.arange(len(cache), dtype=torch.long)
    start = center_starts(cache.lengths_cpu, window_len)
    obs_xyz, target_xyz = _split_window(cache.gather_windows(seq_index, start, window_len), int(obs_len))
    meta = [
        OrderedDict(
            [
                ("sample_id", cache.sample_ids[index]),
                ("start", int(start[index].item())),
                ("length", int(cache.lengths_cpu[index].item())),
                ("action", int(cache.actions[index].item())),
                ("action_code", cache.action_codes[index]),
                ("split", cache.split),
                ("manifest_hash", cache.manifest_hash),
            ]
        )
        for index in range(len(cache))
    ]
    return OrderedDict(
        [
            ("obs_xyz", obs_xyz),
            ("target_xyz", target_xyz),
            ("action", cache.actions.clone()),
            ("start", start),
            ("meta", meta),
        ]
    )


def iter_eval_batches(windows, batch_size):
    """按顺序切 batch，drop_last=False，与原评估 DataLoader 的分批一致。"""
    total = int(windows["obs_xyz"].shape[0])
    for begin in range(0, total, int(batch_size)):
        end = min(begin + int(batch_size), total)
        yield OrderedDict(
            [
                ("obs_xyz", windows["obs_xyz"][begin:end]),
                ("target_xyz", windows["target_xyz"][begin:end]),
                ("action", windows["action"][begin:end]),
                ("meta", windows["meta"][begin:end]),
            ]
        )
