"""与 xyz 序列缓存逐帧对齐的关节旋转缓存（scripts/build_ntu2p_rot6d_seq_cache.py 产物），GPU 常驻、按窗口取。"""

import os
from collections import OrderedDict

import torch

ROT6D_CACHE_FORMAT_VERSION = 1


def rot6d_cache_file_path(cache_dir, split):
    return os.path.join(str(cache_dir), "{}_rot6d_seq.pt".format(split))


class NTU2PRot6dSeqCache(object):
    """body [F,2,22,6]（全局朝向 + 身体）、rest [F,2,33,6]（下颌、双眼、手指）；offsets/lengths 与 xyz 缓存相同。"""

    def __init__(self, payload, device="cpu"):
        config = payload["config"]
        if int(config.get("format_version", -1)) != ROT6D_CACHE_FORMAT_VERSION:
            raise ValueError("rot6d 缓存版本 {} 不是 {}".format(config.get("format_version"), ROT6D_CACHE_FORMAT_VERSION))
        self.device = torch.device(device)
        self.config = config
        self.split = str(config["split"])
        self.sample_ids = list(payload["sample_ids"])
        self.offsets = payload["offsets"].to(self.device, dtype=torch.long)
        self.lengths_cpu = payload["lengths"].cpu().long()
        self.body = payload["body"].to(self.device, dtype=torch.float32).contiguous()
        self.rest = payload["rest"].to(self.device).contiguous()  # 保持 float16，取窗口后再转 float32
        self._index = {sample_id: index for index, sample_id in enumerate(self.sample_ids)}

    @classmethod
    def load(cls, cache_dir, split, device="cpu", xyz_cache=None):
        path = rot6d_cache_file_path(cache_dir, split)
        if not os.path.exists(path):
            raise FileNotFoundError("rot6d 缓存不存在：{}（先运行 scripts/build_ntu2p_rot6d_seq_cache.py）".format(path))
        cache = cls(torch.load(path, map_location="cpu"), device=device)
        if xyz_cache is not None:
            cache.check_aligned(xyz_cache)
        return cache

    def check_aligned(self, xyz_cache):
        """与 xyz 缓存同序列、同长度：(seq_index, start) 在两份缓存里指向同一段帧。"""
        if list(xyz_cache.sample_ids) != self.sample_ids or not torch.equal(xyz_cache.lengths_cpu, self.lengths_cpu):
            raise ValueError("rot6d 缓存与 xyz 缓存（split={}）的序列或长度不一致".format(xyz_cache.split))

    def __len__(self):
        return len(self.sample_ids)

    def index_of(self, sample_ids):
        return torch.tensor([self._index[str(sample_id)] for sample_id in sample_ids], dtype=torch.long)

    def gather_windows(self, seq_index, start, window_len):
        """-> (body [B,L,2,22,6], rest [B,L,2,33,6])，均为 float32。"""
        first = self.offsets[seq_index.to(self.device)] + start.to(self.device)
        frames = first.unsqueeze(1) + torch.arange(int(window_len), device=self.device).unsqueeze(0)
        return self.body[frames], self.rest[frames].float()

    def context(self, seq_index, start, obs_len, pred_len=0):
        """模型的 rot6d 输入：观测段身体与其余关节；pred_len > 0 时附带未来段身体旋转（训练目标）。"""
        body, rest = self.gather_windows(seq_index, start, int(obs_len) + int(pred_len))
        out = OrderedDict([("obs_rot", body[:, : int(obs_len)]), ("obs_rest", rest[:, : int(obs_len)])])
        if int(pred_len) > 0:
            out["target_rot"] = body[:, int(obs_len) :]
        return out


__all__ = ["NTU2PRot6dSeqCache", "ROT6D_CACHE_FORMAT_VERSION", "rot6d_cache_file_path"]
