"""训练受试者里短于 60 帧、从未用过的 NTU 双人序列 -> 与 NTU2P 缓存同格式的完整序列 xyz。

设计与预登记：docs/ai/context/20261129-175500-ntu2p-short-sequence-masked-horizon-design-and-preregistration.md。
只读 xsub.train.h5；排除 manifest 已有的全部 sample_id 与留出受试者，H-val 无泄漏。FK 与 NTU 缓存逐字相同。
"""

import argparse
import os
from collections import OrderedDict

import h5py
import torch

from data_loaders.forecasting.ntu_2p_diffusion import load_ntu_2p_diffusion_manifest
from data_loaders.forecasting.ntu2p_xyz_seq_cache import CACHE_FORMAT_VERSION, CACHE_REPRESENTATION, cache_file_path
from model.rotation2xyz import Rotation2xyz_x
from scripts.build_ntu2p_xyz_seq_cache import _device, _sequence_xyz

DEFAULT_MANIFEST = "results/forecasting/ntu120_label/ntu2p_subjval/manifest_subjval_seed0.json"
MIN_LEN, FULL_WINDOW = 30, 60  # 观测 10 帧 + 至少 20 帧（1 s）可监督的未来


def performer(sample_id):
    return int(sample_id[9:12])  # SsssCcccPpppRrrrAaaa


def build(args):
    manifest = load_ntu_2p_diffusion_manifest(args.manifest_path)
    device = _device(args.device)
    converter = Rotation2xyz_x(device=device, dataset="ntu120_2p")
    used = {str(item["sample_id"]) for entries in manifest["splits"].values() for item in entries}
    heldout = set(int(p) for p in manifest["split_config"]["heldout_performers"])
    h5_path = manifest["source_paths"]["train_h5_path"]
    sample_ids, xyz, lengths = [], [], []
    with h5py.File(str(h5_path), "r") as handle:
        for sample_id in sorted(handle.keys()):
            length = int(handle[sample_id].shape[0])
            if sample_id in used or performer(sample_id) in heldout or not MIN_LEN <= length < FULL_WINDOW:
                continue
            sample_ids.append(sample_id)
            xyz.append(_sequence_xyz(handle, sample_id, length, converter, device))
            lengths.append(length)
    xyz = torch.cat(xyz)
    if not torch.isfinite(xyz).all():
        raise ValueError("短序列 xyz 存在非有限数值")
    lengths = torch.tensor(lengths, dtype=torch.long)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]))
    codes = [sid[16:20] for sid in sample_ids]
    config = OrderedDict([
        ("format_version", CACHE_FORMAT_VERSION), ("representation", CACHE_REPRESENTATION), ("split", "train"),
        ("manifest_hash", None), ("source", "ntu_short"), ("source_manifest", args.manifest_path),
        ("source_manifest_hash", manifest.get("manifest_hash")), ("min_len", MIN_LEN), ("max_len_exclusive", FULL_WINDOW),
        ("h5_path", str(h5_path)), ("excluded_heldout_performers", sorted(heldout)),
    ])
    payload = OrderedDict([
        ("config", config), ("sample_ids", sample_ids), ("action_codes", codes), ("xyz", xyz.float()), ("offsets", offsets),
        ("lengths", lengths), ("actions", torch.tensor([int(code[1:]) - 1 for code in codes], dtype=torch.long)),
    ])
    torch.save(payload, cache_file_path(args.output_dir, "train"))
    print("短序列 {} 条，帧 {}，长度 {}–{}".format(len(sample_ids), int(lengths.sum()), int(lengths.min()), int(lengths.max())), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", default=DEFAULT_MANIFEST)
    parser.add_argument("--output_dir", default="results/forecasting/ntu120_label/ntu2p_short_seq_cache_subjval")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    build(args)


if __name__ == "__main__":
    main()
