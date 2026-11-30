"""把 NTU 双人 manifest 每条完整序列的关节旋转（rot6d，原始相机系）存盘，与同 manifest 的 xyz 缓存逐帧对齐。

设计：docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md。
- 来源与 xyz 缓存相同：h5 原始 axis-angle [T,56,6]（0–54 为两人各关节旋转，55 为平移）；
- 身体 22 个关节（全局朝向 + 21 个身体关节）存 float32，下颌、双眼与手指 33 个关节只在观测末帧使用，存 float16；
- 每条序列用本项目的关节 FK（utils/ntu2p_smplx_fk.py）从平移 + 旋转重建 55 关节，与 xyz 缓存逐帧比较，
  最大误差超过 --max_fk_error 即中止：保证模型里的 FK 与评价所用的真值是同一副骨架。
"""

import argparse
import json
import os
from collections import OrderedDict

import h5py
import torch

from data_loaders.forecasting.ntu2p_rot6d_seq_cache import ROT6D_CACHE_FORMAT_VERSION, rot6d_cache_file_path
from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache
from data_loaders.forecasting.ntu_2p_diffusion import load_ntu_2p_diffusion_manifest
from utils.ntu2p_smplx_fk import BODY_JOINTS, SMPLX_JOINTS, SMPLXJointFK
from utils.paths import resolve_legacy_args
from utils.rotation_conversions import axis_angle_to_matrix, matrix_to_rotation_6d, rotation_6d_to_matrix

TRANSLATION_SLOT = 55
FK_CHUNK = 4096


def _h5_path(manifest, split):
    source = manifest["source_paths"]
    return source["train_h5_path"] if split in ("train", "val") else source["test_h5_path"]


@torch.no_grad()
def _sequence(handle, sample_id, length):
    raw = torch.from_numpy(handle[sample_id][:]).double()  # [T,56,6]
    if int(raw.shape[0]) != int(length):
        raise ValueError("{} h5 长度 {} 与 manifest {} 不一致".format(sample_id, int(raw.shape[0]), length))
    pose = torch.stack((raw[:, :SMPLX_JOINTS, 0:3], raw[:, :SMPLX_JOINTS, 3:6]), dim=1)  # [T,2,55,3]
    trans = torch.stack((raw[:, TRANSLATION_SLOT, 0:3], raw[:, TRANSLATION_SLOT, 3:6]), dim=1)  # [T,2,3]
    return matrix_to_rotation_6d(axis_angle_to_matrix(pose)).float(), trans.float()


@torch.no_grad()
def _fk_error(fk, rot6d, trans, xyz, device):
    """逐块用 FK 重建并与 xyz 缓存比较，返回 (最大误差, 平均误差)，单位米。"""
    worst, total, count = 0.0, 0.0, 0
    for begin in range(0, int(rot6d.shape[0]), FK_CHUNK):
        end = min(begin + FK_CHUNK, int(rot6d.shape[0]))
        mats = rotation_6d_to_matrix(rot6d[begin:end].to(device))
        pred = fk(trans[begin:end].to(device), mats)
        error = (pred - xyz[begin:end].to(device)).norm(dim=-1)
        worst = max(worst, float(error.max().item()))
        total += float(error.sum().item())
        count += int(error.numel())
    return worst, total / max(count, 1)


def build_split(args, manifest, split, fk, device):
    entries = manifest["splits"][split]
    xyz_cache = NTU2PXYZSeqCache.load(args.xyz_cache_dir, split, manifest_path=args.manifest_path, device="cpu")
    if list(xyz_cache.sample_ids) != [str(item["sample_id"]) for item in entries]:
        raise ValueError("{}：xyz 缓存的序列顺序与 manifest 不一致".format(split))
    rot6d, trans = [], []
    with h5py.File(str(_h5_path(manifest, split)), "r") as handle:
        for index, entry in enumerate(entries):
            value, offset = _sequence(handle, str(entry["sample_id"]), int(entry["length"]))
            rot6d.append(value)
            trans.append(offset)
            if (index + 1) % 500 == 0:
                print("{} {}/{}".format(split, index + 1, len(entries)), flush=True)
    rot6d, trans = torch.cat(rot6d), torch.cat(trans)
    if int(rot6d.shape[0]) != int(xyz_cache.xyz.shape[0]):
        raise ValueError("{}：帧数 {} 与 xyz 缓存 {} 不一致".format(split, int(rot6d.shape[0]), int(xyz_cache.xyz.shape[0])))
    worst, mean = _fk_error(fk, rot6d, trans, xyz_cache.xyz, device)
    print("{}：FK 重建对 xyz 缓存 最大误差 {:.2e} m，平均 {:.2e} m".format(split, worst, mean), flush=True)
    if worst > float(args.max_fk_error):
        raise ValueError("{}：FK 最大误差 {:.3e} m 超过 {:.1e}".format(split, worst, float(args.max_fk_error)))
    config = OrderedDict([
        ("format_version", ROT6D_CACHE_FORMAT_VERSION),
        ("layout", "body [F,2,22,6] float32 + rest [F,2,33,6] float16；rot6d 为 matrix_to_rotation_6d；0 号为原始相机系全局朝向；"
                   "帧顺序、offsets、lengths 与同 manifest 的 xyz 缓存逐帧相同；平移即 xyz 缓存的骨盆位置"),
        ("split", split), ("manifest_path", str(args.manifest_path)), ("manifest_hash", manifest.get("manifest_hash")),
        ("h5_path", str(_h5_path(manifest, split))), ("xyz_cache_dir", str(args.xyz_cache_dir)),
        ("fk_max_error_m", worst), ("fk_mean_error_m", mean),
    ])
    return OrderedDict([
        ("config", config), ("sample_ids", list(xyz_cache.sample_ids)), ("offsets", xyz_cache.offsets_cpu.clone()),
        ("lengths", xyz_cache.lengths_cpu.clone()), ("body", rot6d[:, :, :BODY_JOINTS].contiguous()),
        ("rest", rot6d[:, :, BODY_JOINTS:].half().contiguous()),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_path", required=True)
    parser.add_argument("--xyz_cache_dir", required=True)
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_fk_error", type=float, default=1e-3)
    args = resolve_legacy_args(parser.parse_args())
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但 CUDA 不可用")
    manifest = load_ntu_2p_diffusion_manifest(args.manifest_path)
    fk = SMPLXJointFK().to(device)
    os.makedirs(args.save_dir, exist_ok=True)
    for split in args.splits:
        payload = build_split(args, manifest, split, fk, device)
        path = rot6d_cache_file_path(args.save_dir, split)
        torch.save(payload, path)
        with open(path + ".json", "w") as handle:
            json.dump(payload["config"], handle, indent=2, ensure_ascii=False)
        print("{} -> {}（{} 条序列，{} 帧）".format(split, path, len(payload["sample_ids"]), int(payload["body"].shape[0])), flush=True)


if __name__ == "__main__":
    main()
