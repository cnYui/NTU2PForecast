"""把 InterHuman 双人动作转成与 NTU2P 缓存同格式的完整序列 xyz，作预训练数据。

设计与预登记：docs/ai/context/20261129-155119-ntu2p-interhuman-pretrain-scale-design-and-preregistration.md。
- 原始 pkl 为 60 fps（处理版 motions_processed 正好一半帧数、30 fps），隔 3 帧取 1 帧得 20 fps，与 NTU 一致；
- 每人 root_orient + pose_body（21 个身体关节）按 NTU 的原始布局 [T,56,6] 填入，手、下颌、眼为 0，体型参数不用；
  经与 NTU 缓存完全相同的 raw -> rot6d -> SMPL-X FK 得到 55 关节，关节定义与骨长与 NTU 一致；
- InterHuman 世界系 z 向上，刚体旋转到 NTU 相机系的数据集"上"方向（NTU2P_DATASET_UP），
  使规范化里的 up 估计与回退常量行为与 NTU 相同；
- 短于 60 帧（20 fps）的序列不能截出一个窗口，丢弃；动作标签统一为 NTU 26 类之外的第 27 类"无标签"。
InterHuman 的 train/test 两个划分并入预训练 train，val 划分单独存为 val，只用来看预训练是否过拟合。
"""

import argparse
import os
import pickle
from collections import OrderedDict

import numpy as np
import torch

from data_loaders.forecasting.ntu2p_xyz_seq_cache import CACHE_FORMAT_VERSION, CACHE_REPRESENTATION, cache_file_path
from model.rotation2xyz import Rotation2xyz_x
from utils.ntu2p_canonical import NTU2P_DATASET_UP
from utils.ntu_2p_rot6d import ntu_2p_rot6d_to_xyz, raw_ntu_2p_to_rot6d
from utils.paths import CACHE_INTERHUMAN, resolve_legacy_args

SOURCE_FPS, TARGET_FPS = 60, 20
STRIDE = SOURCE_FPS // TARGET_FPS
MIN_LEN = 60
NO_LABEL_ACTION = 26
CHUNK = 512  # FK 按时间分块，长序列（最长约 3600 帧）不至于一次占满显存


def up_rotation():
    """3x3 矩阵 R，p_ntu = R p_ih：InterHuman 的 z 轴映到 NTU 数据集 up，x 轴映到与之正交的相机 x 方向。"""
    up = np.asarray(NTU2P_DATASET_UP, dtype=np.float64)
    up /= np.linalg.norm(up)
    axis_x = np.array([1.0, 0.0, 0.0]) - up[0] * up
    axis_x /= np.linalg.norm(axis_x)
    axis_y = np.cross(up, axis_x)  # 保证 a × b = up，右手系、行列式 +1
    return torch.tensor(np.stack((axis_x, axis_y, up), axis=1), dtype=torch.float32)


def raw_motion(data):
    """pkl -> raw [T,56,6]（20 fps）。"""
    frames = int(data["person1"]["trans"].shape[0])
    raw = np.zeros((frames, 56, 6), dtype=np.float32)
    for slot, key in ((slice(0, 3), "person1"), (slice(3, 6), "person2")):
        person = data[key]
        raw[:, 0, slot] = person["root_orient"]
        raw[:, 1:22, slot] = person["pose_body"].reshape(frames, 21, 3)
        raw[:, 55, slot] = person["trans"]
    return raw[::STRIDE]


def sequence_xyz(raw, converter, device, rotation):
    out = []
    for begin in range(0, raw.shape[0], CHUNK):
        chunk = torch.from_numpy(raw[begin : begin + CHUNK]).to(device).permute(1, 2, 0).unsqueeze(0)  # [1,56,6,T]
        xyz = ntu_2p_rot6d_to_xyz(raw_ntu_2p_to_rot6d(chunk), converter=converter)[0]  # [T,2,55,3]
        out.append(xyz.cpu())
    xyz = torch.cat(out)
    return torch.einsum("ij,tpkj->tpki", rotation, xyz)


def build(ids, root, converter, device, rotation, split):
    sample_ids, xyz, lengths, dropped = [], [], [], 0
    for index, sid in enumerate(ids):
        with open(os.path.join(root, "motions", sid + ".pkl"), "rb") as handle:
            raw = raw_motion(pickle.load(handle))
        if raw.shape[0] < MIN_LEN:
            dropped += 1
            continue
        seq = sequence_xyz(raw, converter, device, rotation)
        if not torch.isfinite(seq).all():
            raise ValueError("序列 {} 出现非有限值".format(sid))
        sample_ids.append("ih_" + sid)
        xyz.append(seq)
        lengths.append(int(seq.shape[0]))
        if (index + 1) % 500 == 0:
            print("{} {}/{}".format(split, index + 1, len(ids)), flush=True)
    lengths = torch.tensor(lengths, dtype=torch.long)
    offsets = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)[:-1]))
    config = OrderedDict([
        ("format_version", CACHE_FORMAT_VERSION), ("representation", CACHE_REPRESENTATION), ("split", split), ("manifest_hash", None),
        ("source", "interhuman"), ("source_fps", SOURCE_FPS), ("target_fps", TARGET_FPS), ("min_len", MIN_LEN),
        ("action", NO_LABEL_ACTION), ("sequences_dropped_short", dropped), ("up_rotation", rotation.tolist()),
    ])
    return OrderedDict([
        ("config", config), ("sample_ids", sample_ids), ("action_codes", ["interhuman"] * len(sample_ids)),
        ("xyz", torch.cat(xyz).float()), ("offsets", offsets), ("lengths", lengths),
        ("actions", torch.full((len(sample_ids),), NO_LABEL_ACTION, dtype=torch.long)),
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="dataset/interhuman")
    parser.add_argument("--output_dir", default=CACHE_INTERHUMAN)
    parser.add_argument("--device", default="cuda:0")
    args = resolve_legacy_args(parser.parse_args())
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("FK 须与 NTU 缓存一样在 CUDA 上做：--device cuda:0")
    converter = Rotation2xyz_x(device=device, dataset="ntu120_2p")
    rotation = up_rotation()
    read = lambda name: [line.strip() for line in open(os.path.join(args.root, "split", name + ".txt")) if line.strip()]  # noqa: E731
    splits = OrderedDict([("train", read("train") + read("test")), ("val", read("val"))])
    os.makedirs(args.output_dir, exist_ok=True)
    for split, ids in splits.items():
        payload = build(ids, args.root, converter, device, rotation, split)
        torch.save(payload, cache_file_path(args.output_dir, split))
        print("{}：序列 {}（丢弃过短 {}），帧 {}".format(split, len(payload["sample_ids"]), payload["config"]["sequences_dropped_short"],
                                              int(payload["lengths"].sum())), flush=True)


if __name__ == "__main__":
    main()
