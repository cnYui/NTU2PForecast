"""骨盆意图模块训练：只读 train split，两人联合 K 模态，winner-takes-all + 模态概率 + 个人空间项。

设计与预登记：docs/ai/context/20261113-112125-ntu2p-root-intent-design-and-preregistration.md。
"""

import argparse
import copy
import json
from collections import OrderedDict
from pathlib import Path

import torch
from torch.nn import functional as F

from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache
from model.ntu2p_root_intent import RootIntent, wrap
from train.train_ntu2p_phase_gait import log, sample_windows
from utils.fixseed import fixseed
from utils.ntu2p_canonical import NTU2PSceneAugment

PERSONAL_SPACE_M = 0.5


def mode_errors(out, gt_disp, gt_yaw, yaw_weight):
    """[B,K]：两人 50 帧平均位置误差（米）+ yaw_weight × 平均朝向误差（弧度）。"""
    pos = (out["disp"] - gt_disp[:, None]).norm(dim=-1).mean(dim=(2, 3))
    ang = wrap(out["yaw"] - gt_yaw[:, None]).abs().mean(dim=(2, 3))
    return pos + yaw_weight * ang


def personal_space(out, disp, gt_disp):
    """预测两人比真实更近且近于 0.5 m 时的平方惩罚；真实就贴近的动作（拥抱、握手）不受影响。"""
    base = out["last_pelvis"][..., [0, 2]][:, None]
    pred_gap = (base[:, :, 0] + disp[:, :, 0] - base[:, :, 1] - disp[:, :, 1]).norm(dim=-1)
    gt_gap = (base[:, :, 0] + gt_disp[:, :, 0] - base[:, :, 1] - gt_disp[:, :, 1]).norm(dim=-1)
    return F.relu(gt_gap.clamp(max=PERSONAL_SPACE_M) - pred_gap).pow(2).mean()


def feature_stats(model, cache, opts, gen):
    feats = []
    with torch.no_grad():
        for _ in range(16):
            xyz, _, _ = sample_windows(cache, 256, opts.obs_len + opts.pred_len, gen)
            feats.append(model.encode(xyz[:, : opts.obs_len])[2].reshape(-1, model.feat_mean.numel()))
    feats = torch.cat(feats, dim=0)
    return feats.mean(0), feats.std(0).clamp_min(1e-4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--cache_dir", default="results/forecasting/ntu120_label/ntu2p_xyz_seq_cache_subjval")
    parser.add_argument("--manifest_path", default="results/forecasting/ntu120_label/ntu2p_subjval/manifest_subjval_seed0.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modes", type=int, default=6)
    parser.add_argument("--obs_len", type=int, default=10)
    parser.add_argument("--pred_len", type=int, default=50)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--yaw_weight", type=float, default=0.2)
    parser.add_argument("--all_mode_weight", type=float, default=0.05)
    parser.add_argument("--choice_weight", type=float, default=0.5)
    parser.add_argument("--space_weight", type=float, default=10.0)
    parser.add_argument("--mirror_prob", type=float, default=0.5)
    opts = parser.parse_args()
    if not opts.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("意图模块训练必须显式使用可用的 CUDA 设备")
    fixseed(opts.seed)
    device = torch.device(opts.device)
    save = Path(opts.save_dir)
    save.mkdir(parents=True, exist_ok=True)
    handle = open(save / "train_log.jsonl", "a")
    cache = NTU2PXYZSeqCache.load(opts.cache_dir, "train", manifest_path=opts.manifest_path, device=device)
    gen = torch.Generator().manual_seed(opts.seed)
    model = RootIntent(OrderedDict([("modes", opts.modes), ("obs_len", opts.obs_len), ("pred_len", opts.pred_len)])).to(device)
    mean, std = feature_stats(model, cache, opts, gen)
    with torch.no_grad():
        model.feat_mean.copy_(mean)
        model.feat_std.copy_(std)
    ema = copy.deepcopy(model).eval()
    optim = torch.optim.Adam(model.parameters(), lr=opts.lr)
    # A/B 是施动/受动角色，不交换；镜像是合法的几何增广。yaw/平移会被规范化消去，不做。
    augment = NTU2PSceneAugment(yaw_range_deg=0.0, swap_prob=0.0, mirror_prob=opts.mirror_prob)
    window = opts.obs_len + opts.pred_len
    for step in range(1, opts.steps + 1):
        model.train()
        xyz, _, action = sample_windows(cache, opts.batch, window, gen)
        obs, target = augment(xyz[:, : opts.obs_len], xyz[:, opts.obs_len :], gen)
        out = model(obs, action)
        gt_disp, gt_yaw = model.targets(target, out)
        errors = mode_errors(out, gt_disp, gt_yaw, opts.yaw_weight)
        best = errors.argmin(dim=-1)
        rows = torch.arange(errors.shape[0], device=device)
        loss = errors[rows, best].mean()
        if opts.modes > 1:
            loss = loss + opts.all_mode_weight * errors.mean() + opts.choice_weight * F.cross_entropy(out["logits"], best)
        space = personal_space(out, out["disp"][rows, best], gt_disp)
        loss = loss + opts.space_weight * space
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.mul_(opts.ema_decay).add_(p, alpha=1.0 - opts.ema_decay)
            for b_ema, b in zip(ema.buffers(), model.buffers()):
                b_ema.copy_(b)
        if step % 500 == 0 or step == 1:
            usage = torch.bincount(best, minlength=opts.modes).float() / best.numel()
            log(handle, OrderedDict([("step", step), ("loss", float(loss)), ("best_err", float(errors[rows, best].mean())),
                                     ("mean_err", float(errors.mean())), ("space", float(space)),
                                     ("mode_usage", [round(float(u), 3) for u in usage])]))
    torch.save(OrderedDict([("config", ema.config), ("model", ema.state_dict()), ("args", vars(opts))]), save / "root_intent.pt")
    handle.close()


if __name__ == "__main__":
    main()
