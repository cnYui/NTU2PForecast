"""NTU2P rot6d 输入输出 JiT 流（R6）训练入口。

设计：docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md。
训练目标与 BR 相同：确定性端点上的 FD2 完整损失配方 + 随机 t 的 JiT v-loss + 高 t 配方分支；配方损失作用在
FK 得到的 55 关节 xyz 上，v-loss 作用在 rot6d 残差系数上。参数沿用 train_ntu2p_jitflow 的命令行（同名同义），
另加 --rot_cache_dir；BR 之后加入的数据与损失开关（预训练、联合训练、短序列、PGait 联合、窗口筛选等）这里不支持。
"""

import json
import os
import random
from collections import OrderedDict

import torch

from data_loaders.forecasting.ntu2p_rot6d_seq_cache import NTU2PRot6dSeqCache
from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache, NTU2PXYZTrainSampler
from model.forecasting_ntu2p_rot6d_flow import NTU2PRot6dFlow, count_parameters
from train.train_ntu2p_jitflow import _maybe_self_cond, flow_loss, recipe_flow_loss, recipe_loss
from train.train_ntu2p_jitflow import build_arg_parser as build_flow_arg_parser
from train.train_ntu2p_residual_refiner_xyz import _append_log, _ema_model, _update_ema, _utc_now, _write_json
from train.train_ntu2p_v2 import _base_loss_args, _device, _estimate_scales, _save_checkpoint, old_scale_starts
from utils.fixseed import fixseed
from utils.paths import CACHE_ROT6D_SUBJVAL, refuse_existing_run, resolve_legacy_args

ARCH = "rot6d_flow"
# BR 之后加入、本入口未实现的开关：取非默认值即报错，避免以为生效了。
UNSUPPORTED = OrderedDict(
    [
        ("contact_graph", False), ("causal_cross", False), ("contact_curve_weight", 0.0), ("proximity_curve_weight", 0.0),
        ("foot_contact_bce_weight", 0.0), ("foot_self_lock_weight", 0.0), ("foot_swing_weight", 0.0), ("init_checkpoint", None),
        ("gait_head_init", None), ("personal_space_weight", 0.0), ("drop_label_artifacts", "none"), ("focus_turn_start_prob", 0.0),
        ("pretrain_cache_dir", None), ("short_cache_dir", None), ("joint_cache_dir", None), ("augment_mirror_prob", 0.0),
    ]
)


def check_args(args):
    for key, default in UNSUPPORTED.items():
        if getattr(args, key) != default:
            raise ValueError("R6 入口不支持 --{}（须保持 {}）".format(key, default))
    if args.denoiser != "stg":
        raise ValueError("R6 只有时空图 Transformer 去噪器：--denoiser stg")
    if args.flow_recipe_weight < 0 or not 0.0 <= args.flow_recipe_t_min < 1.0:
        raise ValueError("--flow_recipe_weight 须 ≥ 0，--flow_recipe_t_min 须在 [0,1)")


def model_kwargs_from_args(args):
    kwargs = OrderedDict(
        [
            ("self_cond", args.self_cond),
            ("obs_len", args.obs_len),
            ("pred_len", args.pred_len),
            ("num_actions", args.num_actions),
            ("ramp_mode", args.ramp_mode),
            ("ramp_saturate_frames", args.ramp_saturate_frames),
            ("canonical_ab_fallback", args.canonical_ab_fallback),
        ]
    )
    kwargs.update(json.loads(args.flow_kwargs))
    return kwargs


def estimate_coef_scales(args, cache, rot_cache, model_kwargs, device):
    """GT 系数在 train 上的骨盆 / 旋转两组尺度：逐窗口 RMS 的中位数（窗口与 BR 相同，中位数不受个别拟合跳变影响）。"""
    probe = NTU2PRot6dFlow(**dict(model_kwargs, root_scale=1.0, local_scale=1.0)).to(device)
    window_len = args.obs_len + args.pred_len
    seq_index = torch.arange(len(cache), dtype=torch.long)
    start = old_scale_starts(cache, args.seed, window_len)
    per_window = ([], [])
    with torch.no_grad():
        for begin in range(0, len(cache), args.eval_batch_size):
            end = min(begin + args.eval_batch_size, len(cache))
            window = cache.gather_windows(seq_index[begin:end], start[begin:end], window_len)
            context = rot_cache.context(seq_index[begin:end], start[begin:end], args.obs_len, args.pred_len)
            prep = probe.prepare(window[:, : args.obs_len], cache.actions[seq_index[begin:end].to(cache.device)], context)
            for index, value in enumerate(probe.encode_target(prep, window[:, args.obs_len :])):
                per_window[index].append(value.double().pow(2).flatten(1).mean(dim=1).sqrt().cpu())
    return tuple(max(float(torch.cat(values).median().item()), 1e-6) for values in per_window)


def endpoint_loss(model, prep, obs_xyz, target_xyz, args, loss_args, scales):
    """确定性端点（t=0、z=0，自条件按概率）+ FD2 完整损失配方。"""
    batch_size = int(obs_xyz.shape[0])
    z_root, z_local = model.zero_state(batch_size, obs_xyz)
    t = obs_xyz.new_zeros(batch_size)
    sc = _maybe_self_cond(model, prep, z_root, z_local, t, args)
    root, local = model.denoise(prep, z_root, z_local, t, sc=sc)
    return recipe_loss(model, prep, root, local, obs_xyz, target_xyz, args, loss_args, scales)


def _scalar(value):
    return float(value.detach().cpu().item())


def run(args):
    check_args(args)
    fixseed(args.seed)
    device = _device(args)
    args.device = str(device)
    args.pipeline = "ntu2p_xyz_seq_cache+rot6d_seq_cache"
    args.arch = ARCH
    refuse_existing_run(args.save_dir, args, build_arg_parser())
    os.makedirs(args.save_dir, exist_ok=True)
    cache = NTU2PXYZSeqCache.load(args.cache_dir, "train", manifest_path=args.manifest_path, device=device)
    rot_cache = NTU2PRot6dSeqCache.load(args.rot_cache_dir, "train", device=device, xyz_cache=cache)
    sampler = NTU2PXYZTrainSampler(cache, args.batch_size, seed=args.seed, obs_len=args.obs_len, pred_len=args.pred_len)
    kwargs = model_kwargs_from_args(args)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        root_scale, local_scale = estimate_coef_scales(args, cache, rot_cache, kwargs, device)
    args.coef_scales = OrderedDict([("root", root_scale), ("local", local_scale)])
    model = NTU2PRot6dFlow(**dict(kwargs, root_scale=root_scale, local_scale=local_scale)).to(device)
    loss_scales = _estimate_scales(args, cache) if args.loss_scale_normalize else None
    args.loss_scales = loss_scales
    loss_args = _base_loss_args(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.num_params = count_parameters(model)
    args.model_config = model.config()
    _write_json(os.path.join(args.save_dir, "args.json"), vars(args))
    log_path = os.path.join(args.save_dir, "train_log.jsonl")
    print("Training NTU2P rot6d flow (R6): params={} scales=({:.5f},{:.5f}) device={}".format(
        args.num_params, root_scale, local_scale, device), flush=True)
    random.seed(args.seed)
    ema = _ema_model(model) if args.ema_decay > 0 else None
    ema_dir = os.path.join(args.save_dir, "ema")
    checkpoint = None
    window_len = args.obs_len + args.pred_len
    for step in range(1, args.num_steps + 1):
        model.train()
        batch = sampler.sample()
        obs_xyz, target_xyz, action = batch["obs_xyz"], batch["target_xyz"], batch["action"]
        context = rot_cache.context(batch["seq_index"], batch["start"], args.obs_len, window_len - args.obs_len)
        prep = model.prepare(obs_xyz, action, context)
        with torch.no_grad():
            x_root, x_local = model.encode_target(prep, target_xyz)
        loss_ep, delta_reg, _, extra_values, extra_weighted = endpoint_loss(model, prep, obs_xyz, target_xyz, args, loss_args, loss_scales)
        loss_v = flow_loss(model, prep, x_root, x_local, args)
        loss = loss_ep + float(args.flow_loss_weight) * loss_v
        loss_r = None
        if args.flow_recipe_weight > 0:
            loss_r = recipe_flow_loss(model, prep, x_root, x_local, obs_xyz, target_xyz, args, loss_args, loss_scales)[0]
            loss = loss + float(args.flow_recipe_weight) * loss_r
        if not torch.isfinite(loss):
            raise ValueError("训练 loss 非有限（step {}）".format(step))
        optimizer.zero_grad()
        loss.backward()
        if args.clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
        optimizer.step()
        if ema is not None:
            _update_ema(ema, model, args.ema_decay)
        record = OrderedDict(
            [
                ("step", int(step)),
                ("train_loss", _scalar(loss)),
                ("endpoint_loss", _scalar(loss_ep)),
                ("flow_loss", _scalar(loss_v)),
                ("delta_reg", _scalar(delta_reg)),
                ("lr", float(optimizer.param_groups[0]["lr"])),
                ("device", str(device)),
                ("created_at", _utc_now()),
            ]
        )
        if loss_r is not None:
            record["flow_recipe_loss"] = _scalar(loss_r)
        for name, value in extra_values.items():
            record[name] = _scalar(value)
            record[name + "_share"] = _scalar(extra_weighted[name] / loss)
        if step == 1 or step % args.log_interval == 0:
            print("step[{}]: loss[{:.5f}] endpoint[{:.5f}] flow[{:.5f}]".format(
                step, record["train_loss"], record["endpoint_loss"], record["flow_loss"]), flush=True)
        if step % args.save_interval == 0 or step == args.num_steps:
            checkpoint = _save_checkpoint(args, model, optimizer, step)
            record["checkpoint"] = checkpoint
            if ema is not None:
                record["ema_checkpoint"] = _save_checkpoint(args, ema, None, step, save_dir=ema_dir)
        _append_log(log_path, record)
    print("Training finished. final_checkpoint={}".format(checkpoint), flush=True)
    return checkpoint


def build_arg_parser():
    parser = build_flow_arg_parser()
    parser.description = "NTU2P rot6d 输入输出 JiT 流（R6）训练入口"
    parser.add_argument("--rot_cache_dir", default=CACHE_ROT6D_SUBJVAL, help="与 --cache_dir 同 manifest 的 rot6d 缓存")
    return parser


if __name__ == "__main__":
    run(resolve_legacy_args(build_arg_parser().parse_args()))
