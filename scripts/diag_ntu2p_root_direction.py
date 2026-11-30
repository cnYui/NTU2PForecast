"""走向（骨盆轨迹）诊断：错得有多常见、错在方向还是速度、各动作如何、随机样本里有没有对的走向。

只读已有导出数组（eval_ntu2p_v2 --export_arrays），不训练、不评新 test。PGait 只改腿，骨盆与 BR:ode0 相同，
所以走向结论对当前主线同样成立。
"""

import json
import math
from collections import OrderedDict
from pathlib import Path

import torch

from utils.ntu2p_canonical import estimate_up
from utils.paths import LegacyPath

PELVIS = 0
FPS = 20.0
MOVING_M = 0.5  # 与审查视频选步行窗的口径一致
OVERLAP_M = 0.35
BASE = LegacyPath("results/forecasting/ntu120_label/ntu2p_jitflow")
OUT = BASE / "root_direction_diag"
# 26 类双人动作（manifest 的 A001–A026 依次对应 NTU120 的 A050–A060、A106–A120），已用审查例的动作名核对。
ACTION_NAMES = ["punch", "kick", "push", "pat back", "point finger", "hug", "give object", "touch pocket", "handshake",
                "walk towards", "walk apart", "hit with object", "wield knife", "knock over", "grab stuff", "shoot with gun",
                "step on foot", "high-five", "cheers", "carry together", "take photo", "follow", "whisper", "exchange",
                "support", "rock-paper-scissors"]


def load(path):
    arrays = torch.load(str(path), map_location="cpu")
    return arrays["obs_xyz"].double(), arrays["target_xyz"].double(), arrays["methods"]["model"].double(), arrays["actions"]


def flat(v, up):
    """去掉竖直分量；up [B,3] 广播到 v 的批维。"""
    shape = [up.shape[0]] + [1] * (v.dim() - 2) + [3]
    u = up.view(shape)
    return v - (v * u).sum(-1, keepdim=True) * u


def displacement(seq, obs, up):
    """[B,T,2,55,3] -> 骨盆相对观测末帧的水平位移 [B,T,2,3]。"""
    return flat(seq[:, :, :, PELVIS] - obs[:, -1:, :, PELVIS], up)


def angle(a, b):
    cos = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-9)
    return torch.rad2deg(torch.acos(cos.clamp(-1, 1)))


def rotate_about(v, up, theta):
    """绕 up 轴转 theta（弧度），v [B,T,2,3]，theta [B,2]。"""
    u = up.view(-1, 1, 1, 3)
    c, s = torch.cos(theta)[:, None, :, None], torch.sin(theta)[:, None, :, None]
    return v * c + torch.cross(u.expand_as(v), v, dim=-1) * s + u * (u * v).sum(-1, keepdim=True) * (1 - c)


def signed_angle(a, b, up):
    u = up.view(-1, 1, 3)
    return torch.atan2((torch.cross(a, b, dim=-1) * u).sum(-1), (a * b).sum(-1))


def mpjpe(pred, target):
    return float((pred - target).norm(dim=-1).mean())


def analyze(obs, target, pred, actions):
    up = estimate_up(obs.float()).double()
    gt_d, pr_d = displacement(target, obs, up), displacement(pred, obs, up)
    gt_end, pr_end = gt_d[:, -1], pr_d[:, -1]  # [B,2,3]
    vel = flat(obs[:, -1, :, PELVIS] - obs[:, -4, :, PELVIS], up) / 3.0
    cv_end = vel * target.shape[1]  # 匀速外推参照
    moving = gt_end.norm(dim=-1) >= MOVING_M
    ang, cv_ang = angle(pr_end, gt_end), angle(cv_end, gt_end)
    ratio = pr_end.norm(dim=-1) / gt_end.norm(dim=-1).clamp_min(1e-9)

    # 三个 oracle：只换整条骨盆轨迹 / 只纠正方向 / 只纠正速度，局部姿态不动，量化走向对 mpjpe 的上限影响。
    root_fix = pred + (target[:, :, :, PELVIS] - pred[:, :, :, PELVIS]).unsqueeze(3)
    theta = torch.where(moving, signed_angle(pr_end, gt_end, up), torch.zeros_like(ratio))
    dir_fix = pred + (rotate_about(pr_d, up, theta) - pr_d).unsqueeze(3)
    scale = torch.where(moving, (gt_end.norm(dim=-1) / pr_end.norm(dim=-1).clamp_min(0.05)).clamp(max=5.0), torch.ones_like(ratio))
    speed_fix = pred + (pr_d * (scale[:, None, :, None] - 1)).unsqueeze(3)

    gt_gap = flat(target[:, :, 0, PELVIS] - target[:, :, 1, PELVIS], up).norm(dim=-1).min(dim=1).values
    pr_gap = flat(pred[:, :, 0, PELVIS] - pred[:, :, 1, PELVIS], up).norm(dim=-1).min(dim=1).values
    overlap = (pr_gap < OVERLAP_M) & (gt_gap >= 2 * OVERLAP_M)

    per_window = (pred - target).norm(dim=-1).mean(dim=(1, 2, 3))
    worst = per_window.argsort(descending=True)[:25]
    moving_win = moving.any(dim=1)
    summary = OrderedDict([
        ("windows", int(obs.shape[0])),
        ("moving_person_frac", float(moving.double().mean())),
        ("moving_window_frac", float(moving_win.double().mean())),
        ("ang_err_median", float(ang[moving].median())),
        ("ang_err_gt45_frac", float((ang[moving] > 45).double().mean())),
        ("ang_err_gt90_frac", float((ang[moving] > 90).double().mean())),
        ("const_vel_ang_err_median", float(cv_ang[moving].median())),
        ("speed_ratio_median", float(ratio[moving].median())),
        ("speed_ratio_lt05_frac", float((ratio[moving] < 0.5).double().mean())),
        ("end_err_moving_mean_m", float((pr_end - gt_end).norm(dim=-1)[moving].mean())),
        ("overlap_window_frac", float(overlap.double().mean())),
        ("mpjpe", mpjpe(pred, target)),
        ("mpjpe_root_oracle", mpjpe(root_fix, target)),
        ("mpjpe_dir_oracle", mpjpe(dir_fix, target)),
        ("mpjpe_speed_oracle", mpjpe(speed_fix, target)),
        ("moving_window_mpjpe_share", float(per_window[moving_win].sum() / per_window.sum())),
        ("worst25_moving_frac", float(moving_win[worst].double().mean())),
    ])
    by_action = OrderedDict()
    for a in range(len(ACTION_NAMES)):
        mask = (actions == a)[:, None] & moving
        if int(mask.sum()) < 5:
            continue
        by_action[ACTION_NAMES[a]] = OrderedDict([
            ("moving_persons", int(mask.sum())),
            ("ang_err_median", float(ang[mask].median())),
            ("gt45_frac", float((ang[mask] > 45).double().mean())),
            ("speed_ratio_median", float(ratio[mask].median())),
            ("end_err_mean_m", float((pr_end - gt_end).norm(dim=-1)[mask].mean())),
        ])
    return summary, by_action, OrderedDict(ang=ang, ratio=ratio, moving=moving, gt_end=gt_end, pr_end=pr_end, up=up)


def sample_coverage(ode, samples, obs, target):
    """ode0 走向错（>45°）的人，3 个随机样本里是否至少一个对（<30°）。"""
    up = estimate_up(obs.float()).double()
    gt_end = displacement(target, obs, up)[:, -1]
    moving = gt_end.norm(dim=-1) >= MOVING_M
    wrong = (ode["ang"] > 45) & moving
    angs = torch.stack([angle(displacement(s, obs, up)[:, -1], gt_end) for s in samples])
    hit = (angs < 30).any(dim=0)
    best = angs.min(dim=0).values
    return OrderedDict([("ode0_wrong_persons", int(wrong.sum())),
                        ("sample_hit_frac", float(hit[wrong].double().mean()) if wrong.any() else float("nan")),
                        ("best_sample_ang_median_on_wrong", float(best[wrong].median()) if wrong.any() else float("nan")),
                        ("sample_ang_median_all_moving", float(angs[:, moving].median()))])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = OrderedDict()
    test = BASE / "original" / "bandflow_test"
    for name, stem in (("BR:ode0", "BR_ode0_s{}_arrays.pt"), ("FD2", "FD2_s{}_arrays.pt")):
        rows = []
        for seed in (0, 1, 2):
            obs, target, pred, actions = load(test / stem.format(seed))
            summary, by_action, _ = analyze(obs, target, pred, actions)
            rows.append((summary, by_action))
        keys = rows[0][0].keys()
        report["test " + name] = OrderedDict((k, sum(r[0][k] for r in rows) / 3) for k in keys)
        if name == "BR:ode0":
            report["test BR:ode0 by_action(s0)"] = rows[0][1]
    hval = BASE / "subjval"
    obs, target, pred, actions = load(hval / "footloss_s0" / "BR_ode0_arrays.pt")
    summary, by_action, detail = analyze(obs, target, pred, actions)
    report["H-val BR:ode0 s0"] = summary
    report["H-val BR:ode0 s0 by_action"] = by_action
    report["H-val #194"] = OrderedDict((k, [round(float(x), 3) for x in detail[k][194]]) for k in ("ang", "ratio"))
    report["H-val #194"]["gt_end_m"] = [round(float(x), 3) for x in detail["gt_end"][194].norm(dim=-1)]
    report["H-val #194"]["pred_end_m"] = [round(float(x), 3) for x in detail["pr_end"][194].norm(dim=-1)]
    for tau in ("t05", "t03"):
        samples = [load(hval / "footloss_sample_s0" / "BR_{}s{}_arrays.pt".format(tau, s))[2] for s in (2718, 2719, 2720)]
        report["H-val samples " + tau] = sample_coverage(detail, samples, obs, target)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
