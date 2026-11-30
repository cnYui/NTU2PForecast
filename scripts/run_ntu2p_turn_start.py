"""转向起步窗口过采样（H-val 3 seed）：训练对照 C（q=0）与实验 T（q=0.2），评价、分组走向指标与预登记判定。

预登记：docs/ai/context/20261129-104700-ntu2p-turn-start-sampling-design-and-preregistration.md。
两组配置与原 BR 相同（10000 step），只差 --focus_turn_start_prob；评价 ode0，分别不接 / 接同 seed 的 PGait v4b。
只用受试者留出 val，不碰 test，不加后处理。
"""

import argparse
import json
import statistics
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

from scripts.diag_ntu2p_root_direction import ACTION_NAMES, analyze, angle
from scripts.run_ntu2p_bandflow import CANDIDATES
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_footloss_sample import seed_row
from scripts.run_ntu2p_gait_joint import COLUMNS, EXTRA_GAIT, SUB, evaluate, pgait_checkpoint
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from utils.ntu2p_turn_start import start_flags
from utils.paths import resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
STEPS = 10000
ARMS = OrderedDict([("C", 0.0), ("T", 0.2)])
GROUPS = ("turn_start", "facing_start", "walking", "static")
PRIMARY_PASS, PRIMARY_PARTIAL = 0.90, 0.95
MPJPE_TOL, GROUP_TOL = 1.003, 1.03
REPORT_ACTIONS = ("push", "walk apart", "walk towards", "follow", "support")
CASE = 194


def train(arm, seed, log):
    directory = SAVE / "ntu2p_turnstart_subjval_{}_s{}_{}".format(arm, seed, STEPS)
    checkpoint = directory / "ema/model{:09d}.pt".format(STEPS)
    if not checkpoint.exists():
        say("训练 {} s{}".format(arm, seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--focus_turn_start_prob", str(ARMS[arm])]
            + S2_5_RECIPE + FD2_ADDONS + CANDIDATES["BR"] + common_args(PROTOCOL), log)
    return checkpoint


def job(task):
    arm, seed = task
    out = SUB / "turnstart_s{}".format(seed)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = train(arm, seed, out / "{}_train.log".format(arm))
    say("评价 {} s{}".format(arm, seed))
    evaluate(out, arm + "BR", checkpoint, out / "{}_eval.log".format(arm))
    evaluate(out, arm + "PG", checkpoint, out / "{}_eval.log".format(arm), gait_head=pgait_checkpoint(seed))


def direction_row(path):
    """分组末位置误差与错向人数；末位置误差按人平均，错向只在移动者中计。"""
    arrays = torch.load(str(path))
    obs, target, pred = (arrays["obs_xyz"].double(), arrays["target_xyz"].double(), arrays["methods"]["model"].double())
    actions = arrays["actions"]
    truth = start_flags(torch.cat((obs, target), dim=1))
    guess = start_flags(torch.cat((obs, pred), dim=1))["displacement"]
    gt = truth["displacement"]
    end_err = (guess - gt).norm(dim=-1)  # [B,2]
    angles = angle(guess, gt)
    wrong = angles > 45
    ratio = guess.norm(dim=-1) / gt.norm(dim=-1).clamp_min(1e-9)
    masks = OrderedDict((name, truth[name]) for name in GROUPS[:-1])
    masks["static"] = ~truth["moving"]
    row = OrderedDict()
    for name, mask in masks.items():
        row["end_" + name] = float(end_err[mask].mean())
    for name in ("turn_start", "facing_start", "walking"):
        row["wrong_" + name] = int((wrong & masks[name]).sum())
    row["wrong_all"] = int((wrong & truth["moving"]).sum())
    row["short_turn_start"] = int(((ratio < 0.5) & masks["turn_start"]).sum())
    summary = analyze(obs, target, pred, actions)[0]
    row["R4"] = int(round(summary["overlap_window_frac"] * summary["windows"]))
    # 以下只报告、不参与判定。
    per_window = (pred - target).norm(dim=-1).mean(dim=(1, 2, 3))
    named = torch.zeros_like(actions, dtype=torch.bool)
    for name in REPORT_ACTIONS:
        mask = actions == ACTION_NAMES.index(name)
        named |= mask
        row["mpjpe_" + name] = float(per_window[mask].mean())
        turn = masks["turn_start"] & mask[:, None]
        row["end_turn_" + name] = float(end_err[turn].mean()) if bool(turn.any()) else None
    row["mpjpe_其余"] = float(per_window[~named].mean())
    follow = (actions == ACTION_NAMES.index("follow"))[:, None] & truth["moving"]
    for person, who in enumerate("AB"):
        values = angles[:, person][follow[:, person]]
        row["follow_{}_angle_median".format(who)] = float(values.median())
    row["case{}_angle".format(CASE)] = [round(float(value), 1) for value in angles[CASE]]
    return row


def full_row(out, name):
    values = seed_row(out, name, "ode0")
    values.update(direction_row(out / "{}_ode0_arrays.pt".format(name)))
    return values


def mean_rows(rows):
    """逐键均值；只有全部 seed 都是数值的键参与（#194 的逐人角度保留在 per_seed 里）。"""
    mean = OrderedDict()
    for key in rows[0]:
        values = [row[key] for row in rows]
        if all(isinstance(value, (int, float)) for value in values):
            mean[key] = statistics.mean(values)
    return mean


def judge(per_seed, means):
    seeds = sorted(per_seed)
    cand, ref, gait = means["T"], means["C"], means["T + PGait"]
    total = lambda row_name, key: sum(per_seed[seed][row_name][key] for seed in seeds)
    guards, _ = decide(cand, ref, MPJPE_TOL)  # G1 与 G6
    guards = OrderedDict((key.replace("BR", "C"), ok) for key, ok in guards.items())
    for label, key in (("G2 顺朝向起步", "end_facing_start"), ("G3 已在走", "end_walking"), ("G4 不移动者", "end_static")):
        guards["{}末位置误差 ≤ {}×C".format(label, GROUP_TOL)] = cand[key] <= GROUP_TOL * ref[key]
    guards["G5 全体错向人数（合计）≤ C"] = total("T", "wrong_all") <= total("C", "wrong_all")
    guards["G5 重叠窗口（合计）≤ C"] = total("T", "R4") <= total("C", "R4")
    for key, test in EXTRA_GAIT.items():
        guards["G7 " + key] = bool(test(gait))
    primary = cand["end_turn_start"] / ref["end_turn_start"]
    wins = [per_seed[seed]["T"]["end_turn_start"] < per_seed[seed]["C"]["end_turn_start"] for seed in seeds]
    wrong_ok = total("T", "wrong_turn_start") <= total("C", "wrong_turn_start")
    passed = all(guards.values())
    if passed and primary <= PRIMARY_PASS and all(wins) and wrong_ok:
        level = "达标"
    elif passed and PRIMARY_PASS < primary <= PRIMARY_PARTIAL:
        level = "部分改善"
    else:
        level = "无效"
    return OrderedDict([("primary_ratio", primary), ("seed_wins", wins), ("wrong_turn_start_sum", OrderedDict(
        (name, total(name, "wrong_turn_start")) for name in ("C", "T"))), ("wrong_all_sum", OrderedDict(
        (name, total(name, "wrong_all")) for name in ("C", "T"))), ("R4_sum", OrderedDict(
        (name, total(name, "R4")) for name in ("C", "T"))), ("guards", guards), ("level", level)])


def fmt(value):
    return "{:.5f}".format(value) if isinstance(value, float) else str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=3)
    opts = resolve_legacy_args(parser.parse_args())
    tasks = [(arm, seed) for seed in opts.seeds for arm in ARMS]
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(job, tasks))

    per_seed = OrderedDict()
    for seed in opts.seeds:
        out = SUB / "turnstart_s{}".format(seed)
        per_seed[seed] = OrderedDict([
            ("原 BR", full_row(SUB / "footloss_s{}".format(seed), "BR")),
            ("原 BR + PGait", full_row(SUB / "phase_gait_v4b_s{}".format(seed), "PG")),
            ("C", full_row(out, "CBR")), ("T", full_row(out, "TBR")),
            ("C + PGait", full_row(out, "CPG")), ("T + PGait", full_row(out, "TPG")),
        ])
    names = list(per_seed[opts.seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in opts.seeds])) for name in names)
    verdict = judge(per_seed, means)
    (SUB / "turnstart_summary.json").write_text(json.dumps(
        OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdict)]), ensure_ascii=False, indent=2))

    direction = ["end_{}".format(name) for name in GROUPS] + ["wrong_turn_start", "wrong_facing_start", "wrong_walking", "wrong_all",
                                                              "short_turn_start", "R4"]
    extra = ["mpjpe_" + name for name in REPORT_ACTIONS + ("其余",)] + ["follow_A_angle_median", "follow_B_angle_median"]
    lines = ["# 转向起步过采样（H-val，{} seed 均值）".format(len(opts.seeds))]
    for title, cols in (("整体与步态", list(COLUMNS[:1]) + list(COLUMNS[2:])), ("走向分组（计数为每 seed 平均人数）", direction),
                        ("只报告", extra)):
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in opts.seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} mpjpe {:.5f} / 转向起步误差 {:.4f} / #194 角度 {}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["end_turn_start"], per_seed[seed][name]["case{}_angle".format(CASE)])
            for name in ("原 BR", "C", "T")))
    lines += ["", "## 判定：" + verdict["level"], "", "- 主指标 T / C = {:.4f}（达标 ≤ {}，部分 ≤ {}）".format(
        verdict["primary_ratio"], PRIMARY_PASS, PRIMARY_PARTIAL), "- 逐 seed T 优于 C：{}".format(verdict["seed_wins"]),
        "- 转向起步错向人数合计：{}".format(dict(verdict["wrong_turn_start_sum"])),
        "- 全体错向合计：{}；重叠窗口合计：{}".format(dict(verdict["wrong_all_sum"]), dict(verdict["R4_sum"]))]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    (SUB / "turnstart_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
