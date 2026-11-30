"""路线 C：个人空间损失加进 BR 微调（H-val seed 0），训练、评价与预登记判定。

预登记：docs/ai/context/20261116-142802-ntu2p-route-c-personal-space-loss-preregistration.md。
对照是路线 A 的 C0（scripts/run_ntu2p_gait_joint.py 产出：同一初始权重、同样 3000 step、无该损失），评价接原 PGait v4b。
"""

import argparse
import json
from collections import OrderedDict

from scripts.run_ntu2p_bandflow import CANDIDATES
from scripts.run_ntu2p_gait_joint import COLUMNS, SUB, br_checkpoint, evaluate, pgait_checkpoint, row
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from scripts.run_ntu2p_root_intent import root_row
from utils.paths import resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
ROOT_COLUMNS = ("R1", "R2", "R3", "R4")


def train(seed, steps, lr, weight, log):
    directory = SAVE / "ntu2p_personal_space_subjval_s{}_{}".format(seed, steps)
    checkpoint = directory / "ema/model{:09d}.pt".format(steps)
    if not checkpoint.exists():
        say("训练 个人空间损失 s{}".format(seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(steps), "--seed", str(seed),
             "--save_interval", str(steps), "--baseline_checkpoint", PROTOCOL["base"], "--init_checkpoint", str(br_checkpoint(seed)),
             "--lr", str(lr), "--personal_space_weight", str(weight)] + S2_5_RECIPE + FD2_ADDONS + CANDIDATES["BR"] + common_args(PROTOCOL), log)
    return checkpoint


def judge(candidate, control, root, root_control):
    guards, _ = decide(candidate, control, 1.003)
    guards = OrderedDict((key.replace("BR", "C0"), ok) for key, ok in guards.items())
    guards["滑行 ≤ C0 + 0.01"] = candidate["slide_frame_ratio"] <= control["slide_frame_ratio"] + 0.01
    guards["步数 ≥ C0 − 0.10"] = candidate["step_count"] >= control["step_count"] - 0.10
    guards["重叠窗口不增加"] = root["R4"] <= root_control["R4"]
    not_worse = OrderedDict((key, root[key] <= 1.05 * root_control[key]) for key in ("R1", "R2", "R3"))
    return guards, not_worse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight", type=float, default=100.0)
    opts = resolve_legacy_args(parser.parse_args())
    out = SUB / "personal_space_s{}".format(opts.seed)
    out.mkdir(parents=True, exist_ok=True)
    joint = SUB / "gaitjoint_s{}".format(opts.seed)
    checkpoint = train(opts.seed, opts.steps, opts.lr, opts.weight, out / "train.log")
    say("评价 个人空间损失 s{}".format(opts.seed))
    evaluate(out, "PSPG", checkpoint, out / "eval.log", gait_head=pgait_checkpoint(opts.seed))
    rows = OrderedDict([("BR:ode0", row(SUB / "footloss_s{}".format(opts.seed), "BR")), ("BR+PGait v4b", row(SUB / "phase_gait_v4b_s{}".format(opts.seed), "PG")),
                        ("C0 + PGait v4b（对照）", row(joint, "C0PG")), ("个人空间 + PGait v4b", row(out, "PSPG"))])
    roots = OrderedDict([("BR+PGait v4b", root_row(SUB / "phase_gait_v4b_s{}".format(opts.seed) / "PG_ode0_arrays.pt")),
                         ("C0 + PGait v4b（对照）", root_row(joint / "C0PG_ode0_arrays.pt")), ("个人空间 + PGait v4b", root_row(out / "PSPG_ode0_arrays.pt"))])
    guards, not_worse = judge(rows["个人空间 + PGait v4b"], rows["C0 + PGait v4b（对照）"], roots["个人空间 + PGait v4b"], roots["C0 + PGait v4b（对照）"])
    # #194 是否仍重叠须抽帧目视，不在脚本里自动判定。
    level = "待目视 #194（脚本侧护栏与走向指标{}）".format("全过" if all(guards.values()) and all(not_worse.values()) else "未全过 → 无效")
    summary = OrderedDict([("rows", rows), ("root", roots), ("guards", guards), ("root_not_worse", not_worse), ("level", level)])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = ["# 路线 C 个人空间损失（H-val seed{}，{} step，权重 {:g}）".format(opts.seed, opts.steps, opts.weight), "",
             "|行|" + "|".join(COLUMNS) + "|", "|---|" + "---:|" * len(COLUMNS)]
    lines += ["|{}|{}|".format(name, "|".join("{:.5f}".format(values[key]) for key in COLUMNS)) for name, values in rows.items()]
    lines += ["", "|行|" + "|".join(ROOT_COLUMNS) + "|", "|---|" + "---:|" * len(ROOT_COLUMNS)]
    lines += ["|{}|{}|".format(name, "|".join(str(values[key]) if key == "R4" else "{:.4f}".format(values[key]) for key in ROOT_COLUMNS)) for name, values in roots.items()]
    base = rows["BR:ode0"]["mpjpe"]
    lines += ["", "mpjpe 相对 BR:ode0：" + "，".join("{} {:+.2f}%".format(name, 100.0 * (values["mpjpe"] / base - 1.0)) for name, values in rows.items()), "", "判定：" + level]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in guards.items()]
    lines += ["- 走向 {} 不比 C0 差 5%：{}".format(key, "是" if ok else "否") for key, ok in not_worse.items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
