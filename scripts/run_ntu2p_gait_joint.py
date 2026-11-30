"""路线 A：主体 BR 与步态模块 PGait 联合微调（H-val）。训练、评价与预登记判定。

预登记：docs/ai/context/20261116-142346-ntu2p-route-a-joint-gait-finetune-design-and-preregistration.md。
C0 = 只多训 3000 step 的 BR（接原 PGait v4b），用来扣除"多训"本身；J = 同样 3000 step 加联合项（F 同训，G 冻结）。
参照：BR:ode0 与 BR + PGait v4b（同 seed 已有评价，缺则补评）。评价一律 ode0、不加任何后处理。
"""

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import torch

from model.ntu2p_phase_gait import GEN_JOINTS
from scripts.run_ntu2p_bandflow import CANDIDATES, eval_readout
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_footloss_sample import seed_row
from scripts.run_ntu2p_jitflow import BASE, FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from utils.paths import resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
SUB = BASE / "ntu2p_jitflow" / "subjval"
# 预登记的额外步态条件（decide 里的 mpjpe 容许在这里取 1.0：目标是不高于 BR:ode0）。
EXTRA_GAIT = OrderedDict(
    [
        ("滑行 ≤ .06", lambda row: row["slide_frame_ratio"] <= 0.06),
        ("步数 ≥ 1.9", lambda row: row["step_count"] >= 1.9),
        ("左右交替 ≤ −.25", lambda row: row["lr_forward_vel_corr"] <= -0.25),
        ("穿地 ≤ .03", lambda row: row["foot_penetration_ratio"] <= 0.03),
    ]
)
PARTIAL_GAIN = 0.0015  # 比 C0 + PGait 低至少 0.15 个百分点才算"部分改善"
COLUMNS = ("mpjpe", "leg_err", "xyz_mse", "slide_frame_ratio", "step_count", "lr_forward_vel_corr", "foot_penetration_ratio", "jerk_body",
           "primary_excess_antic", "missed_contact_total")


def br_checkpoint(seed):
    return SAVE / "ntu2p_bandflow_subjval_BR_s{}_10000/ema/model000010000.pt".format(seed)


def pgait_checkpoint(seed):
    return SAVE / "ntu2p_phase_gait_v4b_subjval_s{}/phase_gait.pt".format(seed)


def train(arm, seed, steps, lr, log):
    directory = SAVE / "ntu2p_gaitjoint_subjval_{}_s{}_{}".format(arm, seed, steps)
    checkpoint = directory / "ema/model{:09d}.pt".format(steps)
    if not checkpoint.exists():
        say("训练 {} s{}".format(arm, seed))
        command = ([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(steps), "--seed", str(seed),
                    "--save_interval", str(steps), "--baseline_checkpoint", PROTOCOL["base"], "--init_checkpoint", str(br_checkpoint(seed)),
                    "--lr", str(lr)] + S2_5_RECIPE + FD2_ADDONS + CANDIDATES["BR"] + common_args(PROTOCOL))
        if arm == "J":
            command += ["--gait_head_init", str(pgait_checkpoint(seed))]
        run(command, log)
    return directory, checkpoint


def evaluate(out, name, checkpoint, log, gait_head=None):
    extra = ["--gait_head", str(gait_head)] if gait_head else []
    eval_readout(checkpoint, out / "{}_ode0.json".format(name), PROTOCOL, log, "sample", 0.0, export=out / "{}_ode0_arrays.pt".format(name), extra=extra)


def leg_error(directory, name):
    arrays = torch.load(str(directory / "{}_ode0_arrays.pt".format(name)))
    legs = list(GEN_JOINTS)
    return float((arrays["methods"]["model"].double()[..., legs, :] - arrays["target_xyz"].double()[..., legs, :]).norm(dim=-1).mean())


def row(directory, name):
    values = seed_row(directory, name, "ode0")
    values["leg_err"] = leg_error(directory, name)
    return values


def judge(candidate, reference, control):
    guards, _ = decide(candidate, reference, 1.0)
    extras = OrderedDict((key, bool(test(candidate))) for key, test in EXTRA_GAIT.items())
    precision = "mpjpe ≤ 1.0×BR"
    others_ok = all(ok for key, ok in guards.items() if key != precision) and all(extras.values())
    if others_ok and guards[precision]:
        level = "达标（mpjpe 不高于 BR:ode0）"
    elif others_ok and candidate["mpjpe"] <= control["mpjpe"] * (1.0 - PARTIAL_GAIN):
        level = "部分改善（比 C0 + PGait 低 ≥ 0.15 个百分点，仍高于 BR:ode0）"
    else:
        level = "无效"
    return OrderedDict([("guards", guards), ("extra_gait", extras), ("level", level)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-4)
    opts = resolve_legacy_args(parser.parse_args())
    out = SUB / "gaitjoint_s{}".format(opts.seed)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "driver.log"
    # 参照：BR:ode0（footloss_s<seed>/）、BR + PGait v4b（phase_gait_v4b_s<seed>/），缺则用同一命令补评。
    ref_br, ref_pg = SUB / "footloss_s{}".format(opts.seed), SUB / "phase_gait_v4b_s{}".format(opts.seed)
    ref_br.mkdir(parents=True, exist_ok=True)
    ref_pg.mkdir(parents=True, exist_ok=True)
    evaluate(ref_br, "BR", br_checkpoint(opts.seed), ref_br / "BR.log")
    evaluate(ref_pg, "PG", br_checkpoint(opts.seed), ref_pg / "PG.log", gait_head=pgait_checkpoint(opts.seed))
    for arm in ("C0", "J"):
        directory, checkpoint = train(arm, opts.seed, opts.steps, opts.lr, out / "{}_train.log".format(arm))
        say("评价 {} s{}".format(arm, opts.seed))
        evaluate(out, arm + "BR", checkpoint, out / "{}_eval.log".format(arm))
        head = pgait_checkpoint(opts.seed) if arm == "C0" else directory / "ema/phase_gait.pt"
        evaluate(out, arm + "PG", checkpoint, out / "{}_eval.log".format(arm), gait_head=head)
    rows = OrderedDict([("BR:ode0", row(ref_br, "BR")), ("BR+PGait v4b", row(ref_pg, "PG")), ("C0 BR", row(out, "C0BR")), ("C0 + PGait v4b", row(out, "C0PG")),
                        ("J BR（不换腿）", row(out, "JBR")), ("J + 联合 PGait", row(out, "JPG"))])
    verdict = judge(rows["J + 联合 PGait"], rows["BR:ode0"], rows["C0 + PGait v4b"])
    summary = OrderedDict([("seed", opts.seed), ("steps", opts.steps), ("lr", opts.lr), ("rows", rows), ("verdict", verdict)])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = ["# 路线 A 联合微调（H-val seed{}，{} step，lr {}）".format(opts.seed, opts.steps, opts.lr), "",
             "|行|" + "|".join(COLUMNS) + "|", "|---|" + "---:|" * len(COLUMNS)]
    lines += ["|{}|{}|".format(name, "|".join("{:.5f}".format(values[key]) for key in COLUMNS)) for name, values in rows.items()]
    base = rows["BR:ode0"]["mpjpe"]
    lines += ["", "mpjpe 相对 BR:ode0：" + "，".join("{} {:+.2f}%".format(name, 100.0 * (values["mpjpe"] / base - 1.0)) for name, values in rows.items()),
              "", "判定：" + verdict["level"]]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    lines += ["- 步态条件 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["extra_gait"].items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
