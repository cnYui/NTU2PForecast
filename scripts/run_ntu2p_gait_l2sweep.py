"""路线 B：步态模块 F 阶段腿部 L2 权重扫描（H-val seed 0），训练、评价与预登记判定。

预登记：docs/ai/context/20261116-142650-ntu2p-route-b-leg-l2-weight-sweep-preregistration.md。
其余参数与 v4b 相同，只改 --leg_l2_weight；判定与路线 A 共用 scripts/run_ntu2p_gait_joint.py 的 judge。
"""

import argparse
import json
from collections import OrderedDict

from scripts.run_ntu2p_gait_joint import COLUMNS, SUB, br_checkpoint, evaluate, judge, pgait_checkpoint, row
from scripts.run_ntu2p_jitflow import PYTHON, SAVE, run, say
from utils.paths import resolve_legacy_args

WEIGHTS = (10.0, 30.0)
V4B_ARGS = ["--ground_aware", "--penetration_weight", "10", "--obs_recon_weight", "1.0", "--f_steps", "12000", "--obs_pose_input",
            "--anchor_tau", "4", "--vel_lowpass_order", "8"]


def train(weight, seed, log):
    directory = SAVE / "ntu2p_phase_gait_v4b_l2w{:g}_subjval_s{}".format(weight, seed)
    if not (directory / "phase_gait.pt").exists():
        say("训练 腿部 L2 权重 {:g} s{}".format(weight, seed))
        run([PYTHON, "train/train_ntu2p_phase_gait.py", "--save_dir", str(directory), "--seed", str(seed), "--device", "cuda:0"]
            + V4B_ARGS + ["--leg_l2_weight", str(weight)], log)
    return directory / "phase_gait.pt"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    opts = resolve_legacy_args(parser.parse_args())
    out = SUB / "gait_l2sweep_s{}".format(opts.seed)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "driver.log"
    ref_br, ref_pg = SUB / "footloss_s{}".format(opts.seed), SUB / "phase_gait_v4b_s{}".format(opts.seed)
    for weight in WEIGHTS:
        head = train(weight, opts.seed, out / "train_w{:g}.log".format(weight))
        evaluate(out, "PGw{:g}".format(weight), br_checkpoint(opts.seed), log, gait_head=head)
    rows = OrderedDict([("BR:ode0", row(ref_br, "BR")), ("v4b（权重 3）", row(ref_pg, "PG"))])
    rows.update(("权重 {:g}".format(w), row(out, "PGw{:g}".format(w))) for w in WEIGHTS)
    verdicts = OrderedDict((name, judge(rows[name], rows["BR:ode0"], rows["v4b（权重 3）"])) for name in rows if name.startswith("权重"))
    (out / "summary.json").write_text(json.dumps(OrderedDict([("rows", rows), ("verdicts", verdicts)]), ensure_ascii=False, indent=2))
    lines = ["# 路线 B 腿部 L2 权重扫描（H-val seed{}）".format(opts.seed), "", "|行|" + "|".join(COLUMNS) + "|", "|---|" + "---:|" * len(COLUMNS)]
    lines += ["|{}|{}|".format(name, "|".join("{:.5f}".format(values[key]) for key in COLUMNS)) for name, values in rows.items()]
    base = rows["BR:ode0"]["mpjpe"]
    lines += ["", "mpjpe 相对 BR:ode0：" + "，".join("{} {:+.2f}%".format(name, 100.0 * (values["mpjpe"] / base - 1.0)) for name, values in rows.items()), ""]
    for name, verdict in verdicts.items():
        lines.append("- {}：{}".format(name, verdict["level"]))
        lines += ["  - 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
        lines += ["  - 步态条件 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["extra_gait"].items()]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
