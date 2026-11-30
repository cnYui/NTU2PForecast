"""路线 A2：不增加总步数的联合训练（H-val 3 seed 并行），训练、评价与预登记判定。

预登记：docs/ai/context/20261116-145543-ntu2p-route-a2-joint-from-scratch-preregistration.md。
从随机初始化重训 BR（配置同原 BR，10000 step）；第 5001 步起加联合项，F、G 初值取同 seed 的 PGait v4b。
"""

import argparse
import json
import statistics
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from scripts.run_ntu2p_bandflow import CANDIDATES
from scripts.run_ntu2p_gait_joint import COLUMNS, EXTRA_GAIT, SUB, br_checkpoint, evaluate, pgait_checkpoint, row
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from utils.paths import resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
START_STEP = 5000
STEPS = 10000
PARTIAL_GAIN = 0.0015


def train(seed, log):
    directory = SAVE / "ntu2p_gaitjoint2_subjval_s{}_{}".format(seed, STEPS)
    checkpoint = directory / "ema/model{:09d}.pt".format(STEPS)
    if not checkpoint.exists():
        say("训练 A2 s{}".format(seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--gait_head_init", str(pgait_checkpoint(seed)),
             "--gait_start_step", str(START_STEP)] + S2_5_RECIPE + FD2_ADDONS + CANDIDATES["BR"] + common_args(PROTOCOL), log)
    return directory, checkpoint


def seed_job(seed):
    out = SUB / "gaitjoint2_s{}".format(seed)
    out.mkdir(parents=True, exist_ok=True)
    ref_br, ref_pg = SUB / "footloss_s{}".format(seed), SUB / "phase_gait_v4b_s{}".format(seed)
    ref_br.mkdir(parents=True, exist_ok=True)
    ref_pg.mkdir(parents=True, exist_ok=True)
    evaluate(ref_br, "BR", br_checkpoint(seed), ref_br / "BR.log")
    evaluate(ref_pg, "PG", br_checkpoint(seed), ref_pg / "PG.log", gait_head=pgait_checkpoint(seed))
    directory, checkpoint = train(seed, out / "train.log")
    say("评价 A2 s{}".format(seed))
    evaluate(out, "J2BR", checkpoint, out / "eval.log")
    evaluate(out, "J2PG", checkpoint, out / "eval.log", gait_head=directory / "ema/phase_gait.pt")
    return seed, OrderedDict([("BR:ode0", row(ref_br, "BR")), ("BR+PGait v4b", row(ref_pg, "PG")), ("J2 BR（不换腿）", row(out, "J2BR")),
                              ("J2 + 联合 PGait", row(out, "J2PG"))])


def mean_rows(per_seed):
    names = list(next(iter(per_seed.values())))
    # 护栏判定用到的键（骨长、摆动比值等）比汇总表的列多，均值须覆盖全部数值键。
    return OrderedDict(
        (name, OrderedDict((key, statistics.mean(per_seed[seed][name][key] for seed in per_seed)) for key in per_seed[next(iter(per_seed))][name]))
        for name in names)


def judge(per_seed, means):
    cand, ref, control = means["J2 + 联合 PGait"], means["BR:ode0"], means["BR+PGait v4b"]
    guards, _ = decide(cand, ref, 1.0)
    extras = OrderedDict((key, bool(test(cand))) for key, test in EXTRA_GAIT.items())
    wins = [per_seed[seed]["J2 + 联合 PGait"]["mpjpe"] <= per_seed[seed]["BR:ode0"]["mpjpe"] for seed in sorted(per_seed)]
    others_ok = all(ok for key, ok in guards.items() if not key.startswith("mpjpe")) and all(extras.values())
    if others_ok and guards["mpjpe ≤ 1.0×BR"] and sum(wins) >= 2:
        level = "达标（3 seed 均值 mpjpe 不高于 BR:ode0，且 ≥ 2 个 seed 单独不高于）"
    elif others_ok and cand["mpjpe"] <= control["mpjpe"] * (1.0 - PARTIAL_GAIN):
        level = "部分改善（比 BR + PGait v4b 低 ≥ 0.15 个百分点，仍高于 BR:ode0）"
    else:
        level = "无效"
    return OrderedDict([("guards", guards), ("extra_gait", extras), ("seed_wins_vs_BR", wins), ("level", level)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    opts = resolve_legacy_args(parser.parse_args())
    with ThreadPoolExecutor(max_workers=len(opts.seeds)) as pool:
        per_seed = OrderedDict(pool.map(seed_job, opts.seeds))
    means = mean_rows(per_seed)
    verdict = judge(per_seed, means)
    (SUB / "gaitjoint2_summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdict)]), ensure_ascii=False, indent=2))
    lines = ["# 路线 A2 联合训练（H-val，3 seed 均值）", "", "|行|" + "|".join(COLUMNS) + "|", "|---|" + "---:|" * len(COLUMNS)]
    lines += ["|{}|{}|".format(name, "|".join("{:.5f}".format(values[key]) for key in COLUMNS)) for name, values in means.items()]
    base = means["BR:ode0"]["mpjpe"]
    lines += ["", "mpjpe 相对 BR:ode0 均值：" + "，".join("{} {:+.2f}%".format(name, 100.0 * (values["mpjpe"] / base - 1.0)) for name, values in means.items()), ""]
    for seed in sorted(per_seed):
        rows = per_seed[seed]
        lines.append("- s{}：mpjpe ".format(seed) + " / ".join("{} {:.5f}".format(name, values["mpjpe"]) for name, values in rows.items()))
    lines += ["", "判定：" + verdict["level"], "- 逐 seed J2 不高于各自 BR:ode0：{}".format(verdict["seed_wins_vs_BR"])]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    lines += ["- 步态条件 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["extra_gait"].items()]
    (SUB / "gaitjoint2_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
