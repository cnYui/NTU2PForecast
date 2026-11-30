"""骨盆意图模块 H-val 筛选：训练 K=1/K=6，挂在同 seed 的 BR:ode0 + PGait v4b 上评价候选与参照读出，按预登记判定。

预登记：docs/ai/context/20261113-112125-ntu2p-root-intent-design-and-preregistration.md。
对照为当前主线（subjval/phase_gait_v4b_s<seed>/ 已有），骨盆指标口径同 scripts/diag_ntu2p_root_direction.py。
"""

import argparse
import json
import subprocess
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from scripts.diag_ntu2p_root_direction import analyze, load
from scripts.run_ntu2p_bandflow import eval_readout
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_footloss_sample import seed_row
from scripts.run_ntu2p_jitflow import BASE, PROTOCOLS, PYTHON, SAVE, run, say
from utils.paths import resolve_legacy_args

# 名称 -> (模态数, 组装, 读出)
CANDIDATES = OrderedDict([("RI1-T", (1, "T", "argmax")), ("RI1-TR", (1, "TR", "argmax")),
                          ("RI6-T", (6, "T", "argmax")), ("RI6-TR", (6, "TR", "argmax"))])
REFERENCES = OrderedDict([("RI6-TR-mean", (6, "TR", "mean")), ("RI6-TR-oracle", (6, "TR", "oracle"))])
MPJPE_TOL = 1.005
ROOT_KEYS = OrderedDict([("R1", "end_err_moving_mean_m"), ("R2", "speed_ratio_lt05_frac"), ("R3", "ang_err_gt45_frac")])
EXTRA_ROOT = ("ang_err_median", "speed_ratio_median")


def intent_checkpoint(modes, seed):
    return SAVE / "ntu2p_root_intent_K{}_subjval_s{}".format(modes, seed) / "root_intent.pt"


def train(modes, seed, log):
    checkpoint = intent_checkpoint(modes, seed)
    if not checkpoint.exists():
        protocol = PROTOCOLS["subjval"]
        say("训练意图模块 K{} s{}".format(modes, seed))
        run([PYTHON, "train/train_ntu2p_root_intent.py", "--save_dir", str(checkpoint.parent), "--seed", str(seed), "--modes", str(modes),
             "--device", "cuda:0", "--cache_dir", protocol["cache"], "--manifest_path", protocol["manifest"]], log)
    return checkpoint


def evaluate(name, spec, seed, out):
    modes, compose, readout = spec
    br = SAVE / "ntu2p_bandflow_subjval_BR_s{}_10000/ema/model000010000.pt".format(seed)
    gait = SAVE / "ntu2p_phase_gait_v4b_subjval_s{}/phase_gait.pt".format(seed)
    say("评价 {} s{}".format(name, seed))
    eval_readout(br, out / "{}_ode0.json".format(name), PROTOCOLS["subjval"], out / "{}.log".format(name), "sample", 0.0,
                 export=out / "{}_ode0_arrays.pt".format(name),
                 extra=["--gait_head", str(gait), "--root_intent", str(intent_checkpoint(modes, seed)),
                        "--root_intent_compose", compose, "--root_intent_readout", readout])
    return name


def root_row(arrays_path):
    summary, _, _ = analyze(*load(arrays_path))
    row = OrderedDict((key, summary[src]) for key, src in ROOT_KEYS.items())
    row["R4"] = int(round(summary["overlap_window_frac"] * summary["windows"]))
    for key in EXTRA_ROOT:
        row[key] = summary[key]
    return row


def judge(cand, ref, root, root_ref):
    guards, _ = decide(cand, ref, MPJPE_TOL)
    guards = OrderedDict((key.replace("BR", "主线"), ok) for key, ok in guards.items())
    guards["滑行 ≤ 主线+0.01"] = cand["slide_frame_ratio"] <= ref["slide_frame_ratio"] + 0.01
    guards["步数 ≥ 主线−0.10"] = cand["step_count"] >= ref["step_count"] - 0.10
    guards["重叠窗口不增加"] = root["R4"] <= root_ref["R4"]
    improve = OrderedDict([("R1 ≤ 0.95×", root["R1"] <= 0.95 * root_ref["R1"]), ("R2 ≤ 0.75×", root["R2"] <= 0.75 * root_ref["R2"]),
                           ("R3 ≤ 0.75×", root["R3"] <= 0.75 * root_ref["R3"])])
    level = "有效" if all(guards.values()) and sum(improve.values()) >= 2 else "无效"
    return guards, improve, level


def fmt(value):
    return "{:.4f}".format(value) if isinstance(value, float) else str(value)


def summarize(seed, out, names):
    ref_dir = BASE / "ntu2p_jitflow" / "subjval" / "phase_gait_v4b_s{}".format(seed)
    ref = seed_row(ref_dir, "PG", "ode0")
    root_ref = root_row(ref_dir / "PG_ode0_arrays.pt")
    rows = OrderedDict()
    for name in names:
        cand = seed_row(out, name, "ode0")
        root = root_row(out / "{}_ode0_arrays.pt".format(name))
        guards, improve, level = judge(cand, ref, root, root_ref)
        rows[name] = OrderedDict([("full", cand), ("root", root), ("guards", guards), ("improve", improve),
                                  ("level", level if name in CANDIDATES else "参照（不参与判定）")])
    passed = [n for n in CANDIDATES if n in rows and rows[n]["level"] == "有效"]
    chosen = min(passed, key=lambda n: rows[n]["full"]["mpjpe"]) if passed else None
    summary = OrderedDict([("seed", seed), ("reference", OrderedDict([("full", ref), ("root", root_ref)])), ("rows", rows), ("chosen", chosen)])
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    cols = ["mpjpe", "xyz_mse", "slide_frame_ratio", "step_count", "jerk_body", "foot_penetration_ratio", "primary_excess_antic",
            "missed_contact_total"]
    rcols = ["R1", "R2", "R3", "R4"] + list(EXTRA_ROOT)
    lines = ["# 骨盆意图模块 H-val seed {}".format(seed), "", "|行|Δmpjpe|" + "|".join(cols + rcols) + "|判定|",
             "|---|" + "---:|" * (len(cols) + len(rcols) + 1) + "---|"]
    lines.append("|主线 PGait|—|" + "|".join(fmt(ref[c]) for c in cols) + "|" + "|".join(fmt(root_ref[c]) for c in rcols) + "|对照|")
    for name, row in rows.items():
        delta = "{:+.2f}%".format(100 * (row["full"]["mpjpe"] / ref["mpjpe"] - 1))
        lines.append("|{}|{}|".format(name, delta) + "|".join(fmt(row["full"][c]) for c in cols) + "|"
                     + "|".join(fmt(row["root"][c]) for c in rcols) + "|{}|".format(row["level"]))
    lines += ["", "选中：{}".format(chosen or "无（负结果）"), ""]
    for name, row in rows.items():
        if name in CANDIDATES:
            bad = [k for k, ok in row["guards"].items() if not ok]
            good = [k for k, ok in row["improve"].items() if ok]
            lines.append("- {}：未过护栏 {}；走向改善 {}".format(name, "、".join(bad) or "无", "、".join(good) or "无"))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--names", nargs="+", default=list(CANDIDATES) + list(REFERENCES))
    opts = resolve_legacy_args(parser.parse_args())
    out = BASE / "ntu2p_jitflow" / "subjval" / "root_intent_s{}".format(opts.seed)
    out.mkdir(parents=True, exist_ok=True)
    specs = OrderedDict((n, CANDIDATES.get(n) or REFERENCES[n]) for n in opts.names)
    modes = sorted(set(spec[0] for spec in specs.values()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in [pool.submit(train, k, opts.seed, out / "train_K{}.log".format(k)) for k in modes]:
            future.result()
        for future in [pool.submit(evaluate, n, spec, opts.seed, out) for n, spec in specs.items()]:
            future.result()
    summarize(opts.seed, out, list(specs))


if __name__ == "__main__":
    main()
