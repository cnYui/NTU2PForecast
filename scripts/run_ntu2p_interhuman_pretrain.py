"""外部双人数据预训练 × 主干容量（H-val 3 seed）：预训练、微调、评价、预登记判定与审查视频。

预登记：docs/ai/context/20261129-155119-ntu2p-interhuman-pretrain-scale-design-and-preregistration.md。
C 复用 11-29 的对照（turnstart_s{seed}/CBR|CPG）；P / L / PL 新训。任务按依赖与显存预算并行：
单卡 10GB 与其它会话共用，按实测峰值（预训练小/大约 2.6/5.0 GB，NTU 训练小/大约 2.2/3.2 GB）排队。
"""

import argparse
import json
import subprocess
import threading
from collections import OrderedDict

import torch

from scripts.run_ntu2p_bandflow import CANDIDATES
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_gait_joint import COLUMNS, EXTRA_GAIT, SUB, evaluate, pgait_checkpoint
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from scripts.run_ntu2p_label_clean import CASES, row
from scripts.run_ntu2p_turn_start import fmt, mean_rows
from utils.paths import CACHE_INTERHUMAN, resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
PRE_CACHE = CACHE_INTERHUMAN
STEPS, PRE_STEPS, PRE_BATCH = 10000, 20000, 16
SIZES = OrderedDict([("base", {"local_k": 11}), ("large", {"local_k": 11, "stg_width": 384, "stg_heads": 8, "stg_blocks": 8})])
ARMS = OrderedDict([("P", ("base", True)), ("L", ("large", False)), ("PL", ("large", True))])
MEMORY = {"pre_base": 2.6, "pre_large": 5.0, "base": 2.2, "large": 3.2}
BUDGET = 9.2
GAIN, MPJPE_TOL = 0.992, 1.003
OUT = SUB / "ihpre"


def flow_args(size):
    args = list(CANDIDATES["BR"])
    args[args.index("--flow_kwargs") + 1] = json.dumps(SIZES[size])
    return args


def recipe(batch):
    args = list(S2_5_RECIPE)
    args[args.index("--batch_size") + 1] = str(batch)
    return args


def pre_checkpoint(size):
    return SAVE / "ntu2p_ihpre_{}_s0_{}".format(size, PRE_STEPS) / "ema/model{:09d}.pt".format(PRE_STEPS)


def pretrain(size):
    checkpoint = pre_checkpoint(size)
    if not checkpoint.exists():
        say("预训练 {}".format(size))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(checkpoint.parent.parent), "--num_steps", str(PRE_STEPS), "--seed", "0",
             "--save_interval", str(PRE_STEPS // 4), "--baseline_checkpoint", PROTOCOL["base"], "--num_actions", "27",
             "--pretrain_cache_dir", PRE_CACHE] + recipe(PRE_BATCH) + FD2_ADDONS + flow_args(size) + common_args(PROTOCOL),
            OUT / "pre_{}.log".format(size))


def finetune(arm, seed):
    size, pretrained = ARMS[arm]
    directory = SAVE / "ntu2p_ihpre_subjval_{}_s{}_{}".format(arm, seed, STEPS)
    checkpoint = directory / "ema/model{:09d}.pt".format(STEPS)
    out = OUT / "s{}".format(seed)
    out.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        say("训练 {} s{}".format(arm, seed))
        init = ["--init_checkpoint", str(pre_checkpoint(size))] if pretrained else []
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--num_actions", "27"] + init
            + recipe(8) + FD2_ADDONS + flow_args(size) + common_args(PROTOCOL), out / "{}_train.log".format(arm))
    say("评价 {} s{}".format(arm, seed))
    log = out / "{}_eval.log".format(arm)
    if not (out / "{}BR_ode0_arrays.pt".format(arm)).exists():
        evaluate(out, arm + "BR", checkpoint, log)
    if not (out / "{}PG_ode0_arrays.pt".format(arm)).exists():
        evaluate(out, arm + "PG", checkpoint, log, gait_head=pgait_checkpoint(seed))


def schedule(seeds):
    """依赖 + 显存预算的简单调度：按列表顺序启动第一个依赖已满足且放得下的任务。"""
    tasks = [("pre_large", "pre_large", (), lambda: pretrain("large")), ("pre_base", "pre_base", (), lambda: pretrain("base"))]
    for arm, (size, pretrained) in ARMS.items():
        for seed in seeds:
            needs = ("pre_" + size,) if pretrained else ()
            tasks.append(("{}_s{}".format(arm, seed), size, needs, (lambda a=arm, s=seed: finetune(a, s))))
    lock = threading.Condition()
    state = {"used": 0.0, "done": set(), "errors": []}
    pending = list(tasks)

    def worker(name, memory, body):
        try:
            body()
        except Exception as error:  # noqa: BLE001 —— 记录后让调度结束，主线程统一报错
            state["errors"].append((name, repr(error)))
        with lock:
            state["used"] -= memory
            state["done"].add(name)
            lock.notify_all()

    threads = []
    with lock:
        while pending:
            if state["errors"]:
                break
            started = False
            for task in list(pending):
                name, kind, needs, body = task
                memory = MEMORY[kind]
                if all(need in state["done"] for need in needs) and state["used"] + memory <= BUDGET:
                    pending.remove(task)
                    state["used"] += memory
                    thread = threading.Thread(target=worker, args=(name, memory, body))
                    thread.start()
                    threads.append(thread)
                    started = True
                    break
            if not started:
                lock.wait()
    for thread in threads:
        thread.join()
    if state["errors"]:
        raise RuntimeError("任务失败：{}".format(state["errors"]))


def judge(per_seed, means, arm):
    seeds = sorted(per_seed)
    cand, ref, gait = means[arm], means["C"], means[arm + " + PGait"]
    guards, _ = decide(cand, ref, MPJPE_TOL)
    guards = OrderedDict(("G1 " + key.replace("BR", "C"), ok) for key, ok in guards.items())
    for key, test in EXTRA_GAIT.items():
        guards["G4 " + key] = bool(test(gait))
    ratios = OrderedDict((key, cand[key] / ref[key]) for key in ("mpjpe", "mpjpe_clean"))
    wins = OrderedDict((key, [per_seed[seed][arm][key] < per_seed[seed]["C"][key] for seed in seeds]) for key in ratios)
    passed = all(guards.values())
    if passed and ratios["mpjpe"] <= GAIN and all(wins["mpjpe"]):
        level = "有效"
    elif passed and ratios["mpjpe_clean"] <= GAIN and all(wins["mpjpe_clean"]):
        level = "只在无伪迹窗有效"
    else:
        level = "无效"
    return OrderedDict([("ratios", ratios), ("seed_wins", wins), ("guards", guards), ("level", level)])


def render(seed):
    """C / P / L / PL（均接 PGait）视频，固定案例。"""
    out = OUT / "s{}".format(seed)
    base = torch.load(str(SUB / "turnstart_s{}/CPG_ode0_arrays.pt".format(seed)))
    methods = OrderedDict([("C", base["methods"]["model"])])
    for arm in ARMS:
        arrays = torch.load(str(out / "{}PG_ode0_arrays.pt".format(arm)))
        assert torch.equal(arrays["target_xyz"], base["target_xyz"])
        methods[arm] = arrays["methods"]["model"]
    base["methods"] = methods
    merged, cases = out / "videos_arrays.pt", out / "videos_cases.json"
    torch.save(base, str(merged))
    cases.write_text(json.dumps([OrderedDict([("index", index), ("group", group)]) for index, group in CASES], ensure_ascii=False))
    subprocess.check_call([PYTHON, "scripts/render_ntu2p_compare_video.py", "--arrays", str(merged), "--cases", str(cases),
                           "--methods", "C,P,L,PL", "--labels", "Control,P pretrain,L large,PL large+pretrain", "--dpi", "100",
                           "--output_dir", str(out / "videos")])
    merged.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    opts = resolve_legacy_args(parser.parse_args())
    OUT.mkdir(parents=True, exist_ok=True)
    schedule(opts.seeds)

    per_seed = OrderedDict()
    for seed in opts.seeds:
        out, reference = OUT / "s{}".format(seed), SUB / "turnstart_s{}".format(seed)
        rows = OrderedDict([("C", row(reference, "CBR"))])
        rows.update((arm, row(out, arm + "BR")) for arm in ARMS)
        rows["C + PGait"] = row(reference, "CPG")
        rows.update((arm + " + PGait", row(out, arm + "PG")) for arm in ARMS)
        per_seed[seed] = rows
    names = list(per_seed[opts.seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in opts.seeds])) for name in names)
    verdicts = OrderedDict((arm, judge(per_seed, means, arm)) for arm in ARMS)
    effective = [arm for arm in ARMS if verdicts[arm]["level"] == "有效"]
    chosen = min(effective, key=lambda arm: means[arm]["mpjpe"]) if effective else None
    (OUT / "summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdicts),
                                                              ("chosen", chosen)]), ensure_ascii=False, indent=2))
    groups = (
        ("整体与步态", list(COLUMNS[:1]) + ["xyz_mae"] + list(COLUMNS[2:])),
        ("子集（次指标与只报告）", ["mpjpe_clean", "mpjpe_artifact", "mpjpe_hug", "mpjpe_walk apart", "mpjpe_walk towards", "mpjpe_follow",
                          "mpjpe_push", "mpjpe_support", "mpjpe_其余"]),
        ("走向（计数为每 seed 平均人数）", ["end_static", "end_turn_clean", "wrong_all", "R4", "follow_A_angle_median", "follow_B_angle_median"]),
    )
    lines = ["# InterHuman 预训练 × 主干容量（H-val，{} seed 均值）".format(len(opts.seeds))]
    for title, cols in groups:
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in opts.seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} {:.5f} / 无伪迹 {:.5f}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["mpjpe_clean"]) for name in ("C",) + tuple(ARMS)))
    for arm, verdict in verdicts.items():
        lines += ["", "## {} 判定：{}".format(arm, verdict["level"]), "",
                  "- P1 {} / C = {:.4f}，P2 无伪迹窗 = {:.4f}（线 ≤ {}）".format(arm, verdict["ratios"]["mpjpe"], verdict["ratios"]["mpjpe_clean"], GAIN),
                  "- 逐 seed 优于 C：P1 {}，P2 {}".format(verdict["seed_wins"]["mpjpe"], verdict["seed_wins"]["mpjpe_clean"])]
        lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    lines += ["", "归因（只报告）：PL/L = {:.4f}，L/C = {:.4f}，P/C = {:.4f}".format(
        means["PL"]["mpjpe"] / means["L"]["mpjpe"], means["L"]["mpjpe"] / means["C"]["mpjpe"], means["P"]["mpjpe"] / means["C"]["mpjpe"]),
        "", "选中：{}".format(chosen or "无")]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    render(opts.seeds[0])


if __name__ == "__main__":
    main()
