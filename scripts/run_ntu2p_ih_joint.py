"""InterHuman + NTU 混合联合训练大主干 JL（H-val 3 seed）：训练、评价、预登记判定、按动作漏接触与审查视频。

预登记：docs/ai/context/20261130-103055-ntu2p-interhuman-ntu-joint-training-design-and-preregistration.md。
C 复用 11-29 对照（turnstart CBR/CPG），PL 复用 11-29 结果（只报告）。显卡与其它会话共用：
按"空闲显存 ≥ 单任务峰值 + 余量"排队，最多 --max_parallel 个。
"""

import argparse
import collections
import json
import os
import subprocess
from pathlib import Path
import threading
import time
from collections import OrderedDict

import torch

from scripts.run_ntu2p_gait_joint import COLUMNS, SUB, evaluate, pgait_checkpoint
from scripts.run_ntu2p_interhuman_pretrain import GAIN, OUT as IHPRE_OUT, flow_args, judge, recipe
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, common_args, run, say
from scripts.run_ntu2p_label_clean import CASES, row
from scripts.run_ntu2p_short_seq import free_gb
from scripts.run_ntu2p_turn_start import fmt, mean_rows
from utils.ntu2p_interaction_timing import receiver_events
from utils.paths import CACHE_INTERHUMAN, experiment_dir, run_dir

PROTOCOL = PROTOCOLS["subjval"]
STEPS, JOINT_BATCH, JOINT_WEIGHT = 10000, 16, 1.0
ARM, CONFIG, GROUP = "JL", "ihjoint-JL", "subjval_ihjoint"
OUT = experiment_dir("ihjoint")
# 11-29 漏接触审查的三例（出拳 #0、#58，搀扶 #150），与固定 6 例一起渲染。
CONTACT_CASES = [(0, "出拳（漏接触）"), (58, "出拳（漏接触）"), (150, "搀扶（漏接触）")]
CONTACT_THRESHOLDS = (0.20, 0.25, 0.30)
ACTION_NAMES = {0: "出拳", 1: "踢", 2: "推人", 3: "拍背", 4: "指人", 11: "用物体打", 24: "搀扶"}


def real(path):
    """旧路径对象 -> 实际 Path：torch 1.7 的 load/save 只认 str/Path。"""
    return Path(os.fspath(path))


def ref_dir(seed, arm):
    """11-29 参照的评价目录：旧路径按文件解析（目录本身不能整体解析），取 BR 评价文件所在目录。"""
    legacy = SUB / "turnstart_s{}/CBR_ode0.json".format(seed) if arm == "C" else IHPRE_OUT / "s{}/PLBR_ode0.json".format(seed)
    directory = real(legacy).parent
    assert (directory / "{}PG_ode0.json".format(arm)).exists(), directory
    return directory


def paths(seed):
    root = run_dir(CONFIG, "subjval", seed)
    return root, root / "train", root / "eval" / GROUP, root / "logs" / GROUP


def write_readme(seed):
    root, _, _, _ = paths(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("\n".join([
        "# {}".format(root.name), "",
        "| 项 | 值 |", "|---|---|", "| 实验-配置 | {} |".format(CONFIG), "| 划分 | subjval |", "| 种子 | {} |".format(seed),
        "| 预登记 | `docs/ai/context/20261130-103055-ntu2p-interhuman-ntu-joint-training-design-and-preregistration.md` |",
        "| 驱动 | `scripts/run_ntu2p_ih_joint.py` |", "",
        "大主干（BR 配方，宽 384 / 8 头 / 8 块）从头训练 {} 步：每步 NTU 批 8（带动作标签）+ InterHuman 批 {}（无标签类），"
        "两批完整损失相加（权重 {}）。".format(STEPS, JOINT_BATCH, JOINT_WEIGHT), "",
        "- `train/`：`args.json`、`train_log.jsonl`、`ema/model{:09d}.pt`".format(STEPS),
        "- `eval/{}/`：`JLBR_ode0`（主体）与 `JLPG_ode0`（接同 seed PGait v4b）".format(GROUP),
        "- `logs/{}/`：训练与评价输出".format(GROUP), "",
        "汇总与判定：`{}/summary.md`".format(OUT), ""]))


def train_and_eval(seed):
    _, train_dir, out, logs = paths(seed)
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    write_readme(seed)
    checkpoint = train_dir / "ema/model{:09d}.pt".format(STEPS)
    if not checkpoint.exists():
        say("训练 {} s{}".format(ARM, seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(train_dir), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--num_actions", "27",
             "--joint_cache_dir", CACHE_INTERHUMAN, "--joint_batch_size", str(JOINT_BATCH), "--joint_loss_weight", str(JOINT_WEIGHT)]
            + recipe(8) + FD2_ADDONS + flow_args("large") + common_args(PROTOCOL), logs / "{}_train.log".format(ARM))
    say("评价 {} s{}".format(ARM, seed))
    log = logs / "{}_eval.log".format(ARM)
    if not (out / "{}BR_ode0_arrays.pt".format(ARM)).exists():
        evaluate(out, ARM + "BR", checkpoint, log)
    if not (out / "{}PG_ode0_arrays.pt".format(ARM)).exists():
        evaluate(out, ARM + "PG", checkpoint, log, gait_head=pgait_checkpoint(seed))


def schedule(seeds, max_parallel, need_gb):
    pending = [seed for seed in seeds if not (paths(seed)[2] / "{}PG_ode0_arrays.pt".format(ARM)).exists()]
    threads, errors = [], []

    def worker(seed):
        try:
            train_and_eval(seed)
        except Exception as error:  # noqa: BLE001 —— 记录后统一报错
            errors.append((seed, repr(error)))

    while pending and not errors:
        busy = sum(thread.is_alive() for thread in threads)
        if busy < max_parallel and free_gb() >= need_gb:
            thread = threading.Thread(target=worker, args=(pending.pop(0),))
            thread.start()
            threads.append(thread)
            time.sleep(240)  # 等显存实际占上，再判断下一个
            continue
        time.sleep(60)
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError("任务失败：{}".format(errors))


def missed_by_action(seeds):
    """GT 有新接触而预测没有的受动者事件数，按动作与方法累计（三阈值、三 seed 求和），口径同 11-29 审查。"""
    total = collections.Counter()
    for seed in seeds:
        base = torch.load(str(real(SUB / "turnstart_s{}/CBR_ode0_arrays.pt".format(seed))))
        obs, target, actions = base["obs_xyz"], base["target_xyz"], base["actions"].reshape(-1)
        preds = OrderedDict([("C", base["methods"]["model"]),
                             ("PL", torch.load(str(real(IHPRE_OUT / "s{}/PLBR_ode0_arrays.pt".format(seed))))["methods"]["model"]),
                             (ARM, torch.load(str(paths(seed)[2] / "{}BR_ode0_arrays.pt".format(ARM)))["methods"]["model"])])
        for threshold in CONTACT_THRESHOLDS:
            gt = receiver_events(obs, target, threshold)["event"]
            for name, pred in preds.items():
                miss = gt & ~receiver_events(obs, pred, threshold)["event"]
                for window in miss.any(1).nonzero().flatten().tolist():
                    total[(name, int(actions[window]))] += int(miss[window].sum())
    acts = sorted({act for _, act in total})
    return OrderedDict((ACTION_NAMES.get(act, "A{:03d}".format(act + 1)), OrderedDict((name, total[(name, act)] / len(seeds))
                                                                                    for name in ("C", "PL", ARM))) for act in acts)


def render(seed):
    out = paths(seed)[2]
    base = torch.load(str(real(SUB / "turnstart_s{}/CPG_ode0_arrays.pt".format(seed))))
    pl = torch.load(str(real(IHPRE_OUT / "s{}/PLPG_ode0_arrays.pt".format(seed))))
    arrays = torch.load(str(out / "{}PG_ode0_arrays.pt".format(ARM)))
    assert torch.equal(arrays["target_xyz"], base["target_xyz"]) and torch.equal(pl["target_xyz"], base["target_xyz"])
    base["methods"] = OrderedDict([("C", base["methods"]["model"]), ("PL", pl["methods"]["model"]), (ARM, arrays["methods"]["model"])])
    merged, cases = out / "videos_arrays.pt", out / "videos_cases.json"
    torch.save(base, str(merged))
    cases.write_text(json.dumps([OrderedDict([("index", index), ("group", group)]) for index, group in CASES + CONTACT_CASES],
                                ensure_ascii=False))
    subprocess.check_call([PYTHON, "scripts/render_ntu2p_compare_video.py", "--arrays", str(merged), "--cases", str(cases),
                           "--methods", "C,PL," + ARM, "--labels", "Control,PL pretrain+finetune,JL joint", "--dpi", "100",
                           "--output_dir", str(OUT / "videos_s{}".format(seed))])
    merged.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max_parallel", type=int, default=1)
    parser.add_argument("--need_free_gb", type=float, default=6.0, help="启动一个任务所需的实测空闲显存（冒烟峰值 + 余量）")
    opts = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    schedule(opts.seeds, opts.max_parallel, opts.need_free_gb)

    per_seed = OrderedDict()
    for seed in opts.seeds:
        out, reference, pl = paths(seed)[2], ref_dir(seed, "C"), ref_dir(seed, "PL")
        per_seed[seed] = OrderedDict([("C", row(reference, "CBR")), ("PL", row(pl, "PLBR")), (ARM, row(out, ARM + "BR")),
                                      ("C + PGait", row(reference, "CPG")), ("PL + PGait", row(pl, "PLPG")),
                                      (ARM + " + PGait", row(out, ARM + "PG"))])
    names = list(per_seed[opts.seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in opts.seeds])) for name in names)
    verdict = judge(per_seed, means, ARM)
    by_action = missed_by_action(opts.seeds)
    (OUT / "summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdict),
                                                              ("missed_by_action", by_action)]), ensure_ascii=False, indent=2))
    groups = (
        ("整体与步态", list(COLUMNS[:1]) + ["xyz_mae"] + list(COLUMNS[2:])),
        ("子集（次指标与只报告）", ["mpjpe_clean", "mpjpe_artifact", "mpjpe_hug", "mpjpe_walk apart", "mpjpe_walk towards", "mpjpe_follow",
                          "mpjpe_push", "mpjpe_support", "mpjpe_其余"]),
    )
    lines = ["# InterHuman + NTU 混合联合训练 JL（H-val，{} seed 均值）".format(len(opts.seeds))]
    for title, cols in groups:
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in opts.seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} {:.5f} / 无伪迹 {:.5f}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["mpjpe_clean"]) for name in ("C", "PL", ARM)))
    lines += ["", "## 按动作的漏接触（只报告；三阈值求和、每 seed 平均）", "", "|动作|C|PL|JL|", "|---|---:|---:|---:|"]
    lines += ["|{}|{:.1f}|{:.1f}|{:.1f}|".format(act, *counts.values()) for act, counts in by_action.items() if sum(counts.values()) > 0]
    lines += ["", "## {} 判定：{}".format(ARM, verdict["level"]), "",
              "- P1 {} / C = {:.4f}，P2 无伪迹窗 = {:.4f}（线 ≤ {}）".format(ARM, verdict["ratios"]["mpjpe"], verdict["ratios"]["mpjpe_clean"], GAIN),
              "- 逐 seed 优于 C：P1 {}，P2 {}".format(verdict["seed_wins"]["mpjpe"], verdict["seed_wins"]["mpjpe_clean"])]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    lines += ["", "只报告：JL/PL mpjpe = {:.4f}，漏接触 C / PL / JL = {:.1f} / {:.1f} / {:.1f}".format(
        means[ARM]["mpjpe"] / means["PL"]["mpjpe"], means["C"]["missed_contact_total"], means["PL"]["missed_contact_total"],
        means[ARM]["missed_contact_total"])]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    render(opts.seeds[0])


if __name__ == "__main__":
    main()
