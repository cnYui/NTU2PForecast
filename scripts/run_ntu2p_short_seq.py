"""未用的 NTU 短序列（变长未来遮罩辅助项，H-val 3 seed）：训练、评价、预登记判定与审查视频。

预登记：docs/ai/context/20261129-175500-ntu2p-short-sequence-masked-horizon-design-and-preregistration.md。
C 复用 11-29 对照（turnstart_s{seed}/CBR|CPG）。与 InterHuman 驱动共卡：只在其 P 组评价全部结束后启动
（此后对方最多 2 个大主干），且实测空闲显存 ≥ 3.0 GB；对方驱动存活时只跑 1 个，退出后最多 3 个。
"""

import argparse
import json
import os
import subprocess
import threading
import time
from collections import OrderedDict

import torch

from scripts.run_ntu2p_gait_joint import COLUMNS, SUB, evaluate, pgait_checkpoint
from scripts.run_ntu2p_interhuman_pretrain import GAIN, OUT as IHPRE_OUT, flow_args, judge, recipe
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, SAVE, common_args, run, say
from scripts.run_ntu2p_label_clean import CASES, row
from scripts.run_ntu2p_turn_start import fmt, mean_rows
from utils.paths import CACHE_SHORT_SUBJVAL, resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
SHORT_CACHE = CACHE_SHORT_SUBJVAL
STEPS = 10000
ARM = "S"
OUT = SUB / "shortseq"
NEED_FREE_GB = 3.0


def free_gb():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode()
    return float(text.split()[0]) / 1024.0


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def p_group_done(seeds):
    return all((IHPRE_OUT / "s{}".format(seed) / "PPG_ode0_arrays.pt").exists() for seed in seeds)


def train_and_eval(seed):
    directory = SAVE / "ntu2p_shortseq_subjval_{}_s{}_{}".format(ARM, seed, STEPS)
    checkpoint = directory / "ema/model{:09d}.pt".format(STEPS)
    out = OUT / "s{}".format(seed)
    out.mkdir(parents=True, exist_ok=True)
    if not checkpoint.exists():
        say("训练 {} s{}".format(ARM, seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--short_cache_dir", SHORT_CACHE,
             "--short_batch_size", "8", "--short_loss_weight", "1.0"]
            + recipe(8) + FD2_ADDONS + flow_args("base") + common_args(PROTOCOL), out / "{}_train.log".format(ARM))
    say("评价 {} s{}".format(ARM, seed))
    log = out / "{}_eval.log".format(ARM)
    if not (out / "{}BR_ode0_arrays.pt".format(ARM)).exists():
        evaluate(out, ARM + "BR", checkpoint, log)
    if not (out / "{}PG_ode0_arrays.pt".format(ARM)).exists():
        evaluate(out, ARM + "PG", checkpoint, log, gait_head=pgait_checkpoint(seed))


def schedule(seeds, ihpre_pid):
    pending, threads, errors = list(seeds), [], []

    def worker(seed):
        try:
            train_and_eval(seed)
        except Exception as error:  # noqa: BLE001 —— 记录后统一报错
            errors.append((seed, repr(error)))

    while pending and not errors:
        busy = sum(thread.is_alive() for thread in threads)
        other = ihpre_pid is not None and alive(ihpre_pid)
        limit = 1 if other else 3
        if busy < limit and (not other or p_group_done([0, 1, 2])) and free_gb() >= NEED_FREE_GB:
            thread = threading.Thread(target=worker, args=(pending.pop(0),))
            thread.start()
            threads.append(thread)
            time.sleep(180)  # 等显存实际占上，再判断下一个
            continue
        time.sleep(60)
    for thread in threads:
        thread.join()
    if errors:
        raise RuntimeError("任务失败：{}".format(errors))


def render(seed):
    out = OUT / "s{}".format(seed)
    base = torch.load(str(SUB / "turnstart_s{}/CPG_ode0_arrays.pt".format(seed)))
    arrays = torch.load(str(out / "{}PG_ode0_arrays.pt".format(ARM)))
    assert torch.equal(arrays["target_xyz"], base["target_xyz"])
    base["methods"] = OrderedDict([("C", base["methods"]["model"]), (ARM, arrays["methods"]["model"])])
    merged, cases = out / "videos_arrays.pt", out / "videos_cases.json"
    torch.save(base, str(merged))
    cases.write_text(json.dumps([OrderedDict([("index", index), ("group", group)]) for index, group in CASES], ensure_ascii=False))
    subprocess.check_call([PYTHON, "scripts/render_ntu2p_compare_video.py", "--arrays", str(merged), "--cases", str(cases),
                           "--methods", "C," + ARM, "--labels", "Control,S short-seq", "--dpi", "100", "--output_dir", str(out / "videos")])
    merged.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ihpre_pid", type=int, default=None, help="InterHuman 驱动 PID：其存活时按共卡规则排队")
    opts = resolve_legacy_args(parser.parse_args())
    OUT.mkdir(parents=True, exist_ok=True)
    schedule(opts.seeds, opts.ihpre_pid)

    per_seed = OrderedDict()
    for seed in opts.seeds:
        out, reference = OUT / "s{}".format(seed), SUB / "turnstart_s{}".format(seed)
        per_seed[seed] = OrderedDict([("C", row(reference, "CBR")), (ARM, row(out, ARM + "BR")),
                                      ("C + PGait", row(reference, "CPG")), (ARM + " + PGait", row(out, ARM + "PG"))])
    names = list(per_seed[opts.seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in opts.seeds])) for name in names)
    verdict = judge(per_seed, means, ARM)
    (OUT / "summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdict)]),
                                                 ensure_ascii=False, indent=2))
    groups = (
        ("整体与步态", list(COLUMNS[:1]) + ["xyz_mae"] + list(COLUMNS[2:])),
        ("子集（次指标与只报告）", ["mpjpe_clean", "mpjpe_artifact", "mpjpe_hug", "mpjpe_walk apart", "mpjpe_walk towards", "mpjpe_follow",
                          "mpjpe_push", "mpjpe_support", "mpjpe_其余"]),
    )
    lines = ["# 未用短序列：变长未来遮罩辅助项（H-val，{} seed 均值）".format(len(opts.seeds))]
    for title, cols in groups:
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in opts.seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} {:.5f} / 无伪迹 {:.5f}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["mpjpe_clean"]) for name in ("C", ARM)))
    lines += ["", "## {} 判定：{}".format(ARM, verdict["level"]), "",
              "- P1 {} / C = {:.4f}，P2 无伪迹窗 = {:.4f}（线 ≤ {}）".format(ARM, verdict["ratios"]["mpjpe"], verdict["ratios"]["mpjpe_clean"], GAIN),
              "- 逐 seed 优于 C：P1 {}，P2 {}".format(verdict["seed_wins"]["mpjpe"], verdict["seed_wins"]["mpjpe_clean"])]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    render(opts.seeds[0])


if __name__ == "__main__":
    main()
