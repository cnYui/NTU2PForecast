"""R6（rot6d 输入输出 JiT 流）H-val 3 seed：训练、评价（主体，及接同 seed PGait v4b）、预登记判定。

预登记：docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md。
代码可以从独立 worktree 运行：run、汇总与对照（11-29 的 C、PGait v4b、单人 baseline）都按 --home（主工作区）的绝对路径定位，
子进程在本文件所在仓库里运行。
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ntu2p_bandflow import CANDIDATES  # noqa: E402
from scripts.run_ntu2p_gait_joint import COLUMNS  # noqa: E402
from scripts.run_ntu2p_interhuman_pretrain import GAIN, judge  # noqa: E402
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PYTHON, S2_5_RECIPE  # noqa: E402
from scripts.run_ntu2p_label_clean import row  # noqa: E402
from scripts.run_ntu2p_short_seq import free_gb  # noqa: E402
from scripts.run_ntu2p_turn_start import fmt, mean_rows  # noqa: E402
from utils.paths import CACHE_ROT6D_SUBJVAL, CACHE_SUBJVAL, MANIFEST_SUBJVAL, run_name  # noqa: E402

ARM, CONFIG, GROUP, DATE = "R6", "rot6d-R6", "subjval_rot6d", "20261130"
STEPS = 10000
PREREG = "docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md"


def say(message):
    print("[{}] {}".format(time.strftime("%H:%M:%S"), message), flush=True)


def run(command, log):
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", PYTHONPATH=str(ROOT))
    with open(log, "a") as handle:
        handle.write("\n命令：" + " ".join(command) + "\n")
        handle.flush()
        subprocess.run(command, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


class Paths(object):
    def __init__(self, home):
        self.home = Path(home)
        self.baseline = self.home / "runs/20260926_single-person-baseline_subjval_s0/train/model000005000.pt"
        self.out = self.home / "experiments" / "{}_rot6d".format(DATE)

    def run(self, seed):
        root = self.home / "runs" / run_name(DATE, CONFIG, "subjval", seed)
        return root, root / "train", root / "eval" / GROUP, root / "logs" / GROUP

    def control(self, seed):
        return self.home / "runs/20261129_turnstart-C_subjval_s{0}/eval/subjval_turnstart_s{0}".format(seed)

    def pgait(self, seed):
        return self.home / "runs/20261107_phase-gait-v4b_subjval_s{}/train/phase_gait.pt".format(seed)


def data_args():
    return ["--manifest_path", MANIFEST_SUBJVAL, "--cache_dir", CACHE_SUBJVAL, "--rot_cache_dir", CACHE_ROT6D_SUBJVAL, "--device", "cuda:0"]


def train_command(paths, seed):
    _, train_dir, _, _ = paths.run(seed)
    return ([PYTHON, "train/train_ntu2p_rot6d_flow.py", "--save_dir", str(train_dir), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", str(paths.baseline)]
            + S2_5_RECIPE + FD2_ADDONS + list(CANDIDATES["BR"]) + data_args())


def write_readme(paths, seed):
    root, _, _, _ = paths.run(seed)
    root.mkdir(parents=True, exist_ok=True)
    readme = root / "README.md"
    if readme.exists():
        return
    readme.write_text("\n".join([
        "# {}".format(root.name), "",
        "| 项 | 值 |", "|---|---|", "| 实验-配置 | {} |".format(CONFIG), "| 划分 | subjval |", "| 种子 | {} |".format(seed),
        "| 预登记 | `{}` |".format(PREREG), "| 驱动 | `scripts/run_ntu2p_rot6d_flow.py` |",
        "| 代码分支 | `feat/ntu2p-rot6d-flow` |", "",
        "目的：把 BR 的输入输出从关节 xyz 换成 SMPL-X 关节旋转（rot6d + 骨盆位置，经关节 FK 得 xyz），其余配方与 BR 相同，"
        "看精度与护栏是否不差于 BR（对照 `runs/20261129_turnstart-C_subjval_s{}`）。".format(seed), "",
        "训练命令（在代码分支的仓库根目录运行，PYTHONPATH 为仓库根）：", "", "```", " ".join(train_command(paths, seed)), "```", "",
        "依赖：rot6d 缓存 `{}`；单人 baseline（只记录、算 base 指标）`runs/20260926_single-person-baseline_subjval_s0`；"
        "R6PG 行接 `runs/20261107_phase-gait-v4b_subjval_s{}`。".format(CACHE_ROT6D_SUBJVAL, seed), "",
        "- `train/`：`args.json`、`train_log.jsonl`、`ema/model{:09d}.pt`".format(STEPS),
        "- `eval/{}/`：`R6BR_ode0`（主体）与 `R6PG_ode0`（接同 seed PGait v4b）".format(GROUP),
        "- `logs/{}/`：训练与评价输出".format(GROUP), "",
        "结论：见 `experiments/{}_rot6d/summary.md`（训练结束后补一句）。".format(DATE), ""]))


def evaluate(paths, out, name, checkpoint, log, gait_head=None):
    json_path, arrays = out / "{}_ode0.json".format(name), out / "{}_ode0_arrays.pt".format(name)
    if arrays.exists():
        return
    command = [PYTHON, "eval/eval_ntu2p_v2.py", "--checkpoint", str(checkpoint), "--output", str(json_path),
               "--baseline_checkpoint", str(paths.baseline), "--split", "val", "--interaction_metrics",
               "--flow_readout", "sample", "--flow_temperature", "0", "--export_arrays", str(arrays)] + data_args()
    if gait_head is not None:
        command += ["--gait_head", str(gait_head)]
    run(command, log)


def train_and_eval(paths, seed, need_gb):
    _, train_dir, out, logs = paths.run(seed)
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    write_readme(paths, seed)
    checkpoint = train_dir / "ema/model{:09d}.pt".format(STEPS)
    if not checkpoint.exists():
        while free_gb() < need_gb:
            say("s{}：空闲显存 {:.1f} GB < {} GB，等待".format(seed, free_gb(), need_gb))
            time.sleep(120)
        say("训练 {} s{}".format(ARM, seed))
        run(train_command(paths, seed), logs / "{}_train.log".format(ARM))
    say("评价 {} s{}".format(ARM, seed))
    log = logs / "{}_eval.log".format(ARM)
    evaluate(paths, out, ARM + "BR", checkpoint, log)
    evaluate(paths, out, ARM + "PG", checkpoint, log, gait_head=paths.pgait(seed))


def summarize(paths, seeds):
    per_seed = OrderedDict()
    for seed in seeds:
        out, control = paths.run(seed)[2], paths.control(seed)
        per_seed[seed] = OrderedDict([("C", row(control, "CBR")), (ARM, row(out, ARM + "BR")),
                                      ("C + PGait", row(control, "CPG")), (ARM + " + PGait", row(out, ARM + "PG"))])
    names = list(per_seed[seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in seeds])) for name in names)
    verdict = judge(per_seed, means, ARM)
    paths.out.mkdir(parents=True, exist_ok=True)
    (paths.out / "summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdict)]),
                                                       ensure_ascii=False, indent=2))
    groups = (
        ("整体与步态", list(COLUMNS[:1]) + ["xyz_mae"] + list(COLUMNS[2:])),
        ("子集（次指标与只报告）", ["mpjpe_clean", "mpjpe_artifact", "mpjpe_hug"]),
    )
    lines = ["# rot6d 输入输出 R6（H-val，{} seed 均值）".format(len(seeds)), "", "预登记：`{}`。".format(PREREG)]
    for title, cols in groups:
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} {:.5f} / 无伪迹 {:.5f}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["mpjpe_clean"]) for name in ("C", ARM)))
    lines += ["", "## {} 判定：{}".format(ARM, verdict["level"]), "",
              "- P1 {} / C = {:.4f}，P2 无伪迹窗 = {:.4f}（线 ≤ {}）".format(ARM, verdict["ratios"]["mpjpe"], verdict["ratios"]["mpjpe_clean"], GAIN),
              "- 逐 seed 优于 C：P1 {}，P2 {}".format(verdict["seed_wins"]["mpjpe"], verdict["seed_wins"]["mpjpe_clean"])]
    lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    (paths.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", default="/home/rpartx3080/CodeSpace/NTU2PForecast", help="主工作区：runs/、experiments/ 与对照所在")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--need_free_gb", type=float, default=3.0)
    opts = parser.parse_args()
    paths = Paths(opts.home)
    for seed in opts.seeds:
        train_and_eval(paths, seed, opts.need_free_gb)
    summarize(paths, opts.seeds)


if __name__ == "__main__":
    main()
