"""训练时剔除标注伪迹（H-val 3 seed）：训练 K1（只剔瞬移）与 K2（瞬移 + 冻结），对复用的对照 C 评价与预登记判定。

预登记：docs/ai/context/20261129-125555-ntu2p-label-artifact-filter-design-and-preregistration.md。
配置与原 BR 相同（10000 step），只差 --drop_label_artifacts；C 复用 11-29 转向起步实验的 q=0 对照
（规则关闭时采样逐位相同）。评价 ode0，分别不接 / 接同 seed 的 PGait v4b；评价口径不变（H-val 全部 247 窗），
无伪迹窗只作次指标。只用受试者留出 val，不碰 test，不加后处理。
"""

import argparse
import json
import subprocess
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch

from scripts.diag_ntu2p_root_direction import ACTION_NAMES, angle
from scripts.run_ntu2p_bandflow import CANDIDATES
from scripts.run_ntu2p_footloss import decide
from scripts.run_ntu2p_gait_joint import COLUMNS, EXTRA_GAIT, SUB, evaluate, pgait_checkpoint
from scripts.run_ntu2p_jitflow import FD2_ADDONS, PROTOCOLS, PYTHON, S2_5_RECIPE, SAVE, common_args, run, say
from scripts.run_ntu2p_turn_start import fmt, full_row, mean_rows
from utils.ntu2p_label_artifacts import window_artifacts
from utils.ntu2p_turn_start import start_flags
from utils.paths import resolve_legacy_args

PROTOCOL = PROTOCOLS["subjval"]
STEPS = 10000
ARMS = OrderedDict([("K1", "jump"), ("K2", "jump_frozen")])
GAIN, MPJPE_TOL, STATIC_TOL = 0.992, 1.003, 1.03
# 固定 4 个审查例，加 H-val 唯一无伪迹的拥抱窗与无伪迹走开窗中 C 误差居中者（实现前按预登记挑定）。
CASES = [(10, "走开"), (216, "一起搬东西"), (194, "跟随"), (28, "推人"), (47, "拥抱"), (51, "走开（无伪迹居中）")]


def train(arm, seed, log):
    directory = SAVE / "ntu2p_labelclean_subjval_{}_s{}_{}".format(arm, seed, STEPS)
    checkpoint = directory / "ema/model{:09d}.pt".format(STEPS)
    if not checkpoint.exists():
        say("训练 {} s{}".format(arm, seed))
        run([PYTHON, "train/train_ntu2p_jitflow.py", "--save_dir", str(directory), "--num_steps", str(STEPS), "--seed", str(seed),
             "--save_interval", str(STEPS), "--baseline_checkpoint", PROTOCOL["base"], "--drop_label_artifacts", ARMS[arm]]
            + S2_5_RECIPE + FD2_ADDONS + CANDIDATES["BR"] + common_args(PROTOCOL), log)
    return checkpoint


def job(task):
    arm, seed = task
    out = SUB / "labelclean_s{}".format(seed)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = train(arm, seed, out / "{}_train.log".format(arm))
    say("评价 {} s{}".format(arm, seed))
    evaluate(out, arm + "BR", checkpoint, out / "{}_eval.log".format(arm))
    evaluate(out, arm + "PG", checkpoint, out / "{}_eval.log".format(arm), gait_head=pgait_checkpoint(seed))


def clean_row(path):
    """主指标之外的子集量：无伪迹窗 / 伪迹窗 mpjpe、拥抱 mpjpe、无伪迹转向起步者的末位置误差与错向。"""
    arrays = torch.load(str(path))
    obs, target, pred = (arrays["obs_xyz"].double(), arrays["target_xyz"].double(), arrays["methods"]["model"].double())
    flags = window_artifacts(torch.cat((obs, target), dim=1))
    person_bad = flags["jump"] | flags["frozen"]
    bad = person_bad.any(dim=1)
    per_window = (pred - target).norm(dim=-1).mean(dim=(1, 2, 3))
    truth = start_flags(torch.cat((obs, target), dim=1))
    guess = start_flags(torch.cat((obs, pred), dim=1))["displacement"]
    turn = truth["turn_start"] & ~person_bad
    end_err = (guess - truth["displacement"]).norm(dim=-1)
    return OrderedDict([
        ("mpjpe_clean", float(per_window[~bad].mean())),
        ("mpjpe_artifact", float(per_window[bad].mean())),
        ("mpjpe_hug", float(per_window[arrays["actions"] == ACTION_NAMES.index("hug")].mean())),
        ("end_turn_clean", float(end_err[turn].mean())),
        ("wrong_turn_clean", int(((angle(guess, truth["displacement"]) > 45) & turn).sum())),
        ("clean_windows", int((~bad).sum())),
        ("turn_clean_persons", int(turn.sum())),
    ])


def row(out, name):
    values = full_row(out, name)
    values.update(clean_row(out / "{}_ode0_arrays.pt".format(name)))
    return values


def judge(per_seed, means, arm):
    seeds = sorted(per_seed)
    cand, ref, gait = means[arm], means["C"], means[arm + " + PGait"]
    total = lambda name, key: sum(per_seed[seed][name][key] for seed in seeds)
    guards, _ = decide(cand, ref, MPJPE_TOL)  # G1
    guards = OrderedDict(("G1 " + key.replace("BR", "C"), ok) for key, ok in guards.items())
    guards["G2 不移动者末位置误差 ≤ {}×C".format(STATIC_TOL)] = cand["end_static"] <= STATIC_TOL * ref["end_static"]
    guards["G3 全体错向人数（合计）≤ C"] = total(arm, "wrong_all") <= total("C", "wrong_all")
    guards["G3 重叠窗口（合计）≤ C"] = total(arm, "R4") <= total("C", "R4")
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
    return OrderedDict([("ratios", ratios), ("seed_wins", wins), ("wrong_all_sum", OrderedDict((name, total(name, "wrong_all")) for name in ("C", arm))),
                        ("R4_sum", OrderedDict((name, total(name, "R4")) for name in ("C", arm))), ("guards", guards), ("level", level)])


def render(seed):
    """C / K1 / K2（均接 PGait）三栏视频，固定案例。"""
    directory = SUB / "labelclean_s{}".format(seed)
    base = torch.load(str(SUB / "turnstart_s{}/CPG_ode0_arrays.pt".format(seed)))
    methods = OrderedDict([("C", base["methods"]["model"])])
    for arm in ARMS:
        arrays = torch.load(str(directory / "{}PG_ode0_arrays.pt".format(arm)))
        assert torch.equal(arrays["target_xyz"], base["target_xyz"])
        methods[arm] = arrays["methods"]["model"]
    base["methods"] = methods
    merged, cases = directory / "videos_arrays.pt", directory / "videos_cases.json"
    torch.save(base, str(merged))
    cases.write_text(json.dumps([OrderedDict([("index", index), ("group", group)]) for index, group in CASES], ensure_ascii=False))
    subprocess.check_call([PYTHON, "scripts/render_ntu2p_compare_video.py", "--arrays", str(merged), "--cases", str(cases),
                           "--methods", "C,K1,K2", "--labels", "Control,K1 drop jumps,K2 drop jumps+frozen", "--dpi", "100",
                           "--output_dir", str(directory / "videos")])
    merged.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=3)
    opts = resolve_legacy_args(parser.parse_args())
    tasks = [(arm, seed) for arm in ARMS for seed in opts.seeds]
    with ThreadPoolExecutor(max_workers=opts.workers) as pool:
        list(pool.map(job, tasks))

    per_seed = OrderedDict()
    for seed in opts.seeds:
        out, reference = SUB / "labelclean_s{}".format(seed), SUB / "turnstart_s{}".format(seed)
        rows = OrderedDict([("原 BR", row(SUB / "footloss_s{}".format(seed), "BR")), ("C", row(reference, "CBR"))])
        rows.update((arm, row(out, arm + "BR")) for arm in ARMS)
        rows["C + PGait"] = row(reference, "CPG")
        rows.update((arm + " + PGait", row(out, arm + "PG")) for arm in ARMS)
        per_seed[seed] = rows
    names = list(per_seed[opts.seeds[0]])
    means = OrderedDict((name, mean_rows([per_seed[seed][name] for seed in opts.seeds])) for name in names)
    verdicts = OrderedDict((arm, judge(per_seed, means, arm)) for arm in ARMS)
    effective = [arm for arm in ARMS if verdicts[arm]["level"] == "有效"]
    chosen = min(effective, key=lambda arm: means[arm]["mpjpe"]) if effective else None
    (SUB / "labelclean_summary.json").write_text(json.dumps(OrderedDict([("per_seed", per_seed), ("mean", means), ("verdict", verdicts),
                                                                          ("chosen", chosen)]), ensure_ascii=False, indent=2))

    groups = (
        ("整体与步态", list(COLUMNS[:1]) + list(COLUMNS[2:])),
        ("子集（次指标与只报告）", ["mpjpe_clean", "mpjpe_artifact", "mpjpe_hug", "mpjpe_walk apart", "mpjpe_walk towards", "mpjpe_follow",
                          "mpjpe_push", "mpjpe_support", "mpjpe_其余"]),
        ("走向（计数为每 seed 平均人数）", ["end_static", "end_turn_clean", "wrong_turn_clean", "wrong_all", "R4", "follow_A_angle_median",
                               "follow_B_angle_median"]),
    )
    lines = ["# 训练时剔除标注伪迹（H-val，{} seed 均值）".format(len(opts.seeds))]
    for title, cols in groups:
        lines += ["", "## " + title, "", "|行|" + "|".join(cols) + "|", "|---|" + "---:|" * len(cols)]
        lines += ["|{}|{}|".format(name, "|".join(fmt(means[name].get(col)) for col in cols)) for name in names]
    lines += ["", "## 逐 seed", ""]
    for seed in opts.seeds:
        lines.append("- s{}：".format(seed) + "；".join("{} mpjpe {:.5f} / 无伪迹 {:.5f} / #194 角度 {}".format(
            name, per_seed[seed][name]["mpjpe"], per_seed[seed][name]["mpjpe_clean"], per_seed[seed][name]["case194_angle"])
            for name in ("原 BR", "C") + tuple(ARMS)))
    for arm, verdict in verdicts.items():
        lines += ["", "## {} 判定：{}".format(arm, verdict["level"]), "",
                  "- P1 全部窗 mpjpe {} / C = {:.4f}，P2 无伪迹窗 = {:.4f}（线 ≤ {}）".format(arm, verdict["ratios"]["mpjpe"],
                                                                              verdict["ratios"]["mpjpe_clean"], GAIN),
                  "- 逐 seed 优于 C：P1 {}，P2 {}".format(verdict["seed_wins"]["mpjpe"], verdict["seed_wins"]["mpjpe_clean"]),
                  "- 全体错向合计 {}；重叠窗口合计 {}".format(dict(verdict["wrong_all_sum"]), dict(verdict["R4_sum"]))]
        lines += ["- 护栏 {}：{}".format(key, "过" if ok else "未过") for key, ok in verdict["guards"].items()]
    lines += ["", "选中：{}".format(chosen or "无")]
    (SUB / "labelclean_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    render(opts.seeds[0])


if __name__ == "__main__":
    main()
