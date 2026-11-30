"""把 save/ 与 results/ 整理成 runs/（每次训练一个文件夹）、experiments/（跨 run）、data/（缓存与 manifest）。

默认只生成映射表（旧路径 → 新路径 → 依据），不移动任何文件；`--apply` 按映射表移动、生成各 README 与 runs/INDEX.md，
并把 git 已跟踪的文件记为重命名。归属规则在 utils/paths.py（旧路径解析也用同一套规则）。
设计见 docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md。
"""

import argparse
import csv
import os
import re
import subprocess
from collections import Counter, OrderedDict
from datetime import datetime

from utils.paths import (
    DATA_MOVES,
    EXPERIMENTS_DIR,
    LEGACY_RESULTS,
    LEGACY_SAVE,
    RUNS_DIR,
    _experiment_family,
    eval_run_target,
    experiment_relpath,
    parse_legacy_run,
    run_name,
)

DOCS = "docs/ai/context"
GENERATED = "由 scripts/reorganize_workspace.py 于 {} 迁移时生成，可手动补充。"


def _mtime_date(path):
    times = []
    for root, _, files in os.walk(path):
        times.extend(os.path.getmtime(os.path.join(root, f)) for f in files)
    return datetime.fromtimestamp(min(times or [os.path.getmtime(path)])).strftime("%Y%m%d")


def _result_files():
    for root, dirs, files in os.walk(LEGACY_RESULTS, followlinks=False):
        for name in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            yield os.path.relpath(os.path.join(root, name), LEGACY_RESULTS)


def build_mapping():
    """返回 (rows, legacy_runs)；rows 每行 old/new/kind/basis。"""
    rows, legacy_runs = [], OrderedDict()
    for old in sorted(os.listdir(LEGACY_SAVE)):
        parsed = parse_legacy_run(old)
        if parsed is None:
            rows.append(OrderedDict(old=os.path.join(LEGACY_SAVE, old), new="", kind="run", basis="UNMATCHED"))
            continue
        config, split, seed, date = parsed
        new = os.path.join(RUNS_DIR, run_name(date or _mtime_date(os.path.join(LEGACY_SAVE, old)), config, split, seed))
        legacy_runs[old] = new
        rows.append(OrderedDict(old=os.path.join(LEGACY_SAVE, old), new=new + "/train", kind="run",
                                basis="reference_date" if date else "mtime"))

    for old, new in DATA_MOVES.items():
        if os.path.lexists(os.path.join(LEGACY_RESULTS, old)):
            rows.append(OrderedDict(old=os.path.join(LEGACY_RESULTS, old), new=new, kind="data", basis="data"))

    families, family_dates = OrderedDict(), OrderedDict()
    for rel in sorted(_result_files()):
        if any(rel == d or rel.startswith(d + "/") for d in DATA_MOVES):
            continue
        family = _experiment_family(rel)
        date = _mtime_date(os.path.join(LEGACY_RESULTS, rel))
        # 实验日期取整组（含归到 run 的评价文件）最早的时间，与该组 run 的训练日期一致。
        family_dates[family] = min(family_dates.get(family, date), date)
        target = eval_run_target(rel, legacy_runs)
        if target is not None:
            rows.append(OrderedDict(old=os.path.join(LEGACY_RESULTS, rel), new=str(target[1]), kind="eval",
                                    basis="run:" + target[0]))
        else:
            families.setdefault(family, []).append(rel)
    for family, rels in families.items():
        for rel in rels:
            new = os.path.join(EXPERIMENTS_DIR, "{}_{}".format(family_dates[family], family), experiment_relpath(rel))
            rows.append(OrderedDict(old=os.path.join(LEGACY_RESULTS, rel), new=new, kind="experiment", basis="family:" + family))
    return rows, legacy_runs


def git_tracked(paths):
    out = subprocess.run(["git", "ls-files", "-z", "--"] + list(paths), stdout=subprocess.PIPE, check=True).stdout.decode()
    return set(p for p in out.split("\0") if p)


def write_csv(rows, path):
    tracked = git_tracked([LEGACY_SAVE, LEGACY_RESULTS])
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["old", "new", "kind", "basis", "git_tracked"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, git_tracked="yes" if row["old"] in tracked else ""))
    return tracked


def check(rows):
    unmatched = [r["old"] for r in rows if not r["new"]]
    clashes = [t for t, c in Counter(r["new"] for r in rows if r["new"]).items() if c > 1]
    print("条目：", dict(Counter(r["kind"] for r in rows)))
    print("run：{} 个；实验：{} 个；未匹配 {} 个；目标冲突 {} 个".format(
        len({r["new"].split("/")[1] for r in rows if r["new"].startswith(RUNS_DIR + "/")}),
        len({r["new"].split("/")[1] for r in rows if r["new"].startswith(EXPERIMENTS_DIR + "/")}),
        len(unmatched), len(clashes)))
    for item in unmatched + clashes:
        print("  问题：", item)
    return not unmatched and not clashes


def _busy_processes():
    root = os.path.abspath(".")
    busy = []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if os.readlink("/proc/{}/cwd".format(pid)).startswith(root) and int(pid) != os.getpid():
                cmd = open("/proc/{}/cmdline".format(pid), "rb").read().replace(b"\0", b" ").decode(errors="replace")
                if "python" in cmd and "reorganize_workspace" not in cmd:
                    busy.append((pid, cmd[:120]))
        except OSError:
            continue
    return busy


def _git_paths(command, paths):
    subprocess.run(["git"] + command, input="\0".join(paths).encode(), check=True)


def apply(rows, tracked):
    busy = _busy_processes()
    if busy:
        raise SystemExit("有进程在本仓库运行，先停止：{}".format(busy))
    for row in sorted(rows, key=lambda r: r["kind"] != "run"):  # 先移整个 run 目录，再移单个文件
        if os.path.lexists(row["new"]):
            raise SystemExit("目标已存在：" + row["new"])
        parent = os.path.dirname(row["new"])
        if parent:
            os.makedirs(parent, exist_ok=True)
        os.rename(row["old"], row["new"])
    for base in (LEGACY_RESULTS, LEGACY_SAVE):
        for root, _, _ in os.walk(base, topdown=False):
            if not os.listdir(root):
                os.rmdir(root)
    for p in ("results/forecasting", "results", "save/forecasting", "save"):
        if os.path.isdir(p) and not os.listdir(p):
            os.rmdir(p)
    leftovers = [p for p in ("save", "results") if os.path.exists(p)]
    if leftovers:
        raise SystemExit("迁移后仍有残留：{}".format(leftovers))
    moved = [r for r in rows if r["old"] in tracked]
    if moved:
        _git_paths(["rm", "--cached", "-q", "--pathspec-from-file=-", "--pathspec-file-nul"], [r["old"] for r in moved])
        _git_paths(["add", "-f", "--pathspec-from-file=-", "--pathspec-file-nul"], [r["new"] for r in moved])


def _load_docs():
    docs = OrderedDict()
    for name in sorted(os.listdir(DOCS)):
        if name.endswith(".md"):
            with open(os.path.join(DOCS, name), encoding="utf-8") as f:
                docs[name] = f.read()
    return docs


def _doc_hits(needles, docs, limit=6):
    return sorted((name for name, text in docs.items() if any(n in text for n in needles)), reverse=True)[:limit]


def write_readmes(rows, legacy_runs):
    stamp = datetime.now().strftime("%Y-%m-%d")
    docs = _load_docs()
    by_run = OrderedDict()
    for row in rows:
        if row["new"].startswith(RUNS_DIR + "/"):
            by_run.setdefault(row["new"].split("/")[1], []).append(row)
    index = ["# 训练 run 索引", "", GENERATED.format(stamp), "",
             "命名：`<日期>_<实验-配置>_<划分>_s<种子>`，日期为训练开始日期（从 ReGenNet 复制来的参照权重用原训练日期）。", "",
             "| run | 实验-配置 | 划分 | 种子 | 权重 | 评价组 | 旧路径 |", "|---|---|---|---:|---|---:|---|"]
    for old, new in legacy_runs.items():
        name = os.path.basename(new)
        config, split, seed, _ = parse_legacy_run(old)
        train = os.path.join(new, "train")
        # opt*.pt 是优化器状态，不是可加载的权重
        weights = sorted(os.path.relpath(os.path.join(r, f), train) for r, _, fs in os.walk(train) for f in fs
                         if f.endswith(".pt") and not f.startswith("opt"))
        groups = sorted({r["new"].split("/")[3] for r in by_run.get(name, []) if r["kind"] == "eval"})
        has_logs = any(r["new"].split("/")[2] == "logs" for r in by_run.get(name, []) if r["kind"] == "eval")
        related = _doc_hits([old, re.sub(r"_s\d(_\d+)?$", "_s", old)], docs)
        lines = ["# " + name, "", GENERATED.format(stamp), "",
                 "| 项 | 值 |", "|---|---|", "| 实验-配置 | {} |".format(config), "| 划分 | {} |".format(split),
                 "| 种子 | {} |".format(seed), "| 旧路径 | `{}/{}` |".format(LEGACY_SAVE, old), "",
                 "## 目录", "",
                 "- `train/`：训练脚本的 `--save_dir` 原样内容（`args.json`、训练日志、权重）。权重：{}。".format(
                     "、".join("`{}`".format(w) for w in weights) if weights else "无（已清理或未保存）")]
        if groups:
            lines.append("- `eval/<组>/`：本 run 的评价结果；组名即旧评价目录 `{}/ntu2p_jitflow/<划分>/<组>`：{}。".format(
                LEGACY_RESULTS, "、".join("`{}`".format(g) for g in groups)))
        if has_logs:
            lines.append("- `logs/<组>/`：驱动打印的训练、评价标准输出。")
        lines += ["", "## 相关文档", ""] + (["- `{}/{}`".format(DOCS, d) for d in related] or ["- （未找到直接引用）"])
        with open(os.path.join(new, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        index.append("| [{0}]({0}/README.md) | {1} | {2} | {3} | {4} | {5} | `{6}` |".format(
            name, config, split, seed, "有" if weights else "无", len(groups), old))
    with open(os.path.join(RUNS_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(index) + "\n")

    by_exp = OrderedDict()
    for row in rows:
        if row["kind"] == "experiment":
            by_exp.setdefault(row["new"].split("/")[1], []).append(row)
    exp_index = ["# 实验索引（跨 run 的汇总、对比、诊断、说明页）", "", GENERATED.format(stamp), "",
                 "| 实验 | 文件数 | 旧目录 |", "|---|---:|---|"]
    for name, items in sorted(by_exp.items()):
        olds = sorted({os.path.dirname(r["old"][len(LEGACY_RESULTS) + 1:]) or r["old"][len(LEGACY_RESULTS) + 1:] for r in items})
        family = name.split("_", 1)[1]
        runs = sorted(r for r in by_run if "_{}-".format(family) in r)
        related = _doc_hits(olds, docs)
        lines = ["# " + name, "", GENERATED.format(stamp), "", "## 来自旧目录", ""]
        lines += ["- `{}/{}`".format(LEGACY_RESULTS, o) for o in olds]
        if runs:
            lines += ["", "## 相关 run", ""] + ["- [`{0}`](../../runs/{0}/README.md)".format(r) for r in runs]
        lines += ["", "## 相关文档", ""] + (["- `{}/{}`".format(DOCS, d) for d in related] or ["- （未找到直接引用）"])
        with open(os.path.join(EXPERIMENTS_DIR, name, "README.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        exp_index.append("| [{0}]({0}/README.md) | {1} | {2} |".format(name, len(items), "、".join("`{}`".format(o) for o in olds[:4])))
    with open(os.path.join(EXPERIMENTS_DIR, "INDEX.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(exp_index) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="映射表输出路径")
    parser.add_argument("--apply", action="store_true", help="按映射表移动文件（默认只出映射表）")
    args = parser.parse_args()
    rows, legacy_runs = build_mapping()
    tracked = write_csv(rows, args.csv)
    if not check(rows):
        raise SystemExit("映射有问题，未执行")
    if args.apply:
        apply(rows, tracked)
        write_readmes(rows, legacy_runs)
        print("已迁移；README、runs/INDEX.md、experiments/INDEX.md 已生成")


if __name__ == "__main__":
    main()
