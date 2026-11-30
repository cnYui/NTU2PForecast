"""项目目录约定与旧路径解析。

- data/：本项目生成的只读输入（manifest、缓存）；dataset/、body_models/ 是外部原始数据的软链接。
- runs/<YYYYMMDD>_<实验-配置>_<划分>_s<种子>/：每次训练一个文件夹，train/ 为训练脚本的 --save_dir，
  eval/ 为该 run 的评价，logs/ 为驱动打印的标准输出，README.md 说明来历。
- experiments/<YYYYMMDD>_<实验族>/：跨多个 run 的汇总、对比、诊断与说明页。

2026-11-30 前的产物在 save/forecasting/ntu120_label 与 results/forecasting/ntu120_label 下，历史文档与旧驱动仍写
这些路径；`resolve_legacy` 用迁移时同一套规则把它们解析到新位置，使旧命令、旧驱动无需逐行改写即可继续使用。
迁移记录见 docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md。
"""

import csv
import fnmatch
import glob
import json
import os
import re
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

DATA_DIR = "data"
RUNS_DIR = "runs"
EXPERIMENTS_DIR = "experiments"
MANIFEST_ORIGINAL = "data/manifests/original/manifest_seed0.json"
MANIFEST_SUBJVAL = "data/manifests/subjval/manifest_subjval_seed0.json"
CACHE_ORIGINAL = "data/caches/xyz_seq_original"
CACHE_SUBJVAL = "data/caches/xyz_seq_subjval"
CACHE_SHORT_SUBJVAL = "data/caches/short_seq_subjval"
CACHE_INTERHUMAN = "data/caches/interhuman_xyz"
# 关节旋转缓存（R6，与同 manifest 的 xyz 缓存逐帧对齐）
CACHE_ROT6D_ORIGINAL = "data/caches/rot6d_seq_original"
CACHE_ROT6D_SUBJVAL = "data/caches/rot6d_seq_subjval"
RETRIEVAL_BANK_DIR = "data/caches/retrieval_bank"

LEGACY_SAVE = "save/forecasting/ntu120_label"
LEGACY_RESULTS = "results/forecasting/ntu120_label"
LEGACY_ROOTS = (LEGACY_SAVE, LEGACY_RESULTS)
# 迁移时的逐文件映射（kind=run/data 为目录）；先查表，表外的新路径再按下面同一套规则落位。
MAPPING_CSV = "docs/ai/context/20261130-094625-workspace-reorganization-mapping-ntu2pforecast.csv"
_REPO = Path(__file__).resolve().parents[1]
# ReGenNet 同日整理（逐文件映射表）；本项目仍引用其中的缓存、方法 1 数组与参照评价。
REGENNET_ROOT = "/home/rpartx3080/CodeSpace/ReGenNet"
REGENNET_MAPPING = REGENNET_ROOT + "/docs/ai/context/20261130-102000-workspace-reorganization-mapping-regennet.csv"

# ---- 旧 run 目录名 -> (实验-配置, 划分, 种子) ----

# 从 ReGenNet 复制来的参照权重：目录 mtime 是复制日期，名字用原训练日期（见 ReGenNet docs/ai/context 对应结果文档）。
REFERENCE_DATES = OrderedDict(
    [
        (r"ntu2p_v2(subj)?_A6-F-A5f0\.05-A4-GH0\.5-FD2_s\d_10000", "20260926"),
        (r"ntu2p_jitflow_subjval_J[34]-tmix_s\d_10000", "20261018"),
        (r"ntu2p_independent_single_person_o10_p50_cuda_retrain_s0_5000", "20261012"),
        (r"ntu2p_independent_single_person_o10_p50_subjval_s0_5000", "20260926"),
    ]
)
BANDFLOW_FAMILY = {"B": "bandflow", "BR": "bandflow", "BRfull": "fullband", "F13": "partgraph", "SK": "partgraph",
                   "FC": "footloss", "FH": "footloss", "FHS": "footloss", "FS": "footloss",
                   "G1": "jointgraph", "G2": "jointgraph", "XL": "legx"}
RUN_RULES = [
    (r"ntu2p_bandflow_original_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+",
     lambda m: ("{}-{}".format(BANDFLOW_FAMILY.get(m["c"], "bandflow"), m["c"]), "original")),
    (r"ntu2p_bandflow_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+",
     lambda m: ("{}-{}".format(BANDFLOW_FAMILY.get(m["c"], "bandflow"), m["c"]), "subjval")),
    (r"ntu2p_fid_recognizer_stgcn_s(?P<s>\d)", lambda m: ("fid-recognizer-stgcn", "subjval")),
    (r"ntu2p_gaitjoint2_subjval_s(?P<s>\d)_\d+", lambda m: ("gaitjoint2-A2", "subjval")),
    (r"ntu2p_gaitjoint_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+", lambda m: ("gaitjoint-" + m["c"], "subjval")),
    (r"ntu2p_ihpre_(?P<c>base|large)_s(?P<s>\d)_\d+", lambda m: ("ihpre-pretrain-" + m["c"], "interhuman")),
    (r"ntu2p_ihpre_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+", lambda m: ("ihpre-" + m["c"], "subjval")),
    (r"ntu2p_independent_single_person_o10_p50_cuda_retrain_s(?P<s>\d)_\d+", lambda m: ("single-person-baseline", "original")),
    (r"ntu2p_independent_single_person_o10_p50_subjval_s(?P<s>\d)_\d+", lambda m: ("single-person-baseline", "subjval")),
    (r"ntu2p_jitflow_(?P<p>subjval|original)_(?P<c>[A-Za-z0-9]+)-tmix_s(?P<s>\d)_\d+",
     lambda m: ("jitflow-{}-tmix".format(m["c"]), m["p"])),
    (r"ntu2p_labelclean_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+", lambda m: ("labelclean-" + m["c"], "subjval")),
    (r"ntu2p_personal_space_subjval_s(?P<s>\d)_\d+", lambda m: ("personal-space-PS", "subjval")),
    (r"ntu2p_phase_gait_subjval_s(?P<s>\d)", lambda m: ("phase-gait-v1", "subjval")),
    (r"ntu2p_phase_gait_v4b_(?P<w>l2w\d+)_subjval_s(?P<s>\d)", lambda m: ("phase-gait-v4b-" + m["w"], "subjval")),
    (r"ntu2p_phase_gait_(?P<v>v[0-9a-z]+)_(?P<p>original|subjval)_s(?P<s>\d)", lambda m: ("phase-gait-" + m["v"], m["p"])),
    (r"ntu2p_root_intent_(?P<c>K\d+)_subjval_s(?P<s>\d)", lambda m: ("root-intent-" + m["c"], "subjval")),
    (r"ntu2p_shortseq_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+", lambda m: ("shortseq-" + m["c"], "subjval")),
    (r"ntu2p_turnstart_subjval_(?P<c>[A-Za-z0-9]+)_s(?P<s>\d)_\d+", lambda m: ("turnstart-" + m["c"], "subjval")),
    (r"ntu2p_v2_A6-F-A5f0\.05-A4-GH0\.5-FD2_s(?P<s>\d)_\d+", lambda m: ("v2-FD2", "original")),
    (r"ntu2p_v2subj_A6-F-A5f0\.05-A4-GH0\.5-FD2_s(?P<s>\d)_\d+", lambda m: ("v2-FD2", "subjval")),
]

# ---- 评价目录（相对 LEGACY_RESULTS）-> [(文件名正则, 旧 run 目录名模板)]；长代号写在短代号前 ----
S = r"(?P<s>\d)"
BF = "ntu2p_bandflow_subjval_{}_s{{s}}_10000"
EVAL_GROUPS = [
    (r"ntu2p_jitflow/subjval/bandflow_s" + S, [
        (r"^FD2ref", "ntu2p_v2subj_A6-F-A5f0.05-A4-GH0.5-FD2_s{s}_10000"),
        (r"^J3", "ntu2p_jitflow_subjval_J3-tmix_s{s}_10000"), (r"^J4", "ntu2p_jitflow_subjval_J4-tmix_s{s}_10000"),
        (r"^BR(?!full)", BF.format("BR")), (r"^B(?!R)", BF.format("B"))]),
    (r"ntu2p_jitflow/subjval/footloss2?(_sample)?_s" + S, [
        (r"^FHS", BF.format("FHS")), (r"^FH", BF.format("FH")), (r"^FC", BF.format("FC")), (r"^FS", BF.format("FS")),
        (r"^BR", BF.format("BR"))]),
    (r"ntu2p_jitflow/subjval/fullband_s" + S, [(r"^BRfull", BF.format("BRfull")), (r"^BR", BF.format("BR"))]),
    (r"ntu2p_jitflow/subjval/jointgraph_s" + S, [(r"^G1", BF.format("G1")), (r"^G2", BF.format("G2")), (r"^BR", BF.format("BR"))]),
    (r"ntu2p_jitflow/subjval/partgraph_s" + S, [(r"^F13", BF.format("F13")), (r"^SK", BF.format("SK")), (r"^BR", BF.format("BR"))]),
    (r"ntu2p_jitflow/subjval/legx_s" + S, [(r"^XL", BF.format("XL")), (r"^BR", BF.format("BR"))]),
    (r"ntu2p_jitflow/subjval/gaitjoint_s" + S, [
        (r"^C0", "ntu2p_gaitjoint_subjval_C0_s{s}_3000"), (r"^J", "ntu2p_gaitjoint_subjval_J_s{s}_3000")]),
    (r"ntu2p_jitflow/subjval/gaitjoint2_s" + S, [(r"^(J2|eval\.log|train\.log)", "ntu2p_gaitjoint2_subjval_s{s}_10000")]),
    (r"ntu2p_jitflow/subjval/gait_l2sweep_s" + S, [
        (r"(PGw10|_w10)", "ntu2p_phase_gait_v4b_l2w10_subjval_s{s}"), (r"(PGw30|_w30)", "ntu2p_phase_gait_v4b_l2w30_subjval_s{s}")]),
    (r"ntu2p_jitflow/subjval/ihpre/s" + S, [
        (r"^PL", "ntu2p_ihpre_subjval_PL_s{s}_10000"), (r"^P", "ntu2p_ihpre_subjval_P_s{s}_10000"),
        (r"^L", "ntu2p_ihpre_subjval_L_s{s}_10000")]),
    (r"ntu2p_jitflow/subjval/ihpre", [(r"^pre_base", "ntu2p_ihpre_base_s0_20000"), (r"^pre_large", "ntu2p_ihpre_large_s0_20000")]),
    (r"ntu2p_jitflow/subjval/labelclean_s" + S, [
        (r"^K1", "ntu2p_labelclean_subjval_K1_s{s}_10000"), (r"^K2", "ntu2p_labelclean_subjval_K2_s{s}_10000")]),
    (r"ntu2p_jitflow/subjval/personal_space_s" + S, [(r"^(PS|eval\.log|train\.log)", "ntu2p_personal_space_subjval_s{s}_3000")]),
    (r"ntu2p_jitflow/subjval/phase_gait_s" + S, [(r"^(PG|render)", "ntu2p_phase_gait_subjval_s{s}")]),
    (r"ntu2p_jitflow/subjval/phase_gait_(?P<v>v2|v3|v4a|v4b)_s" + S, [(r"^PG", "ntu2p_phase_gait_{v}_subjval_s{s}")]),
    (r"ntu2p_jitflow/subjval/root_intent_s" + S, [
        (r"^(RI1-|train_K1)", "ntu2p_root_intent_K1_subjval_s{s}"), (r"^(RI6-|train_K6)", "ntu2p_root_intent_K6_subjval_s{s}")]),
    (r"ntu2p_jitflow/subjval/shortseq/s" + S, [(r"^S", "ntu2p_shortseq_subjval_S_s{s}_10000")]),
    (r"ntu2p_jitflow/subjval/turnstart_s" + S, [
        (r"^C", "ntu2p_turnstart_subjval_C_s{s}_10000"), (r"^T", "ntu2p_turnstart_subjval_T_s{s}_10000")]),
    (r"ntu2p_jitflow/original/bandflow_test", [
        (r"^BR_ode0(plan)?_s" + S, "ntu2p_bandflow_original_BR_s{s}_10000"),
        (r"^FD2_s" + S, "ntu2p_v2_A6-F-A5f0.05-A4-GH0.5-FD2_s{s}_10000")]),
    (r"ntu2p_jitflow/original/phase_gait_test", [(r"^(PG_ode0_s|s)" + S + r"[._]", "ntu2p_phase_gait_v4b_original_s{s}")]),
]

# ---- 不能归属到单个 run 的内容 -> 实验族（相对 LEGACY_RESULTS 的前缀，先匹配先得；None 表示取匹配到的名字）----
EXPERIMENT_PREFIXES = [
    (r"ntu2p_jitflow/subjval/(bandflow_)", "bandflow"), (r"ntu2p_jitflow/subjval/(rep10000_)", "jitflow-rep10000"),
    (r"ntu2p_jitflow/subjval/(footloss)", "footloss"), (r"ntu2p_jitflow/subjval/(fullband)", "fullband"),
    (r"ntu2p_jitflow/subjval/(jointgraph|g1_)", "jointgraph"), (r"ntu2p_jitflow/subjval/(partgraph|f13_)", "partgraph"),
    (r"ntu2p_jitflow/subjval/(legx)", "legx"), (r"ntu2p_jitflow/subjval/(gaitjoint2)", "gaitjoint2"),
    (r"ntu2p_jitflow/subjval/(gaitjoint_)", "gaitjoint"), (r"ntu2p_jitflow/subjval/(gait_l2sweep)", "gait-l2sweep"),
    (r"ntu2p_jitflow/subjval/(ihpre)", "ihpre"), (r"ntu2p_jitflow/subjval/(labelclean)", "labelclean"),
    (r"ntu2p_jitflow/subjval/(personal_space)", "personal-space"), (r"ntu2p_jitflow/subjval/(phase_gait)", "phase-gait"),
    (r"ntu2p_jitflow/subjval/(root_intent)", "root-intent"), (r"ntu2p_jitflow/subjval/(shortseq)", "shortseq"),
    (r"ntu2p_jitflow/subjval/(turnstart)", "turnstart"),
    (r"ntu2p_jitflow/original/(bandflow_test)", "bandflow-original-test"),
    (r"ntu2p_jitflow/original/(phase_gait_test)", "phase-gait-v4b-original-test"),
    (r"ntu2p_jitflow/(root_direction_diag)", "root-direction-diag"),
    (r"ntu2p_bandflow/([a-z_]+_page)", None),
    (r"ntu2p_bandflow/(review_s0|diag|oracle_train\.json)", "bandflow-review-diag"),
    (r"ntu2p_bandflow/(work_summary)", "work-summary"),
    (r"ntu2p_gait/", "foot-planner"),
    (r"ntu2p_fid/", "fid-evaluation"),
    # 兜底：旧驱动今后新写的其它结果目录，以第一层目录名为实验族。
    (r"(?:ntu2p_jitflow/(?:subjval|original)/)?([A-Za-z0-9_]+)", None),
]

# ---- 数据（相对 LEGACY_RESULTS 的目录 -> 新目录）----
DATA_MOVES = OrderedDict(
    [
        ("ntu2p_xyz_seq_cache_subjval", CACHE_SUBJVAL),
        ("ntu2p_xyz_seq_cache", CACHE_ORIGINAL),
        ("ntu2p_short_seq_cache_subjval", CACHE_SHORT_SUBJVAL),
        ("ntu2p_interhuman_xyz_cache", CACHE_INTERHUMAN),
        ("ntu2p_diffusion_o10_p50_phase0_gates", "data/manifests/original"),
        ("ntu2p_subjval", "data/manifests/subjval"),
        ("ntu2p_retrieval_bank", RETRIEVAL_BANK_DIR),
    ]
)


def today():
    return datetime.now().strftime("%Y%m%d")


class LegacyAmbiguousError(ValueError):
    """旧目录下的内容迁到了多个新位置（多个 run 的 eval/ 与实验目录），不能整体解析为一个目录。"""


def _is_legacy(text):
    return text in LEGACY_ROOTS or text.startswith((LEGACY_SAVE + "/", LEGACY_RESULTS + "/"))


def _steps_suffix(steps):
    steps = int(steps)
    return "{}k".format(steps // 1000) if steps % 1000 == 0 and steps >= 1000 else "{}step".format(steps)


def _slug(text):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", text).strip("-")


def parse_legacy_run(legacy_name):
    """旧 run 目录名 -> (实验-配置, 划分, 种子, 参照日期或 None)；不认识返回 None。"""
    for pattern, build in RUN_RULES:
        m = re.fullmatch(pattern, legacy_name)
        if m:
            config, split = build(m.groupdict())
            date = next((d for p, d in REFERENCE_DATES.items() if re.fullmatch(p, legacy_name)), None)
            return config, split, int(m["s"]), date
    return None


def _parse_unknown_run(legacy_name):
    """规则外的旧名 ntu2p_<配置>[_<划分>]_s<种子>[_<步数>][_<后缀>] -> (配置, 划分, 种子, 步数)；后缀（如 _grpo1500）并入配置。"""
    # 贪婪匹配取最后一个 _s<种子>：配置代号里可能有 s2_5 这类片段
    m = re.fullmatch(r"(.+)_s(\d+)(?:_(\d+))?((?:_[A-Za-z][^/]*)?)", legacy_name)
    config, seed, steps, tail = (m.group(1), int(m.group(2)), m.group(3), m.group(4)) if m else (legacy_name, 0, None, "")
    lowered = legacy_name.lower()
    split = "interhuman" if "ihpre_base" in lowered or "ihpre_large" in lowered else ("subjval" if "subj" in lowered else "original")
    # 公共前缀 ntu2p_ 与划分名已在目录名别处体现，不再重复进配置
    tokens = [t for t in re.sub(r"^ntu2p_", "", config).split("_") + tail.split("_") if t and t not in ("subjval", "original")]
    return _slug("-".join(tokens)), split, seed, steps


def _version_config(config, split, steps, root):
    """同配置、同划分的已有 run（任一种子）记录的步数与本次不同，说明是另一个版本：加步数区分后缀，不写进旧版本的名下。"""
    if steps is None:
        return config
    name = re.compile(r"\d{8}_" + re.escape(config) + "_" + re.escape(split) + r"_s\d+")
    for path in glob.glob(os.path.join(root, RUNS_DIR, "*_{}_{}_s*".format(glob.escape(config), split))):
        recorded = _recorded_steps(path) if name.fullmatch(os.path.basename(path)) else None
        if recorded is not None and int(recorded) != int(steps):
            return "{}-{}".format(config, _steps_suffix(steps))
    return config


def _recorded_steps(run):
    try:
        with open(os.path.join(str(run), "train", "args.json")) as f:
            return json.load(f).get("num_steps")
    except (OSError, ValueError):
        return None


def run_name(date, config, split, seed):
    return "{}_{}_{}_s{}".format(date, config, split, int(seed))


def find_run(config, split, seed, root="."):
    """按 实验-配置/划分/种子 找已有 run（不看日期）；有多个时取日期最新的。"""
    pattern = os.path.join(root, RUNS_DIR, "*_{}_{}_s{}".format(glob.escape(config), split, int(seed)))
    matches = sorted(p for p in glob.glob(pattern) if re.fullmatch(r"\d{8}", os.path.basename(p)[:8]))
    return Path(os.path.relpath(matches[-1], root)) if matches else None


def run_dir(config, split, seed, date=None, root="."):
    """已有同名 run 则返回它（同一 run 的训练、续训与评价反复调用），否则为 runs/<日期>_<配置>_<划分>_s<种子>（日期默认今天）。

    不会把新版本写进已有 run：训练入口用 refuse_existing_run 核对已有 args.json，配置不同即拒绝；训练新版本请在配置后加区分后缀。
    """
    found = find_run(config, split, seed, root)
    return found if found is not None else Path(RUNS_DIR) / run_name(date or today(), config, split, seed)


# 旧名 -> 新 run 目录，进程内只算一次：日期取首次解析的那天，跨午夜后同一旧路径不会落到两个 run
_legacy_runs = {}


def legacy_run_dir(legacy_name, root="."):
    """旧 run 名 -> runs/ 下的目录（已有则复用，不建目录）。

    规则内的名字丢弃步数；同配置已有 run 记录了不同步数时，加步数区分后缀而不是写进旧版本的 run。
    参照权重的原训练日期只用于迁移时命名已有 run；表外的新 run（新种子、新版本）一律取首次解析当天。
    """
    key = (legacy_name, os.path.abspath(root))
    if key in _legacy_runs:
        return _legacy_runs[key]
    parsed = parse_legacy_run(legacy_name)
    if parsed is None:
        config, split, seed, steps = _parse_unknown_run(legacy_name)
    else:
        config, split, seed, _ = parsed
        match = re.search(r"_(\d+)$", legacy_name)
        steps = match.group(1) if match else None
    config = _version_config(config, split, steps, root)
    found = find_run(config, split, seed, root)
    target = found if found is not None else Path(RUNS_DIR) / run_name(today(), config, split, seed)
    _legacy_runs[key] = target
    return target


def _experiment_family(rel):
    for pattern, family in EXPERIMENT_PREFIXES:
        m = re.match(pattern, rel)
        if m:
            return family or m.group(1).replace("_", "-")
    return None


_experiment_dirs = {}


def experiment_dir(family, date=None, root="."):
    """实验族 -> experiments/<日期>_<族>（已有则复用）；新族的日期在进程内只取一次。"""
    key = (family, date, os.path.abspath(root))
    if key not in _experiment_dirs:
        matches = sorted(glob.glob(os.path.join(root, EXPERIMENTS_DIR, "*_" + glob.escape(family))))
        matches = [m for m in matches if re.fullmatch(r"\d{8}_" + re.escape(family), os.path.basename(m))]
        _experiment_dirs[key] = (Path(os.path.relpath(matches[-1], root)) if matches
                                 else Path(EXPERIMENTS_DIR) / "{}_{}".format(date or today(), family))
    return _experiment_dirs[key]


def eval_run_target(rel, legacy_runs=None, root="."):
    """评价文件（相对 LEGACY_RESULTS）-> (旧 run 名, runs/<run>/{eval,logs}/<组>/<文件>)；不归单个 run 返回 None。

    legacy_runs：旧 run 名 -> 新 run 目录（迁移时传入，迁移后为 None 则按名字规则在 runs/ 下查找）。
    """
    directory, filename = os.path.split(rel)
    for group_pattern, rules in EVAL_GROUPS:
        gm = re.fullmatch(group_pattern, directory)
        if not gm:
            continue
        for file_pattern, template in rules:
            fm = re.search(file_pattern, filename)
            if not fm:
                continue
            fields = dict(gm.groupdict())
            fields.update({k: v for k, v in fm.groupdict().items() if v is not None})
            try:
                legacy = template.format(**fields)
            except KeyError:
                return None
            target_run = legacy_runs[legacy] if legacy_runs is not None else legacy_run_dir(legacy, root)
            group_tag = directory.replace("ntu2p_jitflow/", "").replace("/", "_")
            # 驱动打印的标准输出归 logs/，评价 json、数组归 eval/。
            sub = "logs" if filename.endswith(".log") else "eval"
            return legacy, Path(target_run) / sub / group_tag / filename
    return None


def experiment_relpath(rel):
    """去掉旧的 ntu2p_jitflow/、ntu2p_bandflow/ 等公共前缀，保留其下原有层级，便于对照历史文档。"""
    return re.sub(r"^ntu2p_(jitflow|bandflow|gait|fid)/", "", rel)


_regennet_prefixes = None


def resolve_regennet_legacy(path):
    """ReGenNet 的旧绝对路径（.../ReGenNet/save|results/...）按其映射表解析到新位置；不在表中则原样返回。"""
    global _regennet_prefixes
    text = os.path.normpath(str(path))
    rel = os.path.relpath(text, REGENNET_ROOT)
    if _regennet_prefixes is None:
        import csv
        with open(REGENNET_MAPPING, encoding="utf-8") as f:
            rows = [(r["old_path"], r["suggested_new_path"]) for r in csv.DictReader(f)]
        _regennet_prefixes = sorted(rows, key=lambda item: len(item[0]), reverse=True)
    for old, new in _regennet_prefixes:
        if (old.endswith("/") and (rel == old.rstrip("/") or rel.startswith(old))) or rel == old:
            return Path(REGENNET_ROOT) / (new.rstrip("/") + rel[len(old.rstrip("/")):])
    return Path(path)


_tables = None


def _load():
    """(映射：精确文件, 映射：目录前缀按长度降序, 整体平移的旧祖先目录 -> 新位置, 内容分散到多处的旧祖先目录集合)。"""
    global _tables
    if _tables is None:
        exact, prefixes, counts = {}, [], {}
        with open(_REPO / MAPPING_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                old, new = row["old"].rstrip("/"), row["new"].rstrip("/")
                (prefixes.append((old, new)) if row["kind"] in ("run", "data") else exact.__setitem__(old, new))
                parts = old.split("/")
                for depth in range(1, len(parts)):
                    ancestor = "/".join(parts[:depth])
                    suffix = old[len(ancestor):]
                    counts.setdefault(ancestor, Counter())[new[:-len(suffix)] if new.endswith(suffix) else None] += 1
        moved = {a: next(iter(c)) for a, c in counts.items() if len(c) == 1 and None not in c}
        split = {a for a in counts if a not in moved}
        _tables = (exact, sorted(prefixes, key=lambda item: len(item[0]), reverse=True), moved, split)
    return _tables


def _is_split_dir(text):
    """整体解析不了的旧目录：两个根、迁移时内容分散到多处的目录、按文件分流到各 run 的评价组目录。"""
    if text in LEGACY_ROOTS or text in _load()[3]:
        return True
    if text.startswith(LEGACY_RESULTS + "/"):
        rel = text[len(LEGACY_RESULTS) + 1:]
        return any(re.fullmatch(pattern, rel) for pattern, _ in EVAL_GROUPS)
    return False


def _rule_target(text, root):
    """映射表外的旧路径按迁移规则落位（与迁移时同一套规则，新文件与同组旧文件放在一起）。"""
    if text.startswith(LEGACY_SAVE + "/"):
        head, _, tail = text[len(LEGACY_SAVE) + 1:].partition("/")
        train = legacy_run_dir(head, root) / "train"
        return train / tail if tail else train
    rel = text[len(LEGACY_RESULTS) + 1:]
    for old, new in DATA_MOVES.items():
        if rel == old or rel.startswith(old + "/"):
            return Path(new + rel[len(old):])
    target = eval_run_target(rel, root=root)
    if target is not None:
        return target[1]
    family = _experiment_family(rel)
    if family is not None:
        return experiment_dir(family, root=root) / experiment_relpath(rel)
    return Path(EXPERIMENTS_DIR) / rel


def resolve_legacy(path, root="."):
    """把 save/forecasting/ntu120_label/... 或 results/forecasting/ntu120_label/... 解析到新位置；其它路径原样返回。

    先查迁移映射表，表外的新路径再按迁移规则落位。内容迁到多个新位置的旧目录（两个根、多个 run 共用的评价目录等）
    整体解析时抛 LegacyAmbiguousError：应先拼出完整旧路径再解析（`legacy_join`、`LegacyPath(目录) / 名称`、`legacy_glob`）。
    """
    text = os.path.normpath(str(path))
    if text.startswith((REGENNET_ROOT + "/save/", REGENNET_ROOT + "/results/")):
        return resolve_regennet_legacy(text)
    absolute = os.path.isabs(text)
    if absolute:
        text = os.path.relpath(text, os.path.abspath(root)) if text.startswith(os.path.abspath(root) + os.sep) else text
    if not _is_legacy(text):
        return Path(path)
    exact, prefixes, moved, _ = _load()
    if text in exact:
        return Path(exact[text])
    for old, new in prefixes:
        if text == old or text.startswith(old + "/"):
            return Path(new + text[len(old):])
    if _is_split_dir(text):
        raise LegacyAmbiguousError("{} 下的内容迁到了多个新位置，不能整体解析；请拼出完整旧路径后再解析".format(path))
    parts = text.split("/")
    for depth in range(len(parts), 0, -1):
        ancestor = "/".join(parts[:depth])
        if ancestor in moved:
            return Path(moved[ancestor] + text[len(ancestor):])
    return _rule_target(text, root)


def canonical_path(path):
    """解析旧路径并统一成相对仓库根的规范形式，用于比较迁移前后记录的路径。"""
    if path is None:
        return None
    resolved = os.path.normpath(str(resolve_legacy(path)))
    repo = str(_REPO)
    return os.path.relpath(resolved, repo) if os.path.isabs(resolved) and resolved.startswith(repo + os.sep) else resolved


def same_path(a, b):
    """迁移前后写法不同但指向同一文件的两个路径视为相同（如数组里记录的旧 manifest 与新默认值）。"""
    return canonical_path(a) == canonical_path(b)


def legacy_text(path):
    """路径的旧写法：LegacyStr、LegacyPath 取其 legacy_text，其它原样。LegacyStr 经 os.path.join、Path 拼接或 str()
    会变回普通 str、丢掉旧写法，所以在分散目录下拼子路径要先取旧写法再拼（或直接用 legacy_join）。"""
    return getattr(path, "legacy_text", None) or str(path)


def legacy_join(root, *parts):
    """旧目录拼接后再解析；root 可以是整体不可解析的旧目录，也可以是新路径。"""
    return str(resolve_legacy(os.path.join(legacy_text(root), *map(str, parts))))


class LegacyStr(str):
    """整体不可解析的旧目录：取值为它按迁移规则的落位处（直接拿来建目录、写文件不会重建旧目录），
    legacy_text 保留旧写法，legacy_join、legacy_glob、LegacyPath 据此逐个文件解析。"""

    def __new__(cls, value, legacy_text=None):
        obj = str.__new__(cls, value)
        obj.legacy_text = legacy_text if legacy_text is not None else str(value)
        return obj


def _ambiguous_dir(text):
    """整体不可解析的旧目录 -> LegacyStr；两个根没有单一落位处，原样返回旧写法。"""
    return text if text in LEGACY_ROOTS else LegacyStr(str(_rule_target(text, ".")), text)


def _group_tag(rel):
    """评价组目录（相对 LEGACY_RESULTS）在 runs/<run>/{eval,logs}/ 下的子目录名，与 eval_run_target 一致。"""
    return rel.replace("ntu2p_jitflow/", "").replace("/", "_")


def legacy_listdir(root):
    """旧目录下的条目名：对照表里迁走的旧名、该目录按规则落位处已有的条目，评价组目录再加各 run 里该组的新文件。"""
    text = os.path.normpath(legacy_text(root))
    if not _is_legacy(text):
        return sorted(os.listdir(text))
    exact, prefixes, _, _ = _load()
    prefix = text + "/"
    names = {old[len(prefix):].split("/")[0] for old in list(exact) + [o for o, _ in prefixes] if old.startswith(prefix)}
    try:
        location = str(resolve_legacy(text))
    except LegacyAmbiguousError:
        location = None if text in LEGACY_ROOTS else str(_rule_target(text, "."))
    if location and os.path.isdir(location):
        names.update(os.listdir(location))
    rel = text[len(LEGACY_RESULTS) + 1:] if text.startswith(LEGACY_RESULTS + "/") else None
    if rel is not None and any(re.fullmatch(pattern, rel) for pattern, _ in EVAL_GROUPS):
        for sub in ("eval", "logs"):
            names.update(os.path.basename(f) for f in glob.glob(os.path.join(RUNS_DIR, "*", sub, glob.escape(_group_tag(rel)), "*")))
    return sorted(n for n in names if n)


def legacy_glob(root, pattern):
    """旧目录下按名字模式找条目（不跨子目录），返回已存在条目的新路径；整体不可解析的子目录返回 LegacyStr。"""
    text = os.path.normpath(legacy_text(root))
    if not _is_legacy(text):
        return sorted(glob.glob(os.path.join(text, pattern)))
    found = []
    for name in legacy_listdir(text):
        if not fnmatch.fnmatch(name, pattern):
            continue
        try:
            path = legacy_join(text, name)
        except LegacyAmbiguousError:
            found.append(_ambiguous_dir(text + "/" + name))
            continue
        if os.path.exists(path):
            found.append(path)
    return sorted(found)


_IGNORED_RUN_ARGS = ("device",)


def _same_arg(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same_arg(x, y) for x, y in zip(a, b))
    if isinstance(a, str) and isinstance(b, str) and a != b:
        try:
            return same_path(a, b)
        except LegacyAmbiguousError:
            return False
    return a == b


def refuse_existing_run(save_dir, args, parser=None):
    """训练开始前调用，防止覆盖已有 run。

    - 已有 args.json 记录的步数对应的终点权重（`model<步数>.pt` 或 `ema/` 下）已存在：这个 run 已训完，拒绝重训。
    - 本次命令行配置与 args.json 不同：会把另一个版本写进已有 run，拒绝。只比较本次命令行里的参数（训练中追加进
      args.json 的统计量不比）；路径按迁移前后的同一文件比较；记录里没有的参数（记录早于该选项加入），取值等于
      parser 的默认值即视为相同。
    - 配置相同且未训完：视为重跑同一 run（如中断后从头重训），允许；上次尝试的 train_log.jsonl 改名留存，不与本次混在一起。
    """
    save_dir = str(save_dir)
    path = os.path.join(save_dir, "args.json")
    if not os.path.exists(path):
        return
    with open(path) as f:
        recorded = json.load(f)
    steps = recorded.get("num_steps")
    if steps is not None and any(os.path.exists(os.path.join(save_dir, sub, "model{:09d}.pt".format(int(steps)))) for sub in ("", "ema")):
        raise FileExistsError("{} 已训完（存在 {} 步的终点权重），重训会覆盖它；训练新版本请用 run_dir() 并在配置后加区分后缀"
                              .format(save_dir, steps))

    def same(key, value):
        if key in recorded:
            return _same_arg(recorded[key], value)
        return parser is not None and _same_arg(parser.get_default(key), value)

    differs = sorted(k for k, v in vars(args).items() if k not in _IGNORED_RUN_ARGS and not same(k, v))
    if differs:
        raise FileExistsError("{} 已有另一配置的训练记录（不同项：{}），不能覆盖；训练新版本请用 run_dir() 并在配置后加区分后缀"
                              .format(save_dir, ", ".join(differs[:8])))
    log = os.path.join(save_dir, "train_log.jsonl")
    if os.path.exists(log):
        os.rename(log, "{}.interrupted-{}".format(log, datetime.now().strftime("%Y%m%d-%H%M%S")))


def _legacy_arg(value, root):
    """命令行值是否为旧路径：本仓库的相对或绝对旧路径，或 ReGenNet 的旧绝对路径。"""
    text = os.path.normpath(value)
    if text.startswith((REGENNET_ROOT + "/save/", REGENNET_ROOT + "/results/")):
        return True
    absolute_root = os.path.abspath(root)
    if os.path.isabs(text) and text.startswith(absolute_root + os.sep):
        text = os.path.relpath(text, absolute_root)
    return _is_legacy(text)


def _resolve_arg(value, root):
    try:
        resolved = resolve_legacy(value, root)
    except LegacyAmbiguousError:
        text = os.path.normpath(value)
        absolute_root = os.path.abspath(root)
        if os.path.isabs(text) and text.startswith(absolute_root + os.sep):
            text = os.path.relpath(text, absolute_root)
        return _ambiguous_dir(text)  # 由使用处拼出完整路径后再解析；直接写文件则落到按规则的位置
    return str(resolved)


def resolve_legacy_args(args, root="."):
    """argparse 结果里所有旧式路径字符串就地解析到新位置，使历史文档里的命令无需改写。"""
    for key, value in vars(args).items():
        if isinstance(value, str) and _legacy_arg(value, root):
            setattr(args, key, _resolve_arg(value, root))
        elif isinstance(value, list) and any(isinstance(v, str) and _legacy_arg(v, root) for v in value):
            setattr(args, key, [_resolve_arg(v, root) if isinstance(v, str) and _legacy_arg(v, root) else v for v in value])
    return args


class LegacyPath(os.PathLike):
    """旧驱动用 `BASE / "a" / "b"` 拼路径；累积到真正使用时再解析，属性与方法转交给解析后的 Path。"""

    def __init__(self, text):
        self.legacy_text = getattr(text, "legacy_text", None) or str(text)

    def __truediv__(self, other):
        return LegacyPath(self.legacy_text + "/" + str(other))

    def joinpath(self, *parts):
        return LegacyPath("/".join([self.legacy_text] + [str(p) for p in parts]))

    def resolve_path(self):
        target = resolve_legacy(self.legacy_text)
        # 归到 run 的评价、日志文件：其父目录在旧驱动看来是"已建好的结果目录"（驱动常在训练前就打开日志），这里补建。
        # 只读的存在性检查走 exists()，不经过这里，不会造出空 run。
        if len(target.parts) > 3 and target.parts[0] == RUNS_DIR and target.parts[2] in ("eval", "logs") and target.suffix:
            target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def exists(self):
        try:
            return resolve_legacy(self.legacy_text).exists()
        except LegacyAmbiguousError:
            return bool(legacy_listdir(self.legacy_text))  # 分散目录：其下有已迁或新写入的条目才算存在

    def mkdir(self, parents=False, exist_ok=False):
        """分散目录在其按规则落位处建目录（其下的新文件放在那里）；迁走的旧文件父目录本就存在。"""
        try:
            target = resolve_legacy(self.legacy_text)
        except LegacyAmbiguousError:
            if os.path.normpath(self.legacy_text) in LEGACY_ROOTS:
                raise
            target = _rule_target(os.path.normpath(self.legacy_text), ".")
        target.mkdir(parents=parents, exist_ok=exist_ok)

    def __fspath__(self):
        return str(self.resolve_path())

    def __str__(self):
        return self.__fspath__()

    def __repr__(self):
        return "LegacyPath({!r})".format(self.legacy_text)

    def __getattr__(self, name):
        return getattr(self.resolve_path(), name)


LEGACY_SAVE_ROOT = LegacyPath(LEGACY_SAVE)
LEGACY_RESULTS_ROOT = LegacyPath(LEGACY_RESULTS)
