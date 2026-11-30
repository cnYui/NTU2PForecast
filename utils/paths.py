"""项目目录约定与旧路径解析。

- data/：本项目生成的只读输入（manifest、缓存）；dataset/、body_models/ 是外部原始数据的软链接。
- runs/<YYYYMMDD>_<实验-配置>_<划分>_s<种子>/：每次训练一个文件夹，train/ 为训练脚本的 --save_dir，
  eval/ 为该 run 的评价，logs/ 为驱动打印的标准输出，README.md 说明来历。
- experiments/<YYYYMMDD>_<实验族>/：跨多个 run 的汇总、对比、诊断与说明页。

2026-11-30 前的产物在 save/forecasting/ntu120_label 与 results/forecasting/ntu120_label 下，历史文档与旧驱动仍写
这些路径；`resolve_legacy` 用迁移时同一套规则把它们解析到新位置，使旧命令、旧驱动无需逐行改写即可继续使用。
迁移记录见 docs/ai/context/20261130-094625-workspace-reorganization-design-and-plan.md。
"""

import glob
import os
import re
from collections import OrderedDict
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
RETRIEVAL_BANK_DIR = "data/caches/retrieval_bank"

LEGACY_SAVE = "save/forecasting/ntu120_label"
LEGACY_RESULTS = "results/forecasting/ntu120_label"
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


def parse_legacy_run(legacy_name):
    """旧 run 目录名 -> (实验-配置, 划分, 种子, 参照日期或 None)；不认识返回 None。"""
    for pattern, build in RUN_RULES:
        m = re.fullmatch(pattern, legacy_name)
        if m:
            config, split = build(m.groupdict())
            date = next((d for p, d in REFERENCE_DATES.items() if re.fullmatch(p, legacy_name)), None)
            return config, split, int(m["s"]), date
    return None


def run_name(date, config, split, seed):
    return "{}_{}_{}_s{}".format(date, config, split, int(seed))


def find_run(config, split, seed, root="."):
    """按 实验-配置/划分/种子 找已有 run（不看日期）；有多个时取日期最新的。"""
    pattern = os.path.join(root, RUNS_DIR, "*_{}_{}_s{}".format(glob.escape(config), split, int(seed)))
    matches = sorted(p for p in glob.glob(pattern) if re.fullmatch(r"\d{8}", os.path.basename(p)[:8]))
    return Path(os.path.relpath(matches[-1], root)) if matches else None


def run_dir(config, split, seed, date=None, root="."):
    """已有同名 run 则复用，否则新建 runs/<日期>_<配置>_<划分>_s<种子>（日期默认今天）。"""
    found = find_run(config, split, seed, root)
    return found if found is not None else Path(RUNS_DIR) / run_name(date or today(), config, split, seed)


def legacy_run_dir(legacy_name, root="."):
    parsed = parse_legacy_run(legacy_name)
    if parsed is None:
        # 不认识的旧名字：保留原名作配置，划分记为 legacy，保证不丢、不撞名。
        return run_dir(legacy_name.replace("_", "-"), "legacy", 0, root=root)
    config, split, seed, date = parsed
    return run_dir(config, split, seed, date=date, root=root)


def _experiment_family(rel):
    for pattern, family in EXPERIMENT_PREFIXES:
        m = re.match(pattern, rel)
        if m:
            return family or m.group(1).replace("_", "-")
    return None


def experiment_dir(family, date=None, root="."):
    matches = sorted(glob.glob(os.path.join(root, EXPERIMENTS_DIR, "*_" + glob.escape(family))))
    matches = [m for m in matches if re.fullmatch(r"\d{8}_" + re.escape(family), os.path.basename(m))]
    return Path(os.path.relpath(matches[-1], root)) if matches else Path(EXPERIMENTS_DIR) / "{}_{}".format(date or today(), family)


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


def resolve_legacy(path, root="."):
    """把 save/forecasting/ntu120_label/... 或 results/forecasting/ntu120_label/... 解析到新位置；其它路径原样返回。"""
    text = os.path.normpath(str(path))
    if text.startswith((REGENNET_ROOT + "/save/", REGENNET_ROOT + "/results/")):
        return resolve_regennet_legacy(text)
    if os.path.isabs(text):
        text = os.path.relpath(text, os.path.abspath(root)) if text.startswith(os.path.abspath(root)) else text
    if text == LEGACY_SAVE or text.startswith(LEGACY_SAVE + "/"):
        rest = text[len(LEGACY_SAVE) + 1:]
        if not rest:
            return Path(RUNS_DIR)
        head, _, tail = rest.partition("/")
        train = legacy_run_dir(head, root) / "train"
        return train / tail if tail else train
    if text == LEGACY_RESULTS or text.startswith(LEGACY_RESULTS + "/"):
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
    return Path(path)


def resolve_legacy_args(args, root="."):
    """argparse 结果里所有旧式路径字符串就地解析到新位置，使历史文档里的命令无需改写。"""
    for key, value in vars(args).items():
        if isinstance(value, str) and (value.startswith(LEGACY_SAVE) or value.startswith(LEGACY_RESULTS)):
            setattr(args, key, str(resolve_legacy(value, root)))
        elif isinstance(value, list) and any(isinstance(v, str) and v.startswith((LEGACY_SAVE, LEGACY_RESULTS)) for v in value):
            setattr(args, key, [str(resolve_legacy(v, root)) if isinstance(v, str) else v for v in value])
    return args


class LegacyPath(os.PathLike):
    """旧驱动用 `BASE / "a" / "b"` 拼路径；累积到真正使用时再解析，属性与方法转交给解析后的 Path。"""

    def __init__(self, text):
        self._text = str(text)

    def __truediv__(self, other):
        return LegacyPath(self._text + "/" + str(other))

    def resolve_path(self):
        target = resolve_legacy(self._text)
        # 归到 run 的评价文件，其父目录在旧驱动看来是"已建好的评价目录"，这里补建；权重等 train/ 路径不建，避免解析即造空 run。
        if len(target.parts) > 3 and target.parts[0] == RUNS_DIR and target.parts[2] in ("eval", "logs") and target.suffix:
            target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def __fspath__(self):
        return str(self.resolve_path())

    def __str__(self):
        return self.__fspath__()

    def __repr__(self):
        return "LegacyPath({!r} -> {!r})".format(self._text, str(resolve_legacy(self._text)))

    def __getattr__(self, name):
        return getattr(self.resolve_path(), name)


LEGACY_SAVE_ROOT = LegacyPath(LEGACY_SAVE)
LEGACY_RESULTS_ROOT = LegacyPath(LEGACY_RESULTS)
