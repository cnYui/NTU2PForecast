"""固定走错样本的只读排查：train 里起步情况相近的样本往哪边走。

计划（看结果前写定）：docs/ai/context/20261129-123905-ntu2p-stuck-direction-cases-diagnosis-plan.md。
只读 train 缓存与 H-val 导出数组，CPU，不训练、不改模型。
所有角度都相对"本人 -> 对方"的水平连线，因此 A、B 两个位次可以用同一套坐标描述。
"""

import json
from collections import OrderedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.font_manager import FontProperties

from data_loaders.forecasting.ntu2p_xyz_seq_cache import NTU2PXYZSeqCache
from scripts.diag_ntu2p_root_direction import ACTION_NAMES
from scripts.run_ntu2p_jitflow import BASE, PROTOCOLS
from utils.ntu2p_canonical import canonical_frame, to_canonical
from utils.ntu2p_turn_start import start_flags

SUB = BASE / "ntu2p_jitflow/subjval"
OUT = SUB / "turnstart_neighbors"
ZH_ACTIONS = {"carry together": "一起搬东西", "follow": "跟随", "support": "搀扶"}
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
STUCK = ((190, 1), (194, 1), (232, 1), (237, 0))  # (H-val 窗口序号, 位次 0=A 1=B)
OBS, WINDOW = 10, 60
POSE_FRAMES, BODY, K = (0, 4, 9), 22, 15
NEAR_DEG, NEAR_M, AGREE_DEG = 30.0, 0.3, 45.0
MIN_MOVERS, MIN_MOVERS_REFERENCE = 8, 5
AGREE, AGAINST = 0.60, 0.40
RUNS = tuple(("turnstart_s{}".format(seed), arm + "BR") for arm in "CT" for seed in range(3))
ORIGINAL = tuple(("footloss_s{}".format(seed), "BR") for seed in range(3))
SIGN = torch.tensor([1.0, -1.0], dtype=torch.float64).view(1, 2, 1)  # A 的连线沿 +x，B 沿 -x（整体转 180°）


def circ_diff(a, b):
    return (torch.remainder(a - b + 180.0, 360.0) - 180.0).abs()


def degrees(vector):
    return torch.rad2deg(torch.atan2(vector[..., 1], vector[..., 0]))


def circ_mean(values):
    radians = values * (3.141592653589793 / 180.0)
    sin, cos = torch.sin(radians).mean(), torch.cos(radians).mean()
    return float(torch.rad2deg(torch.atan2(sin, cos))), float(torch.sqrt(sin * sin + cos * cos))


def describe(window):
    """window [B,T,2,55,3]（前 10 帧为观测，末帧为预测末帧）-> 逐人 [B,2,...] 量。"""
    window = window.double()
    flags = start_flags(window, OBS)
    canon = to_canonical(window[:, :OBS], canonical_frame(window[:, :OBS], ab_fallback="camera_x"))
    root = canon[:, OBS - 1, :, 0][..., [0, 2]]
    return OrderedDict(
        [
            ("still", flags["still"]),
            ("moving", flags["moving"]),
            ("turn_start", flags["turn_start"]),
            ("offset", flags["displacement"] * SIGN),  # [B,2,2]：沿连线、垂直连线
            ("direction", degrees(flags["displacement"] * SIGN)),
            ("facing", degrees(flags["facing"] * SIGN)),
            ("distance", (root[:, 1] - root[:, 0]).norm(dim=-1)),
            ("pose", canon[:, list(POSE_FRAMES)][:, :, :, :BODY].float()),
        ]
    )


def train_table(cache):
    parts, actions, sequences, starts = [], [], [], []
    frames = list(range(OBS)) + [WINDOW - 1]
    for index in range(len(cache)):
        windows = cache.sequence(index).unfold(0, WINDOW, 1).permute(0, 4, 1, 2, 3)
        parts.append(describe(windows[:, frames]))
        count = int(windows.shape[0])
        actions.append(torch.full((count,), int(cache.actions[index]), dtype=torch.long))
        sequences.append(torch.full((count,), index, dtype=torch.long))
        starts.append(torch.arange(count))
    table = OrderedDict((key, torch.cat([part[key] for part in parts])) for key in parts[0])
    table.update(action=torch.cat(actions), sequence=torch.cat(sequences), start=torch.cat(starts))
    return table


def best_per_sequence(table, mask, score):
    """mask 内每条序列取 score 最小的窗口，按 score 升序返回窗口下标。"""
    index = torch.nonzero(mask).flatten()
    if index.numel() == 0:
        return index
    index = index[torch.argsort(score[index])]
    seen, keep = set(), []
    for i, sequence in zip(index.tolist(), table["sequence"][index].tolist()):
        if sequence not in seen:
            seen.add(sequence)
            keep.append(i)
    return torch.tensor(keep, dtype=torch.long)


def neighbours(table, query, window, person):
    base = (table["action"] == int(query["action"][window])) & table["still"][:, person]
    d_self = circ_diff(table["facing"][:, person], query["facing"][window, person])
    d_partner = circ_diff(table["facing"][:, 1 - person], query["facing"][window, 1 - person])
    d_dist = (table["distance"] - query["distance"][window]).abs()
    near = base & (d_self <= NEAR_DEG) & (d_partner <= NEAR_DEG) & (d_dist <= NEAR_M)
    geometric = best_per_sequence(table, near, d_self / NEAR_DEG + d_partner / NEAR_DEG + d_dist / NEAR_M)
    pose = (table["pose"] - query["pose"][window : window + 1]).norm(dim=-1).mean(dim=(1, 2, 3))
    return OrderedDict([("几何近邻", geometric), ("姿态近邻", best_per_sequence(table, base, pose)[:K])])


def verdict(stats):
    if stats["movers"] < MIN_MOVERS:
        return "样本不足"
    if stats["share_truth"] >= AGREE:
        return "线索指向真实走向，模型没用上"
    if stats["share_model"] >= AGREE and stats["share_truth"] < AGAINST:
        return "线索指向模型走向，该例偏离常见情况"
    return "分散或不明确"


def summarize(table, index, person, truth, model, facing):
    moving = table["moving"][index, person]
    direction = table["direction"][index, person][moving]
    share = lambda target: float((circ_diff(direction, target) <= AGREE_DEG).double().mean()) if direction.numel() else 0.0
    mean, length = circ_mean(direction) if direction.numel() else (float("nan"), float("nan"))
    stats = OrderedDict(
        [
            ("sequences", int(index.numel())),
            ("movers", int(moving.sum())),
            ("move_share", float(moving.double().mean()) if index.numel() else 0.0),
            ("share_truth", share(truth)),
            ("share_model", share(model)),
            ("share_own_facing", share(facing)),
            ("mean_direction", mean),
            ("resultant_length", length),
            ("directions", [round(float(value), 1) for value in direction]),
        ]
    )
    stats["verdict"] = verdict(stats)
    return stats


def densest(direction):
    """邻居走向最密集处：取 45° 内同伴最多的邻居，返回其同伴的圆周均值。"""
    close = circ_diff(direction[:, None], direction[None, :]) <= AGREE_DEG
    return circ_mean(direction[close[int(close.sum(dim=1).argmax())]])[0]


def load_runs(runs):
    outputs = []
    for folder, name in runs:
        arrays = torch.load(str(SUB / folder / "{}_ode0_arrays.pt".format(name)))
        outputs.append(describe(torch.cat((arrays["obs_xyz"], arrays["methods"]["model"]), dim=1)))
    return outputs


def draw(table, query, results, runs, path):
    font = FontProperties(fname=FONT)
    fig, axes = plt.subplots(2, len(STUCK), figsize=(4.4 * len(STUCK), 10.0), sharex=True, sharey=True)
    for column, ((window, person), result) in enumerate(zip(STUCK, results)):
        for row, (kind, index) in enumerate(result["index"].items()):
            ax, stats = axes[row][column], result["stats"][kind]
            moving = table["moving"][index, person]
            for end, moved in zip(table["offset"][index, person].tolist(), moving.tolist()):
                if moved:
                    ax.plot([0, end[0]], [0, end[1]], color="#8A8F98", lw=1.0, alpha=0.7)
                ax.plot(*end, marker="o", ms=3.5, color="#8A8F98")
            for number, run in enumerate(runs):
                end = run["offset"][window, person].tolist()
                ax.plot([0, end[0]], [0, end[1]], color="#E5484D", lw=1.3, label="模型 6 次训练" if number == 0 else None)
            end = query["offset"][window, person].tolist()
            ax.plot([0, end[0]], [0, end[1]], color="black", lw=3.0, label="真实")
            angle = query["facing"][window, person] * (3.141592653589793 / 180.0)
            ax.annotate("", xy=(0.45 * float(torch.cos(angle)), 0.45 * float(torch.sin(angle))), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color="#2F6BFF", lw=2.0))
            ax.plot([float(query["distance"][window])], [0], marker="s", ms=9, color="#F5A524", linestyle="", label="对方位置")
            ax.plot([0], [0], marker="o", ms=8, color="black")
            ax.set_title("#{} {}（{}）· {}\n{}".format(window, "AB"[person], ZH_ACTIONS[ACTION_NAMES[int(query["action"][window])]],
                                                      kind, stats["verdict"]), fontproperties=font, fontsize=11)
            ax.text(0.02, 0.02, "邻居 {} 条序列，其中移动 {}\n45° 内：真实 {:.0%} · 模型 {:.0%} · 本人朝向 {:.0%}".format(
                stats["sequences"], stats["movers"], stats["share_truth"], stats["share_model"], stats["share_own_facing"]),
                transform=ax.transAxes, fontproperties=font, fontsize=9.5, va="bottom")
            ax.set_aspect("equal")
            ax.grid(alpha=0.25)
    axes[0][0].set_xlim(-1.6, 2.0)
    axes[0][0].set_ylim(-1.8, 1.6)
    handles, names = axes[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#8A8F98", marker="o", ms=4))
    names.append("train 相近样本的末位移")
    handles.append(plt.Line2D([], [], color="#2F6BFF"))
    names.append("本人观测末帧朝向")
    fig.legend(handles, names, prop=font, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("固定走错的 4 个人次：俯视，原点为本人，向右指向对方（单位米）", fontproperties=font, fontsize=14)
    fig.subplots_adjust(left=0.04, right=0.99, top=0.89, bottom=0.09, hspace=0.2, wspace=0.06)
    fig.savefig(str(path), dpi=110)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = PROTOCOLS["subjval"]
    cache = NTU2PXYZSeqCache.load(protocol["cache"], "train", manifest_path=protocol["manifest"], device="cpu")
    table = train_table(cache)
    # 与过采样实验同一判定：转向起步窗口数须一致。
    assert int(table["turn_start"].any(dim=1).sum()) == 3166
    arrays = torch.load(str(SUB / "turnstart_s0/CBR_ode0_arrays.pt"))
    query = describe(torch.cat((arrays["obs_xyz"], arrays["target_xyz"]), dim=1))
    query["action"] = arrays["actions"]
    runs, original = load_runs(RUNS), load_runs(ORIGINAL)
    predicted = torch.stack([run["direction"] for run in runs])  # [6,B,2]
    wrong = (circ_diff(predicted, query["direction"]) > AGREE_DEG).sum(dim=0)

    results = []
    for window, person in STUCK:
        assert bool(query["turn_start"][window, person]) and int(wrong[window, person]) == len(RUNS)
        model, spread = circ_mean(predicted[:, window, person])
        truth, facing = float(query["direction"][window, person]), float(query["facing"][window, person])
        index = neighbours(table, query, window, person)
        results.append(OrderedDict([
            ("window", window), ("person", "AB"[person]), ("action", ACTION_NAMES[int(query["action"][window])]),
            ("sample_id", arrays["meta"][window]["sample_id"]), ("truth", truth), ("model_mean", model),
            ("model_resultant_length", spread), ("own_facing", facing),
            ("partner_facing", float(query["facing"][window, 1 - person])), ("distance", float(query["distance"][window])),
            ("model_runs", [round(float(value), 1) for value in predicted[:, window, person]]),
            ("original_runs", [round(float(run["direction"][window, person]), 1) for run in original]),
            ("index", index),
            ("stats", OrderedDict((kind, summarize(table, value, person, truth, model, facing)) for kind, value in index.items())),
        ]))
    draw(table, query, results, runs, OUT / "stuck_cases_neighbours.png")

    reference = []
    for window, person in torch.nonzero(query["turn_start"]).tolist():
        index = neighbours(table, query, window, person)["姿态近邻"]
        direction = table["direction"][index, person][table["moving"][index, person]]
        guess = densest(direction) if direction.numel() >= MIN_MOVERS_REFERENCE else None
        reference.append(OrderedDict([
            ("window", window), ("person", "AB"[person]), ("action", ACTION_NAMES[int(query["action"][window])]),
            ("movers", int(direction.numel())), ("model_wrong_runs", int(wrong[window, person])),
            ("retrieval_wrong", None if guess is None else bool(circ_diff(torch.tensor(guess), query["direction"][window, person]) > AGREE_DEG)),
        ]))

    for result in results:
        for kind, value in result.pop("index").items():
            result["stats"][kind]["train_windows"] = [
                [cache.sample_ids[int(table["sequence"][i])], int(table["start"][i])] for i in value.tolist()]
    (OUT / "summary.json").write_text(json.dumps(OrderedDict([("stuck", results), ("reference", reference)]), ensure_ascii=False, indent=2))

    for result in results:
        print("#{window} {person} {action} {sample_id}：真实 {truth:.0f}°，模型均值 {model_mean:.0f}°（集中度 {model_resultant_length:.2f}），"
              "本人朝向 {own_facing:.0f}°，对方朝向 {partner_facing:.0f}°，距离 {distance:.2f} m".format(**result))
        print("   模型 6 次 {}；原 BR {}".format(result["model_runs"], result["original_runs"]))
        for kind, stats in result["stats"].items():
            print("   {}：序列 {sequences} 移动 {movers}（{move_share:.0%}）45° 内 真实 {share_truth:.0%} 模型 {share_model:.0%} 朝向 "
                  "{share_own_facing:.0%}；均值 {mean_direction:.0f}° R={resultant_length:.2f} -> {verdict}".format(kind, **stats))
            print("      走向 {}".format(sorted(stats["directions"])))
    judged = [row for row in reference if row["retrieval_wrong"] is not None]
    print("参照：转向起步 {} 人次，检索可判断 {}，检索走错 {}；同一批人次模型平均走错 {:.1f}（全部 {} 人次平均 {:.1f}）".format(
        len(reference), len(judged), sum(row["retrieval_wrong"] for row in judged),
        sum(row["model_wrong_runs"] for row in judged) / len(RUNS), len(reference),
        sum(row["model_wrong_runs"] for row in reference) / len(RUNS)))
    for row in reference:
        if row["model_wrong_runs"] or row["retrieval_wrong"]:
            print("   #{window} {person} {action}：模型错 {model_wrong_runs}/6，检索 {retrieval_wrong}（移动邻居 {movers}）".format(**row))


if __name__ == "__main__":
    main()
