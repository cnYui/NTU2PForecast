"""起步类型判定：训练时的转向起步过采样与 H-val 分组评价共用同一口径。

设计与预登记：docs/ai/context/20261129-104700-ntu2p-turn-start-sampling-design-and-preregistration.md。
"""

from collections import OrderedDict

import torch

from utils.ntu2p_canonical import canonical_frame, to_canonical

PELVIS = 0
L_HIP, R_HIP = 1, 2
ANKLES, TOES = (7, 8), (10, 11)
FPS = 20.0
MOVE_M = 0.5  # 与走向诊断一致：50 帧末骨盆水平位移
STILL_MPS = 0.15  # 观测最后 3 个帧间隔的骨盆水平速度
TURN_DEG = 45.0


def start_flags(window, obs_len=10):
    """window [B,T,2,55,3]（观测在前，末帧即预测末帧）-> 各人 [B,2] 的判定量。

    只用观测与末帧，所以 T 可以只含这些帧。朝向取观测末帧髋连线的水平法向，用脚尖相对踝的方向定正负：
    只看髋分不出前后，只看脚尖会受外八字影响。
    """
    window = window.double()
    canon = to_canonical(window, canonical_frame(window[:, :obs_len], ab_fallback="camera_x"))
    root = canon[:, :, :, PELVIS][..., [0, 2]]  # 规范系 +Y 向上，取水平分量
    last = obs_len - 1
    disp = root[:, -1] - root[:, last]
    speed = (root[:, last] - root[:, last - 3]).norm(dim=-1) / 3.0 * FPS
    pose = canon[:, last]
    hips = (pose[:, :, R_HIP] - pose[:, :, L_HIP])[..., [0, 2]]
    facing = torch.stack((-hips[..., 1], hips[..., 0]), dim=-1)
    toes = sum(pose[:, :, toe] - pose[:, :, ankle] for ankle, toe in zip(ANKLES, TOES))[..., [0, 2]]
    facing = torch.where((facing * toes).sum(dim=-1, keepdim=True) >= 0, facing, -facing)
    cos = (disp * facing).sum(dim=-1) / (disp.norm(dim=-1) * facing.norm(dim=-1)).clamp_min(1e-9)
    moving = disp.norm(dim=-1) >= MOVE_M
    still = speed < STILL_MPS
    turned = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0))) > TURN_DEG
    return OrderedDict(
        [
            ("moving", moving),
            ("walking", moving & ~still),
            ("facing_start", moving & still & ~turned),
            ("turn_start", moving & still & turned),
            ("displacement", disp),
            ("still", still),
            ("facing", facing),
        ]
    )


def turn_start_windows(cache, obs_len=10, pred_len=50, chunk=4096):
    """缓存里至少一人为转向起步的全部窗口，返回 [N,2]（seq_index, start），按序列、起点升序。

    在 CPU 上算：阈值附近的判定在 CPU / GPU 间可能有舍入差异，固定设备才能让各次训练选到同一批窗口。
    """
    window_len = int(obs_len) + int(pred_len)
    xyz, offsets, lengths = cache.xyz.cpu(), cache.offsets_cpu, cache.lengths_cpu
    counts = lengths - window_len + 1
    seq_index = torch.repeat_interleave(torch.arange(len(cache), dtype=torch.long), counts)
    start = torch.cat([torch.arange(int(count), dtype=torch.long) for count in counts.tolist()])
    frames = torch.cat((torch.arange(int(obs_len)), torch.tensor([window_len - 1])))
    keep = []
    for begin in range(0, int(start.numel()), chunk):
        first = offsets[seq_index[begin : begin + chunk]] + start[begin : begin + chunk]
        keep.append(start_flags(xyz[first[:, None] + frames[None, :]], obs_len)["turn_start"].any(dim=1))
    keep = torch.cat(keep)
    return torch.stack((seq_index[keep], start[keep]), dim=1)
