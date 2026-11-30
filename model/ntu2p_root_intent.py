"""骨盆意图模块 RootIntent：两人联合预测未来骨盆水平轨迹与朝向（K 个联合模态），再把主体身体组装到该轨迹上。

设计与预登记：docs/ai/context/20261113-112125-ntu2p-root-intent-design-and-preregistration.md。
诊断显示主体的骨盆错误集中在"观测中还站着、之后才起步"的人，确定性读出把不确定的起步平均成慢慢挪；
这里用速度剖面（起步时刻/快慢）和两人联合模态表达走向，选择由学到的概率决定。
"""

import math
from collections import OrderedDict

import torch
from torch import nn

from model.ntu2p_phase_gait import dct_basis
from utils.ntu2p_canonical import PELVIS, canonical_frame, facing_direction, from_canonical, to_canonical

BODY = tuple(range(1, 22))
FEAT_DIM = 3 + 3 + 3 + 2 + 3 * len(BODY) + 3
NUM_ACTIONS = 26
HORIZ = (0, 2)  # 规范系 +Y 为上，水平面是 (x, z)
# camera_x 回退：双人重合时 A 的朝向不可靠，见 utils/ntu2p_canonical.canonical_frame。
FRAME_KWARGS = OrderedDict([("ab_fallback", "camera_x")])
# 正交 DCT 基每个值约 1/√50，从静止到步行 0.06 m/帧需要首阶系数约 0.4，乘 0.1 让网络输出保持 O(1)。
COEF_SCALE = 0.1

DEFAULT_CONFIG = OrderedDict([("modes", 6), ("width", 128), ("layers", 4), ("heads", 4), ("obs_len", 10), ("pred_len", 50),
                              ("vel_order", 8), ("yaw_order", 6)])


def _unit(value, eps=1e-8):
    return value / value.norm(dim=-1, keepdim=True).clamp_min(eps)


def wrap(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def yaw_of(direction):
    """规范系水平方向 [...,3] -> 朝向角；绕 +Y 旋转 θ 使该角增加 θ（见 rotate_y）。"""
    return torch.atan2(direction[..., 0], direction[..., 2])


def rotate_y(value, theta):
    """绕规范系 +Y 轴旋转：value [...,3]，theta 可广播到 value[...,0]。"""
    c, s = torch.cos(theta), torch.sin(theta)
    x, y, z = value[..., 0], value[..., 1], value[..., 2]
    return torch.stack((x * c + z * s, y, -x * s + z * c), dim=-1)


def facing_yaw(canon):
    """规范系人体 [...,55,3] -> 朝向角 [...]。"""
    flat = canon.reshape(-1, canon.shape[-2], 3)
    up = flat.new_tensor((0.0, 1.0, 0.0)).expand(flat.shape[0], 3)
    return yaw_of(_unit(facing_direction(flat, up))).view(canon.shape[:-2])


def scene_features(obs_c):
    """规范系观测 [B,T,2,55,3] -> 逐人逐帧特征 [B,T,2,FEAT_DIM]。"""
    pel = obs_c[..., PELVIS, :]
    rel = pel - pel[:, -1:]
    vel = torch.cat((torch.zeros_like(pel[:, :1]), pel[:, 1:] - pel[:, :-1]), dim=1)
    yaw = facing_yaw(obs_c)
    facing = torch.stack((torch.sin(yaw), torch.cos(yaw)), dim=-1)
    body = (obs_c[..., list(BODY), :] - pel.unsqueeze(-2)).flatten(-2)
    partner = pel.flip(2) - pel
    return torch.cat((pel, rel, vel, facing, body, partner), dim=-1)


class RootIntent(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = OrderedDict(DEFAULT_CONFIG)
        self.config.update(config or {})
        c = self.config
        width, k = int(c["width"]), int(c["modes"])
        self.per_person = 2 * int(c["vel_order"]) + int(c["yaw_order"])
        self.inp = nn.Linear(FEAT_DIM, width)
        self.time = nn.Parameter(torch.randn(int(c["obs_len"]), width) * 0.02)
        self.role = nn.Parameter(torch.randn(2, width) * 0.02)
        self.action = nn.Embedding(NUM_ACTIONS, width)
        layer = nn.TransformerEncoderLayer(width, int(c["heads"]), 4 * width, dropout=0.1, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, int(c["layers"]))
        self.trunk = nn.Sequential(nn.Linear(5 * width, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU())
        self.coef = nn.Linear(512, k * 2 * self.per_person)
        self.logit = nn.Linear(512, k)
        # 很小的随机初值：输出接近匀速外推，同时打破 K 个模态的对称（全零时 winner-takes-all 永远选第 0 个）。
        nn.init.normal_(self.coef.weight, std=1e-3)
        nn.init.zeros_(self.coef.bias)
        nn.init.zeros_(self.logit.weight)
        nn.init.zeros_(self.logit.bias)
        self.register_buffer("feat_mean", torch.zeros(FEAT_DIM))
        self.register_buffer("feat_std", torch.ones(FEAT_DIM))
        pred_len = int(c["pred_len"])
        self.register_buffer("vel_basis", dct_basis(pred_len, int(c["vel_order"])))
        self.register_buffer("yaw_basis", dct_basis(pred_len, int(c["yaw_order"])))

    def encode(self, obs_xyz):
        frame = canonical_frame(obs_xyz.float(), **FRAME_KWARGS)
        obs_c = to_canonical(obs_xyz.float(), frame)
        return frame, obs_c, scene_features(obs_c)

    def forward(self, obs_xyz, action):
        """-> disp [B,K,Tp,2,2]（规范系水平位移，相对观测末帧骨盆）、yaw [B,K,Tp,2]（相对观测末帧朝向）、logits [B,K]。"""
        c = self.config
        frame, obs_c, feat = self.encode(obs_xyz)
        batch, obs_len = feat.shape[0], feat.shape[1]
        x = self.inp((feat - self.feat_mean) / self.feat_std)
        x = x + self.time[:obs_len].view(1, obs_len, 1, -1) + self.role.view(1, 1, 2, -1)
        act = self.action(action.long())
        x = x + act.view(batch, 1, 1, -1)
        tokens = x.reshape(batch, obs_len * 2, -1).transpose(0, 1)
        h = self.encoder(tokens).transpose(0, 1).reshape(batch, obs_len, 2, -1)
        person = torch.cat((h[:, -1], h.mean(dim=1)), dim=-1)  # [B,2,2W]
        z = self.trunk(torch.cat((person.flatten(1), act), dim=-1))
        k = int(c["modes"])
        coef = self.coef(z).view(batch, k, 2, self.per_person) * COEF_SCALE
        vel_order = int(c["vel_order"])
        cv = coef[..., : 2 * vel_order].reshape(batch, k, 2, vel_order, 2)
        cy = coef[..., 2 * vel_order :]
        pel = obs_c[..., PELVIS, :][..., list(HORIZ)]
        v0 = (pel[:, -1] - pel[:, -4]) / 3.0  # [B,2,2]，3 帧平均降低拟合抖动
        vel = v0[:, None, :, None] + torch.einsum("tk,bpkd->bptd", self.vel_basis, cv.reshape(-1, 2, vel_order, 2)).view(batch, k, 2, -1, 2)
        disp = vel.cumsum(dim=3).permute(0, 1, 3, 2, 4)  # [B,K,Tp,2,2]
        rate = torch.einsum("tk,bpk->bpt", self.yaw_basis, cy.reshape(-1, 2, cy.shape[-1])).view(batch, k, 2, -1)
        yaw = rate.cumsum(dim=3).permute(0, 1, 3, 2)
        return OrderedDict([("frame", frame), ("obs_c", obs_c), ("disp", disp), ("yaw", yaw), ("logits", self.logit(z)),
                            ("last_pelvis", obs_c[:, -1, :, PELVIS]), ("last_yaw", facing_yaw(obs_c[:, -1]))])

    def targets(self, target_xyz, out):
        """GT 规范系水平位移 [B,Tp,2,2] 与相对朝向 [B,Tp,2]。"""
        tgt = to_canonical(target_xyz.float(), out["frame"])
        disp = (tgt[..., PELVIS, :] - out["last_pelvis"][:, None])[..., list(HORIZ)]
        yaw = wrap(facing_yaw(tgt) - out["last_yaw"][:, None])
        return disp, yaw

    def readout(self, out, mode="argmax", target_xyz=None):
        """选出一条两人轨迹：argmax 为概率最大的模态；mean 为概率加权平均（对冲参照）；oracle 为离 GT 最近的模态（仅诊断）。"""
        disp, yaw, logits = out["disp"], out["yaw"], out["logits"]
        if mode == "mean":
            w = torch.softmax(logits, dim=-1)
            return (w[:, :, None, None, None] * disp).sum(1), (w[:, :, None, None] * yaw).sum(1)
        if mode == "argmax":
            index = logits.argmax(dim=-1)
        elif mode == "oracle":
            gt_disp, _ = self.targets(target_xyz, out)
            index = (disp - gt_disp[:, None]).norm(dim=-1).mean(dim=(2, 3)).argmin(dim=-1)
        else:
            raise ValueError("未知读出 {}".format(mode))
        rows = torch.arange(disp.shape[0], device=disp.device)
        return disp[rows, index], yaw[rows, index]

    def apply(self, obs_xyz, pred_xyz, action, compose="TR", readout="argmax", target_xyz=None):
        """把主体预测 [B,Tp,2,55,3] 组装到意图轨迹上；compose：T 只平移，TR 平移并转到预测朝向。"""
        out = self.forward(obs_xyz, action)
        disp, yaw = self.readout(out, readout, target_xyz)
        return assemble(pred_xyz, out, disp, yaw if compose == "TR" else None)


def assemble(pred_xyz, out, disp, yaw=None):
    """刚体组装：骨盆水平位置换成"观测末帧骨盆 + disp"，竖直保留主体；yaw 非空时身体绕自身骨盆转到该朝向。"""
    frame = out["frame"]
    canon = to_canonical(pred_xyz.float(), frame)
    pel = canon[..., PELVIS, :]
    rel = canon - pel.unsqueeze(-2)
    if yaw is not None:
        theta = wrap(out["last_yaw"][:, None] + yaw - facing_yaw(canon))
        rel = rotate_y(rel, theta.unsqueeze(-1))
    base = out["last_pelvis"][:, None]
    new_pel = torch.stack((base[..., 0] + disp[..., 0], pel[..., 1], base[..., 2] + disp[..., 1]), dim=-1)
    return from_canonical(rel + new_pel.unsqueeze(-2), frame).to(pred_xyz.dtype)


def load_root_intent(path, device):
    state = torch.load(str(path), map_location=device)
    model = RootIntent(state["config"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()
