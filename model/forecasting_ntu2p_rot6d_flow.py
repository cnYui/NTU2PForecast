"""NTU2P 关节旋转（rot6d）输入输出的 JiT 流双人预测（R6）。

设计：docs/ai/context/20261130-204500-ntu2p-rot6d-flow-design-and-preregistration.md。

与主线 BR 的区别只在表示与随之改动的结构，流匹配、x 预测、自条件、读出与训练损失配方都沿用：
- 状态：每人每帧 [骨盆位置 3 | 22 个关节的 rot6d 132]（场景规范系；0 号关节为全局朝向，已转到规范系，其余为相对父关节
  的局部旋转，与坐标系无关），未来 50 帧相对观测末帧的残差在 ramp-DCT 正交基上的系数：骨盆 root_k 阶、旋转 local_k 阶；
- 输入：观测 10 帧同样的状态（骨盆 + rot6d），不再输入关节 xyz；规范系仍由观测骨盆与朝向决定（与 BR 相同的规则）；
- 解码：rot6d Gram–Schmidt 成旋转矩阵 -> SMPL-X 关节 FK -> 55 关节 xyz。骨长由骨架决定、恒等于真值，
  不再需要骨架投影；下颌、双眼与手指保持观测末帧的局部旋转（相当于 BR 的刚体手）；
- 去噪器：BR 的时空图 Transformer（人物 × 5 个身体部位 × 5 帧块，adaLN-Zero、qk-norm、SwiGLU），部位按关节旋转划分；
  不再有 BR 的条件化腿流（它读的是个人朝向系里的腿关节 xyz），腿与其余部位由同一主干给出；不再做"朝向对方"的
  人物系镜像（镜像不是旋转，会把 rot6d 变成非法表示），两人的区别只靠角色嵌入。
"""

from collections import OrderedDict

import torch
from torch import nn

from model.forecasting_ntu2p_intermixer import relative_geometry
from model.forecasting_ntu2p_jitflow import V_DENOM_MIN, RampDCTCodec, RMSNorm, _STGBlock, timestep_embedding
from model.forecasting_ntu2p_residual_xyz import NUM_ACTIONS, RAMP_MODES, _normalize_action, count_parameters
from utils.ntu2p_canonical import canonical_frame, from_canonical, to_canonical
from utils.ntu2p_smplx_fk import BODY_JOINTS, SMPLX_JOINTS, SMPLXJointFK, matmul33
from utils.ntu_smplx_2p_xyz import check_ntu_xyz
from utils.paths import resolve_legacy
from utils.rotation_conversions import matrix_to_rotation_6d, rotation_6d_to_matrix

MODEL_TYPE = "ntu2p_rot6d_flow"
READOUTS = ("endpoint", "sample")
ROT_DIM = 6
POS_DIM = 3
REST_JOINTS = SMPLX_JOINTS - BODY_JOINTS
STATE_DIM = POS_DIM + BODY_JOINTS * ROT_DIM


def _rot_cols(joints):
    return [POS_DIM + ROT_DIM * joint + channel for joint in joints for channel in range(ROT_DIM)]


# 部位与 BR 的粗部位对应：躯干（含骨盆位置与全局朝向）+头、左臂、右臂、左腿、右腿；手腕旋转决定手的朝向。
PARTS = (
    list(range(POS_DIM)) + _rot_cols((0, 3, 6, 9, 12, 15)),
    _rot_cols((13, 16, 18, 20)),
    _rot_cols((14, 17, 19, 21)),
    _rot_cols((1, 4, 7, 10)),
    _rot_cols((2, 5, 8, 11)),
)
if sorted(col for part in PARTS for col in part) != list(range(STATE_DIM)):
    raise ValueError("PARTS 须恰好覆盖全部状态通道")

CONFIG_KEYS = (
    "self_cond",
    "obs_len",
    "pred_len",
    "num_actions",
    "root_k",
    "local_k",
    "root_scale",
    "local_scale",
    "cond_dim",
    "dropout",
    "stg_width",
    "stg_heads",
    "stg_blocks",
    "mlp_ratio",
    "patch_len",
    "ramp_mode",
    "ramp_saturate_frames",
    "canonical_ab_fallback",
)


class Rot6dCodec(nn.Module):
    """残差状态 [B,T,2,135] <-> (骨盆系数 [B,2,Kr,3], 旋转系数 [B,2,Kl,22,6])；基与 BR 的 RampDCTCodec 相同。"""

    def __init__(self, obs_len, pred_len, root_k, local_k, ramp_mode, ramp_saturate_frames):
        super(Rot6dCodec, self).__init__()
        self.base = RampDCTCodec(obs_len, pred_len, root_k, local_k, ramp_mode, ramp_saturate_frames)

    def encode(self, state):
        batch_size, frames = int(state.shape[0]), int(state.shape[1])
        root = state[..., :POS_DIM]
        local = state[..., POS_DIM:].reshape(batch_size, frames, 2, BODY_JOINTS, ROT_DIM)
        root_c = torch.einsum("kt,btpc->bpkc", self.base.root_pinv.to(state.dtype), root)
        local_c = torch.einsum("kt,btpjc->bpkjc", self.base.local_pinv.to(state.dtype), local)
        return root_c, local_c

    def decode(self, root, local):
        root_t = torch.einsum("tk,bpkc->btpc", self.base.root_basis.to(root.dtype), root)
        local_t = torch.einsum("tk,bpkjc->btpjc", self.base.local_basis.to(local.dtype), local)
        return torch.cat((root_t, local_t.flatten(-2)), dim=-1)


class Rot6dSTGDenoiser(nn.Module):
    """BR 的时空图 Transformer，token = 人物 × 部位 × 5 帧块，部位按关节旋转通道划分。"""

    BOTTLENECK = 128

    def __init__(self, obs_len, pred_len, patch_len, width, heads, num_blocks, cond_dim, dropout, self_cond, codec, mlp_ratio):
        super(Rot6dSTGDenoiser, self).__init__()
        self.obs_len, self.pred_len, self.patch_len = int(obs_len), int(pred_len), int(patch_len)
        if self.obs_len % self.patch_len or self.pred_len % self.patch_len:
            raise ValueError("obs_len 与 pred_len 必须能被 patch_len 整除")
        self.num_obs_patches = self.obs_len // self.patch_len
        self.num_patches = (self.obs_len + self.pred_len) // self.patch_len
        self.width, self.heads, self.self_cond = int(width), int(heads), bool(self_cond)
        self.codec = codec
        for index, part in enumerate(PARTS):
            self.register_buffer("part_cols_{}".format(index), torch.tensor(part, dtype=torch.long), persistent=False)
        channels = 2 if self.self_cond else 1
        self.embed = nn.ModuleList(
            [nn.Sequential(nn.Linear(self.patch_len * len(part) * channels, self.BOTTLENECK), nn.Linear(self.BOTTLENECK, self.width))
             for part in PARTS]
        )
        num_parts = len(PARTS)
        self.patch_pos = nn.Parameter(torch.randn(self.num_patches, self.width) * 0.02)
        self.part_pos = nn.Parameter(torch.randn(num_parts, self.width) * 0.02)
        self.role_pos = nn.Parameter(torch.randn(2, self.width) * 0.02)
        self.obs_flag = nn.Parameter(torch.randn(2, self.width) * 0.02)
        # 静态条件：两人相对几何 6 维 + 观测末帧的完整状态（规范系骨盆位置与全部 rot6d）。
        self.static_proj = nn.Linear(6 + STATE_DIM, self.width)
        self.part_bias = nn.Parameter(torch.zeros(self.heads, 2, num_parts, num_parts))
        self.time_bias = nn.Parameter(torch.zeros(self.heads, 2, 2 * self.num_patches - 1))
        self.blocks = nn.ModuleList([_STGBlock(self.width, self.heads, cond_dim, mlp_ratio, dropout) for _ in range(num_blocks)])
        self.final_norm = RMSNorm(self.width, affine=False)
        self.final_ada = nn.Linear(cond_dim, 2 * self.width)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        self.out = nn.ModuleList([nn.Linear(self.width, self.patch_len * len(part)) for part in PARTS])
        for layer in self.out:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        person = torch.arange(2).view(2, 1, 1).expand(2, num_parts, self.num_patches).reshape(-1)
        part = torch.arange(num_parts).view(1, num_parts, 1).expand(2, num_parts, self.num_patches).reshape(-1)
        patch = torch.arange(self.num_patches).view(1, 1, self.num_patches).expand(2, num_parts, self.num_patches).reshape(-1)
        cross = (person.view(-1, 1) != person.view(1, -1)).long()
        self.register_buffer("pair_cross", cross, persistent=False)
        self.register_buffer("pair_part_q", part.view(-1, 1).expand_as(cross).clone(), persistent=False)
        self.register_buffer("pair_part_k", part.view(1, -1).expand_as(cross).clone(), persistent=False)
        self.register_buffer("pair_dt", patch.view(1, -1) - patch.view(-1, 1) + self.num_patches - 1, persistent=False)

    def _cols(self, index):
        return getattr(self, "part_cols_{}".format(index))

    def _patchify(self, traj):
        """[B,T,2,135] -> 每个部位 [B,2,T/patch,patch*n]。"""
        batch_size, frames = int(traj.shape[0]), int(traj.shape[1])
        out = []
        for index in range(len(PARTS)):
            value = traj.index_select(3, self._cols(index))  # [B,T,2,n]
            value = value.view(batch_size, frames // self.patch_len, self.patch_len, 2, -1)
            out.append(value.permute(0, 3, 1, 2, 4).reshape(batch_size, 2, frames // self.patch_len, -1))
        return out

    def forward(self, prep, z_root, z_local, cond, sc=None, scales=(1.0, 1.0)):
        root_scale, local_scale = scales
        obs_state = prep["obs_state"] - prep["last_state"].unsqueeze(1)
        noisy = self.codec.decode(z_root * root_scale, z_local * local_scale)
        obs_parts, noisy_parts = self._patchify(obs_state), self._patchify(noisy)
        if self.self_cond:
            sc_traj = noisy.new_zeros(noisy.shape) if sc is None else self.codec.decode(sc[0] * root_scale, sc[1] * local_scale)
            sc_parts = self._patchify(sc_traj)
        tokens = []
        for index, embed in enumerate(self.embed):
            obs_in, fut_in = obs_parts[index], noisy_parts[index]
            if self.self_cond:
                obs_in = torch.cat((obs_in, obs_in), dim=-1)
                fut_in = torch.cat((fut_in, sc_parts[index]), dim=-1)
            tokens.append(embed(torch.cat((obs_in, fut_in), dim=2)) + self.part_pos[index])
        tokens = torch.stack(tokens, dim=2)  # [B,2,parts,P,w]
        flags = torch.cat((self.obs_flag[:1].expand(self.num_obs_patches, -1),
                           self.obs_flag[1:].expand(self.num_patches - self.num_obs_patches, -1)))
        tokens = tokens + self.patch_pos + flags + self.role_pos.view(1, 2, 1, 1, -1)
        batch_size = int(tokens.shape[0])
        static = self.static_proj(torch.cat((prep["geometry"], prep["last_state"]), dim=-1))
        tokens = (tokens + static.view(batch_size, 2, 1, 1, -1)).reshape(batch_size, 2, -1, self.width)
        part_bias = self.part_bias[:, self.pair_cross, self.pair_part_q, self.pair_part_k]
        bias = (part_bias + self.time_bias[:, self.pair_cross, self.pair_dt]).unsqueeze(0)
        for block in self.blocks:
            tokens = block(tokens, cond, bias)
        shift, scale = self.final_ada(cond).unsqueeze(2).chunk(2, dim=-1)
        normed = self.final_norm(tokens) * (1.0 + scale) + shift
        normed = normed.view(batch_size, 2, len(PARTS), self.num_patches, self.width)[:, :, :, self.num_obs_patches :]
        num_future = self.num_patches - self.num_obs_patches
        traj = noisy.new_zeros(batch_size, self.pred_len, 2, STATE_DIM)
        for index, layer in enumerate(self.out):
            cols = self._cols(index)
            value = layer(normed[:, :, index]).view(batch_size, 2, num_future, self.patch_len, int(cols.numel()))
            value = value.permute(0, 2, 3, 1, 4).reshape(batch_size, self.pred_len, 2, int(cols.numel()))
            traj = traj.index_copy(3, cols, value)
        root, local = self.codec.encode(traj)
        return root / root_scale, local / local_scale


def _rotate_global(rot6d, rotation):
    """0 号关节（全局朝向）左乘逐样本 3x3 旋转；rot6d [B,T,2,22,6]，rotation [B,3,3]。"""
    matrix = rotation.view(int(rotation.shape[0]), 1, 1, 3, 3)
    glob = matrix_to_rotation_6d(matmul33(matrix, rotation_6d_to_matrix(rot6d[..., 0, :])))
    return torch.cat((glob.unsqueeze(-2), rot6d[..., 1:, :]), dim=-2)


class NTU2PRot6dFlow(nn.Module):
    """R6：rot6d 状态上的 JiT 流；forward 走统一 v2 接口（context 提供观测 rot6d，返回相机系 55 关节 xyz）。"""

    needs_rot6d = True

    def __init__(self, self_cond=True, obs_len=10, pred_len=50, num_actions=NUM_ACTIONS, root_k=8, local_k=11, root_scale=1.0,
                 local_scale=1.0, cond_dim=64, dropout=0.1, stg_width=192, stg_heads=4, stg_blocks=6, mlp_ratio=4, patch_len=5,
                 ramp_mode="saturate", ramp_saturate_frames=5, canonical_ab_fallback="camera_x"):
        super(NTU2PRot6dFlow, self).__init__()
        if ramp_mode not in RAMP_MODES:
            raise ValueError("ramp_mode 必须是 {}".format(RAMP_MODES))
        self.model_type = MODEL_TYPE
        self.self_cond = bool(self_cond)
        self.obs_len, self.pred_len, self.num_actions = int(obs_len), int(pred_len), int(num_actions)
        self.root_k, self.local_k = int(root_k), int(local_k)
        self.root_scale, self.local_scale = float(root_scale), float(local_scale)
        self.cond_dim, self.dropout = int(cond_dim), float(dropout)
        self.stg_width, self.stg_heads, self.stg_blocks = int(stg_width), int(stg_heads), int(stg_blocks)
        self.mlp_ratio, self.patch_len = int(mlp_ratio), int(patch_len)
        self.ramp_mode, self.ramp_saturate_frames = str(ramp_mode), int(ramp_saturate_frames)
        self.canonical_ab_fallback = str(canonical_ab_fallback)
        self.codec = Rot6dCodec(self.obs_len, self.pred_len, self.root_k, self.local_k, self.ramp_mode, self.ramp_saturate_frames)
        self.action_embed = nn.Embedding(self.num_actions, self.cond_dim)
        self.role_embed = nn.Embedding(2, self.cond_dim)
        self.time_mlp = nn.Sequential(nn.Linear(self.cond_dim, self.cond_dim), nn.SiLU(), nn.Linear(self.cond_dim, self.cond_dim))
        self.cond_act = nn.SiLU()
        self.net = Rot6dSTGDenoiser(self.obs_len, self.pred_len, self.patch_len, self.stg_width, self.stg_heads, self.stg_blocks,
                                    self.cond_dim, self.dropout, self.self_cond, self.codec, self.mlp_ratio)
        self.fk = SMPLXJointFK()
        self.readout = "endpoint"
        self.num_samples = 1
        self.nfe_steps = 20
        self.solver = "heun"
        self.temperature = 1.0
        self.reset_sampler(0)

    # ------------------------------------------------------------------ 配置

    def config(self):
        config = OrderedDict([("model_type", self.model_type)])
        for key in CONFIG_KEYS:
            config[key] = getattr(self, key)
        config["architecture"] = "jit_x_prediction_flow_on_ramp_dct_rot6d_residual_coefficients_with_smplx_fk"
        return config

    def reset_sampler(self, seed):
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        self.__dict__["_generator"] = generator

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_generator", None)
        return state

    def __setstate__(self, state):
        super(NTU2PRot6dFlow, self).__setstate__(state)
        self.reset_sampler(0)

    def zero_state(self, batch_size, reference):
        root = reference.new_zeros(int(batch_size), 2, self.root_k, POS_DIM)
        local = reference.new_zeros(int(batch_size), 2, self.local_k, BODY_JOINTS, ROT_DIM)
        return root, local

    # ------------------------------------------------------------------ 表示

    def _state(self, frame, pelvis_xyz, rot6d):
        """相机系骨盆 [B,T,2,3] 与 rot6d [B,T,2,22,6] -> 规范系状态 [B,T,2,135]。"""
        pelvis = to_canonical(pelvis_xyz, frame)
        rot6d = _rotate_global(rot6d, frame["rotation"])
        return torch.cat((pelvis, rot6d.flatten(-2)), dim=-1)

    def prepare(self, obs_xyz, action, context=None):
        check_ntu_xyz("obs_xyz", obs_xyz, seq_len=self.obs_len, num_persons=2)
        if context is None or "obs_rot" not in context or "obs_rest" not in context:
            raise ValueError("R6 需要 context 提供 obs_rot [B,T,2,22,6] 与 obs_rest [B,T,2,33,6]（rot6d 缓存）")
        batch_size = int(obs_xyz.shape[0])
        obs_rot, obs_rest = context["obs_rot"], context["obs_rest"]
        expected = (batch_size, self.obs_len, 2)
        if tuple(obs_rot.shape) != expected + (BODY_JOINTS, ROT_DIM) or tuple(obs_rest.shape) != expected + (REST_JOINTS, ROT_DIM):
            raise ValueError("obs_rot/obs_rest 形状不符：{} / {}".format(tuple(obs_rot.shape), tuple(obs_rest.shape)))
        action = _normalize_action(action, batch_size, self.num_actions, obs_xyz.device)
        frame = canonical_frame(obs_xyz, ab_fallback=self.canonical_ab_fallback)
        obs_state = self._state(frame, obs_xyz[:, :, :, 0], obs_rot)
        last_canon = to_canonical(obs_xyz[:, -1], frame)
        prep = OrderedDict(
            [
                ("obs_xyz", obs_xyz),
                ("frame", frame),
                ("obs_state", obs_state),
                ("last_state", obs_state[:, -1]),
                ("last_rest", obs_rest[:, -1]),
                ("last_canon", last_canon),
                ("geometry", relative_geometry(last_canon)),
                ("cond", self.action_embed(action).unsqueeze(1) + self.role_embed.weight.unsqueeze(0)),
            ]
        )
        if "target_rot" in context:
            prep["target_rot"] = context["target_rot"]
        return prep

    def encode_target(self, prep, target_xyz):
        """GT 未来（骨盆取自 xyz，旋转取自 rot6d 缓存）-> 归一化系数。"""
        if "target_rot" not in prep:
            raise ValueError("训练目标需要 context['target_rot']")
        state = self._state(prep["frame"], target_xyz[:, :, :, 0], prep["target_rot"])
        root, local = self.codec.encode(state - prep["last_state"].unsqueeze(1))
        return root / self.root_scale, local / self.local_scale

    def decode_xyz(self, prep, root_n, local_n, project=True):
        """返回 (pred, pred_free, delta)：相机系 55 关节（FK，骨长恒定，无需投影）、同一份、规范系相对末帧残差。"""
        state = prep["last_state"].unsqueeze(1) + self.codec.decode(root_n * self.root_scale, local_n * self.local_scale)
        batch_size, frames = int(state.shape[0]), int(state.shape[1])
        rot6d = state[..., POS_DIM:].reshape(batch_size, frames, 2, BODY_JOINTS, ROT_DIM)
        body = rotation_6d_to_matrix(_rotate_global(rot6d, prep["frame"]["rotation"].transpose(-1, -2)))
        rest = rotation_6d_to_matrix(prep["last_rest"]).unsqueeze(1).expand(batch_size, frames, 2, REST_JOINTS, 3, 3)
        pelvis = from_canonical(state[..., :POS_DIM], prep["frame"])
        pred = self.fk(pelvis, torch.cat((body, rest), dim=3))
        delta = to_canonical(pred, prep["frame"]) - prep["last_canon"].unsqueeze(1)
        return pred, pred, delta

    # ------------------------------------------------------------------ 去噪与采样

    def denoise(self, prep, z_root, z_local, t, sc=None):
        batch_size = int(z_root.shape[0])
        time = self.time_mlp(timestep_embedding(t.view(batch_size).to(z_root.dtype), self.cond_dim))
        cond = self.cond_act(prep["cond"] + time.unsqueeze(1))
        return self.net(prep, z_root, z_local, cond, sc=sc, scales=(self.root_scale, self.local_scale))

    def endpoint(self, prep):
        batch_size = int(prep["obs_xyz"].shape[0])
        z_root, z_local = self.zero_state(batch_size, prep["obs_xyz"])
        t = prep["obs_xyz"].new_zeros(batch_size)
        estimate = self.denoise(prep, z_root, z_local, t)
        if self.self_cond:
            estimate = self.denoise(prep, z_root, z_local, t, sc=estimate)
        return estimate

    def _noise(self, shape, reference):
        return torch.randn(shape, generator=self.__dict__["_generator"]).to(device=reference.device, dtype=reference.dtype)

    def sample_ode(self, prep, steps=None, solver=None):
        """与 BR 相同的 JiT 采样：线性 t 网格，Heun（末步直接取 x̂）；自条件取上一次 x̂。"""
        steps = int(steps or self.nfe_steps)
        solver = solver or self.solver
        batch_size = int(prep["obs_xyz"].shape[0])
        reference = prep["obs_xyz"]
        zero_root, zero_local = self.zero_state(batch_size, reference)
        z_root = self._noise(tuple(zero_root.shape), reference) * self.temperature
        z_local = self._noise(tuple(zero_local.shape), reference) * self.temperature
        grid = torch.linspace(0.0, 1.0, steps + 1, dtype=reference.dtype, device=reference.device)
        sc = None
        for index in range(steps):
            t, t_next = grid[index], grid[index + 1]
            estimate = self.denoise(prep, z_root, z_local, t.expand(batch_size), sc=sc if self.self_cond else None)
            sc = estimate
            if index == steps - 1:
                return estimate
            denom = (1.0 - t).clamp_min(V_DENOM_MIN)
            v_root, v_local = (estimate[0] - z_root) / denom, (estimate[1] - z_local) / denom
            dt = t_next - t
            euler_root, euler_local = z_root + dt * v_root, z_local + dt * v_local
            if solver == "euler":
                z_root, z_local = euler_root, euler_local
                continue
            second = self.denoise(prep, euler_root, euler_local, t_next.expand(batch_size), sc=sc if self.self_cond else None)
            sc = second
            denom_next = (1.0 - t_next).clamp_min(V_DENOM_MIN)
            z_root = z_root + dt * 0.5 * (v_root + (second[0] - euler_root) / denom_next)
            z_local = z_local + dt * 0.5 * (v_local + (second[1] - euler_local) / denom_next)
        return z_root, z_local

    def forward(self, obs_xyz, action, context=None, return_details=False):
        if self.readout not in READOUTS:
            raise ValueError("R6 只支持读出 {}，当前为 {}".format(READOUTS, self.readout))
        prep = self.prepare(obs_xyz, action, context)
        endpoint = self.endpoint(prep)
        endpoint_pred, endpoint_free, delta = self.decode_xyz(prep, *endpoint)
        pred = endpoint_pred
        if self.readout == "sample":
            pred, _, delta = self.decode_xyz(prep, *self.sample_ode(prep))
        check_ntu_xyz("pred_xyz", pred, seq_len=self.pred_len, num_persons=2)
        if not return_details:
            return pred
        details = OrderedDict([("pred", pred), ("delta", delta), ("frame", prep["frame"]), ("pred_free", endpoint_free)])
        if self.readout != "endpoint":
            details["endpoint"] = endpoint_pred
        return details


def create_ntu2p_rot6d_flow_from_config(config):
    config = dict(config or {})
    return NTU2PRot6dFlow(**{key: config[key] for key in CONFIG_KEYS if key in config})


def load_ntu2p_rot6d_flow_checkpoint(path, device):
    path = str(resolve_legacy(path))
    state = torch.load(path, map_location=device)
    if state.get("model_type") != MODEL_TYPE:
        raise ValueError("checkpoint model_type 必须是 {}，当前为 {}".format(MODEL_TYPE, state.get("model_type")))
    model = create_ntu2p_rot6d_flow_from_config(state.get("model_config", {}))
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model, state


__all__ = [
    "MODEL_TYPE",
    "NTU2PRot6dFlow",
    "PARTS",
    "READOUTS",
    "STATE_DIM",
    "count_parameters",
    "create_ntu2p_rot6d_flow_from_config",
    "load_ntu2p_rot6d_flow_checkpoint",
]
