"""SMPL-X 关节前向运动学（只算 55 个关节、不算顶点），与 xyz 缓存的 FK 路径数值一致。

缓存的 xyz 来自 Rotation2xyz_x：betas=0 的 SMPL-X 前向后减去骨盆、再加平移，所以骨盆位置就是平移量，其余关节只取决于
各关节旋转与静息骨架。betas 固定为 0 时静息关节与姿态无关，只走关节链就与之相同；顶点蒙皮（每人每帧 1 万多个顶点）
放进训练循环太贵。静息骨架取自同一个 SMPL-X 模型文件，骨长与缓存一致（scripts/build_ntu2p_rot6d_seq_cache.py 逐帧核对）。
"""

import torch
from torch import nn

SMPLX_JOINTS = 55
BODY_JOINTS = 22  # 0 号为全局朝向，1–21 为身体关节；22 以后是下颌、双眼与手指


def smplx_rest_skeleton():
    """-> (静息关节 [55,3] float64, parents 元组)；betas=0，与 Rotation2xyz_x 用的模型文件相同。"""
    from smplx.lbs import vertices2joints

    from model.smpl import SMPLX

    body = SMPLX()
    joints = vertices2joints(body.J_regressor.double(), body.v_template.double().unsqueeze(0))[0, :SMPLX_JOINTS]
    parents = tuple(int(value) for value in body.parents[:SMPLX_JOINTS].tolist())
    if parents[0] >= 0 or any(parents[j] >= j for j in range(1, SMPLX_JOINTS)):
        raise ValueError("SMPL-X parents 须为拓扑序（父关节编号小于子关节）")
    return joints, parents


def matmul33(left, right):
    """[...,3,3] × [...,3,3]；逐元素乘加，避开 TF32 矩阵乘的精度损失。"""
    return (left.unsqueeze(-1) * right.unsqueeze(-3)).sum(dim=-2)


def matvec3(matrix, vector):
    """[...,3,3] × [...,3] -> [...,3]。"""
    return (matrix * vector.unsqueeze(-2)).sum(dim=-1)


class SMPLXJointFK(nn.Module):
    """(骨盆位置 [...,3], 局部旋转矩阵 [...,55,3,3]) -> 关节位置 [...,55,3]；0 号旋转是全局朝向。"""

    def __init__(self):
        super(SMPLXJointFK, self).__init__()
        joints, parents = smplx_rest_skeleton()
        offsets = joints.clone()
        offsets[0] = 0.0
        offsets[1:] = joints[1:] - joints[list(parents[1:])]
        # 静息骨架由模型文件决定，不进 state_dict：checkpoint 不携带也不会与模型文件不一致。
        self.register_buffer("offsets", offsets.float(), persistent=False)
        self.parents = parents

    def forward(self, pelvis, rotations):
        if tuple(rotations.shape[-3:]) != (SMPLX_JOINTS, 3, 3) or tuple(pelvis.shape) != tuple(rotations.shape[:-3]) + (3,):
            raise ValueError("FK 输入形状不符：pelvis {}，rotations {}".format(tuple(pelvis.shape), tuple(rotations.shape)))
        offsets = self.offsets.to(dtype=rotations.dtype)
        world = [rotations[..., 0, :, :]]
        positions = [pelvis]
        for joint in range(1, SMPLX_JOINTS):
            parent = self.parents[joint]
            positions.append(positions[parent] + matvec3(world[parent], offsets[joint]))
            world.append(matmul33(world[parent], rotations[..., joint, :, :]))
        return torch.stack(positions, dim=-2)


__all__ = ["BODY_JOINTS", "SMPLXJointFK", "SMPLX_JOINTS", "matmul33", "matvec3", "smplx_rest_skeleton"]
