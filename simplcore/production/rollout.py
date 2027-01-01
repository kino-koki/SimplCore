# -*- coding: utf-8 -*-
"""时间分解潜空间预测（微缩 SGC 原生重实现，纯 numpy/stdlib，opt-in）。

机制来源（**只吸收公开描述，不含第三方代码/权重/数据**）：
``teee000/Roll-JEPA`` 的 Temporal Factorization：长预测跨度拆成多步短转移，
同一个循环预测器结合连续动作块逐次推进表征，**只在终点**与真实未来观测
编码做约束；训练目标 ``L = L_act(t) + L_act(t+h) + MSE(ẑ_{t+h}, z_{t+h})``；
无 EMA 目标编码器、无 stop-gradient、无 SIGReg/VICReg 防坍缩损失，靠动作监督
梯度维持表征；预测器仅训练阶段启用，部署时移除，动作头只用当前观测 +
末端位姿 + 任务 ID。预测 16 个动作、执行前 9 个再重规划（原项目设定）。

SGC 原生化（本文件与来源不同的部分）：
* 单步转移是**时不变**的二阶 IIR 注入（常数 ρ/θ ⇒ LTI），不是学习出的
  MLP 预测器；因此部署剥离是精确对偶而非近似：预测器不参与部署计算图，
  ``deploy_action`` 与「含预测器的完整模型」的部署输出逐位一致。
* 无 QKV / softmax 打分 / 输入依赖极点 / 随 L 增长的 KV；动作块是外部
  专家输入，不改变状态容量（状态仍与 L 无关）。
* ``TemporalFactorizedPredictor`` 只在训练期构造；``deploy_action`` 是
  完全独立的零搜索确定性函数，便于门禁验证「预测器已剥离」。

缺省行为：本模块不被服务路径导入，纯 opt-in；不改任何既有实现的逐位行为。
"""
from __future__ import annotations
import math
from typing import Any, Dict, Sequence

import numpy as np


def iir_matrix(rho: float, theta: float, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """常数 ρ/θ ⇒ 二阶 IIR 的 (a,b)，与输入无关（LTI，可严格判别）。"""
    r = float(rho); th = float(theta)
    a = 2.0 * math.cos(th) * r
    b = -(r * r)
    return a * np.eye(dim), b * np.eye(dim)


class TemporalFactorizedPredictor:
    """循环短转移 + 终点约束；训练期使用，部署期整体不构造。"""

    def __init__(self, dim: int, action_dim: int,
                 rho: float = 0.9, theta: float = 0.1, seed: int = 20261218):
        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(max(action_dim, 1))
        self.A, self.B = iir_matrix(rho, theta, dim)
        self.C = rng.uniform(-s, s, (dim, action_dim))
        # 解析稳态增益归一：与仓库 sgc_analytic_norm 同源，幅度不随跨度漂移
        self.gain = 1.0 / max(1.0 - (2 * math.cos(theta) * rho) + rho * rho, 1e-6)
        self.dim, self.action_dim = int(dim), int(action_dim)

    def step(self, z: np.ndarray, y1: np.ndarray, y2: np.ndarray,
             action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """一步短转移：``y = a·y1 + b·y2 + gain·C·action``。"""
        u = self.gain * (self.C @ np.asarray(action, dtype=np.float64).reshape(-1))
        yn = self.A @ y1 + self.B @ y2 + u
        return yn, yn, y1

    def rollout(self, z0: np.ndarray, action_chunks: Sequence[np.ndarray]
                ) -> Dict[str, Any]:
        """多步短转移；返回全部中间表征与**终点**表征（只在终点可约束）。"""
        z = np.asarray(z0, dtype=np.float64).reshape(-1)
        y1 = np.zeros_like(z); y2 = np.zeros_like(z)
        traj = []
        for a in action_chunks:
            y, y1, y2 = self.step(z, y1, y2, a)
            z = z + y                          # 表征推进（IIR 读出）
            traj.append(z.copy())
        if not traj:
            raise ValueError("empty action_chunks")
        return dict(trajectory=traj, z_end=traj[-1], steps=len(traj))

    @staticmethod
    def training_loss(z_end_hat: np.ndarray, z_end_true: np.ndarray,
                      act_t: np.ndarray, expert_t: np.ndarray,
                      act_h: np.ndarray, expert_h: np.ndarray) -> Dict[str, float]:
        """``L = L_act(t) + L_act(t+h) + MSE(ẑ_{t+h}, z_{t+h})``（两端动作监督）。"""
        la_t = float(np.mean(np.abs(np.asarray(act_t) - np.asarray(expert_t))))
        la_h = float(np.mean(np.abs(np.asarray(act_h) - np.asarray(expert_h))))
        mse = float(np.mean((np.asarray(z_end_hat) - np.asarray(z_end_true)) ** 2))
        return dict(act_t=la_t, act_h=la_h, latent_mse=mse,
                    total=la_t + la_h + mse)


def single_step_horizon(z0: np.ndarray, action_chunks: Sequence[np.ndarray],
                        C: np.ndarray, gain: float) -> np.ndarray:
    """对照臂：把动作块求和一次性注入的「单步长跨度」近似（不做时间分解）。"""
    u = np.zeros_like(np.asarray(z0, dtype=np.float64).reshape(-1))
    a_sum = np.zeros(C.shape[1], dtype=np.float64)
    for a in action_chunks:
        a_sum += np.asarray(a, dtype=np.float64).reshape(-1)
    return np.asarray(z0, dtype=np.float64).reshape(-1) + gain * (C @ a_sum)


def deploy_action(obs: np.ndarray, proprio: np.ndarray, task_id: int,
                  W: np.ndarray, n_tasks: int = 40) -> np.ndarray:
    """部署动作头：仅当前观测 + 末端位姿 + 固定任务 ID；**零搜索、无预测器**。"""
    o = np.asarray(obs, dtype=np.float64).reshape(-1)
    p = np.asarray(proprio, dtype=np.float64).reshape(-1)
    tid = np.zeros(n_tasks, dtype=np.float64)
    if not (0 <= int(task_id) < n_tasks):
        raise ValueError("task_id out of range")
    tid[int(task_id)] = 1.0
    x = np.concatenate([o, p, tid])
    W = np.asarray(W, dtype=np.float64)
    if W.shape[1] != x.size:
        raise ValueError("W shape mismatch")
    return np.tanh(W @ x)


def full_model_deploy_branch(predictor: TemporalFactorizedPredictor,
                            obs: np.ndarray, proprio: np.ndarray, task_id: int,
                            W: np.ndarray, n_tasks: int = 40) -> np.ndarray:
    """含预测器的完整模型的部署分支：预测器**不进入**部署计算，精确对偶。"""
    _ = predictor  # 显式不构造、不调用；仅证明完整对象在侧也不改变输出
    return deploy_action(obs, proprio, task_id, W, n_tasks)


def deployment_payload(predictor: TemporalFactorizedPredictor | None,
                       W: np.ndarray) -> Dict[str, Any]:
    """部署载荷：显式不含预测器张量（门禁可断言 C/A/B 不在其中）。"""
    return dict(W=np.asarray(W, dtype=np.float64),
                predictor_present=bool(predictor is not None),
                keys=("W",))
