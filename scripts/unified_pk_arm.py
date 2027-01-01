#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# purity: sgc-native
"""§35 统一臂：LM 主干 + 谱同源 product-key 定容表的门控注入（单配置）。

## 为什么这是"最优且不动 softmax"的那一刀
- 允许部分 LTV 化：§31/§32 已做过剂量与层间异质定价，严格交替等算力下
  +0.0703 判负；`AXIS_CONVERGENCE_FINAL` 8 条合法轴穷尽 ⇒ 零信息量。
- 上 §6 规模化真训：本机 2 vCPU / 无 GPU，协议 `NOT_EXECUTED`，不是本回合可做。
- §34 暴露的 G5 判负是"硬路由**替换**谱态兜底"在 LM 台丢掉局部统计；
  `simplcore/core/arch/spectral_product_memory.py` 已有但从未在本台验证的
  `gated_only` 设计恰是答案：**命中才写回内容读出，未命中不注入任何兜底项**
  ⇒ LM 任务校验门稀疏命中时自动退化为无表主干，召回任务命中密集时保持全注入。

本臂把该设计平移到 numpy `Arm` 接口，构成**同一配置、同一旋钮、同一 R、
同一 int8 存储**的单一臂，供 LM 机制对照台与超长召回台共用（不是任务相关旋钮）。

## 机制（全部 SGC 原生，严格 LTI）
    r = r_base + gain · r_inject
    r_base   = CollisionAwareHashArm(LM 配方) 的读出：
               sgc_blend=0.1 谱态融合 + local_kernel=4 短程深度因果卷积
               + pole_bank_gain=24 固定实极点基组 + 严格校验门/高频碰撞淘汰
    r_inject = ProductKeyRecallArm(R=16, int8, inject_only=True) 的门控表读出：
               8-bit 内容位码 product-key 分解 slot=j1·16+j2（256 槽定容），
               严格逐槽校验门 chk>0.5 命中 ⇒ val_projᵀ·(命中槽值和/常数)，
               未命中 ⇒ 0（不替换、不与谱态凸组合、无兜底项）

无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、无 RoPE /
位置表、无随 L 增长的 KV cache；ρ/θ 常数、确定性 scatter/gather、逐槽标量
校验门 ⇒ 与 Mamba selective SSM（LTV）的数学分界不变，纯度契约不重写。
"""
from __future__ import annotations

import numpy as np

import longctx_sgc_bench as B
import product_key_recall_arm as PK


class UnifiedPKArm(B.Arm):
    name = "sgc-u"

    def __init__(self, R=16, inject_gain=1.0,
                 blend=0.1, local_k=4, local_gain=4.0, pole_gain=24.0):
        self.R = int(R)
        self.gain = float(inject_gain)
        # 基底：与 §33 真实语料机制对照台逐位相同的 LM 配方
        self.base = B.CollisionAwareHashArm(
            gain=12.0, theta=2.0, sgc_blend=blend, local_kernel=local_k,
            local_decay=0.5, local_gain=local_gain, pole_bank_gain=pole_gain)
        # 附加：§34 验证过的谱同源 product-key 定容表（int8，门控注入）
        self.pk = PK.ProductKeyRecallArm(R=R, store_dtype="int8",
                                         inject_only=True)

    def init(self):
        return dict(base=self.base.init(), pk=self.pk.init())

    def step(self, st, x, codec):
        rb, st["base"] = self.base.step(st["base"], x, codec)
        ri, st["pk"] = self.pk.step(st["pk"], x, codec)
        return rb + self.gain * ri, st

    def state_bytes(self):
        return self.base.state_bytes() + self.pk.state_bytes()
