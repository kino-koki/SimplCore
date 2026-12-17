# -*- coding: utf-8 -*-
"""SimplCore 生产化层（纯 numpy / stdlib，无 torch 依赖）。

与 ``simplcore/core/arch/`` 的关系：arch 是 torch 侧主架构实现；本包是
**同算子的纯 numpy 部署实现**（O(1) 状态、LTI、无注意力），用于无 GPU
环境的服务化、量化、批处理与验收。两者共用同一套参数布局与数值口径，
``scripts/production_readiness_gate.py`` 会做整段/流式逐位对偶检查。

组件
----
config        生产配置与策略（JSON/YAML，校验，环境变量覆盖）
checkpoint    版本化权重、SHA-256 清单、原子写、完整性校验、resume
quantize      INT8 对称量化（per-channel）、误差报告、量化 ckpt
engine        推理引擎：流式 O(1) 状态、整段/流式对偶、generate、batch
observability 结构化日志、Prometheus 文本指标、trace id
guard         输入/输出安全（复用 simplcore.safety）+ 审计
scheduler     连续批处理调度、限流、超时、优雅排空
api           stdlib HTTP 服务：healthz / generate / stream(SSE) / metrics
"""
from . import config, checkpoint, quantize, engine, observability, guard, scheduler

__all__ = ["config", "checkpoint", "quantize", "engine",
           "observability", "guard", "scheduler"]
