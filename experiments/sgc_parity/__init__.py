# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""实验分支：完全 SGC 纯度下追平 attention（``exp/sgc-purity-parity``）。

本包**不是** SimplCore 运行时的一部分：

* 学生臂永远是纯 SGC（:class:`simplcore.core.model.model.SimplCoreModel`），
  受 :mod:`simplcore.core.arch.purity` 的三层守卫约束；
* attention 只以**教师 / 评测对照**身份出现，来自
  :mod:`simplcore.core.eval.equal_budget` 的 ``TransformerBaseline``，
  不注册、不导出、不进任何 SimplCore checkpoint；
* 所有结论必须带预算口径（等 token / 等 FLOPs）与配对 CI，否则
  :func:`protocol.judge` 直接判 ``invalid``。
"""

__all__ = ["protocol", "ladder"]
