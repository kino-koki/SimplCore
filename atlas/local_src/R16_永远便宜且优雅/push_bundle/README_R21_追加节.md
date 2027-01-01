## R21 独立复现：统一生成函数、真实语料逐位、成本最优性与 closure（append-only）

把 R18 前缀和 / R19 不动点 / R20 编译增益统一为同一个一阶变系数递推的闭式 `g_R = Σ α_r Π_{s>r} q_s`（三特例逐位 dev < 1e-13）；在 240KB 真实语料上逐 token 验证编译版与 R 步迭代逐位等价（dev < 1e-13）；证明限定算术电路模型下 **M 次输入相关乘法是下界**，R20 已是最优 ⇒ 「无比便宜」从实测比值升级为等价类内最优性判定；补上噪声 σ→0 连续衔接与训练/推理切换判据；提供 `deps/r21_onefile.py` 单文件零依赖异地复现协议（固定 sha256 指纹）。

**closure 判定**：`COMPLETE_WITHIN_DECIDABLE_PROPOSITIONS=True`，`COMPLETE_IN_ABSOLUTE_SENSE=False`。剩余 6 项资源依赖命题（3B benchmark / 硬件 cycle / 知识支配 / 逐字复述 / 全轴严格超 attention / 第三方已执行复现）逐项列出所需外部条件；3 项定义性不可达不翻案。详见 repro/depth_recurrent_r21/。
