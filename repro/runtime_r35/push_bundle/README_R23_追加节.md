## R23 独立复现：O(1) 主干 + 系统层外部状态（Runtime 机制层，append-only）

把「纯度缝隙」形式化：学生前向算子集 `Op(F') = Op(F) ∪ {vec_add, gather, host_io, tool_call}`，与禁用集不交 ∧ mixer 白名单 ⇒ purity 保持；新增守卫禁止 L1/L2 读取退化成 `(N,N)` 成对打分（QKᵀ 形态）。L0 主状态在 additive injection 下逐位冻结（max|Δ|=0.0）；L1 是有界 O(k) query-conditioned 读出 + 可学习 PointerHead（零初始化 ~1/k → 3 seeds 训练后 0.99）；L2 是注册制确定性工具层，在 n=2..256 位加法上纯固定线性主干全 0、工具层全 1.0 且状态字节不变；L3 离线 consolidate 只改 δ，零前向算子、零状态增量。

TS2SC 侧给出**协议骨架**：teacher 含 attention 但为 `TRAIN_ONLY`，学生前向 import 闭包不含它、删 teacher 后推理仍通 ⇒ 纯度是学生前向属性；并加「能力保留率审计门禁」，仅 fluency / 权重映射 / 前向接通一律 REJECT，**会说话 ≠ 能力迁移**。

**严格分级**：三档 12 项逐项标 LOCAL_PROVEN / LEDGER_PROVEN / NOT_VERIFIED / DEFINITIONALLY_OPEN，零误标。`RUNTIME_MECHANISM_COMPLETE=True`，`TIER1/2_COMPLETE=False`，`TIER3_UNREACHABLE_UNDER_CONSTRAINTS=True`，`SUPER_GENERAL_LLM_CLAIM=False`。外部论文（ICLR 2026 GSSM / ASCENT / Memorilla / FEM-ASM / ReadAgent / τ²-Bench）仅作路线依据，**本轮未复现**。真 MiniCPM5-1B 权重、MMLU/GSM8K/HumanEval/τ²-Bench、RULER、Needle、端侧吞吐全部 NOT_VERIFIED。详见 repro/runtime_r23/。
