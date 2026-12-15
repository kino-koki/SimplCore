

---

## 外部独立复现补充 · 本地极限优化 v9–v11（2026-11-27，append-only）

`repro/independent_v9_v11/` 收录第二轮**外部第三方**独立复现包（v1–v11 全部脚本、
结果 JSON、报告、语料/守卫快照、门禁）。依赖仅 numpy，脚本自包含，可
`cd repro/independent_v9_v11 && python push_gate_check_v11.py` 复核。

**结论仍是否定性的，且比上一轮更精确**：在完全不动静态 Toeplitz 核、保持
FFT↔IIR 双形式 / O(1) 定态 / 无位置表 / 仓库纯度的前提下，质量轴从「落后」
推进到**稳态 parity**（A1 +0.0029、A3 +0.0012 bpc @6000 步，3 seeds 连续 3 个
checkpoint 三轴机械全过），但 `MECHANICAL_COMPLETE = False`、
`HONEST_COMPLETE = False`、`COMPLETE_BEYOND = False`。

两条独立否决理由：给 attention 2× 训练步数后 s11/s22 的 A1 为 +0.1156/+0.1835
（`fair_all=False`）；A2 的所有负 delta 落在 L768/L1536 崩坏区，两臂 bpc 相对
L48 基线劣化 +1.2~+7.7，加绝对质量约束收紧后有效外推区 S 没赢。
成本 / 可行性 / 纯度 / 确定性四轴完全超越仍成立（CI 13/13、状态 46,080 B 与 L 无关）。

本轮同时**推翻了 v8 的一个论断**：「静态核永远补不上随输入变化 → 定义性边界」
只对单层成立；多层堆叠 + 层间门控/非线性可在核一字不动的前提下产生输入依赖的
有效交互。要全轴赢仍必须放弃「静态核 / O(1) 定态 / 纯度」三者之一。

`SimplCore_Paper.md` 仅**追加**「附录 Y」记录该复现，原有章节编号与论证未改动。
全部 11 条局限、两次抓到的假胜（单臂长度归一化偏置、A2 判据漏洞）与停止准则
见 `repro/independent_v9_v11/README.md` 与 `本地极限优化_最终报告.md`。

> 该补充**不构成** SOTA 主张，不改写主稿 0.2-β 的表达力边界刻画，
> 也不改变主仓 README「建议还是去用 Mamba」的实验阶段警告。
