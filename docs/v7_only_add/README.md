# docs/v7_only_add：仅新增、不破纯度、保持便宜（历史支线 numpy）

本目录是 **V7 历史支线 numpy 实验**的验证记录，不是当前主干 `sgc` 的实现，
也不冒充 `python -m simplcore.core.train` 的端到端真训证据。

对应 README 全文的 §1.1 纯度守卫四句、§6 算子口径与两台旋钮表。
核心约束：**仅仅是新增**——不改原有任何参数/算子/超参/语料/采样/判据，
新增权重取零时 prob/loss/梯度/生成与 `FixedV7` 逐位相同（max_abs = 0.0）；
新增核系数全常数（LTI/Toeplitz），无 Q/K/V 三投影、softmax 成对打分、
跨槽归一化权重、RoPE/位置表、随 L 增长 KV、输入依赖状态转移；
状态与 L 无关、O(1) 流式递推、训练侧无 Python 逐步循环。

文件：
- `V7_ONLYADD_VERIFICATION.md` —— 真正验证清单（纯度 14 项、便宜、E0–E8、Q1–Q6、独立复核）
- `TEN_ARM_SUMMARY.json` —— 十档可复现数值摘要（不含权重）
- `V7继续5收口_*.md` / `V7继续5预注册_*.md` —— 本轮两档报告与跑前预注册
- `v7_cont5.py` / `v7_cont5_run.py` / `verify_onlyadd.py` —— 新增类、训练、独立复核脚本
- `verify_onlyadd_{H,I}.json` —— 从落盘权重重跑的复核结果

结论边界（不粉饰）：纯度定义与便宜逐条通过、`all_verified=true`；
但 Q3/L5 十档全部 FAIL，「解决所有问题」不成立；最好 3gram 0.1876，
离真实文本 0.9836 差 0.796。README 全文、两台旋钮表、
「新主架构端到端梯度真训尚未执行」、350m/1b/3b 与 FLORES/XTREME/MMLU 空白、
固定状态负载超 O(d) 饱和与 1M token SNR<1 定理级边界、云端反例口径
**全部不变、不冲抵、不删除**。
