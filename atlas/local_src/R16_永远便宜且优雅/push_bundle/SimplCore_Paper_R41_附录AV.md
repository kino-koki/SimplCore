## 附录 AV（R41）：按需内容寻址通道的零误答契约与触发边界

任务：先写 `N` 个 `[WR,k0,k1,v]`（KEY×KEY→VAL），再发
`[REQ0,REQ1,q0,q1,v]`；真请求的 q 是某 key 的 1-token 带噪版本，
假标记 q 低相似。目标在 q1 位置输出对应 value。

**定理 L**：令 `𝒦` 为 WR 引导注册出的 key 集合（请求块因无 WR 引导
永不进入 `𝒦`）。生成时约束 `q ∉ 𝒦`，故
`max_{k∈𝒦} sim(q,k) = 1`，且达到该最大值的候选中必含真 key `k*`。
查找规则：收集全部 `sim==1` 候选，仅当其 value 集合 `|V|=1` 时返回该值，
否则返回 `−1`（弃答）。若 `|V|=1`，因 `v(k*) ∈ V`，返回值必等于真 value。
⇒ `FALSE_ANSWER_RATE_ON_TRUE ≡ 0`，结构性成立，与 L、N、阈值无关。

**触发门**：4 个严格因果标量（请求模式 / 最佳 key 相似度 / q 是否在
KEY 区 / kv 密度）→ 5 参数 logistic。标签来自生成时的输入结构，
不读 `y_t`；改 `ids[t+1]` 后特征、冷存、决策全部逐位不变
（G2 dev 0.0）。阈值在 tune 网格按 REQ 子集 F1 选，固定后只在 test 报。

自然分布下假标记的 q 是随机 KEY 对，会偶然与某个真 key 共享一个
token ⇒ 与真请求在特征空间重叠，precision
0.7692；把假标记约束为与所有 key 的对应位都不等
（可分辨支持）后 precision 1.0000。
⇒「学会了何时检索」是**支持条件依赖**的命题，不是无条件成立；
R35 的 AUC=1.0 预筛不能替代这一界定。

**信息容量口径**：状态 = `layers × 2M` 复数 =
`4·layers·M = 128` 个实数（R40 报 64 为少乘虚部，此处修正）。
一个 `(key,value)` 对需 `log2(28²·29) = 14.47` bits，
N 对线性增长，保守 1 bit/real 口径下临界 N =
9。但维数下界**不足以证否**，严格依据仍是
R14/香农；本附录不冒充不可行定理。

边界：合成内容寻址流，不是 RULER/Needle/真实检索日志；通道是系统层，
结论不外推到 LM 主干质量。真实 benchmark、1B+ 语料、完整 Transformer
对照、HIP 后端、硬件 cycle、O(N) host 冷存实测、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`，不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
