## 附录 AT（R39）：预注册 48-seed 定判与最小充分形态的负结果边界

R38 在 2 层 attention 对等对照下，等步数 block 协议 24 seeds 判
`INCONCLUSIVE`（CI [-0.0548, -0.0267] 下界略越 ±0.05 margin）。本附录不改架构、
不调超参、不改阈值，只把预注册样本扩到 48：前 24 复用 R38 确定性协议
（`MSSGC(decay_maxes=(1,1), tie_layers=False)` 与 `SGC2` 初始化、keys、
400 步 Adam 轨迹、bpc 逐位一致，dev 0.0），新跑 24–47 并合并。

block: Δ -0.0405 bpc、36/48、p=0.0003586、
CI [-0.0548, -0.0267] ⇒ **STRICT_WIN**；交错: Δ -0.0395、
40/48、p=1.653e-06、CI [-0.0511, -0.0275]
⇒ **STRICT_WIN**。增大样本是合法提高统计功效，非挑口径；若仍不进
margin 则如实保留 INCONCLUSIVE，不改 margin 凑 PASS。

命题 M（修正版）：设两层字典分别为 `make_basis(M,d_0)` 与
`make_basis(M,d_1)`，`d_0≠d_1`。阻尼谱并集相对 R38 基线 `(1,1)` 严格更宽
（0 → 0.4109），级联有效核半衰期
≥ 任一单层；每层状态仍 2M 复数 ⇒ 总 **1024 B** 与 `(d_0,d_1)`、与 L 无关，
参数与 MAC 与 R38 逐项相同。初版「并集严格宽于任一层」实测为 False
（dm=1 的 ρ 恒 e⁻¹，dm=4 的集合已包含它），已作废并如实记录
`rho_union_vs_widest_single_equal=True`。

然而 7 组预注册尺度对**全部**在 tune 上输给 (1,1)；权重绑定（2 层共享同一份
算子，参数 4570→3242）掉
+0.0313 bpc。分桶诊断（按目标距
上次出现距离分 5 桶）检验长尺度是否在远桶有可利用依赖，
`LONG_SCALE_HELPS_LONG_BUCKETS=False`。
⇒ 代数上成立的结构优势不必然转化为该语料上的质量收益；R38 的
「单一冻结尺度 + 两层独立参数」在此协议下已是充分形态。

边界：240KB 字符级 / V=58 / L=128 / 2 层 attention 对照 / NumPy CPU。
完整 Transformer、1B+ 真实语料与标准 benchmark、HIP 后端、硬件 cycle、
8M 实跑、更大语料下 `decay_max=1` 是否仍最优、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`、不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
