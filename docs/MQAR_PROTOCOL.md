# X-mqar 协议（历史协议口径：`sgc-h`）

> **【名字收口注 · 2026-12-16】**：标题与正文的 `sgc-h` 是**历史协议口径**下的
> 召回通路名，现为兼容别名；唯一主名是 `sgc`，长上下文本干由
> `sgc_h_long_enabled` 开关融入 `README.md` §1.1 所述的同一份实现。
> 本协议的三条闸门与历史读数逐字保留、按当时状态读。

MQAR（Zoology, arXiv:2312.04927）检验的是**按内容取址**：给定 query，
从历史里取回对应 key 的 value。ppl 是混合指标，不能替代这个判别性评测。

## 三条闸门（沿用，不因换臂放宽）

1. **X-above-chance**：非 `sgc` 臂的准确率必须显著高于 chance + 0.10；
2. **X-param-budget**：参考臂非嵌入参数不少于参与对照的每个臂
   （`match_reference_ffn` 按最大臂解 ffn，向上取整到 8 的倍数）；
3. **参考臂必须有位置编码**：`equal_budget.TransformerBaseline` 无位置编码会
   在 MQAR 上退化到 chance 附近，必须用带 RoPE 的参考臂。

## 当前臂

默认 `--arms sgc,sgc-h,ref`。`sgc-h` 为哈希寻址定容表：冻结 LSH 位码 →
确定性桶号 → 单槽 gather；多探针 + 逐槽校验门消解冲突；
insert-if-absent（取最早写入）挡住 filler 段对真绑定的覆写。
无 softmax、无 Q/K/V 三投影、无跨槽归一化权重、无随 L 增长的表；
常驻状态 `(S+1)(code_dim+tag_dim)·4 B` 与 L 无关，整段/流式逐位一致
（fp32 < 6e-7），长序列训练无 Python 逐步循环。

```
python -m simplcore.core.eval.mqar --arms sgc,sgc-h,ref --pairs 4 \
 --steps 300 --batch 32 --dim 64 --layers 2 --out /tmp/mqar.json
```

本支线 120 步 / 1 seed 读数：sgc 0.055 / **sgc-h 0.980** /
RoPE attention 参考臂 0.246 / 随机 0.0625；非嵌入参数对齐
（sgc-h 132,682 → ref ffn 264）。

真源码实验室对照（300 步 / 3 seeds / dim64 / 2 层）：
mqar v64 0.9974（归档 sgc-d 0.6198）；mqar_hard v128 0.9805（0.2396）；
precise_pointer 1.000（1.000）。S=128 档 0.963 / 0.954，
L=4096 单步壁钟 0.665s 对 sgc-d 2.238s（3.36×）。

## 边界

- 这些仍是 synthetic 读数（`claim_eligible_real_corpus=false`），
  只作机制与召回证据，不说明语言建模质量；
- 归档 `sgc-d` 时代的完整协议、已证伪路径与 `delta_shift` 陷阱见
  `atlas/legacy_mixers/docs/MQAR_PROTOCOL_sgcd.md`；
- `--delta-shift` 保留为兼容占位，当前臂不消费。
