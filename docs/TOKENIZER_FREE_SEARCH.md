# 无 tokenizer 路径：已证伪与已登记路径（不删不藏）

> 与 `docs/SGC_H_LONGCONTEXT_SEARCH.md` 同一纪律。**所有**试过但没赢的
> 配置逐条登记，不允许只引用有利档。

## 架构修复与消融

| 路径 | 口径 | 结果 | 判定 |
|---|---|---|---|
| `arch_v4=False`（原架构） | 学内容诊断，200 步 / d64 / 2 层 | `learns_content=False`，贪心塌成 `'ha teh at hea nto urte…'`，distinct-3 0.108，最长重复 385 | 用户报告的问题**复现** |
| `arch_v4=True`（pre-RMSNorm 残差 + 逐位置 GLU FFN + final RMSNorm，零新增参数） | 同上 | `learns_content=True`，val bpc 4.0000→3.3938，采样 distinct-3 0.7663，unigram TV 0.1319 | **采用** |
| `arch_v5=True`（无参 token-id 派生字节相位调制，SGC 内容门原生扩展） | v4 同口径 unicode 档 | `+1.4580` vs v4 `+1.3922`，无增益、略负 | **判否、不采用** |

`arch_v5` 的设计意图：UTF-8 continuation byte 落 0x80–0xBF、leading
byte 落 0xC0+，低 6 位天然携带「码点内位置」信息；把该结构以固定频率
投影成 d 维加性相位去调制 IIR 注入，仍时不变、零参数、无打分。
实测**没能帮助字节流建模**，故不进入主架构，保留实现与读数供复核。

## 预算与 codec 对照（全部如实登记）

| 档 | 口径 | ascii 差 (no−char) | unicode 差 | 判定 |
|---|---|---|---|---|
| A (120/d32) legacy | equal_symbol | −0.0161 | +1.4386 | ascii 弱胜 / unicode 判负 |
| A (120/d32) legacy | equal_byte | −0.0161 | +1.4378 | 同上 |
| B (250/d48) legacy | equal_symbol | +0.0027 | +0.7279 | ascii 统计不可分 / unicode 判负 |
| B (250/d48) legacy | equal_byte | +0.0027 | +0.5628 | 同上 |
| A (120/d32) **v4** | equal_symbol | −0.0212 (CI 跨零) | +1.3922 | ascii 统计不可分 / unicode 判负 |
| A (120/d32) **v4** | equal_byte | −0.0212 | +1.3224 | 同上 |
| B (250/d48) **v4** | equal_symbol | +0.0188 | +0.5259 | 两档均判负 |
| B (250/d48) **v4** | equal_byte | 见产物 | 见产物 | — |

**关键观察**：修复前的 ascii「弱胜」只由 1/3 seed 驱动（−0.082 / +0.009 / …），
抗欠训后变 +0.0027、CI 跨零 ⇒ **是欠拟合假象，不是优势**。unicode 压力档
差距随训练预算单调缩小（~1.44 → ~0.73/0.56 → ~0.53），但方向不变。

## 口径陷阱（已量化，不得混报）

- char 臂评估的是「OOV 折叠后」文本，熵更低，除以原始字节数会**虚低**其 bpb；
  已加回 22 个不同 OOV 码点区分度的乐观信息损失下界（≈ +0.14 bpb）。
- `equal_symbol`（等 FLOP）与 `equal_byte`（等文本字节）各自成立、不得冲抵。
- `bpb` 与 `bpc` 不同口径。
- 贪心解码固有退化（最长重复 385）与采样能力各自成立；
  生产服务默认 `temperature=1.0` 采样，本来不用贪心。

## 边界

本文件是失败清单，不构成质量结论；各台与 V1/V2/V3 端到端真训表、
机制对照台、条件计算算力台、学内容诊断台各自成立、不得互相冲抵。
§9 诚实边界不撤销。
