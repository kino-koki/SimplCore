# V8：10M 同口径台重跑最优档

> 产物前预注册 `docs/OMNI_10M_SAME_CALIBER_PREREG.md`；T1~T6 不放宽，不冲抵既有台。

规模 **10,000,000 token**（64 路并发 × 156250 步/路），语料 `corpus.txt` 确定性循环扩展；与既有 10M 台逐字同口径。

结论：**U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER**（T1=PASS / T2=PASS / T3=PASS / T4=FAIL / T5=PASS / T6=PASS）。

## 同台四臂

| 臂 | 每路状态(B) | 状态恒定 | us/tok 首→末 | 比值 | 数值有限 | 流式 bpc | 墙钟 |
|---|---|---|---|---|---|---|---|
| mamba3 | 1152 | 是 | 2.467→2.543 | 1.031× | 是 | 6.5851 | 25.4s |
| sgc-omni | 16064 | 是 | 9.554→9.563 | 1.001× | 是 | 6.4031 | 95.6s |
| omni-lever3 | 2857 | 是 | 14.884→14.763 | 0.992× | 是 | 6.4031 | 147.6s |
| omni-zero-pole | 2729 | 是 | 15.513→15.285 | 0.985× | 是 | 6.4031 | 152.8s |

相对 mamba3 的 `us_per_token`：

- mamba3: **1.0×** （状态 1.0×）
- sgc-omni: **3.761×** （状态 13.944×）
- omni-lever3: **5.805×** （状态 2.48×）
- omni-zero-pole: **6.011×** （状态 2.369×）

## T2 批量↔单路逐位对偶（12 档 × 2 臂）

- omni-lever3: readout max|Δ|=0.0000006，共有状态 max|Δ|=0.0000000，全档通过=True
- omni-zero-pole: readout max|Δ|=0.0000006，共有状态 max|Δ|=0.0000000，全档通过=True

## 诚实边界

- 本轮不重定义 U5a；T4 为假只是把「时间不劣」升级为 10M 同口径台下的实测结论，不撤销 V7 信息论下界结论。
- 建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径不冲抵。
- stream_bpc 是冻结 readout 的流式 held-out 读数，不与建模台 bpc 冲抵。
- 既有 docs/OMNI_10M_BENCH.json 原文件不改写；本轮另存新证据。
- 规模化真训 / torch 三形式 / GPU 内核仍为 NOT_EXECUTED。

- 既有 `docs/CLAIMS.md`、`README.md` §9 的判据、判负轴与边界不冲抵、不撤销；全部 `DENIED` / `NOT_EXECUTED` 条目原样保留。
