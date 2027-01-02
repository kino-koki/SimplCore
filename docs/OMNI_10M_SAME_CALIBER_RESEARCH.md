# V8：把「时间不劣」搬上 10M 同口径台

> 承接 `docs/OMNI_ABSOLUTE_CHEAPER_RESEARCH.md` §5 路径 3 与 V7 遗留的
> `NOT_EXECUTED` 子项，**显式重开一轮**。
> 产物前预注册：`docs/OMNI_10M_SAME_CALIBER_PREREG.md`（T1~T6，不放宽）。
> 实证：`docs/OMNI_10M_V8.json` / `.md`、
> `scripts/omni_10m_lever3.py` / `scripts/omni_10m_v8_bench.py`。
> 既有 `docs/OMNI_10M_BENCH.json` 原文件不改写；不冲抵、不撤销任何既有结论。

## 结论

`U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER`（T4 FAIL）。
在**与既有 10M 台逐字同口径**（10,000,000 token、64 路并发、
156250 步/路、同 corpus 循环扩展、同 codec、同 ridge readout、
同流式 held-out bpc）下，把最优档搬上去实测：

| 臂 | 每路状态 | 相对 mamba3 | us/tok | 相对 mamba3 | 流式 bpc | 状态恒定 | 数值有限 |
|---|---|---|---|---|---|---|---|
| `mamba3` | 1152 B | 1.000× | 2.543 | 1.000× | 6.5851 | 是 | 是 |
| `sgc-omni`（折叠历史档） | 16064 B | 13.944× | 9.563 | 3.761× | 6.4031 | 是 | 是 |
| `omni-lever3` | 2857 B | 2.480× | 14.763 | 5.805× | 6.4031 | 是 | 是 |
| `omni-zero-pole`（最优） | **2729 B** | **2.369×** | 15.285 | **6.011×** | 6.4031 | 是 | 是 |

三个 Omni 档的 `stream_bpc` 全部 **6.4031**，与既有 10M 台读数逐位一致，
相对 mamba3 质量领先 **0.182 bpc**（T5 PASS）。
即：**状态压到 2.369× mamba3、质量逐位不劣的代价，是时间 6.011×**。

## 本轮新增的可比结论

1. **「时间不劣」不再只是建模台/step 中位口径**：在 10M 流式台这个
   mamba3 的 1.527→2.543 us/tok 所属口径下，最优档实测 15.285 us/tok，
   T4 明确 FAIL。V7 §5 路径 3 的遗留 `NOT_EXECUTED` 子项已执行完成。
2. **状态-时间的真实交换率首次同台可量化**：相对折叠历史档，
   `omni-zero-pole` 省 **83.01%** 状态（16064→2729 B），
   时间 **+59.83%**（9.563→15.285 us/tok）；质量 bpc 逐位不变。
   这是"换时间不换质量/换内存"在 10M 同口径台上的实测版，
   不与建模台 us/tok、step 中位耗时冲抵。
3. **批量公式忠实性已证**：T2 的 12 档对偶 × 2 臂，
   批量 nb=1 与单路 arm 的 readout max|Δ| = **6e-7**（≤2e-5）、
   共有状态 max|Δ| = **0**。新 `BatchLever3` / `BatchZeroPole`
   与 V3/零极点消去单路实现逐式同构，不是另写一套近似。
4. **长流稳定性**：四臂 `state_constant=True`、`all_finite=True`，
   `throughput_ratio` 分别在 0.985~1.031 之间；10M token 长流下
   状态字节恒定、吞吐不发散、数值不溢出。

## 判据如实登记

T1 PASS / **T2 PASS** / T3 PASS / **T4 FAIL** / T5 PASS / T6 PASS。
T4 为假只是把「时间不劣」升级为 10M 同口径台下的实测结论，
**不撤销** V7 的 `NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY`
信息论下界结论（那是状态字节侧的必要条件），两者并列登记。

U5a 原文要求「状态 ≤1152 B **且** 时间不劣」：本轮状态侧 2729 B
（2.369×）、时间侧 6.011×，**两侧均不达**；
结合 V7 的 B_min=1514.8 B > 1152 B，U5a 在
状态侧（信息论下界）与时间侧（10M 同口径实测）**各自独立地被封死**。

## 口径与边界（必须随结论一起读）

- 本轮 `sgc-omni` 重跑 9.563 us/tok、`mamba3` 2.543 us/tok（3.761×），
  与既有 `OMNI_10M_BENCH.json` 的 6.615 / 1.567（4.221×）有机器负载差异，
  **如实登记、不冲抵、不回填、不挑档呈现**；同轮内四臂比较才有效。
- `stream_bpc` 是流式路径上冻结 readout 的 held-out 读数，
  与建模台 `bpc` / `us_per_token`、step 中位耗时三种口径互不冲抵。
- 冻结表字节属构造期参数，不计常驻状态；换 codec 族 / 连续输入 /
  换 tokenizer 不自动外推。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`，
  静态自证不得代替；本轮仍是冻结混合器 + 闭式 ridge readout 的**机制对照**。
- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径、
  T6/T9 下界与全部历史判负档保持原状。

## 还能做什么（需再开一轮，不冲抵）

1. 换台架口径：把 10M 台的 readout 从冻结 ridge 换成端到端梯度真训
   （改台架，须产物前预注册）；
2. 换硬件口径：torch 三形式 + GPU 内核，需真机环境，静态自证不得代替；
3. 换判据：显式放宽 U5a 的时间或状态阈值并登记口径变更，
   但那已是重定义而非"零成本解决"。
