# 新原语预注册：不依赖内容打分的槽置信度代理（`CONFIDENCE` 轮）

> **产物前固定**。本文件在任何读数产生之前写定；`confidence_check.py`
> 原样复算 M0–M6，任一闸 FAIL 则退出码非 0、不触发登记。
> 不按结果改判据、不按结果挑臂、不删失败 run。

## 1 命题与来源（不来自本轮读数）

`DECOUPLE_REPORT.md` 的收口含义给出明确出口：

> 「在现有原语集合与 25% 层数预算下，`v1-slim` / `u3-lti` 的 R=W=2 已是
> 这台上的最优形态……要再进一步需要**新原语**（例如不依赖内容打分的
> 槽置信度代理），并重新产物前预注册；本轮不实现、不宣称。」

同时 L6 归因证明：**固定 W=2，R 2→3→4 时 EM 单调下降，
读出侧等权累加本身稀释信号**；而"按置信度加权"若用 `codec.chk`
内容打分会破掉纯度 `(0,0)`。

本轮的新原语：**用状态里已存在的确定性计数 `st['freq']`（写入命中计数）
构造读出权重**，不做任何内容成对打分、不引入新状态、不改写入侧。
`occ` 仍是 0/1 确定性门；`freq` 是纯计数，与 SGC 二阶 IIR 状态存信号
同性质，属时不变/确定性原语 ⇒ 纯度台账保持 `(calls,dyn)=(0,0)`。

### 单一变量控制

只在 readout 把等权换成**均值归一化的置信度权重**：

```
w_p = conf(freq[jj]) / mean(conf(freq[jj']) for 命中槽 jj')
outs += w_p * st['V'][jj]      # ∑w_p = 命中数，与等权版总权重相同
den  = 命中数                  # 硬路由判定不变
r    = codec.val_proj.T @ (outs / den)
```

`conf` 全等时 `w_p ≡ 1`，与 `u3-lti` **逐位一致**；`unit(r)` 之后
只有方向随置信度改变。写入侧、`alphas` 遗忘、`st['pj']/st['pt']`、
状态字典结构、硬路由 `den>1.0` 判定**一字不改** ⇒ 状态字节、纯度、
台内成本口径不变，只有"读出侧置信度"这一个变量。

## 2 臂与阶梯（产物前写死，全部列出）

| 臂 | conf(f) | 性质 |
|---|---|---|
| `u3-lti` | 等权（w≡1） | 基线，`PurityReclaimLayer('lti')` 逐位复刻 |
| `c1-sqrt` | √f | 弱置信度倾斜 |
| `c2-log` | log(1+f) | 中置信度倾斜 |
| `c3-freq` | f | 强置信度倾斜 |
| `c4-inv` | 1/(1+f) | **反向负对照**：新鲜绑定优先 |
| **`c5-selmax`（候选）** | 硬选择 max(f) 的命中槽 | 自适应 R=1，直接消除等权稀释 |

候选由本文件 §1 的**归因推论**指定（读出侧稀释是主要稀释源 ⇒
消除等权累加比换加权曲线更根本），**不是按本轮结果挑臂**。
`c1–c4` 是阶梯与负对照，`c4-inv` 用于证伪"任意置信度都变好"。

档位与 `PURITY_RECLAIM_PREREG.md` 完全一致：recall
`L∈{256,1024,2048} × pairs∈{4,8,16} × 3 seeds`，
quality `L∈{128,256,512} × 3 seeds`；`n_train/n_eval=36/24`，
`qn_train/qn_eval=16/12`。六臂 × (9+3) 档全列。

## 3 判据 M0–M6（产物前固定）

| 闸 | 判定 |
|---|---|
| **M0 台架一致性** | 基线 `u3-lti` 的 9+3 档 EM/bpc 与 `vendor/PURITY_RECLAIM_RESULTS.json` 的 U3 12 档**逐位相同**；`prereg_sha256 == sha256(CONFIDENCE_PREREG.md)` |
| **M1 纯度守卫** | 候选 `(paired_score_calls, dynamic_content_writes)=(0,0)`，`paired_score_layers ≤ 1`，源码 AST 守卫 0 命中（禁 softmax / q_proj / k_proj / v_proj / rope / k_cache / v_cache 等），无 `(L,L)` 打分；`guard.scan_source_attention_free` 0 命中 |
| **M2 更强（主判据）** | 候选 − 基线**逐 item 配对差** CI95 **下界 > 0**（648 对，`PB.boot_ci`） |
| **M3 状态不增** | 12 档候选 `state_bytes == 19552 == 基线`，与 L 无关 |
| **M4 便宜** | 候选台内 `us_per_token ≤ 1.1 ×` 基线（各 recall 档最大值），且 `≤ 3 × p0` |
| **M5 质量不劣化** | 候选 − `p0-sgc` 的 bpc 差 CI95 **上界 ≤ +0.05**（108 窗） |
| **M6 不挑档** | recall 9 档 EM 差 `≥ −0.05`；quality 3 档 bpc 差 `≤ +0.05`；阶梯全列不删档 |

**触发条件**：M0–M6 全 PASS ⇒ 登记
「新原语帕累托改进：在不改纯度/状态/写入侧的前提下进一步提升召回」，
并在 `ITERATION_REPORT.md` 追加一段；**不写 mixer 白名单、不改注册表/主名、
不改 torch 算子、不改 main、不改 §9 / CLAIMS.md 原表行**。
任一闸 FAIL ⇒ 如实登记判负、不追加正面 CLAIMS 条目、不修改任一既有结论。

## 4 复算与纪律

- `confidence_probe.py --out CONFIDENCE_RESULTS.json` 只产生读数；
  `confidence_check.py` 只读读数、按本文件原样复算，输出
  `CONFIDENCE_CHECK.json`，退出码非 0 表示有闸判负。
- 判据产物前修订只允许发生在正式读数之前并留代次说明；
  复算实现修正只改口径、不改判据、不改读数，并如实登记。
- 署名恒 `kino-kino`；与 `PURITY_RECLAIM` / `FINAL_OPT` / `DECOUPLE`
  及既有各台**并列登记、不冲抵**；既有判据结论一字不改。

## 5 边界（必须随任何结论一起读）

- **冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；
  2 vCPU / 无 torch / 无 GPU；L ≤ 2048，`us_per_token` 台内相对成本，
  绝对 wall-clock 不外推。
- 即使 M0–M6 全过，也**仅限本台**，不等于规模化真训结论；
  规模化真训（30–100M / 1B token、官方基线内核、预注册五闸门）
  仍是唯一未关的判定场，状态 `NOT_EXECUTED`。
