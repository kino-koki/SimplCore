# 独立第三方复现补充包（v1–v8，2026-11-26）

> **定位**：外部独立复现与边界核验，**不是**仓库作者的工作，也**不是** SOTA 主张。
> 与主仓 README 的免责声明一致：所有「优于 Transformer」的主张都是机制层结构性质
> （可运行断言），不是实测的质量结论。本包的核心结论恰恰是**质量轴「完全超越」不可达**。

## 一句话结论

在完全保留 SGC 特性（静态 Toeplitz 核 `ψ_m[τ]`、FFT↔IIR 双形式、O(1) 定态、
无位置表 / 无 max_len / 无 KV cache）与仓库纯度闸门的前提下：

- **成立**：成本 / 可行性 / 纯度 / 确定性四轴完全超越；长度外推质量在
  「attention 未做长度课程」时稳定严格优 −0.46 ~ −0.76 bpc（8 checkpoints × 3 seeds）。
- **不成立**：质量三轴「完全超越」不可达（稳定区间 0，课程版亦为 False）；
  同分布 A1 在 400–6000 步全区间 +0.058 ~ +0.180 bpc 未达不劣；
  不规则 dt A3 不稳定；A2 优势在对手做长度课程后归零（−0.725 → +0.002）。

## 目录

| 文件 | 说明 |
|---|---|
| `极限优化后_最终实测报告.md` | **最终报告**（v7+v8，超越与不足全列出） |
| `完全超越_最终边界报告.md` | v6 边界判定（含被 v7 推翻的旧结论，保留留档） |
| `SGC冻结外挂_超越与不足_完整报告.md` | 首轮外挂方案报告 |
| `limit_test_v8.py` / `limit_test_v8_results.json` | 步数曲线 / 课程对照 / 长 L 绝对 bpc 诊断 |
| `limit_optimize_v7.py` / `limit_optimize_v7_results.json` | O1–O7 极限优化 + 13 配置网格 |
| `decisive_v6.py` / `decisive_v6_results.json` | 过完备谱基字典 M∈{256,512,1024} |
| `final_decisive.py` / `final_decisive_results.json` | 自由度计数 / 确定性可行性判据 |
| `complete_beyond_v4.py` / `..._results.json` | 自由度补满 + REAL_RUN 复杂度扫描 |
| `complete_beyond_v3.py` / `..._results.json` | 全公平化（共享旁路 / ALiBi / bigram 绑定） |
| `complete_beyond.py` / `..._results.json` | v1/v2 迭代留档 |
| `sgc_sidecar_final.py` / `..._results.json` | 首轮 SGC 冻结 + 三旁路外挂 |
| `push_gate.json` | 推送前可复现性门禁结果 |
| `repo_corpus.txt` | 语料快照（源：仓库根目录 `corpus.txt`，sha256 `5b845410a64f…`） |
| `repo_simplcore_core_arch_purity.py` | 守卫快照（源：`simplcore/core/arch/purity.py`，sha256 `615980374486…`） |

## 复现

```bash
cd repro/independent_v8
python push_gate_check.py            # 可选：门禁复核
python sgc_sidecar_final.py
python complete_beyond.py
python complete_beyond_v3.py
python complete_beyond_v4.py
python final_decisive.py
python decisive_v6.py
python limit_optimize_v7.py
python limit_test_v8.py             # 最慢（6000 步 × 3 seeds）
```

依赖仅 `numpy`。全部脚本已做**自包含处理**（自动 `chdir` 到脚本目录、
依赖文件相对读取），可从任意 cwd 调用；全部 seed / 环境 / sha256 写入各 JSON 的
`fingerprint`。已实测：独立复跑数值字段零差异；两臂反传中心差分 ~5e-11；
FFT↔IIR 5.3e-15；真调用仓库 `purity.py` 的守卫 12/12 PASS。

## 证据分级

`REAL_RUN` 本机实跑 ｜ `IDENTITY` 解析/闭式等价 ｜ `LEDGER` 复杂度/内存账本
｜ `ORACLE` 对照臂上界 ｜ `NOT_MEASURED` 明确未测。

## 必须随结论一起读的限定（不得删减）

1. **等价实现，不是仓库源码执行**：沙盒无 torch，全部主干为 numpy fp64 数学等价黑盒。
   CI **真调用**了仓库 `purity.py` 的函数，但**没有跑仓库 pytest 套件**。
2. **真实语料极小**：仓库 `corpus.txt` 240 KB、62 字符词表、D=32、L≤384、最多 6000 步。
   PPL / 通用 LM 质量结论不适用。
3. **对照臂非完整 Transformer**：单层 attention + ALiBi + 可学位置表(384) + RMSNorm；
   无多头 / FFN / 堆叠 / 真实 tokenizer。
4. **A2 优势是条件性的**：来自 attention 位置表未在长 L 训练；课程后归零。
5. **1B+ / 中文 / LRA / 长文档 / 多 needle / 层级运算完全未测**；
   精确逐字指向仍是 O(1) 定态的信息论上限（主仓 README 自承）。
6. **fp16/bf16、长核误差累积、HIP 16-op 契约、`--train-chunk`、多卡 DDP 未测**。
7. **无第三方独立复现**：本包为单一沙盒内自洽复现，未经同行评审。
8. **三次自我推翻均留档**：v1 的 A3 假赢、`final_decisive` 的「纯结构上限」、
   v6 的「M=512 parity」；v4 的 2s wall-clock 判据因复跑翻转已弃用。

## 迭代中确认的工程修正（全部在纯度内，核一字未动）

`O1` 因果长度归一化 `n[t]=(t+1)^−α`（O(1) 标量计数器）
`O2` 补 residual `X@Wres.T`（对齐 attention 臂）
`O3` RMSNorm 两臂共享 γ
`O4` 长度课程（两臂都做）
`O5` 13 配置网格
`O6` 步数 800 → 4000 → 6000 + attention 2× 对照
`O7` 3 seeds + 中心差分梯度 + 独立复跑

诊断实跑：修复前 SGC ‖Y‖ 随 L 从 30.58 漂到 275.42，attention 稳定 1.70~1.89；
且早期 SGC 臂漏了 residual，属公平性缺陷，已补。
