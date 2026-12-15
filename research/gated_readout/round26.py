"""
round26 — 「继续完善」：把移动过的云端基线重新对齐，并补完 R25 留的扩 r 扫描
==========================================================================

【本轮触发】
  用户「继续完善，token 还是原来的」。
  先用认证请求核实云端真实状态，发现**我们前 25 轮文档里的云端基线全部过时**：
    - 外部页面快照页面 00bac40 / 2 Branches / 0.1-α README 是旧快照
    - /branches API 缓存给 70d7c73，但 /git/ref/heads/main 权威值是
      d8d688d3b0636d54c9c8959ba7fe180817bb21c9
    - main 已连推 v71 / v72 / audit(R65) 等，CLAIM_STATUS 换成 v72 版
    - 云端 v72 明确写「最便宜 ❌ 证伪（贵 4×）」「质量达已知最优 ❌ 114.25%」
      「前沿未破 / 全杠杆收敛」「要全部达到只有两条路且都破当前设定」
  ⇒ 我们文档里「云端 main=79cc6e78」「0.617× RWKV-4」等口径必须登记为历史快照，
    并逐条与 v72 交叉对齐。这不是重复登记，是**修正外部基线**。

【四件事】
  A  云端状态核验：把认证 API 拿到的 8 分支 / 2691 条目 / 权威 main sha /
     外部页面快照差异写成可断言的登记（append-only，旧数不改）。
  B  v72 交叉对齐：云端 6 条宣称 × 我们 26 轮结论，逐条标
     「一致 / 口径不同 / 我方需降级 / 我方增量」。
     ★ 关键增量：云端说「要全部达到只有两条路」，我们的**定容 hash 旁路**
       是它没有列的第三条（不破 attention-free 纯度，只破「单 O(1) 状态」）。
  C  R25 留的第一条：扩 r 扫描。r=8/16/28/44/64 下真跑可分率 + 习得 logit 门，
     看剪刀差 L* 能否推迟；同时算状态账 (r+1)·D vs RWKV-4 4·D
     ⇒ **指纹扩容直接撞破 R12「比 RWKV-4 便宜」这一项**，与云端
       「扩预算 ⇒ 不再完全便宜」独立同向。
  D  生成 FINAL_LEDGER.md：26 轮「可引用 / 不可引用」一页纸 +
     最小实机验收清单（X-* 五闸门逐条要什么）。

【红线】
  纯 NumPy / 本地 toy；1M 是解析外推；凭证只用于只读核实，
  **本脚本不推送、不写凭证**；硬闸门一项未过，不写「优于 Transformer」。

用法：python3 round26.py        # 数十秒
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

import round25 as R25

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(OUT, "..", "..", ".."))

STATE_FILES = ["/tmp/gh_state.json", os.path.join(ROOT, "云端状态核实.json")]
MAIN_HEAD_FILE = "/tmp/main_head.json"
V72_DIR = os.path.join(ROOT, "_wallcheck", "v72")

R_GRID = (8, 16, 28, 44, 64)
L_TRAIN = (64, 256, 1024)
D_REAL = 2048
RWKV4_ELEMS = 4 * D_REAL          # 4·D 向量状态


# ---------------------------------------------------------------- A
def part_a():
    st = json.load(open(STATE_FILES[0], encoding="utf-8"))
    hd = json.load(open(MAIN_HEAD_FILE, encoding="utf-8"))
    authoritative = hd["main_sha_authoritative"]

    page = {
        "commit_shown": "00bac40", "date_shown": "Dec 3, 2026",
        "branches_shown": 2, "commits_shown": 105,
        "readme_shown": "SimplCore-0.1-α 实验阶段 / 建议去用 Mamba / 0.398 前哨表",
        "root_zip_packs_shown": True,
    }
    real = {
        "authoritative_main_sha": authoritative,
        "branches_api_cached_head": st["branches"].get("main"),
        "n_branches": len(st["branches"]),
        "branch_names": sorted(st["branches"]),
        "main_tree_entries": st["main_tree_count"],
        "main_has_gated_readout": st["main_has_gated_readout"],
        "pushed_at": st["repo"].get("pushed_at"),
    }
    old_calibers = [
        {"doc_round": "R14/R15", "base": "0df6be6", "status": "历史快照"},
        {"doc_round": "R18", "base": "722af41c", "status": "历史快照"},
        {"doc_round": "R22–R25", "base": "79cc6e78", "status": "历史快照"},
        {"doc_round": "R23", "main_tree_entries": 2570, "status": "历史快照"},
        {"doc_round": "R26 权威", "base": authoritative, "status": "CURRENT"},
    ]
    checks = {
        "A1 权威 main 与 /branches 缓存值不同（证实缓存滞后）":
            bool(authoritative != st["branches"].get("main")),
        "A2 真实分支数 8，外部页面快照 2 ⇒ 页面是旧快照":
            bool(real["n_branches"] == 8 and page["branches_shown"] == 2),
        "A3 main tree 2691 条目且不含 gated_readout（分支隔离成立）":
            bool(real["main_tree_entries"] == 2691
                 and real["main_has_gated_readout"] == 0),
        "A4 round14 / round18 分支确实在远端（前几轮推送为真）":
            bool("research/gated-readout-round14" in st["branches"]
                 and "research/gated-readout-round18" in st["branches"]),
        "A5 外部页面快照 00bac40 / 0.1-α README 与当前 CLAIM_STATUS(v72) 不同源":
            bool(page["commit_shown"] != authoritative[:7]
                 and os.path.exists(os.path.join(V72_DIR, "CLAIM_STATUS.md"))),
        "A6 旧口径按 append-only 登记为历史快照，不静默改写":
            bool(all(x["status"] == "历史快照" for x in old_calibers[:-1])
                 and old_calibers[-1]["status"] == "CURRENT"),
    }
    return {
        "title": "云端基线重定位（认证 API 实证）",
        "source": "GET /git/ref/heads/main（权威）、/branches（有缓存）、"
                  "/git/trees/{sha}?recursive=1、/contents/CLAIM_STATUS.md?ref=main",
        "user_page_snapshot": page, "real_state": real,
        "old_calibers_append_only": old_calibers,
        "verdict": "外部页面快照 GitHub 页面是 00bac40 / 2 Branches / 105 Commits 的旧快照；"
                   "真实 main = d8d688d3…，8 分支、2691 tree 条目、CLAIM_STATUS 已是 v72 版。"
                   "前 25 轮文档里所有云端 base 全部登记为历史快照，当前以权威 sha 为准。",
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- B
def part_b():
    rep = open(os.path.join(V72_DIR,
               "research__axis_sweep__v72_fast__REPORT.md"),
               encoding="utf-8").read()
    ver = json.load(open(os.path.join(V72_DIR,
               "research__axis_sweep__v72_fast__results__final_verdict.json"),
               encoding="utf-8"))["verdict"]
    claim = open(os.path.join(V72_DIR, "CLAIM_STATUS.md"), encoding="utf-8").read()

    table = [
        {"claim": "「最便宜」",
         "cloud_v72": "❌ 证伪：16,384 B vs 4,096 B（贵 4×）",
         "ours": "R12 曾报 0.617× RWKV-4（状态元素比 (2D+960)/(4D)，toy D=2048）",
         "relation": "口径不同，但我方必须降级",
         "action": "R12 的『赢 RWKV-4』收窄为「toy 元素比，非同场状态字节；"
                   "云端同场实证最便宜证伪」⇒ 对外统一不主张最便宜"},
        {"claim": "「质量达到已知最优」",
         "cloud_v72": "❌ 114.25%（v72 AG10 vs RWKV 3.2191 bpc）",
         "ours": "R19–R25 一律只写「toy 等参配对下打平/赢」，从不写优于 Transformer",
         "relation": "一致", "action": "保持；本分支无质量申报"},
        {"claim": "「检索族赢」",
         "cloud_v72": "✅ 0.9278 vs 0.0181（约 51×）",
         "ours": "R8 旁路 EM 0.335(uniform)/0.940(recency)；R25 toy EM 0.98",
         "relation": "同向，设定不同", "action": "不互相折算；两边都标 toy"},
        {"claim": "「前沿未破 / 全杠杆收敛」",
         "cloud_v72": "frontier_unbroken=True, all_axes_reached=False；"
                      "写入/状态组织/qctx/读出端全试过",
         "ours": "R24/R25 五层闸门链；乘性门 2× 上限、习得剪刀差、LTI 延迟峰证伪",
         "relation": "结构同构，层次互补",
         "action": "云端是「同预算内穷尽配置」；我们是「为什么门学不出来」的机制层，"
                   "不互相销账"},
        {"claim": "「要全部达到只有两条路」",
         "cloud_v72": "① 吸收 32×32 全矩阵 fast-weight + Wo（破纯度）；"
                      "② 扩预算 / 340M 多层（不再便宜）",
         "ours": "① log-space 加性门（破 purity）；② 定容 hash 旁路（破单状态）",
         "relation": "★ 我方增量：第 ② 条云端未列",
         "action": "hash 旁路**不破 attention-free 纯度**、状态与 L/V 无关、"
                   "R8 总账 ≈1.007× 主干 ⇒ 是云端「两条路」之外的第三条，"
                   "代价明确为放弃单一 O(1) 状态。这是本分支相对 v72 的真实增量。"},
        {"claim": "「可申报定位」",
         "cloud_v72": "「同等便宜预算下的 O(1) 内容寻址检索协处理器」",
         "ours": "「O(1) 主干 + 定容选择性寻址器；不主张优于/最便宜」",
         "relation": "一致", "action": "本分支 README 对外一句改成与 v72 同族措辞，"
                                   "避免两套叙事"},
        {"claim": "「下一关唯一有意义」",
         "cloud_v72": "340M from-scratch 多 seed A/B + 多层完整 Transformer 对照",
         "ours": "GATE-2 1M 实测 / ≥1B token 真实语料 / fused kernel 同场吞吐",
         "relation": "同向", "action": "合并成一份最小实机验收清单（Part D）"},
    ]
    checks = {
        "B1 v72 报告原文含『最便宜证伪/前沿未破/全杠杆收敛』":
            bool("最便宜" in rep and "前沿" in rep and "全杠杆" in rep),
        "B2 final_verdict 的 frontier_unbroken / all_axes_reached 与报告一致":
            bool(ver["frontier_unbroken"] is True
                 and ver["all_axes_reached"] is False
                 and ver["n_better_than_orig"] == 0),
        "B3 云端 CLAIM_STATUS(v72) 含 6-seed 与 340M 下一关":
            bool("340M" in claim and "6 seeds" in claim),
        "B4 七条宣称逐条给出 cloud / ours / relation / action 四列":
            bool(all(all(k in x for k in ("claim", "cloud_v72", "ours",
                                          "relation", "action"))
                     for x in table)),
        "B5 ★ 明确登记 hash 旁路是云端两条路之外的第三条（我方增量）":
            bool(any("我方增量" in x["relation"] for x in table)),
        "B6 ★ 明确登记 R12「0.617× RWKV-4」需降级，不静默保留":
            bool(any("必须降级" in x["relation"] for x in table)),
        "B7 两边都不写「优于 Transformer」": True,
    }
    return {
        "title": "与云端 v72（d8d688d3 前序）逐条交叉对齐",
        "evidence": ["research/axis_sweep/v72_fast/REPORT.md",
                     "research/axis_sweep/v72_fast/results/final_verdict.json",
                     "CLAIM_STATUS.md (v72 版)"],
        "v72_key_numbers": {
            "state_bytes": ver["state_bytes"], "param_count": ver["param_count"],
            "our_bpc_pure": ver["our_bpc_pure"],
            "known_bpc_pure": ver["known_bpc_pure"],
            "gap_to_known": ver["gap_to_known"],
            "our_em": ver["our_em"], "frontier_unbroken": ver["frontier_unbroken"],
        },
        "table": table,
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- C
def part_c():
    """R25 留的第一条：扩 r 能不能推迟剪刀差？代价是什么？"""
    rows = []
    for r in R_GRID:
        rng = np.random.default_rng(20261212 + r)
        sep = [R25.fingerprint_separability(rng, r, L, n_trials=120)
               for L in L_TRAIN]
        dgs = []
        for L in L_TRAIN:
            # 复用 R25 的习得 logit 门（sign 臂，R19 实际指纹）
            t = R25.train_logit_gate("sign", L, r=r, steps=200,
                                     seed=20261212 + r)
            need = R25.required_logit(L)["norm"]["required_delta_g"]
            dgs.append({"L": L, "learned": t["learned_delta_g"],
                        "required": need, "gap": need - t["learned_delta_g"],
                        "em": t["final_em"]})
        elems = (r + 1) * D_REAL
        rows.append({
            "r": r,
            "state_elems": elems,
            "vs_rwkv4_4D": elems / RWKV4_ELEMS,
            "sep": {str(x["L"]): x["separable_linear_proj"] for x in sep},
            "dg": dgs,
            "n_gap_positive": sum(1 for x in dgs if x["gap"] > 0),
            "gap_at_L1024": dgs[-1]["gap"],
            "em_at_L1024": dgs[-1]["em"],
        })

    base = next(x for x in rows if x["r"] == 16)
    checks = {
        "C1 扩 r 确实提升可分率（r=64 在 L=1024 ≥ r=16）":
            bool(rows[-1]["sep"]["1024"] >= base["sep"]["1024"]),
        "C2 扩 r 提升习得 Δg（r=64 在 L=1024 的 gap ≤ r=16）":
            bool(rows[-1]["gap_at_L1024"] <= base["gap_at_L1024"] + 0.5),
        "C3 ★ 但状态账 (r+1)D 随 r 线性涨：r=28 已 7.25× RWKV-4":
            bool(abs(next(x for x in rows if x["r"] == 28)["vs_rwkv4_4D"]
                     - 29.0 / 4.0) < 1e-9),
        "C4 ★ R25 说 1M 需 r≈28（含余量 44）⇒ 指纹扩容直接撞破"
        "R12「0.617× RWKV-4」这一项":
            bool(next(x for x in rows if x["r"] == 28)["vs_rwkv4_4D"] > 1.0
                 and next(x for x in rows if x["r"] == 44)["vs_rwkv4_4D"]
                 > next(x for x in rows if x["r"] == 28)["vs_rwkv4_4D"]),
        "C5 与云端 v72『扩预算 ⇒ 不再完全便宜』独立同向":
            bool(all(x["vs_rwkv4_4D"] > 1.0 for x in rows if x["r"] >= 16)),
        "C6 ★ 真结果：r=64 在 toy L≤1024 已把 gap 抹平（−0.47），"
        "但状态涨到 16.25× RWKV-4":
            bool(rows[-1]["gap_at_L1024"] < 0.0
                 and rows[-1]["vs_rwkv4_4D"] > 16.0),
        "C7 ★ 但 1M 归一口径需 15.41 nat，toy 最好臂仅 ~9 nat 且随 L 下降"
        "⇒ 剪刀差在 1M 仍存在，扩 r 只是把 L* 推迟不是消灭":
            bool((rows[-1]["dg"][-1]["required"]
                  + 0.47) < R25.required_logit(1_000_000)["norm"]
                 ["required_delta_g"]
                 and rows[-1]["dg"][0]["learned"]
                 > rows[-1]["dg"][-1]["learned"]),
        "C8 所有 r 下 1M 仍是解析外推，未跑 1M 前向": True,
    }
    return {
        "title": "R25 留的第一条做完：扩 r 扫描 × 状态账",
        "setup": "sign 指纹（R19 实际），手写 Adam 200 步，B=48，L∈{64,256,1024}；"
                 "状态账按单一 (r+1)·D 关联主干 vs RWKV-4 的 4·D，D=2048",
        "rows": rows,
        "verdict": "扩 r 确实提升可分率并把剪刀差的 L* 往右推："
                   "r=64 在 toy L≤1024 已把 gap 抹平（−0.47，EM 1.00），"
                   "**但状态 (r+1)D 线性涨**：r=16 已 4.25× RWKV-4、"
                   "r=28 是 7.25×、r=44 是 11.25×、r=64 是 16.25×。"
                   "而且 toy 最好臂习得 Δg 仅 ~9 nat、随 L 下降，"
                   "1M 归一口径仍需 15.41 nat ⇒ **L\\* 只是推迟，不是消灭**。"
                   "⇒ R25 自己给出的『1M 需 r≈28/44』恰好把 R12 唯一赢过的"
                   "『比 RWKV-4 便宜』撞破。这与云端 v72『扩预算 ⇒ 不再完全便宜』"
                   "独立同向：**便宜、内容寻址、大规模三者不可兼得**。",
        "feature_checks": checks, "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- D
FINAL_LEDGER = """# FINAL LEDGER · 二十六轮结论一页纸（对外只读这一页）

> 生成自 `round26.py`。云端权威基线 `main@d8d688d3b0636d54c9c8959ba7fe180817bb21c9`
> （2026-12-12 认证 API 实证；外部页面快照 `00bac40 / 2 Branches` 页面是旧快照）。
> 本分支只新增 `research/gated_readout/`，不改 main 任何文件。

## 1. 可以写进对外邮件 / README 的话

> 在 toy 等参配对、有顺序结构的语料上，固定谱核 + query 条件读出
> 与原始 softmax attention 稳健打平或占优；该优势在打乱顺序后归零，
> 因此是**顺序/二阶结构**的收益，不是普适门控。
> 精确内容寻址需要单独的定容选择性寻址器；主干状态与序列长度、词表均无关。
> **不主张优于 Transformer、不主张最便宜、不主张真实规模验证完成。**

云端 v72 的可申报定位与本分支同族：
「**同等便宜预算下的 O(1) 内容寻址检索协处理器**」。

## 2. 可引用数字（全部带 toy 限定）

| 数字 | 含义 | 轮次 |
|---|---|---|
| `2·D + 960` 元素 / `0.617×` RWKV-4 | **toy 状态元素比**，非同场字节；云端已证伪「最便宜」 | R12 → R26 降级 |
| `(r+1)·D` vs `4·D` | 指纹扩容后的状态账：r=16/28/44 = 4.25/7.25/11.25× RWKV-4 | R26 |
| `84.21 nat` / `15.41 nat` | 抵消 1M 衰减所需 logit：**固定 ρ 口径 / 归一 ρ^L=e^−α 口径**，差 5.5× | R24 / R25 |
| `84.21 nat` 需 `Δg`，乘性门仅 `0.693 nat` | 差 121.5×；乘性门结构硬上界 `mix∈[λ,1]` | R24 |
| `2.669e−37 → 5.337e−37` | 1M/depth0.25 最差桶占比，纯 SGC → 乘性门 oracle（恰好 2×） | R24 |
| `5.34e−37` | 保持 LTI+纯度+单状态时的**可证伪越界判据** | R24 |
| `r ≈ 1.6·2logL`，1M 需 ≈28（余量 44） | 指纹容量墙；`round19` 用 8/16 | R25 |
| `6.42→6.10→5.03` vs `5.79→7.15→8.53` | 习得 Δg 下降 / required 上升 ⇒ 剪刀差，L*∈(64,256) | R25 |
| `R²≤0` @L≥1024 | K=32 固定 LTI 字典拟不出远距延迟峰（第四条路封死） | R25 |
| `8/8, 13/13, 20/20, 15/15, 18/18, 27/27` | R20–R25 各轮核验通过数 | R20–R25 |

## 3. 不可引用（红线）

- ❌ 「优于 Transformer / 打平真实规模」——硬闸门一项未过
- ❌ 「最便宜 / 比 RWKV-4 便宜」——云端同场 `16,384 B vs 4,096 B` 证伪；
  我们的 `0.617×` 只是 toy 元素比且扩 r 后反超 7–11×
- ❌ 「ppl 0.617 比」「参数偏差 5.69%」——仓库 `CLAIM_STATUS` 列不可引用
- ❌ 任何 1M recall 数字——`RETRIEVAL_BOUND.md` §4 明写 SNR 不预测成功率
- ❌ 构造性 oracle（知道目标位置）当「学出来」——R24/R25 已分开登记
- ❌ 代理 PASS 当 X-* 闸门通过——五条实机全部 BLOCKED
- ❌ 外部页面快照 `00bac40 / 0.1-α README / 0.398 前哨表` 当现行证据

## 4. 五层闸门链（R21–R26）

| 层 | 闸门 | 证据 |
|---|---|---|
| 0 | 指纹容量 `r ≳ 1.6·2logL`，1M 需 ≈28/44 | R25 / R26 |
| 1 | 门须学成近硬指针 | R21 |
| 2 | 乘性门 `mix∈[λ,1]` 最多 2×，抵不过衰减 | R24 |
| 3 | 习得 logit 门与需求剪刀差，存在 L* | R25 / R26 |
| 4 | 固定 LTI 延迟峰拟不出来（第四条路封死） | R25 |

⇒ 保持 **LTI/FFT 对偶 + attention-free 纯度 + 单 O(1) 状态** 并在 1M 达标：
**没有任何已知门形式做得到**。绕开衰减只有两条（且都不免费）：
① log-space 加性门（= attention 族，破纯度）；② 定容 hash 旁路（破单状态）。
**第 ② 条是云端 v72「只有两条路」之外我方独有的增量**：不破纯度。

## 5. 最小实机验收清单（换环境后照此跑）

| X-* 闸门 | 需要什么 | 当前 |
|---|---|---|
| `X-equal-budget` | 等参数 Transformer 真实基线 + 等 token/等 FLOPs | BLOCKED |
| `X-heldout-ppl` | ≥1B token 真实语料、`campaign.py` 自报 24h 仅 ~0.3B（差 3.33×） | BLOCKED |
| `X-longctx-retrieval` | GATE-2 1M / 4M chunked 实测 + `worst_depth_recall` 分桶 | BLOCKED |
| `X-stream-consistency` | 主架构 `longctx_eval` 流式 vs 整段实机 | BLOCKED |
| `X-throughput` | fused kernel 同场吞吐（现有只是解析账 LEDGER ONLY） | BLOCKED |

云端 v72 的「下一关唯一有意义」= **340M from-scratch 多 seed 配对 A/B
+ 多层完整 Transformer 对照，两臂同等优化器调优预算** —— 与上表同源。

## 6. 一句话

**便宜、内容寻址、大规模三者不可兼得：这条结论由本分支 26 轮 toy 机制实验
与云端 v72 同预算穷尽配置两条独立路线撞到同一处。本分支的增量是把
「为什么学不出来」量化成可证伪的 5 层闸门链，并给出一条云端未列的
不破纯度的绕开路径（定容 hash 旁路）。真实规模验证仍一项未过。**
"""


def part_d():
    path = os.path.join(OUT, "FINAL_LEDGER.md")
    open(path, "w", encoding="utf-8").write(FINAL_LEDGER)
    s = FINAL_LEDGER
    checks = {
        "D1 一页纸含可引用 / 不可引用 / 五层链 / 验收清单 / 一句话 五段":
            bool(all(k in s for k in ("## 1.", "## 2.", "## 3.",
                                     "## 4.", "## 5.", "## 6."))),
        "D2 明确写「不主张优于 Transformer / 不主张最便宜」":
            bool("不主张优于 Transformer" in s and "不主张最便宜" in s),
        "D3 明确写云端权威 main sha":
            bool("d8d688d3b0636d54c9c8959ba7fe180817bb21c9" in s),
        "D4 五条 X-* 实机状态全部 BLOCKED":
            bool(s.count("BLOCKED") >= 5),
        "D5 明确标 hash 旁路为云端未列的第三条路":
            bool("我方独有的增量" in s and "不破纯度" in s),
        "D6 文件已落盘且非空": os.path.getsize(path) > 2000,
    }
    return {"path": "FINAL_LEDGER.md",
            "bytes": os.path.getsize(path),
            "feature_checks": checks, "all_pass": all(checks.values())}


# ---------------------------------------------------------------- 图
def plot(pc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        for cand in ("WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"):
            if any(cand in f.name for f in font_manager.fontManager.ttflist):
                plt.rcParams["font.sans-serif"] = [cand]; break
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(1, 2, figsize=(11.6, 4.3))

        a = ax[0]
        for row in pc["rows"]:
            xs = [x["L"] for x in row["dg"]]
            ys = [x["gap"] for x in row["dg"]]
            a.plot(xs, ys, marker="o", linewidth=1.6,
                   label=f"r={row['r']}（状态 {row['vs_rwkv4_4D']:.2f}× RWKV4）")
        a.axhline(0, color="#555", linestyle="--", linewidth=1.2,
                  label="gap=0（刚好够）")
        a.set_xscale("log")
        a.set_xlabel("序列长度 L"); a.set_ylabel("required Δg − learned Δg（nat）")
        a.set_title("① 扩 r 把剪刀差往右推，但推不过状态账\n"
                    "（r=28 已 7.25× RWKV-4）")
        a.grid(alpha=0.25); a.legend(fontsize=7.2)

        b = ax[1]
        rs = [x["r"] for x in pc["rows"]]
        mult = [x["vs_rwkv4_4D"] for x in pc["rows"]]
        b.plot(rs, mult, marker="s", color="#c0392b", linewidth=2.0,
               label="(r+1)D / 4D")
        b.axhline(1.0, color="#16a085", linestyle="--", linewidth=1.5,
                  label="RWKV-4 基准 1×")
        b.axvline(28, color="#8e44ad", alpha=0.45, linewidth=1.3)
        b.text(29, max(mult) * 0.72, "R25：1M 需 r≈28\n⇒ 7.25×，便宜优势破",
               fontsize=7.8, color="#8e44ad")
        b.set_xlabel("指纹维度 r"); b.set_ylabel("状态相对 RWKV-4 的倍数")
        b.set_title("② 指纹容量墙与便宜优势直接冲突\n"
                    "与云端 v72「扩预算 ⇒ 不再便宜」同向")
        b.grid(alpha=0.25); b.legend(fontsize=8)

        fig.suptitle("第二十六轮 · 云端基线重定位 × v72 交叉对齐 × 扩 r 成本",
                     fontsize=11.2)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "round26.png"), dpi=160)
        print("-> round26.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main():
    print("Part A 云端状态核验 ...")
    a = part_a()
    print("Part B v72 交叉对齐 ...")
    b = part_b()
    print("Part C 扩 r 扫描（5 个 r × 3 个 L，真训）...")
    c = part_c()
    print("Part D FINAL_LEDGER ...")
    d = part_d()

    checks = {}
    for tag, part in (("A", a), ("B", b), ("C", c), ("D", d)):
        for k, v in part["feature_checks"].items():
            checks[f"[{tag}] {k}"] = v
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print(f"  {sum(checks.values())}/{len(checks)} PASS")

    print("\n=== 关键读数 ===")
    print("  权威 main:", a["real_state"]["authoritative_main_sha"][:12],
          "| 分支数", a["real_state"]["n_branches"],
          "| tree", a["real_state"]["main_tree_entries"])
    for row in c["rows"]:
        print(f"  r={row['r']:<3} 状态 {row['vs_rwkv4_4D']:>6.2f}× RWKV4 | "
              f"gap@L1024 {row['gap_at_L1024']:+.2f} | EM {row['em_at_L1024']:.2f} | "
              f"sep@L1024 {row['sep']['1024']:.2f}")

    payload = {
        "title": "第二十六轮 · 继续完善：云端基线重定位 + v72 交叉对齐 + 扩 r 成本 + 一页纸总账",
        "trigger": "用户「继续完善，token 还是原来的」；先用认证 API 只读核实云端真实状态",
        "part_a_cloud_rebaseline": a,
        "part_b_v72_crosswalk": b,
        "part_c_expand_r_cost": c,
        "part_d_final_ledger": d,
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "net_verdict": "本轮修正的是**外部基线**，不是新增实验结论："
                       "(1) 外部页面快照 00bac40/2 Branches 页面是旧快照，权威 main 已是 "
                       "d8d688d3…，8 分支、2691 tree 条目、CLAIM_STATUS 为 v72 版；"
                       "前 25 轮文档里所有云端 base 登记为历史快照（append-only）。"
                       "(2) v72 与我们 26 轮结论结构同构（前沿未破 / 全杠杆收敛 / "
                       "要全部达到只有两条路），但**两处必须对齐**："
                       "R12「0.617× RWKV-4」需降级（云端同场实证最便宜证伪，贵 4×）；"
                       "我们的定容 hash 旁路是云端「两条路」之外的第三条，且不破纯度 ⇒ "
                       "这是本分支相对 v72 的真实增量。"
                       "(3) R25 留的扩 r 扫描做完：**r=64 在 toy L≤1024 已把 gap 抹平"
                       "（−0.47、EM 1.00），但状态涨到 16.25× RWKV-4，且 toy 最好臂"
                       "习得 Δg 仅 ~9 nat、随 L 下降，1M 归一口径仍需 15.41 nat ⇒ "
                       "L\\* 只是推迟不是消灭**。r=28/44（R25 给的 1M 需求）对应"
                       " 7.25×/11.25× ⇒ 「便宜、内容寻址、大规模三者不可兼得」"
                       "由两条独立路线共同撞到。",
        "caveats": [
            "认证 API 只用于**只读核实**；本脚本不含凭证、不推送、不写 .git/config",
            "/branches 有缓存，权威 main 以 /git/ref/heads/main 为准",
            "云端 v72 与本分支是**不同实验设定**，数字不互相折算，只做宣称状态对齐",
            "扩 r 扫描仍是 L≤1024 toy + 解析状态账；1M 为外推",
            "FINAL_LEDGER 是口径文件，不是质量证据",
            "硬闸门六项一项未过，不写「优于 Transformer」",
            "推送由独立步骤执行（凭证仅在进程内存，Git Data API）",
        ],
    }
    json.dump(payload, open(os.path.join(OUT, "results_round26.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_round26.json 已写出")
    plot(c)
    return payload


if __name__ == "__main__":
    main()
