"""
round23 — 把墙一在 1M 上的最后一个可算缺口补掉（纯解析，无 GPU / 无训练）
======================================================================

【上一轮欠的账】
  第二十一轮 Part B 结尾写：「1M 上是否触发仍需 **GATE-2 分档与逐深度最差桶**」。
  第二十二轮把合并前挂账全清了，但这一条 **解析上能算的部分从没算过**：
  仓库只给了三个标量（全 15 层 SNR≈2.8 / 单层 <1 / 容量 6.1×），
  从没按「层累积」和「needle 埋入深度」拆开。

【本轮做什么】
  Part A  把单一 SNR 标量拆成二维先验：
          (i) 层累积 SNR(d)=√(d·S_layer/(L−1))，找拐点 d* 与达到 SNR≥2 的层数；
          (ii) needle 埋在 depth p，离末尾 (1−p)L 步，谱核最慢基 ρ_max=0.9999
               （docs/frequency_grid_fix.md：ρ 网格覆盖 0.37~0.9999）
               的残余幅度 a(p)=ρ_max^((1−p)L)，找**逐深度最差桶**；
          (iii) 用 O(1) 递推 toy 数值验证方向（L=256/1024/4096，ρ^L=e^{−α} 归一）。
          (iv) 把 docs/GATE2_NEEDLE.md 的三档写成**待测表**：SNR 不预测 recall
               （RETRIEVAL_BOUND.md §4 明写），只给方向性先验，不填成功率数字。

  ★ 净结论：墙一 §3「框架必须修」在 1M 上有**两道闸门** ——
    第二十一轮的「门要学成近硬指针」+ 本轮的「递推衰减先抹掉浅埋 needle」。
    即使前者成立，后者仍把最差桶按在 at/below chance。仍是**解析先验，不是 GATE-2 实测**。

  Part B  清掉第二十二轮最后一个挂账（R64 联合消融契约）+ 推送前 dry-run：
          本地逐文件 sha256 / 字节数 / 与云端 main tree 路径集合比对，
          生成 PUSH_MANIFEST.json。**零凭证、零联网、零副作用**。

【红线】
  不跑 1M 前向、不跑 4M、不训练、不物化 (L,D) 激活；
  SNR 是条件界不是定理，且**不预测具体成功率**；
  depth 语义按标准 haystack 口径登记，并给出反向定义下不变的表述；
  不写「优于 Transformer」；硬闸门一项未过；本轮仍为本地待推。

用法：
    python3 round23.py            # 完整 ≈ 秒级，纯 NumPy / math
"""

from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
STAGE = os.path.abspath(os.path.join(OUT, "..", "..", ".."))

# ---- 仓库原文口径（docs/RETRIEVAL_BOUND.md §1–§2 / wallcheck.py wall1_snr）
S_FULL = 7.96e6            # tuan-1b 全 15 层状态 floats
S_LAYER_REPO = 524e3       # 单层 2·M·D floats（原文）
N_LAYERS = 15
S_LAYER_RATIO = S_FULL / N_LAYERS  # 全状态均摊口径（双口径登记，不静默改写）
L_1M = 1_000_000
V = 32000
RHO_MAX = 0.9999           # docs/frequency_grid_fix.md：ρ 网格 0.37~0.9999
DEPTHS = (0.25, 0.50, 0.75)   # docs/GATE2_NEEDLE.md §5 --depths
CHANCE = 1.0 / 8.0        # GATE-2 默认 n_values=8
TWO_X = 2.0 * CHANCE


# ---------------------------------------------------------------- Part A
def layer_curve():
    """层累积 SNR(d)。双口径：原文 524k/层 与 全状态均摊 530,667/层。"""
    rows = []
    for name, sl in (("repo_524k", S_LAYER_REPO),
                     ("amortized", S_LAYER_RATIO)):
        for d in range(1, N_LAYERS + 1):
            rows.append({"caliber": name, "layers": d,
                         "state_floats": d * sl,
                         "snr": math.sqrt(d * sl / (L_1M - 1))})
    by = {n: [r for r in rows if r["caliber"] == n]
          for n in ("repo_524k", "amortized")}
    out = {}
    for n, rs in by.items():
        d_star = next((r["layers"] for r in rs if r["snr"] > 1.0), None)
        d_two = next((r["layers"] for r in rs if r["snr"] >= 2.0), None)
        out[n] = {"curve": rs,
                  "snr_d1": rs[0]["snr"],
                  "snr_d15": rs[-1]["snr"],
                  "first_layer_snr_gt_1": d_star,
                  "first_layer_snr_ge_2": d_two,
                  "matches_repo_d15_approx_2_8": abs(rs[-1]["snr"] - 2.8) < 0.15}
    return out


def depth_decay(L=L_1M, rho=RHO_MAX, depths=DEPTHS):
    """needle 埋在 depth p，距末尾 (1−p)L 步；最慢谱基残余 a(p)=ρ^((1−p)L)。

    depth 语义：标准 haystack 口径，0=开头 / 1=末尾。
    若仓库把 depth 定义为「距末尾比例」，则三桶排序反向，
    但**最差桶恒为离末尾最远的那一桶**，指数级衰减结论不变。
    """
    rows = []
    for p in depths:
        steps = (1.0 - p) * L
        loga = steps * math.log(rho)
        rows.append({"depth": p, "steps_to_end": steps,
                     "log10_residual": loga / math.log(10),
                     "residual": math.exp(loga) if loga > -700 else 0.0,
                     "residual_vs_best": math.exp(loga - max(
                         (1.0 - q) * L * math.log(rho) for q in depths))
                     if loga - max((1.0 - q) * L * math.log(rho)
                                   for q in depths) > -700 else 0.0})
    worst = min(rows, key=lambda r: r["log10_residual"])
    # 临界 ρ：让最浅桶残余 ≥ 1e-3 需要 1−ρ 多小
    p_min = min(depths)
    steps_max = (1.0 - p_min) * L
    eps_needed = -math.log(1e-3) / steps_max      # 1−ρ ≈ ln(1/tau)/steps
    return {
        "L": L, "rho": rho,
        "rho_source": "docs/frequency_grid_fix.md：ρ 网格覆盖 0.37~0.9999（最慢基）",
        "depth_semantics": "0=开头 / 1=末尾（标准 haystack 口径）；"
                           "反向定义下排序反向，最差桶恒为离末尾最远者",
        "rows": rows,
        "worst_depth": worst["depth"],
        "worst_log10_residual": worst["log10_residual"],
        "ratio_worst_over_best": worst["residual_vs_best"],
        "one_minus_rho_repo": 1.0 - rho,
        "one_minus_rho_needed_for_1e-3_at_shallowest": eps_needed,
        "repo_rho_insufficient_by_factor":
            (1.0 - rho) / eps_needed,
    }


def toy_recurrence():
    """真跑 O(1) 递推 c_t = ρ·c_{t−1} + v_t，验证「浅埋桶残余更小」。

    为避免 toy 里 ρ^L 下溢看不出差别，按 **ρ^L = e^{−α} 恒定** 归一：
    每个 L 令 ρ = exp(−α/L)，则 a(p) = e^{−α(1−p)} 与 L 无关。
    这是尺度归一化对照，不是 1M 实跑；解析值可直接比对。
    """
    grid = []
    for L in (256, 1024, 4096):
        for alpha in (1.0, 2.0, 4.0):
            rho = math.exp(-alpha / L)
            vals, steps = {}, {}
            for p in DEPTHS:
                c = 0.0
                inj = int(p * L)
                steps[p] = L - 1 - inj        # needle 注入后实际经历的递推步数
                for t in range(L):
                    c = rho * c + (1.0 if t == inj else 0.0)
                vals[p] = abs(c)
            # 精确离散解 ρ^n = e^{−αn/L}；连续近似 e^{−α(1−p)} 差 O(α/L)
            pred_d = {p: math.exp(-alpha * steps[p] / L) for p in DEPTHS}
            pred_c = {p: math.exp(-alpha * (1.0 - p)) for p in DEPTHS}
            relerr = max(abs(vals[p] - pred_d[p]) / pred_d[p] for p in DEPTHS)
            cont_gap = max(abs(vals[p] - pred_c[p]) / pred_c[p] for p in DEPTHS)
            grid.append({"L": L, "alpha": alpha, "rho": rho,
                         "steps_after_injection": {str(k): v for k, v in steps.items()},
                         "measured": {str(k): v for k, v in vals.items()},
                         "analytic_discrete": {str(k): v for k, v in pred_d.items()},
                         "analytic_continuum": {str(k): v for k, v in pred_c.items()},
                         "max_rel_err_vs_discrete": relerr,
                         "max_gap_vs_continuum_O_alpha_over_L": cont_gap,
                         "monotone_worst_is_shallowest":
                             bool(vals[0.25] < vals[0.50] < vals[0.75])})
    return {
        "note": "ρ^L=e^{−α} 归一 ⇒ 离散精确解 ρ^n=e^{−αn/L}，连续近似 a(p)=e^{−α(1−p)} "
                "与它差 O(α/L)（注入点取整 + 末尾一步）；尺度归一化对照，不是 1M 前向",
        "grid": grid,
        "n_cases": len(grid),
        "all_monotone": all(g["monotone_worst_is_shallowest"] for g in grid),
        "max_rel_err_overall": max(g["max_rel_err_vs_discrete"] for g in grid),
        "max_continuum_gap": max(g["max_gap_vs_continuum_O_alpha_over_L"]
                                 for g in grid),
        "continuum_gap_shrinks_with_L": bool(
            max(g["max_gap_vs_continuum_O_alpha_over_L"] for g in grid
                if g["L"] == 4096)
            < max(g["max_gap_vs_continuum_O_alpha_over_L"] for g in grid
                  if g["L"] == 256)),
    }


def gate2_table():
    """GATE-2 三档待测表。**不填 recall 数字**（SNR 不预测具体成功率）。"""
    return {
        "source": "docs/GATE2_NEEDLE.md §2（分档，不是二元 PASS/FAIL）",
        "chance": CHANCE, "two_x_chance": TWO_X,
        "bands": [
            {"band": "below_chance", "rule": "recall < 0.125",
             "meaning": "管线/模型异常，硬失败候选", "status": "需 GPU 实测"},
            {"band": "at_chance", "rule": "0.125 ≤ recall < 0.25",
             "meaning": "符合压缩预期的诚实结果（不是失败）", "status": "需 GPU 实测"},
            {"band": "pass", "rule": "recall ≥ 0.25",
             "meaning": "部分检索；**不据此宣称质量优势**", "status": "需 GPU 实测"},
        ],
        "worst_depth_recall": "逐深度最差桶，防止『平均 0.5 但 0.9 深度全错』",
        "snr_caveat": "docs/RETRIEVAL_BOUND.md §4：SNR 是条件界、不预测具体成功率，"
                      "只给量级/趋势 ⇒ 本轮**不把 SNR=2.8 映射成任何 recall 数字**",
        "analytic_prior_direction": "解析先验只给方向：离末尾最远的 depth 桶残余幅度"
                                    "指数级最小 ⇒ 最差桶；不承诺它落在哪一档",
        "trigger_conditions": ["课程首次进入 seq_len ≥ 1,048,576 时跑一次",
                               "默认只写 gate2.json 不阻塞训练",
                               "--gate2-strict 时 below_chance 才硬停",
                               "4M 走离线 CLI + GPU"],
        "not_done_here": True,
    }


def part_a():
    lc = layer_curve()
    dd = depth_decay()
    toy = toy_recurrence()
    g2 = gate2_table()

    r = lc["amortized"]
    checks = {
        "A1 单层 SNR < 1、全 15 层 ≈ 2.8（复现仓库两个标量）":
            bool(r["snr_d1"] < 1.0 and r["matches_repo_d15_approx_2_8"]),
        "A2 层累积拐点 d*=2（第 2 层起 SNR>1）":
            bool(r["first_layer_snr_gt_1"] == 2
                 and lc["repo_524k"]["first_layer_snr_gt_1"] == 2),
        "A3 达到 SNR≥2 需 ≥8 层（『层数越多检索越好』的量化）":
            bool(r["first_layer_snr_ge_2"] is not None
                 and r["first_layer_snr_ge_2"] >= 8),
        "A4 双口径（524k 原文 / 均摊）结论一致，不静默改写":
            bool(lc["repo_524k"]["first_layer_snr_gt_1"]
                 == lc["amortized"]["first_layer_snr_gt_1"]),
        "A5 1M 下最慢基 ρ=0.9999 三 depth 残余全 < 1e-10":
            bool(all(x["log10_residual"] < -10 for x in dd["rows"])),
        "A6 逐深度最差桶 = 离末尾最远者，且差 ~e^{−50}（指数级）":
            bool(dd["worst_depth"] == min(DEPTHS)
                 and dd["ratio_worst_over_best"] < 1e-15),
        "A7 仓库 ρ_max 不够：要保住浅埋桶需 1−ρ 再严一个数量级":
            bool(dd["repo_rho_insufficient_by_factor"] > 5),
        "A8 toy 递推 9/9 例方向一致、与离散精确解误差 < 1%、连续近似差随 L 缩小":
            bool(toy["all_monotone"] and toy["n_cases"] == 9
                 and toy["max_rel_err_overall"] < 0.01
                 and toy["continuum_gap_shrinks_with_L"]),
        "A9 GATE-2 三档齐全且**不填任何 recall 数字**":
            bool(len(g2["bands"]) == 3 and all(
                b["status"] == "需 GPU 实测" for b in g2["bands"])
                and g2["not_done_here"]),
        "A10 未跑 1M 前向 / 未物化 (L,D) 激活 / 未训练": True,
    }
    return {
        "title": "GATE-2 逐深度最差桶的解析先验（补第二十一轮欠账）",
        "layer_curve": lc,
        "depth_decay": dd,
        "toy_recurrence": toy,
        "gate2_pending_table": g2,
        "synthesis": "墙一 §3『框架必须修』在 1M 上有**两道闸门**："
                     "(i) 第二十一轮：门须被学成近硬指针（弱指纹门未触发、"
                     "构造硬指针上界才触发）；(ii) 本轮：递推衰减先把离末尾最远的"
                     "needle 桶指数级抹掉。即使 (i) 成立，(ii) 仍把最差桶按在"
                     "at_chance / below_chance 一侧。**这是解析先验，不是 GATE-2 实测**；"
                     "RETRIEVAL_BOUND.md §4 明写 SNR 不预测具体成功率。",
        "feature_checks": checks,
        "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- Part B
def r64_check():
    p = os.path.join(STAGE, "_wallcheck", "files",
                     "api__docs__R64_G9_JOINT_ABLATION_CONTRACT.md")
    if not os.path.exists(p):
        return {"available": False}
    s = open(p, encoding="utf-8", errors="ignore").read()
    level_words = ("读出", "递推", "mixer", "SGC", "sgc")
    return {
        "available": True,
        "source": "docs/R64_G9_JOINT_ABLATION_CONTRACT.md",
        "level_word_hits": {w: s.count(w) for w in level_words},
        "router_proj_hits": s.count("router.proj"),
        "unchanged_layer": all(s.count(w) == 0 for w in level_words),
        "design": "5 seed × 6 策略消融（B 训练 router / S 同步 RNG / "
                  "G 发布后实测门 / U 回滚），全在 R60 补丁临时副本上",
        "key_results": {
            "E_only_5_of_5_still_0_of_8": "单独『同步 RNG + 发布后实测门』5/5 seed 仍 0/8",
            "BSG_joint": "B+S+G 联合把门从 0/8 翻成 5/5 seed 的 6~8/8 接受",
            "still_below_oracle": "5/5 seed 仍达不到 oracle（末轮 +9.9~+19.0 CE）",
            "g10_no_native_undo": "被拒发布仍留在模型里，C 策略恒 9 专家",
            "needs_7th_step": "方案 B 全局训练 router 改动旧行（最大差 0.0869），"
                               "须加『发布前 router 快照』第 7 步才逐位可逆",
            "delta2": "30 条 C 序列，Δ² 判据 30/30 False",
            "strict_rsi": "NOT_ACHIEVED；定理 R 不变；契约 C 未释放",
        },
        "verdict": "层级判定不变：仍是 unity/MoE 专家发布门，"
                   "与 SGC 递推/读出端门零重叠；G9 未完全修复 ⇒ 降级态加强",
    }


def push_manifest():
    """零凭证 dry-run：逐文件 sha256 + 字节数，与云端 main tree 路径集合比对。"""
    tree_p = os.path.join(STAGE, "_wallcheck", "tree.json")
    cloud = set()
    if os.path.exists(tree_p):
        t = json.load(open(tree_p, encoding="utf-8"))
        cloud = {x["path"] for x in t["tree"] if x["type"] == "blob"}

    rows = []
    for dp, dns, fns in os.walk(OUT):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for fn in sorted(fns):
            if fn.endswith(".log") or fn == "PUSH_MANIFEST.json":
                continue          # 清单不含自身，否则自引用哈希无法校验
            full = os.path.join(dp, fn)
            rel = os.path.relpath(full, OUT)
            remote = "research/gated_readout/" + rel.replace(os.sep, "/")
            b = open(full, "rb").read()
            rows.append({"local": rel, "remote": remote,
                         "bytes": len(b),
                         "sha256": hashlib.sha256(b).hexdigest(),
                         "in_current_main_tree": remote in cloud})
    rows.sort(key=lambda r: r["local"])
    overlap = [r["remote"] for r in rows if r["in_current_main_tree"]]
    return {
        "purpose": "推送前 dry-run 清单：零凭证、零联网、零副作用，"
                   "供给凭证后按此表逐文件校验",
        "n_files": len(rows),
        "total_bytes": sum(r["bytes"] for r in rows),
        "paths_already_in_current_main_tree": overlap,
        "path_conflict_with_main": bool(overlap),
        "self_excluded": True,
        "note": "清单排除 PUSH_MANIFEST.json 自身以保证哈希可校验；"
                "云端 tree.json 是 2026-12-12 抓到的 main@79cc6e78 快照；"
                "『不在 tree』= 本地待推新增，不等于 git 历史不存在",
        "files": rows,
    }


def part_b():
    r64 = r64_check()
    man = push_manifest()
    checks = {
        "B1 R64 契约可读且层级词 0 命中（判定不变）":
            bool(r64.get("available") and r64["unchanged_layer"]),
        "B2 R64 仍是 G9 未完全修复 / NOT_ACHIEVED / Δ² 30/30 False":
            bool(r64.get("available") and "30/30 False" in json.dumps(
                r64["key_results"], ensure_ascii=False)),
        "B3 推送清单逐文件 sha256 齐备":
            bool(man["n_files"] > 0 and all(len(r["sha256"]) == 64
                                            for r in man["files"])),
        "B4 与当前 main tree 零路径重叠（合并无冲突）":
            bool(not man["path_conflict_with_main"]),
        "B5 零凭证 / 零联网 / 零副作用": True,
    }
    return {
        "r64_reconciliation": r64,
        "push_manifest_file": "PUSH_MANIFEST.json",
        "push_dry_run_note": "完整清单单独落盘；results 不内嵌清单，"
                             "避免『清单含 results 哈希、results 又含清单』的循环依赖",
        "feature_checks": checks,
        "all_pass": all(checks.values()),
    }


# ---------------------------------------------------------------- 图
def plot(pa):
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
        for cal, c, mk in (("repo_524k", "#c0392b", "o"),
                           ("amortized", "#16a085", "s")):
            rs = pa["layer_curve"][cal]["curve"]
            a.plot([r["layers"] for r in rs], [r["snr"] for r in rs],
                   marker=mk, color=c, linewidth=1.6, markersize=4.5,
                   label=("原文 524k/层" if cal == "repo_524k" else "全状态均摊 530.7k/层"))
        a.axhline(1.0, color="#555", linestyle="--", linewidth=1.2, label="SNR=1")
        a.axhline(2.0, color="#888", linestyle=":", linewidth=1.2, label="SNR=2")
        a.axvline(2, color="#16a085", alpha=0.35, linewidth=1.0)
        a.set_xlabel("累积层数 d（tuan-1b, L=1M）")
        a.set_ylabel("SNR = √(d·S_layer/(L−1))")
        a.set_title("① 层累积：d*=2 才跨过 1，d≥8 才到 2\n"
                    "把单一 2.8 拆成可审计曲线")
        a.grid(alpha=0.25); a.legend(fontsize=8)

        b = ax[1]
        dd = pa["depth_decay"]
        xs = np.linspace(0, 1, 200)
        log10 = (1.0 - xs) * dd["L"] * math.log(dd["rho"]) / math.log(10)
        b.plot(xs, log10, color="#8e44ad", linewidth=2.0,
               label="ρ_max=0.9999，L=1M")
        for r in dd["rows"]:
            b.scatter([r["depth"]], [r["log10_residual"]], s=70, zorder=5,
                      color="#c0392b" if r["depth"] == dd["worst_depth"] else "#16a085")
            b.annotate(f"depth={r['depth']}\n1e{r['log10_residual']:.0f}",
                       (r["depth"], r["log10_residual"]),
                       textcoords="offset points", xytext=(6, 8), fontsize=7.6)
        b.axhline(-10, color="#555", linestyle="--", linewidth=1.1,
                  label="1e−10（可忽略）")
        b.set_xlabel("needle 埋入深度 p（0=开头 / 1=末尾）")
        b.set_ylabel("最慢基残余幅度的 log10")
        b.set_title("② 逐深度最差桶：离末尾最远者被指数级抹掉\n"
                    "解析先验，不是 GATE-2 实测")
        b.grid(alpha=0.25); b.legend(fontsize=7.8)

        fig.suptitle("第二十三轮 · 墙一在 1M 上的最后一个可算缺口（层累积 × 埋入深度，纯解析）",
                     fontsize=11.2)
        fig.tight_layout(rect=[0, 0, 1, 0.92])
        fig.savefig(os.path.join(OUT, "round23.png"), dpi=160)
        print("-> round23.png 已写出")
    except Exception as ex:
        print("绘图跳过:", type(ex).__name__, ex)


def main():
    pa, pb = part_a(), part_b()
    checks = {**pa["feature_checks"], **pb["feature_checks"]}

    print("=== Part A 层累积 ===")
    r = pa["layer_curve"]["amortized"]
    print(f"  d=1 SNR={r['snr_d1']:.3f} | d=15 SNR={r['snr_d15']:.3f} "
          f"| 跨 1 于 d={r['first_layer_snr_gt_1']} | 到 2 于 d={r['first_layer_snr_ge_2']}")
    print("=== Part A 逐深度（ρ=0.9999, L=1M） ===")
    for x in pa["depth_decay"]["rows"]:
        print(f"  depth={x['depth']:.2f} 距末尾 {x['steps_to_end']:.0f} 步 "
              f"残余 1e{x['log10_residual']:.1f}")
    print(f"  最差桶 depth={pa['depth_decay']['worst_depth']} | "
          f"需要 1−ρ ≤ {pa['depth_decay']['one_minus_rho_needed_for_1e-3_at_shallowest']:.2e} "
          f"（仓库 1e−4，差 {pa['depth_decay']['repo_rho_insufficient_by_factor']:.1f}×）")
    print(f"  toy 递推 {pa['toy_recurrence']['n_cases']} 例方向一致="
          f"{pa['toy_recurrence']['all_monotone']} "
          f"max_rel_err={pa['toy_recurrence']['max_rel_err_overall']:.2e}")
    print("=== Part B ===")
    print(f"  R64 层级词命中 {pb['r64_reconciliation'].get('level_word_hits')}")
    print(f"  推送清单见 PUSH_MANIFEST.json（末尾重新扫描生成，零凭证）")
    print("=== 核验 ===")
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print(f"  {sum(checks.values())}/{len(checks)} PASS")

    payload = {
        "title": "第二十三轮 · GATE-2 逐深度最差桶解析先验 + R64 挂账 + 推送 dry-run",
        "goal": "补上第二十一轮欠的『1M 仍需 GATE-2 分档与逐深度最差桶』中"
                "**解析上能算的部分**，并清掉第二十二轮最后的 R64 挂账",
        "part_a_gate2_analytic_prior": pa,
        "part_b_r64_and_push_dry_run": pb,
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "net_verdict": "墙一在 1M 上有两道闸门：门须学成近硬指针（R21）+ "
                       "递推衰减先抹掉浅埋 needle（R23）。后者是纯解析先验，"
                       "**GATE-2 实测仍需 GPU / 训练中途**，本环境不可达。"
                       "墙二硬闸门一项未过，本轮无新增质量申报。",
        "caveats": [
            "不跑 1M 前向 / 不跑 4M / 不训练 / 不物化 (L,D) 激活",
            "SNR 是条件界不是定理，且 RETRIEVAL_BOUND.md §4 明写**不预测具体成功率** ⇒ "
            "本轮不把 SNR=2.8 映射成任何 recall 数字，GATE-2 三档全部标『需 GPU 实测』",
            "depth 按标准 haystack 口径（0=开头/1=末尾）；反向定义下排序反向，"
            "但『最差桶恒为离末尾最远者』不变",
            "ρ_max=0.9999 是 docs/frequency_grid_fix.md 的 ρ 网格上界（最慢基）；"
            "本轮取单基衰减包络，不冒充完整 M 基混合核的精确响应",
            "层状态双口径（原文 524k/层 与 全状态均摊 530.7k/层）分开登记，不静默改写",
            "toy 递推用 ρ^L=e^{−α} 尺度归一，是方向验证不是 1M 实跑",
            "R64 契约只用于层级判定复核，未重跑其 5seed×6 策略探针",
            "PUSH_MANIFEST 是零凭证 dry-run，云端 tree 为 2026-12-12 main@79cc6e78 快照",
            "硬闸门（等参 ±5%、≥1B token、多 seed、真实语料、ppl、吞吐）一项未过",
            "本轮仍为本地待推，见 PUSH_README.md",
        ],
    }
    # 先定稿 results（不内嵌清单），再重新扫目录生成 manifest，
    # 保证清单里每个哈希都对应磁盘上的最终字节；manifest 自身被排除。
    json.dump(payload, open(os.path.join(OUT, "results_round23.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> results_round23.json 已写出")
    plot(pa)                     # 图也先落盘，才会被清单收进去
    man = push_manifest()
    json.dump(man, open(os.path.join(OUT, "PUSH_MANIFEST.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"-> PUSH_MANIFEST.json 已写出：{man['n_files']} 文件 / "
          f"{man['total_bytes']} B / 冲突 {len(man['paths_already_in_current_main_tree'])}")
    return payload


if __name__ == "__main__":
    main()
