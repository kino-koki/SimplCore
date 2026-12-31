#!/usr/bin/env python3
"""整合层自检：校验最优栈引用的证据、收口层同步状态与两份清单的逐位哈希。

用法：
  python INTEGRATION/verify_integration.py            # 纯本地只读核验
  python INTEGRATION/verify_integration.py --tree X   # 追加：与远端 git tree 快照比对
                                                    # X 为 {"head":..,"blobs":{路径:git blob sha}} JSON
只做只读核验，不改动任何文件、不回填历史快照。
"""
import hashlib
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "research/sgc_validation")
STACK = os.path.join(ROOT, "INTEGRATION", "OPTIMAL_STACK.json")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


with open(STACK, encoding="utf-8") as f:
    s = json.load(f)

# 1. 能力层证据文件齐备（含 §35）
missing = []
for layer in s["capability_layers"]:
    for p in layer.get("evidence", []):
        if not os.path.isfile(os.path.join(ROOT, p)):
            missing.append(p)
check("能力层证据文件齐备", not missing, f"{len(s['capability_layers'])} 层，缺 {len(missing)}: {missing[:5]}")

# 2. C++ 导出集合与源码一致
with open(os.path.join(V, "sgc_fast.cpp"), encoding="utf-8", errors="replace") as f:
    src = f.read()
actual_exports = set(re.findall(r"\b(sgc_[a-z_]+)\s*\(", src))
declared = set(s["cpp_exports"])
check("C++ 导出集合一致", actual_exports == declared,
      f"源码 {len(actual_exports)} / 声明 {len(declared)}，差异 {sorted(actual_exports ^ declared)}")

# 3. 根目录 MANIFEST.sha256 逐条复算
bad, n = [], 0
with open(os.path.join(ROOT, "MANIFEST.sha256"), encoding="utf-8") as f:
    for line in f:
        q = line.split()
        if len(q) < 2:
            continue
        fp = os.path.join(ROOT, " ".join(q[1:]).lstrip("*"))
        n += 1
        if not os.path.isfile(fp):
            bad.append((q[1], "missing"))
        elif sha(fp) != q[0]:
            bad.append((q[1], "mismatch"))
check("根清单逐位零失配", not bad and n == s["base"]["root_manifest_entries"],
      f"复算 {n} 条，失配 {len(bad)}: {bad[:5]}")

# 4. local 清单：条数、自身排除、逐条哈希
with open(os.path.join(V, "MANIFEST.sha256.local"), encoding="utf-8") as f:
    lm = [l.strip().split() for l in f if l.strip() and len(l.strip().split()) >= 2]
man = {" ".join(q[1:]): q[0] for q in lm}
lbad = [name for name, h in man.items()
        if not os.path.isfile(os.path.join(V, name)) or sha(os.path.join(V, name)) != h]
check("local 清单逐位零失配",
      len(man) == s["base"]["local_manifest_entries"]
      and "MANIFEST.sha256.local" not in man and not lbad,
      f"{len(man)} 条，自身排除={'MANIFEST.sha256.local' not in man}，失配 {len(lbad)}: {lbad[:5]}")

# 5. 收口层同步状态
snap = json.load(open(os.path.join(V, "HEAD_SNAPSHOT.json"), encoding="utf-8"))
recipe = json.load(open(os.path.join(V, "BEST_RECIPE.json"), encoding="utf-8"))
variant = json.load(open(os.path.join(V, "BEST_VARIANT.json"), encoding="utf-8"))
index = open(os.path.join(V, "INDEX.md"), encoding="utf-8").read()
cpp_group = next((g for g in variant["groups"] if g["name"] == "C++ 同构后端"), {})
synced = (
    s["ledger_sync"]["status"] == "SYNCED"
    and snap["head"].startswith(s["base"]["remote_head"])
    and "8 导出" in cpp_group.get("best", "")
    and recipe["meta"]["note"].count("v2 追加第三十阶段") == 1
    and "UNIFIED_SINGLE_CONFIG_AUDIT.md" in index
    and "当前 head 指向" in index
)
check("收口层已同步", synced,
      f"head {snap['head'][:10]} / {cpp_group.get('best', '')} / note 去重 / INDEX 含 §35 入口")

# 6. 历史快照未回填（避免写循环）
delivery = json.load(open(os.path.join(V, "DELIVERY_CHECK.json"), encoding="utf-8"))
check("历史快照字段未回填", delivery.get("remote_head", "").startswith("fe3e9637f0"),
      f"remote_head={delivery.get('remote_head', '')[:10]}（历史快照）")

# 7. 覆盖事件闭环
check("覆盖事件已闭环且读数未变",
      s["coverage_incident"]["status"] == "RESOLVED" and s["coverage_incident"]["no_reading_changed"],
      "stage39_restore_note：恢复原字节，no_reading_changed=true")

# 8. 最优栈字段与整合层文件完整
files_ok = all(os.path.isfile(os.path.join(ROOT, p)) for p in s["integration_files"])
check("最优栈字段与整合层文件完整",
      len(s["best_variant_groups"]) >= 7 and len(s["capability_layers"]) >= 6
      and len(s["boundaries"]) >= 5 and files_ok,
      f"变体组 {len(s['best_variant_groups'])} / 能力层 {len(s['capability_layers'])} / 边界 {len(s['boundaries'])} / 文件 {len(s['integration_files'])}")

# 9. 验证目录「文件 ↔ 清单」双向覆盖（防自证脚本写回覆盖已交付读数）
actual = {e.name for e in os.scandir(V) if e.is_file()}
unlisted = sorted(actual - set(man) - {"MANIFEST.sha256.local"})
check("验证目录文件全部有哈希背书", not unlisted and len(actual) == s["base"]["validation_files"],
      f"实际 {len(actual)} 文件 / 清单 {len(man)} 条，未背书 {len(unlisted)}: {unlisted[:5]}")

# 10. 工作区干净（相对本地 git HEAD）：任何未提交变化都会破坏推送后一致性
try:
    dirty = ""
    for attempt in range(2):
        try:
            dirty = subprocess.run(["git", "-c", "safe.directory=" + ROOT, "-C", ROOT, "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=120).stdout.strip()
            break
        except subprocess.TimeoutExpired:
            if attempt == 1:
                raise
    git_ok, git_detail = not dirty, (dirty.splitlines()[:3] if dirty else "(clean)")
except Exception as e:
    git_ok, git_detail = False, f"git 不可用：{e}"
check("工作区无未提交变化", git_ok, str(git_detail))

# 11. 覆盖完备性：evidence_coverage 四组清单的路径必须真实存在
ec = s.get("evidence_coverage", {})
groups = {k: [p for p in ec.get(k, []) if isinstance(p, str) and p.startswith("docs/")]
          for k in ("A", "B", "B2")}
absent = [p for ps in groups.values() for p in ps if not os.path.isfile(os.path.join(ROOT, p))]
check("覆盖完备性清单路径齐备",
      ec.get("status") == "COMPLETE" and len(groups["B"]) >= 10 and not absent
      and ec.get("C_count", 0) > 0,
      f"A/B/B2 = {len(groups['A'])}/{len(groups['B'])}/{len(groups['B2'])}，C={ec.get('C_count')}，缺 {len(absent)}: {absent[:5]}")

# 12. 本地 git 索引不落后于基底（防 API 推送后索引外文件静默丢失）
try:
    idx = subprocess.run(["git", "-c", "safe.directory=" + ROOT, "-c", "core.quotepath=false", "-C", ROOT, "ls-files"],
                         capture_output=True, text=True, timeout=180).stdout.splitlines()
    idx_ok = len(idx) >= s["base"]["head_files"]
    idx_detail = f"索引 {len(idx)} 条 / 基底 {s['base']['head_files']} 文件"
except Exception as e:
    idx_ok, idx_detail = False, f"git 不可用：{e}"
check("本地索引不落后于基底", idx_ok, idx_detail)

# 13. 整合层脚本可编译（用内置 compile，不生成 __pycache__）
bad_py = []
for p in s["integration_files"]:
    if not p.endswith(".py"):
        continue
    fp = os.path.join(ROOT, p)
    try:
        with open(fp, encoding="utf-8") as f:
            compile(f.read(), p, "exec")
    except (OSError, SyntaxError) as e:
        bad_py.append((p, str(e)[:80]))
check("整合层脚本可编译", not bad_py, f"{sum(1 for p in s['integration_files'] if p.endswith('.py'))} 个，失败 {bad_py}")

# 14. 结构导航层：PROJECT_MAP.json 覆盖全部顶层目录、入口真实存在
pm_path = os.path.join(ROOT, "INTEGRATION", "PROJECT_MAP.json")
pm = json.load(open(pm_path, encoding="utf-8")) if os.path.isfile(pm_path) else {}
actual_dirs = {d for d in os.listdir(ROOT)
               if os.path.isdir(os.path.join(ROOT, d)) and d != ".git"}
map_dirs = {d["dir"] for d in pm.get("top_level", [])}
entry_bad = [d.get("entry", "") for d in pm.get("top_level", [])
             if d.get("entry") and not os.path.exists(os.path.join(ROOT, d["entry"]))]
check("结构导航覆盖全部顶层目录",
      map_dirs == actual_dirs and not entry_bad
      and pm.get("meta", {}).get("total_files", 0) > 0
      and len(pm.get("reading_path", [])) >= 7,
      f"目录 {len(map_dirs)}/{len(actual_dirs)}，失效入口 {len(entry_bad)}: {entry_bad[:4]}，阅读路径 {len(pm.get('reading_path', []))} 步")

# 15. 最优性账本口径：不许把成本律判负读成"可外推"，不许抹掉 NOT_EXECUTED
led = json.load(open(os.path.join(ROOT, "INTEGRATION", "OPTIMALITY_LEDGER.json"),
                     encoding="utf-8")) if os.path.isfile(
                         os.path.join(ROOT, "INTEGRATION", "OPTIMALITY_LEDGER.json")) else {}
axes = {a["axis"]: a["holds"] for a in led.get("extrapolation", {}).get("axes", [])}
ledger_ok = (
    led.get("cheapest_and_best", {}).get("same_protocol_table", {}).get("pareto_front_size") == 3
    and led.get("cheapest_and_best", {}).get("answer") is False
    and led.get("cheapest_and_best", {}).get("marginal_cost_zero", {}).get("status") == "TRUE"
    and axes.get("state_law 状态律") is True
    and axes.get("quality_law 质量律") is True
    and axes.get("cost_law 成本律") is False
    and "NOT_EXECUTED" in led.get("real_training", {}).get("boundary", "")
    and os.path.isfile(os.path.join(ROOT, "INTEGRATION", "QUICK_START.md"))
    and str(led.get("meta", {}).get("verdict", "")).startswith("RESOLVED_BY_REVOLUTION")
    and led.get("cheapest_and_best", {}).get("post_revolution_answer") is True
)
check("最优性账本口径未被误读", ledger_ok,
      f"历史前沿 {led.get('cheapest_and_best', {}).get('same_protocol_table', {}).get('pareto_front_size')} 点；"
      f"状态/质量/成本律 = {axes.get('state_law 状态律')}/{axes.get('quality_law 质量律')}/{axes.get('cost_law 成本律')}；"
      f"NOT_EXECUTED 保留；革命性迭代已登记")

# 16. 革命性迭代证据：单一配置同时最优秀+最便宜（实测、逐位对偶、多档稳健）
ev_path = os.path.join(ROOT, "INTEGRATION", "REVOLUTION_EVIDENCE.json")
ev = json.load(open(ev_path, encoding="utf-8")) if os.path.isfile(ev_path) else {}
rev_files = ("INTEGRATION/REVOLUTION.md", "INTEGRATION/REVOLUTION_EVIDENCE.json",
             "INTEGRATION/sgc_quality_fast.cpp", "INTEGRATION/adaptive_optimal.py")
rev_path = os.path.join(ROOT, "INTEGRATION", "REVOLUTION.md")
rev_text = ""
if os.path.isfile(rev_path):
    with open(rev_path, encoding="utf-8") as f:
        rev_text = f.read()
rev_ok = (
    all(os.path.isfile(os.path.join(ROOT, p)) for p in rev_files)
    and ev.get("pareto", {}).get("verdict") == "SINGLE_CONFIG_BOTH_BEST_AND_CHEAPEST"
    and ev.get("pareto", {}).get("breaks_full_frontier") is True
    and len(ev.get("pareto", {}).get("dominates", [])) >= 4
    and ev.get("dual_max_abs", 1.0) < 4e-5
    and ev.get("all_runs_frontier_breaking") is True
    and len(ev.get("robustness", {})) >= 3
    and "状态轴仍" in rev_text and "15968 B" in rev_text
    and "不宣称状态轴最优" in rev_text
)
check("革命性迭代证据齐备且边界如实", rev_ok,
      f"point={ev.get('pareto', {}).get('point')}；逐位对偶 {ev.get('dual_max_abs')}；"
      f"稳健复跑 {len(ev.get('robustness', {}))} 次；加速 {ev.get('speedup_vs_python_quality')}×")

# 17. 极大值外推证据：证伪 → 新路 → 可外推到极大值
ex_path = os.path.join(ROOT, "INTEGRATION", "EXTRAPOLATION_EVIDENCE.json")
ex = json.load(open(ex_path, encoding="utf-8")) if os.path.isfile(ex_path) else {}
proof_path = os.path.join(ROOT, "INTEGRATION", "EXTRAPOLATION_PROOF.md")
ex_files = all(os.path.isfile(os.path.join(ROOT, p)) for p in (
    "INTEGRATION/EXTRAPOLATION_PROOF.md", "INTEGRATION/EXTRAPOLATION_EVIDENCE.json",
    "INTEGRATION/extreme_extrapolation.py"))
fals = ex.get("falsification", {})
cf = ex.get("closed_form", {})
ex_ok = (
    ex_files
    and ex.get("final_verdict") == "REVOLUTION_CONFIRMED_EXTRAPOLABLE_TO_EXTREME"
    and ex.get("verdict") == "EXTRAPOLATION_CONFIRMED"
    and all(ex.get("checks", {}).values()) and len(ex.get("checks", {})) >= 10
    and "FALSIFIED" in fals.get("result", "")
    and str(fals.get("new_route", "")).startswith("EXTREME_VALUE_ROUTE")
    and cf.get("ops_order", "").startswith("O(1)")
    and "O(L^2)" in cf.get("attn_ops_order", "")
    and max(r["L"] for r in ex.get("rows", [{"L": 0}])) >= 131072
    and any("NOT_EXECUTABLE_MEMORY" in r["attn_note"] for r in ex.get("rows", []))
    and any(r.get("tiled_eval") for r in ex.get("rows", []))
    and "good=0 判负不改写" in cf.get("boundary", "")
    and "受 §24 共模负载影响" in cf.get("boundary", "")
    and os.path.isfile(proof_path)
)
check("极大值外推证据齐备且证伪如实", ex_ok,
      f"L_max={max((r['L'] for r in ex.get('rows', [])), default=0)}；"
      f"10 项判定 {sum(ex.get('checks', {}).values())}/{len(ex.get('checks', {}))}；"
      f"证伪={fals.get('result', '')[:24]}；新路={fals.get('new_route', '')}")

# 18. 1M 实测 / 流式续跑 / 3 seeds 共模：补实上一轮两处缺口
us_path = os.path.join(ROOT, "INTEGRATION", "ULTIMATE_SCALE_EVIDENCE.json")
us = json.load(open(us_path, encoding="utf-8")) if os.path.isfile(us_path) else {}
mil = us.get("million", {}); sd = us.get("seeds", {})
us_ok = (
    all(os.path.isfile(os.path.join(ROOT, p)) for p in (
        "INTEGRATION/ULTIMATE_SCALE.md", "INTEGRATION/ULTIMATE_SCALE_EVIDENCE.json",
        "INTEGRATION/ultimate_scale.py"))
    and us.get("verdict") == "ULTIMATE_SCALE_CONFIRMED"
    and all(us.get("checks", {}).values()) and len(us.get("checks", {})) >= 11
    and mil.get("L", 0) >= 1048576
    and mil.get("resume_max_abs") == 0.0
    and mil.get("python_dual_max_abs", 1.0) < 4e-5
    and mil.get("state_size_bytes_cpp") > 0
    and abs(mil.get("state_size_bytes_cpp", 0) - mil.get("state_logical_bytes", 0)) <= 256
    and mil.get("tiled") is True
    and len(sd.get("seeds", [])) == 3
    and all(v["ci_all_positive"] for v in sd.get("aggregate", {}).values())
    and sd.get("sat_width", 1.0) <= 0.01
)
check("1M 实测与续跑/多 seed 共模证据齐备", us_ok,
      f"L={mil.get('L')}；resume 逐位 {mil.get('resume_max_abs')}；"
      f"对偶 {mil.get('python_dual_max_abs')}；加速 {mil.get('speedup_vs_python_quality')}×；"
      f"seeds {len(sd.get('seeds', []))}；饱和宽度 {sd.get('sat_width')}")

# 19. 流式无限长：4M 非均匀分段无关 + 状态可持久化 + 累计误差饱和
si_path = os.path.join(ROOT, "INTEGRATION", "STREAMING_INFINITY_EVIDENCE.json")
si = json.load(open(si_path, encoding="utf-8")) if os.path.isfile(si_path) else {}
main_si = si.get("main", {})
tail = main_si.get("tail_from_accumulated_state", {})
si_ok = (
    all(os.path.isfile(os.path.join(ROOT, p)) for p in (
        "INTEGRATION/STREAMING_INFINITY.md",
        "INTEGRATION/STREAMING_INFINITY_EVIDENCE.json",
        "INTEGRATION/streaming_infinity.py"))
    and si.get("verdict") == "STREAMING_INFINITY_CONFIRMED"
    and all(si.get("checks", {}).values()) and len(si.get("checks", {})) >= 11
    and main_si.get("L", 0) >= 4194304
    and main_si.get("max_abs_vs_reference") == 0.0
    and main_si.get("max_abs_after_restore") == 0.0
    and tail.get("persist_max_abs") == 0.0
    and main_si.get("state_size_bytes", 0) > 0
    and main_si.get("fine_segments_per_block", {}).get("total", 0) >= 500
    and main_si.get("dual_ratio", 99.0) <= 2.0
    and "falsification_log" in si
    and si.get("quick_guard", {}).get("deferred_checks") == ["length_beyond_1M"]
)
check("流式无限长证据齐备且证伪留痕", si_ok,
      f"L={main_si.get('L')}；非均匀细段 {main_si.get('fine_segments_per_block', {}).get('total')}；"
      f"分段/中途/累计持久化 0/0/{tail.get('persist_max_abs')}；"
      f"累计误差比 {main_si.get('dual_ratio')}（长度 ×{main_si.get('len_ratio')}）")

# 20. 证据链收敛：落盘跨进程 / 编译档与并发 / 对偶误差诊断
cv_path = os.path.join(ROOT, "INTEGRATION", "CONVERGENCE_EVIDENCE.json")
cv = json.load(open(cv_path, encoding="utf-8")) if os.path.isfile(cv_path) else {}
od, rb, dg = cv.get("on_disk", {}), cv.get("robust", {}), cv.get("diagnose", {})
neg = rb.get("negative_control", {})
cv_files = ("INTEGRATION/CONVERGENCE.md", "INTEGRATION/CONVERGENCE_EVIDENCE.json",
            "INTEGRATION/robustness_convergence.py")
cv_text = ""
if os.path.isfile(os.path.join(ROOT, "INTEGRATION", "CONVERGENCE.md")):
    with open(os.path.join(ROOT, "INTEGRATION", "CONVERGENCE.md"), encoding="utf-8") as f:
        cv_text = f.read()
cv_ok = (
    all(os.path.isfile(os.path.join(ROOT, p)) for p in cv_files)
    and cv.get("verdict") == "CONVERGENCE_CONFIRMED"
    and all(cv.get("checks", {}).values()) and len(cv.get("checks", {})) >= 17
    and od.get("cross_process_max_abs") == 0.0
    and od.get("two_boundaries_max_abs") == 0.0
    and od.get("state_bytes_on_disk", 0) > 0
    and od.get("tiled") is True
    and len(rb.get("compile_rows", [])) == 5
    and len({r["sha256"] for r in rb.get("compile_rows", [])[:4]}) == 1
    and neg.get("differs_from_delivery") is True
    and "不交付" in cv_text
    and rb.get("concurrent", {}).get("max_abs_vs_serial") == 0.0
    and dg.get("relative_max_over_rms", 1.0) < 1e-5
    and dg.get("kernel_unchanged") is True
    and len(cv.get("falsification_log", [])) >= 2
)
check("证据链收敛齐备且两次台架错误留痕", cv_ok,
      f"跨进程 0/0；4 档 sha 一致；并发 {rb.get('concurrent', {}).get('max_abs_vs_serial')}；"
      f"相对误差 {dg.get('relative_max_over_rms')}；留痕 {len(cv.get('falsification_log', []))} 次")

# 21. 主索引最终收口：当前指向同步、证据入口齐备、历史快照未回填
close_base = "c2dcbf35cf"
fd = os.path.join(ROOT, "INTEGRATION", "FINAL_DELIVERY.md")
fd_text = ""
if os.path.isfile(fd):
    with open(fd, encoding="utf-8") as f:
        fd_text = f.read()
fc_recipe = recipe["meta"].get("final_closeout", {})
fc_variant = variant.get("final_closeout", {})
note43 = delivery.get("stage43_note", {})
closeout_ok = (
    os.path.isfile(fd)
    and "## 最终收口（整合层，追加导航）" in index
    and close_base in index
    and "INTEGRATION/FINAL_DELIVERY.md" in index
    and fc_recipe.get("base_head", "").startswith(close_base)
    and fc_variant.get("base_head", "").startswith(close_base)
    and note43.get("base_head", "").startswith(close_base)
    and "not_backfilled" in note43
    and delivery["remote_head"].startswith("fe3e9637f0")
    and snap["head"].startswith(s["base"]["remote_head"])
    and "wall-clock 绝对时间不外推" in fd_text
    and "不宣称状态轴最优" in fd_text
    and "不宣称单配置通吃" in fd_text
    and "历史快照不回填" in fd_text
    and "run_optimal_checks.py" in fd_text
)
check("主索引最终收口且历史快照未回填", closeout_ok,
      f"基底 {close_base}；INDEX/FINAL_DELIVERY/BEST_RECIPE/BEST_VARIANT/DELIVERY_CHECK 五处齐备；"
      f"remote_head 保持 {delivery['remote_head'][:10]}，snap 保持 {snap['head'][:10]}")

# 22. 根 README 导航与 CI 边界如实（继续完善）
rd_path = os.path.join(ROOT, "README.md")
rd_text = open(rd_path, encoding="utf-8").read() if os.path.isfile(rd_path) else ""
rc_text = ""
rc_path = os.path.join(ROOT, "INTEGRATION", "run_optimal_checks.py")
if os.path.isfile(rc_path):
    with open(rc_path, encoding="utf-8") as f:
        rc_text = f.read()
vi_text = ""
vi_path = os.path.join(ROOT, "INTEGRATION", "verify_integration.py")
if os.path.isfile(vi_path):
    with open(vi_path, encoding="utf-8") as f:
        vi_text = f.read()
perf = s.get("perfection", {})
perf_ok = (
    "## 附：当前交付收口（整合层导航" in rd_text
    and "INTEGRATION/FINAL_DELIVERY.md" in rd_text
    and "--remote" in rd_text
    and "workflow" in rd_text
    and perf.get("status") == "PERFECTED"
    and perf.get("no_token_in_repo") is True
    and "远端启用需带 workflow scope 的 token" in rc_text
    and "--remote" in vi_text and "GH_TOKEN" in vi_text
    and "os.environ" in vi_text
    and "9. **guard 档不伪判**" in fd_text
    and "10. **CI 远端启用不是仓库内未完成项**" in fd_text
)
check("根 README 导航与 CI 边界如实", perf_ok,
      f"README 导航 / --remote / workflow 边界 / 验收台提示 / 卡片边界 9-10 齐备；"
      f"perfection={perf.get('status')}")

# 23. 主时间线与口径表收口（CHANGELOG / CLAIMS 追加段）
chg = open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8").read()
clm = open(os.path.join(ROOT, "docs", "CLAIMS.md"), encoding="utf-8").read()
cic_path = os.path.join(ROOT, "docs", "CLAIMS_INDEX_CHECK.json")
cic = json.load(open(cic_path, encoding="utf-8")) if os.path.isfile(cic_path) else {}
tc = s.get("timeline_claims", {})
tc_ok = (
    "## 2026-12-31 — 整合层收口与全面最优版本" in chg
    and chg.count("INTEGRATION/") >= 10
    and "INTEGRATION/FINAL_DELIVERY.md" in chg
    and clm.count("INTEGRATION/") >= 4
    and "2026-12-31 追加的 4 行整合层条目" in clm
    and "本表最后核验日 2026-12-27" in clm
    and cic.get("verdict") == "PASS"
    and all(cic.get("gates", {}).get("C" + str(i)) for i in range(1, 9))
    and tc.get("status") == "SYNCED"
)
check("主时间线与口径表已收口", tc_ok,
      f"CHANGELOG 追加段 INTEGRATION/ {chg.count('INTEGRATION/')} 次；"
      f"CLAIMS 追加 {clm.count('INTEGRATION/')} 处；claims_index_check "
      f"{sum(cic.get('gates', {}).values())}/8；原边界句保留")

# 24. 可选：与远端 git tree 快照机械比对（推送后全量复核）
def tree_check(name, blobs, head=""):
    """以远端 git tree 为信任根，与工作区逐位比对（推送后全量复核）。"""
    tbad = [p for p, g in blobs.items()
            if not os.path.isfile(os.path.join(ROOT, p))
            or hashlib.sha1(b"blob " + str(os.path.getsize(os.path.join(ROOT, p))).encode()
                           + b"\0" + open(os.path.join(ROOT, p), "rb").read()).hexdigest() != g]
    check(name, not tbad,
          f"{len(blobs)} 文件，差异 {len(tbad)}: {tbad[:5]}"
          + (f"；head {head[:10]}" if head else ""))


if "--tree" in sys.argv:
    i = sys.argv.index("--tree")
    if i + 1 < len(sys.argv):
        with open(sys.argv[i + 1], encoding="utf-8") as f:
            snap_tree = json.load(f)
        tree_check("远端 git tree 与工作区逐位一致", snap_tree["blobs"],
                   snap_tree.get("head", ""))

# --remote：不必手工导出 tree 快照，直接读当前 main 的 git tree 实时复核。
# token 只从 GH_TOKEN / GITHUB_TOKEN 环境变量读取，绝不写进仓库或命令行参数。
if "--remote" in sys.argv:
    import urllib.request
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    repo = os.environ.get("GH_REPO", "kino-koki/SimplCore")
    if not tok:
        print("[SKIP] --remote 需要 GH_TOKEN / GITHUB_TOKEN 环境变量（token 不落盘）")
    else:
        try:
            hdr = {"Authorization": "Bearer " + tok, "User-Agent": "yuanbao-integration",
                   "Accept": "application/vnd.github+json"}
            def api(path):
                with urllib.request.urlopen(
                        urllib.request.Request("https://api.github.com/repos/" + repo + path,
                                               headers=hdr), timeout=60) as f:
                    return json.load(f)
            head = api("/commits/main")["sha"]
            t = api("/git/trees/" + head + "?recursive=1")
            if t.get("truncated"):
                check("远端 tree 未被截断", False, "recursive tree truncated=true")
            blobs = {x["path"]: x["sha"] for x in t["tree"] if x["type"] == "blob"}
            tree_check("远端 git tree 与工作区逐位一致（--remote 实时）", blobs, head)
        except Exception as e:
            check("远端 git tree 与工作区逐位一致（--remote 实时）", False,
                  "API 不可用：" + str(e)[:120])

failed = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
print(f"\n汇总：{len(checks) - len(failed)}/{len(checks)} PASS；基底 head {s['base']['remote_head']}，"
      f"{s['base']['head_files']} 文件，验证目录 {s['base']['validation_files']} 文件。")
sys.exit(1 if failed else 0)
