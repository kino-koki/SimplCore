#!/usr/bin/env python3
"""整合层自检：校验最优栈引用的证据、收口层同步状态与两份清单的逐位哈希。

用法：python INTEGRATION/verify_integration.py   （在仓库根目录运行）
只做只读核验，不改动任何文件、不回填历史快照。
"""
import hashlib
import json
import os
import re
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

failed = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
print(f"\n汇总：{len(checks) - len(failed)}/{len(checks)} PASS；基底 head {s['base']['remote_head']}，"
      f"{s['base']['head_files']} 文件，验证目录 {s['base']['validation_files']} 文件。")
sys.exit(1 if failed else 0)
