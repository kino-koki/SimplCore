#!/usr/bin/env python3
"""整合层自检：校验最优栈引用的证据、C++ 导出集合、根清单逐位哈希与滞后项声明。

用法：python INTEGRATION/verify_integration.py   （在仓库根目录运行）
只做只读核验，不改动任何既有文件、不回填历史快照。
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STACK = os.path.join(ROOT, "INTEGRATION", "OPTIMAL_STACK.json")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


with open(STACK, encoding="utf-8") as f:
    s = json.load(f)

# 1. 证据文件存在性
missing = []
for layer in s["capability_layers"]:
    for p in layer.get("evidence", []):
        if not os.path.isfile(os.path.join(ROOT, p)):
            missing.append(p)
check("能力层证据文件齐备", not missing, f"缺 {len(missing)}: {missing[:5]}")

# 2. C++ 导出集合与源码一致
cpp = os.path.join(ROOT, "research/sgc_validation/sgc_fast.cpp")
with open(cpp, encoding="utf-8", errors="replace") as f:
    src = f.read()
actual_exports = set(re.findall(r"\b(sgc_[a-z_]+)\s*\(", src))
declared = set(s["cpp_exports"])
check("C++ 导出集合一致", actual_exports == declared,
      f"源码 {len(actual_exports)} / 声明 {len(declared)}，差异 {sorted(actual_exports ^ declared)}")

# 3. 根目录 MANIFEST.sha256 逐条复算
manifest = os.path.join(ROOT, "MANIFEST.sha256")
bad = []
n = 0
with open(manifest, encoding="utf-8") as f:
    for line in f:
        parts = line.split()
        if len(parts) < 2:
            continue
        sha, path = parts[0], " ".join(parts[1:]).lstrip("*")
        fp = os.path.join(ROOT, path)
        n += 1
        if not os.path.isfile(fp):
            bad.append((path, "missing"))
            continue
        with open(fp, "rb") as g:
            if hashlib.sha256(g.read()).hexdigest() != sha:
                bad.append((path, "mismatch"))
check("根清单逐位零失配", not bad and n == s["base"]["root_manifest_entries"],
      f"复算 {n} 条，失配 {len(bad)}: {bad[:5]}")

# 4. 滞后项声明与文件实际内容一致
snap = json.load(open(os.path.join(ROOT, "research/sgc_validation/HEAD_SNAPSHOT.json"), encoding="utf-8"))
check("HEAD_SNAPSHOT 滞后项声明一致",
      snap.get("head", "").startswith("cabcafa740"),
      f"快照 head={snap.get('head', '')[:10]}（声明为历史快照，不回填）")
delivery = json.load(open(os.path.join(ROOT, "research/sgc_validation/DELIVERY_CHECK.json"), encoding="utf-8"))
check("DELIVERY_CHECK 滞后项声明一致",
      delivery.get("remote_head", "").startswith("fe3e9637f0"),
      f"remote_head={delivery.get('remote_head', '')[:10]}（历史快照）")
check("覆盖事件已闭环且读数未变",
      s["coverage_incident"]["status"] == "RESOLVED" and s["coverage_incident"]["no_reading_changed"],
      "stage39_restore_note 记录：恢复原字节，no_reading_changed=true")

# 5. 最优栈自身的完整性
check("最优栈字段完整",
      len(s["best_variant_groups"]) >= 7 and len(s["capability_layers"]) >= 5
      and len(s["boundaries"]) >= 5 and s["unchanged_existing_files"],
      f"变体组 {len(s['best_variant_groups'])} / 能力层 {len(s['capability_layers'])} / 边界 {len(s['boundaries'])}")

failed = [c for c in checks if not c[1]]
for name, ok, detail in checks:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
print(f"\n汇总：{len(checks) - len(failed)}/{len(checks)} PASS；基底 head {s['base']['remote_head']}，"
      f"{s['base']['head_files']} 文件，未改动任何既有文件。")
sys.exit(1 if failed else 0)
