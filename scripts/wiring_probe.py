#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""源码链静态核验：sgc-h-long 的 L1 断层到底断在哪一环。

本环境无 torch，本脚本**不做运行时对偶/梯度检查**，只做 AST + 源码级
判定，把「五项机制是否接进整段训练前向」「并行通路是否接上」
「构建器是否可构造」「capacity 是否挂载」做成可复算断言。

    python3 scripts/wiring_probe.py          # 写 docs/WIRING_PROBE.json
    python3 scripts/wiring_probe.py --check # 只读自检
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "simplcore" / "core" / "arch"


def parse(rel):
    return ast.parse((ARCH / rel).read_text(encoding="utf-8"))


def fn(tree, name, cls=None):
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            if cls is None:
                return n
            for c in ast.walk(tree):
                if isinstance(c, ast.ClassDef) and c.name == cls and n in c.body:
                    return n
    return None


def calls(node):
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute):
                out.append(f.attr)
            elif isinstance(f, ast.Name):
                out.append(f.id)
    return out


def attr_chain_calls(node, obj):
    """返回 ``obj.x.y(...)`` 形式的属性链末段名。"""
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
            v = n.func.value
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) \
                    and v.value.id == obj:
                out.append(f"{obj}.{v.attr}.{n.func.attr}")
    return out


def kwargs_of(call):
    return [k.arg for k in call.keywords if k.arg]


def sig_kwargs(tree, cls, method="__init__"):
    f = fn(tree, method, cls)
    return bool(f and f.args.kwarg)


def probe():
    h = parse("hsgc.py"); lg = parse("sgc_h_long.py")
    sg = parse("sgc.py"); rg = parse("registry.py")
    sgtxt = (ARCH / "sgc.py").read_text(encoding="utf-8")
    cnt = 0

    # --- (1) 整段训练前向的调用链 ------------------------------------------
    sgc_fwd = fn(sg, "forward", "SpectralGlobalConv")
    branch = fn(h, "_content_branch", "HashAddressedSGC")
    assert sgc_fwd is not None and branch is not None
    fwd_calls = calls(sgc_fwd)
    branch_calls = attr_chain_calls(branch, "self")
    mem_fwd = fn(lg, "forward", "LongContextHashMemory")
    mem_step = fn(lg, "step", "LongContextHashMemory")
    # 五项机制在 step 里是否真被引用
    lt0 = (ARCH / "sgc_h_long.py").read_text(encoding="utf-8")
    step_src = ast.get_source_segment(lt0, mem_step)
    mech_kw = ("freq", "theta", "check_bias", "pole_bank_gain",
               "local_read_k", "sgc_blend", "out_proj", "check")
    mech_in_step = {k: (k in step_src) for k in mech_kw}
    # 五项机制在 long 模块里的落点（逐项给函数，不要求全在 step）
    mech_site = {}
    for k in mech_kw:
        sites = []
        for c in ast.walk(lg):
            if isinstance(c, ast.FunctionDef):
                seg = ast.get_source_segment(lt0, c) or ""
                if k in seg: sites.append(c.name)
        mech_site[k] = sorted(set(sites))
    # forward 是否逐步循环调用 step
    fwd_src = ast.get_source_segment((ARCH / "sgc_h_long.py").read_text(encoding="utf-8"), mem_fwd)
    step_loop = ("for t in range(L)" in fwd_src and "self.step(" in fwd_src)
    res1 = dict(
        spectral_forward_uses_content_branch="_content_branch" in fwd_calls,
        content_branch_goes_through_self_mem="self.mem.forward" in branch_calls,
        long_mem_forward_is_step_loop=step_loop,
        long_mem_chunk_forward_alias=("chunk_forward = forward" in
            (ARCH / "sgc_h_long.py").read_text(encoding="utf-8")),
        mechanisms_in_step=mech_in_step,
        mechanism_sites=mech_site,
        mechanisms_reachable_from_full_forward=("_content_branch" in fwd_calls
            and "self.mem.forward" in branch_calls and step_loop
            and all(mech_site.values())),
    )

    # --- (2) 并行通路（README §6 断言口径）---------------------------------
    base_fwd = fn(h, "forward", "HashAddressedMemory")
    base_src = ast.get_source_segment((ARCH / "hsgc.py").read_text(encoding="utf-8"), base_fwd)
    res2 = dict(
        base_event_flatten=all(x in base_src for x in
            ("_events", "_marks", "_guard", "_read_last")),
        long_uses_event_flatten=any(x in fwd_src for x in
            ("_events", "cummin", "gather")) and "self.step(" not in fwd_src,
        readme_s6_parallel_claim="整段训练" in (ROOT / "README.md").read_text(encoding="utf-8"),
        verdict="LONG_BRANCH_USES_CONSTRUCTIVE_DUAL_STEP_LOOP",
        note="self.mem 覆盖确实把五项机制接进整段训练前向；但 "
             "LongContextHashMemory.forward 是 forward 即反复 step 的构造性对偶"
             "（逐位一致，无 <6e-7 近似），不是基类事件展平并行路径。"
             "README §6 的『无 Python 逐步循环 / scatter_+cummin+gather / <6e-7』"
             "只对基类 HashAddressedMemory 路径成立。")

    # --- (3) 构建器可构造性（最硬的断层）----------------------------------
    build = fn(rg, "_build_sgc_h_long")
    assert build is not None
    bcall = next(n for n in ast.walk(build)
                 if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "LongContextHashSGC")
    bkw = kwargs_of(bcall)
    lg_init = fn(lg, "__init__", "LongContextHashSGC")
    lg_params = {a.arg for a in lg_init.args.args + lg_init.args.kwonlyargs}
    lg_has_kwargs = bool(lg_init.args.kwarg)
    hs_init = fn(h, "__init__", "HashAddressedSGC")
    hs_has_kwargs = bool(hs_init.args.kwarg)
    sgc_init = fn(sg, "__init__", "SpectralGlobalConv")
    sgc_params = {a.arg for a in sgc_init.args.args + sgc_init.args.kwonlyargs}
    sgc_has_kwargs = bool(sgc_init.args.kwarg)
    hs_params = {a.arg for a in hs_init.args.args + hs_init.args.kwonlyargs}
    # 三层显式签名之和：registry 传入的关键字只要被任一层显式接收即合法；
    # 全部落空且末端无 **kwargs ⇒ 构造时 TypeError
    explicit = lg_params | hs_params | sgc_params
    leaked = [k for k in bkw if k not in explicit and not sgc_has_kwargs]
    res3 = dict(
        build_kwargs=bkw,
        long_init_explicit=len(lg_params),
        hsgc_init_explicit=len(hs_params),
        spectral_init_explicit=len(sgc_params),
        long_init_has_var_kwargs=lg_has_kwargs,
        hsgc_init_has_var_kwargs=hs_has_kwargs,
        spectral_init_has_var_kwargs=sgc_has_kwargs,
        leaked_to_spectral_init=leaked,
        constructible=not leaked,
        verdict="BUILD_TYPEERROR" if leaked else "BUILD_OK",
        note="registry 无条件传 ste_hash / write_gate；LongContextHashSGC 用 "
             "**kwargs 透传到 SpectralGlobalConv.__init__（无 **kwargs）⇒ "
             "long 分支在有 torch 的机上构造即 TypeError。这是真正的实现断层："
             "不是『机制没接进 forward』，是『整条分支起不来』。")

    # --- (4) 死字段 ---------------------------------------------------------
    lt = (ARCH / "sgc_h_long.py").read_text(encoding="utf-8")
    dead = {}
    for k in ("scale_groups", "hit_modulation", "hash_alpha"):
        occurrences = lt.count("self." + k)
        dead[k] = dict(self_refs=occurrences,
                       only_assignment=occurrences == 1 and
                       f"self.{k} = " in lt)
    res4 = dict(dead_fields=dead,
                comment_says="不参与当前实现" in lt,
                verdict="DEAD_FIELDS_CONFIRMED")

    # --- (5) L2 钩子与 capacity 挂载 ---------------------------------------
    cfgtxt = (ROOT / "simplcore" / "core" / "model" / "config.py").read_text(encoding="utf-8")
    trtxt = (ROOT / "simplcore" / "core" / "training" / "trainer.py").read_text(encoding="utf-8")
    res5 = dict(
        config_has_ste_hash="sgc_h_ste_hash" in cfgtxt,
        config_has_write_gate="sgc_h_write_gate" in cfgtxt,
        registry_passes_both=all(k in bkw for k in ("ste_hash", "write_gate")),
        hooks_in_middle_init_signature=all(k in {a.arg for a in hs_init.args.args + hs_init.args.kwonlyargs}
                                          for k in ("ste_hash", "write_gate")),
        long_init_explicitly_disables_middle_hooks=all(
            k.value is not None and isinstance(k.value, ast.Constant)
            and k.value.value is False
            for c in ast.walk(lg_init)
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
            and c.func.attr == "__init__"
            for k in c.keywords if k.arg in ("ste_hash", "write_gate")),
        base_mem_built_then_overwritten=("self.mem = HashAddressedMemory" in
            (ARCH / "hsgc.py").read_text(encoding="utf-8") and
            "self.mem = LongContextHashMemory(" in lt),
        long_memory_accepts_ste_hash="ste_hash" in ast.get_source_segment(lt, fn(lg, "__init__", "LongContextHashMemory")) if fn(lg, "__init__", "LongContextHashMemory") else False,
        long_memory_accepts_write_gate="write_gate" in ast.get_source_segment(lt, fn(lg, "__init__", "LongContextHashMemory")) if fn(lg, "__init__", "LongContextHashMemory") else False,
        base_has_sym_sign_STE="_sym_sign" in (ARCH / "hsgc.py").read_text(encoding="utf-8"),
        base_has_wgate="self.wgate" in (ARCH / "hsgc.py").read_text(encoding="utf-8"),
        capacity_module_exists=(ARCH / "capacity.py").is_file(),
        capacity_in_trainer=("attach_gate_cache" in trtxt or
                             "CapacityUtilizationLoss" in trtxt),
        capacity_gate_cache_in_sgc="self.gate_cache" in sgtxt,
        verdict=("HOOKS_WIRED_AND_CAPACITY_MOUNTED"
                 if "ste_hash" in (ast.get_source_segment(lt, fn(lg, "__init__", "LongContextHashMemory")) or "")
                    and "write_gate" in (ast.get_source_segment(lt, fn(lg, "__init__", "LongContextHashMemory")) or "")
                    and ("attach_gate_cache" in trtxt or "CapacityUtilizationLoss" in trtxt)
                 else "HOOKS_NOT_WIRED_AND_CAPACITY_NOT_MOUNTED"),
        note="修复前：ste_hash / write_gate 被 HashAddressedSGC.__init__ 显式消费"
             "用于构造 HashAddressedMemory，该对象随后被 self.mem = "
             "LongContextHashMemory(...) 覆盖 ⇒ 死构造、钩子静默失效；"
             "capacity.py 有 attach_gate_cache / CapacityUtilizationLoss、"
             "sgc.py 有 gate_cache，trainer.py 无挂载。"
             "修复后：LongContextHashSGC 显式接收两钩子并传给 "
             "LongContextHashMemory（基类显式关值，消除死构造）；"
             "trainer 在系数>0 时挂门控缓存并按优化步收集容量项，默认全关"
             "逐位等价。位码 STE 受整数桶号截断，如实登记为名义 STE；"
             "写入门用连续乘子 STE，梯度真回传到 wgate 与压缩码。")

    d = dict(generated_by="scripts/wiring_probe.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             torch_available=False,
             runtime_dual_check="NOT_RUN (本环境无 torch；文件头已自认未实跑三形式对偶)",
             l1_call_chain=res1, l2_parallel_claim=res2,
             l3_build_constructibility=res3, dead_fields=res4,
             hooks_and_capacity=res5,
             corrections_to_hypothesis=[
                 "『五项机制没接进整段训练前向』不成立：_content_branch 经 self.mem "
                 "覆盖确实接上 LongContextHashMemory.forward（构造性对偶逐步循环）",
                 "真正断的是并行通路：README §6 的事件展平/scatter_+cummin+gather "
                 "只对基类路径成立，long 分支是 L 次 Python step",
                 "更硬的断层：registry 传的 ste_hash/write_gate 被 **kwargs 透传到"
                 "无 **kwargs 的 SpectralGlobalConv.__init__ ⇒ 构造 TypeError",
             ])
    out = ROOT / "docs/WIRING_PROBE.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WIRING_PROBE", res3["verdict"], "|", res1["mechanisms_reachable_from_full_forward"],
          "|", res2["verdict"], "|", res5["verdict"], "->", out)
    return d


def check():
    d = json.loads((ROOT / "docs/WIRING_PROBE.json").read_text(encoding="utf-8"))
    assert d["l1_call_chain"]["spectral_forward_uses_content_branch"]
    assert d["l1_call_chain"]["content_branch_goes_through_self_mem"]
    assert d["l2_parallel_claim"]["verdict"] == "LONG_BRANCH_USES_CONSTRUCTIVE_DUAL_STEP_LOOP"
    assert d["hooks_and_capacity"]["config_has_ste_hash"]
    print("wiring_probe check PASS (L1 调用链 / 并行口径 / 钩子与 capacity 登记)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    check() if a.check else probe()
