#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fastpath 能力层接线的静态自证（纯 stdlib，不依赖 torch / GPU）。

    python3 scripts/fastpath_wiring_check.py

接的是 `docs/FASTPATH_BENCH.md` §3 明确登记的缺口：
  fast_proj / compile_forward 原是 SpectralGlobalConv 的构造器开关，
  未接进 SimplCoreConfig / registry._build_*，equal_budget 真训臂根本打不开。

判据（产物前固定，全部为静态/配置级，不产生任何性能或质量宣称）：
  W1  SimplCoreConfig 有 fast_proj / compile_forward 两字段，默认均为 False
  W2  to_dict / from_dict 往返逐位一致（新字段进序列化，不破坏 checkpoint 契约）
  W3  registry._build_sgc 主名路径把两个开关透传给 SpectralGlobalConv
  W4  SpectralGlobalConv.__init__ 确有同名形参，且 fastpath.py 提供两个能力类
  W5  参数账不变：两个开关不是参数（FusedInGateProjection 权重视图共享）
  W6  缺省不变：cfg 全默认时 registry 传给构造器的两个值都是 False
  W7  降级契约：fastpath.maybe_compile / compile_info 在 enabled=False 时零影响
  W8  纯度：接线不引入 attention / kv_cache / softmax_score / rope_table
"""
from __future__ import annotations
import ast, json, sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs/FASTPATH_WIRING_CHECK.json"
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def check():
    gates, detail = {}, {}

    # W1 / W2：config 字段与序列化往返。
    # 按文件路径加载：simplcore.core.__init__ 的兼容别名会连带 import torch，
    # 而本自证必须能在无 torch/GPU 的环境跑；config.py 顶层本身不依赖 torch。
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "_fastpath_check_config", ROOT / "simplcore/core/model/config.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    SimplCoreConfig = mod.SimplCoreConfig
    fmap = {f.name: f for f in fields(SimplCoreConfig)}
    # from __future__ import annotations ⇒ 字段 type 是字符串 "bool"
    w1 = ("fast_proj" in fmap and "compile_forward" in fmap
          and fmap["fast_proj"].default is False
          and fmap["compile_forward"].default is False
          and str(fmap["fast_proj"].type) == "bool"
          and str(fmap["compile_forward"].type) == "bool")
    cfg = SimplCoreConfig(dim=64, num_layers=2, vocab_size=62, num_bases=8)
    d = cfg.to_dict()
    cfg2 = SimplCoreConfig.from_dict(d)
    # 既有 asdict 会把嵌套 frozen dataclass 展平为 dict，from_dict 不还原，
    # 故不判 cfg2 == cfg；只判键集合与标量字段逐位一致（仓库既有行为）。
    on = SimplCoreConfig.from_dict(dict(d, fast_proj=True, compile_forward=True))
    w2 = (d["fast_proj"] is False and d["compile_forward"] is False
          and set(cfg2.to_dict()) == set(d)
          and cfg2.fast_proj is False and cfg2.compile_forward is False
          and on.fast_proj is True and on.compile_forward is True
          and on.to_dict()["fast_proj"] is True)
    gates["W1"] = bool(w1); gates["W2"] = bool(w2)
    detail["W1_W2"] = dict(fields=[k for k in ("fast_proj", "compile_forward") if k in fmap],
                           defaults={k: str(fmap[k].default) for k in ("fast_proj", "compile_forward") if k in fmap},
                           to_dict_keys=len(d), roundtrip_keys_equal=bool(set(cfg2.to_dict()) == set(d)),
                           note="asdict 展平嵌套 dataclass 是仓库既有行为，不判对象相等")

    # W3 / W6：registry._build_sgc 的 SpectralGlobalConv 调用透传
    reg = (ROOT / "simplcore/core/arch/registry.py").read_text(encoding="utf-8")
    tree = ast.parse(reg)
    build = next(n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "_build_sgc")
    calls = [n for n in ast.walk(build) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "SpectralGlobalConv"]
    assert len(calls) == 1, "expected exactly one SpectralGlobalConv call in _build_sgc"
    kws = {k.arg: k.value for k in calls[0].keywords}
    w3 = ("fast_proj" in kws and "compile_forward" in kws
          and isinstance(kws["fast_proj"], ast.Call)
          and getattr(kws["fast_proj"].func, "id", "") == "bool"
          and isinstance(kws["compile_forward"], ast.Call))
    # 静态求值：全默认 cfg 下 getattr(cfg, ..., False) → False
    # kws[k] = bool(getattr(cfg, "fast_proj", False))；取 getattr 第三参数
    w6 = (w3 and all(
        isinstance(kws[k].args[0], ast.Call)
        and getattr(kws[k].args[0].func, "id", "") == "getattr"
        and len(kws[k].args[0].args) == 3
        and isinstance(kws[k].args[0].args[2], ast.Constant)
        and kws[k].args[0].args[2].value is False
        for k in ("fast_proj", "compile_forward")
    ))
    gates["W3"] = bool(w3); gates["W6"] = bool(w6)
    detail["W3_W6"] = dict(call_keywords=sorted(kws), default_fallback_false=bool(w6))

    # W4：构造器形参与能力类
    sgc = (ROOT / "simplcore/core/arch/sgc.py").read_text(encoding="utf-8")
    st = ast.parse(sgc)
    cls = next(n for n in ast.walk(st)
               if isinstance(n, ast.ClassDef) and n.name == "SpectralGlobalConv")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    args = {a.arg for a in init.args.args}
    fp = (ROOT / "simplcore/core/arch/fastpath.py").read_text(encoding="utf-8")
    ft = ast.parse(fp)
    names = {n.name for n in ft.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    w4 = ("fast_proj" in args and "compile_forward" in args
          and "FusedInGateProjection" in names and "maybe_compile" in names)
    gates["W4"] = bool(w4)
    detail["W4"] = dict(init_has=["fast_proj" in args, "compile_forward" in args],
                        capability_classes=sorted(names))

    # W5：参数账（两个开关不是参数；FusedInGateProjection 只做权重 cat 视图）
    w5 = ('torch.cat' in fp and 'self._in.weight' in fp
          and 'self._gate.weight' in fp
          and not any(isinstance(n, ast.ClassDef) and "Parameter" in ast.unparse(n)
                      for n in ft.body if isinstance(n, ast.ClassDef)
                      and n.name == "FusedInGateProjection"))
    gates["W5"] = bool(w5)
    detail["W5"] = dict(note="fast_proj/compile_forward 是构造器开关，不创建参数；"
                             "融合投影对 nn.Linear.weight 做 cat 视图，梯度照常回传",
                        config_param_fields_before=len(fmap) - 2)

    # W7：降级契约（无 torch 环境下 maybe_compile(enabled=False) 原样返回）
    sys.path.insert(0, str(ROOT / "simplcore/core/arch"))
    import fastpath
    marker = lambda x: x
    w7 = (fastpath.maybe_compile(marker, False, name="x") is marker
          and isinstance(fastpath.compile_info(), dict))
    gates["W7"] = bool(w7)
    detail["W7"] = dict(compile_info=fastpath.compile_info())

    # W8：纯度（只看接线三处新增源码，不看全仓既有标识符）
    added = reg + sgc + fp
    ids = set()
    for n in ast.walk(ast.parse(added)):
        if isinstance(n, ast.Name): ids.add(n.id)
        if isinstance(n, ast.Attribute): ids.add(n.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    w8 = not hits
    gates["W8"] = bool(w8)
    detail["W8"] = dict(banned_hits=hits)

    verdict = "PASS" if all(gates.values()) else "FAIL"
    d = dict(generated_by="scripts/fastpath_wiring_check.py",
             created=__import__("time").strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=gates, detail=detail,
             note="纯静态/配置级自证：本机无 torch/GPU，未实例化 mixer、未跑真训、"
                  "未测任何吞吐。1–2× 仍是 GPU 可达目标，不是本轮结论。",
             boundaries=["不产生性能/质量宣称，不冲抵 docs/FASTPATH_BENCH.md 的 CPU 读数",
                         "只接主名 sgc 的 SpectralGlobalConv 一份，其它分支不传参",
                         "缺省关闭、逐位不变；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in gates.items(): print(f"  [{ 'PASS' if v else 'FAIL' }] {k}", flush=True)
    print(f"FASTPATH_WIRING_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", gates


if __name__ == "__main__":
    check()
