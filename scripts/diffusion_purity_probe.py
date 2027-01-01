#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扩散-SGC 纯度守卫：9 条 AST 复算（设计 §4，沿用 WIRING_PROBE.json 方式）。

前 6 条是既有构造性对偶 / 接线判据在扩散路径上的对应项（防
`ste_hash / write_gate` 式死构造），后 3 条是设计明确要求新增：

  7. ρ_m / θ_m / a_m / φ_m 的赋值表达式中不含 λ、不含输入张量 x；
  8. 反时间 IIR 与前向 IIR 同为固定系数二阶递推，无 softmax、无跨槽归一化；
  9. 时间步嵌入的输出仅出现在逐通道乘性增益或加性偏置位置。

另复算「λ 通路经 _content_branch → self.mem 接进整段训练前向」的构造性
对偶，防止再出现死构造。静态 AST 复算不实例化模型、不测吞吐。
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "simplcore/core/arch/registry.py"
CFG = ROOT / "simplcore/core/model/config.py"
SRC = ROOT / "simplcore/core/arch/sgc_diffusion.py"
OUT = ROOT / "docs/SGC_DIFFUSION_PURITY.json"

BANNED_CALLS = {"softmax", "log_softmax", "scaled_dot_product_attention",
                "bmm", "matmul", "einsum", "normalize"}
BANNED_NAMES = {"softmax", "log_softmax", "q_proj", "k_proj", "v_proj",
                "qkv", "attn_weights", "cross_slot_norm"}


def tree(p):
    return ast.parse(p.read_text(encoding="utf-8"))


def funcs(t):
    return {n.name: n for n in ast.walk(t) if isinstance(n, ast.FunctionDef)}


def calls(node):
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.append(f.attr if isinstance(f, ast.Attribute) else
                       (f.id if isinstance(f, ast.Name) else "?"))
    return out


def names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def has_name(node, key):
    return key in names(node)


def main():
    tr, tc, ts = tree(REG), tree(CFG), tree(SRC)
    fr, fs = funcs(tr), funcs(ts)
    src_text = SRC.read_text(encoding="utf-8")
    g = {}

    # G1：registry 接线（主名 sgc 下的开关分支）
    b = fr.get("_build_sgc")
    g["G1_registry_branch"] = bool(
        b and any(isinstance(n, ast.Constant) and n.value == "sgc_diffusion_enabled"
                  for n in ast.walk(b))
        and "_build_sgc_diffusion" in calls(b)
        and fr.get("_build_sgc_diffusion") is not None)

    # G2：config 五个旋钮缺省关闭 / 缺省值
    cfg_txt = tc and CFG.read_text(encoding="utf-8")
    g["G2_config_defaults"] = all(
        s in cfg_txt for s in
        ("sgc_diffusion_enabled: bool = False", "sgc_diffusion_steps: int = 8",
         "sgc_diffusion_bidir: bool = True", "sgc_diffusion_carry: float = 0.9",
         "sgc_diffusion_remask: bool = False"))

    # G3：λ 通路经 _content_branch → self.mem 接进整段训练前向（构造性对偶）
    fwd, cb = fs.get("forward"), fs.get("_content_branch")
    g["G3_content_branch_wiring"] = bool(
        fwd and cb and "_content_branch" in calls(fwd)
        and has_name(cb, "self") and "step_readout" in calls(cb)
        and has_name(cb, "mem") and "timestep_mlp" in calls(fwd))

    # G4：T 步迭代去噪循环存在且消费去噪步数
    dn = fs.get("denoise")
    g["G4_denoise_step_loop"] = bool(
        dn and any(isinstance(n, ast.For) for n in ast.walk(dn))
        and has_name(dn, "diffusion_steps") and has_name(dn, "range"))

    # G5：前向 IIR 固定系数、无 softmax / 跨槽归一化
    fi, ri = fs.get("forward_iir"), fs.get("reverse_iir")
    g["G5_forward_iir_fixed"] = bool(
        fi and has_name(fi, "rho_m") and has_name(fi, "theta_m")
        and not (BANNED_CALLS & set(calls(fi)))
        and not (BANNED_NAMES & names(fi)))

    # G6：哈希旁路固定维注入、无跨槽归一化权重 / QKV / 成对打分
    g["G6_hash_fixed_injection"] = bool(
        cb and "step_readout" in calls(cb)
        and not (BANNED_CALLS & set(calls(cb)))
        and not (BANNED_NAMES & names(cb)))

    # G7：ρ/θ/a/φ 赋值表达式不含 λ、不含 x
    init = fs.get("__init__")
    bad = []
    if init:
        for n in ast.walk(init):
            val = None
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and n.func.attr == "register_buffer" and len(n.args) >= 2 \
                    and isinstance(n.args[0], ast.Constant) \
                    and n.args[0].value in ("rho_m", "theta_m", "phi_m", "a_m"):
                val = n.args[1]
            elif isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Attribute) and t.attr == "a_m"
                    for t in n.targets):
                val = n.value
            if val is not None and ({"lam", "x"} & names(val)):
                bad.append(ast.dump(val)[:80])
    g["G7_poles_lambda_free"] = bool(init and not bad)

    # G8：反时间 IIR 与前向同为固定系数二阶递推、无 softmax / 跨槽归一化
    g["G8_reverse_iir_fixed"] = bool(
        ri and fi and has_name(ri, "rho_m") and has_name(ri, "theta_m")
        and any(isinstance(n, ast.For) for n in ast.walk(ri))
        and not (BANNED_CALLS & set(calls(ri)))
        and not (BANNED_NAMES & names(ri)))

    # G9：timestep 嵌入输出仅出现在逐通道乘性增益 / 加性偏置位置
    ok9, uses = True, []
    if fwd:
        for n in ast.walk(fwd):
            if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "g" for t in n.targets):
                if not (isinstance(n.value, ast.Call) and
                        getattr(n.value.func, "attr", None) == "timestep_mlp"):
                    ok9 = False
        for n in ast.walk(fwd):
            if isinstance(n, (ast.BinOp, ast.Call)) and has_name(n, "g"):
                uses.append(type(n).__name__)
                if isinstance(n, ast.BinOp) and not isinstance(n.op, (ast.Mult, ast.Add)):
                    ok9 = False
                if isinstance(n, ast.Call):
                    ok9 = False
    g["G9_timestep_gain_only"] = bool(ok9 and uses and "timestep_mlp" in calls(fwd))

    d = dict(
        generated_by="scripts/diffusion_purity_probe.py",
        prereg="设计 §4：既有 6 条接线/构造性对偶判据 + 新增 3 条；"
               "λ 通路经 _content_branch → self.mem 接进整段训练前向",
        gates=g,
        all_green=all(g.values()),
        verdict="PURITY_PASS" if all(g.values()) else "PURITY_FAIL",
        boundaries=["纯 AST 静态复算，无 torch、不实例化模型、不测吞吐",
                    "torch 侧构造与运行时对偶 NOT_EXECUTED（本环境无 torch）",
                    "不撤销 README §9；流式 O(1) 优势只在开关关闭时成立"],
        torch_available=False)
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  {k:32s} {v}", flush=True)
    print(f"PURITY_DONE {d['verdict']} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
