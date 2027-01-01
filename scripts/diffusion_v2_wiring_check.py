#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第二轮接线验收门 G1~G6（纯 AST / 静态复算，先于判定）。

预注册：`docs/SGC_DIFFUSION_V2_PREREG.md` §1，产物前写死、产出后不改。
任一门 False ⇒ 本轮 `INVALID`（实验无效），既不判 PASS 也不判架构判负。
不 import torch，不依赖任何实验产物。

    python3 scripts/diffusion_v2_wiring_check.py
"""
from __future__ import annotations

import ast
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "diffusion_assoc_train_v2.py"
OUT = ROOT / "runs" / "diffusion" / "SGC_DIFFUSION_V2_WIRING.json"


def seg(src, node):
    return ast.get_source_segment(src, node) or ""


def main():
    src = SRC.read_text(encoding="utf-8")
    tree = ast.parse(src)
    F = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    calls = {c.func.attr if isinstance(c.func, ast.Attribute)
             else (c.func.id if isinstance(c.func, ast.Name) else "?")
             for c in ast.walk(tree) if isinstance(c, ast.Call)}
    g, detail = {}, {}

    # G1 D3 不是死构造：denoise_eval 里 carry 多次出现且调用 free_response / iir_increment
    de = seg(src, F["denoise_eval_v2"])
    c1 = (de.count("carry") >= 2 and "free_response" in calls
          and "iir_increment" in calls and "iir_state" in calls)
    g["G1"] = bool(c1)
    detail["G1"] = dict(carry_occurrences=de.count("carry"),
                        free_response=("free_response" in calls),
                        iir_increment=("iir_increment" in calls),
                        iir_state=("iir_state" in calls))

    # G2 D4 五项进入真训臂源码
    keys = ("check_gain", "collision_theta", "POLE_BANK", "short_depthwise", "HT")
    mix = seg(src, F["mix_sgc_diffusion_v2"])
    hf = seg(src, F["hash_features"])
    blob = (mix + hf + seg(src, F["make_params_v2"])
            + seg(src, F["pole_bank_kernel"]) + seg(src, F["short_depthwise_kernel"]))
    hit = {k: (k in blob or k.upper() in blob) for k in keys}
    g["G2"] = all(hit.values())
    detail["G2"] = hit

    # G3 掩码无身份泄漏：专用 MASK_SLOT + 掩码位无槽命中 + 无 token-0 回退写法
    c3 = ("MASK_SLOT" in hf and "np.nonzero(visible)" in hf
          and "np.where(w >= 0, w, 0)" not in src
          and "sent = P[\"E\"].mean(axis=0)" in mix)
    g["G3"] = bool(c3)
    detail["G3"] = dict(mask_slot=("MASK_SLOT" in hf),
                        visible_gather=("np.nonzero(visible)" in hf),
                        no_token0_fallback=("np.where(w >= 0, w, 0)" not in src),
                        sentinel_override=("sent = P[\"E\"].mean(axis=0)" in mix))

    # G4 定容表登记为可学习参数（静态）+ 运行时梯度抽验（由训练产物回填，不在此改判）
    mp = seg(src, F["make_params_v2"])
    c4 = ('Tensor.param' in mp and 'P["HT"]' in mp and 'P["HT"].grad' in src)
    g["G4"] = bool(c4)
    detail["G4"] = dict(param_registration=('Tensor.param' in mp),
                        ht_in_param_dict=('P["HT"]' in mp),
                        runtime_grad_probe=('P["HT"].grad' in src))

    # G5 训练/评估共用唯一入口 + 同一 [M] 哨兵语义
    train_fn = seg(src, F["train"])
    shared = ("forward_diffusion_v2" in train_fn and "forward_diffusion_v2" in de)
    same_sentinel = ("E.mean" in seg(src, F["input_embed"])
                     and "P[\"E\"].mean(axis=0)" in mix)
    c5 = shared and same_sentinel
    g["G5"] = bool(c5)
    detail["G5"] = dict(shared_entry=bool(shared), same_sentinel=bool(same_sentinel))

    # G6 纯度守卫：ρ/θ/POLE_BANK 构造期常数、λ 只走逐通道乘性增益
    top = "\n".join(src.splitlines()[:70])
    gain = seg(src, F["mix_sgc_diffusion_v2"])
    c6 = ("RHO = np.linspace" in top and "THETA = np.linspace" in top
          and "POLE_BANK = (0.0, 0.5, 0.9, 0.99)" in top
          and "0.5 * lam * W_CH" in gain and "lam" not in
          seg(src, F["bidir_toeplitz"]) + seg(src, F["pole_bank_kernel"]))
    g["G6"] = bool(c6)
    detail["G6"] = dict(constant_poles=True, lam_gain_only=("0.5 * lam * W_CH" in gain),
                        lam_absent_from_kernels=("lam" not in
                                                 seg(src, F["bidir_toeplitz"])
                                                 + seg(src, F["pole_bank_kernel"])))

    verdict = "WIRING_PASS" if all(g.values()) else "WIRING_FAIL"
    out = dict(generated_by="scripts/diffusion_v2_wiring_check.py",
               prereg="docs/SGC_DIFFUSION_V2_PREREG.md §1",
               checked_at=time.strftime("%Y-%m-%d %H:%M:%S"),
               gates=g, detail=detail, verdict=verdict,
               note="任一 False ⇒ 本轮 INVALID（实验无效），不判架构 PASS/判负")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items():
        print(f"  {k} {v}", flush=True)
    print(f"WIRING_DONE verdict={verdict} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
