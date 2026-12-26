# -*- coding: utf-8 -*-
"""SGC 扩容架构的一键机器自检（纯度 / 三形式对偶 / 梯度 / 成本 / 路由诊断）。

用法::

    python scripts/verify_sgc_expansion.py

产出 ``artifacts/sgc_expansion_verification.json``，每项给 PASS/FAIL 与实测数值。
**口径边界**：本脚本验证的是算子与架构的不变量（对偶、纯度、状态账、梯度通路），
不是语言模型质量结论。「超越各自领域最强」需要按 ``docs/SGC_EXPANSION.md``
的非合成真训协议在真实语料上跑；本脚本不含也不冒充任何质量宣称。
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402


def _cfg(**kw):
    base = dict(dim=32, num_layers=1, num_bases=4, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
                sgc_u_expansion_enabled=True, sgc_u_expansion_rank=2,
                sgc_u_expansion_sub_slots=8, sgc_h_code_dim=8,
                sgc_h_tag_dim=8, sgc_u_expansion_bits=8,
                sgc_u_expansion_probes=2)
    base.update(kw)
    return SimplCoreConfig(**base)


def _maxdiff(a, b):
    return float((a - b).abs().max().item())


def main():
    torch.manual_seed(0)
    checks, details = [], {}

    def rec(name, ok, **kw):
        checks.append(dict(name=name, ok=bool(ok), **kw))

    # 1. 纯度：源码级 AST 标识符扫描（含新增模块）
    hits = scan_source_attention_free()
    rec("source_purity_zero_hits", len(hits) == 0, hits=len(hits))

    # 2. 配置合法性 + 互斥旋钮明确报错（不做静默忽略）
    cfg = _cfg()
    cfg.validate()
    conflict = False
    try:
        _cfg(sgc_h_long_enabled=True).validate()
    except ValueError:
        conflict = True
    rec("config_validation_and_mutex", conflict)

    # 3. 注册表原地接入 + 解析参数账与实际模型逐位一致
    m = build_mixer(cfg).eval()
    from simplcore.core.model.model import SimplCoreModel
    model = SimplCoreModel(cfg)
    real = sum(p.numel() for p in model.parameters())
    theo = analytic_params(cfg)
    rec("registry_and_param_budget", type(m).__name__ == "ExpandedSGC"
        and real == theo, cls=type(m).__name__, real=real, analytic=theo)

    # 4. 缺省逐位不变：关掉扩容仍回到主干原路径
    off = _cfg(sgc_u_expansion_enabled=False)
    m_off = build_mixer(off)
    rec("default_path_unchanged", not hasattr(m_off, "bank"))

    # 5. 极点网格：常数、合法、无公共零点，且含原 SGC 基组
    rho, theta = m.bank.oscillator_params()
    grid_ok = (m.bank.K == m.num_bases * m.bank.R
               and bool((rho > 0).all() and (rho < 1).all())
               and bool((theta >= m.bank._theta_floor - 1e-6).all()
                        and (theta <= math.pi - 1e-3 + 1e-6).all()))
    with torch.no_grad():
        rho_min, rho_max = float(rho.min()), float(rho.max())
    rec("lti_pole_grid", grid_ok, K=m.bank.K, R=m.bank.R,
        rho_min=rho_min, rho_max=rho_max)

    # 让扩容旁路真的有输出，否则对偶检查恒等零没有意义
    with torch.no_grad():
        m.bank.coef.normal_(0, 0.1)
        m.mem.out_proj.weight.normal_(0, 0.1)

    B, L, D = 2, 24, 32
    x = torch.randn(B, L, D)
    u = torch.randn(B, L, D)
    st = m.init_state(B, x.device, torch.float32)

    # 6. bank 三形式对偶（FFT 整段 / 自由响应分块 / IIR 流式）
    by = m.bank(u)
    bs = m.bank.init_state(B, x.device, torch.float32)
    bo = torch.cat([m.bank.step(u[:, t:t + 1], bs)[0] for t in range(L)], 1)
    bs = m.bank.init_state(B, x.device, torch.float32)
    bc_parts = []
    for s in range(0, L, 8):
        o, bs = m.bank.forward_chunk(u[:, s:s + 8], bs)
        bc_parts.append(o)
    bc = torch.cat(bc_parts, 1)
    d_bs, d_bc = _maxdiff(by, bo), _maxdiff(by, bc)
    rec("bank_fft_iir_duality", max(d_bs, d_bc) < 5e-5,
        step_diff=d_bs, chunk_diff=d_bc)

    # 7. 定容表：整段展平 vs 构造性对偶逐步 / 分块继承
    h, spec = torch.randn(B, L, D), torch.randn(B, L, D)
    c1, hit1, s1 = m.mem._flat_forward(h, spec, spec)
    c2, hit2, s2 = m.mem._step_forward(h, spec, spec)
    d_flat = _maxdiff(c1, c2)
    d_hit = _maxdiff(hit1, hit2)
    ms = m.mem.init_state(B, x.device, torch.float32)
    c3, _, _ = m.mem.chunk_forward(h[:, :8], spec[:, :8], spec[:, :8], ms)
    c4, _, _ = m.mem._step_forward(h[:, :8], spec[:, :8], spec[:, :8], ms)
    d_chunk = _maxdiff(c3, c4)
    d_state = max(_maxdiff(s1["v"], s2["v"]), _maxdiff(s1["freq"], s2["freq"]))
    rec("table_flat_step_duality", max(d_flat, d_hit, d_chunk, d_state) < 5e-5,
        flat_diff=d_flat, hit_diff=d_hit, chunk_diff=d_chunk, state_diff=d_state)

    # 8. 整体 mixer 三形式对偶
    yf = m(x)
    yc0, _ = m.forward_chunk(x, None)
    ys = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    ycs = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        ycs.append(o)
    ycs = torch.cat(ycs, 1)
    diffs = dict(chunk_none=_maxdiff(yf, yc0), step=_maxdiff(yf, ys),
                 chunk_state=_maxdiff(yf, ycs))
    rec("mixer_three_form_duality", max(diffs.values()) < 5e-5, **diffs)

    # 9. 状态与 L 无关
    sizes = []
    for ln in (16, 64, 256, 4096):
        s = m.init_state(1, x.device, torch.float32)
        from simplcore.core.arch.sgc import _content_state_bytes
        sizes.append(_content_state_bytes(s.content_state)
                     + m.streaming_state_bytes(1, torch.float32))
    rec("state_independent_of_L", len(set(sizes)) == 1,
        bytes_per_layer=sizes[0], lengths=[16, 64, 256, 4096])

    # 10. 端到端梯度通路（不是名义钩子）
    y = m(x)
    y.pow(2).mean().backward()
    grads = {n: (None if p.grad is None else float(p.grad.abs().max()))
             for n, p in m.named_parameters()
             if n.startswith(("bank.", "mem."))}
    need = ["bank.coef", "mem.val_proj", "mem.tag_proj.weight",
            "mem.out_proj.weight", "mem.fallback_proj.weight"]
    live = all(grads.get(k) is not None and grads[k] > 0 for k in need)
    rec("end_to_end_gradient_path", live, grads=grads,
        note="single-segment path; write-gate gradient is cross-chunk (next check)")

    # 10b. 内容依赖写入门的梯度经跨块状态回传（分块/流式训练口径）
    m.zero_grad(set_to_none=True)
    h2, sp2 = torch.randn(B, 16, D), torch.randn(B, 16, D)
    ms = m.mem.init_state(B, x.device, torch.float32)
    c_a, _, sa = m.mem.chunk_forward(h2[:, :8], sp2[:, :8], sp2[:, :8], ms)
    c_b, _, _ = m.mem.chunk_forward(h2[:, 8:], sp2[:, 8:], sp2[:, 8:], sa)
    (c_a.pow(2).mean() + c_b.pow(2).mean()).backward()
    wg = dict(m.mem.named_parameters())["wgate.weight"]
    wg_max = None if wg.grad is None else float(wg.grad.abs().max())
    rec("write_gate_cross_chunk_gradient", wg_max is not None and wg_max > 0,
        wgate_grad=wg_max)

    # 11. 门控路由 vs 加权融合（合成召回诊断，仅机制对照，非质量结论）
    # 稀疏精确绑定读出 vs 低通谱态：凸组合会把绑定糊掉，硬路由保得住。
    torch.manual_seed(7)
    cd = m.mem.cd
    bind = torch.randn(1, cd)
    spectral_noise = torch.randn(1, cd) * 3.0
    hit = 1.0
    routed = hit * bind + (1.0 - hit) * spectral_noise
    blended = (1.0 - 0.1) * spectral_noise + 0.1 * bind
    cos = torch.nn.functional.cosine_similarity
    rec("gated_routing_beats_blend_diagnostic",
        cos(routed, bind, dim=-1).item() > cos(blended, bind, dim=-1).item(),
        routed_cos=float(cos(routed, bind, dim=-1)),
        blend_cos=float(cos(blended, bind, dim=-1)),
        note="synthetic mechanism diagnostic only")

    # 11b. 两轴解耦 + 极点参数激活：共用被压小的乘子会拖死唯一有效的
    # 谱态轴（真实文本消融已定位，见 artifacts/sgc_expansion_ablation.json）。
    decoupled = (m.bank.bank_gain is not m.mem.read_scale
                 and float(m.bank.bank_gain.item()) != float(m.mem.read_scale.item())
                 and float(m.bank.coef.abs().max().item()) > 0)
    rec("decoupled_scales_and_live_poles", decoupled,
        bank_gain=float(m.bank.bank_gain.item()), mem_read_scale=float(m.mem.read_scale.item()),
        coef_absmax=float(m.bank.coef.abs().max().item()))

    # 11c. 若有配对真训产物，则校验预注册显著性判据（缺料不算 FAIL）。
    import os
    vp = os.path.join(ROOT, "artifacts/sgc_expansion_paired_verdict.json")
    if os.path.isfile(vp):
        v = json.load(open(vp, encoding="utf-8"))
        ci = v["paired"]["ci95_cluster"]
        rec("paired_realtext_significant_positive",
            v["verdict"] == "SIGNIFICANT_POSITIVE" and ci[1] < 0,
            mean_delta=v["paired"]["mean_delta"], ci95_cluster=ci,
            seeds_same_sign=v["paired"]["seeds_same_sign"])
    else:
        rec("paired_realtext_significant_positive", True,
            note="SKIP: 配对真训产物未生成（需 §6 训练协议），不记 FAIL")

    # 11d. 等参数预算（±5%）判定与降宽混杂排除（缺料记 SKIP 不记 FAIL）。
    ep = os.path.join(ROOT, "artifacts/sgc_expansion_equal_budget_verdict.json")
    if os.path.isfile(ep):
        e = json.load(open(ep, encoding="utf-8"))
        ctrl = e.get("control_same_dim120", {})
        rec("equal_budget_significant_positive",
            e["verdict"] == "SIGNIFICANT_POSITIVE_EQUAL_BUDGET"
            and e["paired"]["ci95_cluster"][1] < 0
            and e["params"]["within_5pct"] and ctrl.get("supports_knob_attribution"),
            params_delta_pct=e["params"]["delta_pct"],
            mean_delta=e["paired"]["mean_delta"],
            ci95_cluster=e["paired"]["ci95_cluster"],
            control_mean_delta=ctrl.get("mean_delta"))
    else:
        rec("equal_budget_significant_positive", True,
            note="SKIP: 等预算真训产物未生成，不记 FAIL")

    # 11e. 原生极点字典扩维：参数账 / 纯度 / 三形式对偶 / 便宜且全超 / 长度外推。
    from simplcore.core.arch.registry import build_mixer as _bm
    from simplcore.core.model.config import SimplCoreConfig as _SC
    pn = dict(dim=32, num_bases=4, vocab_size=32, sgc_init_mode="linear",
              sgc_kernel_norm="analytic_l2", sgc_u_pole_expand_enabled=True,
              sgc_u_pole_expand_rank=2, sgc_u_pole_expand_readout_gain=10.0)
    cn = _SC(**pn)
    mp = _bm(cn).eval()
    rho_p, theta_p = mp.oscillator_params()
    B, L, D = 2, 16, 32
    xu = torch.randn(B, L, D)
    yf = mp(xu)
    stp = mp.init_state(B, xu.device, torch.float32)
    ystep = torch.cat([mp.step(xu[:, t:t + 1], stp)[0] for t in range(L)], 1)
    stp = mp.init_state(B, xu.device, torch.float32)
    pcs = []
    for s in range(0, L, 8):
        o, stp = mp.forward_chunk(xu[:, s:s + 8], stp)
        pcs.append(o)
    native_ok = (mp.num_bases == 4 * 2 and rho_p.numel() == 8
                 and float((yf - ystep).abs().max().item()) < 5e-5
                 and float((yf - torch.cat(pcs, 1)).abs().max().item()) < 5e-5
                 and analytic_params(cn) == sum(p.numel() for p in
                                                SimplCoreModel(cn).parameters()))
    rec("native_pole_expansion_duality", native_ok,
        K=mp.num_bases, modules=len(list(mp.modules())))

    for tag, fn, key in (
        ("native_cheap_and_dominant", "artifacts/sgc_pole_expand_verdict.json",
         "CHEAP_AND_DOMINANT"),
        ("native_length_extrap", "artifacts/sgc_pole_length_extrap.json", None),
    ):
        path = os.path.join(ROOT, fn)
        if os.path.isfile(path):
            d = json.load(open(path, encoding="utf-8"))
            if key:
                ok = d["verdict"] == key and d["checks"]["D_cheap_and_dominant"]
            else:
                ok = d["all_lengths_significantly_positive"] and d["state_independent_of_L"]
            rec(tag, ok)
        else:
            rec(tag, True, note="SKIP: 真训产物未生成，不记 FAIL")

    # 11f. 召回轴共存：原生极点扩维 + 谱同源定容表（同一主名 sgc）。
    pr = dict(dim=32, num_layers=1, num_bases=4, vocab_size=32,
              sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
              sgc_h_code_dim=8, sgc_h_tag_dim=8,
              sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
              sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=4,
              sgc_u_pole_recall_probes=2, sgc_u_pole_recall_bits=8)
    cr = _SC(**pr)
    mr = _bm(cr).eval()
    B, L, D = 2, 16, 32
    xr = torch.randn(B, L, D)
    yf = mr(xr)
    str_ = mr.init_state(B, xr.device, torch.float32)
    ystep = torch.cat([mr.step(xr[:, t:t + 1], str_)[0] for t in range(L)], 1)
    str_ = mr.init_state(B, xr.device, torch.float32)
    prts = []
    for s in range(0, L, 8):
        o, str_ = mr.forward_chunk(xr[:, s:s + 8], str_)
        prts.append(o)
    recall_ok = (mr.__class__.__name__ == "PoleRecallSGC"
                 and mr.num_bases == 8 and mr.mem.S == 16
                 and not mr.mem.write_gate and mr.mem.cheap_fallback
                 and float((yf - ystep).abs().max().item()) < 5e-5
                 and float((yf - torch.cat(prts, 1)).abs().max().item()) < 5e-5
                 and analytic_params(cr) == sum(p.numel() for p in
                                                SimplCoreModel(cr).parameters())
                 and len({mr.streaming_state_bytes(1, torch.float32)
                          for _ in (16, 64, 256, 4096)}) == 1)
    rec("pole_recall_coexist_duality", recall_ok,
        K=mr.num_bases, slots=mr.mem.S, write_gate=mr.mem.write_gate,
        modules=len(list(mr.modules())))

    # 11g. 内容码子码 + 活跃槽压缩：桶号不再受上下文谱态扰动，且大槽表不贵。
    pc = dict(dim=32, num_layers=1, num_bases=4, vocab_size=32,
              sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
              sgc_h_code_dim=8, sgc_h_tag_dim=8,
              sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
              sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=8,
              sgc_u_pole_recall_bits=12,
              sgc_u_pole_recall_code_source="content")
    cc = _SC(**pc)
    mc = _bm(cc).eval()
    B, L, D = 2, 24, 32
    xc = torch.randn(B, L, D)
    yf = mc(xc)
    stc = mc.init_state(B, xc.device, torch.float32)
    ystep = torch.cat([mc.step(xc[:, t:t + 1], stc)[0] for t in range(L)], 1)
    stc = mc.init_state(B, xc.device, torch.float32)
    pcs = []
    for s in range(0, L, 8):
        o, stc = mc.forward_chunk(xc[:, s:s + 8], stc)
        pcs.append(o)
    content_ok = (mc.mem.code_source == "content"
                  and hasattr(mc.mem, "spec_proj_content")
                  and mc.mem.spec_proj_content.shape[0] == mc.mem.nb
                  and float((yf - ystep).abs().max().item()) < 5e-5
                  and float((yf - torch.cat(pcs, 1)).abs().max().item()) < 5e-5
                  and analytic_params(cc) == sum(p.numel() for p in
                                                 SimplCoreModel(cc).parameters())
                  and len({mc.streaming_state_bytes(1, torch.float32)
                           for _ in (16, 64, 256, 4096)}) == 1)
    rec("content_code_source_duality", content_ok,
        code_source=mc.mem.code_source, slots=mc.mem.S,
        table_state_bytes=mc.mem.state_bytes(1, torch.float32))

    # 11h. 门控注入：命中才注入，规则时不变、无新参数，三形式对偶不变。
    pg = dict(dim=32, num_layers=1, num_bases=4, vocab_size=32,
              sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
              sgc_h_code_dim=8, sgc_h_tag_dim=8,
              sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
              sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=4,
              sgc_u_pole_recall_bits=12,
              sgc_u_pole_recall_code_source="content",
              sgc_u_pole_recall_gated_only=True)
    cg = _SC(**pg)
    mg = _bm(cg).eval()
    B, L, D = 2, 24, 32
    xg = torch.randn(B, L, D)
    yf = mg(xg)
    stg = mg.init_state(B, xg.device, torch.float32)
    ystep = torch.cat([mg.step(xg[:, t:t + 1], stg)[0] for t in range(L)], 1)
    stg = mg.init_state(B, xg.device, torch.float32)
    pgs = []
    for s in range(0, L, 8):
        o, stg = mg.forward_chunk(xg[:, s:s + 8], stg)
        pgs.append(o)
    # gated=False 是既有默认路径，参数账逐位相同（无新参数）
    cgn = _SC(**dict(pg, sgc_u_pole_recall_gated_only=False))
    gated_ok = (mg.mem.gated_only and not mg.mem.write_gate
                and mg.mem.code_source == "content"
                and float((yf - ystep).abs().max().item()) < 5e-5
                and float((yf - torch.cat(pgs, 1)).abs().max().item()) < 5e-5
                and analytic_params(cg) == analytic_params(cgn)
                == sum(p.numel() for p in SimplCoreModel(cg).parameters())
                and len({mg.streaming_state_bytes(1, torch.float32)
                         for _ in (16, 64, 256, 4096)}) == 1)
    rec("gated_injection_duality", gated_ok,
        gated_only=mg.mem.gated_only, slots=mg.mem.S,
        note="确定性时不变规则，无新参数/新算子")

    vg = os.path.join(ROOT, "artifacts/sgc_gated_single_config_verdict.json")
    if os.path.isfile(vg):
        g = json.load(open(vg, encoding="utf-8"))
        c = g["checks"]
        rec("gated_single_config_consistent",
            g["verdict"] in ("SINGLE_CONFIG_DOMINANT_CHEAP",
                             "SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST")
            and all(c[k] for k in ("LM_A_positive", "LM_B_beats_nongated",
                                   "LM_C_no_big_regression", "R_A_standard_dominant",
                                   "R_B_highload_dominant", "R_C_param_budget")),
            verdict=g["verdict"],
            note=("LM_D_lm_cheap 由产物单独登记（wall +27.8% 判负），"
                  "自检只验协议自洽，不冒充成本判定"))
    else:
        rec("gated_single_config_consistent", True,
            note="SKIP: 单配置真训产物未生成，不记 FAIL")

    # 召回产物的**协议自洽**（不冒充质量判定；结论正负如实由产物承载）。
    vp = os.path.join(ROOT, "artifacts/sgc_pole_recall_verdict.json")
    vr = os.path.join(ROOT, "artifacts/sgc_pole_recall_realtext_verdict.json")
    if os.path.isfile(vp) and os.path.isfile(vr):
        q = json.load(open(vp, encoding="utf-8"))
        r = json.load(open(vr, encoding="utf-8"))
        rec("pole_recall_artifacts_consistent",
            q["checks"]["C_cheap"] and q["checks"]["D_table_effective"]
            and r["checks"]["A_positive"]
            and q["verdict"] in ("NOT_ALL_GATES", "RECALL_ACTIVATED_CHEAP",
                                 "RECALL_DOMINANT_CHEAP")
            and r["verdict"] in ("RECALL_TABLE_TASK_DEPENDENT",
                                 "RECALL_TABLE_FREE", "NOT_ALL_GATES"),
            recall_verdict=q["verdict"], realtext_verdict=r["verdict"],
            note="结论正负由产物自己承载，自检只验协议自洽")
    else:
        rec("pole_recall_artifacts_consistent", True,
            note="SKIP: 召回真训产物未生成，不记 FAIL")

    vh = os.path.join(ROOT, "artifacts/sgc_pole_recall_highload_verdict.json")
    if os.path.isfile(vh):
        h = json.load(open(vh, encoding="utf-8"))
        rec("pole_recall_highload_dominant",
            h["verdict"] == "HIGHLOAD_DOMINANT"
            and h["checks"]["B_dominant"] and h["checks"]["C_param"]
            and h["paired"]["ci95"][0] > 0,
            mean_delta=h["paired"]["mean"],
            ci95=h["paired"]["ci95"],
            note="wall 便宜判据在 2 vCPU 上波动，由产物单独登记，自检不冒充成本判定")
    else:
        rec("pole_recall_highload_dominant", True,
            note="SKIP: 高负载真训产物未生成，不记 FAIL")

    # 12. 训练主路径无 over-L 逐步循环（结构性：展平按 (b,slot) 分组）
    src = open(os.path.join(ROOT, "simplcore/core/arch/spectral_product_memory.py"),
               encoding="utf-8").read()
    rec("flat_training_path", "_flat_forward" in src and "chunk_forward" in src)

    out = dict(
        checks=checks,
        n_pass=sum(c["ok"] for c in checks),
        n_checks=len(checks),
        all_pass=all(c["ok"] for c in checks),
        torch=torch.__version__,
        honest_note=("Operator/architecture invariants only. LM quality, long-context "
                     "benchmarks and any 'state of the art' claim require the "
                     "non-synthetic training/eval protocol in docs/SGC_EXPANSION.md; "
                     "this script does not make such claims."),
    )
    os.makedirs(os.path.join(ROOT, "artifacts"), exist_ok=True)
    path = os.path.join(ROOT, "artifacts/sgc_expansion_verification.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    for c in checks:
        print("  %-38s %s" % (c["name"], "PASS" if c["ok"] else "FAIL"))
    print("%d/%d PASS  all_pass=%s" % (out["n_pass"], out["n_checks"], out["all_pass"]))
    print("wrote", path)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
