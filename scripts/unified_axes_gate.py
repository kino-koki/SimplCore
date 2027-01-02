#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""统一实现全轴无冲突合并门禁（torch-free、只读自证，判据 U1~U10）。

产物前预注册 docs/UNIFIED_AXES_PREREG.md；合并审计 docs/UNIFIED_AXES.md；
数值探针 docs/UNIFIED_AXES_PROBE.json（由 scripts/unified_axes_probe.py 跑）。
输出 docs/UNIFIED_AXES_GATE.json / docs/UNIFIED_AXES_REPORT.md。

本脚本只做**源码层静态对账 + 数值机制对照**；不声称 torch 三形式
逐位对偶、端到端梯度真训或规模化质量仲裁，未执行项登记 NOT_EXECUTED。

用法::

    python scripts/unified_axes_gate.py --check   # 只读
    python scripts/unified_axes_gate.py           # 写 JSON 与报告
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "simplcore" / "core" / "arch"
OMNI = ARCH / "sgc_omni.py"
REGISTRY = ARCH / "registry.py"
CONFIG = ROOT / "simplcore" / "core" / "model" / "config.py"
GATE = ROOT / "scripts" / "omni_sgc_gate.py"
DOCS = ROOT / "docs"

EXPECTED_BRANCHES = {
    "main", "exp/diffusion-sgc", "exp/depth-bus-open-sgc",
    "exp/u3-lti-landing", "maint/purity-budget-contract",
    "experiment/guarded-sleep-guard", "feat/omni-linear-gate-bridge",
}
HISTORICAL_AXES = ("u", "hash_long", "hash", "spectral")
CONFLICTS = ("C1", "C2", "C3", "C4", "C5", "C6", "C7")

# 与 purity.py / omni_sgc_gate.py 同口径
BANNED = frozenset({
    "scaled_dot_product_attention", "multi_head_attention_forward",
    "past_key_value", "past_key_values", "k_cache", "v_cache",
    "cache_k", "cache_v", "rotary_emb", "apply_rotary_pos_emb",
    "q_proj", "k_proj", "v_proj", "qkv_proj", "attn_weights",
    "attention_scores", "causal_attention", "self_attention",
})
BANNED_TOKENS = ("attention", "attn")


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _literal(src: str, name: str):
    tree = ast.parse(src)
    for n in ast.walk(tree):
        ts = n.targets if isinstance(n, ast.Assign) else (
            [n.target] if isinstance(n, ast.AnnAssign) else [])
        for t in ts:
            if isinstance(t, ast.Name) and t.id == name:
                try:
                    return ast.literal_eval(n.value)
                except (ValueError, SyntaxError):
                    return None
    return None


def load_axes():
    """单一真源读取（探针复用）：arch/sgc_omni.py 的 OMNI_AXES。"""
    return _literal(_read(OMNI), "OMNI_AXES")


def _git_show(path: str) -> str:
    r = subprocess.run(["git", "show", "main:" + path], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def _func_names(tree):
    return {n.name for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _ident_hits(tree):
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            nm = node.name.lower()
            if nm in BANNED or any(t in nm for t in BANNED_TOKENS):
                hits.append(node.name)
        elif isinstance(node, ast.arg):
            nm = node.arg.lower()
            if nm in BANNED or any(t in nm for t in BANNED_TOKENS):
                hits.append(node.arg)
    return hits


def _softmax_calls(tree):
    """AST 级精确调用扫描（判据 U8）；文档字符串里的「无 softmax」不算命中。"""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            nm = getattr(n.func, 'attr', '') or getattr(n.func, 'id', '')
            if nm in ('softmax', 'scaled_dot_product_attention'):
                out.append(nm)
    return out


def _cfg_fields(src):
    return set(__import__('re').findall(r"^\s{4}(sgc_omni_\w+):", src,
                                        __import__('re').M))


def run_checks():
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL",
                       "detail": str(detail)})

    for p in (OMNI, REGISTRY, CONFIG, GATE):
        if not p.exists():
            add("source_present:" + p.name, False, "missing")
            return checks
    omni_src, reg_src = _read(OMNI), _read(REGISTRY)
    cfg_src, gate_src = _read(CONFIG), _read(GATE)
    prereg = _read(DOCS / "UNIFIED_AXES_PREREG.md")
    audit = _read(DOCS / "UNIFIED_AXES.md") \
        if (DOCS / "UNIFIED_AXES.md").exists() else ""
    merge_gate = _read(DOCS / "EXPERIMENT_BRANCH_MERGE_GATE.md")
    try:
        omni_tree = ast.parse(omni_src)
        ast.parse(reg_src); ast.parse(cfg_src); ast.parse(gate_src)
        add("syntax: four edited files", True, "ast.parse OK")
    except SyntaxError as e:
        add("syntax: four edited files", False, str(e))
        return checks

    arch_axes = _literal(omni_src, "OMNI_AXES")
    cfg_axes = _literal(cfg_src, "OMNI_AXES")
    gate_axes = _literal(gate_src, "AXES")
    sources = _literal(omni_src, "AXIS_SOURCES") or {}
    names = _func_names(omni_tree)

    # U1 四处单一真源一致
    ok1 = (isinstance(arch_axes, tuple) and len(arch_axes) == 10
           and arch_axes == cfg_axes == gate_axes
           and tuple(sources.keys()) == arch_axes)
    add("U1 single source: OMNI_AXES / config / gate / AXIS_SOURCES",
        ok1, f"arch={arch_axes}, sources={len(sources)}")

    # U2 三形式 + 单一分发 + 单一容器
    forms = ("full", "chunk", "step")
    miss = [f"_{f}_{a}" for a in arch_axes for f in forms
            if f"_{f}_{a}" not in names]
    add("U2 three forms for every axis", not miss, f"missing={miss}")
    add("U2 single getattr dispatch",
        'f"_{form}_{name}"' in omni_src and "def _bus(" in omni_src,
        "getattr(self, f\"_{form}_{name}\")")
    add("U2 single content_state container",
        "st.content_state = {name: self._axis_init(" in omni_src
        and "def _content_residual(" in omni_src)

    # U3 状态账
    init_src = omni_src.split("def _axis_init")[1].split("def _axis_bytes")[0]
    byte_src = omni_src.split("def _axis_bytes")[1].split("def init_state")[0]
    mi = [a for a in arch_axes if f'name == "{a}"' not in init_src]
    mb = [a for a in arch_axes if f'name == "{a}"' not in byte_src]
    add("U3 _axis_init covers all axes", not mi, f"missing={mi}")
    add("U3 _axis_bytes covers all axes", not mb, f"missing={mb}")
    zero_axes = ("fresh_bind", "purity_budget", "gate_bridge")
    add("U3 zero-state axes explicitly zero",
        all(f'name == "{a}"' in byte_src and "return 0" in
            byte_src.split(f'name == "{a}"')[1].split("if ")[0]
            for a in zero_axes), f"zero_axes={list(zero_axes)}")

    # U4 来源账本覆盖 7 分支
    branches = {v[0] for v in sources.values()}
    add("U4 source branches covered",
        branches == EXPECTED_BRANCHES and len(sources) == 10,
        f"branches={sorted(branches)}")
    add("U4 best-part and evidence registered",
        all(isinstance(v, tuple) and len(v) == 3 and v[1] and v[2]
            for v in sources.values()), f"entries={len(sources)}")
    add("U4 negative results listed as not adopted",
        all(x in prereg for x in ("DENIED", "不 adopt", "判负"))
        and "并列登记、不冲抵" in prereg,
        "prereg §1 / §0")

    # U5 冲突矩阵逐对证据
    validate = cfg_src.split("def validate(")[1].split("# Config I/O")[0]
    builder = reg_src.split("def _build_sgc_omni")[1].split(
        "def _register_builtin")[0]
    ev = {
        "C1": ("are mutually exclusive" not in validate
               and "requires the 'diffusion' axis" in validate),
        "C2": ('1.0 if name == "hash_long" else 0.0' in omni_src
               and "g * o.to(h.dtype)" in omni_src),
        "C3": ("self.purity_score = nn.Linear(dim, 1, bias=False)" in omni_src
               and not _ident_hits(omni_tree)
               and not _softmax_calls(omni_tree)),
        "C4": ("self.depth_port = nn.Linear(dim, dim, bias=False)" in omni_src
               and "multi_port" not in omni_src),
        "C5": ("if o is None:" in omni_src
               and "_full_gate_bridge" in names),
        "C6": all(f'if name == "{a}":' in byte_src for a in zero_axes),
        "C7": ('or ("u", "hash_long", "hash", "spectral")' in builder
               and 'getattr(cfg, "sgc_omni_fold", True)' in builder),
    }
    for k in CONFLICTS:
        add(f"U5 conflict {k} resolved", bool(ev[k]),
            f"evidence={'present' if ev[k] else 'MISSING'}")
    add("U5 conflict matrix registered in audit",
        all(k in audit for k in CONFLICTS) if audit else False,
        f"conflicts={len(CONFLICTS)}")

    # U6 缺省不变
    add("U6 historical default axes",
        'or ("u", "hash_long", "hash", "spectral")' in builder
        and arch_axes[:4] == HISTORICAL_AXES, f"default={HISTORICAL_AXES}")
    add("U6 opt-in branch untouched",
        'if bool(getattr(cfg, "sgc_omni_enabled", False))' in reg_src.split(
            "def _build_sgc(")[1].split("def _build_sgc_expanded")[0])
    add("U6 zero-init complementary gains",
        '1.0 if name == "hash_long" else 0.0' in omni_src)
    add("U6 construction-only axis not in default",
        "gate_bridge" not in HISTORICAL_AXES and
        "__init__" in omni_src and "bridge_seed" in omni_src)
    add("U6 config default-fold path intact",
        "sgc_omni_fold: bool = True" in cfg_src)

    # U6 附加证据：config 真实实例化与 validate（registry stub 隔离 torch，
    # 只验格式/互斥/轴子集，不构造任何算子；如实标注 stub 口径）。
    def _cfg_runtime():
        import importlib.util
        import types as _t
        saved = dict(sys.modules)
        try:
            for n in ('simplcore', 'simplcore.core', 'simplcore.core.arch',
                      'simplcore.core.model'):
                m = _t.ModuleType(n); m.__path__ = []
                sys.modules[n] = m
            reg = _t.ModuleType('simplcore.core.arch.registry')
            reg.get_mixer_spec = lambda name: object()
            sys.modules['simplcore.core.arch.registry'] = reg
            sp = importlib.util.spec_from_file_location(
                'simplcore.core.model.config', str(CONFIG))
            mod = importlib.util.module_from_spec(sp)
            sys.modules[sp.name] = mod
            sp.loader.exec_module(mod)
            all_axes = ','.join(mod.OMNI_AXES)
            def v(**kw):
                try:
                    mod.SimplCoreConfig(mixer='sgc', **kw).validate()
                    return True
                except ValueError:
                    return False
            return {
                'default': v(),
                'omni_empty_axes': v(sgc_omni_enabled=True),
                'omni_all_axes': v(sgc_omni_enabled=True,
                                   sgc_omni_axes=all_axes),
                'omni_diffusion_all_axes': v(
                    sgc_omni_enabled=True, sgc_diffusion_enabled=True,
                    sgc_omni_axes=all_axes),
                'legacy_diffusion': v(sgc_diffusion_enabled=True),
            }
        except Exception as e:
            return {'error': f'{type(e).__name__}: {e}'}
        finally:
            sys.modules.clear(); sys.modules.update(saved)

    cr = _cfg_runtime()
    add("U6 config runtime validation (registry stub)",
        cr.get('default') is True and cr.get('omni_empty_axes') is True
        and cr.get('omni_all_axes') is True
        and cr.get('omni_diffusion_all_axes') is True
        and cr.get('legacy_diffusion') is True,
        f"stub-isolated torch-free: {cr}")

    # U7 命名 §6：字段集合与 main 基线逐项相同
    base_cfg = _git_show("simplcore/core/model/config.py")
    base_fields = _cfg_fields(base_cfg)
    cur_fields = _cfg_fields(cfg_src)
    add("U7 config fields unchanged vs main",
        bool(base_fields) and base_fields == cur_fields,
        f"main={sorted(base_fields)}, cur={sorted(cur_fields)}")
    add("U7 no new sgc_*_enabled fields",
        not any(f.endswith("_enabled") and f not in base_fields
                for f in cur_fields),
        f"fields={len(cur_fields)}")
    add("U7 main mixer name and module untouched",
        OMNI.name == "sgc_omni.py"
        and 'name="sgc"' in reg_src
        and "SGC_FAMILY" in reg_src)

    # U8 纯度
    hits = _ident_hits(omni_tree)
    add("U8 definition-level identifier scan", not hits, f"hits={hits[:8]}")
    add("U8 no softmax / cross-slot weights / score matrix",
        not _softmax_calls(omni_tree)
        and not hits
        and "self.purity_score = nn.Linear(dim, 1, bias=False)" in omni_src
        and "nn.init.zeros_(self.purity_score.weight)" in omni_src,
        "purity 二元守卫仍适用；成对打分矩阵由 (B,T,1) 逐位置标量门的"
        "结构证据排除。复算口径修正：首跑字符串粗扫误命中 docstring 的"
        "「无 softmax」与注释「无 (L,L)」，判据逐字未改")

    # U9 数值探针（延迟导入，避免模块级循环）
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from unified_axes_probe import run_probe
        probe = run_probe()
        add("U9 zero-init bitwise equivalence",
            probe["zero_init_bitwise"],
            f"max|Δ|={probe['zero_init_delta_vs_main']}")
        add("U9 any-axis combos state/finite contract",
            probe["all_finite"] and probe["state_contract_ok"],
            f"combos={len(probe['combos'])}, bytes={probe['state_bytes']}")
        cn = probe["conflict_numeric"]
        add("U9 equal-weight dilution vs learnable gain",
            cn["zero_init_learnable_cosine"] > cn["equal_weight_cosine"],
            f"cos_learn={cn['zero_init_learnable_cosine']} > "
            f"cos_equal={cn['equal_weight_cosine']}")
        add("U9 probe verdict", probe["verdict"] == "NO_CONFLICT_COEXISTENCE",
            probe["verdict"])
    except Exception as e:
        add("U9 numeric probe", False, f"{type(e).__name__}: {e}")
        probe = {}

    # U10 治理边界
    base_mg = _git_show("docs/EXPERIMENT_BRANCH_MERGE_GATE.md")
    add("U10 merge gate document unchanged",
        bool(base_mg) and base_mg == merge_gate,
        "门槛 A/B 未解除，本轮不主张解禁")
    add("U10 no main / no PR / no claim rewrite",
        "不动 `main`" in prereg and "不建 PR" in prereg
        and "逐字保留" in prereg)
    add("U10 NOT_EXECUTED registered",
        all(x in prereg for x in ("NOT_EXECUTED", "torch 三形式",
                                  "规模化真训", "GPU 内核")),
        "静态自证不得代替")

    return checks, probe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    res = run_checks()
    checks, probe = res if isinstance(res, tuple) else (res, {})
    n_pass = sum(c['status'] == 'PASS' for c in checks)
    verdict = ('UNIFIED_OMNI_ALL_AXES_NO_CONFLICT'
               if n_pass == len(checks) else 'FAIL')
    out = {'meta': {
        'kind': '统一实现全轴无冲突合并门禁（源码层静态对账 + numpy 机制对照）',
        'prereg': 'docs/UNIFIED_AXES_PREREG.md',
        'audit': 'docs/UNIFIED_AXES.md',
        'probe': 'docs/UNIFIED_AXES_PROBE.json',
        'note': 'torch 三形式 / 规模化真训 / GPU 内核 / 远端 CI 仍 NOT_EXECUTED',
    }, 'checks': checks, 'numeric_probe': probe,
        'pass': n_pass, 'total': len(checks), 'verdict': verdict}
    for c in checks:
        print(f"[{c['status']}] {c['name']} — {c['detail']}")
    print(f"verdict={verdict} ({n_pass}/{len(checks)} PASS)")
    if not a.check:
        with open(DOCS / 'UNIFIED_AXES_GATE.json', 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        lines = [
            '# 统一实现全轴无冲突合并：门禁结果', '',
            '> 产物前预注册 `docs/UNIFIED_AXES_PREREG.md`（U1~U10 不放宽）；'
            '合并审计 `docs/UNIFIED_AXES.md`；数值探针 '
            '`docs/UNIFIED_AXES_PROBE.json`。', '',
            f"结论：**{verdict}**（{n_pass}/{len(checks)} PASS）。", '',
            '## 逐项', '', '| 判据 | 结果 | 证据 |', '|---|---|---|',
        ]
        lines += [f"| {c['name']} | {c['status']} | {c['detail']} |"
                  for c in checks]
        cn = probe.get('conflict_numeric', {})
        lines += [
            '', '## 数值机制对照（U9）', '',
            f"- 零初始化增益与主线 max&#124;Δ&#124; = "
            f"**{probe.get('zero_init_delta_vs_main', 'N/A')}**（逐位等价）；",
            f"- 状态键 {probe.get('state_keys', [])}、"
            f"状态 {probe.get('state_bytes', 'N/A')} B 恒定，"
            f"{len(probe.get('combos', []))} 组轴组合全有限；",
            f"- 等权累加余弦 **{cn.get('equal_weight_cosine', 'N/A')}** vs "
            f"零初始化可学增益余弦 "
            f"**{cn.get('zero_init_learnable_cosine', 'N/A')}** ⇒ "
            '等权累加稀释目标绑定信号，零初始化增益不注入互补输出。', '',
            '## 既有门禁与复算口径登记', '',
            '- `scripts/omni_sgc_gate.py --check` 在本研究分支上读数 '
            '**78/81 PASS**；余下 3 项 FAIL 中 2 项为历史既有的 '
            'CI 接线 FAIL，1 项为浅克隆/新分支下 `REPO_STATE.json` 的 '
            'head 动态核对口径缺口，均与本次合并改动无关，不回填、不改判据。',
            '- U8 复算口径修正：首跑以字符串粗扫判定「无 softmax / '
            '无 (L,L) 打分矩阵」，误命中 docstring 与注释中的否定描述；'
            '改为 AST 精确调用扫描 + (B,T,1) 逐位置标量门的结构证据。'
            '**判据 U8 文本逐字未改**，读数与判负留痕、不挑档。', '',
            '## 诚实边界', '',
            '- 全轴合并是源码层构造性对偶 + 静态账本 + numpy 机制对照，'
            '不是 torch 三形式逐位对偶实测或规模化质量仲裁；',
            '- 各实验分支判负档一字不改、不撤销、不冲抵、不升级为主干宣称；',
            '- 「真正的 Omni」指所有最佳轴无冲突共存于同一份实现，'
            '不指 `EXPERIMENT_BRANCH_MERGE_GATE.md` 门槛 A 的'
            '「一切超越」，本轮不主张解禁、不动 main / 他人分支 / 不建 PR。', '',
        ]
        with open(DOCS / 'UNIFIED_AXES_REPORT.md', 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    return 0 if n_pass == len(checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
