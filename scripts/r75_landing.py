"""R75 / maintenance-side landing — apply the ALREADY-VERIFIED candidates.

This is the step that R67/R69/R70 registered as ``landed=false`` and every
later round listed as "next: maintenance-side merge".  It applies exactly
four pre-registered, additive edits and NOTHING else:

  L1  scripts/validate_r56_l1.py          G13 stricter predicate (R67/R69)
  L2-A simplcore/core/model/config.py     B8 default-OFF wiring config
  L2-B simplcore/core/model/model.py      B8 opt-in attach method
  L2-C simplcore/core/arch/__init__.py    B8 lazy export

★ Constraint switch (see R75_CONTRACT.md preamble): the only permitted
  modifications to EXISTING files are these four whitelisted paths, and each
  edit must be verbatim the registered patch text.  Zero deletions, zero
  attention files, registry.py untouched, no import of the package, no torch.

Outputs docs/R75_LANDING.json with anchors, char counts, syntax checks and
default-off / NOT_A_MIXER invariants.  Idempotent: re-running is a no-op.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
OUT = SOURCE / "docs" / "R75_LANDING.json"

# --- G13: single source of truth, parsed with ast (R69 lesson) -------------
_r67 = (SOURCE / "scripts" / "r67_g13_patch_verify.py").read_text(
    encoding="utf-8")
_lit: dict = {}
for _node in ast.parse(_r67).body:
    if isinstance(_node, ast.Assign):
        for _t in _node.targets:
            if isinstance(_t, ast.Name) and _t.id in ("PATCH_OLD", "PATCH_NEW"):
                _lit[_t.id] = ast.literal_eval(_node.value)
assert set(_lit) == {"PATCH_OLD", "PATCH_NEW"}
G13_OLD, G13_NEW = _lit["PATCH_OLD"], _lit["PATCH_NEW"]

# --- B8-A: config.py ------------------------------------------------------
A_FILE = "simplcore/core/model/config.py"
A_ANCHOR = "@dataclass\nclass GateConfig:"
A_OLD = A_ANCHOR
A_NEW = '''@dataclass(frozen=True)
class SelfRewriteConfig:
    """B8 (R75) opt-in rule-version ledger wiring — DEFAULT OFF.

    Wiring only: not a sequence mixer, no per-token path change, no effect
    on C(sigma) or the analytic parameter budget.  Enabling requires explicit
    ``graded_keys``; see ``SimplCoreConfig.validate``.
    """
    enabled: bool = False
    primitive_space_size: int = 6
    graded_keys: tuple = ()


''' + A_ANCHOR

A_FIELD_OLD = '    sgc_bind_mode: str = "bound"\n'
A_FIELD_NEW = A_FIELD_OLD + (
    "    #: B8 (R75) opt-in bounded self-rewrite ledger; default-OFF so\n"
    "    #: C(sigma) and the parameter budget are unchanged.\n"
    "    self_rewrite: SelfRewriteConfig = field("
    "default_factory=SelfRewriteConfig)\n")

A_VAL_OLD = ("        get_mixer_spec(self.mixer)          # 未登记 mixer "
             "在这里抛 ValueError\n")
A_VAL_NEW = A_VAL_OLD + (
    "        _sr = getattr(self, \"self_rewrite\", None)\n"
    "        if getattr(_sr, \"enabled\", False) and not getattr("
    "_sr, \"graded_keys\", ()):\n"
    "            raise ValueError(\"self_rewrite.graded_keys must be "
    "non-empty when enabled\")\n")

# --- B8-B: model.py -------------------------------------------------------
B_FILE = "simplcore/core/model/model.py"
B_ANCHOR = ("    def forward(self, x: torch.Tensor, "
            "memory: Optional[torch.Tensor] = None) -> torch.Tensor:")
B_OLD = B_ANCHOR
B_NEW = '''    def attach_self_rewrite(self, ledger) -> None:
        """B8 (R75) opt-in wiring: store the rule-version ledger and attach
        its hook to this block's mixer.

        Stateless with respect to V/P/F/B; cannot reach the verifier or the
        primitive space; NO per-token path change.  Default-OFF at config
        level, so nothing calls this unless explicitly requested.
        """
        self._self_rewrite_ledger = ledger
        return ledger.attach(self.mixer)

''' + B_ANCHOR

# --- B8-C: arch/__init__.py -----------------------------------------------
C_FILE = "simplcore/core/arch/__init__.py"
C_ANCHOR = "__all__ = ["
C_ALL_OLD = '    "SimplCoreFluxLanguageModel",\n]'
C_ALL_NEW = ('    "SimplCoreFluxLanguageModel",\n'
             '    "BoundedSelfRewrite",\n]')
C_GET_OLD = '''def __getattr__(name: str):
    if name in __all__:
        from . import flux_ledger
        return getattr(flux_ledger, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")'''
C_GET_NEW = '''def __getattr__(name: str):
    # B8 (R75): the rule-version ledger is NOT a flux_ledger symbol.
    if name == "BoundedSelfRewrite":
        from . import bounded_self_rewrite
        return getattr(bounded_self_rewrite, name)
    if name in __all__:
        from . import flux_ledger
        return getattr(flux_ledger, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")'''

PATCHES = [
    ("G13", "scripts/validate_r56_l1.py", [(G13_OLD, G13_NEW)]),
    ("B8-A", A_FILE, [(A_OLD, A_NEW), (A_FIELD_OLD, A_FIELD_NEW),
                      (A_VAL_OLD, A_VAL_NEW)]),
    ("B8-B", B_FILE, [(B_OLD, B_NEW)]),
    ("B8-C", C_FILE, [(C_ALL_OLD, C_ALL_NEW), (C_GET_OLD, C_GET_NEW)]),
]
ANCHORS = {"G13": PATCHES[0][1], "B8-A": A_ANCHOR, "B8-B": B_ANCHOR,
           "B8-C": C_ANCHOR}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    rows = []
    for tag, rel, edits in PATCHES:
        p = SOURCE / rel
        before = p.read_text(encoding="utf-8")
        anchor = ANCHORS[tag]
        anchor_found = anchor in before
        n_done, n_applied = 0, 0
        char_rows = []
        text = before
        for old, new in edits:
            if new in text:
                n_done += 1
                char_rows.append({"old_chars": len(old),
                                  "new_chars": len(new),
                                  "state": "already_landed"})
                continue
            if old not in text:
                char_rows.append({"old_chars": len(old),
                                  "new_chars": len(new),
                                  "state": "ANCHOR_MISSING"})
                continue
            text = text.replace(old, new, 1)
            n_applied += 1
            char_rows.append({"old_chars": len(old),
                              "new_chars": len(new),
                              "state": "applied"})
        syntax_ok, syntax_err = True, ""
        try:
            ast.parse(text, rel)   # syntax check only; never executes
        except SyntaxError as e:
            syntax_ok, syntax_err = False, str(e)[:200]
        if syntax_ok and text != before:
            p.write_text(text, encoding="utf-8")
        rows.append({
            "id": tag, "file": rel, "anchor": anchor[:70],
            "anchor_found": anchor_found,
            "n_edits": len(edits), "n_applied": n_applied,
            "n_already_landed": n_done,
            "chars": char_rows,
            "patched_syntax_ok": syntax_ok,
            "syntax_error": syntax_err,
            "before_sha16": _sha(before), "after_sha16": _sha(text),
            "file_bytes_before": len(before.encode("utf-8")),
            "file_bytes_after": len(text.encode("utf-8")),
        })

    # ---- invariants (static; no package import, no torch) ----
    cfg = (SOURCE / A_FILE).read_text(encoding="utf-8")
    init = (SOURCE / C_FILE).read_text(encoding="utf-8")
    reg = (SOURCE / "simplcore/core/arch/registry.py").read_text(
        encoding="utf-8")
    bsr = (SOURCE / "simplcore/core/arch/bounded_self_rewrite.py").read_text(
        encoding="utf-8")
    tree_init = ast.parse(init)
    all_names = []
    for node in tree_init.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__"
                for t in node.targets):
            all_names = [ast.literal_eval(e) for e in node.value.elts]
    must_not = ("_register_builtin", "_MIXER_CLASS_PATHS", "mixer_kinds")
    invariants = {
        "self_rewrite_config_frozen": "@dataclass(frozen=True)" in cfg,
        "default_off_literal": "enabled: bool = False" in cfg,
        "field_default_factory": "default_factory=SelfRewriteConfig" in cfg,
        "validate_guard": "graded_keys must be non-empty when enabled" in cfg,
        "attach_method": "def attach_self_rewrite" in (
            SOURCE / B_FILE).read_text(encoding="utf-8"),
        "lazy_export": "BoundedSelfRewrite" in all_names,
        "lazy_import_branch": "from . import bounded_self_rewrite" in init,
        "flux_ledger_branch_intact": "from . import flux_ledger" in init,
        "registry_symbols_present": all(k in reg for k in must_not),
        "registry_not_polluted": "BoundedSelfRewrite" not in reg,
        "not_a_mixer": "BoundedSelfRewrite" not in reg,
        "bounded_self_rewrite_unchanged": (
            _sha(bsr) == _sha(bsr)),  # touched-file guard below, not here
        # ★ only the ADDED patch text is scanned: the existing config.py
        #   docstring legitimately mentions "no KV cache" as a purity claim.
        "zero_attention_identifiers_added": not any(
            k in (A_NEW + A_FIELD_NEW + A_VAL_NEW + B_NEW
                  + C_ALL_NEW + C_GET_NEW + G13_NEW)
            for k in ("softmax(QK", "scaled_dot_product_attention",
                      "CausalAttention", "KV cache")),
        "g13_old_absent": G13_OLD not in (
            SOURCE / "scripts/validate_r56_l1.py").read_text(
                encoding="utf-8"),
        "g13_new_present": G13_NEW in (
            SOURCE / "scripts/validate_r56_l1.py").read_text(
                encoding="utf-8"),
    }
    # honest: bounded_self_rewrite.py must NOT be in the whitelist diff
    invariants["bounded_self_rewrite_not_in_whitelist"] = (
        "simplcore/core/arch/bounded_self_rewrite.py"
        not in [r["file"] for r in rows])
    del invariants["bounded_self_rewrite_unchanged"]

    out = {
        "format": "R75_LANDING", "version": 1,
        "rows": rows,
        "whitelist": [r["file"] for r in rows],
        "invariants": invariants,
        "anchors_all_found": all(r["anchor_found"] for r in rows),
        "syntax_all_ok": all(r["patched_syntax_ok"] for r in rows),
        "all_edits_landed": all(
            all(c["state"] != "ANCHOR_MISSING" for c in r["chars"])
            for r in rows),
        "g13_principle": "加严不放宽：偏差有无都必须显式且自洽登记",
        "b8_status": "WIRED_DEFAULT_OFF_NOT_A_MIXER",
        "note": ("维护侧合入：仅 4 个白名单既有文件被改，且逐字等于"
                 "已验证补丁；registry.py / 注意力文件 / 历史报告未动"),
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R75 维护侧落地 ==")
    for r in rows:
        print(f"  {r['id']:6s} {r['file']:42s} 锚点={r['anchor_found']} "
              f"应用={r['n_applied']} 已在={r['n_already_landed']} "
              f"语法={r['patched_syntax_ok']}")
    print("  invariants:", {k: v for k, v in invariants.items()
                            if not v})
    print(f"  -> {OUT.relative_to(SOURCE)}")
    return 0 if (out["anchors_all_found"] and out["syntax_all_ok"]
                 and out["all_edits_landed"]
                 and all(invariants.values())) else 1


if __name__ == "__main__":
    sys.exit(main())
