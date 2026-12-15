# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SMM 自进化治理环与命名规范的验收测试。

用文件直载方式导入 ``memory/self_evolution.py``，使本文件在没有
torch 的最小环境里也能独立运行；pytest 收集时同样可用。
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # 仓库根
EVO = ROOT / "simplcore" / "core" / "memory" / "self_evolution.py"
SMM = ROOT / "simplcore" / "core" / "memory" / "smm.py"
POLICY = ROOT / "NAMING_POLICY.md"


def _load():
    spec = importlib.util.spec_from_file_location("smm_self_evolution", EVO)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # dataclass 需要模块已注册
    spec.loader.exec_module(mod)
    return mod


m = _load()


class TestEvolutionLoop(unittest.TestCase):
    def test_invariants_and_frozen_layer(self):
        self.assertEqual(len(m.INVARIANTS), 17)
        self.assertEqual(len(set(m.INVARIANTS)), 17)
        with self.assertRaises(ValueError):
            m.EvolutionConfig(frozen_layer_writable=True)
        with self.assertRaises(ValueError):
            m.EvolutionConfig(max_generations=0)

    def test_loop_chain_and_improvement(self):
        loop = m.SelfEvolutionLoop(m.EvolutionConfig(
            max_generations=12, seed=20261215))
        rep = loop.run()
        self.assertGreaterEqual(rep["generations"], 1)
        self.assertEqual(rep["invariant_count"], 17)
        self.assertEqual(rep["ledger"]["chain"]["status"], "PASS")
        self.assertEqual(rep["ledger"]["chain"]["broken_at"], [])
        self.assertGreater(rep["ledger"]["chain"]["length"], 0)
        self.assertGreater(rep["hidden_delta"], 0.0)
        self.assertGreaterEqual(rep["ledger"]["accepted"], 1)
        self.assertGreaterEqual(rep["ledger"]["rejected"], 1)
        self.assertTrue(loop.best.signature())

    def test_determinism(self):
        a = m.SelfEvolutionLoop(m.EvolutionConfig(seed=7)).run()
        b = m.SelfEvolutionLoop(m.EvolutionConfig(seed=7)).run()
        self.assertEqual(a["best_signature"], b["best_signature"])
        self.assertEqual(a["ledger"]["head"], b["ledger"]["head"])

    def test_claim_guard(self):
        self.assertEqual(m.claim_guard(["受控闭环，未达成"])["status"], "PASS")
        bad = m.claim_guard(["已达成真正的RSI", "无界全自主"])
        self.assertEqual(bad["status"], "FAIL")
        self.assertEqual(len(bad["violations"]), 2)

    def test_attainment_honest_boundary(self):
        a = m.attainment()
        self.assertEqual(a["verdict"], "还没")
        self.assertEqual(a["closed"], 0)
        self.assertEqual(a["total"], 5)
        self.assertTrue(all(b["status"] == "open" for b in a["blockers"]))
        self.assertIn("递归增益", "".join(a["not_achieved"]))

    def test_snapshot_restore_does_not_backfill_chain(self):
        loop = m.SelfEvolutionLoop(m.EvolutionConfig(max_generations=4))
        loop.run()
        before = len(loop.ledger.records)
        head = loop.ledger.records[-1].digest
        snap = {"best": loop.best_snapshot(),
                "best_hidden": loop.best_hidden}
        self.assertTrue(loop.restore_best(snap))
        self.assertEqual(len(loop.ledger.records), before)
        self.assertEqual(loop.ledger.records[-1].digest, head)
        self.assertFalse(loop.restore_best({"best": {"temperature": 99.0},
                                            "best_hidden": 0.0}))
        self.assertFalse(loop.restore_best({"best": snap["best"],
                                            "best_hidden": -1.0}))
        self.assertFalse(loop.restore_best({}))


class TestSMMIntegration(unittest.TestCase):
    """静态验收：融入点存在、默认关闭、既有 API 未被改名。"""

    def _tree(self, path):
        return ast.parse(path.read_text(encoding="utf-8"))

    def test_smm_config_default_off(self):
        tree = self._tree(SMM)
        cfg = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef) and n.name == "SMMConfig")
        assigns = {n.target.id: n.value for n in cfg.body
                   if isinstance(n, ast.AnnAssign)
                   and isinstance(n.target, ast.Name)}
        self.assertIn("evolution", assigns)
        self.assertIsNone(assigns["evolution"].value)
        # 既有字段一个不少
        for k in ("bank_capacity", "top_k", "retrieval_temperature",
                  "min_recall_score", "dream", "consolidate_every",
                  "auto_sleep", "key_dim", "key_ngram",
                  "consolidate_lr", "think_max_iters"):
            self.assertIn(k, assigns)

    def test_smm_exposes_evolution_hooks(self):
        tree = self._tree(SMM)
        cls = next(n for n in tree.body
                   if isinstance(n, ast.ClassDef)
                   and n.name == "SimplModelMemory")
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        for name in ("experience", "recall", "answer", "sleep", "sleep_all",
                     "state_dict", "load_state_dict", "stats",
                     "attention_like_modules", "evolve", "evolution_stats"):
            self.assertIn(name, methods)

    def test_files_compile(self):
        for p in (EVO, SMM, ROOT / "simplcore" / "core" / "__init__.py"):
            self.assertIsNotNone(compile(p.read_text(encoding="utf-8"),
                                         str(p), "exec"))


class TestNamingPolicy(unittest.TestCase):
    """命名规范的可执行守卫（约束新增产物，不重写历史资产）。"""

    def test_policy_exists_and_states_rules(self):
        self.assertTrue(POLICY.exists())
        t = POLICY.read_text(encoding="utf-8")
        for key in ("字母+数字", "只推", "最好的", "本地", "语义"):
            self.assertIn(key, t)

    def test_no_iteration_scheme_in_new_artifacts(self):
        # 上游仓库根与核心目录不得出现「迭代编号式」新增产物
        import re
        pat = re.compile(r"(?:demo|loop|test)_l\d+\.py$|RSI_L\d+_ROUND\.md$")
        bad = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
               if p.is_file() and pat.search(p.name)
               and ".git" not in p.parts]
        self.assertEqual(bad, [])

    def test_single_canonical_implementation(self):
        # 只允许一个自进化实现，且落在 SMM 既有目录内
        hits = [p for p in ROOT.rglob("self_evolution*.py")
                if ".git" not in p.parts]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].resolve(), EVO.resolve())


if __name__ == "__main__":
    unittest.main()
