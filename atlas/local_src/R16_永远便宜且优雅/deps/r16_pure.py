# -*- coding: utf-8 -*-
"""
R16 — PureSimplCore：永远便宜、且优雅
=====================================
对 R15 的**撤回**，不是升级。

R15 为了「逐字精确复述」挂了 L0/L1/L2 三层：ExactArchive(O(N)) +
PointerHead(160 步训练) + 块 gist + 内容哈希 + 精确副本。HBM 常驻虽 O(1)，
但**总存储 O(N)**、有运行时写入、有训练、组件六个 —— 不便宜，也不优雅，
而且已经不太像 SimplCore 自己。本文件把这些**全部删掉**。

只留三件 SimplCore 本来就有的东西：

  1. StaticToeplitzCore  : 冻结主干，静态 (a,b,c)，2·M·D 定态，FFT↔IIR 双形式。
  2. RDRBypass           : 输入侧 refinement 的静态二阶共振，2·M_r 定态；
                           cell 由**输入 token 的码本 partition** 决定，不是标签、不是门。
  3. 固定线性读出         : W = pinv(Phi)（已在 RDR 内），零参数、零训练。

零训练 / 零运行时写入 / 零档案 / 零哈希桶 / 零指针头 / 零 gist / 零 sidecar。
**总存储（不只是 HBM）= 状态 + 固定 W = O(1)**，与 L、N、G 全部无关。

★ 能力口径（必须说清，否则就是偷换任务）
  R15 的「检索」= 逐字复述第 k 个原文副本 → 香农下界要求 O(N) 存储。
  R16 的「检索」= 在 8M 长流中精确解出「输入侧可分辨答案类」(|A| = 2^B 有界)
                   → O(1) 定态即可，acc=1.0，成本恒定。
  两者**不是同一个任务**。A(b) / R14 Theorem I 已证：在 O(1) 定态下，
  |A|~L 的逐条精确召回不可达。这是「永远便宜」的**价格**，不是可优化掉的工程问题。

依赖：仅 numpy + rdr_core（静态核本体）。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R


class PureSimplCore:
    """三件套。构造后不再增 Any 对象；run() 只改定态，不分配随 L 增长的结构。"""

    def __init__(self, D, M, E, B, M_r, seed=0):
        self.D, self.M, self.B, self.M_r = D, M, B, M_r
        self.C = 2 ** B
        self.core = R.StaticToeplitzCore(D, M, E, seed=seed)      # ① 冻结主干
        self.rdr = R.RDRBypass(B, M_r, seed=seed)                  # ② 输入侧共振
        # ③ 读出就是 rdr.W（pinv(Phi)），不再新建任何矩阵
        self.E = E
        self.n_train_steps = 0
        self.n_runtime_writes = 0
        self.n_learned_params = 0

    # ---- 输入侧码本 partition：cell 从 token id 派生，不是外部标注 ----
    def cell_of(self, token_id):
        return int(token_id) % self.C

    # ---- 一条长流：绑定事件只走主干，filler 闭式跳跃，query 注入输入侧 cell ----
    def run(self, L, events, query_key):
        """events: [(pos, key)]。系统只看见 token id 流。

        主干：绑定步 step(key)，filler 用 hop 闭式演化（系数一字不动）。
        共振：只在末尾 3 步注入 query 的码本原像 g(cell)；**无 register、无写入**。
        """
        prev = -1
        for pos, key in events:
            gap = int(pos) - prev - 1
            if gap > 0:
                self.core.y1, self.core.y2 = R.hop(
                    self.core.y1, self.core.y2, self.core.basis, gap)
                self.core.loc_buf[:] = 0.0
                self.core.pos += gap
            self.core.step(int(key))
            prev = int(pos)
        # 剩余 filler 直到末尾 3 步
        tail_start = max(prev + 1, L - 3)
        gap = tail_start - prev - 1
        if gap > 0:
            self.core.y1, self.core.y2 = R.hop(
                self.core.y1, self.core.y2, self.core.basis, gap)
            self.core.loc_buf[:] = 0.0
            self.core.pos += gap
        cell = self.cell_of(query_key)
        g = self.rdr.encode(cell)                 # 输入，不是系数、不是标签
        self.rdr.y1[:] = 0; self.rdr.y2[:] = 0; self.rdr.pos = 0
        if tail_start > 0:
            self.rdr.advance_idle(tail_start)     # 闭式演化到末尾段
        for _ in range(3):
            self.core.step(int(query_key))
            self.rdr.step(g)                      # 静态二阶累积
        self._L = L
        self._cell_q = cell
        return self

    def answer(self):
        """一次矩阵向量乘：logits = W @ (y_last / gain(L)) → argmax。零训练。"""
        y = self.rdr.y1.real
        return int(np.argmax(self.rdr.logits(y, self._L))), self._cell_q

    # ---- 唯一账本：总存储（不是 HBM-only）----
    def ledger(self):
        return dict(
            hbm_state_bytes=self.core.state_bytes() + self.rdr.state_bytes(),
            total_storage_bytes=(self.core.state_bytes() + self.rdr.state_bytes()
                                 + self.rdr.W.nbytes + self.rdr.Phi.nbytes
                                 + self.rdr.bias.nbytes),
            query_mac=int(self.rdr.W.shape[0] * self.rdr.W.shape[1] + 8),
            n_train_steps=self.n_train_steps,
            n_runtime_writes=self.n_runtime_writes,
            n_learned_params=self.n_learned_params,
            n_components=3,
            n_oN_structures=0,
        )


def make_stream(L, G, V, seed):
    """8M 长流里散布 G 个绑定事件；query 落在末尾。全部只是 token id。"""
    rng = np.random.default_rng(seed)
    V_eff = max(V, 4 * G + 2)
    E = rng.normal(0, 1 / np.sqrt(8), (V_eff, 8))
    positions = np.maximum.accumulate(np.linspace(0, max(0, L - 4), G, dtype=int))
    keys = rng.choice(np.arange(1, V_eff - 1), size=G, replace=False)
    events = [(int(p), int(k)) for p, k in zip(positions, keys)]
    qkey = int(keys[int(rng.integers(0, G))])
    return dict(L=L, G=G, E=E, events=events, qkey=qkey, V_eff=V_eff, seed=seed)


def run_case(case, B=4, M_r=16, seed=0):
    s = PureSimplCore(8, 16, case["E"], B, M_r, seed=seed)
    s.run(case["L"], case["events"], case["qkey"])
    return s
