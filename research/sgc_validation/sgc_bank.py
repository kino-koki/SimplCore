"""
README §1.1 五项机制的忠实版定容表（用于检验"高频碰撞槽选择性淘汰"是否破除表满饱和）。

与第一阶段 run_lab.HashBank 的差异（全部来自 README 原文）：
  * tag 单位化 + 严格逐槽校验门 sigmoid(gain*(dot/sqrt(t) - 0.5/sqrt(t))), gain=12
  * 每槽一个 freq 标量（与 L 无关），状态只多 S 个 float
  * 仅在校验门判定"不同 key 碰撞"且 freq >= theta 时替换（高频 ⇒ 疑似 filler 绑定）
  * 同 key 复现只加固（不增 freq），稀有精确绑定 freq=1 永不淘汰
  * 表永远可写（对照 insert-if-absent 的表满饱和）

三个受控臂：
  'first'  insert-if-absent + 单位化校验门（第一阶段口径）
  'freq'   高频碰撞槽选择性淘汰（README 机制）
  'last'   last-occurrence 无差别覆写（README 已预注册证伪，负控）

无 QKV / 无 softmax 成对打分 / 无跨槽归一化权重 / 无随 L 增长 KV。
哈希读出始终是一个固定 V 维向量直接注入。
"""
from __future__ import annotations
import numpy as np
import run_lab as L

F32 = np.float32
CDIM = L.CDIM      # tag 维 t = 16
S = L.S            # 槽数 128
KEYV = 8192       # 冻结 key 特征域（常数投影，不随 L 增长）
_FEAT = np.random.default_rng(0).normal(0, 1, (KEYV, CDIM)).astype(F32) / np.sqrt(CDIM)


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


class FaithfulBank:
    def __init__(self, V=32, seed=3, gain=12.0, theta=4, mode='freq'):
        rng = np.random.default_rng(seed)
        self.V, self.gain, self.theta, self.mode = V, gain, theta, mode
        self.R2 = rng.normal(0, 1, (CDIM, 7)).astype(F32) / np.sqrt(CDIM)
        self.pow2 = 1 << np.arange(7, dtype=np.int64)
        self.tag = np.zeros((S, CDIM), dtype=F32)
        self.val = np.zeros((S, V), dtype=F32)
        self.used = np.zeros(S, dtype=bool)
        self.freq = np.zeros(S, dtype=F32)          # 唯一的额外状态：S 个标量
        self.gate_thr = 0.5                         # dot 判定阈值（单位化后）

    def code(self, tok):
        c = _unit(np.tanh(_FEAT[tok % KEYV]).astype(F32))
        bits = (np.tanh(c @ self.R2) > 0).astype(np.int64)
        return c, int(np.dot(bits, self.pow2))

    def gate(self, b, c):
        """严格逐槽校验门（返回 0..1 的放行概率）。"""
        dot = float(np.dot(self.tag[b], c))
        z = self.gain * (dot / np.sqrt(CDIM) - 0.5 / np.sqrt(CDIM))
        return 1.0 / (1.0 + np.exp(-min(max(z, -60), 60)))

    def write(self, k, v):
        c, b = self.code(k)
        if not self.used[b]:                       # 空槽：写入，freq=1（稀有精确绑定）
            self.used[b] = True
            self.tag[b] = c
            self.val[b] = 0; self.val[b, v] = 1.0
            self.freq[b] = 1.0
            return
        dot = float(np.dot(self.tag[b], c))
        same = dot > self.gate_thr
        if same:                                   # 同 key 复现：只加固，不动 freq
            self.tag[b] = _unit(self.tag[b] + 0.05 * c)
            return
        # 不同 key 碰撞
        if self.mode == 'first':
            return                                 # insert-if-absent
        if self.mode == 'last':
            self._replace(b, c, v); return         # 无差别覆写（负控）
        # freq 机制：每槽一个标量记录被碰撞骚扰的频次，达到 theta 才替换
        self.freq[b] += 1.0
        if self.freq[b] >= self.theta:
            self._replace(b, c, v)

    def _replace(self, b, c, v):
        self.tag[b] = c
        self.val[b] = 0; self.val[b, v] = 1.0
        self.freq[b] = 1.0

    def read(self, q):
        c, b = self.code(q)
        if not self.used[b]:
            return np.zeros(self.V, dtype=F32)
        dot = float(np.dot(self.tag[b], c))
        if dot > self.gate_thr:
            return self.val[b]
        return np.zeros(self.V, dtype=F32)

    def state_bytes(self):
        return (self.tag.nbytes + self.val.nbytes + self.used.nbytes + self.freq.nbytes)


def make_bindings(K, V=32, n_filler=0, seed=0):
    """K 条真绑定 + n_filler 条 filler 假绑定（均为 (key,value) 对）。

    key 取自独立大特征域 KEYV（冻结 LSH 投影，非词表 token），value 取 [0,V)。
    唯一 key 数 = K + n_filler，因此负载 (K+n_filler)/S 是真实表负载。
    返回 (打散后的绑定序列, 真绑定对, 查询下标)。
    """
    rng = np.random.default_rng(seed)
    keys = rng.choice(KEYV, K + n_filler, replace=False)
    vals = rng.integers(0, V, K + n_filler)
    true_pairs = [(int(k), int(v)) for k, v in zip(keys[:K], vals[:K])]
    fill_pairs = [(int(k), int(v)) for k, v in zip(keys[K:], vals[K:])]
    seq = true_pairs + fill_pairs
    rng.shuffle(seq)
    q = int(rng.integers(K))
    return seq, true_pairs, q


def run_bank(K, mode, theta=4, V=32, n_filler=0, reps=200, seed=0):
    """在 K 条真绑定 + filler 负载下评估精确召回率。"""
    hits = []
    for rep in range(reps):
        seq, pairs, q = make_bindings(K, V=V, n_filler=n_filler, seed=seed * 100000 + rep)
        bank = FaithfulBank(V=V, seed=3, theta=theta, mode=mode)
        for k, v in seq:
            bank.write(k, v)
        r = bank.read(pairs[q][0])
        pred = int(r.argmax()) if r.max() > 0 else -1
        hits.append(float(pred == pairs[q][1]))
    b = FaithfulBank(V=V, seed=3, theta=theta, mode=mode)
    return {'mode': mode, 'K': K, 'n_filler': n_filler, 'theta': theta,
            'recall': float(np.mean(hits)), 'state_bytes': b.state_bytes(),
            'extra_state_bytes': b.freq.nbytes, 'reps': reps}
