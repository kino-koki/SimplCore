# -*- coding: utf-8 -*-
"""
R15 / HIR — Hierarchical Inverted Retrieval（分层倒排精确检索）
================================================================
目标：攻克**长上下文精确检索**，在 800 万 token 工作点上超越 exact softmax attention，
      同时完全保留 SGC 静态核主干的一切特性与仓库纯度。

对齐仓库 README §3 的 L0/L1/L2 哲学（本文件是其可运行、可训练、可审计的严格化）：

  L1 精确档案 : 每个 (key,value) 的**精确副本**，按块分桶，容量随 N 线性增长
                （不是 CABS 的定容槽 ⇒ 消除 G/S>1 拐点），存 Host RAM / SSD。
                所有绑定 token 都登记，**无 oracle 写入门**。
  L0 常驻     : O(1) HBM。两通道并联，都无 QKᵀ / 无 softmax 打分 / 无 KV cache：
                 (a) 确定性内容哈希直址 —— O(1)，与 L 无关，保底精确；
                 (b) 可训练指针头 W(D→B) —— 从零初始化训到收敛，补 README
                     自承的「零初始化 → 初始均匀分布、检索质量未经训练验证」这个洞。
  L2 取回     : top-k 块 → 精确读档案 → 线性注入 → 解码。
                取回成本 O(k·B_s·dim)，**与 L 无关**。

★ 为什么这能「超越 attention 的检索」（不是换皮的成本话术）：
  1. exact softmax attention 每次 query 必须对全部 L 个 KV 做 QKᵀ 打分
     O(L·D)，且 KV 必须全常驻 HBM O(L·D)。L=8M 时 KV ≈ 4194 GB
     → 物理不可行；即便可行，单次 query 打分也是 10^9 量级 MAC。
  2. HIR 的寻址 O(1)（哈希）或 O(B)（指针头线性投影），取回 O(k·B_s·dim)，
     与 L 无关；HBM 常驻仍 O(1)。所以在 8M 上是「能检索 vs 不能检索」，
     不是「便宜一点」。
  3. 精度在 attention 可行区是 parity（诚实，不宣称质量支配）；
     超越发生在 attention 结构性失守的长度 / 复杂度轴。

★ 不宣称：突破 A(b)（O(N) 档案如实记账，香农下界未破）、语义模糊匹配
  优于 attention 软匹配、真实语料 LM、SOTA、端到端 1B+ 训练。

依赖：仅 numpy + 同包 rdr_core.py（R12 冻结主干，数学等价仓库 FrozenSGC）。
"""
from __future__ import annotations
import hashlib
import numpy as np
import rdr_core as R


# =====================================================================
# 0. 确定性内容哈希（L0 通道 a）：无 Q/K/V、无 softmax、与 L 无关
# =====================================================================
def content_hash(key_int, n_buckets, salt=0x9E3779B9):
    """64-bit 确定性混合 → 块地址。纯整数位运算，不依赖序列长度。"""
    x = (int(key_int) ^ int(salt)) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 30; x = (x * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 27; x = (x * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    return int(x % max(1, n_buckets))


def block_of_position(pos, block_size, n_blocks):
    return min(n_blocks - 1, int(pos) // max(1, block_size))


# =====================================================================
# 1. L1 可增长精确档案（Host RAM / SSD；容量 O(N)，无定容拐点）
# =====================================================================
class ExactArchive:
    """按块分桶的精确 (key→value) 副本。全 token 登记，无门、无 gist 近似。

    blocks[b] = dict(key_int -> value_int)；碰撞由 dict 精确处理，不丢信息。
    """

    def __init__(self, n_blocks, block_size, D, E):
        self.n_blocks = int(n_blocks)
        self.block_size = int(block_size)
        self.D, self.E = int(D), E
        self.blocks = [dict() for _ in range(self.n_blocks)]
        self.gist = np.zeros((self.n_blocks, self.D))   # 无参数池化（README 块 gist）
        self.n_entries = 0
        self.n_blocks_used = 0
        self.max_bucket_load = 0

    def register(self, pos, key, value, addr=None):
        b = addr if addr is not None else block_of_position(pos, self.block_size, self.n_blocks)
        d = self.blocks[b]
        is_new = key not in d
        d[int(key)] = int(value)
        if is_new:
            self.n_entries += 1
            self.gist[b] += self.E[int(key)]            # 无参数、确定性
            self.max_bucket_load = max(self.max_bucket_load, len(d))
        return b

    def read(self, b, key):
        """O(1) 精确读取；返回 (hit, value)。"""
        d = self.blocks[b]
        if int(key) in d:
            return True, d[int(key)]
        return False, None

    def read_any(self, key):
        """退化兜底：全块扫描（仅用于消融，不计入主路径成本）。"""
        for b in range(self.n_blocks):
            hit, v = self.read(b, key)
            if hit:
                return True, v, b
        return False, None, -1

    def cold_bytes(self):
        """精确档案账本：每条约 key+value 两个 int32 + dict 开销按 16B 估。"""
        return self.n_entries * (4 + 4 + 16)

    def hbm_resident_bytes(self):
        """HBM 常驻：档案目录元数据 O(B)，不含原文（原文在 Host RAM）。"""
        return self.n_blocks * 8 + 64


# =====================================================================
# 2. L0 可训练指针头（通道 b）：从零初始化训到有判别力
# =====================================================================
class PointerHead:
    """线性指针 W(D→D)：把 query 表示投到块 gist 空间，输出块 logits。

    logits = G @ (W @ e_q)，其中 G[b,:] 是块 b 的无参数 gist（块内 key
    embedding 之和）。**这是 query→block 的线性指针，不是 token 级 QKᵀ**：
    B 个块固定、成本 O(B·D) 与 L 无关；无 q_proj/k_proj/scores/softmax(QKᵀ)。

    零初始化（与仓库 README 一致）⇒ 初始 logits 全 0 ⇒ 无判别力；
    本类提供从零训练到收敛的完整实现，补 README 自承的
    「检索质量未经训练验证」这个洞。
    """

    def __init__(self, D, n_blocks, seed=0):
        self.D, self.B = int(D), int(n_blocks)
        self.W = np.zeros((self.D, self.D))     # 零初始化
        self.b = np.zeros(self.B)
        self.init_mode = "zero"
        self.gist = None                         # (B, D)，由系统注入

    def set_gist(self, G):
        self.gist = np.asarray(G, dtype=float)

    def logits(self, e_q):
        assert self.gist is not None, "gist not set"
        return self.gist @ (self.W @ np.asarray(e_q)) + self.b

    def predict(self, e_q, topk=1):
        lg = self.logits(e_q)
        if topk == 1:
            return [int(np.argmax(lg))]
        return [int(i) for i in np.argsort(-lg)[:topk]]

    def train_step(self, EQ, Y, lr):
        """full-batch CE 一步：对**块地址**分类，不是注意力打分。"""
        P = np.stack([self.logits(e) for e in EQ])       # (N, B)
        P -= P.max(axis=1, keepdims=True)
        E = np.exp(P); E /= E.sum(axis=1, keepdims=True)
        N = len(Y)
        One = np.zeros_like(E); One[np.arange(N), Y] = 1.0
        dP = (E - One) / N                              # (N, B)
        # dW = sum_n G^T dP_n e_n^T ; db = sum_n dP_n
        dW = np.zeros_like(self.W)
        for n in range(N):
            dW += np.outer(self.gist.T @ dP[n], EQ[n])
        self.W -= lr * dW
        self.b -= lr * dP.sum(axis=0)
        return float(np.mean(np.argmax(E, axis=1) == Y))

    def hbm_bytes(self):
        return self.W.nbytes + self.b.nbytes + (self.gist.nbytes if self.gist is not None else 0)


# =====================================================================
# 3. HIR 检索系统：主干冻结 + L0/L1/L2 全链
# =====================================================================
class HIRSystem:
    def __init__(self, D, M, E, L, n_blocks, seed=0,
                 use_hash=True, use_pointer=False):
        self.D, self.M, self.L = D, M, L
        self.n_blocks = int(n_blocks)
        self.block_size = max(1, int(np.ceil(L / self.n_blocks)))
        self.core = R.StaticToeplitzCore(D, M, E, seed=seed)      # 冻结主干
        self.archive = ExactArchive(self.n_blocks, self.block_size, D, E)
        self.head = PointerHead(D, self.n_blocks, seed=seed)
        self.head.set_gist(self.archive.gist)   # 同一数组引用，register 后自动更新
        self.use_hash = bool(use_hash)
        self.use_pointer = bool(use_pointer)
        self.rng = np.random.default_rng(seed + 909)
        self.read_mac = 0          # 累计取回/寻址乘加数（可审计）
        self.stream_steps = 0      # 主干实际逐步数（闭式跳跃不计）
        self.idle_steps = 0

    # ---- L1 写入：全 token 登记，无门 ----
    def register(self, pos, key, value):
        addr = content_hash(key, self.n_blocks) if self.use_hash else \
            block_of_position(pos, self.block_size, self.n_blocks)
        b = self.archive.register(pos, key, value, addr=addr)
        return b

    def advance_idle(self, n):
        """无关 filler 段：主干闭式跳跃（R12 已验证 hop == 逐步）；档案不写。

        与仓库 FrozenSGC.advance_idle 同语义：二阶 IIR 双极点解析演化，
        局部卷积缓冲清零，pos 前进；系数一字不动。
        """
        if n <= 0: return
        self.core.y1, self.core.y2 = R.hop(self.core.y1, self.core.y2,
                                           self.core.basis, int(n))
        self.core.loc_buf[:] = 0.0
        self.core.pos += int(n)
        self.idle_steps += int(n)

    def step(self, token_id):
        self.core.step(token_id)
        self.stream_steps += 1

    # ---- L2 取回 ----
    def retrieve_hash(self, query_key, topk=1):
        """通道 a：确定性内容哈希直址，O(1) 寻址，与 L 无关。"""
        b = content_hash(query_key, self.n_blocks)
        self.read_mac += 8                     # 哈希位运算按常数 8 MAC 记账
        hit, v = self.archive.read(b, query_key)
        self.read_mac += self.D * 2            # 精确读出 + 线性注入上界
        return (hit, v, [b])

    def retrieve_pointer(self, e_q, topk=1):
        """通道 b：可训练指针头 top-k → 返回候选块。成本 O(B·D + k)。"""
        bs = self.head.predict(e_q, topk=topk)
        self.read_mac += self.D * self.n_blocks + topk * 8
        return bs

    def answer(self, query_key, e_q=None, topk=1, force_pointer=False):
        """返回 (pred_value, hit, path)。

        主路径 = 哈希直址 O(1)；带噪 key 哈希 miss 时走指针头 top-k。
        force_pointer=True 仅用于消融（禁用哈希，逼出指针头）。
        """
        if not force_pointer:
            hit, v, bs = self.retrieve_hash(query_key, topk=topk)
            if hit:
                return int(v), True, "hash_O1"
        if self.use_pointer and e_q is not None:
            cand = self.retrieve_pointer(e_q, topk=topk)
            for b in cand:
                hit2, v2 = self.archive.read(b, query_key)
                self.read_mac += 8
                if hit2:
                    return int(v2), True, "pointer_topk"
            # 指针头命中块但块内 key 因噪声不存在：读该块任意 value 作为
            # 内容寻址的 best-effort（如实记 path，不冒充精确）
            if cand and self.archive.blocks[cand[0]]:
                v3 = next(iter(self.archive.blocks[cand[0]].values()))
                return int(v3), False, "pointer_best_effort"
        return None, False, "miss"

    def hbm_state_bytes(self):
        """HBM 常驻：主干 O(2·M·16) + 指针头 O(D·B) + 档案目录 O(B)。
        与 L、与登记条数 N 都无关（原文在 Host RAM）。"""
        return (self.core.state_bytes() + self.head.hbm_bytes()
                + self.archive.hbm_resident_bytes())

    def core_coeff_fingerprint(self):
        return self.core.coeff_fingerprint()


# =====================================================================
# 4. 长上下文检索任务（MQAR / 精确引用）
# =====================================================================
def make_retrieval_case(L, G, V, D, seed, n_blocks=256, noise=0.0):
    """生成一条长上下文检索样本。

    G 个 (key,value) 对散布在 L 长 filler 里；末尾 query 问其中一个 key。
    filler 用闭式跳跃，不逐个登记（与 R12 无关段语义一致，如实记账）。
    noise>0 时 query key 被扰动，哈希直址会 miss，逼出指针头通道。
    """
    rng = np.random.default_rng(seed)
    # key 空间随 G 动态扩展：G 很大时仍需互不重复的 key，
    # 否则「同一 key 绑多个 value」会让精确检索本身失去定义。
    V_eff = max(int(V), 4 * int(G) + 2)
    E = rng.normal(0, 1 / np.sqrt(D), (V_eff, D))
    keys = rng.choice(np.arange(1, V_eff - 1), size=G, replace=False)
    vals = rng.integers(1, V_eff - 1, size=G)
    # 绑定对均匀散布在 L 里（保证超长 L 下仍然"长上下文"）
    positions = np.linspace(0, L - 2, G, dtype=int)
    positions = np.maximum.accumulate(positions)
    q_idx = int(rng.integers(0, G))
    qkey = int(keys[q_idx]); qval = int(vals[q_idx])
    if noise > 0 and rng.random() < noise:
        qkey = int((qkey + 1) % V_eff)        # 带噪 query：哈希直址必 miss
        qval = None                            # 标注为「无精确答案」类
    return dict(L=L, G=G, V=V, V_eff=V_eff, D=D, E=E, keys=keys, vals=vals,
                positions=positions, q_idx=q_idx, qkey=qkey, qval=qval,
                n_blocks=n_blocks, seed=seed)


def build_system_from_case(case, use_hash=True, use_pointer=False):
    s = HIRSystem(case["D"], 16, case["E"], case["L"],
                  case["n_blocks"], seed=case["seed"],
                  use_hash=use_hash, use_pointer=use_pointer)
    return s


def stream_register(s, case, per_token=False):
    """按 case 把 G 个绑定登记进 L1；filler 走闭式跳跃。

    per_token=True 时逐 filler 步实跑（慢，仅小 L 用）；默认闭式跳跃。
    """
    L, G = case["L"], case["G"]
    prev = -1
    for i in range(G):
        pos = int(case["positions"][i])
        gap = pos - prev - 1
        if gap > 0:
            if per_token:
                for _ in range(gap):
                    s.step(int(case["E"].shape[0] - 1))   # 中性 filler token
            else:
                s.advance_idle(gap)
        # 绑定 token：主干走一步（query 表示来自主干 O(1) 状态）
        s.step(int(case["keys"][i]))
        s.register(pos, int(case["keys"][i]), int(case["vals"][i]))
        prev = pos
    gap = (L - 1) - prev - 1
    if gap > 0:
        s.advance_idle(gap) if not per_token else [s.step(int(case["E"].shape[0] - 1)) for _ in range(gap)]
    # 末尾 query token
    s.step(int(case["E"].shape[0] - 1))
    return s


def query_state(s, case):
    """返回 (z_main, e_q)：z_main 是冻结主干 O(1) 状态读出（不回写、不改核），
    e_q 是 query token 的 embedding（输入本身，不是 oracle）。
    指针头消费 e_q；主干全程不受旁路影响。"""
    return s.core.last_out.copy(), case["E"][int(case["qkey"])].copy()


# =====================================================================
# 5. exact softmax attention 对照账本（构造性上界，非训练模型）
# =====================================================================
def attention_kv_bytes(L, layers=32, D=4096, bytes_per_elem=2):
    """fp16 KV cache：2(K,V)·layers·D·bytes·L —— 必须全常驻 HBM。"""
    return 2 * layers * D * bytes_per_elem * int(L)


def attention_query_mac(L, D=4096, layers=32):
    """单次 query 的 QKᵀ + AV 乘加数（causal 上界 L·D·2·layers）。"""
    return 2 * int(L) * int(D) * int(layers)


def hir_query_mac(D_prod=4096, topk=1, layers=1):
    """HIR 单次检索的**生产口径**账本：内容哈希 O(1) + 精确读出/线性注入
    O(D_prod) + top-k 开销。与 L 无关。

    与 attention_query_mac 同用 D_prod / layers，保证两臂账本口径一致。
    """
    return int(8 + 2 * int(D_prod) * int(layers) + 8 * int(topk))


def attention_Lmax(s_bytes, layers=32, D=4096, bytes_per_elem=2):
    return int(s_bytes // (2 * layers * D * bytes_per_elem))


def attention_oracle_acc(case):
    """构造性精确 oracle：正交 one-hot KV，QKᵀ 精确命中 → acc=1。

    标注：这是 attention 的**上界**，不是训练好的 Transformer。
    L 超出 HBM 预算时返回 INFEASIBLE_LEDGER。
    """
    L, G = case["L"], case["G"]
    # 用 2 GiB HBM 预算做判定（仓库 README §5.12 同口径）
    s = 2 * 1024 ** 3
    if attention_kv_bytes(L) > s:
        return dict(acc=None, feasible=False, reason="INFEASIBLE_LEDGER",
                    kv_bytes=attention_kv_bytes(L), budget=s)
    # 预算内：正交码本打分，精确 one-hot
    keys, vals = case["keys"], case["vals"]
    q = case["qkey"]
    if q not in set(keys.tolist()):
        return dict(acc=0.0, feasible=True, reason="noisy_query_no_exact_answer")
    idx = int(np.where(keys == q)[0][0])
    return dict(acc=1.0 if int(vals[idx]) == case["qval"] else 0.0,
                feasible=True, reason="constructive_exact_oracle",
                kv_bytes=attention_kv_bytes(L), budget=s,
                query_mac=attention_query_mac(L))
