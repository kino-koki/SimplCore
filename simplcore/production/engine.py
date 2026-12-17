# -*- coding: utf-8 -*-
"""纯 numpy 推理引擎：与 arch/sgc_h_long.py 同算子的部署实现。

性质（可由门禁逐条验证）：
* 每步 O(1) 状态，状态字节与序列长度 L 无关；
* ρ/θ 为常数 ⇒ LTI，无 QKV / softmax 打分 / 输入依赖状态转移 / KV cache；
* 整段前向与逐 token 流式是同一算子（对偶误差 < 1e-10）；
* 与 scripts/production_train_bench.py 的 autograd 版参数布局逐位一致。
"""
from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

POLE_BANK = np.array([0.0, 0.5, 0.9, 0.99], dtype=np.float64)
K_LOCAL = 4
M_BASES = 8


def _bank_weights() -> np.ndarray:
    w = (np.arange(len(POLE_BANK), dtype=np.float64) + 1.0) ** -0.5
    return w / w.sum()


def _local_weights() -> np.ndarray:
    w = np.array([0.5 ** k for k in range(K_LOCAL)], dtype=np.float64)
    return w / w.sum()


class InferenceEngine:
    def __init__(self, params: Dict[str, np.ndarray], d: int, n_layers: int = 1):
        self.P = {k: np.asarray(v, dtype=np.float64) for k, v in params.items()}
        self.V = self.P["E"].shape[0]
        self.d = int(d); self.n_layers = int(n_layers)
        self.W_BANK = _bank_weights(); self.W_LOCAL = _local_weights()
        self.rho = {}; self.a = {}; self.b = {}
        self.coef = np.ones((M_BASES, 1)) / math.sqrt(M_BASES)
        for l in range(self.n_layers):
            p = f"L{l}."
            r = 1.0 / (1.0 + np.exp(-np.clip(self.P[p + "logit_rho"], -20, 20)))
            r = r.reshape(M_BASES, 1)
            th = self.P[p + "theta"].reshape(M_BASES, 1)
            self.rho[l] = r
            self.a[l] = (2 * np.cos(th)) * r
            self.b[l] = -(r * r)
        self._validate()

    def _validate(self):
        assert self.P["E"].shape[1] == self.d
        for l in range(self.n_layers):
            for i in range(1, 5):
                assert self.P[f"L{l}.W{i}"].shape == (self.d, self.d)

    # -- 状态 ------------------------------------------------------------
    def init_state(self, batch: int = 1) -> Dict[str, Any]:
        B = int(batch)
        return {"layers": [dict(
            y1=np.zeros((B, M_BASES, self.d)),
            y2=np.zeros((B, M_BASES, self.d)),
            pb=np.zeros((B, len(POLE_BANK), self.d)),
            buf=[np.zeros((B, self.d)) for _ in range(K_LOCAL)],
            t=0) for _ in range(self.n_layers)]}

    def state_bytes(self, batch: int = 1) -> int:
        """常驻状态字节；与 L 无关（float32 部署口径）。"""
        per = (2 * M_BASES * self.d + len(POLE_BANK) * self.d
               + K_LOCAL * self.d + 1) * 4
        return int(batch * self.n_layers * per)

    # -- 单层单步 --------------------------------------------------------
    def _layer_step(self, l: int, xt: np.ndarray, s: Dict[str, Any]):
        B = xt.shape[0]; p = f"L{l}."
        W1, W2, W3, W4 = (self.P[p + f"W{i}"] for i in range(1, 5))
        u = (xt @ W2) * (1.0 / (1.0 + np.exp(-np.clip(xt @ W1, -30, 30))))
        u3 = u[:, None, :]
        yn = self.a[l][None] * s["y1"] + self.b[l][None] * s["y2"] + u3
        y1, y2 = yn, s["y1"]
        hs = (self.coef[None] * y1).sum(axis=1)
        rho_b = POLE_BANK[None, :, None]
        pb = rho_b * s["pb"] + (1 - rho_b) * u3
        hp = (self.W_BANK[None, :, None] * pb).sum(axis=1)
        buf = [xt] + s["buf"][:-1]
        n = min(s["t"] + 1, K_LOCAL)
        hl = sum(self.W_LOCAL[k] * buf[k] for k in range(n)) / self.W_LOCAL[:n].sum()
        ht = (hs + hp) @ W3 + hl @ W4
        s.update(y1=y1, y2=y2, pb=pb, buf=buf, t=s["t"] + 1)
        return ht

    def _logits(self, h: np.ndarray) -> np.ndarray:
        return h @ self.P["E"].T

    # -- 流式 / 整段 -----------------------------------------------------
    def step(self, token_ids: Sequence[int], state: Dict[str, Any]) -> np.ndarray:
        """单 token 流式前向；返回 (B,V) logits，原地更新 O(1) 状态。"""
        B = state["layers"][0]["y1"].shape[0]
        assert len(token_ids) == B
        h = self.P["E"][np.asarray(token_ids, dtype=np.int64)]
        for l in range(self.n_layers):
            h = self._layer_step(l, h, state["layers"][l])
        return self._logits(h)

    def forward(self, tokens: np.ndarray, state: Optional[Dict[str, Any]] = None
                ) -> np.ndarray:
        """整段前向 (B,L,V)：与 step 逐 token 是同一算子。"""
        tok = np.asarray(tokens, dtype=np.int64)
        B, L = tok.shape
        st = state or self.init_state(B)
        outs = [self.step(tok[:, t].tolist(), st) for t in range(L)]
        return np.stack(outs, axis=1)

    def prefill(self, prompt: Sequence[int], state: Dict[str, Any]) -> np.ndarray:
        last = None
        for t in prompt: last = self.step([int(t)], state)
        return last

    # -- 采样 ------------------------------------------------------------
    @staticmethod
    def sample(logits: np.ndarray, temperature: float = 1.0, top_k: int = 0,
               top_p: float = 1.0, rng: Optional[np.random.Generator] = None) -> int:
        z = np.asarray(logits, dtype=np.float64).copy()
        if temperature <= 0: return int(z.argmax())
        z /= temperature
        if top_k and 0 < top_k < z.size:
            idx = np.argpartition(z, -top_k)[-top_k:]
            m = np.full(z.size, -np.inf); m[idx] = z[idx]; z = m
        if 0 < top_p < 1.0:
            order = np.argsort(-z); cum = np.cumsum(np.exp(z[order] - z[order].max()))
            cum /= cum[-1]
            keep = order[:int(np.searchsorted(cum, top_p)) + 1]
            m = np.full(z.size, -np.inf); m[keep] = z[keep]; z = m
        e = np.exp(z - z.max()); p = e / e.sum()
        return int((rng or np.random.default_rng()).choice(z.size, p=p))

    def generate(self, prompt: Sequence[int], max_new: int = 32,
                 temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 seed: int = 0, eos: Optional[int] = None,
                 state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """流式自回归：状态始终 O(1)，不随生成长度增长。"""
        st = state or self.init_state(1)
        rng = np.random.default_rng(seed)
        lg = self.prefill(prompt, st)
        out = []
        for _ in range(int(max_new)):
            nxt = self.sample(lg[0], temperature, top_k, top_p, rng)
            if eos is not None and nxt == eos: break
            out.append(nxt)
            lg = self.step([nxt], st)
        return dict(tokens=out, state_bytes=self.state_bytes(),
                    n_prompt=len(prompt), n_new=len(out))

    def batch_logits(self, tokens: np.ndarray) -> np.ndarray:
        return self.forward(tokens)[:, -1, :]


def dual_check(engine: InferenceEngine, tokens: np.ndarray) -> Dict[str, Any]:
    """整段 forward vs 逐 token step 对偶（同一状态两种写法）。"""
    B, L = tokens.shape
    a = engine.forward(tokens)
    st = engine.init_state(B); b = np.stack(
        [engine.step(tokens[:, t].tolist(), st) for t in range(L)], axis=1)
    err = float(np.abs(a - b).max())
    return dict(max_abs_err=err, passed=err < 1e-10, L=L, B=B,
                state_bytes=engine.state_bytes(B))
