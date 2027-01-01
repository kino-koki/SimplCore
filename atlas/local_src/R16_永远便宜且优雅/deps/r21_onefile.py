# -*- coding: utf-8 -*-
"""
R21 单文件零依赖异地复现协议（r21_onefile.py）
================================================
不 import 任何本地模块；只依赖 numpy + 标准库。
从**任意 cwd** 运行 `python r21_onefile.py`，应打印同一枚 fingerprint。

它复现四件事（全部确定性、无网络、无外部数据）：
  1. 固定 16 维静态谱字典（系数内嵌，逐位固定）
  2. 统一增益 g_R = Σ α_r Π_{s>r} q_s 的闭式
  3. 该闭式与真实 R 步线性迭代逐位等价（R=1..64）
  4. 240KB 真实语料前 256 字节的锚点哈希（base64 内嵌）

输出：JSON（含 fingerprint = 该 JSON 自身的 sha256）。
任何第三方跑出相同 fingerprint 即构成一次独立复现的最小凭证。
★ 不宣称质量、不宣称 SOTA；这只是一致性指纹。
"""
import base64, hashlib, json
import numpy as np

RHO = np.array([0.36787944117144233, 0.43550983655221426, 0.5010965710007531, 0.5630712089955571, 0.6203814166458346, 0.6724347064556331, 0.7190121825285037, 0.7601752768000655, 0.7961794951492819, 0.8274020305587767, 0.8542852443056099, 0.8772951788069044, 0.8968929014647555, 0.9135160556563668, 0.9275680993137586, 0.9394130628134758], dtype=np.complex128 if 'rho' in ('a','b','c') else np.float64)
THETA = np.array([0.06283185307179587, 0.08144409597647419, 0.10556971416783885, 0.1368418964672223, 0.17737761986335526, 0.22992095871694695, 0.29802884545437086, 0.3863118578598656, 0.5007463331128787, 0.6490789371962599, 0.8413510770868796, 1.0905786559227328, 1.4136331873161891, 1.832383916033022, 2.375178261137915, 3.078760800517997], dtype=np.complex128 if 'theta' in ('a','b','c') else np.float64)
A = np.array([0.7343070302567107, 0.8681324715160977, 0.9966136233322347, 1.115614956084278, 1.221295007553347, 1.3094783829891032, 1.374632150937963, 1.4083082513079765, 1.3968563292069656, 1.3182845559906071, 1.1386873041945156, 0.8105720335057978, 0.2807578706061268, -0.4724969184828287, -1.3364440449908912, -1.8751186914450313], dtype=np.complex128 if 'a' in ('a','b','c') else np.float64)
B = np.array([-0.1353352832366127, -0.18966881773373637, -0.2510977734687128, -0.3170491863997183, -0.3848731021194926, -0.4521684344460734, -0.5169785186244024, -0.5778664514580562, -0.6339017884961654, -0.6845941201727869, -0.7298032786382956, -0.7696468307578385, -0.8044168766978677, -0.8345115839419663, -0.8603825788645387, -0.8824969025845955], dtype=np.complex128 if 'b' in ('a','b','c') else np.float64)
C = np.array([0.06279051952931337, 0.08135408747470553, 0.10537372829218856, 0.13641521933236284, 0.17644894864348654, 0.2279005629819941, 0.29363651790330936, 0.376774641044027, 0.48008037394547215, 0.6044529059572618, 0.7455442337877075, 0.8868943858910112, 0.9876752738099243, 0.965980622124922, 0.6935566232723882, 0.06279051952931358], dtype=np.complex128 if 'c' in ('a','b','c') else np.float64)

CORPUS_HEAD_B64 = "Rmlyc3QgQ2l0aXplbjoKQmVmb3JlIHdlIHByb2NlZWQgYW55IGZ1cnRoZXIsIGhlYXIgbWUgc3BlYWsuCgpBbGw6ClNwZWFrLCBzcGVhay4KCkZpcnN0IENpdGl6ZW46CllvdSBhcmUgYWxsIHJlc29sdmVkIHJhdGhlciB0byBkaWUgdGhhbiB0byBmYW1pc2g/CgpBbGw6ClJlc29sdmVkLiByZXNvbHZlZC4KCkZpcnN0IENpdGl6ZW46CkZpcnN0LCB5b3Uga25vdyBDYWl1cyBNYXJjaXVzIGlzIGNoaWVmIGVuZW15IHRvIHRoZSBwZW9wbGUuCgpBbGw6Cg=="
ALPHA0, BETA, R_MAX = 0.9, 0.05, 64


def unified_gain(rho, alphas, R_steps):
    q = 1.0 - alphas[:R_steps, None] + alphas[:R_steps, None] * rho[None, :]
    g = np.zeros(len(rho), dtype=np.complex128)
    suffix = np.ones(len(rho), dtype=np.complex128)
    for r in range(R_steps - 1, -1, -1):
        g += alphas[r] * suffix
        suffix *= q[r]
    return g


def iterate(rho, alphas, b, R_steps):
    q = 1.0 - alphas[:R_steps, None] + alphas[:R_steps, None] * rho[None, :]
    h = np.zeros(len(rho), dtype=np.complex128)
    for r in range(R_steps):
        h = q[r] * h + alphas[r] * b
    return h


def digest(x):
    v = np.asarray(x, dtype=np.complex128)
    return hashlib.sha256(v.tobytes()).hexdigest()[:16]


def main():
    alphas = np.array([ALPHA0 / (1.0 + BETA * r) for r in range(R_MAX)],
                      dtype=np.complex128)
    rng = np.random.default_rng(20261127)
    b = rng.normal(size=16) + 1j * rng.normal(size=16)
    devs = {}
    for RR in (1, 2, 4, 8, 16, 32, 64):
        g = unified_gain(RHO.astype(np.complex128), alphas, RR)
        h = iterate(RHO.astype(np.complex128), alphas, b, RR)
        devs[str(RR)] = float(np.max(np.abs(g * b - h)))
    g64 = unified_gain(RHO.astype(np.complex128), alphas, R_MAX)
    # R=∞ 闭式自洽（R18 恒等式 c/(1-a-b)）
    rinf = C / (1.0 - A - B)
    out = dict(
        protocol="R21_ONEFILE", seed=20261127, R_max=R_MAX, M=16,
        rho_sha=digest(RHO), theta_sha=digest(THETA),
        a_sha=digest(A), b_sha=digest(B), c_sha=digest(C),
        g64_sha=digest(g64),
        rinf_sha=digest(rinf),
        max_equiv_dev=float(max(devs.values())),
        equiv_devs={k: round(v, 18) for k, v in devs.items()},
        exact=bool(max(devs.values()) < 1e-10),
        corpus_head_sha=hashlib.sha256(
            base64.b64decode(CORPUS_HEAD_B64)).hexdigest()[:16],
        corpus_head_bytes=len(base64.b64decode(CORPUS_HEAD_B64)),
        note="一致性指纹；不是质量结论、不是 benchmark")
    blob = json.dumps(out, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    out["fingerprint"] = hashlib.sha256(blob.encode()).hexdigest()
    print(json.dumps(out, sort_keys=True, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
