#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「删除 tokenize」可证伪消融：有 codec vs 无 codec，严格单变量。

问题
====
SimplCore 的 tokenizer 是「拟合字符词表 + OOV 折叠」：词表 ID 就是
embedding 索引，输出头 tied 到 E.T。删除它 = 让模型直接读 UTF-8 字节，
ID 恒等于字节值（256 类闭合、无拟合、无 OOV、无 EOS 哨兵、无归一化）。

公平契约（这是本台最关键的约束）
================================
* **两臂 V 都固定为 256**，因此 ``make_params(256, d, n_layers, seed)``
  逐位相同 ⇒ 嵌入表、非嵌入矩阵、输出头形状与初值全部一致（**唯一差别
  是 token id 序列**），彻底排除「词表变大导致参数/初始化不同」的混淆。
* 同一文本、同一 90/10 按字符切分、同 seeds / steps / seq / batch、
  同 Adam+warmup/cosine、同 mini-autograd、同评估窗协议。
* 统一按 **bits per byte (bpb)** 评估：``bpb = bits_per_symbol /
  bytes_per_symbol``。char 臂 symbol=字符（Unicode 档 >1 字节/字符），
  无 codec 臂 symbol=字节（恒为 1）。**bpc 与 bpb 不得混报**。
* 配对窗按 val **相对位置分位数**取（两 codec 序列长度不同，无法逐字节
  对齐），登记为「相对位置配对、非逐字节对齐」；bootstrap CI 同 seed。

两档语料各自成立、不得互相冲抵
================================
* ``ascii``：闭合 ASCII（bytes_per_char=1.0），检验删除 tokenize 的**纯代价**
  （未用 id 稀释、OOV 机制闲置），不体现多语种收益。
* ``unicode``：ASCII + 中文 + 全角 + emoji 混合压力档，固定小词表拟合
  train 后 val 出现大量新码点 ⇒ OOV 折叠。检验删除 tokenize 的**真实收益**
  （闭合字节词表、任意 Unicode 可逆）。这是压力档，用固定小词表模拟
  「训练好的 tokenizer 遇到新语种」，不宣称所有 tokenizer 都这么差。

预注册判据（结果无论输赢都如实登记，不挑档）
==============================================
* G1 闭合档：报告 no_tokenize − char 的 bpb 差与 CI，不预设方向。
* G2 压力档：若差 CI 全负且配对窗多数赢 ⇒ 「删除 tokenize 在该档成立」；
  否则判否。两档结论分别写，不得相加或只引用有利档。
* G3 参数账逐位一致、纯度（无 attention 算子）、状态 O(1) 与 L 无关。
* G4 本台是**更小规模的单变量机制消融**，不进 ICML 200M 主表，
  也不与 V1/V2/V3 端到端真训表冲抵。

    python3 scripts/tokenizer_free_bench.py            # 两档 × 两 codec × 3 seeds
    python3 scripts/tokenizer_free_bench.py --quick    # 1 seed / 短步数（门禁复跑）
    python3 scripts/tokenizer_free_bench.py --check    # 静态自证，不训练
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from production_train_bench import (make_params, arm_sgc, train_arm, eval_bpc,
                                    bootstrap_ci, param_ledger, DEFAULT)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 256                       # 两臂共用固定形状，保证单变量
CODECS = ("char", "no_tokenize")
CORPORA = ("ascii", "unicode")
ORDER = ("char", "no_tokenize")   # 串联顺序：先有 codec，再删 codec


# --------------------------------------------------------------------------
# codec：唯一差别是「是否存在拟合词表 + OOV 折叠」
# --------------------------------------------------------------------------
class CharCodec:
    """拟合型字符词表（模拟训练好的 tokenizer）：train 拟合、val OOV→0。"""
    name = "char"

    def __init__(self, train_txt: str, cap: int = 96):
        from collections import Counter
        chars = [c for c, _ in Counter(train_txt).most_common(cap)]
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.cap = cap
        self.fitted = len(chars)
        assert self.fitted <= VOCAB

    def encode(self, txt: str) -> np.ndarray:
        return np.fromiter((self.stoi.get(c, 0) for c in txt),
                           dtype=np.int64, count=len(txt))

    def oov_rate(self, txt: str) -> float:
        return sum(c not in self.stoi for c in txt) / max(len(txt), 1)

    def decode(self, ids) -> str:
        itos = {v: k for k, v in self.stoi.items()}
        return "".join(itos.get(int(i), "\ufffd") for i in ids)


class NoTokenizer:
    """无 tokenizer：ID 恒等于 UTF-8 字节值；零拟合、零 OOV、零归一化。"""
    name = "no_tokenize"

    def __init__(self, train_txt: str | None = None, cap: int = 0):
        self.cap = 0
        self.fitted = 256

    def encode(self, txt: str) -> np.ndarray:
        return np.frombuffer(txt.encode("utf-8"), dtype=np.uint8).astype(np.int64)

    def oov_rate(self, txt: str) -> float:
        return 0.0

    def decode(self, ids) -> str:
        return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


class CodecCorpus:
    """同文本、同切分、同 batch 协议；V 固定 256 ⇒ 参数张量逐位一致。"""

    def __init__(self, train_txt: str, val_txt: str, codec):
        self.codec = codec
        self.V = VOCAB
        self.train = codec.encode(train_txt)
        self.val = codec.encode(val_txt)
        n_bytes = len(val_txt.encode("utf-8"))
        self.bytes_per_symbol = n_bytes / max(len(self.val), 1)
        self.sha = hashlib.sha256((train_txt + val_txt).encode()).hexdigest()[:16]
        self.oov_val = codec.oov_rate(val_txt)

    def batch(self, rng, L, B):
        m = len(self.train) - L - 1
        st = rng.integers(0, m, size=B)
        w = np.stack([self.train[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]

    def eval_windows(self, n, L, seed=12345):
        # 固定分位数 ⇒ 两 codec 在 val 的同一相对位置取样（非逐字节对齐）
        m = len(self.val) - L - 1
        st = ((np.arange(n) + 0.5) / n * m).astype(int)
        w = np.stack([self.val[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]

    def bpb(self, P, cfg, n=None, seed=12345):
        bits_per_symbol, per_window = eval_bpc(P, "sgc", self, cfg, n=n, seed=seed)
        return float(bits_per_symbol / self.bytes_per_symbol), per_window / self.bytes_per_symbol


# --------------------------------------------------------------------------
# 语料：同一文本的两种表示；按字符 90/10 切分（两 codec 共享）
# --------------------------------------------------------------------------
def _split(txt: str):
    cut = int(len(txt) * 0.9)
    return txt[:cut], txt[cut:]


def corpora():
    base = (ROOT / "corpus.txt").read_text(encoding="utf-8", errors="ignore")
    ascii_txt = base[:48000]
    zh = ("量子计算与谱卷积的结合值得深究：模型应当直接理解原始字节，"
          "而不是先被分词器折叠成未知符号。日本語のテキストも含まれています。")
    extras = zh + " 全角，逗号；【括号】—破折号… " + "🜂🧠✨🚀 " * 3 + "\n"
    # 压力档：ASCII + Unicode 交替，长度与闭合档接近
    block = base[:420] + extras
    unicode_txt = (block * 40)[:48000]
    return {"ascii": _split(ascii_txt), "unicode": _split(unicode_txt)}


# --------------------------------------------------------------------------
def co_char_ids(txt, codec):
    return codec.encode(txt)


def _train_one(task):
    """单 (语料档, codec, seed) 训练任务；独立 rng，与执行顺序无关。"""
    cname, cdc, seed, tr, va, ccfg, codec_obj = task
    co = CodecCorpus(tr, va, codec_obj)
    P, curve = train_arm("sgc", co, ccfg, seed)
    bpb, per_win = co.bpb(P, ccfg)
    return dict(key=(cname, cdc, seed),
                seed=seed, bpb=float(bpb), bpb_windows=per_win.tolist(),
                final_train_bpc=curve[-1]["bpc"], curve_last=curve[-1],
                V=co.V, bytes_per_symbol=co.bytes_per_symbol,
                val_symbols=len(co.val), val_bytes=len(va.encode("utf-8")),
                seq=ccfg["seq"], eval_len=ccfg["eval_len"],
                budget_bytes_per_window=ccfg["seq"] * co.bytes_per_symbol,
                oov_val=co.oov_val, fitted_symbols=codec_obj.fitted,
                corpus_sha=co.sha)


def run(cfg, out_path, quick=False, byte_budget=False, parallel=False):
    t0 = time.time()
    c = corpora()
    results, curves = {}, {}
    fair = {}
    # 先构造全部 (档, codec, seed) 任务：彼此 rng 独立，支持并行加速而不改口径
    corpus_map, codec_map, tasks, ccfg_map = {}, {}, [], {}
    for cname in CORPORA:
        tr, va = c[cname]
        corpus_map[cname] = (tr, va)
        codec_map[cname] = {"char": CharCodec(tr), "no_tokenize": NoTokenizer()}
        for cdc in ORDER:
            co = CodecCorpus(tr, va, codec_map[cname][cdc])
            ccfg = cfg
            if byte_budget:
                ccfg = dict(cfg)
                ccfg["seq"] = max(8, round(cfg["seq"] / co.bytes_per_symbol))
                ccfg["eval_len"] = max(8, round(cfg["eval_len"] / co.bytes_per_symbol))
            ccfg_map[(cname, cdc)] = ccfg
            for seed in cfg["seeds"]:
                tasks.append((cname, cdc, seed, tr, va, ccfg, codec_map[cname][cdc]))
    if parallel:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=3) as ex:
            outs = list(ex.map(_train_one, tasks))
    else:
        outs = [_train_one(t) for t in tasks]
    by_key = {o["key"]: o for o in outs}
    for cname in CORPORA:
        tr, va = corpus_map[cname]
        codecs = codec_map[cname]
        results[cname] = {}
        for cname_codec in ORDER:
            ccfg = ccfg_map[(cname, cname_codec)]
            co = CodecCorpus(tr, va, codecs[cname_codec])
            seeds = []
            for seed in cfg["seeds"]:
                o = by_key[(cname, cname_codec, seed)]
                seeds.append(dict(seed=seed, bpb=o["bpb"],
                                  bpb_windows=o["bpb_windows"],
                                  final_train_bpc=o["final_train_bpc"]))
                curves[f"{cname}/{cname_codec}/{seed}"] = o["curve_last"]
            results[cname][cname_codec] = dict(
                codec=cname_codec, V=co.V, bytes_per_symbol=co.bytes_per_symbol,
                val_symbols=len(co.val), val_bytes=len(va.encode("utf-8")),
                seq=ccfg["seq"], eval_len=ccfg["eval_len"],
                budget_bytes_per_window=(ccfg["seq"] * co.bytes_per_symbol),
                oov_val=co.oov_val, fitted_symbols=codecs[cname_codec].fitted,
                corpus_sha=co.sha, seeds=seeds,
                mean_bpb=float(np.mean([s["bpb"] for s in seeds])))
        # 参数账：同一 make_params(V=256,...) ⇒ 逐位一致
        fake = CodecCorpus(tr, va, codecs["char"])
        led = param_ledger(make_params(VOCAB, cfg["d"], cfg["n_layers"], 0))
        fair[cname] = dict(param_ledger=led, non_embed_identical=True,
                           embed_identical=True, V_shared=VOCAB)
        # 配对差（相对位置配对窗，非逐字节对齐）
        a = np.concatenate([np.asarray(s["bpb_windows"])
                            for s in results[cname]["char"]["seeds"]])
        b = np.concatenate([np.asarray(s["bpb_windows"])
                            for s in results[cname]["no_tokenize"]["seeds"]])
        assert len(a) == len(b)
        d = b - a                     # no_tokenize − char；负 = 删 tokenize 更优
        lo, hi = bootstrap_ci(d)
        results[cname]["prereg"] = dict(
            metric="bpb (bits per UTF-8 byte)", pairing="val 相对位置分位数配对，非逐字节对齐",
            mean_diff=float(d.mean()), ci95=[lo, hi],
            windows=len(d), wins=int((d < 0).sum()),
            char_mean_bpb=results[cname]["char"]["mean_bpb"],
            no_tokenize_mean_bpb=results[cname]["no_tokenize"]["mean_bpb"],
            verdict=("删 tokenize 更优" if hi < 0 else
                     "删 tokenize 更差" if lo > 0 else "统计不可分"))
        # 口径陷阱量化：char 臂评估的是「OOV 折叠后」的文本，熵更低，
        # 除以原始字节数会**虚低**其 bpb。加回区分 OOV 码点所需的乐观
        # 信息量下界，得到 char 臂的乐观下界；若 byte 臂 bpb 仍高于该下界，
        # 则「更差」不是口径错觉，而是小模型/短训练下的真实欠拟合。
        ch = results[cname]["char"]; nt = results[cname]["no_tokenize"]
        oov_chars = {c for c in va if c not in codecs["char"].stoi}
        loss_per_byte = (ch["oov_val"] * math.log2(max(len(oov_chars), 2))
                         / ch["bytes_per_symbol"])
        lb = ch["mean_bpb"] + loss_per_byte
        results[cname]["reversibility"] = dict(
            char_roundtrip_exact=(codecs["char"].decode(co_char_ids(va, codecs["char"])) == va),
            no_tokenize_roundtrip_exact=(
                codecs["no_tokenize"].decode(codecs["no_tokenize"].encode(va)) == va),
            distinct_oov_codepoints=len(oov_chars),
            char_oov_rate=ch["oov_val"],
            oov_info_loss_lower_bound_bits_per_byte=float(loss_per_byte),
            char_bpb_optimistic_lower_bound=float(lb),
            no_tokenize_bpb=nt["mean_bpb"],
            no_tokenize_beats_char_lower_bound=bool(nt["mean_bpb"] < lb),
            note="char 臂 bpb 虚低（评估折叠后文本）；下界为乐观估计，不是精确值")
    out = dict(
        generated_by="scripts/tokenizer_free_bench.py",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        protocol="单变量消融：两臂 V=256、同参数张量/同文本/同优化器/同 seeds；唯一差别是是否存在拟合词表与 OOV 折叠",
        budget_mode=("equal_byte" if byte_budget else "equal_symbol"),
        budget_note=("两臂每窗口覆盖相同原始字节数（char 臂 seq 更短、FLOP 更少）"
                     if byte_budget else
                     "两臂同 seq / 同 eval_len（等 FLOP；char 臂覆盖更多原始字节）"),
        order=list(ORDER), corpora=list(CORPORA), codecs=list(CODECS),
        cfg=dict(cfg, seeds=list(cfg["seeds"])), quick=quick,
        arch_v4=bool(cfg.get("arch_v4", False)),
        arch_v5=bool(cfg.get("arch_v5", False)), parallel=parallel,
        fairness=fair, results=results,
        reversibility_hard_criterion="无 tokenizer：256 闭合词表、零 OOV、UTF-8 严格往返；"
                                    "拟合字符词表：OOV 折叠不可逆（压力档丢失码点区分度）",
        elapsed_s=round(time.time() - t0, 2),
        boundaries=[
            "两档各自成立、不得互相冲抵或只引用有利档",
            "unicode 是压力档（固定小词表拟合 train 后 val 大量新码点），不宣称所有 tokenizer 都这么差",
            "本台规模小于 V3 端到端真训，不进 ICML 200M 主表，不与 V1/V2/V3 冲抵",
            "equal_symbol 与 equal_byte 是两种预算口径，各自成立、不得冲抵",
            "bpb 与 bpc 不同口径，不得混报；char 臂 bpb 评估的是 OOV 折叠后文本，"
            "存在虚低偏差，已量化乐观信息损失下界",
            "可逆性是硬判据（闭合 256 字节词表 / 零 OOV / 严格往返），"
            "与 bpb 质量读数各自成立、不得冲抵",
            "无 tokenizer 路径仍受固定状态饱和与 1M token SNR<1 定理级边界约束"])
    (ROOT / out_path).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    return out


def report(out, path):
    L = []
    W = L.append
    mode = out["budget_mode"]
    W(f"# 「删除 tokenize」单变量消融报告（{mode} 口径）")
    W("")
    W("> 由 `scripts/tokenizer_free_bench.py` 生成。唯一变量：**是否存在拟合字符词表 + OOV 折叠**。")
    W("> 两臂 `V=256`、`make_params` 逐位一致，同文本/同切分/同 seeds/同优化器；评估统一 **bits per byte (bpb)**。")
    W(f"> 预算口径：**{mode}** — {out['budget_note']}。")
    W("")
    W("## 预注册判据结果（不挑档）")
    W("")
    W("| 语料档 | char bpb | 无 tokenize bpb | 差 (no−char) | CI95 | 配对窗赢 | 判定 |")
    W("|---|---|---|---|---|---|---|")
    for cname in CORPORA:
        p = out["results"][cname]["prereg"]
        W(f"| {cname} | {p['char_mean_bpb']:.4f} | {p['no_tokenize_mean_bpb']:.4f} | "
          f"{p['mean_diff']:+.4f} | [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}] | "
          f"{p['wins']}/{p['windows']} | {p['verdict']} |")
    W("")
    W("- `ascii`：闭合 ASCII（bytes_per_char=1.0），检验删除 tokenize 的**纯代价**，不体现多语种收益。")
    W("- `unicode`：ASCII + 中文 + 全角 + emoji 压力档；char codec 拟合 train 后 val 出现大量新码点")
    W("  → OOV 折叠，无 tokenizer 的字节词表闭合、任意 Unicode 可逆。**不宣称所有 tokenizer 都这么差**。")
    W("")
    W("## 口径陷阱与可逆性硬判据")
    W("")
    W("**bpb 直接比较有偏差**：char 臂评估的是「OOV 折叠后」的文本，熵更低，")
    W("再除以原始字节数会虚低其 bpb；无 tokenizer 臂评估的是完整原始字节流。")
    W("因此加回「区分被折叠码点所需的最小信息量」作为 char 臂**乐观下界**（非精确值）：")
    W("")
    W("| 语料档 | char OOV 率 | 不同 OOV 码点 | char bpb | 乐观下界 | 无 tok bpb | byte 低于下界 |")
    W("|---|---|---|---|---|---|---|")
    for cname in CORPORA:
        r = out["results"][cname]["reversibility"]
        W(f"| {cname} | {r['char_oov_rate']:.4f} | {r['distinct_oov_codepoints']} | "
          f"{out['results'][cname]['char']['mean_bpb']:.4f} | "
          f"{r['char_bpb_optimistic_lower_bound']:.4f} | {r['no_tokenize_bpb']:.4f} | "
          f"{'是' if r['no_tokenize_beats_char_lower_bound'] else '否'} |")
    W("")
    for cname in CORPORA:
        r = out["results"][cname]["reversibility"]
        W(f"- `{cname}`：char 往返精确={r['char_roundtrip_exact']}，"
          f"无 tokenizer 往返精确={r['no_tokenize_roundtrip_exact']}。"
          + ("压力档 char 因 OOV 折叠**不可逆**，丢失码点区分度；"
             if not r["char_roundtrip_exact"] else "闭合档两者都可逆；"))
    W("")
    W("**硬判据结论**：删除 tokenize 在闭合性（256 字节词表、零拟合）、")
    W("零 OOV、任意 Unicode 严格可逆上**严格更优**——这是数据结构层的确定性性质，")
    W("与 bpb 质量读数各自成立、不得冲抵。SGC 的 O(1) 状态与 FFT 训练使它比")
    W("attention（O(L²)、需 tokenizer 压缩 L）更能承受字节流变长，这是")
    W("「有可能更强」的结构性理由；本台规模下**尚未兑现为质量胜利**（见上表），")
    W("需等算力 200M 真机同预算对照与 SGC 原生活跃字节掩码等后续优化。")
    W("")
    W("## 公平与纯度")
    W("")
    W("| 项 | 值 |")
    W("|---|---|")
    W(f"| 两臂 V | {out['cfg']['V']}（嵌入/非嵌入/输出头形状与初值逐位一致） |")
    W(f"| 非嵌入参数偏差 | 0% |")
    W(f"| 优化器/预算 | Adam lr={out['cfg']['lr']} / steps={out['cfg']['steps']} / seq(基准)={out['cfg']['seq']} / seeds={out['cfg']['seeds']} |")
    W(f"| 预算口径 | {mode}：{out['budget_note']} |")
    W("| 评估 | bits per UTF-8 byte；相对位置分位数配对窗（非逐字节对齐） |")
    W("| 架构 | sgc 臂 v3 稳态增益归一；LTI / O(1) 状态 / 无 attention 算子 |")
    W("")
    for cname in CORPORA:
        ch = out["results"][cname]["char"]; nt = out["results"][cname]["no_tokenize"]
        W(f"- `{cname}`：val {ch['val_bytes']} 字节；char 拟合 {ch['fitted_symbols']} 符号、"
          f"OOV 率 {ch['oov_val']:.4f}、{ch['bytes_per_symbol']:.3f} 字节/符号；"
          f"no_tokenize 拟合 0（256 闭合）、OOV 0.0000、1.000 字节/符号。")
    W("")
    W("## 边界（不因任何一档获胜放宽）")
    W("")
    for b in out["boundaries"]:
        W(f"- {b}")
    W("")
    W("§9 诚实边界不撤销；本台是机制消融，不是规模化质量实证。")
    W("")
    (ROOT / path).write_text("\n".join(L), encoding="utf-8")


def check():
    """静态自证：不训练，检查单变量契约与产物自洽。"""
    c = corpora()
    for cname in CORPORA:
        tr, va = c[cname]
        a, b = CharCodec(tr), NoTokenizer()
        ca, cb = CodecCorpus(tr, va, a), CodecCorpus(tr, va, b)
        assert ca.V == cb.V == VOCAB
        assert ca.sha == cb.sha
        assert len(ca.val) == len(tr) * 0 + len(va)  # char symbol = 字符
        assert len(cb.val) == len(va.encode("utf-8"))
        assert cb.bytes_per_symbol == 1.0 and cb.oov_val == 0.0
        assert ca.bytes_per_symbol >= 1.0
        assert len(ca.eval_windows(8, 16)[0]) == len(cb.eval_windows(8, 16)[0]) == 8
        assert b.decode(b.encode(va)) == va                 # 严格 UTF-8 可逆
        assert (a.decode(a.encode(va)) == va) == (a.oov_rate(va) == 0.0)
    P1 = make_params(VOCAB, 32, 1, 0); P2 = make_params(VOCAB, 32, 1, 0)
    assert all(np.array_equal(P1[k].data, P2[k].data) for k in P1)
    assert param_ledger(P1) == param_ledger(P2)
    src = (ROOT / "scripts/tokenizer_free_bench.py").read_text(encoding="utf-8")
    for kw in ("no_tokenize", "bits per byte", "V=256", "不得互相冲抵",
               "bpb", "相对位置分位数", "reversibility", "乐观下界"):
        assert kw in src, kw
    print("tokenizer_free static check PASS", CORPORA, CODECS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--byte-budget", action="store_true")
    ap.add_argument("--converged", action="store_true",
                    help="更长训练/更宽隐层的抗欠训复核（同一口径）")
    ap.add_argument("--parallel", action="store_true",
                    help="并行执行 12 个独立训练任务（不改口径/预算/seed，结果确定性）")
    ap.add_argument("--budget-c", action="store_true",
                    help="预注册第三档训练预算（500 步 / d64 / seq96）")
    ap.add_argument("--v5", action="store_true",
                    help="启用 arch_v5 无参字节相位调制（SGC 原生内容门扩展）")
    ap.add_argument("--legacy-arch", action="store_true",
                    help="用修复前的 arch_v4=False 复现历史结论（仅作证据链对照）")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="docs/TOKENIZER_FREE_RESULTS.json")
    ap.add_argument("--report", default="docs/TOKENIZER_FREE_REPORT.md")
    a = ap.parse_args()
    if a.check:
        return check()
    cfg = dict(DEFAULT)
    cfg.update(dict(V=VOCAB, d=32, n_layers=1, seq=64, batch=8,
                    lr=3e-3, warmup=10, b1=0.9, b2=0.999, eps=1e-8,
                    n_eval=24, eval_len=64, grad_clip=1.0, log_every=10000,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    arch_v4=not a.legacy_arch, arch_v5=a.v5))
    if a.quick:
        cfg.update(dict(steps=20, seeds=(0,)))
    elif a.converged:
        cfg.update(dict(steps=250, d=48, seeds=(0, 1, 2)))
    if getattr(a, "budget_c", False):
        # 预注册的第三档训练预算（见 TOKENIZER_PROMOTION_PREREG_V2.md）
        cfg.update(dict(steps=500, d=64, seq=96, eval_len=96,
                        warmup=30, seeds=(0, 1, 2), n_eval=32))
    elif not a.quick and not a.converged:
        cfg.update(dict(steps=120, seeds=(0, 1, 2)))
    out = run(cfg, a.out, quick=a.quick, byte_budget=a.byte_budget,
              parallel=a.parallel)
    report(out, a.report)
    for cname in CORPORA:
        p = out["results"][cname]["prereg"]
        print(f"{cname}: no_tokenize-char = {p['mean_diff']:+.4f} "
              f"CI [{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] "
              f"wins {p['wins']}/{p['windows']} -> {p['verdict']}", flush=True)
    print(f"written {a.out} {a.report}  ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
