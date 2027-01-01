# 无 tokenizer 转正判据 V2（预注册）

> **结论：`DENIED`**，默认 `codec_kind=char`。
> 判据见 `docs/TOKENIZER_PROMOTION_PREREG_V2.md`，在档 C 产物生成前固定。

## 判定组（仅档 C 的 4 组）

| 判据 | 通过 |
|---|---|
| G1 | 0/4 |
| G2 | 0/4 |
| G3 | 2/4 |
| G4 | 0/4 |
| G5 | 4/4 |

| 产物 | 档 | G1 | G2 | G3 | G4 | G5 | 差 (no−char) | CI95 |
|---|---|---|---|---|---|---|---|---|
| `TOKENIZER_FREE_BUDGET_C.json` | ascii | ❌ | ❌ | ❌ | ❌ | ✅ | +0.0090 | [-0.0017,+0.0196] |
| `TOKENIZER_FREE_BUDGET_C.json` | unicode | ❌ | ❌ | ✅ | ❌ | ✅ | +0.0624 | [+0.0510,+0.0735] |
| `TOKENIZER_FREE_BYTE_BUDGET_C.json` | ascii | ❌ | ❌ | ❌ | ❌ | ✅ | +0.0090 | [-0.0017,+0.0196] |
| `TOKENIZER_FREE_BYTE_BUDGET_C.json` | unicode | ❌ | ❌ | ✅ | ❌ | ✅ | +0.0146 | [-0.0011,+0.0297] |

## 学习曲线（反挑档约束）

| 档 | unicode 差均值 | ascii 差均值 |
|---|---|---|
| A | +1.3573 | -0.0212 |
| B | +0.4233 | +0.0188 |
| C | +0.0385 | +0.0090 |

单调缩小：**是**。档 A/B 的判负全部如实登记，不引用有利档冲抵。

## 失败项

- `TOKENIZER_FREE_BUDGET_C.json` / ascii / G1：`{"mean_diff": 0.009034958156755249, "ci95": [-0.0017459141700910405, 0.019567421041901706]}`
- `TOKENIZER_FREE_BUDGET_C.json` / ascii / G2：`{"wins": 41, "windows": 96}`
- `TOKENIZER_FREE_BUDGET_C.json` / ascii / G3：`{"no_tokenize_bpb": 3.105115804771529, "char_optimistic_lb": 3.096080846614774}`
- `TOKENIZER_FREE_BUDGET_C.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.0040063140880373105}, {"seed": 1, "diff": 0.020203832961162682}, {"seed": 2, "diff": 0.010907355597141066}]}`
- `TOKENIZER_FREE_BUDGET_C.json` / unicode / G1：`{"mean_diff": 0.062427878417280445, "ci95": [0.05098589293683571, 0.07347426375267681]}`
- `TOKENIZER_FREE_BUDGET_C.json` / unicode / G2：`{"wins": 11, "windows": 96}`
- `TOKENIZER_FREE_BUDGET_C.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 0.08336360923496557}, {"seed": 1, "diff": 0.05449668705389915}, {"seed": 2, "diff": 0.04942333896297657}]}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / ascii / G1：`{"mean_diff": 0.009034958156755249, "ci95": [-0.0017459141700910405, 0.019567421041901706]}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / ascii / G2：`{"wins": 41, "windows": 96}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / ascii / G3：`{"no_tokenize_bpb": 3.105115804771529, "char_optimistic_lb": 3.096080846614774}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.0040063140880373105}, {"seed": 1, "diff": 0.020203832961162682}, {"seed": 2, "diff": 0.010907355597141066}]}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / unicode / G1：`{"mean_diff": 0.014554262094485388, "ci95": [-0.0010650250006079627, 0.029700708998192948]}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / unicode / G2：`{"wins": 37, "windows": 96}`
- `TOKENIZER_FREE_BYTE_BUDGET_C.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 0.035591557534025514}, {"seed": 1, "diff": -0.001369208900225266}, {"seed": 2, "diff": 0.009440437649655908}]}`

## 转正动作

无：默认 codec_kind 保持 char，byte 作为已有 opt-in codec 保留

## 边界

- 判据在档 C 产物生成前已固定，事后不放宽、不挑档
- 档 A/B 判负不阻碍 GRANTED，但必须全部如实登记且 unicode 差单调缩小
- 本判据仍是 tiny 单变量消融，不新增规模化质量证据
- 不进 ICML 200M 主表，不与 V1/V2/V3 真训表 / 机制对照台 / 学内容诊断台冲抵
- 可逆性硬判据与 bpb 质量读数各自成立
- §9 诚实边界不撤销，工程断言 100% ≠ 整体生产可用度 100%
