# 无 tokenizer 路径「转正」预注册判据

> **结论：`DENIED`**，默认 `codec_kind=char`。
> 判据在任何产物生成之前已固定，事后不放宽、不挑档、不冲抵。

## 五条判据

| 判据 | 定义 | 通过/总数 |
|---|---|---|
| G1 | mean_diff CI95 上界 < 0（bpb 更优） | 2/8 |
| G2 | 配对窗 wins/windows > 0.5 | 2/8 |
| G3 | no_tokenize bpb < char bpb 乐观下界（口径修正后仍赢） | 2/8 |
| G4 | 逐 seed 全赢（不是靠均值） | 0/8 |
| G5 | 参数账逐位一致 + 严格 UTF-8 往返 + 零 OOV + 256 闭合 + 纯度 | 8/8 |

## 逐产物 × 逐档结果

| 产物 | 档 | G1 | G2 | G3 | G4 | G5 | 差 (no−char) | CI95 |
|---|---|---|---|---|---|---|---|---|
| `TOKENIZER_FREE_RESULTS.json` | ascii | ✅ | ❌ | ✅ | ❌ | ✅ | -0.0161 | [-0.0291,-0.0038] |
| `TOKENIZER_FREE_RESULTS.json` | unicode | ❌ | ❌ | ❌ | ❌ | ✅ | +1.4386 | [+1.3342,+1.5506] |
| `TOKENIZER_FREE_BYTE_BUDGET.json` | ascii | ✅ | ❌ | ✅ | ❌ | ✅ | -0.0161 | [-0.0291,-0.0038] |
| `TOKENIZER_FREE_BYTE_BUDGET.json` | unicode | ❌ | ❌ | ❌ | ❌ | ✅ | +1.4378 | [+1.3322,+1.5495] |
| `TOKENIZER_FREE_CONVERGED.json` | ascii | ❌ | ✅ | ❌ | ❌ | ✅ | +0.0027 | [-0.0243,+0.0306] |
| `TOKENIZER_FREE_CONVERGED.json` | unicode | ❌ | ❌ | ❌ | ❌ | ✅ | +0.7279 | [+0.6246,+0.8330] |
| `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` | ascii | ❌ | ✅ | ❌ | ❌ | ✅ | +0.0027 | [-0.0243,+0.0306] |
| `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` | unicode | ❌ | ❌ | ❌ | ❌ | ✅ | +0.5628 | [+0.4513,+0.6819] |

## 失败项（如实登记，不删不藏）

- `TOKENIZER_FREE_RESULTS.json` / ascii / G2：`{"wins": 31, "windows": 72, "ratio": 0.4306, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_RESULTS.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.08183582749021134}, {"seed": 1, "diff": 0.008613609772345932}, {"seed": 2, "diff": 0.024986840284939582}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_RESULTS.json` / unicode / G1：`{"mean_diff": 1.4385968307401678, "ci95": [1.3341833026317076, 1.5506114787393923], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_RESULTS.json` / unicode / G2：`{"wins": 0, "windows": 72, "ratio": 0.0, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_RESULTS.json` / unicode / G3：`{"no_tokenize_bpb": 4.8766196317533215, "char_optimistic_lb": 3.5777770682638956, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_RESULTS.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 1.3393419448258137}, {"seed": 1, "diff": 1.5364292557125578}, {"seed": 2, "diff": 1.44001929168213}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / ascii / G2：`{"wins": 31, "windows": 72, "ratio": 0.4306, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.08183582749021134}, {"seed": 1, "diff": 0.008613609772345932}, {"seed": 2, "diff": 0.024986840284939582}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / unicode / G1：`{"mean_diff": 1.437816241440177, "ci95": [1.332249465982547, 1.5494793695449471], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / unicode / G2：`{"wins": 0, "windows": 72, "ratio": 0.0, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / unicode / G3：`{"no_tokenize_bpb": 4.8766196317533215, "char_optimistic_lb": 3.5785576575638856, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_BYTE_BUDGET.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 1.353518165054556}, {"seed": 1, "diff": 1.5339503369645984}, {"seed": 2, "diff": 1.425980222301375}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_CONVERGED.json` / ascii / G1：`{"mean_diff": 0.0027108194262000754, "ci95": [-0.02428138338395403, 0.030621492704460688], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_CONVERGED.json` / ascii / G3：`{"no_tokenize_bpb": 3.9437924979613705, "char_optimistic_lb": 3.941081678535171, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_CONVERGED.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.04352425216720457}, {"seed": 1, "diff": 0.1291736296752628}, {"seed": 2, "diff": -0.07751691922945847}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_CONVERGED.json` / unicode / G1：`{"mean_diff": 0.7278973183947336, "ci95": [0.624606919072998, 0.8329668948595504], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_CONVERGED.json` / unicode / G2：`{"wins": 1, "windows": 72, "ratio": 0.0139, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_CONVERGED.json` / unicode / G3：`{"no_tokenize_bpb": 2.6841765716575785, "char_optimistic_lb": 2.0960335205135863, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_CONVERGED.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 0.5960029904125312}, {"seed": 1, "diff": 1.0069719818300702}, {"seed": 2, "diff": 0.5807169829415999}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / ascii / G1：`{"mean_diff": 0.0027108194262000754, "ci95": [-0.02428138338395403, 0.030621492704460688], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / ascii / G3：`{"no_tokenize_bpb": 3.9437924979613705, "char_optimistic_lb": 3.941081678535171, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / ascii / G4：`{"per_seed": [{"seed": 0, "diff": -0.04352425216720457}, {"seed": 1, "diff": 0.1291736296752628}, {"seed": 2, "diff": -0.07751691922945847}], "needs": "逐 seed 全赢"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / unicode / G1：`{"mean_diff": 0.5627845759538693, "ci95": [0.45129467193942696, 0.6819314022024743], "needs": "CI 上界 < 0"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / unicode / G2：`{"wins": 7, "windows": 72, "ratio": 0.0972, "needs": "多数窗赢"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / unicode / G3：`{"no_tokenize_bpb": 2.6841765716575785, "char_optimistic_lb": 2.2611462629544503, "needs": "低于 char 乐观下界"}`
- `TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json` / unicode / G4：`{"per_seed": [{"seed": 0, "diff": 0.43501855634557884}, {"seed": 1, "diff": 0.8353286105275326}, {"seed": 2, "diff": 0.41800656098849664}], "needs": "逐 seed 全赢"}`

## 转正动作

无：默认 codec_kind 保持 char，byte 作为已有 opt-in codec 保留；等 200M 真机同预算对照再重跑本判据

byte codec 已是 `SimplCoreConfig.codec_kind` / `make_codec('byte')` 的**一等可选**接口（`ByteTokenizer`：256 闭合、零拟合、UTF-8 严格往返）；本判据 DENIED 只意味着**不改默认**，不等于删除该可选轴。真机 200M 同预算对照（三臂同算力、含 byte/char codec 对照）跑完后，重新执行 `python3 scripts/tokenizer_promotion_gate.py` 即自动判定。

## 边界

- 四份产物（2 预算口径 × 2 训练预算）与两档语料各自成立、不得冲抵或只引用有利档
- 可逆性硬判据与 bpb 质量读数各自成立、不得冲抵
- 本判据不新增规模化质量证据，不进 ICML 200M 主表
- §9 诚实边界不撤销；工程断言 100% ≠ 整体生产可用度 100%
