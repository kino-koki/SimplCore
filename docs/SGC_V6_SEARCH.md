# SGC 零参数结构改编预注册搜索（轴 2）

> **判定 `DENIED`**，三开关默认仍全关。
> 判据见 `docs/SGC_V6_PREREG.md`（产物生成前固定）。

## 主档全表（lr=3e-3，8 配置不挑档）

| 配置 | sgc bpc | vs mamba | CI95 | 胜窗 | vs transformer |
|---|---|---|---|---|---|
| `inject_rms=0/read_rms=0/read_balance=0/lr0.003` | 3.3406 | +0.1358 | [+0.1267,+0.1446] | 1/144 | -0.5377 |
| `inject_rms=0/read_rms=0/read_balance=1/lr0.003` | 3.3332 | +0.1283 | [+0.1195,+0.1367] | 2/144 | -0.5452 |
| `inject_rms=0/read_rms=1/read_balance=0/lr0.003` | 3.3419 | +0.1370 | [+0.1281,+0.1457] | 3/144 | -0.5364 |
| `inject_rms=0/read_rms=1/read_balance=1/lr0.003` | 3.3354 | +0.1306 | [+0.1217,+0.1392] | 3/144 | -0.5429 |
| `inject_rms=1/read_rms=0/read_balance=0/lr0.003` | 3.9594 | +0.7545 | [+0.7345,+0.7744] | 0/144 | +0.0811 |
| `inject_rms=1/read_rms=0/read_balance=1/lr0.003` | 3.6275 | +0.4226 | [+0.4079,+0.4373] | 0/144 | -0.2509 |
| `inject_rms=1/read_rms=1/read_balance=0/lr0.003` | 3.7954 | +0.5905 | [+0.5729,+0.6080] | 0/144 | -0.0830 |
| `inject_rms=1/read_rms=1/read_balance=1/lr0.003` | 3.4813 | +0.2765 | [+0.2656,+0.2869] | 0/144 | -0.3970 |

- **N4** 参数账/纯度/gradcheck：{'ledger_same_v3': True, 'attention_free': True, 'gradcheck': True}
- **N5** 缺省逐位回到轴 1 基线：是

## 判定

| 判据 | 结果 |
|---|---|
| N1 | FAIL |
| N2 | FAIL |
| N3 | FAIL |
| N4 | PASS |
| N5 | PASS |

失败项：N1, N2, N3

## 边界

- 判据在产物生成前已固定，不放宽、不挑档
- 8 个主档配置全部如实登记
- tiny 机制对照，不进 ICML 200M 主表
- 与 V1/V2/V3/V4 真训表、轴 1 网格及各类对照台各自成立、不得冲抵
- §9 诚实边界不撤销
