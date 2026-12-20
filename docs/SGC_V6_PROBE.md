# SGC 零参数结构改编预注册搜索（轴 2）

> **判定 `INCOMPLETE`**，三开关默认仍全关。
> 判据见 `docs/SGC_V6_PREREG.md`（产物生成前固定）。
> 探针（1 seed），不具备转正资格。

## 主档全表（lr=3e-3，8 配置不挑档）

| 配置 | sgc bpc | vs mamba | CI95 | 胜窗 | vs transformer |
|---|---|---|---|---|---|
| `inject_rms=0/read_rms=0/read_balance=0/lr0.003` | 3.3565 | +0.1374 | [+0.1210,+0.1539] | 0/48 | -0.5823 |
| `inject_rms=0/read_rms=0/read_balance=1/lr0.003` | 3.3418 | +0.1227 | [+0.1078,+0.1382] | 0/48 | -0.5970 |
| `inject_rms=0/read_rms=1/read_balance=0/lr0.003` | 3.3532 | +0.1341 | [+0.1189,+0.1488] | 1/48 | -0.5855 |
| `inject_rms=0/read_rms=1/read_balance=1/lr0.003` | 3.3427 | +0.1236 | [+0.1096,+0.1371] | 1/48 | -0.5961 |
| `inject_rms=1/read_rms=0/read_balance=0/lr0.003` | 3.9495 | +0.7304 | [+0.6999,+0.7617] | 0/48 | +0.0107 |
| `inject_rms=1/read_rms=0/read_balance=1/lr0.003` | 3.6049 | +0.3858 | [+0.3640,+0.4083] | 0/48 | -0.3339 |
| `inject_rms=1/read_rms=1/read_balance=0/lr0.003` | 3.7809 | +0.5618 | [+0.5355,+0.5888] | 0/48 | -0.1579 |
| `inject_rms=1/read_rms=1/read_balance=1/lr0.003` | 3.4861 | +0.2669 | [+0.2494,+0.2834] | 0/48 | -0.4527 |

- **N4** 参数账/纯度/gradcheck：{'ledger_same_v3': True, 'attention_free': True, 'gradcheck': True}
- **N5** 缺省逐位回到轴 1 基线：是

## 边界

- 判据在产物生成前已固定，不放宽、不挑档
- 8 个主档配置全部如实登记
- tiny 机制对照，不进 ICML 200M 主表
- 与 V1/V2/V3/V4 真训表、轴 1 网格及各类对照台各自成立、不得冲抵
- §9 诚实边界不撤销
