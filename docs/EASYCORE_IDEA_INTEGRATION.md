# EasyCore 理念融入：标记感知选择性寻址器（融理念，不复制代码）

> 来源：同用户名下 `kino-koki/EasyCore`（MITNC-1.0），其自述为
> SimplCore SGC 谱卷积的**公式级 NumPy 复刻** + 自研选择性寻址器 +
> 契约/证据/审计体系。本轮按其已验证的**区制与判定纪律**融入
> SimplCore，**不复制其代码、权重、数据、读数**。

## 1. 借来的四条理念与落点

| EasyCore 理念 | 来源 | SimplCore 落点 | 与本仓既有通路的区别 |
|---|---|---|---|
| 标记感知地址（零参数 `searchsorted`，key 专属槽、filler 分区） | `CONTRACT_Z.md` 做法 A | `_selective_addr_orr` 的 `j = x<K ? x : K+(x%(J−K))` | 冷存表用冻结 LSH 位码 + 哈希表碰撞；这里语义标记硬映射、零碰撞、与 \|V\| 无关 |
| 最后一次硬覆盖状态银行 `Z:(J,H)` | `core_sgc_lm3.py` | 写入地址取前一 token、读出地址取当前 token，`last` 数组 O(B·J) | 冷存表是 `insert-if-absent`；这里最后一次覆盖优先，表永不饱和 |
| 可微槽内容 + 单槽 one-hot 读出 | v3 `Z`/`orr` | 槽里存 `xp[:, :, :H]`（训练图上），解析梯度 scatter-add 回 xp；`orr` 是固定维向量直接注入 | 冷存表输入是冻结 `.data`、位码 STE 为名义；这里"存什么码"真可微，地址硬路由仍名义 STE |
| 显式查询标记直通路 `uk·(orr @ E8ᵀ)` 到 logits | v3 `direct` | `arm_sgc` 中 `logits += beta·uk·(orr @ E[:, :H].T)` | 不经过低通谱态，精确绑定直接进输出分布 |

**纯度核对**：无 Q/K/V 三投影、无 softmax 成对打分矩阵、
**无跨槽归一化权重**（单槽 one-hot 取出、不在槽维归一化）、
无 RoPE / 位置表、无随 L 增长 KV；核 ρ/θ 仍常数 ⇒ LTI；
状态 `J·H·4 = 2048` B 与 L 无关。符合 README §1.1，
且正是其写明的「O(1) 状态作为选择性寻址器 + sidecar 精确引用」。
**零新增可学参数、零新增算子**（beta 常数、uk 确定性标记、
`E[:, :H]` 复用已有嵌入切片）、默认关逐位不变。

这条路径回答了 `DIFF_KEYED_REPORT.md` 的合规边界：
让路由**真可微**需要跨槽归一化权重（越纯度线），
但**语义标记硬映射**让地址零碰撞，梯度学「槽里存什么」
就够了 —— 不破纯度就拿到了精确绑定。

## 2. 借来的判定纪律（比读数更重要）

EasyCore 的 `contracts/CONTRACT_*.md` + `evidence/*判定.json`
给出一套可复算的判定协议，本轮按其精神接入本仓：

1. **产物前固定判据**（`docs/SELECTIVE_ADDR_PREREG.md`），
   产出后不改、不挑档、四档全列、三 seed 各自 CI 全列；
2. **安慰剂轴**：开关只作用于 sgc 主名，transformer 两档逐位相同
   （对应 EasyCore「把主臂换成 TF 自身」的 22 赢/47 平/3 输纪律）；
3. **负控轴**：同 key 前缀替换，`excess` CI 应跨 0
   （对应其 12 负控轴与泄漏检验）；
4. **Holm 多重比较校正**口径如实登记（两条主判据 AND，
   逐 seed CI 下界均 >0 时顺序校正全部保留；不伪造 p 值）；
5. **契约自证**：默认关逐位不变、gradcheck、严格因果、
   FFT/逐步对偶、参数账一致、AST 纯度、状态与 L 无关。

## 3. 明确不借的东西

- **不复制** `easycore/*.py` 任何实现、`harness/*` 任何脚本、
  `evidence/*` 任何判定 JSON、`contracts/*` 任何契约文本；
- **不转移读数**：EasyCore 的 18 seeds / 84 配对 /
  71 赢 1 平 0 输 / `FULL_WIN=True` / Holm 72/72 /
  Bonferroni 72/72 / 便宜性双账本（79,360 B 静态权重、
  6,529 B 动态状态）等**全部只作方法论背景**，
  不写成本仓结论、不进主表、不与本仓任何台冲抵；
- **不引入**其 MITNC-1.0 许可约束、不引入 torch/GPU 依赖、
  不把 toy 合成语料口径冒充本仓规模化实证；
- 其 README 自述「toy 统一口径下的机制层实测仓库，不是可用模型，
  也不是 SOTA 声明」——本仓同样守住这条定位。

## 4. 边界

- 本台只判 **sgc 自身突破**（`S0∧S1∧S2∧S3∧S4`），
  **不宣称跨臂公平反超、不等于反超 mamba、
  不等于通用 LM 质量已证实**；
- 语义标记地址是 sgc 专属结构先验，**如实登记不对称存在**；
- 名义 STE 如实登记：地址硬路由梯度为 0，
  **不宣称梯度学会「存到哪 / 何时存」**；
- 与既有 `KEYED_LM` / `CAPACITY_WIRING` / `COLD_KEYED` /
  `EVICT_KEYED` / `SOFT_KEYED` / `DIFF_KEYED` / `TOTAL_FAIR` /
  §1.1 召回台 / V1~V4 真训台各自成立、不得冲抵；
- tiny 规模、§9 不撤销，门禁 100% ≠ 整体生产可用度 100%。


## 5. 实现修正记录（真缺陷，判据未改）

首次探路暴露两处实现缺陷，修复后全链重跑；**预注册判据 S0~S5
一字未改**，只修实现：

1. **查询标记定义错位**：初版 `uk = (ids < K)` 只在前缀 key 位置
   激活，而本仓 `KeyedCorpus` 的目标区不含 key ⇒ 直通路在需要
   回忆 value 的位置恒 0，probe 显示 `addr` 与 `native` 几乎无差
   （excess +0.0004、CI 跨 0）。按 EasyCore `CONTRACT_Z` 的
   `is_key` 任务侧标记先验，改为 `uk = (ids == K)`（trigger）。
2. **语义地址对本仓语料的适配**：本仓 key 只在前缀出现、目标区用
   单一 trigger 发问（trigger 不携带 key 身份）。故把 key 标记集合
   与 trigger **共占查询槽 0**，其余符号按取模进 filler 分区 ⇒
   trigger 位置读出的是前缀 key 写入的同一槽内容。仍是
   「标记感知硬映射、零碰撞、零参数、单槽读出」，不是跨槽归一化。
3. **性能**：`last` 数组的 L 次 Python 循环改为
   `maximum.accumulate` 向量化（O(B·L·J) 但无逐步循环），
   初版 addr 档 232.8 s/200 步 → 修复后接近基线。
   `p[b,t] = cum[b,t−1, j[b,t]]` 严格因果，与逐步实现同形。

修复后自证：default-off 逐位 0.0、FFT/逐步 8.88e-16、
gradcheck 6.37e-11、安慰剂 0.0；uk 在 keyed 语料上
64/512 位置激活（每窗 16 个 trigger），通路不再空转。
