# 扩散-SGC 搜索全档（失败配置全登记，不删不藏）

> 对照 `docs/SGC_H_LONGCONTEXT_SEARCH.md` 的做法。两代参考实现并列保留：
> `PRE_D3` = 谱态跨步复用未真正生效的初版实现；`FINAL` = 修正后
> （`free_response` 注入 + 稀疏增量修订）的最终实现。两代读数**都不删除、
> 不按结果改判据、不挑好看的档**。
>
> 复现：`python3 scripts/diffusion_sgc_bench.py --bench search`
> 证据：`runs/diffusion/SGC_DIFFUSION_SEARCH_PRE_D3.json`、
> `runs/diffusion/SGC_DIFFUSION_SEARCH.json`
> 预注册：`docs/SGC_DIFFUSION_PREREG.md` §4 记录纪律。

## 1. 口径

联想召回台（v2 语料：`V=62 / K=18 / GROUP=12 / DELAY=6`、
`ASSOC=rng(20261229).permutation(18)`），冻结混合器 + 闭式多类 ridge
读出头的**机制对照**，不是端到端梯度真训；单 seed=3、
`n_train=12 / n_eval=18`、只在 TRIG 位置预测关联 target。
扩散臂把 target 位置替换为 `[M]` 后 T 步迭代精修，避免双向核偷看答案。
均匀基线 `log2(62)=5.954`。

任务相关旋钮在联想召回台上**单变量扫**，不直接抄真实语料台的旋钮；
`sgc_blend`、`local_read_*`、`pole_bank_gain` 历史上均已被证伪
（低通平滑会糊掉稀疏精确保留的绑定），本台的 `hash_gain / pole_gain /
local_gain` 是扩散臂重新定义的注入增益，同名不同物，如实登记。
状态字节恒 `8192`（两路复数一阶递推态 `2×(2·M·D)` fp64），与 L 无关。

## 2. 单变量全档（20 档 × 2 代）

| 旋钮 | 值 | PRE_D3 bpc | FINAL bpc | FINAL us/tok |
|---|---|---|---|---|
| carry | 0.0 | 5.9237 | 5.9237 | 1256.0 |
| carry | 0.5 | 5.9237 | 5.9063 | 1346.0 |
| carry | 0.9 | 5.9237 | 5.9025 | 1228.7 |
| carry | 1.0 | 5.9237 | 5.9063 | 1173.3 |
| steps | 4 | 5.9204 | 5.9117 | 576.5 |
| steps | 8 | 5.9237 | 5.9025 | 1302.3 |
| steps | 16 | 5.8985 | 5.9129 | 3228.0 |
| remask | False | 5.9237 | 5.9025 | 1675.4 |
| remask | True | 5.9264 | 5.9013 | 1692.9 |
| hash_gain | 0.0 | 5.9244 | 5.9232 | 1663.9 |
| hash_gain | 0.5 | 5.9214 | 5.9457 | 1655.0 |
| hash_gain | 1.0 | 5.9237 | 5.9025 | 1531.2 |
| hash_gain | 2.0 | 5.9104 | 5.9097 | 1485.5 |
| pole_gain | 0.0 | 5.9163 | 5.9177 | 1434.5 |
| pole_gain | 0.5 | 5.9245 | 5.9157 | 1509.7 |
| pole_gain | 1.0 | 5.9237 | 5.9025 | 1596.4 |
| local_gain | 0.0 | 5.8957 | 5.9127 | 1587.7 |
| local_gain | 0.5 | 5.9114 | 5.9041 | 1418.8 |
| local_gain | 1.0 | 5.9237 | 5.9025 | 1551.3 |
| local_gain | 2.0 | 5.9059 | 5.9094 | 1443.9 |

## 3. 如实登记的观察（不是质量宣称）

1. **修正生效的证据**：PRE_D3 的 `carry` 四档完全同值（5.9237），说明谱态
   跨步复用当时是死构造；FINAL 的 `carry` 四档出现 5.9237→5.9025 的分离，
   说明 D3 现在确实进入读出。修正内容见 `scripts/diffusion_sgc_numpy.py`
   的 `free_response` 与稀疏 `iir_increment`；线性可加性由
   `docs/SGC_DIFFUSION_DUALITY.json` 的 `carry_additivity` 逐 L 复算
   （最大 6.164e-13）。
2. **全档都贴着均匀基线**：20 档 bpc 落在 5.8985~5.9457，离
   `log2(62)=5.954` 极近，本单 seed 小预算配置**没有分辨力**，
   不据此挑档、不改判据。
3. **代价如实登记**：`steps` 从 4→16 时 us/tok 从 576.5→3228.0，
   与"读出 O(T·L)、状态与 T 线性"一致；扩散路径的算力代价不是免费升级。
4. **remask 是独立 opt-in 轴**：两代都未进主干，此处仅登记其单变量效应；
   `insert / delete` 破坏 IIR 位置对齐，明确退役。
5. `carry=0.9` 为设计缺省值（谱态跨步复用新假设，未验证），
   FINAL 下相对 `carry=0.0` 有 ~0.021 bpc 的位移，但**不写进宣称表**，
   也不参与 PASS 判定。

## 4. 边界

- tiny 合成联想探针 / 单 seed / 冻结混合器机制对照；不进 200M 主表、
  不与既有各台冲抵、不改 LM 主表 `DENIED`、§9 不撤销。
- CPU 纯 numpy，`us/tok` 受并行任务负载影响，只作同批相对比较，
  不作跨环境性能宣称。
- 台 C 端到端真训等预算仲裁、规模化、`MMLU / FLORES / XTREME`
  全部 `NOT_EXECUTED`。
