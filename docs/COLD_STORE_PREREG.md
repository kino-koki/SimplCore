# 「直到完全的好」预注册判据（冷存元数据攻坚 + isoFLOP 两档规模）

> 承接 `docs/LONGCTX_LM_REPORT.md` §6 与《SimplCore 超越工程档案》§8.4。
> 判据在 `scripts/cold_store_attack.py` 中**产物生成前固定**，产出 JSON 后
> 不得修改判据、不挑档、两档两表三长度各自成立不得冲抵。

## 1. 本轮要验证的假设

档案 §8.4 的**最小充分形态**：`f2` = 冷存（`store.table`）与当前 query 的
最优相似度，是「学会了何时检索」的唯一判别力来源；上轮只实现了「状态-
查询余弦」弱代理，被判为可执行缺口。本轮把**真正的哈希定容表冷存元数据**
接进 SGC，两族实现：

| 族 | 实现 | 依据 |
|---|---|---|
| 读出侧 `sgc_cold_store` | 冻结 LSH 位码硬路由定容表（写键=前驱桶、写值=当前码、insert-if-absent），单槽 gather 得 `f2` 与 `cold_vec`，`ht += β·f2·(cold_vec@W4)` | §8.4 f2 + §5.2 L2 解析读出融合 |
| 注入侧 `sgc_cold_inject` | 同一 `f2` 调制 LTI 谱核注入幅度 `u·(1+βf2)` | §5.2 L2 通道改接注入侧 |

两族全守：冻结投影常数派生（不进参数账）、核系数与 t 无关（LTI）、
状态 O(S·CD) 与 L 无关、严格因果、无 QKV/softmax 打分/跨槽归一化/KV cache、
向量化 prefix-min+gather 与逐步流式表维护**逐位对偶**。

## 2. Winner 选定规则（不挑档）

`--probe` 12 档全列出、1 seed / 200 步 / d64 / seq128 / lr1e-3，只变冷存杠杆：

- 若任一档 **A3 成立**（前缀替换 `excess` 的 CI95 下界 > 0），取其中
  `bpc128` 最小者为 winner；
- 若 **A3 全 False**，取 `bpc128` 最小者为 winner（允许 winner 是 baseline，
  即两族冷存杠杆**全部淘汰**，如实登记）。

选定后写死在脚本 `WINNER`，正式档不得按结果更换。

## 3. isoFLOP 两档规模（档案 §7.4 停止条件）

tiny 台**停止搜配置**，改用两档预算规模做对称仲裁：

- `S1`: sgc 200 步；`S2`: sgc 400 步（同一契约，只放大训练步数）；
- 每档**产物前 20 步探测**固定同算力步数：对手臂按
  `steps_arm = max(STEPS, STEPS × w_sgc20 / w_arm20)` 补齐；
- 三臂串联 `sgc → mamba → transformer`、3 seeds `(0,1,2)`、
  `eval_len ∈ {128,256,512}`、配对 bootstrap `seed=20261217`；
- **lr / 参数账 / 优化器三臂对称不变**（lr=1e-3 全档固定），
  对手臂对称给各自最快实现（`mamba_parallel_scan=True`）；
- 每档两表全列出：`equal_steps`（三臂同 200/400 步）与 `equal_compute`。

## 4. 正式判据（产物前固定，不按结果放宽）

- `C1` 两档 × 三长度，同算力 `sgc_vs_mamba` CI95 **上界 < 0**；
- `C2` 两档 × 三长度，同算力 `sgc_vs_transformer` CI95 上界 < 0；
- `C3` 两档 sgc 上下文敏感度 `excess` 的 CI95 **下界 > 0**（真用到前缀）；
- `C4` 两档 sgc `excess` > mamba（O(1) 状态兑现信息承载）；
- `C5` 两档 `L512/sgc_vs_mamba` 均差 < `L128/sgc_vs_mamba` 均差（长度不恶化）。

CI 上界 < 0 才算赢、下界 > 0 算输、跨 0 记「平」；`gates` 如实登记
true/false，不合并、不冲抵。

## 5. 暂停条件与诚实边界

- 若两族冷存杠杆全被淘汰（winner=baseline），则「档案最小充分形态 f2
  **架构级内化到 LM 读出**」判负；与档案 §8.3「架构内生总线严格劣于系统层
  5 参数门」互相印证，**不**推翻档案在系统层触发门上的结论。
- 若 C1~C5 仍不能全绿，则按档案 §7.4 给出「tiny 不可学 → 需两档以上
  isoFLOP 与真机算力」的如实判定，不继续在 tiny 台搜旋钮。
- tiny 规模（62 字符词表 / d64 / 2 层 / 128 训练窗）；350m/1b/3b 未真训、
  FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- 与两轴攻坚、轴 6/7 公平仲裁、§1.1 冻结+ridge 机制对照、档案 13 档矩阵
  各自成立、不得冲抵；README §9 不撤销；门禁 100% ≠ 整体生产可用度 100%。
