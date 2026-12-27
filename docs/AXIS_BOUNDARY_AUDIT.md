# 轴边界审计：本机（纯 numpy / 2 vCPU）可攻轴已收敛

> 承接 `docs/SPECTRAL_KERNEL_FUSION.md` 与 `docs/SPECTRAL_KERNEL_FUSION_ARBITRATION.json`。
> 判据口径沿用仓库纪律：产物前固定、全档如实登记、不挑档、不冲抵旧台。
> 本文件只登记**负面结果与边界**，不产生新的质量宣称。

## 0. 结论

补攻两条此前空白的轴（LTI 关联扫描、基组规模 M），**全部判负**；真机协议的
本机可核验部分 `21/21 PASS`。综合结论：**在纯 numpy 参考实现里，「每步成本」
与「同步数质量」两堵墙都已被 BLAS 常数与 LTI 表达力锁死，本机没有可攻破的
新轴**。继续开 tiny 旋钮台的期望收益接近零；下一关必须是 GPU / 真机。

---

## 1. 真机协议的本机可核验部分

`python3 scripts/run_icml_experiment.py --check` → **21/21 PASS**：
配方 YAML 合法 `total=199.53M`、10h 单卡 20× `coverage=177.8%`、
步数 `budget=6768` 与 `cfg=6800` 自洽、三臂命令参数均被 CLI 接受、
严格串联顺序与三臂同 seeds、编排器自身无 torch 依赖。

**这不是训练读数**：`docs/ICML_EXECUTION.json` 仍不存在，
`docs/ICML_FINDINGS.md` 仍 `NOT_EXECUTED`，G1~G6 全部未执行。
本环境无 GPU/torch，静态自证不得用于任何质量或吞吐宣称。

---

## 2. 轴 E：LTI 关联扫描（B6 的镜像空白）—— 判负

**空白核查**：轴 7 给 Mamba 补了 Hillis-Steele associative scan
（`mamba_parallel_scan`，α_t 输入依赖 ⇒ LTV），但全仓 `associative /
hillis / parallel_scan` 的引用只在 mamba 侧；**从未给 SGC 补对称实现**。
`docs/FASTPATH_BENCH.md` 把这条不对称登记为 B6「实现机会对称、收益不对称」。

**数学**：SGC 的二阶 IIR 是 LTV scan 的 **LTI 特例**——
状态 `s_n = [y_n, y_{n-1}]`，`s_n = A s_{n-1} + [u_n, 0]`，
`A = [[a,b],[1,0]]`，`a=2ρcosθ`、`b=−ρ²` 与 t 无关 ⇒
`A^k = [[h_k, b·h_{k−1}], [h_{k−1}, b·h_{k−2}]]` 有解析闭式
（`h_n = ρⁿ sin((n+1)θ)/sinθ`，与 `_iir_kernel_analytic` 同源），
**与 n 无关、可预计算**。组合步 `q^{(2k)}_n = q^{(k)}_n + A^k q^{(k)}_{n−k}`
只需标量乘加；无 O(L²) Toeplitz matmul、无复数 FFT、无 M 份 U 复制。
实极点基组同理是一阶 LTI scan（`ρ^k` 常数）。
核仍时不变 ⇒ LTI / O(1) 状态 / 纯度不破，零新增参数。

复现：`python3 scripts/lti_scan_probe.py`（轴 G 见 §3b）

| 实现 | 前向与梯度对偶（vs Toeplitz） | 前向壁钟 | 相对 Toeplitz |
|---|---|---|---|
| `_toeplitz_conv`（落地融合版） | 参考 | 0.00606–0.00638 s | 1× |
| LTI scan（einsum 4 维状态） | 9.992e-16 | 0.225–0.243 s | **慢约 38×** |
| LTI scan（拆状态维、纯切片乘加） | 9.992e-16 | 0.016–0.021 s | **慢 2.5–3.4×** |

两种实现对偶均通过（同一算子），优化版已排除 `einsum` / 4 维张量的实现偷懒。
**判定 `DENIED`**：理论渐近优（O(L·M·log L) vs O(M·Q·L²)），但 numpy 下
`log L` 轮 Python 循环 + 小数组逐元素开销压不过高度优化的 BLAS `matmul`。
与轴 7 的 SGC FFT 路径、B6 的复数算子不融合**同因**；也与
`docs/FASTPATH_BENCH.md` §3「单层 mixer 基准 ≠ 端到端壁钟」互相印证。

**这条负面结果补上了 B6 的镜像**：仓库没给 SGC 补 parallel scan 不是偏袒或
遗漏，补了（哪怕是 A^k 解析、比 Mamba LTV 更便宜的 LTI 版）在本机也更慢。
`README §1`「训练走 FFT」与 O(1) 常数优势的兑现仍需 GPU / 优化内核。

---

## 3. 轴 F：基组规模 M（零新增参数的解析展开）—— 判负

**空白核查**：全仓 `M = 8` 硬编码（`make_params` / `_balanced_coef` /
`_rho_logit_bias` / `_mix_sgc_fft` / `mix_sgc`），**基的个数从未被当作可调轴**。
`sgc_rho_ladder` 只重排这 8 个 ρ 的时间常数，`sgc_pole_expand` 只扩实极点
基组，两者都不动阻尼振荡基的个数。`coef` 把 M 个基状态压缩成 1 个 d 维
向量 ⇒ 存在「基组分辨率」这一未攻的表达力维度，正对「墙 2」。

**零新增参数实现**：M_eff 个 ρ 由 8 个可训练 `logit_rho` 经**常数插值矩阵**
`I (M_eff,8)` 线性展开 ⇒ 仍是 ρ 的函数、梯度完整回传；θ 由原 8 点常数插值
（不训）。参数账逐位一致（B2 的 32 个 sgc 专属标量不变）、LTI / O(1) 状态 /
纯度 / 双形式对偶不破、无 QKV-softmax 打分、无跨槽归一化。
`M_eff=8` 时前向与梯度**逐位回到落地融合版**（`fwd=0.0 / grad_rel=0.0`）。

复现：`python3 scripts/bases_scale_probe.py`（同步数 200 步探路，seed=3、
lr=3e-3、全档如实登记）

| M_eff | bpc128 | 200 步 wall | 每步 | 相对 M=8 |
|---|---|---|---|---|
| 8（基线） | 3.3076 | 11.97 s | 0.05987 s | — |
| 16 | **3.2963** | 21.27 s | 0.10635 s | 质量 −0.0113，成本 **1.78×** |
| 32 | 3.2981 | 50.84 s | 0.25420 s | 质量 −0.0095，成本 **4.25×** |
| 64 | — | — | — | **OOM 未完成**，如实登记不判正负 |

**判定 `DENIED`**：同步数下最好只降 0.0113 bpc，而每步成本涨 1.78×；
同算力口径下步数会被压到约 112 步（M=16）/ 47 步（M=32），
成本增幅远超质量收益 ⇒ 必然大幅判负。基组规模不是墙 2 的突破口。
M=64 因本机内存受限被 kill（与仓库已登记的 `d=128` 档 OOM 同类），
不补数、不猜测。

---

## 3b. 补记：轴 G 核动态优化卫生（见 `docs/KERNEL_DYNAMICS_AUDIT.md`）

上版结论「墙 2 需机制级创新」留了一个未验证的替代解释：README 登记
「ρ 仍被优化器拉回 0.89~0.91」，可能不是表达力差而是**优化器缺陷**。
后续补攻 `sgc_kernel_lr_scale` × `sgc_rho_ladder` 15 档网格 + 冻结 32 个
核标量的独立 seeds 3/4/5 正式复核（`DENIED`，K1=False/K2True）：

- 冻结确实完整保留了几何时间常数阶梯（ρ 0.500..0.999）⇒ 诊断前半段成立；
- 但保留阶梯后质量**更差**（3.3458 vs 3.3076），lr 越大拉回越彻底反而越好
  ⇒ 拉回 0.9 是**正确适应，不是 bug**；`sgc_rho_ladder` 失败机制精确化为
  「阶梯本身不适合，优化器在撤销它」；
- 核标量对质量影响仅 0.0008–0.0033 bpc（正式复核 equal_budget
  +0.0033 CI [+0.0017,+0.0048]、equal_steps −0.0001 跨 0），
  比同算力 +0.4003 bpc 小两个数量级 ⇒ **B2 的 32 个标量不构成实质偏袒**，
  但原始口径「如实登记、不宣称消除」不变，也不冲抵跨臂结论。

⇒ **墙 2 的优化动态解释被排除**，本文件的 LTI 表达力诊断保持成立；
本机共补攻 3 条空白轴（轴 E / F / G），全部判负，轴空间收敛判断不变。

---

## 4. 两堵墙的最终本机诊断

| 墙 | 定量 | 本轮攻轴结果 |
|---|---|---|
| 墙 1 · 每步成本 | 融合后 sgc 0.0691 s vs mamba 0.0324 s（2.13×） | 轴 E 想用 LTI scan 替掉 Toeplitz BLAS ⇒ 慢 2.5–3.4×；轴 F 增大 M 直接涨 1.78–4.25×。**两条都反向** |
| 墙 2 · 同步数质量 | 826 步对 826 步 +0.1008 bpc；正式台 `equal_steps/sgc−mamba` +0.0974 CI [+0.0860,+0.1085] | 轴 F 增大基组分辨率只换来 0.0113 bpc ⇒ 瓶颈不在基的个数，在 LTI 固定基组相对 LTV 输入依赖状态转移的表达力差 |

⇒ 「便宜 + 高效 + 超 Mamba / transformer」在本机口径下未成立，且**不是
漏了某个旋钮**。融合轴（已落地）是本机唯一成立的实现级收益：同算力
`sgc−mamba` 从 +0.6565 收窄到 +0.4003（−39%，`DENIED`），
`sgc−transformer` −0.0291 CI 全负、67/108 赢（显著反超）。

---

## 5. 下一关（本机之外）

1. **跑真机协议**：`python scripts/run_icml_experiment.py --execute`（三阶段严格
   串联，任一非 0 即停）；先 `--dry-run` 实测吞吐回填 `--mfu`，再 `--report`
   把 `ICML_FINDINGS.md` 从 `NOT_EXECUTED` 变成有出处的一行结果。
2. **把 GPU 开关接进配置/注册表**：`docs/FASTPATH_BENCH.md` §3 明确写了
   `fast_proj` / `compile_forward` 未接进 `SimplCoreConfig` / `registry._build_*`，
   `equal_budget` 真训臂没打开；CPU 侧 `compile` 对复数算子不融合。
   接上并做预注册 fastpath 同算力臂，才是 §1「训练走 FFT」的实证落点。
3. **墙 2 需要机制级创新，不是旋钮**：若要动 LTI 纯度，须先写清楚允许放弃
   哪些性质、哪些不允许；否则会退回仓库已退役的归一化路由轴。

---

## 6. 边界

全部读数成立于 tiny 规模（d=64、2 层、L=128、V=62）、`corpus.txt`、
纯 numpy / 2 线程 CPU；单 seed=3、lr=3e-3 的同步数探路，未做多 seed
bootstrap CI（正式台读数见 `SPECTRAL_KERNEL_FUSION_ARBITRATION.json`）。
本机壁钟有 ~10% 负载波动，跨表不得用微基准冲抵端到端。
不进 ICML 200M 主表，不与 `TOTAL_FAIR` / `FASTPATH` / §1.1 机制对照台 /
融合轴正式台互相冲抵；**README §9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。
