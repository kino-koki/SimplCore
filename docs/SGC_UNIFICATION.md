# 统一 SGC 收口登记

> 依据 `NAMING_POLICY.md` §6（统一名 SGC、禁止后缀与标识）。
> 本文件是**登记**，不是新实现：不删任何文件、不建并行版本目录、
> 不改缺省行为、不改写历史资产。

## 1. 唯一名

架构主线只有一个语义名：**`SGC`**。
无注意力；序列混合交给阻尼振荡基的因果卷积（训练 FFT / 推理 O(1) IIR
流式）；状态为 LTI 谱态 + 冻结哈希寻址定容表；与上下文长度无关。

`registry.py` 的主名 `sgc` 与 `_build_sgc` 是**唯一入口**。
统一实现集中在 `simplcore/core/arch/sgc_omni.py`（历史文件名，按 §3.3
只读保留，不作为新名使用）；显式开关打开时，`_build_sgc`、
`_build_sgc_h_long`、`_build_hash_sgc` 等所有历史路径**都指向这一份**
`_build_sgc_omni`，不再让别名各自构造平行状态。

## 2. 旧块并入映射

| 旧 sgc 时代块（只读兼容别名） | 并入后 | 缺省 |
|---|---|---|
| `sgc.py` / `SpectralGlobalConv` | `SGC`（主名 sgc） | 逐位不变 |
| `sgc_u.py` / `UnifiedSGC` | `SGC` 的可选旋钮 | 逐位不变 |
| `sgc_uh.py` / `UnifiedHashSGC` | `SGC` | 逐位不变 |
| `hsgc.py` / `HashAddressedSGC` | `SGC` | 逐位不变 |
| `sgc_h_long.py` / `LongContextHashSGC` | `SGC` | 逐位不变 |
| `sgc_expanded.py` / `ExpandedSGC` | `SGC` 扩维旋钮 | 逐位不变 |
| `sgc_pole_expand.py` / `PoleExpandedSGC` / `PoleRecallSGC` | `SGC` 极点旋钮 | 逐位不变 |
| `sgc_spectral_ssm.py` | `SGC` 谱态对照 | 逐位不变 |
| `sgc_diffusion.py` | `SGC` 扩散 opt-in | 默认 False |
| `sgc_omni.py` | **`SGC` 统一实现所在文件** | 显式开关启用 |

配置侧既有字段名 `sgc_omni_enabled` / `sgc_diffusion_enabled` /
`sgc_u_*` / `sgc_h_long_enabled` 属**历史兼容设施**，按 §6.2 不受禁令
约束，但**不得新增同类带后缀字段**。

## 3. 禁令落地

- 新产物名、新类名、新模块名、新文档标题、新章节标题**不得**给 `SGC`
  加任何后缀或标识；以后命名也不许以加后缀的方式表达能力线、档位、
  轮次或实验分支。
- 新增能力一律「可选字段 + 默认关闭 + 懒导入」融入既有门面（§4）。
- 既有公共 API、旧平铺路径、`state_dict()` 既有键全部保留；
  加载旧快照用 `.get()` 容错；新增键用追加。

## 4. 与最优性的关系（必须随收口一起读）

命名收口**不改变算子、状态族、判据或缺省行为**，因此不改变任何
既有最优性结论：

- V7 信息论下界 `NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY`
  （B_min = N·D·log2(2R/ε)/8 = 1514.8 B > 1152 B）仍成立；
- V8 的 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 仍成立；
- V9/V10/V11 的恒等杠杆是 `scripts/` 下的独立可选研究实现，
  **未接入** `registry` / 实际推理入口；接入须另开一轮并产物前预注册；
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`。

「全局最优」在**固定嵌入表 + 冻结探针 + 冻结校验门 + 19 阶显式谱态**
这一族内已达（10M 同口径台上状态最小、时间最省、质量逐位不劣）；
跨族全局最优受上述下界与未执行真训约束，不做无证据宣称。
