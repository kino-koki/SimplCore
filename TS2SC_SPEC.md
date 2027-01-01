# TS2SC / A2.0 迁移规格（Transformer → SimplCore）

> **【主干收敛注记 · 2026-12-15】本文为历史交付 / 设计 / 审计台账，正文数字与结论
> 逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` / ``sgc-h``
> （另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` / ``sgc-bind`` /
> ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK / ``path_gate``
> 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``（兼容层按要求直接删除）。
> 唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``；本文"已落地 / 建议 /
> 本轮"等表述一律按**当时状态**读。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> **更正**：本文件 v0.4 版把 TS2SC 定义为"纯解析、零梯度"，并据此断言
> 首次前向即会说话。该断言已被上游
> [`kino-koki/TS2SC`](https://github.com/kino-koki/TS2SC) 的实测推翻，
> 现按 A2.0 五阶段重写。详见 [A2.0_ALIGNMENT.md](A2.0_ALIGNMENT.md)。

## 0. 定义与阶段划分

A2.0 把迁移分成五个阶段，**①② 无梯度、③ 必须有梯度**：

```
①②  SimplCore_init = F(teacher_tensors)          F 只含代数运算
③    SimplCore      = argmin_mixer L(真实激活)      只更新 mixer (13.4%)
④    usable         = capability_tests(SimplCore)   T5 会说话为决定性判据
⑤    SimplUnity     = 多教师融合（预留）
```

上游实测（Qwen3-0.6B）：逐位保留 99.84% 权重、FFN 余弦 1.0000，
但**裸迁移端到端余弦约 0.057**（mixer 0.1024）。
真实激活蒸馏 195 步后 mixer 余弦 0.6659 且仍在上升。

因此：

- ①② 严格排除 loss / 梯度 / optimizer / 数据集 / teacher-forward 拟合；
- **③ 明确包含 loss、梯度、Adam、真实文本激活缓存、可续跑训练**；
- `convert` 产物一律标 `bare_migration=True, usable_model=False,
  requires_activation_distill=True`，不得被当作成品。

## 1. 与上游资产的对应

上游仓库文件清单中的 `ts2sc_numpy_migrate.py`、`ts2sc_final.py`、
`TS2SC_权重与迁移包.zip`、`TS2SC_完整代码包.zip`、`拉全量_qwen3.py`、
`权重完整清单_元数据.json`、`TS2SC_QWEN3_VERIFY.md`、`ts2sc_verify.py`、
`ts2sc_results/`、`ts2sc_vl47/` 体现的是同一条路线：**拉取全量教师权重 →
numpy 层做确定性映射 → 生成可加载权重 → 静态验证**。

本实现保留该路线的全部语义，并把其中"注意力张量怎么处理"这一环补全为
可解释的谱映射（见 §3）。若上游 `ts2sc_final.py` 有不同拟合公式，替换
`migrate/ts2sc.py::extract_poles()` / `writeback_operator()` 即可，接口不变。

## 2. 张量清单（全量，不静默丢弃）

| 类别 | 处理 | 审计键 |
|---|---|---|
| `model.embed_tokens.weight` | 原样复制 | accepted |
| `model.norm.weight` | 原样复制 | accepted |
| `lm_head.weight`（untied 时） | 原样复制 | accepted |
| `layers.i.input_layernorm.weight` | 原样复制 | accepted |
| `layers.i.post_attention_layernorm.weight` | 原样复制 | accepted |
| `layers.i.mlp.gate.weight` | 原样复制（router） | accepted |
| `layers.i.mlp.experts.j.{gate,up,down}_proj.weight` | 原样复制并堆叠 | accepted |
| `layers.i.mlp.shared_expert.*` | 原样复制 | accepted |
| `layers.i.mlp.shared_expert_gate.weight` | 归一化到 (1,) | accepted |
| `layers.i.self_attn.{q,k,v,o}_proj.weight` | **转换**为 Wq/Wk/Wv/Wo + W_mix/极点 | converted |
| `layers.i.self_attn.{q,k,v,o}_proj.bias` | **保留**为 q/k/v/o_bias | converted |
| `layers.i.self_attn.{q,k,v}_norm.weight` | **保留**为 q_rms/k_rms | converted |
| `rotary_emb.*` / `inv_freq` / mask / position_ids | 登记后丢弃 | dropped |
| 其它 | **硬错误**，绝不静默忽略 | unknown |

`dest_shape()` 对每一条 accepted 做形状校验；形状不符直接进
`shape_mismatch` 并中止。`embed.weight` / `final_norm.weight` 缺失同样中止。

## 3. 三步代数

### 3.1 QKV → CAMM（GQA 折叠）

设 `n_q` 个 query 头、`n_kv` 个 kv 头、`hd = head_dim`、`g = n_q/n_kv`：

```
Wq = mean_group(q_proj.reshape(n_kv, g, hd, D))      [n_kv*hd, D]
Wk = k_proj                                          [n_kv*hd, D]
Wv = v_proj                                          [n_kv*hd, D]
Wo = mean_group(o_proj.reshape(D, n_kv, g, hd))      [D, n_kv*hd]
q_bias / k_bias / v_bias / o_bias                    逐项保留
q_rms / k_rms = 教师 q_norm / k_norm
```

`proj_reduce="full"` 时不做折叠，`Wv` 按 group 重复展开，保留全部 `n_q` 头。

CAMM-Exact 的逐头打分：

```
logits[n,h] = (q_h · k_h) / sqrt(hd)
w[:,h]      = softmax_n(logits[:,h])
out         = Wo @ concat_h( Σ_n w[n,h] · v[n,h] ) + o_bias
```

`mem_full_block_scan=True`（`precision="exact"`）时候选集 = 全部因果历史，
与教师注意力**同一评分函数、同一套权重、同一 softmax**（差 RoPE）。

### 3.2 ATTN → SPECTRAL（TS2SC 新增）

```
B = Wo @ Wv              [D,D]     值写回残差
S = Wv @ Wo              [dv,dv]   与 B 非零谱相同，dv=n_kv*hd ≪ D
Sn = S / ||S||_F
λ, U = eig(Sn)

r_k = clip(|λ_k|^(1/τ), r_min, r_max)      0<r_min≤r_max<1，保证稳定
w_k = |arg λ_k|；实根按 2π(k+1)/(K+1) 确定性铺频
c_k = normalize(Wo @ Re(U_k))ᵀ · gain_scale          [K,D]
z_k = 0.55·cos(arg λ_k + φ)                          零点/相位
W_mix = (B / ||B||_F) · mix_scale                      [D,D]
```

双二阶滤波器传递函数：

```
H_k(z) = c_k (1 - z_k z⁻¹) / (1 + 2 r_k cos(w_k) z⁻¹ + r_k² z⁻²)
```

同一算子有两种数值等价实现：FFT `O(L log L)`（训练/批量）与 4K·C 个标量状态的
严格因果递归（流式）。`r<1` 由配置校验强制保证，不会发散。

**关键点**：极点与 W_mix 都由教师权重解析得出，迁移完第一次前向就有信息，
不依赖任何后续训练。

### 3.3 LOOP（解析门）

```
ρ = max |λ(Sn)|
g_r = clip(ts2sc_loop_gate / (1+ρ)^r, 1e-4, 1-1e-4)      r = 1..R-1
round_0_gate ≡ 1.0
x ← x + g_r · (F(x) - x)
```

`g_r < 1` 使循环为收缩映射。`cycle` 折叠用 `first / mean / last` 确定性归约
合并教师层，仍属代数变换（`fold_only=True`）。

## 4. 兼容性论证

1. 非注意力路径全部张量原样复制；
2. round-0 循环 = 教师路径（gate 恒 1）；
3. 注意力输出由**同一套 q/k/v/o + 同一评分函数 + 同一 softmax** 的 CAMM-Exact 替代；
4. 新增量（谱 mixer、额外 loop 轮、额外 hop、copy 通道）默认以门控方式叠加，
   `copy_scale=0` 保证不改动词表 logits 语义；
5. 使用教师原版 tokenizer 与 chat template（`generation.py`），
   `<|im_start|>` / `<|im_end|>` 与停止集合一致。

⇒ 迁移产物是一个**装好 86.6% 真知识、且内容路由已精确复现的初始化**，
但按 A2.0 实测它**仍不是可用模型**。必须完成阶段③真实激活蒸馏，
并由阶段④ T5 判定后才能称为"会说话的 SimplCore 模型"。

## 5. 便宜性账本

```
主干 FFT          O(L log L)
exact 读计算      O(L² · n_kv · hd)       教师 O(L² · n_q · hd)，省 group 倍
balanced 检索     O(L · k · B · d_key)    单 token 与 L 无关
流式主干状态      4·K·C 标量 / 层         与 L 无关（O(1) 只指这一项）
检索状态          L·(d_key+d_value) / 层
教师 KV cache     L·2·n_kv·hd / 层       ← 不是 2·hidden_size
```

> **v0.5 更正**：教师 KV 按 `2·n_kv·head_dim` 计，不是 `2·hidden_size`。
> `group_mean` 时检索状态与教师 KV **等大**；`full`（0.6B 基线默认）
> 是 **2×**。精确检索必然付 O(L) 状态，这是用纯度换精度的真实代价。
> 恢复成本优势需 `group_mean` + `mem_quantize="int8"` + `mem_offload=True`
> + `balanced`；本轮基线先不启用，等 T5 通过再切。

无位置嵌入表、无 max_len、无 KV cache 字段、无全序列 hidden-size QKᵀ。
`config.validate()` 在配置边界拒绝任何破坏该账本的字段；
`cost_report()` 在 `state_ratio_vs_teacher_kv > 1` 时直接输出
`cheapness_warning`。

## 6. 阶段③ 真实激活蒸馏（训练）

```
cache:  真实文本 → 一次 teacher forward → hook 每层 self_attn
        mixer_in         = ln1 之后 hidden  [B,L,D]
        teacher_attn_out = attention 输出   [B,L,D]
        ids              = token ids       [B,L]
        （禁止高斯/合成输入，上游 §03 明确指出）

train:  retrieval_out = 冻结的 CAMM-Exact 输出（教师内容路由）
        target        = teacher_attn_out − retrieval_out     [mode=residual]
        loss          = 1 − cosine(mixer(mixer_in), target) + λ·MSE
        report        = cosine(mixer + retrieval_out, teacher_attn_out)
        优化器        Adam，只更新 {r,w,c,z,W_mix}
        冻结          embed / norm / FFN / router / lm_head / 全部检索投影
        续跑          每层 layer_XXX.npz + distill_state.json
        分片          load_layer_params / update_layer_shard，35B 不全量驻留
```

`mode="direct"` 复刻上游原口径（mixer 直接拟合 attention）用于消融对照。

## 7. 阶段④ 能力验证

| 测试 | 判据 |
|---|---|
| T1 流式/并行对偶 | `max\|Δ\| < 4e-5`（上游真权重 1.01e-06） |
| T2 O(1) 状态 | 不同 L 下 state bytes 恒定 |
| T3 长度外推 | 超出拟合长度仍输出有限 logits |
| T4 权重保真 | 逐位复制张量可审计；FFN 余弦期望 1.0000 |
| **T5 会说话** | 多语言提示下生成连贯文本，低重复、无特殊符泄漏 |
| T5b 逐字指向 | key→value 探针（可选，不计入 required） |

`capability_report.json` 的 `usable` 只由 required 项决定；T5 未过必须回到
③ 加大步数重跑（可续跑）。

## 8. 云 GPU 交付边界

本仓库本地只做**代码与静态编译自检**，不执行训练、不执行精度评测。
`ts2sc_verify.py` 只审计阶段①②（覆盖率 / 形状 / 极点稳定性 / 纯度 /
成本账本）。阶段③④ 的全部执行都在云端 `scripts/cloud_run.sh` 中完成。
**最终交付判据是 T5，不是任何一份转换报告。**
