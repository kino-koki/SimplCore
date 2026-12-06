# SimplCore v0.5 — A2.0 全栈 TS2SC 迁移

代码位置：<https://github.com/kino-koki/SimplCore/tree/a2-qwen3-06b>
（基于 `main` 新建的分支，`main` 的 105 commits 与上游文件未改动）

```bash
git clone -b a2-qwen3-06b https://github.com/kino-koki/SimplCore.git simplcore_reforged
cd simplcore_reforged && pip install -e .
```

目标：**真正做出来一个会说话、功能正常的 SimplCore 模型**。
上游 [`kino-koki/TS2SC`](https://github.com/kino-koki/TS2SC) 的 A2.0 协议是
唯一可信的路线，本仓库按它实现完整五阶段。

> 🎯 **当前范围：只测 Qwen3-0.6B（dense 全注意力）**。
> 它是上游 A2.0 的实测基线（0.6646B），无 MoE 路由、无稀疏专家，
> 是最好迁移的一个。MoE / Qwen4 / SimplUnity 一律**先不做**，
> 直到这个基线通过阶段④ T5 会说话测试。
> 默认 `proj_reduce="full"`（保留全部 16 个 query 头，不做 GQA 折叠）+
> `mem_precision="exact"`（全历史精确检索），把教师等价性拉满再谈省。

> ⚠️ **裸迁移 ≠ 可用模型。** 上游实测：Qwen3-0.6B 裸迁移端到端余弦约
> **0.057**（mixer 0.1024），必须走阶段③真实激活蒸馏（195 步 → 0.6659，
> 仍在上升）才可能说话。`convert` 的输出会显式标记
> `bare_migration=True / usable_model=False`。
>
> 详见 [A2.0_ALIGNMENT.md](A2.0_ALIGNMENT.md) —— 内含对前一版"零梯度即可说话"
> 结论的**撤回与更正**。

---

## 五阶段

| 阶段 | 是否训练 | 实现 |
|---|---|---|
| ① 架构映射（直搬/变换/重组） | ❌ | `migrate/weight_map.py` + `qwen_spec.py` |
| ② 核拟合 Attention→SGC | ❌ | `migrate/ts2sc.py` + `kernel_fit.py` |
| ③ **真实激活蒸馏** | ✅ **必须** | `migrate/activation_distill.py` |
| ④ 能力验证（T1–T5） | 评测 | `migrate/capability.py` |
| ⑤ SimplUnity 多模型融合 | 预留 | `loop_init_plan` 归约钩子 |

③ 只训练 **mixer（13.4%）**，embeddings / norms / FFN / lm_head / 全部检索投影
**冻结**（86.6% 不参与反向），与 A2.0 完全一致。

### 本仓库对 A2.0 §02 结构性失真的修复

上游指出：注意力是**输入相关**算子，SGC 是**输入无关**线性核，核拟合只能
复现平均位置分布。我们把两者拆开：

- **内容路由** → 教师 q/k/v/o（含 bias、q_norm/k_norm）GQA 折叠进 CAMM-Exact，
  用教师自己的 `q·k/√hd` 逐头 softmax 精确复现，无损保存全部历史；
- **位置/平滑** → 才交给 SGC 谱核（极点来自 `eig(Wv@Wo)`）。

所以阶段③默认 `mode="residual"`：冻结 retrieval 输出，mixer 只拟合
`teacher_attn_out − retrieval_out`。这是**假设**，效果由云上实测判定，
代码里不预支数字。

---

## 兼容性：dense 与 MoE 双家族

上游基线是 `LlamaForCausalLM` dense（Qwen3-0.6B/1.7B、MiniCPM5-1B、
LLaMA、Mistral、TinyLlama），目标是 **Qwen4-35B-A3B 稀疏 MoE**。两条都通：

- 维度全部从**真实 `config.json`** 推导，`architectures` + `num_experts*`
  推断 `model_family`，不靠名字猜；
- dense FFN → 单专家 `E=1`，**不生成 router**，`moe_forward` 走逐位直通；
  FFN / embed / norm / lm_head 逐元素复制（对应上游 FFN 余弦 1.0000）；
- `qwen4-35b-a3b` 预设标 `provisional=True`，只作兜底。

另修了一处真实 bug：教师 `q_proj` 吃的是 **ln1 之后**的 hidden，
Wq/Wk/Wv 既是那些投影，retrieval 就必须吃同一个 `h`（批量与流式已同步）。

---

## 便宜性（如实账本，v0.5 已更正）

```
主干 FFT            O(L log L)   +   O(1) 递归状态（4·K·C 标量/层）
exact 读计算        O(L² · n_kv · hd)，教师是 O(L² · n_q · hd) → 省 group 倍
balanced 检索       单 token 读成本与 L 无关（分层 IVF）
检索状态            L·(d_key+d_value) / 层
教师 KV cache       L·2·n_kv·hd / 层     ← 不是 2·hidden_size
```

> ⚠️ **更正**：之前拿 `2·hidden_size` 当教师 KV 分母，把优势夸大了
> n_q/n_kv 倍。真实情况：`group_mean` 下我们的检索状态**和教师 KV 一样大**，
> `full`（本轮 0.6B 基线默认）是 **2×**。精确检索的代价就是 O(L) 状态，
> "O(1)" 只属于谱主干。这是"用纯度换精度"的真实账单，不藏。
>
> 拿回成本优势的开关：`proj_reduce="group_mean"` + `mem_quantize="int8"`
> （冷块 4× 字节压缩）+ `mem_offload=True`（GPU 只驻留热块）+
> `mem_precision="balanced"`。**当前 0.6B 基线先不打开**：先把教师等价性
> 和 T5 会说话跑通，成本是 T5 过了之后的下一轮。

无位置表、无 max_len、无 RoPE 表、无全序列 hidden-size QKᵀ。
`python -m simplcore cost --L 2048 --target qwen3-0.6b` 会直接打印
`state_ratio_vs_teacher_kv` 和 `cheapness_warning`。

---

## 云端 GPU 执行（等开机）

**本轮只跑 Qwen3-0.6B 全注意力基线**，一条命令：

```bash
OUT=/mnt/out/sc06b \
REPO=/opt/simplcore_reforged \
CORPUS=/mnt/data/real_corpus.txt \
bash scripts/cloud_run.sh
```

`cloud_run.sh` 默认 `CKPT=/mnt/models/Qwen3-0.6B`、`PRECISION=exact`、
`PROJ_REDUCE=full`、`LOOP_R=1`、`STEPS=400`，全部可用环境变量覆盖。
脚本会检查 `config.json` 是否存在，缺权重直接报错退出。

或逐步：

```bash
python -m simplcore doctor
python -m simplcore preflight --teacher $CKPT --out $OUT
python -m simplcore convert  --teacher $CKPT --out $OUT --dry-run
python -m simplcore convert  --teacher $CKPT --out $OUT \
    --full-q --loop-mode additive --loop-recurrence 1 \
    --precision exact --progress $OUT/progress.json
python -m simplcore verify    --out $OUT          # ①② 静态审计
python -m simplcore cache     --teacher $CKPT --out $OUT   # ③ 真实激活
python -m simplcore distill   --out $OUT --steps 400       # ③ 训练 mixer
python -m simplcore eval      --out $OUT                   # ③ 余弦报告
python -m simplcore capability --out $OUT                  # ④ 五项测试
python -m simplcore chat      --out $OUT --prompt '用一句话介绍你自己'
```

**判据**：`capability_report.json` 的 `usable == true`，其中
**T5 coherent speech** 是决定性测试。T1 对偶（阈值 4e-5）/ T2 O(1) 状态 /
T3 长度外推 / T4 权重保真只证明 SGC 特性没退化。

`cloud_run.sh` 不含任何凭据。SSH 凭据只在会话内用于执行，不写入仓库、
不写进产物、不回显。

## 上传代码到 GitHub

`scripts/upload_github.py` 走 REST API，token **只从 `GH_TOKEN` 环境变量读**，
不写磁盘、不打印、不进 URL、不进 git config、不进任何产物：

```bash
# 离线演练：不联网、不需要 token
python scripts/upload_github.py --dry-run --dir .

export GH_TOKEN='...'      # 用环境变量或密钥管理器，别贴在命令行里
python scripts/upload_github.py \
    --repo OWNER/REPO --dir . --branch main --create --private
```

> ⚠️ **任何在聊天里明文贴出的 PAT 都应按"已泄露"处理**，用完后立刻到
> <https://github.com/settings/tokens> 撤销，换成只授权单个仓库的
> fine-grained token。本仓库不含任何凭据值，建议用任意密钥扫描工具自查。

---

## 35B 工程细节

- `convert` 分片流式读取 + `--progress` 断点续传，全量权重不驻留内存；
- 阶段③ `load_layer_params()` 只加载该层的 1–2 个分片，
  `update_layer_shard()` 只原地重写含该层 mixer 的分片；
- 未知张量 / 形状不符 / 关键张量缺失 = 硬错误，绝不静默忽略；
- 教师原版 tokenizer + Qwen chat template + `<|im_end|>` 停止集合。

## 诚实的边界

- **numpy oracle 是冻结数值规格，不是 35B 的高性能实现。**
  `modeling_simplcore.py` 是 GPU 后端替换点：保持同一份 `params`/`cfg`，
  换掉 `forward`/`step` 即可，其余代码不动。
- 上游 `docs/02` / `A2.0协议.md` 原文在本环境取不到（GitHub 内容审核）。
  阶段②公式是本仓库的 `eig(Wv@Wo)` 实现，`kernel_fit.py::fit_kernel`
  是唯一替换点；docs/04 五项测试按 README 上下文实现为 T1–T5。
- `exact` 读代价是 `O(L²·d_key)`，`balanced` 的 Recall/cost 曲线要云上测，
  代码不编数字。

---

文档：[A2.0_ALIGNMENT.md](A2.0_ALIGNMENT.md)（对齐与更正） ·
[TS2SC_SPEC.md](TS2SC_SPEC.md)（张量级规格）

License: Apache-2.0（与上游一致）
