# 立即执行清单（按序，别跳）

> **合并后路径已更新**（2026-12-06）：所有复算脚本在 `scripts/analysis/`，
> 兼容层唯一入口 `compat/attention_compatible_mixer_v2.py`。

## 0. 已在沙盒跑完（无需重做）
- `scripts/analysis/fair_retrieval_probe.py` → 同预算 16 KiB，L=4096/G=16：
  slots 1.000 vs 截断 attention 0.087
- `scripts/analysis/bootstrap_ci.py` → Δ=+0.460 CI95 [0.390, 0.505]（仓库 3-seed）
- `scripts/analysis/trained_mqar_fair.py` → 8 seeds，训练 L=64 外推到 L=4096 不掉点
- `python3 scripts/analysis/verify_all.py` → 全链 PASS

## 1. 仓库内：复活已有实现（不要从零写）
`mixer="sgc-bind"` 已落地产品线：`simplcore/core/arch/bsgc.py`、
`simplcore/core/memory/binding_memory.py`、`simplcore/core/memory/sidecar.py`。
已做三件关键事：**归一化残差流上的绑定、残差形式寻址投影、
硬 FIFO 写入 + 可学锐度 τ**，并过 FFT↔IIR / 因果 / O(1) 定容 / 全链梯度 /
purity 五道守卫。

```bash
cd <仓库根>
python -m simplcore --doctor
python -m pytest simplcore/core/tests/test_bsgc.py -q
python -m simplcore.core.eval.axis_probe --task mqar_g4 --arms sgc,sgc-bind,ts \
  --seeds 0,1,2,3,4 --steps 3000 --batch 8 --n_eval 512 --out mqar_fair.json
python scripts/analysis/run_fair_retrieval.py mqar_fair.json
```

> 云端 `5cb6cfd` 另有 `sgc_multi_scale`（多尺度分层记忆，opt-in）。
> 它修的是尺度选择/字典塌缩/读写耦合，与 `sgc-bind` 的 key→value 精确检索
> **互补不冲突**，见 `docs/retrieval/MERGE_NOTE.md`。

## 2. 接兼容层（Qwen3-1.7B 迁移验证）

⚠️ **不要**用 `compat/legacy/attention_compatible_mixer.py`（v7 初版，
backbone 签名与形状桥都错，已作废）。

唯一入口 `compat/attention_compatible_mixer_v2.py`：

- 类名 `Qwen3SimplCoreAttention(config, backbone, layer_idx)`
- `build_backbone_from_repo(dim, n_slots=128)` **直接实例化仓库已有
  `BindingSpectralConv`**，不另写 mixer
- 形状桥：`q_proj → [B,Hq,S,D] → reshape [B,S,Hq·D] → backbone.forward(x) → o_proj`；
  断言 `Hq·D == hidden_size`（Qwen3-1.7B：16×128=2048）
- `head_dim` **显式读 config**（128），不写 `hidden_size//num_heads`
- GQA `Hq=16/Hkv=8`，`g=Hq//Hkv`；QK-Norm → RoPE 顺序不能反
- packed 权重按 shard_id 拆 `qkv_proj`/`gate_up_proj`；`tie_word_embeddings` 别重复分配
- **能力边界**：backbone 自包含，teacher 的 `k_proj`/`v_proj` 加载但**不参与主干**；
  这是接口兼容/可训练性验证，**不是能力继承**，不作精度证据

```python
from compat.attention_compatible_mixer_v2 import (
    Qwen3SimplCoreAttention, build_backbone_from_repo,
    contract_selfcheck)
bb = build_backbone_from_repo(dim=config.hidden_size)
m = Qwen3SimplCoreAttention(config, bb)
print(contract_selfcheck(config, build_backbone_from_repo))
print(m.delta_sidecar(hidden_states))   # 必须 > 1e-6，否则是假迁移
```

`delta_sidecar()` 把 `mem_gate` 置 `-1e4`（σ≈0，关记忆通道）比较输出，
对应仓库 `verify_arch.py` 的 `delta_sgc` 判据。

## 3. 公平 A/B（决定能不能写「超越」）
- 冻结语料 / 参数偏差 ≤5% / 同 token 预算 / **≥5 seeds** / 配对 bootstrap ≥4000 次
- 三基线：同参 full softmax attention、Mamba2、Gated DeltaNet
- 任务：MQAR；Needle @8K/32K/128K（训练 2K–8K，测 16× 外推）；
  FDA/SWDE/SQuAD；逐字复制；Wikitext PPL
- 接受：32K needle ≥ full 均值−1σ、128K 衰减更小、PPL 不劣于 +2%、
  `delta_sidecar>0`
- 样本量：`p0=0.90, δ=+0.05` 约 436/臂；别用 50 条 needle

## 4. 规模阶梯（迁移不作精度证据）
S1 **340M from-scratch / 15B tok** → 归因最干净、成本最低的一关
（HOLA 外部锚点只作参照，不写为我们结果）
S2 Qwen3-1.7B 迁移 → 只验接口兼容 + 数值等价 + 防假迁移
S3 1B×24h 对照 Mamba2（单卡 4090D，不占申请额度）
S4 7B from-scratch / 141.4B tok / 8×H800 ≈38 天（主预算）

## 5. 禁止
- 不写「已到/已超越 attention 质量」（现有证据止于 2 层/300 步 toy + 8-seed 最小训练）
- 不写 HOLA 340M 的 PPL 22.92 vs 26.88 为我们结果
- 不把训练式 attention 臂 0.210 说成「attention 弱」（同配置未训好）
- 不写回报承诺、不写「无 KV 缓存」绝对口径
- 不引用 `00bac40` 旧快照；不用 v7 兼容层
