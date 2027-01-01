# SimplCore 全模态栈（Omni）使用手册

> 状态：**结构统一层，非工业级成品**。所有能力基于纯谱卷积（SGC），无 Q/K/V、无 softmax 注意力、无 RoPE、无 KV cache；O(1) 流式状态保持。截至写入时，本栈**未在 GPU/torch 上实跑**，音质/画质/规模化均未验证。数字一律以真机预注册实验为准。

## 0. 一句话

一套 SGC 骨干，两条用法：
- **单任务模型**：TTS / 全双工 / 世界模型 / 潜世界模型 / 声码器，各自 `train_step`。
- **统一底座 `OmniFoundation`**：任意模态 → Codec → 共享 SGC 骨干 → Head，一个 batch 可混多种模态联合训练；加新模态只注册一个 Codec。

图像/视频生成仍走 `simplcore/mm/dit.py`（flow-matching）+ 语言侧训练循环，不重复造。

## 1. 目录

| 文件 | 内容 |
|---|---|
| `mm/omni.py` | SGCTTS / SGCDuplex / SGCWorldModel / SGCVocoder / LatentWorldModel + 各 train_step + 纯度审计 |
| `mm/omni_data.py` | TTS/Duplex/WorldModel Dataset + collate + mel 前端（mel 依赖 torchaudio，缺则清晰报错）|
| `mm/omni_train.py` | 统一编排：build / optimizer / ckpt / infer + foundation 适配器 |
| `mm/omni_foundation.py` | 统一底座：5 模态 Codec + 共享 SGC 骨干 + 联合训练 |
| `mm/modulation.py` | AdaLN / 调制公用件 |
| `scripts/train_omni.py` | 训练 CLI（--kind 六选一）|
| `scripts/infer_omni.py` | 推理 CLI |

## 2. 快速开始

```bash
# 冒烟（合成数据，闭环，不通真实音视频）
python scripts/train_omni.py --kind tts --synthetic --max-steps 50 --out-dir runs/tts_demo
python scripts/train_omni.py --kind foundation --synthetic --max-steps 50 --out-dir runs/omni_demo

# 真实数据（目录结构见 §4）
python scripts/train_omni.py --kind tts --data-dir data/omni/tts --max-steps 5000 \
    --batch 8 --dtype bfloat16 --cfg hidden=512,depth=8,num_bases=32

# 续训
python scripts/train_omni.py --kind tts --resume runs/tts_demo/best.pt --max-steps 1000

# 推理
python scripts/infer_omni.py --kind tts --ckpt runs/tts_demo/best.pt --text "hello world" --out out/
```

`--kind` ∈ {tts, duplex, world, latent_world, vocoder, foundation}。
`--cfg k=v,...` 透传模型配置；`--dtype bfloat16|float32`（声码器建议 fp32）。

## 3. 各能力口径与 loss

| kind | 输入 → 输出 | 训练 loss | 说明 |
|---|---|---|---|
| tts | 音素 → mel + stop | mel-L1 + 时长MSE(log) + stop-BCE | 训练用真值时长展开，推理用预测时长；**无独立时长预测器** |
| vocoder | mel → 波形 | mel-L1 + 多尺度STFT-L1(2048/1024/512) | HiFi-GAN 式多级上采样(hop128)，残差块用谱卷积；**无 GAN 判别器** |
| duplex | 音频帧 → ASR + VAD | CTC(blank=0) + VAD-BCE + mel | 单帧 `step()` 流式，状态 O(1)；**无回声消除/波束成形/端点检测** |
| world | (帧,动作) → 下一帧 | 下一帧 MSE | 3D 行波：时间因果、空间双向；像素空间，**易糊** |
| latent_world | (latent,动作) → 下一 latent | 下一 latent MSE | VAE latent 转移，`encode/decode` 可注入冻结 VAE（默认恒等，**VAE 未内置**）|
| foundation | 多模态混合 batch → 各 Head | 各模态 loss 加权和 (+可选 MSE 对齐) | 共享 SGC 骨干，模态嵌入区分；见 §5 |

## 4. 数据目录约定

```
data/omni/tts/        metadata.jsonl: {text, audio_path, duration?} + 音频文件
data/omni/duplex/     metadata.jsonl: {audio_path, transcript}  (+ 可选 vad)
data/omni/world/      metadata.jsonl: {frame_path, action}  帧为图像
```

`omni_data.py` 的 Dataset 直接喂 `DataLoader`；缺 torchaudio 时 mel 前端给清晰报错而非静默崩。

## 5. 统一底座 OmniFoundation

```python
from simplcore.mm.omni_foundation import OmniFoundation, OmniFoundationConfig
cfg = OmniFoundationConfig(hidden=256, depth=6, num_bases=32,
                           modalities=("text","audio","image","video","action"))
m = OmniFoundation(cfg)
# batch: {modality: {raw...}}，见 omni_foundation_train_step
```

- Codec：`TextCodec / AudioCodec / ImageCodec / VideoCodec / ActionCodec`，统一 `encode(raw)->tokens(B,T,D)`。
- 骨干：`_SharedBackbone`（因果 SGC 堆叠，FFT 训练 / O(1) 流式）。
- **加新模态**：实现 `ModalityCodec` 子类 + 注册，骨干与训练循环不动。
- 跨模态对齐为**可选 MSE**（不引入对比 softmax，守纯度）。

## 6. 纯度与不变量（改代码前必读）

- 允许算子：Linear / Embedding / Conv1d / Conv2d / ConvTranspose / RMSNorm / SpectralGlobalConv。
- 禁止：Q/K/V、o_proj、attn、softmax 作为路由、RoPE、KV cache。
- **命名坑**：参数名含 `o_proj` / `qkv` / `to_q` 等子串会被 `mm/purity.py` 子串审计器误判（曾把 `audio_proj` 判成注意力残留）。新参数命名请避开这些子串。
- 自审计：`python -c "from simplcore.mm.omni import audit_omni_purity,omni_support_matrix; print(omni_support_matrix()); print(audit_omni_purity())"`

## 7. 诚实边界（未做 = 离工业级的距离）

- 规模：默认 smoke 级（hidden 384 / 6 层），大配置未上卡验证。
- 声码器无 GAN 判别器；TTS 无独立时长预测器；双工无 AEC/波束/端点；世界模型像素空间 MSE 无 VAE/感知 loss；动作仅均值注入，无 per-token AdaLN。
- 无预训练权重、无分布式、无真实数据训练闭环。
- **本手册描述的是可进训练的架构与 loss 口径，不是已能出商用音画的系统。** 真正达标需：GPU + 真实数据（LibriTTS/中文语料、视频数据集）+ 上卡跑通 350M 级配方。

## 8. 与主线关系

语言/序列主线见 `docs/SGC_CORE.md`、`README.md §9` 的诚实边界同样适用于本栈：
“能降 loss ≠ 能训出可用模型”；任何“追平/超过 attention”的说法须过 `eval/equal_budget` 配对区间与吞吐闸门。
