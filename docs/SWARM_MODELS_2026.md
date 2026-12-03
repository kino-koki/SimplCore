# 蜂群配比 2026-12：谁在队里、为什么是它、语料多大才合理

状态时间：2026-12-03。代码：`simplcore/swarm/roster.py`（4 条守护测试全绿）；
语料规模见 `qinai-knowledge-2026/corpus/manifest.json`。

## 一、先回答"语料多大才合理"

结论：**文本 SFT 1.8M token 左右（唯一），2–3 个 epoch**。再大就是拿算力换边际收益，
而且会把蜂群路线拖住。

| 料 | 唯一 token | 来源 |
|---|---:|---|
| 知识 SFT（论文 400 摘要 + 新闻 479 + 梗 91 + 事件 8） | 1.13M | `corpus/sft/train.jsonl` 1,328 条 |
| 人设对话（青小团，8,552 段） | 0.67M | `corpus/persona/train.jsonl` |
| **合计** | **1.80M** | 3 epoch ≈ 5.4M token-step |

按 `batch = 8 × 4096` 算，一个 epoch 约 **55–170 步**，3 epoch **200–500 步**——
这是"学会事实 + 长出说话方式"的量级，不是预训练。再多就得问：多出来的 token
是在教新事实，还是在重复同一批模板？人设那边唯一助手句率 0.573，说明模板复用
已经到顶，**加量不如加多样性**。

本机实测（2 核 CPU）9B 每 token 训练 ≈0.42 s，5.4M token-step 要 26 天——所以
**这条链必须上 GPU，CPU 只用来跑冒烟**。GPU 单步时间等开机实测后再填，不预估。

## 二、队里现在是谁

| 角色 | 模型 | 参数 | 状态 | 许可 | 为什么是它 |
|---|---|---:|---|---|---|
| 文本推理（主干） | SenseNova-Loop-9B → SGC | 9.41B | measured | Apache-2.0 | 262k 上下文 + O(1) 状态 + 身份可写权重，是唯一在本机真跑过的 |
| 路由前端 | **Overall-8B** | 8B | planned | 待核 | 前端专家模型路由专职；8B 够快，换专家不动主干 |
| 快速 Agent | **DaisyRose-27B** | 27B | planned | 待核 | 按用户 2026-12-03 指定；**Qwen3-32B 已下线，不留 fallback** |
| 视频理解 | **SenseNova-Loop-9B（自带 SGC 视觉塔，0.543B）** | 9.41B（含塔） | converted（塔有测试） | Apache-2.0 | 图像 729 token / 视频 169 token 每帧，同一前向里出结果；原 Qwen3-VL-8B 已从队里删除，16 GB 权重也退出关键路径 |
| 人物生成 | **Z-Image-Turbo** | 6B（S³-DiT，8 NFE） | planned | Apache-2.0 | 用户 2026-12-03 指定融入 MoA；人物写实最划算，16GB 显存可跑，中英文字渲染准 |
| 图片生成（第二台） | **SenseNova-U1.6** | 15.88B（谱卷积 MoT） | **converted** | 随 SenseNova 家族 | 复杂构图/需要图像自修正时用；自纠错已抽成模型无关的 SelfCorrector |
| 图片生成（备） | Qwen-Image 20B MMDiT | 20B | planned | Apache-2.0 | 中文文字/字卡兜底，不进关键路径 |
| 视频生成 | **Wan 2.2 A14B** | 14B | planned（bf16 ≈28 GB） | Apache-2.0 | 用户二次指定；本地权重，不依赖任何 API |
| 视频生成（备） | Wan 2.2 TI2V-5B | 5B | planned | Apache-2.0 | 单卡 24 GB 跑得动的最小档 |
| 视频生成（备） | LTX-2.5 / Helios 14B | — / 14B | planned | open / Apache | 要同期声换 LTX，要分钟级长镜头换 Helios |
| 全模态（生成） | MiniMax-H3 → 谱卷积 | 29.54B | converted | 见原模型 | 视频+音频同出；原版 66 GB，只在双卡开 |
| 全模态（理解+生成） | SenseNova-U1.6 → 谱卷积 MoT | 15.88B | converted | Apache-2.0 | 统一理解与生成，自带图像自修正 |

模态覆盖由 `check_coverage()` 硬检查：缺 `video-understanding / video-generation /
image-generation / text-reasoning` 任一类，测试直接红。

## 三、2026-12-03 的三处改动（用户指定）

1. **前端专家模型路由 → Overall-8B**：路由是"判断找谁"，不需要 27B 的容量；把路由与主干解耦，换专家不用动主干。
2. **视频生成 → Wan 2.2 A14B**：先用过 Pika H3 Flex（闭源 API），用户随即改为 Wan 2.2 A14B，**Pika 整条删除、不留 fallback**。代价是要自持 28 GB 权重、占卡；好处是离线可跑、许可干净（Apache-2.0）。
2b. **图片生成 → SenseNova-U1.6**（用户二次指定，覆盖最早的"生图不变"）：U1.6 是队里那台已换谱卷积 MoT 的 15.88B（`converted`），与 Loop 同栈、同样零注意力；Qwen-Image 保留为备选，不再是要道。
3. **快速 Agent → DaisyRose-27B，Qwen3-32B 下线**：32B 从队里移除（省 65.6 GB 驻留预算），也不再作 fallback——用户明确不要了。

原始记录在 `REPLACEMENTS`，测试 `test_replacements_are_recorded_and_applied` 守着"说了换就必须真换"。

## 三之二、为什么曾经考虑把 27B 换成 32B（已作废，留档）

不是"数字大一点"，是三件具体的事：

1. 同为 dense、同量级（27B → 32.8B），许可都是 Apache-2.0，替换不引入法务变量；
2. 推理与代码一档强，工具调用更稳——这两项正是"日常任务路由到通用专家"的判据；
3. 代价明确：bf16 65.6 GB，单卡放不下，必须 4-bit 或分片驻留。**这条写进登记表，
   不装作没有。**

`REPLACEMENTS` 里保留了 `drop: qwen3.8-27b, keep_as_fallback: true`，并有测试守着
——被换掉的档不许删。

## 四、显存账（按登记表实算，不按宣传页）

- SGC 三台全驻留 **109.7 GB**；注意力三模型并发实测 **193.9 GB** → 省 43%；
- 但真正的省法是**只驻留一台**：单台最大 54.7 GB（实测口径），换人 157 MB → 热启 35.7 ms；
- 32B 通用专家 65.6 GB：4-bit 后约 18–20 GB，可与 9B 主干同卡；bf16 必须分片。

## 五、还没做的

- DaisyRose-27B / Overall-8B / Wan 2.2 A14B / Qwen-Image 的权重**都还没下载**，`planned` 就是 planned；Qwen3-32B 已从队里删除，不再需要其权重；
- **任何模态的产物都不加水印**：见 `simplcore/safety/watermark_policy.py`（`POLICY` 六个键全 `none`，`enforce()` 清 `watermark/aigc_label/c2pa/synthid`，`assert_pipeline_clean()` 拒收带水印算子的链路）。合规标识属应用层，需要时再在出口加；
- H3 与 U1.6 只有结构与转换工具，没有真权重、没有样片；
- 蜂群路由表要按新队重训（旧表里只有两个专家）。

## 命令

```bash
PYTHONPATH=. python3 -c "from simplcore.swarm.roster import check_coverage; print(check_coverage())"
PYTHONPATH=. python3 -c "from simplcore.swarm.roster import total_resident_gb; print(total_resident_gb())"
```
