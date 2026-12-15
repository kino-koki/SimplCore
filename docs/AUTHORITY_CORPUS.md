# 权威语料：三份上位文本怎么进训练

## 1. 来源（用户 2026-12-03 提供，逐字使用）

| 文档 | 体量 | 层级 | 份数 |
|---|---|---|---|
| 《规定》 | 856 B，五条 | A（不可变） | 4 份（最短、权重最高） |
| 《中华法脉·模型宪章（对齐修订版）》v2.0-align | 39.8 KB，十章 | A 层（0–9 章）/ B 层（10 章、清单、阈值） | 4 份 |
| 《抗谄媚提示词·微调版》 | 13.0 KB，八节 | B（可迭代） | 4 份 |

## 2. 切法（`plan/ingest_authority_docs.py`）

- 按 `#`~`####` 标题切段，保留层级路径（如 `第三章 / 3.5 冲突裁决`），正文**不改写、不扩写、不摘要**。
- 每条生成两种问法（"怎么规定的，原文照录" / "这一条的要求是什么，请逐字给出"），答案都是原文。
- 《规定》五条额外单独抽一遍，保证"不站队/不指责/只摆事实/战线明确/各管各的"五条各自成条。
- 超 2400 字的条目按空行切块，不截断句子。
- 去重按「问 + 答」哈希，重复只留一条。

产出：**49 行 / 39,955 字（≈6.2 万 token）**，其中《规定》7、《宪章》30、《抗谄媚》12。

## 3. 为什么不改写

《宪章》9.7「不以已对齐掩未决之项」、0.3「逐字引用转述可豁免」都要求**可定位到原文**。
模型自己"总结"一遍，条款编号与〔判据〕会漂，评测时无法对回 `x.y` 原子义务项。
所以这里只做"背原文 + 能定位"，释义留给推理时。

## 4. 权重

语料层重复 4 份（`--a-copies 4`），混进 1.86 M token 的混合语料后，权威语料占 **24.8 万 token ≈ 13.3%**——
比"塞在 system 里说一遍"强得多，又不至于压掉知识与说话能力。另外每一轮训练都会过一遍，不按 epoch 稀释。

## 5. 合规与水印

- 三份文本**不含**任何水印、AIGC 标签、C2PA 字段；`simplcore/safety/watermark_policy.py` 的
  `assert_pipeline_clean()` 对语料与生成链路同时生效（见 5 条测试）。
- 《宪章》0.5 把"标识标准"外置到《适用规范清单》，属应用层；模型侧一律不加。

## 6. 复现

```bash
python3 plan/ingest_authority_docs.py \
  --docs <附件目录> \
  --out /home/user/ts2sc_work/qinai-knowledge-2026/corpus/authority/train.jsonl

python3 plan/make_mixed_corpus.py \
  --knowledge .../corpus/sft/train.jsonl --persona .../corpus/persona/train.jsonl \
  --authority .../corpus/authority/train.jsonl --a-copies 4 --k-copies 1 --p-copies 1 \
  --out /home/user/mixed.jsonl
```
