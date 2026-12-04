# modelzoo —— 第三方模型与自研权重的取用层

这一层只做三件事：**把权重按字节取回、校验、恢复**。它不参与推理，
也不属于 `simplcore/` 运行时；上游模型各有自己的许可证，混进包里既不合法也不好维护。

| 脚本 | 作用 | 是否可本地跑 |
|---|---|---|
| `pull_models.py` | 拉 DaisyRose-27B / Z-Image-Turbo / Wan2.2-A14B / MiniMax-H3 | 需网络与盘（约 216 GB） |
| `restore_sgc.py` | 把自研 SGC 权重按 release sha256 恢复成**未污染**的一版 | 需网络（约 16 GB） |
| `bootstrap.sh` | 上机后一条命令跑完上面两件 + 装配预检 | 机器上 |

## 真实体积（2026-12-04 从 HF API 逐目录核过，不是估算）

| key | 装的是什么 | 真实体积 |
|---|---|---|
| `daisyrose` | RadixArk/DaisyRose-27B（apache-2.0） | 55.6 GB |
| `zimage` | Z-Image-Turbo（transformer 24.6 + text_encoder 8.0 + vae） | 32.9 GB |
| `wan22-i2v` | Wan2.2-I2V-A14B（双专家各 57.2 GB + T5 11.4 GB） | 126.2 GB |
| `wan22-t2v` | Wan2.2-T2V-A14B（同上，另一份权重） | 126.2 GB |
| `minimaxh3-lite` | H3 只装 FL2VA 一条线（FL2VA 144 + text_encoder 66.7 + transformer 66.3 + vae 10.4） | 234.0 GB |
| `minimaxh3-full` | H3 全量（再加 Ref2VA + transformer_ref） | 498.5 GB |

三个 tier：

- `core`（默认）= 214.7 GB —— 蜂群现在链路里真正在跑的三个；
- `video` = 448.7 GB —— 加 H3 FL2VA，**贴着 461 GB 上限**，要先清旧 checkpoint；
- `all` = 1021.2 GB —— 必须外挂盘，机器根盘放不下。

`--plan` 会按 tier 累加、减掉已拉的部分、再对着目标盘判够不够，不够就停在那儿而不是闷头写满。

## 一条命令

```bash
GH_TOKEN=<token> bash modelzoo/bootstrap.sh
```

```bash
# 只恢复 SGC，不拉第三方
GH_TOKEN=<token> bash modelzoo/bootstrap.sh --skip-pull
# 只拉第三方
bash modelzoo/bootstrap.sh --skip-sgc
```

## 单独用

```bash
python3 modelzoo/pull_models.py --plan                 # 只算空间与清单
python3 modelzoo/pull_models.py --only wan22           # 拉一个（112 GB）
python3 modelzoo/pull_models.py --verify               # 只校验已有目录
python3 modelzoo/restore_sgc.py --dry-run              # 先看 9 个分片的 sha256
```

## 为什么"恢复"要按 sha256 做，而不是重训一遍

本地那版被写脏了：LoRA 覆盖过 `language_model.layers.*`、EOS 从 151645 修成 248046、
还有几轮恢复训练的残留。这些**都进了 safetensors，肉眼分不出来**。
所以可信来源只有 release 里 9 个分片的 `digest`：

1. 逐片 Range 续传，断网不重下；
2. 每片下完立刻比 sha256，不匹配就删掉重来；
3. 9 片全过才拼接、才 `rename` 到目标目录；
4. 任何一片失败 → **整批失败、旧目录不动**（部分恢复比不恢复更危险）。

拼接后会读 safetensors 头 8 字节（小端 header 长度）确认没被截断，再做一次端到端加载。

## 目录约定

```
/root/models/
├── sn9b/               # 教师（官方 SenseNova-Loop-9B，不动）
├── sn9b_sgc/           # 恢复出的干净 v9b（RESTORE.json 记录 sha256）
├── sn9b_sgc_student/   # blocks_gpu6 装配出来的端到端学生
├── daisyrose/          # 快速 Agent
├── zimage/Z-Image-Turbo
├── wan22/{T2V-A14B,I2V-A14B}
└── minimaxh3/
```

## 已知坑

- `hf_transfer` 不是默认装；没装就走普通 HTTP，速度差 3–5 倍但不影响正确性。
- 私有 release 必须带 `GH_TOKEN`，不带会 404（脚本会明确报 `hf 侧未命中`）。
- `MiniMax-H3` 的 HF 仓库 id 没在 GitHub README 里固定，清单里写的是推测值；
  拉失败会明确标 `[miss]`，不会留一个空目录冒充成功。
