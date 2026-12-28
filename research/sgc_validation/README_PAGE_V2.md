# README 仓库完整页 v2 对账输入（用户 2026-12-28 提供）

来源：https://github.com/kino-koki/SimplCore 仓库首页（Code 标签 + README 全文渲染）。
与 `README_SNAPSHOT.md`（v1 摘录）合用；本文件只登记 **v1 未覆盖或此前 SKIP 的可核项**。
治理不变：页内 `<truncated>` 处不猜、不补，SKIP 不记 FAIL。

## F. 文件树（顶层，机器可数）
目录：Simpl-Cloud/SimplCore_架构源码, artifacts, atlas, benchmarks, configs,
data, deploy, docs, experiments, paper, repro, research, scripts, simplcore,
theory_work, train/superposition_probe
文件：.dockerignore, .gitattributes, .gitignore, A2.0_ALIGNMENT.md,
APPLICATION.md, ARCH_FINAL_REPORT.md, CHANGELOG.md, CLAIM_STATUS.md,
COLDCHECK.json, Dockerfile, LICENSE, MANIFEST.json, MANIFEST.sha256,
MANUSCRIPT_INDEX.md, Makefile, NAMING_POLICY.md, README.md, README_V7_PROD.md,
REVISION_LOG.md, SMM_SGC_FUSION_THEORY.md, SMM_SGC_SELF_EVOLUTION.md,
TS2SC_SPEC.md, bit_allocator_probe.py, bpe.py, chat.py,
competitiveness_gate.py, config.json, conftest.py, corpus.txt,
docker-compose.yml, nn.py, numpy_lm.py, pyproject.toml, pytest.ini,
real_corpus_results.json, requirements.txt, results_full.json, run_sandbox.py,
setup.py, simplcore_lm.py, stream_chat.py, stream_lm.py,
tighten_experiments.py, train_simplcore.py, verify_arch.py, verify_final.py,
verify_governance.py, vocab.json

About: 纯谱卷积（SGC）序列架构研究实现：无注意力算子，训练走 FFT、推理走 O(1) IIR 流式；
含纯度守卫、等预算对照与诚实边界
Topics: attention-free, language-model, pytorch, sgc, simplcore,
spectral-convolution, state-space-model, streaming-inference
License: Apache-2.0；1 Branch；0 Tags；12 Commits；
Latest commit c7c8c56 Dec 17, 2026 Fusion Bot；
Activities: 0 stars / 0 watching / 0 forks。
外链：github.com/kino-koki/SimplCore-Phase

## G. §1.1 train 侧 CLI（v1 未覆盖）
python -m simplcore.core.train --config configs/ci/tiny.yaml \
 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1 \
 sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4
注意：train 用 **--override**（后接多个裸 key=value），equal_budget 用 **--sc-override**
（每个键各带一次 --sc-override）。两套 CLI，不得混用。
三分支归一：main / maint/sgc-h-capdepth / maint/sgc-h-only。
sgc-h / sgc-h-long 降级为兼容别名（SGC_FAMILY status=alias）。

## H. §4 参数账（analytic_params() 实算，mixer=sgc-h）
configs/ci/tiny.yaml        0.63M  / 0.50M   测试夹具（任何质量数字都不能用它）
configs/pretrain/general-350m.yaml  280.2M  / 247.4M  单卡 24 GB / bf16 / seq 4096
configs/pretrain/general-1b.yaml    825.7M  / 760.1M  单卡 80 GB 或多卡
configs/pretrain/general-3b.yaml   2863.9M / 2781.9M 多卡 / 分块 BPTT
归档 sgc-d 时代旧表（atlas/legacy_mixers/）：342.6M / 1013.9M / 3491.7M
参数账命令：python -m simplcore.core.model.config configs/pretrain/general-1b.yaml
历史档位 tuan-1b / tuan-2b / tuan-30m … 为只读别名，对应 configs/legacy/<name>.yaml。
这三份配方在本机（2 vCPU / 3 GB / 无 GPU）没有真的训过，是可执行的数据，不是已完成的实验。

## I. §5 退役轴与自检补项
理由：路由自由度退回均匀解（熵 1.31≈ln4、λ 锁死 0.982）、A 类零增益，
且引入 softmax 归一化权重；多尺度在两组语料四个长度上净负约 1%，最优解是"把慢段关掉"。
退役名单：sgc_multi_scale、MoK num_kernels、path_gate，
以及 sgc-r / sgc-bind / sgc-d / snn-sgc / srf 五个 mixer。
§2：python scripts/validate_imports.py --quick # 跳过训练与流式两项
verify_pipeline --quick：5 项通过 + 2 项跳过，约 6 秒；
"--override 检查里同时守住'合法 override 生效'与'退役旋钮明确拒绝而非静默忽略'两条"。
docs/MERGE_2026-12-11.md：云端与本地两条线的合并取舍、修掉的缺陷、哪些话仍不能宣称。

## J. §6 淘汰规则对照与协议读数（v1 未覆盖细节）
CPU 协议命令：python -m simplcore.core.eval.mqar --arms sgc,sgc-h,ref --pairs 4 \
 --steps 120 --batch 32 --dim 64 --layers 2 --seeds 1 --out /tmp/mqar.json
臂读数：sgc 0.055 / sgc-h 0.980 / RoPE attention 参考臂 0.246 / 随机 0.0625
（非嵌入参数对齐、参考臂带 RoPE）
真源码实验室对照（300 步 / 3 seeds / dim 64 / 2 层）：mqar v64
sgc-h 0.9974 对归档 sgc-d 0.6198；mqar_hard v128 0.9805 对 0.2396；
precise_pointer 1.000 对 1.000。S=128 档为 0.963 / 0.954，
L=4096 单步训练壁钟 0.665s 对 2.238s（3.36×）。
三条闸门：X-above-chance / X-param-budget / 参考臂必须有位置编码。
淘汰规则对照（预注册证伪，2026-12-16，受 Ledger 启发）：
高负载档 pairs=8 / filler=128 / vocab=128，覆写档三 seed 全崩到 0.0189
（first 0.9655），触发 kill criteria ⇒ 默认仍是 insert-if-absent；
唯一差异是 sgc_h_first_write；--hash-last-write 默认关；
判据/逐 seed 读数/顺带修掉的两个状态结算 bug 见 experiments/last_occurrence/。
已归档 sgc-d（delta 规则矩阵状态，属线性 attention 谱系）与
sgc-bind（字面 softmax + 定容 KV 槽）不再进主干注册表。

## K. §7 补充命令与口径
# 只算账不训练（合成语料，集成测试用）
python -m simplcore.core.eval.equal_budget --preset smoke --tokens 12000 \
 --dry-run --out runs/eq_dry.json
--config configs/ci/tiny.yaml 会报 unrecognized arguments；
synthetic 报告带 claim_eligible_real_corpus=false，不能用于质量结论。
结论句：sgc-h 单召回通路未追平；主干仍叫 SGC 是因为 sgc-h 只是 SGC 的一个子类。
首张过全部闸门的真实语料等预算表 docs/FIRST_FULL_GATE_TABLE.md：
「6 语种 UD 树库 char 词表、3 seeds、64k ...」<truncated> —— 表体仍截断，SKIP。

## L. 仓库自述（v1 未覆盖）
"本仓库只保留主架构与它自己的验证工具；第三方模型的微调/迁移脚本、营销与投稿
文档、历史产物已移出（可从 git 历史取回）。"
NAMING_POLICY.md：禁止「字母+数字」迭代命名，每次推送只推已有的最好的那个版本，
过程产物只留本地。
