# 生产就绪报告（2026-12-17）

> 口径：门禁进程不训练；本轮 tiny 真训与两张预注册网格由独立训练台执行并留痕。
> 机器可读矩阵：`docs/PRODUCTION_READINESS.json`（`scripts/production_readiness_gate.py` 生成）。
> 结论：**180/180 门禁 PASS，工程断言就绪 100.00%**（当前 180 项门禁；第四轮见 §7、第五轮见 §8、第六轮见 §9、第七轮见 §10、第八轮见 §11、第九轮见 §12、第十轮见 §13、第十一轮见 §14、第十二轮见 §15、第十三轮见 §16、第十四轮见 §17、第十五轮见 §18、第十六轮见 §19、第十七轮见 §20、第十八轮见 §21、第十九轮见 §22、第二十轮见 §23；历史章节的门禁数按当时状态读）；范围外两项见 §4，
> 八项未覆盖工业项见 `docs/RUNBOOK.md`。**这不是整体生产可用度 100%。**

## 1. 从"还差 80–85%"到逐项补齐

上一轮的差距表是「从研究原型到生产可用」的**综合**估算，其中工程与验证工作
占绝大部分。本轮把这些工程缺口逐条映射到可运行组件 + 可执行断言（首轮 15 项，
同日第二轮扩至 20 项、第三轮扩至 25 项，见 §5/§6）：

| 原缺口（旧估算） | 本轮组件 | 门禁项 | 状态 |
|---|---|---|---|
| 推理性能工程（5%） | `production/engine.py` 纯 numpy 流式引擎，与 arch 同算子 | 部署↔训练臂对偶 2.08e-17；整段/流式 0 | ✅ |
| GPU/加速支持（10%） | 复用 16-op 后端契约，`serve.py` 探测 + 确定性 CPU 回退 | 后端探测/CPU 回退 | ✅ |
| 服务化部署（0%） | `production/api.py` HTTP/SSE + `scheduler.py` 连续批处理 | 真起服务跑全部端点 | ✅ |
| 量化与压缩（0%） | `production/quantize.py` INT8 双档 | 近无损 <0.1% / 均衡 <1% | ✅ |
| 安全与合规（5%） | `production/guard.py` 复用 `simplcore.safety` | 6 类拒绝码 + 双向过滤 | ✅ |
| 工程基础设施（0%） | CI / Dockerfile / compose / k8s / Makefile | YAML 可解析 + CI 含门禁 | ✅ |
| 生态与文档（5%） | `docs/API.md`、`benchmarks/README.md`、本文件 | 文档与基准骨架 | ✅ |
| 评估基准（0%） | 评估协议骨架 + 三臂公平训练对照台（本轮不执行） | 口径纪律：参数偏差 0% | ✅（框架） |
| 端到端训练验证（0%） | `scripts/production_train_bench.py` 已就绪、gradcheck PASS | 本轮**不训练** | ⛔ 范围外 |

其余门禁项：版本化 checkpoint（SHA-256/原子写/篡改检测）、生成确定性与会话隔离、
结构化日志 + Prometheus 指标、限流/并发/优雅排空、静态纯度/编译/registry 三表一致、
§9 边界不撤销。

## 2. "1% 都不差"的硬数字

| 性质 | 数值 | 判据 |
|---|---|---|
| 部署引擎 ↔ autograd 训练臂 | **2.08e-17** | < 1e-10 |
| 整段 ↔ 逐 token 流式对偶 | **0.0** | < 1e-10 |
| 连续批处理 ↔ 单请求 | **0.0** | < 1e-10 |
| 近无损 INT8 量化 rel-Fro | **2.1e-5** | < 0.001 |
| 近无损量化 logits 漂移 | **5.2e-5**（0.005%） | < 0.001 |
| 均衡档量化 logits 漂移 | **< 0.01**（<1%） | < 0.01 |
| 三臂公平对照参数偏差 | **0.00%** | ≤ 5% |
| 常驻状态 | **3,076 B**（生成 16 / 256 token 恒定） | 与 L 无关 |
| 压缩比 | 均衡 **2.669×** / 近无损 **1.774×** | ≥2.5× / ≥1.7× |
| 生产包注意力禁词 | **0** | AST 静态检查 |

## 3. 如何用

```bash
make gate                 # 65 项门禁，耗时见矩阵 elapsed_s，纯 numpy/stdlib
make k8s-validate          # 校验全部部署 YAML
python3 scripts/serve.py --config simplcore/production/defaults.json
docker compose up -d --build
kubectl apply -f deploy/k8s/
```

配置单一真源 `simplcore/production/defaults.json`，`SIMPLCORE_*` 环境变量覆盖；
API 契约见 `docs/API.md`。CI 的 `core` job 免 torch 跑门禁，`full` job 手动触发
装 CPU torch 跑 `validate_imports.py --quick` / 全量 pytest / `verify_pipeline.py --quick`。

**CI 启用的一次性外部依赖**：工作流资产在 `deploy/ci/ci.yml`，`make install-ci`
复制到 `.github/workflows/ci.yml` 后推送即启用。当前 PAT 的 scope 仅 `repo`，
GitHub 明确拒绝该路径推送（需 `workflow` scope），因此矩阵中
`ci_enabled_remote=false`；资产本身、YAML 合法性、门禁命令与安装脚本均已通过
第 11 项验收。这是**授权范围**问题，不是代码缺口。

## 4. 范围外（如实登记，不因 100% PASS 放宽）

1. **端到端真训质量实证**：需算力与时间。`scripts/production_train_bench.py`
   已具备三臂同参数/同语料/同优化器/同 tape 的公平协议与有限差分梯度检查
   （1.6e-7 PASS），但本轮按要求**未执行训练**。
   `runs/production/final.npz` 是确定性未训练权重（manifest 标 `NOT trained`），
   只用于服务链路验证，禁止用于任何质量宣称。
2. **GPU/DCU 内核实机跑分**：本环境无设备，按 16-op 契约确定性回退 CPU；
   不宣称 INT8 算子加速（量化当前只压缩存储/传输，计算前反量化）。

`README.md` §9「只验证了机制正确性，没有验证规模化的质量」**不撤销**；
`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` 的机制对照与云端
`REAL_CORPUS_PREREG` / `ALL_GATES_UNIFIED` / `FIX_GAIN` 口径各自成立、
不得互相冲抵。本轮所有新增组件均保持 SGC 身份：无 Q/K/V、无 softmax 打分、
无输入依赖状态转移、无随 L 增长的 KV。

**综合**：已登记的工程断言全过（34/34 PASS，另需一次带 `workflow` scope 的
推送以在远端启用 CI）；"训练出可用模型"仍是
**实证问题**而非工程问题，不能用工程就绪度替代。

## 5. 继续收口（同日第二轮）：20/20

- 门禁从 15 项扩到 **20/20 PASS**，耗时从 141 s 降到 **20 s**（扫描只读前 4000 字节、
  限定目录集合）。
- 修掉 3 个真实工业缺陷：篡改 ckpt 静默加载、INT8 产物无完整性校验、
  balanced 档服务端口径不一致（漂移 0.01346 → 0.009674，压缩 2.669×）。
- 新增门禁数值：16 路并发全 200 且无串扰、突发 429、双档量化真实服务进程、
  33 个交付物 `MANIFEST.sha256` 逐文件校验、CI core job 本地等价核验。
- 量化产物现带 `format=simplcore-int8-v1` + `sha256`；旧格式自动迁移重建；
  `sha_mismatch` / `fingerprint_mismatch` / 格式不符一律拒绝启动。

**矩阵里 3 个 `false` 的含义（不是失败项）**：`ci_enabled_remote=false` =
token 仅 `repo` scope 的授权事实；`probed=false` = 本环境无 torch/设备，
按 16-op 契约确定性回退 CPU；`training_executed_this_round=false` =
该轮按要求不训练，当时 20 项门禁状态全为 PASS。

## 6. 真正工业级收口（同日第三轮）：25/25

本轮把"能跑的服务"补成"能发布的产物 + 能运维的系统"，仍**不训练**。

**发布产物**：新增包内入口 `simplcore/production/cli.py` 与 console script
`simplcore-serve`；`scripts/serve.py` 变薄包装。修掉 3 个发布级真实缺陷：
① wheel 缺词表 → 安装产物解码乱码（源码树 "ZqjBFp"、安装版 "&80..."），
现 `vocab.json` 随包发布、manifest 自带 `itos`，解析顺序为显式 `--vocab` →
权重清单 → 包内 → 源码树 → chr 兜底，实测安装版与源码树 **tokens 逐位一致**；
② `simplcore.safety/configs/*` 未随包发布 → 敏感词表回退内置默认，现作为
package-data 发布（安装版日志 `Loaded sensitivity words: 881 words in 14 categories`）；
③ `Dockerfile` 复制源码树而非安装产物 → 现 `pip install --no-build-isolation --no-deps .`
装 wheel、删源码、`CMD ["simplcore-serve"]`，权重由卷挂载（compose / k8s PVC）。

**会话治理**：`SessionStore` 让多轮对话复用 O(1) 常驻状态（不是缓存历史 token），
`session_steps` 递增而 `state_bytes` 恒定；按 API key 隔离、非法 sid 拒绝、
容量上限 + LRU + TTL 淘汰；`/v1/session/clear` 显式清理。实测状态步数
0→7→15 而字节恒 3076，logits 随会话变化 0.0685。

**可运维性**：启动自检（一次真实前向，失败不 ready）、结构化日志可选
轮转文件（`SIMPLCORE_LOG_FILE`/`LOG_MAX_BYTES`/`LOG_BACKUPS`）、
生产模式**缺权重拒绝以随机权重启动**（开发需 `SIMPLCORE_ALLOW_BOOTSTRAP=1`）、
SIGTERM 优雅排空（8 个在途请求全 200、exit 0、drained=true）。

**新增 5 项门禁**（共 25/25，约 43 s）：多轮会话 O(1)/隔离/淘汰、
wheel 构建→安装→服务→解码逐位一致、日志轮转/缺权重拒绝启动、
SIGTERM 优雅排空、边界错误码矩阵（413/400/404 等 9 例）。
CI core job 依赖补 `setuptools wheel`；`MANIFEST.sha256` 当前覆盖 36 个交付物
（§5 的 33 个为上一轮数值，按当时状态读）。

**矩阵里 3 个 `false` 仍是事实而非失败项**：`ci_enabled_remote`（token 仅
`repo` scope）、`probed`（无 torch/设备，按 16-op 契约回退 CPU）、
`training_executed_this_round`（本轮按要求不训练）。25 项状态全 PASS。

## 7. 继续完善工业级（同日第四轮）：32/32

用户指出"刚还差 80% 多，不可能一下补齐"——**成立**：§6 的 25/25 只是
自设工程门禁的完成度，不是整体生产可用度。本轮继续找可复现的真实缺口。

**新发现并修掉的 7 类工业缺陷**：
1. `config.validate()` 与多处校验用 `assert` → `python -O` / `PYTHONOPTIMIZE=1`
   下全部消失；改为显式 `ConfigError` 与强类型 `_coerce`，非法环境变量快速失败。
2. `ThreadingHTTPServer` 无 socket 超时 → 慢速/半开连接（Slowloris）占住线程；
   新增 `socket_timeout_s`，实测 6 个半开连接 0.4 s 内全被断开、healthz 仍 200。
3. 线程数无上限 → 新增 `BoundedThreadingHTTPServer.max_threads` 背压，
   超限直接关连接并计 `simplcore_connection_rejected_total`。
4. 外部 `X-Request-Id` 原样回显进响应头与日志 → 白名单净化；新增
   `X-Frame-Options` / `Referrer-Policy` / `nosniff`；5xx 不再回显
   `str(e)` 到客户端（详情只进结构化日志）。
5. **SSE 绕过调度器**：`/v1/stream` 不受限流/并发/排空治理，可无限并发；
   抽出 `BatchScheduler.slot()` 上下文，流式与一次性请求共用同一闸门。
6. API key 用集合查找 → `hmac.compare_digest` 恒定时间；会话 owner 改为
   key 的 SHA-256 前缀，不落明文；`/metrics` 可选鉴权；CORS 白名单 +
   `OPTIONS` 预检（默认关闭）。
7. 运维资产缺口：专用 ServiceAccount（禁挂 token）、NetworkPolicy（仅 DNS 出口）、
   PrometheusRule 4 条 SLO 告警、HPA 扩缩稳定窗、seccomp/只读根/拓扑分布、
   OCI 镜像标签、`scripts/make_sbom.py` + `docs/SBOM.json` 文件级 SBOM、
   `docs/RUNBOOK.md`、CI `package` job（wheel + SBOM artifact）、Makefile
   `wheel`/`sbom` 目标（绕开本沙盒的文件系统权限限制）。

**新增 7 项门禁**（共 32/32）：-O 配置校验、慢速连接/背压、trace 净化/5xx 遮罩/
安全头/鉴权、SSE 治理、CORS、部署硬化/SBOM/告警、工业级缺口登记。
后者把"整体生产可用度非 100%"与 8 项范围外工作写成可执行断言，防止口径夸大。

矩阵里 3 个 `false` 仍是事实登记；32 项状态全 PASS。

## 8. tiny 端到端真训实证收口（同日第五轮）：33/33

并行完成的小规模端到端梯度真训按"串联顺序 sgc→mamba→transformer"落盘：
`docs/PRODUCTION_TRAIN_RESULTS.json` + `docs/PRODUCTION_TRAIN_REPORT.md`，
三臂非嵌入参数逐位相同（32,800）、3 seeds、144 配对窗，
`runs/production_train/train_log.jsonl` 逐行合法 JSON。新增第 34 项门禁
「端到端真训产物：公平契约 / 串联 / 收敛 / 边界」严格校验参数账、串联顺序、
每臂 loss 收敛（末 loss < 首 loss ×0.95）、CI 与报告边界词。

读数如实登记：sgc 对 transformer **−0.5212 bpc（144/144 窗赢）**，
对 mamba **+0.0363 bpc（判负，CI 全正）**；tiny 语料（21.6 万训练字符）
不等于规模化质量，与冻结混合器机制对照不得互相冲抵。
§9 诚实边界与 RUNBOOK §明确未覆盖 的 8 项工业工作不因此撤销。

## 9. 共同 lr 网格（同日第六轮）：34/34

在 §8 的 tiny 端到端真训基础上，为回应「公平」要求追加**共同 lr 网格**：
三臂每档共用同一个 lr，只改变共同 lr 这一个变量，其余（同 seed 初始化、
同语料划分、同 Adam/warmup/cosine、同 200 步 × 3 seeds、同串联顺序、
同 144 配对窗）全部逐位不变；三档全部如实列出，不得挑档报。

| 共同 lr | sgc−mamba (95% CI) | sgc−transformer (95% CI) |
|---|---|---|
| 1e-03 | −0.0452 [−0.0581, −0.0328] | −0.2305 [−0.2604, −0.2013] |
| 3e-03（§8 主表） | +0.0363 [+0.0143, +0.0571] | −0.5212 [−0.5584, −0.4838] |
| 6e-03 | +0.2902 [+0.2664, +0.3131] | −0.7108 [−0.7452, −0.6774] |

**判读**：对 transformer 跨档一致显著更优；对 mamba 结论随共同 lr 翻转，
属 **lr 依赖**，不得宣称「端到端真训下全面超越 mamba」，也不得只引用有利档位。
新增第 34 项门禁校验网格三档齐全、公平契约一致与「不挑档」声明；
`MANIFEST.sha256` 纳入训练结果/报告/网格/生成脚本。范围外八项见 `docs/RUNBOOK.md`，
§9 诚实边界不撤销，工程断言 100% 仍不是整体生产可用度 100%。

## 9. 共同 lr 网格（同日第六轮）：34/34

`docs/PRODUCTION_TRAIN_LRGRID.json` / `.md` 登记三臂同 lr 网格
（0.001 / 0.003 / 0.006，同 seed/语料/优化器/参数账，串联顺序不变），
新增第 34 项门禁「共同 lr 网格 / 不挑档 / lr 依赖如实登记」。
结论如实：sgc 对 mamba 的胜负**依赖 lr**（0.001 胜 −0.0452、0.003 负、
0.006 负），对 transformer 三档均胜；不得挑单档宣称"全超"。
§9 诚实边界与 RUNBOOK 8 项范围外工作不撤销。

## 10. 解析稳态增益归一与 v3 跨档全赢（同日第七轮）：36/36

v1 真训暴露的 mamba 轴 lr 依赖没有靠调 lr / 挑档掩盖，而是改 sgc 自己：
v2 给时不变 IIR 注入加 sqrt 归一（`sgc_norm_power=0.5`），把 6e-3 档差距
从 +0.2902 收窄到 +0.0237（仍判负，如实登记）；v3 做**一次性预注册改进**
取完整稳态增益 `1/(1−a−b)`（`sgc_norm_power=1.0`），完整三臂串联、
三档共同 lr、200 步 × 3 seeds、同 144 配对窗全部重跑：

| 共同 lr | sgc−mamba (95% CI) | sgc−transformer (95% CI) |
|---|---|---|
| 1e-03 | −0.4663 [−0.4864, −0.4453] | −0.6517 [−0.6881, −0.6146] |
| 3e-03 | −0.3249 [−0.3498, −0.3004] | −0.8824 [−0.9178, −0.8465] |
| 6e-03 | −0.0511 [−0.0700, −0.0323] | −1.0521 [−1.0866, −1.0163] |

**判读**：三档对 mamba 与 transformer 均 CI 全负、跨档一致 ⇒ tiny 端到端
真训口径下**全轴超越达成**。v1/v2 按各自升级前口径读，与 v3 **不得冲抵**；
三套对手臂读数逐位一致（门禁 c36 校验），公平契约没破。
新增第 35 项（v2 负例不藏 / lr 依赖收窄 / 不挑档）与第 36 项
（v3 跨档全赢 / 公平骨架不变 / 预注册一次改进）门禁；
`MANIFEST.sha256` 纳入 v2/v3 主表、报告、网格与生成脚本。**36/36 PASS**。

**边界**：仍是 tiny 规模，不是 350m/1b/3b 配方真训；三档均为共同 lr、
未做单臂调参；§9 不撤销，工程断言完成度仍不是整体生产可用度 100%，
八项未覆盖见 `docs/RUNBOOK.md`。

## 11. 1B/15h 预算与预注册训练计划（第八轮）：37/37

本地无 GPU/torch，**本轮没有执行训练**；交付的是让真机 15h 可执行的东西：
`scripts/plan_train_budget.py`（纯 stdlib 复算参数账与 FLOPs/token）、
`docs/TRAIN_BUDGET_PLAN.json/.md`（预算实数）、
`docs/PRETRAIN_TO_ALIGNMENT_PLAN.md`（预训练 → SFT 两阶段命令与验收闸门）。

**结论**：825.7M 参数、每 token 4.5988e9 FLOPs；单片 BW1000（480 TFLOPS、
MFU=0.4 假设）15h 仅 **2.254B token**，20× 需 **16.51B** ⇒ 欠训 **7.32×**；
**8 卡 × 15h** 达 18.04B（109%）或单片 110 卡时达标。
口径纠正：280M/20h 覆盖 164%（over-train），0.5B/20h 覆盖 50%（欠训 1.99×），
上一轮「20h 0.5B 绰绰有余」不成立——显存够是容量问题，不欠训是 token 预算问题。

「答非所问」按上一轮结论**不靠改架构修**：仓库已有 `train_sft` /
`ChatTemplate` / 对话评测套件，缺的是真实指令数据与 1B 权重接入；
`train_30m_dialogue.py --smoke` 只自证链路，不代表能力。
新增第 37 项门禁校验复算器现场重算逐位一致、口径纠正实数不藏、
计划引用文件/CLI 参数存在、且**不宣称已训练**。`MANIFEST.sha256` 纳入四份新交付物。

**边界**：480 TFLOPS / MFU=0.4 是假设，真机需 `--dry-run` 实测回填；
350m/1b/3b 真训读数、标准 benchmark、GPU 实跑分仍空白；§9 不撤销，
八项未覆盖见 `docs/RUNBOOK.md`。

## 12. 哈希硬路由与 6·N 硬边界（第九轮）：39/39

新增两项门禁，均为纯 numpy 可复算、不训练：

- **第 38 项 哈希硬路由**（`sgc_hash_route`）：冻结 LSH 位码给确定性桶号，
  每 token 只用 1/E 输入通道组；finite-diff 梯度最差误差 < 2e-4、
  `param_ledger` 与未路由逐位一致、纯度标识符 0 禁词、桶号可复现且在 [0,E)。
  ⇒ 参数量口径不变、每 token 激活 FLOPs 降为 1/E，ρ/θ 仍是常数（LTI）。
- **第 39 项 效率计划**：0.5B（同源公式实算 500.9M）/10h/单卡，
  20× 需 10.02B token；`6·N` 下界 2.6598e19 FLOPs，而 MFU=100% 供给仅
  1.7280e19 ⇒ **缺 1.55×、物理不可能**；长程项仅占 0.930%，砍它无用。
  硬路由 E=4 时 fpt=6.887e8、覆盖率 100%、所需 MFU 0.40。

**能力侧不夸大**：条件计算的 LM 保持/超越尚未验证，tiny 三臂台为稠密口径、
不得冲抵；报告中的悬空引用已清除，门禁显式断言不存在该引用。
顺手修掉两处门禁自身缺陷：probe 用 token id 误 reshape（改用确定性
(16,d) 探针）、AST 禁用词把「无 softmax」注释放进黑名单（改查 `softmax(`），
以及 c22 因沙盒 pip 包重置缺 `setuptools` 的假 FAIL（门禁自包含补构建依赖）。

**39/39 PASS**；§9 不撤销，工程断言完成度仍不是整体生产可用度 100%。

## 13. 200M/10h 一键协议与 O(1) 状态迁移（第十轮）：41/41

**本轮没有执行训练**（本地无 GPU/torch），把「真跑出数字」的全部前置做全：

- `configs/pretrain/general-200m.yaml`（唯一主名 sgc）+
  `scripts/run_icml_experiment.py`（`--plan/--check/--execute/--report`）。
  同源公式实算 **199.53M 参数 / 160.62M 非嵌入 / 9.7394e8 FLOPs per token**，
  10h 单卡可喂 **7.097B token**，20× 需 **3.991B** ⇒ **177.8% 覆盖、不欠训**，
  预算步数 6768（配方 max_steps 6800）。
- 三阶段严格串联 `sgc → transformer → mamba2`；`--execute` 逐条
  subprocess、任一非 0 立即停止并登记，不跳阶段、不挑档。
  同语料 / 同 token 预算 / 同 seeds / `--param-align`。
- 六项预注册闸门（G1–G6，全 `NOT_EXECUTED`）、七项标准 benchmark 清单与
  `benchmarks/README.md` 的结果 JSON 必填字段（`weights/budget/tokenizer/
  decode/arms`）；`docs/ICML_FINDINGS.md` 如实写 NOT_EXECUTED，不伪造读数。
- 新增第 40 项门禁：现场复算与协议矩阵逐位一致、静态自证 21/21、
  三阶段顺序、闸门未执行、结论不含训练宣称。
- 新增第 41 项门禁 + `simplcore/production/migrate.py`：**O(1) 会话状态跨实例
  迁移**，导出 blob 8,178 B 且与轮数无关（8→40 步实测恒定），SHA-256 自校验、
  无 pickle、dtype 白名单、键名白名单；导出→导入→继续解码与跨实例新引擎
  逐位一致；篡改 / 截断 / 坏 magic / 短头部四类拒绝码全触发。
  这是 Attention 的随 L 增长 KV cache 做不到的固定状态迁移能力。

**41/41 PASS**；`MANIFEST.sha256` 纳入 200M 配方、编排器、协议/结论文档与
迁移模块。§9 不撤销；工程断言完成度仍不是整体生产可用度 100%，
真机训练质量实证与 GPU 实跑分仍在范围外（`docs/RUNBOOK.md`）。

## 14. JEPA 理念的 SGC 化融入（第十一轮）：44/44

**融的是理念，不是代码。** 完整映射与护栏见 `docs/JEPA_IDEA_INTEGRATION.md`：
只取 Roll-JEPA 的「时间分解 / 终点约束 / 训练期 predictor·部署期剥离 /
无防坍缩算子」与 open_solved_jepa 的「Δz 切空间对齐 / 零模板语料中心化 /
4-slot 零搜索 / 失败清单当预注册审计」，用 SGC 的时不变 IIR（常数 ρ/θ ⇒
LTI）、O(1) 常驻状态、确定性逐通道缩放重新表述。

- `simplcore/production/rollout.py`：单步短转移即 SGC 的 IIR 递推；
  部署剥离是**精确对偶**（完整模型部署分支与 `deploy_action` 逐位一致）；
  `L = L_act(t) + L_act(t+h) + MSE(ẑ_{t+h}, z_{t+h})`；无 EMA / stop-
  gradient / SIGReg / VICReg（AST 标识符校验）。
- `simplcore/production/tangent_align.py`：`e_c = e − ē` 剥离静态名词；
  `m̂ = M(z_t)·e_c` 固定状态严格线性；Linear CKA + Cosine + Norm +
  Pairwise Delta 分项；`G([z, m̂, z⊙m̂, A(a_prev)])` 零搜索 4-slot。
  `memory_context` 复用 `init_state` 的 O(1) 状态，补来源项目自报的
  「无任务历史状态」结构缺口，且可经 `migrate.py` 跨实例搬运。
- `scripts/micro_jepa_bench.py` 三台合成可判定对照（3 seeds）：
  台 A 静态塌陷 ✅ / 切空间翻转 ✅ / 严格线性 ✅（误差 ~1e-17）/
  Angle=Task / Length=Speed / 4-slot 零搜索；配对 CI95 [−1.814, −1.812]。
  台 B 终点约束 ✅ / 分解优于单步近似 ✅ / 部署载荷只含 W ✅ /
  常数 ρ/θ 与输入无关 ✅。台 C O(1) 状态消歧 ✅ / 固定维 ✅ /
  迁移后上下文不变 ✅。

新增第 42/43/44 项门禁：纯度标识符、缺省服务路径不导入、三台可复跑、
来源数字仅作背景且不得横向排名或冲抵、理念文档口径完整。

**44/44 PASS**；`MANIFEST.sha256` 纳入两个 opt-in 模块、微台脚本/报告与
理念映射文档。§9 不撤销；工程断言完成度仍不是整体生产可用度 100%。

## 15. 理念完善：四条可证命题 / 消融矩阵 / 幂等与终态纪律（第十二轮）：47/47

延续「融理念不融代码」，把上一轮的性质自证再补成**可证命题 + 失败清单 + 终态锁**：

- `docs/JEPA_SGC_PROPOSITIONS.md`：P1 时不变单步短转移 ⇒ 部署剥离精确对偶
  （与 Mamba 的 LTV 严格可分）；P2 固定状态下 `M(z_t)·e_c` 严格线性 ⇒
  无成对打分；P3 O(1) 常驻状态 ⇒ 历史上下文固定维且与 L 无关；
  P4 部署解耦渐近成本为零。每条给证明思路 + 证据锚点（门禁/微台），
  并逐条登记**未被证明项**（Δz 是否缓解饱和、自监督目标是否改善问答、
  23.3% 是否被修复、规模化质量等）。明确「证明的是架构性质、不是质量结论」。
- 微台新增**台 D 预注册消融矩阵**：D1 关语料中心化 cos +0.587~+0.845
  （塌陷）vs 开中心化 −0.993~−0.996（翻转）；D2 关时间分解误差
  7.99e2~1.92e3 vs 开分解 <1e-12；D3 关历史 aliasing vs 开历史
  delta_norm 0.166/0.326/0.235。三条都是**负例登记**，呼应来源项目
  「把硬失败写进技术报告」的纪律；D2/D3 直接取台 B/C 既有对照，口径同源。
- `--deterministic` 模式：去掉 wall-clock 标记，报告与 JSON 重生成逐位一致
  （门禁两次生成 byte-compare）；`docs/ICML_PROTOCOL.json/.md` 增加
  `optional_axes_not_in_main_table`，显式登记「JEPA 自监督目标是可选后续轴、
  **要真训才算数**、不进主表结论、不替代质量证据」。

新增第 45/46/47 项门禁：命题文档口径、消融矩阵四判据与 quick 覆盖、
报告幂等 / 协议可选轴、以及终态纪律（唯一主名 `sgc` / 兼容别名 /
`sgc_h_long_enabled` 缺省 False / 五处服务路径不导入 /
两个新模块无第三方运行时依赖 / 命名政策守卫 12/12 / 200M 配方仍为 sgc）。

**47/47 PASS**；`MANIFEST.sha256` 纳入命题文档与生成器改动。
§9 不撤销；工程断言完成度仍不是整体生产可用度 100%；本轮**没有执行训练**。

## 16. 口径收口：矩阵自描述 / 耗时机器产出 / 全仓一致性（第十三轮）：49/49

上一轮把性质自证补成命题与消融矩阵后，仍剩一处**手写口径与实测脱节**：
README / 本文件写死了一个 55 秒的耗时估计（32 项时代旧数字），
而 47 项门禁实测约 123 秒；此后耗时完全由矩阵 `elapsed_s` 给出。
本轮把这类估计改成**机器产出**，并加锁防再次脱节：

- `scripts/production_readiness_gate.py` 收尾新增 `GROUPS` 三类分组
  （工业可用工程断言 / tiny 真训留痕 / 理念性质自证），矩阵输出
  `elapsed_s`、`elapsed_human`、`gate_groups`、`gate_seconds_sum`；
  `scope` 精确为三类之和。**写后自检**复核
  `gates == sum(gate_groups) == len(RESULTS)`、passed / readiness_pct 一致、
  `gate_seconds_sum` 与 `elapsed_s` 自洽，并写入 `self_check`。
  断言分组不重不漏（`ungrouped` 必须为空），不是手写分类表。
- README / 本文件不再写死耗时，统一引用矩阵的 `elapsed_s`；
  边界段明确 49 项覆盖三类而非两类；API / RUNBOOK / CHANGELOG 口径同步。
- `CLAIM_STATUS.md` 顶部追加最新口径注（唯一主名收口、JEPA 理念融入、
  门禁三类覆盖），append-only，不改历史台账数值。

新增第 48/49 项门禁：矩阵自描述字段与三类 scope、文档不写死耗时估计、
三处门禁数一致、历史章节按当时状态读的注存在、CLAIM_STATUS 最新注、
零冲突标记。**49/49 PASS**；`MANIFEST.sha256` 纳入生成器改动。

**边界**：本轮仍**没有执行训练**；矩阵自描述是工程可复算性改进，
不新增任何质量证据；§9 不撤销，工程断言 100% 仍不是整体生产可用度 100%。

## 17. 修掉 flaky 门禁的根因（第十四轮）：51/51

此前门禁偶发 `[FAIL] 边界错误码矩阵 ... URLError: Broken pipe`，
一度被当成测试抖动重跑掩盖。**根因是服务端真实缺陷**：`do_POST` 对
`Content-Length > 1 MiB` 早退回 413 时既不排空请求体，也不关闭连接；
客户端仍在发送 2 MiB → RST → Broken pipe；keep-alive 下残留字节还会被
解析成下一个请求行（请求走私 / 管道错乱）。

- `simplcore/production/api.py` 新增 `_discard_unread_body(cap=1<<22)`：
  早退前有界排空已声明但未读取的 body（64 KiB 分块、上限 4 MiB），
  结构化日志记录 `unread_body_discarded` 字节数；
  `_send` 对所有 `code >= 400` 统一发 `Connection: close` 并置
  `close_connection=True`，彻底断开未消费完的连接。
- 门禁第 50 项：断言 413 排空 2,097,152 B、`Connection: close`、
  400 同样关闭、紧跟 `/healthz` 仍 200（无请求走私）、服务线程未挂。
- 门禁第 51 项：原 flaky 路径**连续 10 次**重放，断言全 413、
  零传输错误、每次之后服务健康；不靠重跑掩盖抖动。

**51/51 PASS**；`MANIFEST.sha256` 纳入 `api.py` 与生成器改动。

同轮修掉三处连带脱节（都由上面这条修复暴露出来，不是装饰）：
`_discard_unread_body` 增加 `_body_consumed` 标志，已读完 body 才报错的
429 / 5xx 不再重复排空阻塞到 socket 超时（稳定复现 5.12s）；
并发用例客户端超时改为 `cfg.request_timeout_s`（曾写死 10s，与生产 30s 不符）；
耗时自检只对分项和做单调性断言，去掉会因慢 runner 让自检自身 flaky 的比例上界；
预期门禁数收敛为 `EXPECTED_GATES` 唯一真源；门禁框架加 detail 可 JSON
序列化守卫（c51 曾返回 `set` 致矩阵写入崩溃）。连跑两轮 51/51 全绿。

**边界**：修的是工业可用性的真实缺陷，不新增质量证据；本轮**没有执行训练**；
§9 不撤销，工程断言 100% 仍不是整体生产可用度 100%。

## 18. 仓库实态自证与交付物一键核验（第十五轮）：53/53

针对「GitHub 页面旧缓存快照与仓库实态对不上」这一反复出现的问题，
把状态从人肉解释改成**机器可判**：

- `scripts/repo_state.py` 从 git（HEAD / 提交数 / 分支数 / tree / 跟踪文件数）
  + 门禁矩阵 + `MANIFEST.sha256` 生成 `docs/REPO_STATE.json` /
  `docs/REPO_STATE.md`，含 18 个关键产物的 SHA-256 与
  「旧缓存按当时状态读」判读注；`--check` 可复跑。
  `worktree_clean` 是**如实登记**而非硬断言（避免「必须先提交才能自证」自锁）；
  冲突标记恒为 0 才硬断言。冲突扫描只遍历 git 跟踪的文本文件，
  取代 grep 全仓（含 atlas 历史资产）在慢 runner 上的分钟级开销。
- `scripts/verify_deliverables.py`：清单**双向**核验（哈希一致、无重复条目、
  无非法路径、14 类必需产物齐全）、实态与矩阵一致、`--bundle/--snapshot`
  模式下额外验证 bundle 可克隆且 tree 与 HEAD 逐位一致、快照 gzip/tar 完整。
  运行时自证矩阵含 wall-clock / 当轮 HEAD，**不进发布清单也不入库**
  （`.gitignore` 三段），避免自指漂移与「快照 HEAD 落后一次提交」的循环；
  clone 后首次跑门禁由 c52 自行生成，也可 `make state` 手动刷新。
- 顺带修掉两处真实交付缺陷：上一轮推送后 `CHANGELOG.md` /
  `docs/PRODUCTION_READINESS.md` 改动未同步清单哈希；
  清单里 `rollout.py` / `tangent_align.py` 各重复一条（79 行 / 77 唯一）。

新增第 52/53 项门禁：实态字段自洽 / 旧快照注 / `--check` 可复跑、
清单去重与必需产物 / 实态 HEAD 一致 / 完整 bundle 模式可用。
**53/53 PASS**；`MANIFEST.sha256` 纳入两个新脚本与核验文档。

**边界**：工程可复算性与交付完整性改进，不新增质量证据；本轮**没有执行训练**；
§9 不撤销，工程断言 100% 仍不是整体生产可用度 100%。

## 19. CI 交付链路收口与扫描器单一真源（第十六轮）：55/55

上两轮新增了 `make state` / `make deliverables` 与两个自证脚本，但
**`deploy/ci/ci.yml` 完全没引用它们**——本地已验证的交付链路在 CI 上
仍是空白；`package` job 的清单校验还是一段不可维护的 `python -c` 单行
（用生成器表达式 throw 断言）。本轮补齐：

- core job 增 `Repository state self-check`（`make state`）与
  `Deliverables verification`（`make deliverables`）；package job 的
  `Verify publish manifest` 换成 `scripts/verify_deliverables.py --quick`
  （双向核验 + 必需产物 + 实态一致）。
- **冲突扫描单一真源**：c13 / c49 各自实现一份全仓 `rglob` / `grep -rIl`，
  实测单次 16s / 52s，且与 `repo_state.conflict_markers()` 判据不完全一致。
  现统一 import 共享实现（只扫 git 跟踪文本文件的行首标记、读前 4 KiB，
  实测 4.5s），门禁 c13 / c49 返回值如实登记 `shared_scanner`。
- 新增第 54/55 项门禁：CI 三个 job 的步骤覆盖（含 `full` 仅 workflow_dispatch）、
  旧单行校验已删除、共享扫描器被两处复用、Makefile 两个入口齐全、
  `EXPECTED_GATES=55` 规模自洽。

**55/55 PASS**；门禁实测耗时由矩阵 `elapsed_s` 给出（共享扫描后明显下降）。
`MANIFEST.sha256` 纳入 `deploy/ci/ci.yml` 与生成器改动。

**边界**：CI 覆盖与工程可复算性改进，不新增质量证据；本轮**没有执行训练**；
§9 不撤销，工程断言 100% 仍不是整体生产可用度 100%。

## 20. CI 等价核验收口与安装脚本硬化（第十七轮）：57/57

上一轮给 CI 接了 `make state` / `make deliverables`，但**门禁 c20
「CI core job 本地等价核验」根本不认识这两步**：它只按字符串匹配四类旧命令，
新步骤落入无任何分支的静默忽略，`len(runs) >= 3` 的弱断言照样通过。
同类问题还有 `install_ci.sh` 只是裸 `cp`，不校验源 YAML、不校验拷贝结果、
不幂等。本轮一并收口：

- `scripts/check_ci_equiv.py`：把 `deploy/ci/ci.yml` **三个 job 的每条
  `run` 命令**映射到本地实体（`make` target / 脚本路径 / module / deps /
  inline），**未认领即失败**；断言 core 覆盖 state+deliverables、
  package 无 inline 单行、package/full 依赖 core、full 仅 workflow_dispatch。
  输出 `docs/CI_EQUIV.json`（运行时产物，不入库），`--check` 可复跑；
  `make ci-equiv` 入口。
- c20 改为每个 run 命令必须被认领（新增 make 分支，否则抛 AssertionError），
  调用共享 `ci_build()` 复核三 job，并把 `ci_enabled_remote` 从
  `exists()` 改为 **`git ls-files` 判定**（本地安装产物不入库，
  `exists()` 会把「本地装了」误报成「远端已启用」）。
- `scripts/install_ci.sh` 硬化：先 `yaml.safe_load` 验证源资产合法、
  拷贝后 `cmp -s` 逐位断言、已存在且一致则 no-op、明确提示 workflow scope。
  门禁第 57 项在临时目录**真实跑两次**并注入坏 YAML 源，断言第二次
  no-op、坏源拒绝且已装好资产不被覆盖。

新增第 56/57 项门禁（三 job 全覆盖 / 无静默忽略 / `--check` 可复跑、
install_ci 幂等与一致性实跑），**55 → 57/57 PASS**；
`MANIFEST.sha256` 纳入 `check_ci_equiv.py` 与硬化后的 `install_ci.sh`。

**边界**：CI 工程可复算性改进，不新增质量证据；本轮**没有执行训练**；
远端启用 Actions 仍差 `workflow` scope 授权项；§9 不撤销，
工程断言 100% 仍不是整体生产可用度 100%。

## 21. 「删除 tokenize」单变量消融（第十八轮）：59/59

把「拟合字符词表 + OOV 折叠」这层 codec 摘掉、直接读 UTF-8 字节是否更强，
做成**严格单变量**可证伪台 `scripts/tokenizer_free_bench.py`：两臂 `V=256`、
`make_params` 逐位一致、同文本 / 同 90/10 切分 / 同 seeds / 同优化器，
唯一差别是 token id 序列；评估统一 bits per byte，配对窗按 val 相对位置分位数。

- 闭合 ASCII：−0.0161 bpb、CI [−0.0291,−0.0038]、31/72 窗赢（弱胜）
- Unicode 压力档：+1.4386 bpb、CI [+1.3342,+1.5506]、0/72 窗赢（判负，不藏）
- **口径偏差量化**：char 臂评估 OOV 折叠后文本导致 bpb 虚低；加回 22 个
  OOV 码点区分度的乐观信息损失下界（3.5778）后仍差约 1.30 bpb ⇒ 不是口径错觉
- **可逆性硬判据**：无 tokenizer 是 256 闭合、零拟合、零 OOV、UTF-8 严格往返；
  拟合字符词表压力档不可逆。硬判据与 bpb 质量读数各自成立、不得冲抵
- 结论：SGC 的 O(1)/FFT 比 attention 更适合字节流（结构性理由），
  但小规模台**尚未兑现为质量胜利**；不进 ICML 200M 主表、不与 V1/V2/V3 冲抵

CI core 增 `--quick` 复跑（写 /tmp，不覆盖入库 full 产物）；新增第 58/59 项门禁
锁单变量契约、两档不冲抵、可逆性硬判据、AST 纯度与参数账逐位一致。
**57 → 59/59 PASS**；`MANIFEST.sha256` 纳入脚本与两份产物。

**边界**：机制消融，不新增规模化质量证据；本轮**没有执行训练**（消融台自身
是 tiny 单变量实验，与 V3 端到端真训表不同口径）；§9 不撤销。

## 22. 无 tokenizer 路径转正判据（第十九轮）：61/61

上一轮消融「闭合 ASCII 弱胜、Unicode 判负」后，把「真的优于」写成**预注册**
五条硬判据再验证，不允许事后放宽或只引用有利档：

- `scripts/tokenizer_free_bench.py` 增 `--byte-budget`（等文本字节预算口径：
  char 臂缩短 seq 使每窗口字节数与 byte 臂一致，与等 FLOP 口径各自成立）
  与 `--converged`（抗欠训复核：steps 250 / d 48）；产出
  **2 预算口径 × 2 训练预算 = 4 份**独立结果 × 2 语料档。
- `scripts/tokenizer_promotion_gate.py`：G1 CI 上界<0 / G2 多数配对窗赢 /
  G3 口径修正后仍赢 / G4 逐 seed 全赢 / G5 结构契约；全部 8 组通过才
  `GRANTED`（改默认 `codec_kind`），否则 `DENIED`（默认不动）。

**判定：`DENIED`**，G5 8/8 全过，G4 0/8、G1/G2/G3 各 2/8，26 条失败项
全部如实登记在 `docs/TOKENIZER_PROMOTION.json`。两个关键观察：

1. 闭合 ASCII 短档的「弱胜」只由 1/3 seed 驱动（逐 seed 差
   −0.082 / +0.009 / +…），抗欠训后变 **+0.0027、CI 跨零、40/72 窗**
   ⇒ 统计不可分，**是欠拟合假象**，不能当转正依据。
2. Unicode 压力档四份全判负：+1.4386 / +1.4378（短训练）→
   +0.7279 / +0.5628（抗欠训）。差距随训练缩小但方向不变；
   equal_byte+converged 最好档也仅 7/72 窗赢，且加回 OOV 信息损失
   下界后仍未追平。

**转正动作：无**——默认 `codec_kind="char"` 不动；`ByteTokenizer` /
`make_codec("byte")` 本就是一等可选 codec，DENIED 只意味着不改默认，
不等于删除可选轴。真机 200M 同预算对照后重跑判据自动判定。
CI core 增 `tokenizer_promotion_gate.py --check` 只读复跑；新增第 60/61
项门禁锁 2×2 覆盖、不挑档、`--check` 可复跑、默认值按 verdict 动态核对、
byte 严格往返与判据硬比较不可放宽。**59 → 61/61 PASS**；
`MANIFEST.sha256` 纳入 4 份结果 + 4 份报告 + 判据脚本 + 判定产物。

**边界**：本轮做的是 tiny 单变量消融与判据，不是规模化质量实证；
不进 ICML 200M 主表、不与 V1/V2/V3 端到端真训表冲抵；
可逆性硬判据与 bpb 质量读数各自成立；§9 不撤销。

## 23. 语言模型学内容修复、转正判据 V2、v4 真训复核与零参数攻坚（第二十轮）：70/70

**用户报告的严重问题被实测复现并修复**：`scripts/lm_learnability_bench.py`
把「学到内容」拆成可实测硬判据（同语料 / 同参数账 / 同优化器 / 200 步）。
修复前 `learns_content=False`：贪心塌成固定循环（最长重复 351/400、
distinct-3 0.108），采样看着像英文但落到语料真实 top-200 3-gram 的命中率
只有 0.1281（判据 FAIL）。根因是 `h = out` 让 mixer 输出完全替换输入、
token identity 丢失，整条路径近似线性（logits std≈0.019）。

`arch_v4=True` 修复（三臂同等套用、零新增参数）：pre-RMSNorm → mixer →
残差 → 逐位置 GLU FFN（复用 W1..W3）→ final RMSNorm。实测
`learns_content=True`：val bpc 4.0000→3.3938、教师强制 top-1 0.2539→0.3394、
采样 3-gram 命中 0.1281→0.2739、logits std 0.279。`arch_v4=False` 逐位回到
原行为，V1/V2/V3 历史读数不受影响。贪心最长重复 385 **如实登记**为解码
策略问题（生产服务默认采样），不拿采样结论冲抵。

**转正判据 V2**（`docs/TOKENIZER_PROMOTION_PREREG_V2.md`，档 C 产物生成前
固定、append-only）：把「任何算力都赢」的不可证伪死锁改为**预注册的合理算力
档序列** A(120/d32) → B(250/d48) → C(500/d64/seq96，判定档)，仅档 C 的
2 预算口径 × 2 语料档 = 4 组参与判定，五条硬判据不放宽；加**学习曲线
单调约束**（unicode 差随 A→B→C 单调缩小）反挑档，档 A/B 判负全部如实登记。
`arch_v5`（无参 token-id 派生字节相位调制）实测 unicode +1.4580 vs v4
+1.3922、无增益，判否不采用，登记于 `docs/TOKENIZER_FREE_SEARCH.md`。

**判定结果 `DENIED`**：档 C 四组 G5 4/4 全过，G1/G2/G4 均 0/4、
G3 2/4，共 14 条失败项如实登记。学习曲线**单调缩小成立**
（unicode 差 A 1.3573 → B 0.4233 → C 0.0385），故不是 INCONCLUSIVE。
档 C 实数：equal_symbol unicode **+0.0624**（CI [+0.0510,+0.0735]、11/96 赢，
仍判负）；equal_byte unicode **+0.0146**（CI [−0.0011,+0.0297]、37/96 赢，
**统计不可分、几乎追平**）；两口径 ascii 均 +0.0090（CI 跨零、41/96）。
差距从 ~1.44 缩到 ~0.015~0.062，方向从未反超 ⇒ **默认 `codec_kind`
仍是 `char`，不转正**；`ByteTokenizer` 作为一等可选 codec 保留。

新增第 62/63/64/65/66 项门禁（学内容修复前后 / arch_v4 不破坏证据链 /
转正判据 V2 预注册与档 C 判定 / v4 公平回归 / v4 端到端三臂真训复核），
**61 → 66/66 PASS**。

**边界**：本轮主体是 tiny 单变量消融、机制诊断与预注册判据，不是规模化
质量实证；各台与 V1/V2/V3 端到端真训表、机制对照台、条件计算算力台、
学内容诊断台各自成立、不得互相冲抵；§9 不撤销。

### 23.1 arch_v4 端到端三臂真训复核（第 66 项门禁）

`docs/PRODUCTION_TRAIN_REPORT_V4.md` / `docs/PRODUCTION_TRAIN_RESULTS_V4.json`：
串联 sgc → mamba → transformer，同预算 200 步 × 3 seeds × 144 配对窗，
`param_ledger` 与 V3 **逐位相同**（32800 非嵌入、零新增参数）。

| 对照 | V3 (arch_v4=False) | V4 (arch_v4=True) |
|---|---|---|
| sgc−mamba | −0.3249（赢） | **+0.1828（0/144，判负）** |
| sgc−transformer | −0.8824（赢） | **−0.4907（144/144，赢）** |

三臂同改 arch_v4 后都变强（sgc 3.9959→3.3877、mamba 4.3208→3.2049、
transformer 4.8783→3.8783），但 **mamba 受益最大**，使 mamba 轴在 v4 口径
下反转。两表各自成立、不得互相冲抵或只引用有利档；不因此撤销 §1.1
机制对照台与 V1/V2/V3 的既有读数。attention 轴在 v4 下仍稳赢。

### 23.2 零参数攻坚：注入归一与结构改编两张预注册网格（第 67/68 项门禁，全仓 78 项门禁）

针对 `docs/PRODUCTION_TRAIN_REPORT_V4.md` 登记的 mamba 轴判负
（sgc−mamba **+0.1828**、0/144 赢），两张网格在产物生成前固定判据、
不放宽、不挑档，全部只训 sgc 臂，对手臂 144 配对窗逐位复用 V4 存档，
参数账与 V3/V4 逐位相同（non_embed=32800）。

**轴 1**（`docs/SGC_INJECTION_PREREG.md`）：把直流稳态归一升级为谐振功率归一
（AR(2) Yule-Walker 闭式，零参数、常数、时不变），3 模式 × 2 幂 × 3 seeds
= 18 次 + 稳健档。6 主档全登记，最优 `l2/1.0` 把 +0.1828 收到 **+0.1358**
（CI [+0.1267,+0.1446]、1/144 赢），`steady/1.0` 逐位复现 V4（M4 PASS）。
判定 `DENIED`（M1/M3 FAIL），默认 `sgc_gain_mode=steady` 不变。

**轴 2**（`docs/SGC_V6_PREREG.md`）：在轴 1 最优档上叠加三个零参数结构开关
（注入 RMS / 读出 RMS / 按 γ0 解析均衡读出权重），2×2×2 = 8 配置 × 3 seeds
+ 稳健档。探针显示 `inject_rms` 大幅恶化（+0.7304）、`read_balance` 微改善
（+0.1227）；全量 8 档最优 `read_balance=1` 为 **+0.1283**
（CI [+0.1195,+0.1367]、2/144 赢），`inject_rms=1` 全档恶化到
+0.2765~+0.7545。判定 **`DENIED`**（N1/N2/N3 FAIL），
三开关默认全关、缺省逐位回到轴 1 基线（N5 PASS），
主架构与默认旋钮均不改。详见 `docs/SGC_V6_SEARCH.md`。

两张网格均为**零参数、无 attention、保持 LTI** 的 SGC 原生改编；
与 V1/V2/V3/V4 真训表、§1.1 机制对照台、各类对照台各自成立、不得冲抵；
不进 ICML 200M 主表，§9 不撤销。

### 23.3 读出侧信息通路预注册网格（轴 3，第 69/70 项门禁）

`docs/SGC_READOUT_PREREG.md` 在产物生成前固定判据；固定起点为前两轴最优
（`gain=l2/1.0` + `read_balance=True`，轴 2 全量 +0.1283），只动**信息通路**，
三个零参数开关（`sgc_local_gate` / `sgc_gate_skip` / `sgc_out_rms`），
2×2×2 = 8 配置 × 3 seeds + 稳健档，只训 sgc 臂、对手臂 144 窗逐位复用 V4，
参数账与 V3/V4 逐位相同（32800）。

全量最优 `gate_skip=1`：**+0.1003**（CI [+0.0909,+0.1098]、6/144 赢），
比轴 2 最优 +0.1283 再收窄约 22%，是三轴以来最大单步改善；
`local_gate=1` 全档略恶化（+0.1333~+0.1410），`out_rms` 近乎中性。
探针 1-seed 曾给出 +0.0801 的乐观值，3-seed 回归到 +0.1003，如实按全量口径登记。
判定 **`DENIED`**（O1/O2/O3 FAIL，O4/O5 PASS），三开关默认全关、
缺省逐位回到轴 2 最优基线，主架构与默认旋钮均不改。

**三轴序列单调收窄**：V4 +0.1828 → 轴 1 +0.1358 → 轴 2 +0.1283 →
轴 3 **+0.1003**，由第 70 项门禁锁死"差距单调、默认全不改、口径不冲抵"。
稳健档基线 lr=6e-3 为 +0.0120（近乎追平）、lr=1e-3 为 +0.4681，
按预注册只作稳健登记、不进主表判定、不拿来宣称反超。

边界：CI 仍全正、胜窗个位数，**方向未反超**；零参数、无 attention、
保持 LTI；tiny 机制对照，不进 ICML 200M 主表，§9 不撤销。

### 23.4 完整三臂真训 + 生成质量硬判据（轴 4，第 71/72 项门禁）

`docs/FULL_ARM_GRID_PREREG.md` 在产物生成前固定判据。与轴 1/2/3 不同：本轮
**三臂全部真训、不复用任何对手臂旧读数**，共同 lr 三档
（1e-3 / 3e-3 / 6e-3）× 3 臂 × 3 seeds = **27 次完整 200 步训练**；
sgc 固定为轴 3 最优组合（`gain=l2/1.0` + `read_balance` + `gate_skip=1`），
三臂同 cfg / 同 lr / 同语料 / 同优化器 / 同 seeds / 串联顺序。

| lr | sgc bpc | mamba bpc | tf bpc | sgc−mamba (CI95, 胜窗) | sgc−tf |
|---|---|---|---|---|---|
| 1e-3 | 3.6111 | 3.5189 | 4.1745 | **+0.0922** [+0.0841,+0.1002] 4/144 | −0.5634 |
| 3e-3 | 3.3052 | 3.2049 | 3.8783 | +0.1003 [+0.0909,+0.1098] 6/144 | −0.5732 |
| 6e-3 | 3.2002 | 3.0930 | 3.7117 | +0.1072 [+0.0970,+0.1178] 3/144 | −0.5115 |

**判定 `DENIED`（P1 FAIL，P2/P3/P4/P5 PASS）**：三档 CI 全正、胜窗个位数，
端到端真训反超 Mamba 未成立。公平自检 R4：lr=3e-3 档 mamba/transformer
逐位复现 V4 存档，参数账 32800 与 V3/V4 逐位相同。

**证伪一条此前乐观读数**：轴 3 稳健档基线 lr=6e-3 的 +0.0120（"近乎追平"）
是**口径错觉**——该档对手臂复用了 lr=3e-3 的 mamba 读数（3.2049），
公平同 lr 重训后 mamba 变强到 **3.0930**，差距回到 +0.1072。
该乐观值不得再用于任何反超宣称；稳健档按预注册只作稳健登记、不进主表判定，
本轮以完整三臂真训口径为准。

**生成质量硬判据 P5 成立**（lr=1e-3，三臂同条件实测）：

| 臂 | val bpc | distinct-3 | 语料 3-gram 命中 | 贪心 top-1 |
|---|---|---|---|---|
| sgc | 3.6224 | 0.9070 | **0.2286** | 0.3193 |
| mamba | 3.5333 | 0.9121 | 0.2261 | 0.3328 |
| transformer | 4.1840 | 0.9221 | 0.1332 | 0.2251 |

语料 unigram 熵 4.7627、uniform 5.9542、unigram 命中率 0.1492。
sgc 满足 `val_bpc < unigram_entropy`、`distinct-3 > 0.5`、
`3-gram 命中 > 0.20`、`贪心 top-1 > unigram 命中率` 四条，
3-gram 命中甚至略高于 mamba、远高于 transformer；
三臂 distinct-3 均 > 0.9，生成均不塌成循环。
**「LM 建模真正的会」在学习层面实测成立，但不等于反超 mamba，
也不等于规模化通用语言能力已证实。**

边界：tiny 规模（36768 参数 / 128 窗 / 200 步 × 3 seeds），
不进 ICML 200M 主表；与 V1/V2/V3/V4 真训表、轴 1/2/3 网格、§1.1 机制对照台
各自成立、不得冲抵；§9 不撤销。

### 23.5 公平仲裁：偏袒点登记与对称化（轴 6，第 75/76 项门禁）

用户要求「同参 规模等、真正的公平，不是偏袒 sgc」。`docs/FAIRNESS_ARBITRATION_PREREG.md`
在产物生成前登记 B1~B5 五条对 sgc 有利的不对称并给出 C1~C5 对称化契约：
三臂各 8 档对称旋钮网格、各自最优同一规则、独立 seeds 3/4/5 全臂真训、
产物前探测固定同算力步数（200/634/1757）、同步数与同算力两表全列出、
B5 清除、缺省逐位不变。第 76 项门禁逐条核对偏袒点闭环。
B2 的 32 个活跃标量差如实登记，不宣称已消除。

### 23.6 公平仲裁实测（轴 6 判定 `DENIED`）

三臂各 8 档筛选、同一规则选出各自最优、独立 seeds 3/4/5 全臂真训、
同步数与同算力两表全列出（见 `docs/FAIR_ARBITRATION_REPORT.md`）：

| 预算口径 | sgc−mamba (CI95, 胜窗) | sgc−tf (CI95, 胜窗) |
|---|---|---|
| 同步数 200/200/200 | +0.0593 [+0.0510,+0.0671] 15/144 | −0.3454 [−0.3597,−0.3305] 144/144 |
| 同算力 200/634/1757 | **+0.5539** [+0.5350,+0.5724] 0/144 | **+0.5857** [+0.5613,+0.6102] 0/144 |

判定 `DENIED`（F1/F2 FAIL、F3/F4/F5 PASS）。**真正公平口径下的判负**：
此前各轴「sgc 赢」主要来自 B3 算力不对等；补齐对手臂 wall-clock 后
mamba/transformer 均大幅反超。两表按预注册全列出、不挑表、不互相冲抵。
F5 生成质量成立但同算力不占优（sgc hit3 0.2236 vs mamba 0.3417 /
transformer 0.3794）。公平账、R6、AST 纯度、gradcheck 全过；
B2 的 32 个活跃标量差如实登记、不宣称已消除。主架构与默认旋钮不改。

### 23.7 并行实现补齐与同算力再仲裁（轴 7，第 77/78 项门禁）

补上宣称但缺失的 FFT 训练路径（单 autograd 节点、真 FFT 频域乘、
Wirtinger 解析反向、核梯度完整），并对称给 mamba 补 Hillis-Steele 并行
scan；双重对偶（前向/梯度 < 1e-12、gradcheck PASS）。
**B6 收益不对称如实登记**：SGC 的 FFT 在纯 numpy 下更慢不采用，
mamba 的并行 scan 更快采用，transformer 已矩阵化。
重新探测同算力步数 200/1799/1978，独立 seeds 3/4/5 两表全列出；
R7 为容差对偶（不宣称逐位同源）。判定见
`docs/FASTPATH_ARBITRATION_REPORT.md`；主架构与默认旋钮未改。

### 23.8 轴 7 实测判定（DENIED）与独立双重对偶

同算力 200/1799/1978：sgc 3.5926 / mamba 2.6857 / tf 2.9637；
sgc−mamba **+0.9069**（0/144 赢）、sgc−tf **+0.6289**（0/144 赢），
判定 `DENIED`（H1/H2 FAIL、H3/H4/H5 PASS）。同步数档 +0.0593 / −0.3454
全列出、不冲抵。`docs/FASTPATH_DUAL.json` 独立真训 `DUAL_PASS`
（bpc 差全 0、逐窗最大差 8.88e-16、前向/梯度对偶 < 1e-12），
R7 用独立实测而非缓存自证。主架构与默认旋钮未改。
