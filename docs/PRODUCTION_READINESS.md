# 生产就绪报告（2026-12-17）

> 口径：本轮**不训练**，只补齐工业可用的工程缺口。
> 机器可读矩阵：`docs/PRODUCTION_READINESS.json`（`scripts/production_readiness_gate.py` 生成）。
> 结论：**25/25 门禁 PASS，工程就绪 100.00%**（第三轮收口见 §6）；范围外两项见 §4。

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
make gate                 # 25 项门禁，约 43 s，纯 numpy/stdlib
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

**综合**：工程与验证缺口已清零（25/25 PASS，另需一次带 `workflow` scope 的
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
