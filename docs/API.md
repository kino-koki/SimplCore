# HTTP API（生产部署）

服务入口：`python3 scripts/serve.py --config simplcore/production/defaults.json`
（纯 numpy / stdlib，无 torch；配置可用 `SIMPLCORE_*` 环境变量覆盖）。

INT8 档：`--quantized --quant-profile lossless|balanced`（默认 `lossless`）。
量化产物由 checkpoint 确定性派生为 `<ckpt>.int8-<profile>.npz`，首次启动自动生成；
近无损档误差 <0.1%（压缩约 1.77×），均衡档 <1%（压缩约 3.53×）。
误差超档位阈值自动回退原权重，日志以 `active` 字段如实标注。
计算前反量化为 fp，**不宣称 INT8 算子加速**。

鉴权：设置 `SIMPLCORE_API_KEYS=k1,k2` 后所有 `/v1/*` 请求需带 `X-API-Key`；
未带返回 400 `unauthorized`（`/healthz` `/metrics` 不受限）。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` `/readyz` `/startupz` | k8s 三探针；返回 status/version/backend/vocab/state_bytes/scheduler |
| GET | `/v1/status` | 版本、后端、安全策略、词表 |
| GET | `/metrics` | Prometheus text exposition |
| POST | `/v1/generate` | 一次性生成 |
| POST | `/v1/stream` | SSE 逐 token（`data: {...}`，末尾 `data: [DONE]`；响应带 `Connection: close`，keep-alive 客户端也能正常收到 EOF） |
| POST | `/v1/batch` | 最多 32 条 prompts 批量 |
| POST | `/v1/session/clear` | 清理指定 `session_id` 的常驻状态 |

请求体（`generate`/`stream`）：

```json
{"prompt": "ROMEO:", "max_new_tokens": 32, "temperature": 1.0,
 "top_k": 0, "top_p": 1.0, "seed": 0, "session_id": "chat-1"}
```

响应（`generate`）：

```json
{"text": "...", "tokens": [12, 7], "prompt_tokens": 6,
 "generated_tokens": 32, "state_bytes": 3076,
 "backend": "cpu-numpy", "trace": "...",
 "session_id": "chat-1", "session_steps": 12}
```

**多轮会话**：带 `session_id`（`[A-Za-z0-9_\-:.]{1,128}`）时复用该会话的
**O(1) 常驻状态**，不缓存历史 token；`session_steps` 是状态累计步数（遥测用），
`state_bytes` 恒定。按 API key 隔离，容量上限 + LRU/TTL 淘汰，
`/v1/session/clear` 显式清理。非法 sid → `invalid_session_id`，
跨租户 → `session_forbidden`。

**安全响应头**：`X-Content-Type-Options: nosniff`、`X-Frame-Options: DENY`、
`Referrer-Policy: no-referrer`；5xx 只返回 `detail: "see logs with this trace"`，
内部异常文本不回显客户端。外部 `X-Request-Id` 不合字符集时由服务端生成新
trace，不回显原值。CORS 由 `SIMPLCORE_CORS_ORIGINS` 白名单控制（默认关闭），
`OPTIONS` 预检仅对白名单来源返回 204。`/metrics` 可设
`SIMPLCORE_METRICS_AUTH_REQUIRED=1` 要求 `X-API-Key`。

**错误码**：400 `bad_json` / `bad_request` / `empty_prompt` / `prompt_too_long` /
`prompt_injection` / `content_policy` / `unauthorized` / `bad_batch` /
`invalid_session_id` / `session_forbidden`；
413 `payload_too_large`；429 `rate_limited`；500 `internal_error`；503（排空中）。

**权重完整性**：启动前校验 `ckpt` 的 SHA-256 / 张量指纹；量化产物
（`.int8-<profile>.npz` + `.qinfo.json`）带 `format=simplcore-int8-v1` 与 `sha256`，
格式不符或篡改一律拒绝启动（无清单的旧 ckpt 为唯一兼容例外）。
量化档 `--quant-profile lossless`（漂移 0.005%）/ `balanced`（漂移 <1%、
压缩 2.669×），误差超阈值自动回退原权重；计算前反量化，不宣称 INT8 算子加速。

**治理**：令牌桶限流、并发闸门、请求超时、`X-Request-Id` 追踪、
结构化 JSON 日志（可选 `SIMPLCORE_LOG_FILE` + 轮转）、Prometheus 指标、
启动自检（失败不 ready）、SIGTERM 优雅排空（在途请求完成再看门狗退出）、
非 root 容器、`no-new-privileges`、只读根文件系统、HPA/PDB/探针、
权重由卷挂载（`SIMPLCORE_CKPT`）。

**口径**：推理走 O(1) 常驻状态（与序列长度无关），无 KV cache、无注意力算子；
`scripts/production_readiness_gate.py` 的 168 项门禁逐条验证上述端点与性质，
含 wheel 安装产物、会话治理、16 路并发、429 限流、SIGTERM 排空、
日志轮转、故障注入与 `MANIFEST.sha256` 交付清单。
