# HTTP API（生产部署）

服务入口：`python3 scripts/serve.py --config simplcore/production/defaults.json`
（纯 numpy / stdlib，无 torch；配置可用 `SIMPLCORE_*` 环境变量覆盖）。

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` `/readyz` `/startupz` | k8s 三探针；返回 status/version/backend/vocab/state_bytes/scheduler |
| GET | `/v1/status` | 版本、后端、安全策略、词表 |
| GET | `/metrics` | Prometheus text exposition |
| POST | `/v1/generate` | 一次性生成 |
| POST | `/v1/stream` | SSE 逐 token（`data: {...}`，末尾 `data: [DONE]`） |
| POST | `/v1/batch` | 最多 32 条 prompts 批量 |

请求体（`generate`/`stream`）：

```json
{"prompt": "ROMEO:", "max_new_tokens": 32, "temperature": 1.0,
 "top_k": 0, "top_p": 1.0, "seed": 0}
```

响应（`generate`）：

```json
{"text": "...", "tokens": [12, 7], "prompt_tokens": 6,
 "generated_tokens": 32, "state_bytes": 3076,
 "backend": "cpu-numpy", "trace": "..."}
```

**错误码**：400 `bad_json` / `bad_request` / `empty_prompt` / `prompt_too_long` /
`prompt_injection` / `content_policy` / `unauthorized` / `bad_batch`；
413 `payload_too_large`；429 `rate_limited`；500 `internal_error`；503（排空中）。

**治理**：令牌桶限流、并发闸门、请求超时、`X-Request-Id` 追踪、
结构化 JSON 日志、Prometheus 指标、SIGTERM 优雅排空、非 root 容器、
`no-new-privileges`、只读根文件系统、HPA/PDB/探针。

**口径**：推理走 O(1) 常驻状态（与序列长度无关），无 KV cache、无注意力算子；
`scripts/production_readiness_gate.py` 逐条验证上述端点与性质。
