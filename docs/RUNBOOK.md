# 生产运行手册（Runbook）

适用范围：`simplcore/production` 纯 numpy 服务层；**不含**端到端真训质量实证，
也不含 GPU/DCU 实机跑分。SLO 与告警见 `deploy/k8s/alerts.yaml`。

## SLO 口径
- 可用性：`up{job="simplcore"} == 1`，readyz 连续失败 2 分钟触发 critical。
- 错误率：5xx / 总请求 5 分钟窗口 >1% 触发 warning。
- 限流比：`simplcore_rate_limited_total` / 总请求 >5% 持续 10 分钟 → 扩容或调 qps。
- 延迟：无内置 SLO 直方图（当前指标为 counter/gauge/分位数），上线前需按实际
 负载补 latency SLI；不得从合成读数外推。

## 启动前置（任一不满足即拒绝启动）
1. 权重 + 同目录 `.manifest.json`（SHA-256 / 张量指纹 / `itos` 词表）；
2. 缺权重时**不会**生成随机权重，除非显式 `SIMPLCORE_ALLOW_BOOTSTRAP=1`（仅开发）；
3. 启动自检一次真实前向失败 → `ready=False`，三探针返回 503。

## 实例不可用
`kubectl get pods -l app=simplcore` → `kubectl describe pod` →
`kubectl logs <pod> --previous`；常见原因：权重挂载缺失 / manifest 不匹配
（日志 `拒绝启动`）、只读根文件系统下写日志路径（把 `SIMPLCORE_LOG_FILE`
指到 `/tmp`）、HPA 缩容到 PDB 下限以下。

## 错误率升高
看结构化日志 `request_failed` 的 `trace` 与 `err`（客户端只收到
`"see logs with this trace"`，**不回显内部异常**）；对照
`simplcore_errors_total{code,err}` 与 `simplcore_guard_checks_total`。

## 限流 / 背压
- 429 `rate_limited`：令牌桶 `SIMPLCORE_RATE_LIMIT_QPS` 触顶；
- 429/503 `overloaded`/`service_draining`：并发闸门或排空中；
- `simplcore_connection_rejected_total > 0`：HTTP 线程触顶
  （`SIMPLCORE_MAX_THREADS`），新连接被立即关闭，属预期背压行为；
- 慢速/半开连接由 `SIMPLCORE_SOCKET_TIMEOUT_S` 断开，不占线程。

## 扩缩与回滚
HPA 2→10 副本，扩容稳定窗 60s、缩容 300s，PDB `minAvailable: 1`。
回滚：`kubectl rollout undo deployment/simplcore`；**权重与词表必须同版本**
（manifest 自带 `itos`），回滚镜像时同步回滚 PVC 中的权重，否则 token↔字符
错位。回滚后依次验证 `/startupz`、`/readyz`、`/v1/status` 的 `vocab`，
再用固定 seed 的 `/v1/generate` 与上一版本比对 tokens 逐位一致。

## 发布与完整性
`make wheel` → `make sbom` → 核对 `docs/SBOM.json` 的 wheel SHA-256 与
`MANIFEST.sha256`；CI `package` job 上传 wheel 与 SBOM 为 artifact。
CI 工作流远端启用需带 `workflow` scope 的 token（`make install-ci`）。

## 明确未覆盖（不得据此宣称生产整体就绪）
端到端真训与标准 benchmark（1B/15h 的算力预算与两阶段计划已可复算、0.5B/10h 的 6·N 硬边界与哈希硬路由梯度已可复算、
200M/10h 三臂串联协议与 O(1) 状态迁移已可一键执行/复算（真机待跑）、
JEPA 理念的 SGC 化可选模块、四台微缩对照（含预注册消融矩阵）与四条可证命题已可复跑（不进缺省服务路径）、53 项门禁矩阵自描述（耗时机器产出、三类分组覆盖、写后自检）、
`scripts/repo_state.py` 实态自证与 `scripts/verify_deliverables.py` 交付物核验（CI core/package job 均已接入，且 `check_ci_equiv.py` 保证每条 CI 命令被本地核验认领）、无 tokenizer 单变量消融台、可逆性硬判据与转正预注册判据（DENIED，默认不转正）、arch_v4 学内容修复与诊断台、
但未执行，见 `docs/PRETRAIN_TO_ALIGNMENT_PLAN.md`；tiny 级三臂真训已由
`docs/PRODUCTION_TRAIN_REPORT_V3.md` 与三套共同 lr 网格
（`PRODUCTION_TRAIN_LRGRID*.md`，v1/v2 按各自升级前口径读）单独登记，规模化与标准 benchmark 仍缺）、GPU/DCU 内核实机跑分、多实例分布式状态同步、
跨可用区容灾演练、真实负载压测与容量模型、联网依赖漏洞扫描、
蓝绿/金丝雀发布流水线、审计日志长期归档与合规报表。

因此本门禁的 100% 是**工业可用工程断言的完成度**，不是整体生产可用度
100%；上线前仍需逐项补齐上述范围外工作。
