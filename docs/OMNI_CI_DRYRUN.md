# 本地 CI 预演

> 从 `.github/workflows/ci.yml` 解析步骤顺序执行，逐条登记 rc 与墙钟。**本地预演 ≠ 远端 CI 实际运行**（后者仍 `NOT_EXECUTED`）。

共 87 步：执行 10、跳过 77、单步超时 300s；两份 ci.yml 步骤一致：True。

结论：**PASS**（D1=True / D3=True）。

| # | 步骤 | rc | 秒 |
|---|---|---|---|
| 1 | Install minimal deps | SKIP |  |
| 2 | Byte-compile every Python file | SKIP |  |
| 3 | Naming policy guard (torch-free) | SKIP |  |
| 4 | Production readiness gate (torch-free) | SKIP |  |
| 5 | Omni SGC integration gate (torch-free, read-only) | 0 | 2.93 |
| 6 | Omni bitwise duality, chunk resume & state accounting (torch-free) | 0 | 10.19 |
| 7 | Repository state self-check | SKIP |  |
| 8 | Deliverables verification (manifest + repo state) | SKIP |  |
| 9 | Tokenizer-free ablation (quick, single-variable contract) | SKIP |  |
| 10 | Tokenizer promotion gate (preregistered, read-only) | SKIP |  |
| 11 | LM learnability diagnosis (read-only) | 0 | 2.76 |
| 12 | Tokenizer promotion V2 (preregistered budget C, read-only) | SKIP |  |
| 13 | SGC injection prereg search (read-only) | SKIP |  |
| 14 | SGC zero-param structure search (read-only) | SKIP |  |
| 15 | SGC readout path prereg search (read-only) | SKIP |  |
| 16 | Full three-arm grid prereg (read-only) | SKIP |  |
| 17 | SGC convergence/search prereg (read-only) | SKIP |  |
| 18 | Fair arbitration prereg (read-only) | 0 | 4.61 |
| 19 | Fastpath arbitration prereg (read-only) | SKIP |  |
| 20 | Fastpath dual check (read-only) | SKIP |  |
| 21 | Two-axis LM/longctx prereg + contracts (read-only) | 0 | 4.71 |
| 22 | Inner-lever dual (read-only, writes dual json) | SKIP |  |
| 23 | Native cold-store dual (read-only) | SKIP |  |
| 24 | Native breakthrough prereg (read-only) | SKIP |  |
| 25 | Cold-store attack prereg + contracts (read-only) | SKIP |  |
| 26 | Rho-ladder dual (read-only, writes dual json) | SKIP |  |
| 27 | Rho-ladder prereg + contracts (read-only) | SKIP |  |
| 28 | Source-chain wiring probe (read-only) | SKIP |  |
| 29 | Capacity wiring dual (read-only, writes dual json) | SKIP |  |
| 30 | Capacity wiring prereg (read-only) | SKIP |  |
| 31 | Keyed long-range corpus dual (read-only, writes dual json) | SKIP |  |
| 32 | Keyed corpus prereg + contracts (read-only) | 0 | 3.51 |
| 33 | Source wiring static audit (read-only, no torch) | SKIP |  |
| 34 | Cold-store keyed dual (read-only, writes dual json) | SKIP |  |
| 35 | Cold-store keyed prereg (read-only) | 0 | 3.88 |
| 36 | Table-eviction dual (read-only, writes dual json) | SKIP |  |
| 37 | Table-eviction prereg (read-only) | 0 | 3.63 |
| 38 | Soft-gate dual (read-only, writes dual json) | SKIP |  |
| 39 | Soft-gate prereg (read-only) | SKIP |  |
| 40 | Diff-table dual (read-only, writes dual json) | SKIP |  |
| 41 | Diff-table prereg (read-only) | SKIP |  |
| 42 | Selective-addr dual (read-only, writes dual json) | SKIP |  |
| 43 | Selective-addr prereg (read-only) | SKIP |  |
| 44 | Context-hash dual (read-only, writes dual json) | SKIP |  |
| 45 | Context-hash prereg (read-only) | SKIP |  |
| 46 | Context-write dual (read-only, writes dual json) | SKIP |  |
| 47 | Context-write prereg (read-only) | SKIP |  |
| 48 | Context-write interaction prereg (read-only) | SKIP |  |
| 49 | Provenance guard dual (writes dual json) | SKIP |  |
| 50 | Provenance guard prereg (read-only) | SKIP |  |
| 51 | Provenance train-guard prereg (read-only) | SKIP |  |
| 52 | Provenance decision-grid prereg (read-only) | SKIP |  |
| 53 | Provenance fixed-baseline / net-gain prereg (read-only) | SKIP |  |
| 54 | Provenance intersection prereg (read-only) | SKIP |  |
| 55 | BPE ladder scale prereg (read-only) | SKIP |  |
| 56 | BPE scale extrap prereg (read-only) | SKIP |  |
| 57 | Pole spectrum scale prereg (read-only) | SKIP |  |
| 58 | Iso compute anchor prereg (read-only) | SKIP |  |
| 59 | Hash route scale prereg (read-only) | 0 | 4.14 |
| 60 | Total-fair dual (read-only, writes dual json) | SKIP |  |
| 61 | Total-fair prereg (read-only) | SKIP |  |
| 62 | Claims index check (static, 8 gates) | SKIP |  |
| 63 | Fastpath wiring check (static, 8 gates) | SKIP |  |
| 64 | Install CI asset then entrypoint check (static, 8 gates) | SKIP |  |
| 65 | CI static equivalence check | 0 | 2.6 |
| 66 | Fresh checkout reproduction check (static, 8 gates) | SKIP |  |
| 67 | Complex gradient check (8 gates, finite-diff) | SKIP |  |
| 68 | Variable-delay learnability check (8 gates, static) | SKIP |  |
| 69 | Damp2 LM evidence check (8 gates, static) | SKIP |  |
| 70 | Wall-clock LM evidence check (8 gates, static) | SKIP |  |
| 71 | Fixed-step reproducibility check (8 gates, static) | SKIP |  |
| 72 | Final aligned evidence check (8 gates, static) | SKIP |  |
| 73 | Strict equal-cost evidence check (8 gates, static) | SKIP |  |
| 74 | Turnaround condition audit check (8 gates, static) | SKIP |  |
| 75 | Complex-pole mechanism check (8 gates, static) | SKIP |  |
| 76 | Fused IIR burst-stream capability check (8 gates, static) | SKIP |  |
| 77 | Unified stream core check (8 gates, static) | SKIP |  |
| 78 | Concurrent stream serving check (8 gates, static) | SKIP |  |
| 79 | Semantic association evidence check (8 gates, static) | SKIP |  |
| 80 | LTV expressivity diagnosis (forward-only, no training) | SKIP |  |
| 81 | Build wheel (no build isolation, offline-safe) | SKIP |  |
| 82 | Generate SBOM | SKIP |  |
| 83 | Verify publish manifest (bidirectional + required artifacts) | SKIP |  |
| 84 | Install torch (CPU) for full checks | SKIP |  |
| 85 | Architecture self-check | SKIP |  |
| 86 | Full pytest suite | SKIP |  |
| 87 | Pipeline verification (quick) | SKIP |  |

## 跳过项口径

- `pip install`：本地依赖已具备；
- `make state` / `make deliverables`：依赖完整 git 历史，由本地初始提交后单独核验；
- `--dual` 步骤：产物类耗时步骤，默认排除，`--include-dual` 可显式纳入；
- 全仓 `compileall`：首次全量预演 120s 超时（沙盒 IO 限制），本轮单独以 600s 复跑并登记；
- 本次 `--only-checks=True`、`--only=Omni SGC integration gate,Omni bitwise duality,Keyed corpus,Two-axis LM/longctx,Cold-store keyed,Table-eviction,Hash route scale,Fair arbitration,CI static equivalence,LM learnability diagnosis`：范围外步骤登记为未执行，不计入 D1；**不冒称全量 CI 已通过**；

## 边界

- 预演只证明本地 torch-free 门禁未因 `state_bytes` 口径修正而回退；
- 远端 CI workflow 实际运行结果、torch 三形式逐位对偶、规模化真训仍为 `NOT_EXECUTED`；
- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 冲抵。
