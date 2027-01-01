# QUICK START：最短可执行路径

> 12 条命令，从"能不能跑"到"是不是全面最优版本"。全部在本轮实跑过；
> 括号内是本环境（2 vCPU / 无 torch / CPU）实测结果。
> 唯一活入口与全部边界见 [`FINAL_DELIVERY.md`](FINAL_DELIVERY.md)；
> 完整背景见 [`PROJECT_MAP.md`](PROJECT_MAP.md) 与
> [`OPTIMAL_VERSION.md`](OPTIMAL_VERSION.md)。

```bash
# 1) 安装与依赖（torch 为可选；无 torch 时相关项按纪律记 SKIP）
pip install -r requirements.txt

# 2) 证据链收敛 guard：落盘跨进程 + 编译档/并发（约 12s）
python INTEGRATION/robustness_convergence.py --phase guard
#   正式全档约 19s，见 CONVERGENCE.md

# 3) 流式无限长 guard：非均匀分段 + 状态持久化（约 3s）
python INTEGRATION/streaming_infinity.py --quick
#   正式 4M 档约 13s，见 STREAMING_INFINITY.md

# 4) 1M 实测 + 流式续跑（guard 档，约 5s）
python INTEGRATION/ultimate_scale.py --phase million --no-python-dual
#   完整 Python 对偶约 130s，见 ULTIMATE_SCALE.md

# 5) 3 seeds 共模校正 + bootstrap CI（约 9s）
python INTEGRATION/ultimate_scale.py --phase seeds

# 6) 极大值外推：证伪→新路后，机械核验革命在 L→131072 仍成立
python INTEGRATION/extreme_extrapolation.py --quick
#   4 档、同统计力度、10/10 判定（完整 10 档约 156s，见 EXTRAPOLATION_PROOF.md）

# 7) 革命性迭代：机械核验「最优秀 + 最便宜」仍是单一配置
python INTEGRATION/adaptive_optimal.py
#   (6.4200 bpc, 1.96 us/token)：逐位对偶 2.38e-06，支配全部 4 臂

# 8) 一条命令验收「全面最优版本」——推荐首选
python INTEGRATION/run_optimal_checks.py
#   32 项：30 PASS / 2 SKIP / 0 FAIL（两项 SKIP 均为无 torch；含革命/外推/1M/3seeds/流式/收敛台架）
#   自动全量磁盘快照 → 串跑 22 个 *_check.py 自证 → 恢复并清理 → 终检

# 9) 追加真实梯度训练与外推类 smoke（可选，约 10s，同样受快照保护）
python INTEGRATION/run_optimal_checks.py --train --json /data/workspace/checks.json

# 10) 整合层自检（纯本地只读）
python INTEGRATION/verify_integration.py

# 11) 推送后全量复核：以远端 git tree 为信任根，抓索引外静默丢失
python INTEGRATION/verify_integration.py --tree <远端 tree 快照.json>

# 12) 一键重建 C++ 加速后端（8 导出，能力逐位等价）
cd research/sgc_validation && ./build_fast.sh
```

## 各命令回答什么问题

| 命令 | 回答 | 边界 |
|---|---|---|
| 2 | 结论是否**不依赖单进程/优化档**（落盘跨进程、4 档编译、并发、误差诊断） | guard 档缩短 L；负对照如实登记不交付 |
| 3 | 分段方式是否无关、状态能否**序列化恢复续跑**（流式无限长） | quick 档延迟长度判据到完整证据 |
| 4 | **L=1M 实测**与 16 段流式续跑是否逐位一致 | guard 档延迟 Python 对偶到完整证据 |
| 5 | 共模校正优势是否跨 **3 seeds** 稳定且 CI 全正 | 统计力度见完整证据 |
| 6 | 革命是否**可外推到极大值**（闭式复杂度阶 + 共模校正 + L=131072 实测 + 内存墙） | L=1G 仍为闭式外推；wall-clock 绝对时间不外推 |
| 7 | 这套版本是否**同时最优秀且最便宜**（C++ 同构实现层翻译，逐位对偶 + 帕累托支配） | 状态轴仍 15968 B；us/token 为同口径台内相对成本 |
| 8 | 这套最优版本现在**还成不成立**（清单、证据、判据、自证） | 缺料记 SKIP，不记 FAIL |
| 9 | **可真实训练**（端到端梯度 tiny smoke）+ 训练脚本链可跑 | tiny smoke ≠ 200M/10h 真机（协议仍 `NOT_EXECUTED`） |
| 10 | 收口层同步、两份清单零失配、覆盖事件闭环、结构导航齐备 | 纯只读，不改任何文件 |
| 11 | `git status` 干净**不等于**远端文件齐全 | 需 tree 快照 JSON |
| 12 | 最便宜的加速路径是否可一键重建 | `.so` 属本地平台产物，不进 git |

## 三条纪律（读之前先知道）

1. **不冲抵**：LM 质量轴与召回精度轴各自成立、并列登记；不能用召回臂
   的强去改写 LM 台的 `DENIED`。
2. **不回填**：`DELIVERY_CHECK.json` / `HEAD_SNAPSHOT.json` 的历史快照
   字段按 `historical_note` 不回填，避免写循环。
3. **不改判负**：`DENIED` 主判据、`NOT_ALL_GATES`、
   `DIAGNOSTIC_NOT_ALL_GATES`、§35 U6、README §9 诚实边界全部保留；
   验收台默认不产生交付物。

云端实时复核（免手工导出 tree 快照）：
`GH_TOKEN=<token> python INTEGRATION/verify_integration.py --remote`，
token 只从环境变量读取，不落盘；本机 CI 资产就绪但远端启用需带
`workflow` scope 的 token（`CI_WORKFLOW_SCOPE_AUDIT` 已实证不可绕过）。

完整口径：[`OPTIMALITY_LEDGER.md`](OPTIMALITY_LEDGER.md)。
