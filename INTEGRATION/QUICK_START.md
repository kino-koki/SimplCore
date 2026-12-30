# QUICK START：最短可执行路径

> 8 条命令，从"能不能跑"到"是不是全面最优版本"。全部在本轮实跑过；
> 括号内是本环境（2 vCPU / 无 torch / CPU）实测结果。
> 完整背景见 [`PROJECT_MAP.md`](PROJECT_MAP.md) 与
> [`OPTIMAL_VERSION.md`](OPTIMAL_VERSION.md)。

```bash
# 1) 安装与依赖（torch 为可选；无 torch 时相关项按纪律记 SKIP）
pip install -r requirements.txt

# 2) 极大值外推：证伪→新路后，机械核验革命在 L→131072 仍成立
python INTEGRATION/extreme_extrapolation.py --quick
#   4 档、同统计力度、10/10 判定（完整 10 档约 156s，见 EXTRAPOLATION_PROOF.md）

# 3) 革命性迭代：机械核验「最优秀 + 最便宜」仍是单一配置
python INTEGRATION/adaptive_optimal.py
#   (6.4200 bpc, 1.96 us/token)：逐位对偶 2.38e-06，支配全部 4 臂

# 4) 一条命令验收「全面最优版本」——推荐首选
python INTEGRATION/run_optimal_checks.py
#   28 项：26 PASS / 2 SKIP / 0 FAIL（两项 SKIP 均为无 torch；含革命性迭代与极大值外推台架）
#   自动全量磁盘快照 → 串跑 22 个 *_check.py 自证 → 恢复并清理 → 终检

# 5) 追加真实梯度训练与外推类 smoke（可选，约 10s，同样受快照保护）
python INTEGRATION/run_optimal_checks.py --train --json /data/workspace/checks.json

# 6) 整合层自检（纯本地只读）
python INTEGRATION/verify_integration.py

# 7) 推送后全量复核：以远端 git tree 为信任根，抓索引外静默丢失
python INTEGRATION/verify_integration.py --tree <远端 tree 快照.json>

# 8) 一键重建 C++ 加速后端（8 导出，能力逐位等价）
cd research/sgc_validation && ./build_fast.sh
```

## 各命令回答什么问题

| 命令 | 回答 | 边界 |
|---|---|---|
| 2 | 革命是否**可外推到极大值**（闭式复杂度阶 + 共模校正 + L=131072 实测 + 内存墙） | 闭式外推非实测；wall-clock 绝对时间不外推 |
| 3 | 这套版本是否**同时最优秀且最便宜**（C++ 同构实现层翻译，逐位对偶 + 帕累托支配） | 状态轴仍 15968 B；us/token 为同口径台内相对成本 |
| 4 | 这套最优版本现在**还成不成立**（清单、证据、判据、自证） | 缺料记 SKIP，不记 FAIL |
| 5 | **可真实训练**（端到端梯度 tiny smoke）+ 训练脚本链可跑 | tiny smoke ≠ 200M/10h 真机（协议仍 `NOT_EXECUTED`） |
| 6 | 收口层同步、两份清单零失配、覆盖事件闭环、结构导航齐备 | 纯只读，不改任何文件 |
| 7 | `git status` 干净**不等于**远端文件齐全 | 需 tree 快照 JSON |
| 8 | 最便宜的加速路径是否可一键重建 | `.so` 属本地平台产物，不进 git |

## 三条纪律（读之前先知道）

1. **不冲抵**：LM 质量轴与召回精度轴各自成立、并列登记；不能用召回臂
   的强去改写 LM 台的 `DENIED`。
2. **不回填**：`DELIVERY_CHECK.json` / `HEAD_SNAPSHOT.json` 的历史快照
   字段按 `historical_note` 不回填，避免写循环。
3. **不改判负**：`DENIED` 主判据、`NOT_ALL_GATES`、
   `DIAGNOSTIC_NOT_ALL_GATES`、§35 U6、README §9 诚实边界全部保留；
   验收台默认不产生交付物。

完整口径：[`OPTIMALITY_LEDGER.md`](OPTIMALITY_LEDGER.md)。
