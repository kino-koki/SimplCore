# 预注册 P1–P5 ↔ 判定器机读检查覆盖映射

> 第三十二阶段 E147 机械生成。**不修改 `judge_realtrain.py` 与 `PREREG_REALTRAIN.md` 正文**；目的只是把「哪些判据真机已有机器判定、哪些仍要人工/外部脚本补」写清楚，避免契约虚胖。

机读检查项（取自 `check_p1_p4()` 真实输出，共 **7 项**）：

> 口径说明：`run_lab27.py` 的「契约 13/13」是 **13 个边界输入用例**，不是 13 个检查项；本映射的 7 项是判定器实际产生的机读检查名。E147 初版把两者混同导致 P42 假 FAIL，已修正。

- `P1_A_state_recorded`
- `P1_B_state_recorded`
- `P4_state_fp32`
- `P4_step_forward_duality`
- `P4_no_freq_eviction`
- `P2_A_loss_descent`
- `P2_B_loss_descent`


主判据 P3：`judge_p3()` 用 3 seeds 配对 bootstrap 2000 次算 CI95 与胜窗，规则为「上界 <0 且胜窗 ≥0.60 → PASS」。

## 逐项覆盖

### P1 内核纯度（必要条件，任一失败即整体判负）（预注册 6 条要点）

机读：`P1_A_state_recorded`, `P1_B_state_recorded`

仍需真机补跑/人工填表：
- purity_guard C1–C6（LTI / 无 QKV / softmax / RoPE / 随 L KV）
- init_state() 完整 O(1) 状态 dict
- step() 覆盖 forward() 全部项（E43 已静态对拍）
- 融合系数推理时不是 x 的函数


### P2 训练健康（必要条件）（预注册 3 条要点）

机读：`P2_A_loss_descent`, `P2_B_loss_descent`

仍需真机补跑/人工填表：
- 3 seeds 全部跑完，无 SKIP 冒充 PASS
- 梯度裁剪 1.0 生效（grad_clip 字段已机读但无硬 FAIL 规则）


### P3 收口后实现在**真训口径**下复现云端结论（主判据）（预注册 3 条要点）

机读：`judge_p3()`, `paired_bootstrap()`, `window_wins()`

仍需真机补跑/人工填表：
- （无）


### P4 数值约束复核（E25 解析界的实机验证）（预注册 3 条要点）

机读：`P4_state_fp32`, `P4_step_forward_duality`, `P4_no_freq_eviction`

仍需真机补跑/人工填表：
- L=512/2048 双长度误差不随 L 线性增长
- bf16 谱态误差显著劣化 ⇒ 证实「谱态必须 fp32」


### P5 口径隔离（防冲抵规则）（预注册 3 条要点）

机读：（无）

仍需真机补跑/人工填表：
- 四套口径不得互相冲抵（规则性判据，非数值 FAIL 项）


## 治理说明

- `text_only` 不是缺陷登记，是**真机待办清单**；判定器按预注册只判它能机械判的部分，SKIP 不记 FAIL；
- P5 是防冲抵规则，天然不是数值 FAIL 项；
- 本映射不改 13/13 契约审计、不改 self_test 三档、不改 `build_report` 总判定门。
