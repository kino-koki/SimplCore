## R16 独立复现：永远便宜且优雅（append-only）

撤回 repro/independent_r15 的 O(N) sidecar 路线；回归 §0 SMM-SGC 融合（记忆与计算同一个 d×d 代数对象）。8M 上下文 MQAR 检索 acc=1.0，总存储恒 68,424 B（S 32,768 B），零训练、零档案、零指针头。逐字复述仍不可达（香农），详见 repro/independent_r16/R16_结论.md。
