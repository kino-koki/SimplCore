# 推送命令草案（阶段二十八，未执行）

状态：**PUSH_PENDING_TOKEN** —— 用户明确「等会儿给 token，你来进行推送」。

```bash
cd /data/workspace/push_ready && git push <authenticated-remote> <commit>:refs/heads/main
# 目标：research/sgc_validation/ 纯增量（A/M），无删除、无 --force
# 凭据由用户在下一轮提供，本阶段不写任何 token 字面量
```

待推送文件：
- `SimplCore_第二十八阶段_完整数值审计_判定器CLI联通_待推送包.md`
- `README_FULL_PAGE_V4.md`
- `run_lab28.py`
- `results28.json`
- `COMMIT_MESSAGE_STAGE28.md`
- `PUSH_COMMAND_DRAFT.md`
- `judge_realtrain.py`
- `run_lab27b.py`
- `results27_after.json`
- `results27b.json`
- `MANIFEST.sha256.local`

要求：基于最新远程 head 做 fast-forward 纯增量提交；先 fetch 确认 research/sgc_validation 仍在；diff 只允许 A/M。
