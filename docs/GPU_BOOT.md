# 开机就跑：9B 身份 SFT 的一键流程

机器一上电，只有两步；之后不用人守。

## 1. 一条命令（在本机，也就是这个云主机上）

```bash
cd /home/user/ts2sc_work/SimplCore
GPU_SSH_PASS='<新密码>' PYTHONPATH=. python3 -m simplcore.identity.gpu_watch
```

它做四件事，且每步都有标记，失败会写 `FAILED` 文件并把日志拉回本地：

1. 每 60 s 探一次 SSH，机器没开就安静等；
2. 连上后 `git pull` 到 `/root/simplcore_src`（公开仓库，不需要传文件）；
3. `nohup bash scripts/gpu_boot_run.sh` 后台拉起，日志 `/root/runs/identity9b/boot.log`；
4. 轮询到 `metrics.json` 就把指标 SFTP 取回 `data/identity/gpu/metrics.json`。

只想看机器在不在：

```bash
GPU_SSH_PASS='...' PYTHONPATH=. python3 -m simplcore.identity.gpu_watch --probe
# {"tcp": "open", "banner": "SSH-2.0-ContainerSSH", "auth": "rejected: RuntimeError"}
```

`tcp=open` + `auth=rejected` 表示**端口通了但账号/密码被拒**（凭据过期），
`tcp=closed` 表示机器还没开。两种情况的处置完全不同，别混。

用密钥而不是密码：

```bash
GPU_SSH_KEY=/path/id_rsa GPU_SSH_USER=<user> PYTHONPATH=. python3 -m simplcore.identity.gpu_watch
```

## 2. 机器上到底跑什么（`scripts/gpu_boot_run.sh`）

顺序是"先自检、再训练"，避免跑两小时才发现路径错：

| 步骤 | 内容 | 失败时 |
|---|---|---|
| 0 | `torch.cuda.is_available()`、显存、卡名 | 写 `FAILED` 立即退出 |
| 1 | `run_tests`（134 条） | 只打印，不阻断 |
| 2 | `sft9b_gpu --dry-run`（替身模型，3 分钟） | 阻断：代码路径不通就没必要烧卡 |
| 3 | `sft9b_gpu --train`：LoRA r16 / 3 epoch / accum 8 | 阻断 |
| 4 | 打印 `baseline → trained` 的 core / lang / full / 复读、适配器大小 | — |

`dry-run` 是这道流程的关键：它在本机（2 核、无卡）已经跑通，输出的
`adapter_changes_logits=true`、`after_reload` 与 `after_lora` 完全一致，
说明"训练 → 存盘 → 新建模型 → 严格加载 → 复测"这条链没有断点。

## 3. 产出长什么样

```
/root/runs/identity9b/
├── boot.log                 # 全程日志
├── dryrun/dryrun_report.json
├── identity_lora_r16.pt     # 适配器（~23 MB，与 hotswitch 的 23.07 MB 对得上）
├── metrics.json             # baseline / trained / 逐条预测
├── SUMMARY.txt              # 一行结论
└── DONE | FAILED
```

`metrics.json` 的结构和玩具证明一致（`anchor/core/full/verbatim/lang`），
所以 9B 的数字可以直接和 150 万参数替身并排放，不用换尺子。

## 4. 拿回来之后接什么

适配器一落地，蜂群那边就能直接用：

```bash
python3 -m simplcore.swarm.hotswitch     # 用真实适配器文件重新量换人耗时
```

`hotswitch` 的 157 MB / 0.70 s（冷）、35.7 ms（热）现在是按 23.07 MB 的
**真实形状**算的；真训练出来的适配器大小应当落在同一量级，若偏离超过 5%
说明目标集合变了，要重新对账。

## 无人值守：`scripts/arm_boot.sh`（2026-12-03 加）

密码会周期性失效，人不能守着。这条链把三件事叠起来：

1. watcher 每轮**重读** `~/.gpu_ssh`，改完密码下一轮生效（不用重启进程）；
2. 默认 `--timeout 0`，一直等，不会三小时后自己放弃；
3. `arm_boot.sh` 后台常驻并在进程退出后 30 s 重拉，同时写 `heartbeat.json`。

```bash
bash scripts/arm_boot.sh            # 装好并启动
bash scripts/arm_boot.sh --status   # 看 pid 与最近日志
bash scripts/arm_boot.sh --stop
```

实跑记录（2026-12-03 11:26Z）：已 armed，pid 落地，heartbeat 正常；随后每轮日志为
`AuthenticationException`——**端口通、凭据被拒**，等新密码写入 `~/.gpu_ssh` 后自动接上。
