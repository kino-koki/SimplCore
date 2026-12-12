# 第十九～二十六轮 推送说明

## 这八轮的状态

第十九轮（读出端吸收进主干）、第二十轮（三道结构性硬墙核对）、
第二十一轮（两道墙的可证伪预测实证）、第二十二轮（合并前语义冲突核对）、
第二十三轮（GATE-2 逐深度最差桶解析先验）、第二十四轮（R23 漏项复算与 §43 修正）
与第二十五轮（构造上界→习得证据、指纹容量墙、LTI 延迟峰证伪）
全部产物**已在本地完成并自检**，
但**没有推送到 GitHub**。原因不是实验没做完，而是凭证：

- 第十八轮推送完成后，一次性 `GIT_ASKPASS` 回调脚本已删除，临时克隆已清理，
  全工作区 token 形态扫描为 0 命中。
- 那个 PAT 此前在对话中明文出现过，已多次建议**撤销并重新生成**；
  本轮不把它重新写回工作区、也不复用。
- 当前没有新的凭证 ⇒ 不具备推送条件。

**请按已泄露处理并立即撤销**：
GitHub → Settings → Developer settings → Personal access tokens → Revoke，
然后重新生成。这一步与推不推第十九轮无关，都应该做。

## 线上现状（2026-12-12 核查）

| ref | commit |
|---|---|
| `main` | `79cc6e78`（比第十八轮的基底 `722af41c` 又前进了） |
| `research/gated-readout-round18` | `0ccc89c`，父 `722af41c` |
| `research/gated-readout-round14` | `a7020e2`，父 `ce4138f` |

⚠️ 云端 `main` 在 `722af41c → 79cc6e78` 之间的改动内容**本环境未核对**。
推送前请先看一眼这段 diff，确认与 `research/gated_readout/` 没有语义冲突。

## 本机推送（用你自己的凭证，不经过对话）

### 方式 A：git 命令行（推荐）

```bash
# 1) 取最新 main 与本目录
git clone https://github.com/kino-koki/SimplCore.git simplcore-push
cd simplcore-push
git checkout -b research/gated-readout-round19 origin/main

# 2) 把交付包里的 research/gated_readout/ 整个目录拷进来
#    （解压 SimplCore_第十九轮_融合模块.zip，取其中 research/gated_readout/）
cp -r /path/to/extracted/research/gated_readout ./research/

# 3) 核验改动范围：应只显示 research/gated_readout/
git status --short
git add research/gated_readout
git diff --cached --stat

# 4) 提交并推送
git commit -m "research(round19): absorb the readout into the main trunk via a phi_q-conditioned gate (D*r instead of D^2 params); 15 contracts OK"
git push -u origin research/gated-readout-round19
```

凭证请用本机 credential helper / SSH key / 新生成的 PAT，
**不要写进 URL、`.git/config` 或任何要交付的文件**。

### 方式 B：GitHub Web

在仓库页面切到 `main` → 新建分支 `research/gated-readout-round19`
→ 上传 `research/gated_readout/` 下的 19 轮文件 → 提交。

## 推送后建议核验

```bash
# 相对新基底 main，改动应只含本目录
git diff --stat origin/main..research/gated-readout-round19
# 应显示 19 轮新增/更新的文件，且目录外为 0
```

## 本轮新增/更新的文件

第十九轮新增：`round19.py`、`finalize_round19.py`、`results_round19.json`、
`round19.png`、`复测结论_十九轮.md`、`总报告_十九轮.md`、`PUSH_README.md`。

第二十轮登记新增（**无新实验**）：`wallcheck.py`、`results_wallcheck.json`、
`wallcheck.png`、`三道结构性硬墙_对齐登记.md`、`总报告_二十轮.md`。

第二十一轮实证新增：`round21.py`、`results_round21.json`、`round21.png`、
`复测结论_二十一轮.md`、`总报告_二十一轮.md`。

第二十二轮收尾新增（**无新实验**）：`merge_audit.py`、`evidence_round22.json`、
`results_round22.json`、`合并前语义冲突核对_二十二轮.md`、`总报告_二十二轮.md`。

第二十三轮新增：`round23.py`、`results_round23.json`、`round23.png`、
`GATE2逐深度解析_二十三轮.md`、`总报告_二十三轮.md`、
**`PUSH_MANIFEST.json`（推送 dry-run 清单）**。

更新：`README.md`、`INTEGRATION_SPEC.md`（§6 挂账结清、§8 toy 实证、
§9 新增 1M 两道闸门）、`PUSH_NOTE.md`、`PUSH_README.md`、总报告主文件
`便宜_纯SGC_内容寻址_本地实践.md`（新增 §40 / §41 / §42 / §43、
最终裁决第 17–20 条、截至第二十 / 二十一 / 二十二 / 二十三轮的四版一句话）。

## `PUSH_MANIFEST.json`：给凭证后照此表逐文件校验

| 项 | 值 |
|---|---|
| 待推文件 | **以 `PUSH_MANIFEST.json` 为准**（动态生成，逐轮新增文件会自动纳入） |
| 与 `main@79cc6e78` 路径重叠 | **0**（合并无文件冲突） |
| 逐文件校验 | 全部 `sha256` + 字节数一致 ✓ |
| 清单含自身 | 否（`self_excluded=true`，避免循环哈希） |
| 生成方式 | `results_round23.json` 与图定稿后**重新扫目录**，哈希对应磁盘最终字节 |
| 凭证 / 联网 / 副作用 | **零**（dry-run，本地生成） |

复现：`python3 round23.py` 会重算并覆盖该清单。旧 PAT 按已泄露处理并 Revoke。

## 云端前进范围已核对（上一轮挂账，本轮补上）

`git compare 722af41c...79cc6e78`：**ahead 1 commit**、**84 文件**、
`79cc6e78 audit(known-arch)`（即 `CLAIM_STATUS.md` v69–v70 决定性降级），
**与 `research/gated_readout/` 零路径重叠** ⇒ 合并无文件冲突。
该 commit 的「质量 106–113% / 状态 400% / 检索约 50×」与墙二口径一致。

**§6 挂账已于第二十二轮结清**：`docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md`、
`R62_G9_VALIDATION.json`、`scripts/r62_g9_gate_probe.py` 均已读到 ——
「影子门 / router」是 **MoE 专家发布门**（`G_shadow_*` / `router.proj` 作用在
`UnityModel` 专家散射层），与我们的 `readout_rms_gated` / `φ_q` 门
**零语义重叠、命名不撞车、无需合并成单开关**。
合并前主仓库侧只剩一句话检查：确认 `unity/` 命名空间下无同名 `readout_rms_gated`。
详见 `合并前语义冲突核对_二十二轮.md`。

**用户贴的仓库页面是旧快照**（`00bac40 · Dec 3` / `2 Branches`），
实际 `main@79cc6e78` / 3 个 ref；页面 README 的
`docs/RTX4090D_*` 与 `scripts/train_tuan_*_4090d.sh` 在当前 tree 均不存在，
「1B×24h 对照 Mamba2」已收敛为 `campaign.py` 的「2B×24h 历史口径 / 解析账本示例」。
`campaign.py` 明写 24h 单卡仅 **~0.3B tokens**、仓库不含实机跑数
⇒ 墙二「≥1B token」还差 **3.33×**，硬闸门一项未过。

**第二十三轮把最后两笔挂账也清了**：
① `docs/R64_G9_JOINT_ABLATION_CONTRACT.md` 层级词 0 命中 ⇒ R62 判定不变
（仍是 unity/MoE 发布门），且自身 Δ² 30/30 False / 需第 7 步回滚 / `NOT_ACHIEVED`；
② 第二十一轮欠的「GATE-2 分档与逐深度最差桶」中**解析上能算的部分**已算
（层累积 d\*=2 / d=8；`ρ_max=0.9999`、L=1M 下 depth 0.25 残余 1e−32.6
vs 0.75 的 1e−10.9，差 ≈e⁻⁵⁰）。GATE-2 三档**全部留空待 GPU 实测**，
因为 `RETRIEVAL_BOUND.md` §4 明写 SNR 不预测具体成功率。
⇒ **本地线到头**：给凭证即推，或换环境跑 1M / 340M 多层 A/B / ≥1B token。

## 第二十四轮：上面那句「到头」被收回

用户一句「肯定还没到头啊」命中：复核 `round19.py:221–222` 发现 R23 漏了
`w_s = ks_s · mix_w_s` 里的 query 条件聚合权重。复算（18/18 PASS）：
乘性门 `mix∈[λ,1]` 是结构硬上界 ⇒ 最多 `2×` 增益，1M 最差桶
`2.669e−37 → 5.337e−37`；抵消衰减需 **84.21 nat** 而乘性门只有
**0.693 nat**（差 121×）。但 **log-space 加性门能抬回**（破 purity）、
**定容 hash 旁路能绕开**（破单状态）⇒ §43.5 收窄为「只在当前乘性门实现下成立」，
并给出可证伪判据：保持 LTI+纯度+单状态时上界 `5.34e−37`，
GATE-2 实测显著高于它即可判定架构越界。新增 `round24.py` /
`results_round24.json` / `round24.png` / `R23漏项复算_二十四轮.md` /
`总报告_二十四轮.md`，§44 与最终裁决第 21 条。

本轮**不宣布到头**：本地还剩「加性门能否学出 84 nat logit 范围」、
「多基混合核响应重算」、「X-* 五闸门代理判据」三条可做。

## 第二十五轮：上面三条都做掉了

`round25.py` / `results_round25.json`（**27/27 PASS**，两次运行逐位一致）/
`round25.png` / `习得证据与容量墙_二十五轮.md` / `总报告_二十五轮.md`，
§45 与最终裁决第 22 条。

- **84 nat 只是固定 ρ 口径**：按 `ρ^L=e^{−α}` 归一口径，1M 只需 **15.41 nat**
  （差 5.5×）；固定口径 crossover ≈ `L=1.24e5`。两口径必须分列。
- **新墙：指纹 r 维容量** —— 1M 需 `r≈1.6·2logL≈44`，`round19` 用 8/16，
  连「认出目标」都做不到。
- **两处反直觉真结果**：`sign()` 二值化是硬判决去噪（可分率与习得 Δg 都优于
  连续投影）；R19 实际指纹反而是最好的 logit 门。
- **剪刀差**：手写 Adam 真训，习得 Δg `6.42→6.10→5.03` 随 L 下降、
  required `5.79→7.15→8.53` 随 L 上升，缺口 `−0.63→+1.05→+3.49`，
  **临界 L\* 落在 toy 64~256 之间**。
- **第四条路证伪**：K=32 固定 LTI 字典拟不出远距延迟峰（L≥1024 时 R²≤0），
  绕开衰减仍只剩**加性门 / hash 旁路**两条。
- **五闸门代理表**：五条实机状态全部 `BLOCKED`，`X-throughput` 标 `LEDGER ONLY`。

⇒ 闸门链收成 5 层；R24 的 `5.34e−37` 越界判据不变，但补上了
「为什么学不出来」的机制。**这轮仍不宣布到头**，但本地可做的已变成参数扫描，
真正的下一步（GATE-2 1M / ≥1B token 真实语料 / fused kernel 吞吐）需换环境。

## 未做事项（原样保留，且第二十轮把其中一部分升级为硬闸门）

- 等参数 ±5%、≥1B token、多 seed、真实语料、ppl 不劣于 Transformer、
  实测吞吐闸门（G3/G4/G5、L0–L4）——**一项未过**
- 1M needle 实测（GATE-2 分档），`at_chance` 不算赢
- 默认 `logfreq` 字典修复上线（构造期数值质量门仍以 warning 放行）
- PyTorch 运行时实现（沙盒无 torch），见 `INTEGRATION_SPEC.md`
- R62 G9「影子门 / router」契约文档语义重叠核实，见 `INTEGRATION_SPEC.md` §6


## 第二十六轮：推送已执行（见 `PUSH_RESULT_R26.json`）

用户确认「token 还是原来的」后，先用认证 API **只读核实**云端真实状态，
再用 **GitHub Git Data API** 新建分支 `research/gated-readout-round26`，
`base_tree` = 权威 `main@d8d688d3…`，**只新增 `research/gated_readout/`**。
凭证仅在一次性 Python 进程内存的 Authorization header 里：
不进命令行参数、不进 `.git/config`、不写任何工作区文件、推完不留存。

核验：`GET /git/ref/heads/…` 与 commit 一致；相对 main 的 diff
**目录外变更 0**；`round14` / `round18` 两条历史分支原样保留。
