# 收口后诊断报告：出口的定性解释获实测支持（SUPPORTED）

> 口径产物前固定在 `GAP_DIAGNOSIS_PREREG.md`（含一处产物前修订的代次说明），
> 由 `gap_diagnosis_check.py` 复算判定（`GAP_DIAGNOSIS_CHECK.json`：SUPPORTED）。
> **不是第五轮架构迭代**：不开新臂、不改判据/算子、不重跑架构臂、
> 不写 `docs/CLAIMS.md`、不改变"不视为 SGC"的收口结论。

## 一句话

`FINAL_REPORT.md` 说"判别输入与 LSH tag 不同族、静态项带来恒定偏置，
类间余弦间隔变小 ⇒ 召回掉 0.17"——现在这句话有了数字：
**端口门的类间误放行率 53.0%，原 tag 门只有 9.9%；判别间隙 0.227
对 0.505；port 方向由静态项主导 75.5%，与 tag 几乎正交（0.028）。**

## 六条读数（3 seeds × 496 对 = 1488 对，全列出）

| 记号 | 原 tag 门 | 端口门 | 读法 |
|---|---|---|---|
| 类间误放行率 `fa` | **0.0988** | **0.5302** | **5.37×**，端口门一半以上不同 token 被误判为匹配 |
| 判别间隙 `1−q90` | **0.5049** | **0.2270** | 缩小 55% |
| 类间 cos 均值 | 0.0089 | **0.4926** | 几乎正贴在 0.5 判别边界上 |
| 类间 cos q90 | 0.4951 | 0.7730 | 尾部大量越过边界 |
| `cos(direction, tag)` | — | **+0.0278** | 几乎正交 ⇒ 不同族 |
| `cos(port, tag)` | — | −0.0011 | 完全正交（并列登记） |
| 静态项占比 | — | **0.7553** | `‖q̄⊙gv‖/‖raw_port‖`，port 方向大半不由输入决定 |

逐 seed 一致，没有靠某一 seed 撑结论：

| seed | fa_tag | fa_port | gap_tag | gap_port | cos_dir_tag | static |
|---|---|---|---|---|---|---|
| 1 | 0.0887 | 0.5403 | 0.5271 | 0.2307 | +0.1151 | 0.7502 |
| 2 | 0.1169 | 0.4435 | 0.4720 | 0.2518 | +0.0418 | 0.7691 |
| 3 | 0.0907 | 0.6069 | 0.5156 | 0.1986 | −0.0735 | 0.7466 |

**判定条件三条全成立**（P-a `fa_port>fa_tag`、P-b `gap_port<gap_tag`、
P-c `|cos_dir_tag|<0.3`）⇒ SUPPORTED。

## 这解释了什么、没解释什么

两类门的判别边界**都是 cos>0.5**（原门
`σ(12·(dot/√TD−0.5/√TD))>0.5` ⇔ cos>0.5；端口门 `σ(κ(cos−0.5))>0.5`
同边界，κ 的解析等价已在 `FINAL_PREREG.md` §0 写定）。所以差距**完全来自
输入分布**，不是阈值没调好：

- `raw_port = (direction + q̄)⊙gv` 里静态项 `q̄⊙gv` 占范数 75.5%，
  `direction` 又与 tag 近正交 ⇒ 所有 token 的 port 被拉到几乎同一个方向，
  类间 cos 均值 0.4926 ≈ 边界 0.5 ⇒ **门近似随机放行**；
- 槽里存的 `st['pt']` 也是 port（不是 tag），写入侧的碰撞判定同样被污染，
  所以 `port-occ` 单修 M 反而更差（−0.2160）、两处修复不叠加，
  与 `FINAL_CHECK.json` 的 I7 归因**数字上自洽**；
- `FINAL_REPORT.md` 提到 `port-cal` 在 L=4096/pairs=8 单档赢过基线
  （0.3333 > 0.2778），现在可以解释为个别档的偶然占比，不是机制改善——
  按 I7 不挑档纪律，不能据此宣称成功。

**没解释的**：这不构成对 Loom 论文定理 2.4 的证明或否证（本台仍是
token×basis 的类间余弦分布，不是 reader×writer 布线矩阵）；
也不改变四轮里任何一条判负结论。

## 出口因此更明确了

`WIRING_RANK_REPORT`（门向量张成空间 1 维）与本诊断（port 方向 75.5%
由静态项主导、与 tag 正交）合起来给出**同一个处方**：
要拿深度轴/端口化的红利，判别输入必须与 LSH tag 同族
（或去掉静态项主导、让 `direction` 承载内容），
否则再加旋钮都只是在改一个近似随机的门。
判定"是否真有红利"的唯一场所仍是文档第 1 步的规模化真训
（30–100M / 1B token、官方基线内核、预注册五闸门）——
本环境 2 vCPU 无 GPU，`NOT_EXECUTED`，不猜测、不包装成确定结论。

## 纪律与边界

- **产物前修订**（PREREG 代次说明）：初稿 `N=48` 超出合成任务可达的
  不同 token 数（三 seed 实测均 42），脚本在写结果文件前报错退出；
  正式读数尚未产出，改为 `N=32`，推论、六条读数、判定式一字未动，
  不挑 seed、不扩词表、不改台架。
- 纯测量、只读复用 `longctx_sgc_bench` 与 `final_port_probe`；
  类内 cos 恒 1（tag/port 都是 x 的确定性函数），不拿来凑数。
- 无 torch ⇒ 不改 `sgc_h_long.py`、不实例化 `GateCache`、
  97 个 torch 测试仍 `NOT_EXECUTED`；冻结混合器 + 闭式 ridge 口径，
  合成召回任务 token 池（V=64、L=256），不外推真实语料/规模化真训。
- 与四轮迭代、`longctx_sgc_bench` / `real_corpus_sgc_bench` 既有各台
  **并列登记、不冲抵**；G/H/I 判据与 `docs/CLAIMS.md` 原表行全部不动；
  §9 不撤销；署名恒 `kino-koki`；`main` 不动。

## 复跑

```bash
cd experiments/depth_bus_open_sgc
python3 gap_diagnosis.py --out GAP_DIAGNOSIS_RESULTS.json
python3 gap_diagnosis_check.py
```
