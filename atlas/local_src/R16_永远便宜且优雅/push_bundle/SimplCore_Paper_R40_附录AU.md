## 附录 AU（R40）：长程延迟复制下的记忆尺度可达性与条件边界

任务与读出见正文。闭式 ridge 解 `W=(AᵀA+λI)⁻¹AᵀB`，其中
`A[t]=Y[t]` 是冻结谱状态（严格因果，只看 ≤t 输入），
`B[t]=onehot(ids[t+1])`；完全确定性、无随机优化。

**定理 J**：设 `ρ_j(d)=exp(−1/λ_j)`，`λ_j` 对数均匀于 `[1,d]`，
则 `ρ_max=exp(−1/d)`，`K_j[τ]=ρ_j^τ sin((τ+1)θ_j)` 的包络在 τ=K 处为
`ρ_j^K`。要求 `ρ_max^K ≥ ε` ⇒ `d ≥ K/|ln ε|`。ε=1/2 给
`d ≥ K/ln2 ≈ 1.4427K`。48/48 网格实测首个超过 chance 的 d 全部 ≥ 该下界
（`SELECTION_BOUND_RESPECTED=True`），
且 `d*` 随 K 单调增大（`d_star_grows_with_K=True`）。
但下界仅保证幅度，不保证可解码性：`EXACT_RECALL` 在全部 36 格为 False
（`ALL_EXACT_RECALL_FALSE=True`）。

**信噪比解释**：`SNR(d,K)=mean(ρ^K)/mean((1−ρ^K)/(1−ρ))`，长尺度既提升
K 步信号也累积 filler 噪声，故 acc 随 d 单调但饱和、且随 K 增大而衰减。
K=128 时即使 d=4096（ρ_max=0.9998、半衰 2839 步）acc 也只有
0.048，相对 chance 0.0345 的
增益已接近噪声。

**信息论边界**：状态 = 2 层 × 2M 复数 = 64 个实数；要无损区分
`B·log2(V/2) = 8·log2(29) ≈ 38.9` bits 的 payload，维数上并不排除单射，
故**不能**用维数直接证否。本轮精确否定由构造性扫描经验给出，
标 `EMPIRICAL_NOT_PROVEN`；R14/香农边界仍是 LM 主干原生精确长程召回的
最硬依据，本轮不翻案、也不冒充定理。

**守恒**：9 个 d 下参数恒 4570、状态恒 1024 B、MAC 恒 528,384、
FFT↔IIR <1e−10、严格因果 0.0、仓库函数逐位重建 <1e−12、
`purity=PURE`。零可学字典参数、零外挂、零新算子；
唯一变化是 `make_basis(16, decay_max=d)` 的实参。

边界：合成确定性延迟复制，不是 RULER/Needle/内容寻址检索；attention 在此
因 query/key 无内容关联而弱，`Δ` 不外推。真实 benchmark、1B+ 语料、
完整 Transformer 对照、HIP 后端、硬件 cycle、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`，不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
