# 底层算子优化：POLE_BANK 的 IIR 视图

## 优化的是什么

`run_lab11.fft_pole_bank` 用 4 次 `rfft` + 4 次 `irfft` 计算固定实极点基组
`POLE_BANK=(0, 0.5, 0.9, 0.99)` 的因果卷积：

```
K_j = rfft(((1-r_j) * r_j**l).astype(float32), n=2L)
out[:, j*D:(j+1)*D] = irfft(X * K_j[:,None], n=n, axis=0)[:L]
```

README §1.1 把这个机制描述为「固定实极点基组读出：`pb_i = ρ_i·pb_i + (1−ρ_i)·x`，
ρ 全部常数 ⇒ LTI，**O(1) 每步、与 L 无关**」。也就是说上面那 4 次 FFT 卷积，
存在同一个 LTI 算子的**IIR 流式视图**：

```
y_j[t] = r_j * y_j[t-1] + (1 - r_j) * x[t]     y_j[-1] = 0
```

ρ=0 退化成逐通道瞬时项（与 FFT 版逐位一致）。本轮把它做成第 6 个 C++ 导出
`sgc_pole_bank_iir`，**原地改 `sgc_fast.cpp` / `sgc_fast.py` 这一份**。

## 与既有判据不冲突

阶段三十七 `E187` 把 `fft_pole_bank` 列 `DO_NOT_REWRITE`，理由是"4 次 FFT 卷积、
pocketfft 已最优，不重写 FFT"。本轮**没有重写 FFT**：不是用 C++ 重绘 DFT，
而是换用算子自身的 IIR 视图，等价性由 README §1.1 与阶段三十八 `E59` 的
"FFT≡IIR 对偶误差 <4e-5"口径背书。`E187` 否定的正是"用 C++ 重画 pocketfft"，
本轮采纳的是"用已登记的流式递推替换 FFT 卷积" —— 两条结论各自成立、不冲抵。

## 实测

| 量 | 结果 |
|---|---|
| 能力 | 6 档（L=512~262144，含 D=32）对偶差 **4.77e-7 ~ 9.54e-7**，全 <4e-5；ρ=0 逐位一致；差不随 L 线性增长（饱和） |
| 性能 | 独立干净进程 + 交错 ABBA：**7.99× ~ 24.71×**，中位 **12.42×** |
| 任务级 | 三条调用点 + POLE_BANK 全部走 C++/IIR；15 格（5 长度 × 3 seeds）EM **逐位一致**、正确率向量全同、logits 最大差 **7.15e-7** |
| 状态 | 4·D float32，与 L 无关；渐近复杂度 `O(L·P·D)` 不变，只降常数与内存 |
| ABI | C++ 声明 6 参数 ↔ ctypes `argtypes` 6 项，`restype=c_int`；6 个导出共 6 个 |

加速来自省掉 4 次 `rfft` + 4 次 `irfft` + (2L,D) complex128 大临时与核权重临时。
D=32 档加速较低（8~9×）如实登记为反例格；**不拿单档倍数冒充端到端倍数**。

## 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh
python pole_bank_iir_bench.py     # -> results_pole_bank_iir.json
python audit_naming.py            # -> results_naming_audit.json
```
