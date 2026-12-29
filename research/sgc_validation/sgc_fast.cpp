/*
 * sgc_fast.cpp —— SGC 数学内核热点的 C++ 同构实现（可选加速后端）
 *
 * 契约（与 sgc_core.py / README 完全一致，不新增任何算子/状态/参数）：
 *   - 核 = M 个阻尼振荡基 p_m = rho_m * exp(i*theta_m), rho<1 的因果 LTI 卷积；
 *   - 训练/整段视图用 FFT，推理用二阶 IIR，常驻状态 2*M*D 与 L 无关；
 *   - 无 QKV / softmax 成对打分 / 随 L 增长 KV / RoPE / 位置表；
 *   - 内容门控只调制输入，不改状态转移（LTI，不是 LTV）。
 *
 * 本文件只是把 sgc_core.py 中三个「L 次 Python 循环 / 逐标量」热点逐行翻译为
 * C++，使用**完全相同的 float32/complex64 浮点路径**：
 *   p_m  = complex64( double(rho_m)*cos(double(theta_m)),
 *                     double(rho_m)*sin(double(theta_m)) )   // 与 numpy upcast 一致
 *   z*p  = (zr*pr - zi*pi) + i*(zr*pi + zi*pr)               // complex64 乘法
 *   sum  = numpy pairwise summation (n<8 顺序 / n<=128 八路展开 / 否则递归分块)
 * 目的是让 C 版与 numpy 版**逐位或近逐位一致**，而不是引入新的数值方法。
 *
 * 导出（extern "C"，ctypes 可加载）：
 *   阶段三十三：sgc_kernel_recursive / sgc_iir_stepwise / sgc_analytic_energy
 *   阶段三十七：sgc_kernel_weights / sgc_local_conv
 *   阶段四十一：sgc_pole_bank_iir
 *   阶段四十二：sgc_kernel_cache / sgc_selective_scan
 *   （八个导出同为「同一算子的实现层翻译」，不新增算子/状态/参数/门控/路由；
 *     另外两个候选判负回退，见下方注释与 results37.json E179）
 *
 * 编译：g++ -O3 -ffp-contract=off -fPIC -shared -o libsgc_fast.so sgc_fast.cpp
 * 仅依赖 C++ 标准库与 libm；不依赖 numpy / torch / BLAS / GPU。
 */
#include <cmath>
#include <cstdint>

/* ---- numpy complex64 乘法的同构形式 ----
 * numpy 的 complex64 ufunc 走 FMA 融合路径：real = fma(ar,br,-ai*bi)，
 * imag = fma(ar,bi,ai*br)。分开写成 `ar*br - ai*bi` 会差 1 ulp，
 * 经 rho≈0.998 的慢基逐步累乘后在 L=1024 放大到 ~3e-5（首次实测），
 * 足以污染「能力完全相同」的对偶判据。故此处显式用 std::fma。 */
static inline void cmul(float ar, float ai, float br, float bi,
                        float &cr, float &ci) {
    /* fma(ar,br,-(ai*bi)) 的等价快速形式：ai*bi 先按 float 舍入一次，
     * 其余用 double 精确算（float 乘积 48 位 < double 53 位），最后单次舍入
     * 回 float。与 std::fma 逐位一致，但避开 libm fmaf 的函数调用开销
     * （首次实测该开销把 D=32 档加速从 ~4x 压到 1.2x）。 */
    const float t = ai * bi;
    const float u = ai * br;
    cr = static_cast<float>(static_cast<double>(ar) * br -
                            static_cast<double>(t));
    ci = static_cast<float>(static_cast<double>(ar) * bi +
                            static_cast<double>(u));
}

/* ---- numpy npy_pairwise_sum 的 real 部分同构形式 ----
 * vals[m] 已是 float32 乘积 a[m,d]*zr[m]；复数加法按分量独立，
 * 故只需对实部按 numpy 的分块顺序累加。 */
static float pairwise_real(const float *vals, int n) {
    if (n <= 0) return 0.0f;
    if (n < 8) {
        float r = vals[0];
        for (int i = 1; i < n; ++i) r += vals[i];
        return r;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; ++j) r[j] = vals[j];
        int i = 8;
        for (; i <= n - 8; i += 8)
            for (int j = 0; j < 8; ++j) r[j] += vals[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) +
                    ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += vals[i];
        return res;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_real(vals, n2) + pairwise_real(vals + n2, n - n2);
}

/* 由 rho/theta 生成 complex64 极点（与 numpy 的 float64 upcast → astype 一致） */
static inline void make_p(int m, const float *rho, const float *theta,
                         float &pr, float &pi) {
    double t = static_cast<double>(theta[m]);
    double r = static_cast<double>(rho[m]);
    pr = static_cast<float>(r * std::cos(t));
    pi = static_cast<float>(r * std::sin(t));
}

/* 同构累乘核的公共实现（阶段四十二抽出，供单组导出与三组缓存导出共用）：
 *   out[l,d] = Re( sum_m a[m,d] * z_m^l ),  z <- z*p 逐步累乘。
 * 与 sgc_core.kernel_recursive / run_lab11.sgc_kernels 是同一算子；
 * 抽出后单组导出的浮点路径一字未变（回归逐位复验）。 */
static int kernel_into(const float *rho, const float *theta, const float *a,
                       int M, int D, int L, float *out) {
    if (!rho || !theta || !a || !out || M <= 0 || D <= 0 || L < 0) return -1;
    float *pr = new float[M], *pi = new float[M];
    float *zr = new float[M], *zi = new float[M];
    float *v = new float[M];
    for (int m = 0; m < M; ++m) {
        make_p(m, rho, theta, pr[m], pi[m]);
        zr[m] = 1.0f; zi[m] = 0.0f;
    }
    for (int l = 0; l < L; ++l) {
        for (int d = 0; d < D; ++d) {
            for (int m = 0; m < M; ++m)
                v[m] = a[static_cast<int64_t>(m) * D + d] * zr[m];
            out[static_cast<int64_t>(l) * D + d] = pairwise_real(v, M);
        }
        for (int m = 0; m < M; ++m) {
            float nr, ni;
            cmul(zr[m], zi[m], pr[m], pi[m], nr, ni);
            zr[m] = nr; zi[m] = ni;
        }
    }
    delete[] pr; delete[] pi; delete[] zr; delete[] zi; delete[] v;
    return 0;
}

extern "C" {

/* 同构于 sgc_core.kernel_recursive：
 *   out[l,d] = Re( sum_m a[m,d] * z_m^l ),  z <- z*p 逐步累乘 */
int sgc_kernel_recursive(const float *rho, const float *theta, const float *a,
                         int M, int D, int L, float *out) {
    // 阶段三十六契约修复：L==0 是合法空序列（numpy 版返回 (0,D) 空输出 +
    // 零/给定初态）。初版写 `L <= 0` 使 C++ 臂在 L=0 报错，构成契约不一致；
    // 现允许 L==0（循环 0 次、out 不写），M/D<=0 仍非法（make_poles 保证 M>=1）。
    return kernel_into(rho, theta, a, M, D, L, out);
}

/* 同构于 sgc_core.iir_stepwise：
 *   s <- p[:,None]*s + xt ; out[t] = Re(sum_m a[m,:]*s[m,:])
 * gate 为可选 (L,D) 输入调制；s0 以实/虚两个 (M,D) 平面传入（NULL 表示零初态）。 */
int sgc_iir_stepwise(const float *x, const float *rho, const float *theta,
                     const float *a, const float *gate,
                     const float *s0_re, const float *s0_im,
                     int L, int D, int M, float *out,
                     float *s_re, float *s_im) {
    if (!x || !rho || !theta || !a || !out || !s_re || !s_im) return -1;
    if (L < 0 || D <= 0 || M <= 0) return -1;   // L==0 合法空序列，见上文契约修复
    const int64_t MD = static_cast<int64_t>(M) * D;
    float *pr = new float[M], *pi = new float[M];
    float *v = new float[M];
    for (int m = 0; m < M; ++m) make_p(m, rho, theta, pr[m], pi[m]);
    for (int64_t k = 0; k < MD; ++k) {
        s_re[k] = s0_re ? s0_re[k] : 0.0f;
        s_im[k] = s0_im ? s0_im[k] : 0.0f;
    }
    for (int t = 0; t < L; ++t) {
        const float *xt = x + static_cast<int64_t>(t) * D;
        const float *gt = gate ? gate + static_cast<int64_t>(t) * D : nullptr;
        for (int d = 0; d < D; ++d) {
            float in = gt ? xt[d] * gt[d] : xt[d];
            for (int m = 0; m < M; ++m) {
                const int64_t k = static_cast<int64_t>(m) * D + d;
                float sr = s_re[k], si = s_im[k];
                float nr, ni;
                cmul(pr[m], pi[m], sr, si, nr, ni);
                nr += in;                       // + complex64(xt[d], 0)
                s_re[k] = nr; s_im[k] = ni;
            }
        }
        for (int d = 0; d < D; ++d) {
            for (int m = 0; m < M; ++m)
                v[m] = a[static_cast<int64_t>(m) * D + d] *
                       s_re[static_cast<int64_t>(m) * D + d];
            out[static_cast<int64_t>(t) * D + d] = pairwise_real(v, M);
        }
    }
    delete[] pr; delete[] pi; delete[] v;
    return 0;
}

/* ---------------------------------------------------------------- 阶段三十七：更多热点 C++ 化
 * 三个新导出都是「同一算子的实现层翻译」，不新增算子/状态/参数/门控/路由。
 * 与既有导出共用 make_p / cmul / pairwise_real，编译 flags 不变。
 */

/* 同构于 sgc_core.kernel 的**权重生成层**（kernel_mode='analytic' 对照臂）：
 *   damp = exp(l*log(rho_m))、phase = cos(l*theta_m)（皆 double），
 *   w[l,m] = (float32)(damp*phase)（float64 乘积后单次 cast，对齐 numpy astype）。
 * 只输出 (L,M) float32 权重；k = w @ a 仍由 BLAS 做（不重写 BLAS，
 * 保持与 numpy 版**逐位一致**）。省掉 numpy 版两个 (L,M) float64 大临时、
 * 一次 float64 乘与一次 astype 拷贝 —— 这三项实测占 kernel 的 62%~100%。
 * 阶段三十七判据修正：初版把 matmul 也搬进 C++ 三重循环，D=32 档 0.53x
 * 判负（BLAS sgemm 的 SIMD/分块远快于 naive 循环）；改为只 C++ 化真正
 * 昂贵且可逐位对齐的权重生成层，读数见 results37.json E179/E180。 */
int sgc_kernel_weights(const float *rho, const float *theta,
                       int M, int L, float *w) {
    if (!rho || !theta || !w || M <= 0 || L < 0) return -1;
    double *lr = new double[M], *lth = new double[M];
    for (int m = 0; m < M; ++m) {
        lr[m] = std::log(static_cast<double>(rho[m]));
        lth[m] = static_cast<double>(theta[m]);
    }
    for (int l = 0; l < L; ++l) {
        const double dl = static_cast<double>(l);
        for (int m = 0; m < M; ++m)
            w[static_cast<int64_t>(l) * M + m] =
                static_cast<float>(std::exp(dl * lr[m]) * std::cos(dl * lth[m]));
    }
    delete[] lr; delete[] lth;
    return 0;
}

/* 同构于 run_lab.local_conv（k=4 固定短程因果卷积）：
 *   w[j]=0.5^j (float32); w /= w.sum();
 *   out[j:] += w[j] * x[:L-j]  （按 j=0..k-1 顺序，乘与加分别舍入）
 * 把 4 次 Python 循环 + 4 个 (L,D) 临时数组融合成单次遍历。 */
int sgc_local_conv(const float *x, int L, int D, int k, float *out) {
    if (!x || !out || L < 0 || D <= 0 || k <= 0) return -1;
    float *w = new float[k];
    float sum = 0.0f, cur = 1.0f;
    for (int j = 0; j < k; ++j) { w[j] = cur; sum += cur; cur *= 0.5f; }
    for (int j = 0; j < k; ++j) w[j] = w[j] / sum;
    for (int64_t t = 0; t < static_cast<int64_t>(L) * D; ++t)
        out[t] = 0.0f;
    for (int j = 0; j < k; ++j) {
        const float wj = w[j];
        for (int64_t l = j; l < L; ++l) {
            const int64_t base = l * D;
            const int64_t src = (l - j) * D;
            for (int d = 0; d < D; ++d)
                out[base + d] += wj * x[src + d];
        }
    }
    delete[] w;
    return 0;
}

/* 阶段三十七三个**判负回退**的候选（不交付降性能/不等价的代码）：
 *   sgc_block_matrices（_block_matrices 的 complex128 exp/log）：逐位一致但
 *     0.8~0.9x，ctypes + 6 个平面分配 > numpy 收益；
 *   sgc_sigmoid（gate 的 exp+除融合）：numpy SIMD expf 更快、且 libm expf
 *     与 numpy ufunc 末位不同 ⇒ 非逐位一致且 0.3~0.7x；
 *   sgc_kernel_analytic 首版（把 BLAS matmul 也搬成 C++ 三重循环）：
 *     D=32 档 0.53x ⇒ 改为只 C++ 化权重生成层，matmul 交回 BLAS。
 * 源码片段与实测读数保留在 results37.json E179（失败配置不删不藏）。
 */

/* ---------------------------------------------------------------- 阶段四十一：底层算子优化
 * POLE_BANK 的 IIR 视图（不是「重写 FFT」）。
 *
 * run_lab11.fft_pole_bank 用 4 次 rfft/irfft 计算固定实极点基组：
 *   K_j = rfft(((1-r_j) * r_j^l).astype(float32), n=2L)
 *   out[:, j*D:(j+1)*D] = irfft(X * K_j[:,None], n=n, axis=0)[:L]
 * 这正是 README §1.1 登记的「固定实极点基组读出」POLE_BANK=(0,0.5,0.9,0.99)
 * 的**同一 LTI 算子的 IIR 视图**（ρ 全常数 ⇒ LTI，O(1) 每步、状态 4·D 与 L 无关）：
 *   y_j[t] = r_j * y_j[t-1] + (1-r_j) * x[t],   y_j[-1] = 0
 * ρ=0 退化成逐通道瞬时项（与 fft 版逐位一致）。
 *
 * 阶段三十七 E187 曾把 fft_pole_bank 判为 DO_NOT_REWRITE，理由是
 * 「不重写 pocketfft」——本导出**不重写 FFT**，而是换用算子自身的
 * IIR 视图，等价性由 README §1.1 与阶段三十八 E59 的 FFT≡IIR 对偶
 * 口径背书（阈值 <4e-5）。两条结论不冲突：E187 否定的是「用 C++
 * 重绘 DFT」，本轮采纳的是「用已登记的流式递推替换 FFT 卷积」。
 *
 * 省掉 4 次 rfft + 4 次 irfft + 4 个 (2L,D) complex128 大临时与
 * (L,D) 核权重临时；渐近复杂度 O(L·P·D) 不变，只降常数与内存。
 */
int sgc_pole_bank_iir(const float *x, int L, int D,
                      const float *rho, int P, float *out) {
    if (!x || !rho || !out || L < 0 || D <= 0 || P <= 0) return -1;
    const int64_t PD = static_cast<int64_t>(P) * D;
    float *y = new float[D];
    for (int j = 0; j < P; ++j) {
        const float r = rho[j];
        const float c = 1.0f - r;
        for (int d = 0; d < D; ++d) y[d] = 0.0f;
        for (int64_t t = 0; t < L; ++t) {
            const float *xt = x + t * D;
            float *ot = out + t * PD + static_cast<int64_t>(j) * D;
            for (int d = 0; d < D; ++d) {
                y[d] = r * y[d] + c * xt[d];   // float32 乘加，与 numpy 同序
                ot[d] = y[d];
            }
        }
    }
    delete[] y;
    return 0;
}

/* ---------------------------------------------------------------- 阶段四十二：更多急需补救模块
 * 两个新导出都是「同一算子的实现层翻译」，不新增算子/状态/参数/门控/路由。
 * 候选来自 cProfile/墙钟实测：sgc_kernels 6.07s（Lmax=262144 次 Python
 * 循环 + 小数组操作）是剩余最大单点；selective_forward 是 Mamba 对照臂
 * 的 LTV 逐步递推（numba njit 实现），本导出是它的 C++ 同构对照。
 */

/* 同构于 run_lab11.sgc_kernels：一次生成三组同构累乘核缓存
 *   all  = 全部 M 个极点；fast = fast_mask 为真的子集；slow = 其余子集。
 * 三组各自走 kernel_into（与单组导出同一浮点路径），省掉 Lmax 次
 * Python 循环、每次的 complex64 小数组分配与 np.real(sum) 调用。
 * fast_mask 为 (M,) uint8；a 为 (M,D) f32；三组输出均为 (L,D) f32。
 */
int sgc_kernel_cache(const float *rho, const float *theta, const float *a,
                     const unsigned char *fast_mask, int M, int D, int L,
                     float *out_all, float *out_fast, float *out_slow) {
    if (!rho || !theta || !a || !fast_mask || !out_all || !out_fast ||
        !out_slow || M <= 0 || D <= 0 || L < 0) return -1;
    if (kernel_into(rho, theta, a, M, D, L, out_all)) return -1;
    float *rf = new float[M], *tf = new float[M];
    float *rs = new float[M], *ts = new float[M];
    float *af = new float[static_cast<int64_t>(M) * D];
    float *as = new float[static_cast<int64_t>(M) * D];
    int nf = 0, ns = 0;
    for (int m = 0; m < M; ++m) {
        const float *arow = a + static_cast<int64_t>(m) * D;
        if (fast_mask[m]) {
            rf[nf] = rho[m]; tf[nf] = theta[m];
            for (int d = 0; d < D; ++d) af[static_cast<int64_t>(nf) * D + d] = arow[d];
            ++nf;
        } else {
            rs[ns] = rho[m]; ts[ns] = theta[m];
            for (int d = 0; d < D; ++d) as[static_cast<int64_t>(ns) * D + d] = arow[d];
            ++ns;
        }
    }
    const int64_t LD = static_cast<int64_t>(L) * D;
    int rc = 0;
    if (nf > 0) {
        rc |= kernel_into(rf, tf, af, nf, D, L, out_fast);
    } else {
        for (int64_t i = 0; i < LD; ++i) out_fast[i] = 0.0f;
    }
    if (ns > 0) {
        rc |= kernel_into(rs, ts, as, ns, D, L, out_slow);
    } else {
        for (int64_t i = 0; i < LD; ++i) out_slow[i] = 0.0f;
    }
    delete[] rf; delete[] tf; delete[] rs; delete[] ts;
    delete[] af; delete[] as;
    return rc;
}

/* 同构于 run_lab11.selective_forward（numba njit 的 C++ 同构对照）：
 *   z_t = bias + x_t @ Wdelta        (float64 累加)
 *   alpha_t = sigmoid(z_t)           (输入依赖 ⇒ LTV)
 *   s[m,d] = alpha[m]*s[m,d] + (1-alpha[m])*x[t,d]
 *   out[t,d] = float32( sum_m Cmat[m,d]*s[m,d] )
 * 状态 (M,D) float64，与 SGC 谱态同形同预算；无 FFT 等价、无新算子。
 * 与 numba fastmath 版的末位差按已登记对偶阈值 <4e-5 验收。
 */
int sgc_selective_scan(const float *x, const float *Cmat, const float *Wdelta,
                       const double *bias, int L, int D, int M, float *out) {
    if (!x || !Cmat || !Wdelta || !bias || !out || L < 0 || D <= 0 || M <= 0) return -1;
    const int64_t MD = static_cast<int64_t>(M) * D;
    double *s = new double[MD]();          // 零初态，与 numba 版一致
    double *z = new double[M];
    double *alpha = new double[M];
    for (int t = 0; t < L; ++t) {
        const float *xt = x + static_cast<int64_t>(t) * D;
        for (int m = 0; m < M; ++m) z[m] = bias[m];
        for (int d = 0; d < D; ++d) {
            const float xv = xt[d];
            if (xv == 0.0f) continue;
            const float *wd = Wdelta + static_cast<int64_t>(d) * M;
            for (int m = 0; m < M; ++m) z[m] += static_cast<double>(xv) * wd[m];
        }
        for (int m = 0; m < M; ++m) alpha[m] = 1.0 / (1.0 + std::exp(-z[m]));
        for (int m = 0; m < M; ++m) {
            const double am = alpha[m], cm = 1.0 - am;
            for (int d = 0; d < D; ++d) {
                const int64_t k = static_cast<int64_t>(m) * D + d;
                s[k] = am * s[k] + cm * static_cast<double>(xt[d]);
            }
        }
        for (int d = 0; d < D; ++d) {
            double acc = 0.0;
            for (int m = 0; m < M; ++m)
                acc += static_cast<double>(Cmat[static_cast<int64_t>(m) * D + d]) *
                       s[static_cast<int64_t>(m) * D + d];
            out[static_cast<int64_t>(t) * D + d] = static_cast<float>(acc);
        }
    }
    delete[] s; delete[] z; delete[] alpha;
    return 0;
}

/* 同构于 sgc_core.analytic_energy（解析 L2 归一化，double 中间 + 末尾 float32） */
int sgc_analytic_energy(const float *rho, const float *theta, int M, float *out) {
    if (!rho || !theta || !out || M <= 0) return -1;
    for (int m = 0; m < M; ++m) {
        double th = static_cast<double>(theta[m]);
        double r = static_cast<double>(rho[m]);
        r = r * r;
        double c = std::cos(2.0 * th), s = std::sin(2.0 * th);
        // 1/(1 - r*exp(2i*theta)) 的实部 = (1 - r*c) / ((1-r*c)^2 + (r*s)^2)
        double ar = 1.0 - r * c, ai = -r * s;
        double den = ar * ar + ai * ai;
        double real_part = ar / den;
        out[m] = static_cast<float>(0.5 * (1.0 / (1.0 - r) + real_part));
    }
    return 0;
}

} // extern "C"
