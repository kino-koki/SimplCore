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
 *   sgc_kernel_recursive / sgc_iir_stepwise / sgc_analytic_energy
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

extern "C" {

/* 同构于 sgc_core.kernel_recursive：
 *   out[l,d] = Re( sum_m a[m,d] * z_m^l ),  z <- z*p 逐步累乘 */
int sgc_kernel_recursive(const float *rho, const float *theta, const float *a,
                         int M, int D, int L, float *out) {
    // 阶段三十六契约修复：L==0 是合法空序列（numpy 版返回 (0,D) 空输出 +
    // 零/给定初态）。初版写 `L <= 0` 使 C++ 臂在 L=0 报错，构成契约不一致；
    // 现允许 L==0（循环 0 次、out 不写），M/D<=0 仍非法（make_poles 保证 M>=1）。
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
