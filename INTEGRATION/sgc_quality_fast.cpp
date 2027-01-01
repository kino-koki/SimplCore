/*
 * sgc_quality_fast.cpp —— 质量最优臂的 C++ 同构实现层翻译（革命性迭代）
 *
 * 契约（与 sgc_fast.cpp 完全同一条纪律）：
 *   - 把 longctx_sgc_bench.py::CollisionAwareHashArm.step 的**逐 token Python 循环**
 *     逐行翻译为 C++，使用相同的 float32 / 同构累加顺序；
 *   - 不新增算子 / 状态 / 参数 / 门控 / 路由；不改动数学定义；
 *   - 状态字节与 L 无关；能力由「特征矩阵近逐位一致」+「bpc 近逐位一致」对偶判定；
 *   - 目的只有一个：让**质量最优臂**的实现成本降到**便宜臂**之下，
 *     从而在 (bpc, us/token) 平面上以单一配置支配原帕累托前沿全部点。
 *
 * 导出：sgc_quality_sequence(...) —— 一次处理整个窗口，返回 (L,D) 读出矩阵。
 * 依赖：仅 C++ 标准库与 libm；不依赖 numpy / torch / BLAS / GPU。
 */
#include <cmath>
#include <cstdint>
#include <cstring>

static const int D = 32, CD = 16, TD = 8, M = 8, S = 128, P = 2;
static const int LOCAL_K = 4;
static const float POLE_BANK[4] = {0.0f, 0.5f, 0.9f, 0.99f};
static const float CHECK_GAIN = 12.0f;
static const float CHECK_BIAS = 0.5f / std::sqrt(8.0f);

static inline float dot(const float *a, const float *b, int n) {
    /* numpy float32 点积：顺序累加 + 单次 float 舍入 */
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}
static inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct State {
    float v[S][CD];
    float t[S][TD];
    unsigned char occ[S];
    float freq[S];
    int pj[P];
    float pt[TD];
    float sgc[2][M][D];
    float pb[4][D];
    float lbuf[LOCAL_K][D];
};

static void sgc_quality_window(
    const float *E,           /* V*D */
    const float *val_proj,    /* CD*D */
    const float *tag_proj,    /* TD*CD */
    const float *probe,       /* 4*8*CD */
    const float *rho,         /* M */
    const float *theta,       /* M */
    const float *coef,        /* M*D */
    const long long *ids,     /* L */
    int L, int V,
    float gain, float theta_thr, float sgc_blend,
    float local_gain, float local_decay, float pole_bank_gain,
    float *out,               /* L*D */
    State *st_ref             /* 非空时复用/回写状态，实现流式续跑 */
) {
    State local;
    State &st = st_ref ? *st_ref : local;
    if (!st_ref) std::memset(&local, 0, sizeof(local));

    /* 预计算 SGC 递推系数（与 numpy 的 float32 表达式同构） */
    float a[M], b[M];
    for (int m = 0; m < M; ++m) {
        a[m] = 2.0f * rho[m] * std::cos(theta[m]);
        b[m] = -(rho[m] * rho[m]);
    }
    float w_pb[4], w_loc[LOCAL_K];
    {
        float s = 0.0f;
        for (int i = 0; i < 4; ++i) { w_pb[i] = 1.0f / std::sqrt(float(i + 1)); s += w_pb[i]; }
        for (int i = 0; i < 4; ++i) w_pb[i] /= (s + 1e-9f);
        s = 0.0f;
        float q = 1.0f;
        for (int k = 0; k < LOCAL_K; ++k) { w_loc[k] = q; s += q; q *= local_decay; }
        for (int k = 0; k < LOCAL_K; ++k) w_loc[k] /= (s + 1e-9f);
    }
    const float *pw_probe[4];
    for (int g = 0; g < 4; ++g) pw_probe[g] = probe + g * 8 * CD;

    for (int ti = 0; ti < L; ++ti) {
        const float *x = E + (int)ids[ti] * D;
        /* --- codec.codes(x) --- */
        float z[CD];
        for (int c = 0; c < CD; ++c) z[c] = dot(val_proj + c * D, x, D);
        int j[4];
        for (int g = 0; g < 4; ++g) {
            int acc = 0;
            for (int k = 0; k < 8; ++k) {
                float s = dot(pw_probe[g] + k * CD, z, CD);
                if (s > 0.0f) acc += (1 << k);
            }
            j[g] = acc % S;
        }
        float tag[TD]; float nrm = 0.0f;
        for (int c = 0; c < TD; ++c) {
            tag[c] = std::tanh(dot(tag_proj + c * CD, z, CD));
            nrm += tag[c] * tag[c];
        }
        nrm = std::sqrt(nrm) + 1e-9f;
        for (int c = 0; c < TD; ++c) tag[c] /= nrm;

        /* --- 读出：命中探针求和 --- */
        float outs[CD]; std::memset(outs, 0, sizeof(outs));
        float hits[P]; int n_hit = 0;
        for (int p = 0; p < P; ++p) {
            int jj = j[p];
            float sim = dot(st.t[jj], tag, TD) / std::sqrt(float(TD));
            float chk = sigmoid(gain * (sim - CHECK_BIAS)) * (float)st.occ[jj];
            hits[p] = chk;
            if (chk > 0.5f) ++n_hit;
            for (int c = 0; c < CD; ++c) outs[c] += chk * st.v[jj][c];
        }
        float den = (float)(n_hit > 1 ? n_hit : 1);
        float r[D];
        for (int d = 0; d < D; ++d) {
            float s = 0.0f;
            for (int c = 0; c < CD; ++c) s += val_proj[c * D + d] * (outs[c] / den);
            r[d] = s;
        }
        /* --- sgc_blend：二阶 IIR 谱态 readout --- */
        if (sgc_blend > 0.0f) {
            float yn[M][D];
            for (int m = 0; m < M; ++m)
                for (int d = 0; d < D; ++d)
                    yn[m][d] = a[m] * st.sgc[0][m][d] + b[m] * st.sgc[1][m][d] + x[d];
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int m = 0; m < M; ++m) s += coef[m * D + d] * yn[m][d];
                r[d] += sgc_blend * (s / std::sqrt(float(M)));
            }
            /* st.sgc = stack([yn, y1]) */
            std::memcpy(st.sgc[1], st.sgc[0], sizeof(st.sgc[0]));
            std::memcpy(st.sgc[0], yn, sizeof(yn));
        }
        /* --- 写回：P 个探针槽（只加固 / 选择性替换） --- */
        for (int p = 0; p < P; ++p) {
            int jj = st.pj[p];
            float sim = dot(st.t[jj], st.pt, TD) / std::sqrt(float(TD));
            float chk = sigmoid(gain * (sim - CHECK_BIAS));
            if (!st.occ[jj]) {
                for (int c = 0; c < CD; ++c) st.v[jj][c] = z[c];
                for (int c = 0; c < TD; ++c) st.t[jj][c] = st.pt[c];
                st.occ[jj] = 1; st.freq[jj] = 1.0f;
            } else if (chk > 0.5f) {
                st.freq[jj] += 1.0f;
            } else if (st.freq[jj] >= theta_thr) {
                for (int c = 0; c < CD; ++c) st.v[jj][c] = z[c];
                for (int c = 0; c < TD; ++c) st.t[jj][c] = st.pt[c];
                st.freq[jj] = 1.0f;
            } else {
                st.freq[jj] += 1.0f;
            }
        }
        for (int p = 0; p < P; ++p) st.pj[p] = j[p];
        std::memcpy(st.pt, tag, sizeof(tag));
        /* --- 固定实极点基组 readout（LTI） --- */
        if (pole_bank_gain > 0.0f) {
            for (int i = 0; i < 4; ++i)
                for (int d = 0; d < D; ++d)
                    st.pb[i][d] = POLE_BANK[i] * st.pb[i][d] + (1.0f - POLE_BANK[i]) * x[d];
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int i = 0; i < 4; ++i) s += w_pb[i] * st.pb[i][d];
                r[d] += pole_bank_gain * s;
            }
        }
        /* --- SGC 原生短程深度因果卷积 readout --- */
        if (local_gain > 0.0f) {
            for (int d = 0; d < D; ++d) {
                float s = 0.0f;
                for (int k = 0; k < LOCAL_K; ++k) s += w_loc[k] * st.lbuf[k][d];
                r[d] += local_gain * s;
            }
            for (int k = LOCAL_K - 1; k > 0; --k)
                std::memcpy(st.lbuf[k], st.lbuf[k - 1], sizeof(st.lbuf[0]));
            std::memcpy(st.lbuf[0], x, sizeof(st.lbuf[0]));
        }
        std::memcpy(out + (size_t)ti * D, r, sizeof(r));
    }
}

/* ---- 批量导出：一次 ctypes 调用处理 n_windows 个窗口 ---------------------
 * 消除「每窗口一次 Python→ctypes 边界」的开销，让端到端 us/token 只反映
 * C++ 内核 + 共享的 ridge/评估开销，与基线 run_cell 的计时口径逐项对齐。
 * 每个窗口独立重置 State（与 longctx_sgc_bench.evaluate 一致）。
 */
extern "C" void sgc_quality_batch(
    const float *E, const float *val_proj, const float *tag_proj,
    const float *probe, const float *rho, const float *theta, const float *coef,
    const long long *ids_all,   /* n_windows*L */
    int n_windows, int L, int V,
    float gain, float theta_thr, float sgc_blend,
    float local_gain, float local_decay, float pole_bank_gain,
    float *out_all              /* n_windows*L*D */
) {
    for (int w = 0; w < n_windows; ++w) {
        sgc_quality_window(E, val_proj, tag_proj, probe, rho, theta, coef,
                           ids_all + (size_t)w * L, L, V,
                           gain, theta_thr, sgc_blend,
                           local_gain, local_decay, pole_bank_gain,
                           out_all + (size_t)w * L * D, nullptr);
    }
}

/* 单窗口兼容 wrapper（逐位对偶核验用） */
extern "C" void sgc_quality_sequence(
    const float *E, const float *val_proj, const float *tag_proj,
    const float *probe, const float *rho, const float *theta, const float *coef,
    const long long *ids, int L, int V,
    float gain, float theta_thr, float sgc_blend,
    float local_gain, float local_decay, float pole_bank_gain,
    float *out
) {
    sgc_quality_window(E, val_proj, tag_proj, probe, rho, theta, coef,
                       ids, L, V, gain, theta_thr, sgc_blend,
                       local_gain, local_decay, pole_bank_gain, out, nullptr);
}

/* ---- 流式续跑导出 ---------------------------------------------------------
 * 同一 State 布局、同一算子、同一循环，只是把状态的所有权交给调用方：
 * 一次连续处理 L 与分 K 段续跑必须逐位一致，且状态缓冲大小与 L 无关。
 * 这是「O(1) 常驻状态 ⇒ 可流式无限长」的机械证据，不新增任何算子/状态/
 * 参数/门控/路由；状态内容仍是 CollisionAwareHashArm.step 的同一组变量。
 */
extern "C" int sgc_quality_state_size() { return (int)sizeof(State); }

extern "C" void sgc_quality_resume(
    const float *E, const float *val_proj, const float *tag_proj,
    const float *probe, const float *rho, const float *theta, const float *coef,
    const long long *ids, int L, int V,
    float gain, float theta_thr, float sgc_blend,
    float local_gain, float local_decay, float pole_bank_gain,
    void *state_buf, float *out
) {
    sgc_quality_window(E, val_proj, tag_proj, probe, rho, theta, coef,
                       ids, L, V, gain, theta_thr, sgc_blend,
                       local_gain, local_decay, pole_bank_gain, out,
                       (State *)state_buf);
}
