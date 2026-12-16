/* hash_table_core.h —— SimplCore 哈希寻址 SGC 的零依赖 C99 索引核心。
 *
 * 这不是神经网络算子：没有矩阵乘、没有归一化指数、没有可学习参数、
 * 没有跨槽兼容性打分。它只实现经典数据结构三件事：
 *   1. SimHash/LSH 位码：L2 归一化 → 冻结投影点积 → 符号位 → 整数桶号；
 *   2. 开放寻址定容表：insert-if-absent（最早一次写入优先，等价 cummin(inf)）；
 *   3. 单槽 gather 读出 + 逐槽 tag 校验门（标量 sigmoid，非跨槽归一化）。
 *
 * 与 simplcore/core/arch/hsgc.py 的 first_write=true / guard=false /
 * write_gate=false 默认路径严格对偶（逐位一致由 test_hash_table_core.py 锁死）。
 *
 * 本文件由 scripts/build_hash_core.sh 编译为共享库；不依赖 BLAS / torch / CUDA。
 * 状态大小 (S+1)*(cd+td) 个 float，与序列长度 L 无关。
 */
#ifndef SIMPLCORE_HASH_TABLE_CORE_H
#define SIMPLCORE_HASH_TABLE_CORE_H

#include <math.h>
#include <stdlib.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LSH 位码 + tag 归一化。
 * z       : (B, L, cd)        压缩码（val_proj 输出，调用方计算）
 * probe   : (P, nb, cd)       冻结 LSH 投影（行已 L2 归一化）
 * tag_raw : (B, L, td)        tag_proj 输出
 * j       : out (B, L, P)     桶号，取低 log2(S) 位
 * tag     : out (B, L, td)    L2 归一化 tag；零向量替换为确定性单位向量
 * 返回 0 成功，非 0 为参数错误。
 */
int htc_codes(int B, int L, int P, int nb, int cd, int S, int td,
              const float *z, const float *probe, const float *tag_raw,
              long long *j, float *tag, float eps);

/* 表状态推进 + 读出。
 * jq     : (B, L, P)    查询桶号（由当前 z 的 codes 给出）
 * jw     : (B, L, P)    写入桶号（由前驱 zp 的 codes 给出；展平顺序 t*P+p）
 * tw     : (B, L, td)   写入 tag（由前驱 zp 的 codes 给出）
 * out    : out (B, L, cd) 累加读出，已除以 sqrt(P)
 * table  : out (B, S+1, cd+td) 状态；前 S 行哈希表，末行前驱 (z_last, tag_last)
 * 返回 0 成功。
 */
int htc_forward(int B, int L, int P, int S, int cd, int td,
                const float *z, const long long *jq, const long long *jw,
                const float *tag, const float *tw,
                float check_gain, float check_bias,
                float *out, float *table);

/* 流式（无 O(S*L) 物化）版本：逐 token「先读后写」，只维护 S 个 best。
 * 与 htc_forward 逐位对偶：读出用截至 l*P-1 的 cm，当前 token 的写入
 * 不影响自己的读出（严格因果）。工作内存 O(S)，状态仍是不含 L 的定容表。
 */
int htc_forward_stream(int B, int L, int P, int S, int cd, int td,
                       const float *z, const long long *jq, const long long *jw,
                       const float *tag, const float *tw,
                       float check_gain, float check_bias,
                       float *out, float *table);

#ifdef __cplusplus
}
#endif

/* ------------------------------------------------------------------ */
#ifdef SIMPLCORE_HASH_TABLE_CORE_IMPLEMENTATION

static float htc_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    float e = expf(x);
    return e / (1.0f + e);
}

int htc_codes(int B, int L, int P, int nb, int cd, int S, int td,
              const float *z, const float *probe, const float *tag_raw,
              long long *j, float *tag, float eps) {
    if (B <= 0 || L <= 0 || P <= 0 || nb <= 0 || cd <= 0 || S <= 0 || td <= 0)
        return 1;
    if ((S & (S - 1)) != 0) return 2;      /* S 必须是 2 的幂 */
    if (nb > 62) return 3;                  /* 位打包溢出保护 */
    const long long mask = (long long)(S - 1);
    const float unit = 1.0f / sqrtf((float)td);
    const float e2 = eps * eps;

    for (int b = 0; b < B; ++b) {
        for (int l = 0; l < L; ++l) {
            const float *zl = z + ((size_t)b * L + l) * cd;
            /* L2 归一化 x */
            float ss = 0.0f;
            for (int c = 0; c < cd; ++c) ss += zl[c] * zl[c];
            float inv = 1.0f / sqrtf(ss > e2 ? ss : e2);
            for (int p = 0; p < P; ++p) {
                long long bits = 0;
                for (int n = 0; n < nb; ++n) {
                    const float *pr = probe + ((size_t)p * nb + n) * cd;
                    float s = 0.0f;
                    for (int c = 0; c < cd; ++c) s += zl[c] * inv * pr[c];
                    if (s > 0.0f) bits |= (1LL << n);
                }
                j[((size_t)b * L + l) * P + p] = bits & mask;
            }
            /* tag 归一化 + 零向量确定性替换 */
            const float *tr = tag_raw + ((size_t)b * L + l) * td;
            float *tg = tag + ((size_t)b * L + l) * td;
            float ts = 0.0f;
            for (int d = 0; d < td; ++d) ts += tr[d] * tr[d];
            if (ts <= 0.0f) {
                for (int d = 0; d < td; ++d) tg[d] = unit;
            } else {
                float ti = 1.0f / sqrtf(ts > e2 ? ts : e2);
                for (int d = 0; d < td; ++d) tg[d] = tr[d] * ti;
            }
        }
    }
    return 0;
}

int htc_forward(int B, int L, int P, int S, int cd, int td,
                const float *z, const long long *jq, const long long *jw,
                const float *tag, const float *tw,
                float check_gain, float check_bias,
                float *out, float *table) {
    if (B <= 0 || L <= 0 || P <= 0 || S <= 0 || cd <= 0 || td <= 0) return 1;
    if ((S & (S - 1)) != 0) return 2;
    const size_t N = (size_t)L * P;
    const float inv_sqrt_td = 1.0f / sqrtf((float)td);
    const float inv_sqrt_P = 1.0f / sqrtf((float)P);
    const size_t stride = (size_t)(cd + td);
    const size_t tab_b = (size_t)(S + 1) * stride;

    for (int b = 0; b < B; ++b) {
        /* 每桶最早写入事件（cummin(inf) 等价）；best = e+1，inf 表示空 */
        float *best = (float *)malloc((size_t)S * sizeof(float));
        if (!best) return 4;
        for (int s = 0; s < S; ++s) best[s] = INFINITY;

        /* 清零输出与状态 */
        for (size_t i = 0; i < (size_t)L * cd; ++i)
            out[(size_t)b * L * cd + i] = 0.0f;
        for (size_t i = 0; i < tab_b; ++i)
            table[(size_t)b * tab_b + i] = 0.0f;

        /* last[b][s][t] = cm[b][s][t*P-1]；用扁平 (S*L) 数组 */
        float *last = (float *)malloc((size_t)S * L * sizeof(float));
        if (!last) { free(best); return 4; }
        for (size_t i = 0; i < (size_t)S * L; ++i) last[i] = INFINITY;

        for (size_t e = 0; e < N; ++e) {
            const long long s = jw[(size_t)b * N + e] & (S - 1);
            if (s >= 0 && s < S) {
                float cand = (float)(e + 1);
                if (cand < best[s]) best[s] = cand;   /* insert-if-absent */
            }
            /* t*P-1 == e  → t = (e+1)/P，且 (e+1)%P==0 */
            if ((e + 1) % (size_t)P == 0) {
                size_t t = (e + 1) / P;
                if (t < (size_t)L) {
                    for (int s2 = 0; s2 < S; ++s2)
                        last[(size_t)s2 * L + t] = best[s2];
                }
            }
        }

        /* 读出：逐 token、逐探针，单槽 gather + tag 校验 */
        for (int l = 0; l < L; ++l) {
            for (int p = 0; p < P; ++p) {
                long long s = jq[((size_t)b * L + l) * P + p] & (S - 1);
                float posf = (l == 0) ? INFINITY : last[(size_t)s * L + l];
                int have = (posf > 0.0f) && isfinite(posf);
                if (!have) continue;
                long long tok = ((long long)posf - 1) / P;
                if (tok < 0) tok = 0;
                if (tok >= L) tok = L - 1;
                const float *rd = z + ((size_t)b * L + tok) * cd;
                const float *tgs = tw + ((size_t)b * L + tok) * td;
                const float *tgq = tag + ((size_t)b * L + l) * td;
                float dot = 0.0f;
                for (int d = 0; d < td; ++d) dot += tgq[d] * tgs[d];
                float g = htc_sigmoid(check_gain * (dot * inv_sqrt_td - check_bias));
                float *o = out + ((size_t)b * L + l) * cd;
                for (int c = 0; c < cd; ++c) o[c] += rd[c] * g * inv_sqrt_P;
            }
        }

        /* 状态表：前 S 行取每桶最早写入 token 的 (z, tw)，末行存前驱 */
        for (int s = 0; s < S; ++s) {
            float *row = table + (size_t)b * tab_b + (size_t)s * stride;
            if (!isfinite(best[s])) continue;
            long long tok = ((long long)best[s] - 1) / P;
            if (tok < 0) tok = 0;
            if (tok >= L) tok = L - 1;
            const float *rd = z + ((size_t)b * L + tok) * cd;
            const float *tgs = tw + ((size_t)b * L + tok) * td;
            for (int c = 0; c < cd; ++c) row[c] = rd[c];
            for (int d = 0; d < td; ++d) row[cd + d] = tgs[d];
        }
        float *prev = table + (size_t)b * tab_b + (size_t)S * stride;
        const float *zl = z + ((size_t)b * L + (L - 1)) * cd;
        const float *tgl = tag + ((size_t)b * L + (L - 1)) * td;
        for (int c = 0; c < cd; ++c) prev[c] = zl[c];
        for (int d = 0; d < td; ++d) prev[cd + d] = tgl[d];

        free(last);
        free(best);
    }
    return 0;
}

int htc_forward_stream(int B, int L, int P, int S, int cd, int td,
                       const float *z, const long long *jq, const long long *jw,
                       const float *tag, const float *tw,
                       float check_gain, float check_bias,
                       float *out, float *table) {
    if (B <= 0 || L <= 0 || P <= 0 || S <= 0 || cd <= 0 || td <= 0) return 1;
    if ((S & (S - 1)) != 0) return 2;
    const float inv_sqrt_td = 1.0f / sqrtf((float)td);
    const float inv_sqrt_P = 1.0f / sqrtf((float)P);
    const size_t stride = (size_t)(cd + td);
    const size_t tab_b = (size_t)(S + 1) * stride;

    for (int b = 0; b < B; ++b) {
        float *best = (float *)malloc((size_t)S * sizeof(float));
        if (!best) return 4;
        for (int s = 0; s < S; ++s) best[s] = INFINITY;
        for (size_t i = 0; i < (size_t)L * cd; ++i)
            out[(size_t)b * L * cd + i] = 0.0f;
        for (size_t i = 0; i < tab_b; ++i)
            table[(size_t)b * tab_b + i] = 0.0f;

        for (int l = 0; l < L; ++l) {
            /* --- 先读：best 此刻 = cm[..., l*P-1] --- */
            for (int p = 0; p < P; ++p) {
                long long s = jq[((size_t)b * L + l) * P + p] & (S - 1);
                float posf = best[s];
                int have = (posf > 0.0f) && isfinite(posf);
                if (!have) continue;
                long long tok = ((long long)posf - 1) / P;
                if (tok < 0) tok = 0;
                if (tok >= L) tok = L - 1;
                const float *rd = z + ((size_t)b * L + tok) * cd;
                const float *tgs = tw + ((size_t)b * L + tok) * td;
                const float *tgq = tag + ((size_t)b * L + l) * td;
                float dot = 0.0f;
                for (int d = 0; d < td; ++d) dot += tgq[d] * tgs[d];
                float g = htc_sigmoid(check_gain * (dot * inv_sqrt_td - check_bias));
                float *o = out + ((size_t)b * L + l) * cd;
                for (int c = 0; c < cd; ++c) o[c] += rd[c] * g * inv_sqrt_P;
            }
            /* --- 后写：处理 l 的 P 个写入事件 --- */
            for (int p = 0; p < P; ++p) {
                size_t e = (size_t)l * P + p;
                long long s = jw[(size_t)b * L * P + e] & (S - 1);
                float cand = (float)(e + 1);
                if (cand < best[s]) best[s] = cand;   /* insert-if-absent */
            }
        }

        for (int s = 0; s < S; ++s) {
            float *row = table + (size_t)b * tab_b + (size_t)s * stride;
            if (!isfinite(best[s])) continue;
            long long tok = ((long long)best[s] - 1) / P;
            if (tok < 0) tok = 0;
            if (tok >= L) tok = L - 1;
            const float *rd = z + ((size_t)b * L + tok) * cd;
            const float *tgs = tw + ((size_t)b * L + tok) * td;
            for (int c = 0; c < cd; ++c) row[c] = rd[c];
            for (int d = 0; d < td; ++d) row[cd + d] = tgs[d];
        }
        float *prev = table + (size_t)b * tab_b + (size_t)S * stride;
        const float *zl = z + ((size_t)b * L + (L - 1)) * cd;
        const float *tgl = tag + ((size_t)b * L + (L - 1)) * td;
        for (int c = 0; c < cd; ++c) prev[c] = zl[c];
        for (int d = 0; d < td; ++d) prev[cd + d] = tgl[d];
        free(best);
    }
    return 0;
}

#endif /* SIMPLCORE_HASH_TABLE_CORE_IMPLEMENTATION */
#endif /* SIMPLCORE_HASH_TABLE_CORE_H */
