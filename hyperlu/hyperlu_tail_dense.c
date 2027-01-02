/*
 * hyperlu_tail_dense.c
 *
 * Two-Phase Sparse-Prefix + Dense Trailing Schur Complement LU (HyperLU Phase-2 Dense Core).
 *
 * Inspired by SnuSOLVER (ICS 2025) and CKTSO (arXiv:2411.14082 Section V-A):
 * Many large asymmetric circuit matrices (e.g., twotone, onetone2) have >90% sparse
 * prefix rows followed by a compact, high-density trailing K x K block containing
 * 60-95% of all factorization FLOPs. Traditional left-looking CSR repeatedly gathers/scatters
 * the same trailing columns, achieving only 3-5 GFLOP/s on 4 cores.
 *
 * This engine splits [0..n) into sparse prefix [0..s0) and dense tail [s0..n) (K = n - s0):
 *   Phase 1: Factor sparse prefix [0..s0) in parallel (Cluster + Lock-Free Pipeline).
 *   Phase 2: Assemble dense Schur complement S = B_22 - L_21 * U_12 in parallel.
 *            Each row r owns S[r, 0..K) in L1d cache -> zero atomics, zero gather/scatter!
 *   Phase 3: Factor dense K x K matrix S with blocked partial-pivoted DGETRF
 *            (parallel DLASWP + DTRSM + runtime-dispatched AVX-512F ZMM 6x24 DGEMM).
 *   Solve:   Sparse L_11 fwd -> L_21 update -> piv_loc swap -> Dense L_22/U_22 DTRSV -> Sparse U_11+U_12 bwd.
 */

#include "hyperlu_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sched.h>

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NICS_TD_CAN_AVX2 1
#define NICS_TD_CAN_AVX512 1
static int td_use_avx512f(void)
{
    static int v = -1;
    if (v < 0) v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    return v;
}
#endif

typedef struct
{
    _uint_t  n;
    _uint_t  s0;
    _uint_t  K;
    _uint_t  ld;         /* 64-byte aligned leading dimension >= K */
    double  *S;          /* K x ld dense trailing Schur complement (L unit-lower, U upper) */
    double  *dinv;       /* length K: 1 / U[r, r] */
    double  *solve_tmp;  /* length ld */
    _uint_t *piv_loc;    /* length K: local row swaps from partial-pivoted DGETRF */

    /* Prefix level schedule restricted to k < s0 */
    _uint_t  pref_n_lv;
    _uint_t *pref_lv_ptr;
    _uint_t *pref_lv_rows;

    /* For each prefix row j < s0: first position in [lu_u_ap[j], lu_u_ap[j+1]) with col >= s0 */
    _uint_t *u_s0_pos;
    /* For each prefix supernode sid (sn->start + sn->size <= s0): first q in sn->cols with col >= s0 */
    _uint_t *sn_s0_pos;
    _uint_t  sn_s0_cnt;

    /* Parallel coordination */
    const _double_t *ax;
    _uint_t  n_act;
    int      check_stab;
    _Alignas(64) volatile int     bar_cnt;
    _Alignas(64) volatile int     bar_gen;
    _Alignas(64) volatile int     bar_waiters;
    _Alignas(64) volatile _uint_t tile_next;
    _Alignas(64) volatile int     par_err;
    _Alignas(64) volatile int     par_err_slot[2];
    _Alignas(64) volatile _uint_t par_sing;
    /* Mixed-precision FP32 dense tail state (Wave 8D) */
    float   *S32;
    float   *dinv32;
    float   *solve_tmp32;
    _uint_t  ld32;
    int      use_fp32;
    int      fp32_verified;
    int      fp32_disabled;
    double  *ir_r;
    double  *ir_dx;
    double  *ir_b;

    /* Per-panel pivot broadcast for parallel DLASWP */
    _uint_t  cur_k0, cur_k1;
} NicsTailDense;

static void td_barrier(NicsTailDense *td, int nth)
{
    nics_fast_barrier_wait(&td->bar_cnt, &td->bar_gen, &td->bar_waiters, nth);
}

/* ============================================================================
 * Dense Kernels: DTRSM + DGEMM (AVX-512F ZMM 6x24, AVX2+FMA 4x8, Scalar)
 * ============================================================================ */

#ifdef NICS_TD_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline void td_dgemm_6x24_zmm(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    double *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc;
    double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
    __m512d t00 = _mm512_loadu_pd(c0), t01 = _mm512_loadu_pd(c0 + 8), t02 = _mm512_loadu_pd(c0 + 16);
    __m512d t10 = _mm512_loadu_pd(c1), t11 = _mm512_loadu_pd(c1 + 8), t12 = _mm512_loadu_pd(c1 + 16);
    __m512d t20 = _mm512_loadu_pd(c2), t21 = _mm512_loadu_pd(c2 + 8), t22 = _mm512_loadu_pd(c2 + 16);
    __m512d t30 = _mm512_loadu_pd(c3), t31 = _mm512_loadu_pd(c3 + 8), t32 = _mm512_loadu_pd(c3 + 16);
    __m512d t40 = _mm512_loadu_pd(c4), t41 = _mm512_loadu_pd(c4 + 8), t42 = _mm512_loadu_pd(c4 + 16);
    __m512d t50 = _mm512_loadu_pd(c5), t51 = _mm512_loadu_pd(c5 + 8), t52 = _mm512_loadu_pd(c5 + 16);
    const double *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda;
    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
    for (_uint_t k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk);
        __m512d b1 = _mm512_loadu_pd(bk + 8);
        __m512d b2 = _mm512_loadu_pd(bk + 16);
        __m512d av;
        av = _mm512_set1_pd(a0[k]); t00 = _mm512_fnmadd_pd(av, b0, t00); t01 = _mm512_fnmadd_pd(av, b1, t01); t02 = _mm512_fnmadd_pd(av, b2, t02);
        av = _mm512_set1_pd(a1[k]); t10 = _mm512_fnmadd_pd(av, b0, t10); t11 = _mm512_fnmadd_pd(av, b1, t11); t12 = _mm512_fnmadd_pd(av, b2, t12);
        av = _mm512_set1_pd(a2[k]); t20 = _mm512_fnmadd_pd(av, b0, t20); t21 = _mm512_fnmadd_pd(av, b1, t21); t22 = _mm512_fnmadd_pd(av, b2, t22);
        av = _mm512_set1_pd(a3[k]); t30 = _mm512_fnmadd_pd(av, b0, t30); t31 = _mm512_fnmadd_pd(av, b1, t31); t32 = _mm512_fnmadd_pd(av, b2, t32);
        av = _mm512_set1_pd(a4[k]); t40 = _mm512_fnmadd_pd(av, b0, t40); t41 = _mm512_fnmadd_pd(av, b1, t41); t42 = _mm512_fnmadd_pd(av, b2, t42);
        av = _mm512_set1_pd(a5[k]); t50 = _mm512_fnmadd_pd(av, b0, t50); t51 = _mm512_fnmadd_pd(av, b1, t51); t52 = _mm512_fnmadd_pd(av, b2, t52);
    }
    _mm512_storeu_pd(c0, t00); _mm512_storeu_pd(c0 + 8, t01); _mm512_storeu_pd(c0 + 16, t02);
    _mm512_storeu_pd(c1, t10); _mm512_storeu_pd(c1 + 8, t11); _mm512_storeu_pd(c1 + 16, t12);
    _mm512_storeu_pd(c2, t20); _mm512_storeu_pd(c2 + 8, t21); _mm512_storeu_pd(c2 + 16, t22);
    _mm512_storeu_pd(c3, t30); _mm512_storeu_pd(c3 + 8, t31); _mm512_storeu_pd(c3 + 16, t32);
    _mm512_storeu_pd(c4, t40); _mm512_storeu_pd(c4 + 8, t41); _mm512_storeu_pd(c4 + 16, t42);
    _mm512_storeu_pd(c5, t50); _mm512_storeu_pd(c5 + 8, t51); _mm512_storeu_pd(c5 + 16, t52);
}

__attribute__((target("avx512f,fma")))
static void td_dgemm_sub_avx512(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    const _uint_t NC = 192U;
    for (_uint_t jj = j0; jj < j1; jj += NC)
    {
        _uint_t je = (jj + NC > j1) ? j1 : (jj + NC);
        _uint_t i = i0;
        for (; i + 5 < i1; i += 6)
        {
            _uint_t j = jj;
            for (; j + 23 < je; j += 24)
                td_dgemm_6x24_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
            for (; j + 7 < je; j += 8)
            {
                double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                __m512d t0 = _mm512_loadu_pd(c0), t1 = _mm512_loadu_pd(c1), t2 = _mm512_loadu_pd(c2);
                __m512d t3 = _mm512_loadu_pd(c3), t4 = _mm512_loadu_pd(c4), t5 = _mm512_loadu_pd(c5);
                const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512d bv = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                    t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), bv, t0);
                    t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), bv, t1);
                    t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), bv, t2);
                    t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), bv, t3);
                    t4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), bv, t4);
                    t5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), bv, t5);
                }
                _mm512_storeu_pd(c0, t0); _mm512_storeu_pd(c1, t1); _mm512_storeu_pd(c2, t2);
                _mm512_storeu_pd(c3, t3); _mm512_storeu_pd(c4, t4); _mm512_storeu_pd(c5, t5);
            }
            for (; j < je; ++j)
            {
                for (_uint_t r = 0; r < 6; ++r)
                {
                    double acc = C[(size_t)(i + r) * ldc + j];
                    const double *ar = A + (size_t)(i + r) * lda;
                    for (_uint_t k = 0; k < klen; ++k) acc -= ar[k] * B[(size_t)k * ldb + j];
                    C[(size_t)(i + r) * ldc + j] = acc;
                }
            }
        }
        for (; i < i1; ++i)
        {
            double *ci = C + (size_t)i * ldc;
            const double *ai = A + (size_t)i * lda;
            _uint_t j = jj;
            for (; j + 15 < je; j += 16)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j), t1 = _mm512_loadu_pd(ci + j + 8);
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512d av = _mm512_set1_pd(ai[k]);
                    const double *bk = B + (size_t)k * ldb + j;
                    t0 = _mm512_fnmadd_pd(av, _mm512_loadu_pd(bk), t0);
                    t1 = _mm512_fnmadd_pd(av, _mm512_loadu_pd(bk + 8), t1);
                }
                _mm512_storeu_pd(ci + j, t0); _mm512_storeu_pd(ci + j + 8, t1);
            }
            for (; j + 7 < je; j += 8)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j);
                for (_uint_t k = 0; k < klen; ++k)
                    t0 = _mm512_fnmadd_pd(_mm512_set1_pd(ai[k]), _mm512_loadu_pd(B + (size_t)k * ldb + j), t0);
                _mm512_storeu_pd(ci + j, t0);
            }
            for (; j < je; ++j)
            {
                double acc = ci[j];
                for (_uint_t k = 0; k < klen; ++k) acc -= ai[k] * B[(size_t)k * ldb + j];
                ci[j] = acc;
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void td_dtrsm_u_avx512(double *S, size_t ld, _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    for (_uint_t i = 1; i < kb; ++i)
    {
        double *sr = S + (size_t)(k0 + i) * ld;
        _uint_t j = c0;
        for (; j + 15 < c1; j += 16)
        {
            __m512d t0 = _mm512_loadu_pd(sr + j), t1 = _mm512_loadu_pd(sr + j + 8);
            for (_uint_t p = 0; p < i; ++p)
            {
                __m512d lv = _mm512_set1_pd(sr[k0 + p]);
                const double *sp = S + (size_t)(k0 + p) * ld + j;
                t0 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(sp), t0);
                t1 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(sp + 8), t1);
            }
            _mm512_storeu_pd(sr + j, t0);
            _mm512_storeu_pd(sr + j + 8, t1);
        }
        for (; j + 7 < c1; j += 8)
        {
            __m512d t0 = _mm512_loadu_pd(sr + j);
            for (_uint_t p = 0; p < i; ++p)
                t0 = _mm512_fnmadd_pd(_mm512_set1_pd(sr[k0 + p]), _mm512_loadu_pd(S + (size_t)(k0 + p) * ld + j), t0);
            _mm512_storeu_pd(sr + j, t0);
        }
        for (; j < c1; ++j)
        {
            double acc = sr[j];
            for (_uint_t p = 0; p < i; ++p) acc -= sr[k0 + p] * S[(size_t)(k0 + p) * ld + j];
            sr[j] = acc;
        }
    }
}
#endif

static void td_dgemm_sub(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    if (i0 >= i1 || j0 >= j1 || klen == 0) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td_dgemm_sub_avx512(C, ldc, A, lda, B, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif
    for (_uint_t i = i0; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        for (_uint_t k = 0; k < klen; ++k)
        {
            double av = ai[k];
            if (av == 0.0) continue;
            const double *bk = B + (size_t)k * ldb;
            _uint_t j = j0;
#ifdef NICS_TD_CAN_AVX2
            __m256d avv = _mm256_set1_pd(av);
            for (; j + 7 < j1; j += 8)
            {
                __m256d c0 = _mm256_loadu_pd(ci + j);
                __m256d c1 = _mm256_loadu_pd(ci + j + 4);
                c0 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(bk + j), c0);
                c1 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(bk + j + 4), c1);
                _mm256_storeu_pd(ci + j, c0);
                _mm256_storeu_pd(ci + j + 4, c1);
            }
#endif
            for (; j < j1; ++j) ci[j] -= av * bk[j];
        }
    }
}

static void td_dtrsm_u(double *S, size_t ld, _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    if (c0 >= c1 || kb <= 1) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td_dtrsm_u_avx512(S, ld, k0, kb, c0, c1);
        return;
    }
#endif
    for (_uint_t i = 1; i < kb; ++i)
    {
        double *sr = S + (size_t)(k0 + i) * ld;
        for (_uint_t p = 0; p < i; ++p)
        {
            double lv = sr[k0 + p];
            if (lv == 0.0) continue;
            const double *sp = S + (size_t)(k0 + p) * ld;
            _uint_t j = c0;
#ifdef NICS_TD_CAN_AVX2
            __m256d lvv = _mm256_set1_pd(lv);
            for (; j + 3 < c1; j += 4)
            {
                __m256d t = _mm256_loadu_pd(sr + j);
                t = _mm256_fnmadd_pd(lvv, _mm256_loadu_pd(sp + j), t);
                _mm256_storeu_pd(sr + j, t);
            }
#endif
            for (; j < c1; ++j) sr[j] -= lv * sp[j];
        }
    }
}

#ifdef NICS_TD_CAN_AVX512
__attribute__((target("avx512f,fma")))
static int td_factor_panel_piv_avx512(NicsLUContext *ctx, NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
    double *S = td->S;
    _uint_t K = td->K, ld = td->ld;
    _uint_t next_piv = k0;
    double next_max = 0.0;

    /* Initial pivot search for k = k0 */
    for (_uint_t r = k0; r < K; ++r)
    {
        double v = fabs(S[(size_t)r * ld + k0]);
        if (v > next_max) { next_max = v; next_piv = r; }
    }

    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = next_piv;
        double max_a = next_max;
        td->piv_loc[k] = piv_r;
        if (nics_is_bad_double(max_a) || max_a == 0.0)
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return (max_a == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
        }
        if (piv_r != k)
        {
            double *rk = S + (size_t)k * ld;
            double *rp = S + (size_t)piv_r * ld;
            for (_uint_t c = k0; c < k1; ++c)
            {
                double tmp = rk[c]; rk[c] = rp[c]; rp[c] = tmp;
            }
        }
        double piv = S[(size_t)k * ld + k];
        double inv = 1.0 / piv;
        td->dinv[k] = inv;

        _uint_t c0 = k + 1;
        if (c0 >= k1)
        {
            /* Last column in panel: just scale L column */
            for (_uint_t r = k + 1; r < K; ++r)
                S[(size_t)r * ld + k] *= inv;
            continue;
        }

        _uint_t rem = k1 - c0;
        next_piv = k + 1;
        next_max = -1.0;

        /* Keep pivot row S[k, c0..k1) resident in ZMM registers (rem <= 63 -> at most 8 ZMM) */
        const double * __restrict sk = S + (size_t)k * ld + c0;
        __m512d p[8];
        __mmask8 mk[8];
        _uint_t nv = (rem + 7U) >> 3;
        if (nv > 8U) nv = 8U;
        for (_uint_t v = 0; v < nv; ++v)
        {
            _uint_t off = v << 3;
            _uint_t left = rem - off;
            mk[v] = (left >= 8U) ? (__mmask8)0xFFU : (__mmask8)((1U << left) - 1U);
            p[v] = _mm512_maskz_loadu_pd(mk[v], sk + off);
        }

        /* Single pass over r in [k+1..K): scale L[r,k], update [c0..k1), track max |S[r, k+1]| */
        if (rem <= 64U)
        {
            for (_uint_t r = k + 1; r < K; ++r)
            {
                double * __restrict sr = S + (size_t)r * ld;
                double lval = sr[k] * inv;
                sr[k] = lval;
                double * __restrict sc = sr + c0;
                if (lval != 0.0)
                {
                    __m512d lv = _mm512_set1_pd(lval);
                    for (_uint_t v = 0; v < nv; ++v)
                    {
                        _uint_t off = v << 3;
                        __m512d tv = _mm512_maskz_loadu_pd(mk[v], sc + off);
                        tv = _mm512_fnmadd_pd(lv, p[v], tv);
                        _mm512_mask_storeu_pd(sc + off, mk[v], tv);
                    }
                }
                double av = fabs(sc[0]);
                if (av > next_max) { next_max = av; next_piv = r; }
            }
        }
        else
        {
            for (_uint_t r = k + 1; r < K; ++r)
            {
                double * __restrict sr = S + (size_t)r * ld;
                double lval = sr[k] * inv;
                sr[k] = lval;
                if (lval != 0.0)
                {
                    const double * __restrict skf = S + (size_t)k * ld;
                    for (_uint_t c = c0; c < k1; ++c)
                        sr[c] -= lval * skf[c];
                }
                double av = fabs(sr[c0]);
                if (av > next_max) { next_max = av; next_piv = r; }
            }
        }
    }
    return NICS_OK;
}

__attribute__((target("avx512f,fma")))
static void td_dlaswp_cols_avx512(double *S, size_t ld, const _uint_t *piv_loc, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    _uint_t len = c1 - c0;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = piv_loc[k];
        if (piv_r == k) continue;
        double * __restrict rk = S + (size_t)k * ld + c0;
        double * __restrict rp = S + (size_t)piv_r * ld + c0;
        _uint_t j = 0;
        for (; j + 7 < len; j += 8)
        {
            __m512d a = _mm512_loadu_pd(rk + j);
            __m512d b = _mm512_loadu_pd(rp + j);
            _mm512_storeu_pd(rk + j, b);
            _mm512_storeu_pd(rp + j, a);
        }
        for (; j < len; ++j)
        {
            double tmp = rk[j]; rk[j] = rp[j]; rp[j] = tmp;
        }
    }
}
#endif

/* Factor dense panel S[k0..K, k0..k1) WITH partial pivoting inside [k..K).
 * Swaps within [k0..k1) immediately; records piv_loc[k] so DLASWP swaps [k1..K) (fused w/ DTRSM) and [0..k0) (deferred)! */
static int td_factor_panel_piv(NicsLUContext *ctx, NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f() && (k1 - k0) <= 64U)
        return td_factor_panel_piv_avx512(ctx, td, k0, k1, sing_row);
#endif
    double *S = td->S;
    _uint_t K = td->K, ld = td->ld;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = k;
        double max_a = fabs(S[(size_t)k * ld + k]);
        for (_uint_t r = k + 1; r < K; ++r)
        {
            double v = fabs(S[(size_t)r * ld + k]);
            if (v > max_a) { max_a = v; piv_r = r; }
        }
        td->piv_loc[k] = piv_r;
        if (nics_is_bad_double(max_a) || max_a == 0.0)
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return (max_a == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
        }
        if (piv_r != k)
        {
            double *rk = S + (size_t)k * ld;
            double *rp = S + (size_t)piv_r * ld;
            for (_uint_t c = k0; c < k1; ++c)
            {
                double tmp = rk[c]; rk[c] = rp[c]; rp[c] = tmp;
            }
        }
        double piv = S[(size_t)k * ld + k];
        double inv = 1.0 / piv;
        td->dinv[k] = inv;
        for (_uint_t r = k + 1; r < K; ++r)
        {
            double *sr = S + (size_t)r * ld;
            double lval = sr[k] * inv;
            sr[k] = lval;
            if (lval != 0.0)
            {
                const double *sk = S + (size_t)k * ld;
                for (_uint_t c = k + 1; c < k1; ++c)
                    sr[c] -= lval * sk[c];
            }
        }
    }
    return NICS_OK;
}

static void td_dlaswp_cols(NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    double *S = td->S;
    _uint_t ld = td->ld;
    if (c0 >= c1) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td_dlaswp_cols_avx512(S, ld, td->piv_loc, k0, k1, c0, c1);
        return;
    }
#endif
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = td->piv_loc[k];
        if (piv_r == k) continue;
        double *rk = S + (size_t)k * ld + c0;
        double *rp = S + (size_t)piv_r * ld + c0;
        _uint_t len = c1 - c0;
        for (_uint_t j = 0; j < len; ++j)
        {
            double tmp = rk[j]; rk[j] = rp[j]; rp[j] = tmp;
        }
    }
}

/* ============================================================================
 * Phase 2: Parallel L1d-Resident Schur Complement Assembly S[r, 0..K)
 * ============================================================================ */

static int td_assemble_row(NicsLUContext *ctx, NicsTailDense *td, NicsThreadWork *ws, const _double_t *ax, _uint_t r)
{
    _uint_t s0 = td->s0, K = td->K, ld = td->ld;
    _uint_t k = s0 + r;
    double * __restrict Srow = td->S + (size_t)r * ld;
    double * __restrict w = ws->w_real;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _int_t  * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sns;
    const _uint_t * __restrict u_s0_pos = td->u_s0_pos;
    const _uint_t * __restrict sn_s0_pos = td->sn_s0_pos;
    const _double_t * __restrict rscale = ctx->row_scale;
    const _double_t * __restrict cscale = ctx->col_scale;
    const int has_scale = ctx->has_static_scale;
    double rs = (has_scale && rscale) ? rscale[ctx->row_perm[k]] : 1.0;

    memset(Srow, 0, (size_t)K * sizeof(double));

    /* Scatter B[k, *]: prefix cols -> w[], tail cols -> directly into L1d-resident Srow[] */
    for (_uint_t p = b_ap[k]; p < b_ap[k + 1]; ++p)
    {
        _uint_t orig_c = b_ai[p];
        _uint_t sc = b_step ? b_step[p] : col_to_step[orig_c];
        double val = ax[b_map[p]];
        if (has_scale)
        {
            double cs = cscale ? cscale[orig_c] : 1.0;
            val = rs * val * cs;
        }
        if (sc < s0) w[sc] = val;
        else Srow[sc - s0] = val;
    }

    /* Update from L[k, 0..s0) (lu_l_ai is strictly ascending) */
    _uint_t p = l_ap[k], le = l_ap[k + 1];
    while (p < le)
    {
        _uint_t j = l_ai[p];
        if (j >= s0) break;
        _int_t sid = row_to_sn ? row_to_sn[j] : -1;
        if (sid >= 0 && sns && (_uint_t)sid < td->sn_s0_cnt)
        {
            const NicsSupernode *sn = &sns[sid];
            _uint_t sn0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t tri_stride = sn->tri_stride, stride = sn->stride;
            const double * __restrict tri = sn->tri;
            const double * __restrict up = sn->u_panel;
            const _uint_t * __restrict cols = sn->cols;
            double * __restrict ws0 = w + sn0;
            _uint_t * __restrict rows_b = ws->sn_rows_buf;
            double  * __restrict lvals_b = ws->sn_lval_buf;
            _uint_t nb = 0;
            while (p < le && l_ai[p] < s0 && row_to_sn[l_ai[p]] == sid)
            {
                _uint_t jj = l_ai[p];
                _uint_t rj = jj - sn0;
                double wjj = ws0[rj];
                ws0[rj] = 0.0;
                double lkj = wjj * dinv[jj];
                l_ax[p] = lkj;
                if (lkj != 0.0)
                {
                    const double * __restrict tr = tri + (size_t)rj * tri_stride;
                    for (_uint_t c = rj + 1; c < bs; ++c) ws0[c] -= lkj * tr[c];
                    rows_b[nb] = rj;
                    lvals_b[nb] = lkj;
                    nb++;
                }
                p++;
            }
            if (nb > 0 && m > 0)
            {
                _uint_t qt = sn_s0_pos[sid];
                /* Prefix cols [0..qt) -> w[] */
                for (_uint_t b = 0; b < nb; ++b)
                {
                    double lv = lvals_b[b];
                    const double * __restrict ub = up + (size_t)rows_b[b] * stride;
                    for (_uint_t q = 0; q < qt; ++q)
                        w[cols[q]] -= lv * ub[q];
                }
                /* Tail cols [qt..m) -> directly into L1d-resident Srow[] (4-row unrolled!) */
                _uint_t b = 0;
                for (; b + 3 < nb; b += 4)
                {
                    double l0 = lvals_b[b], l1 = lvals_b[b + 1], l2 = lvals_b[b + 2], l3 = lvals_b[b + 3];
                    const double * __restrict u0 = up + (size_t)rows_b[b]     * stride;
                    const double * __restrict u1 = up + (size_t)rows_b[b + 1] * stride;
                    const double * __restrict u2 = up + (size_t)rows_b[b + 2] * stride;
                    const double * __restrict u3 = up + (size_t)rows_b[b + 3] * stride;
                    for (_uint_t q = qt; q < m; ++q)
                        Srow[cols[q] - s0] -= (l0 * u0[q] + l1 * u1[q]) + (l2 * u2[q] + l3 * u3[q]);
                }
                for (; b < nb; ++b)
                {
                    double lv = lvals_b[b];
                    const double * __restrict ub = up + (size_t)rows_b[b] * stride;
                    for (_uint_t q = qt; q < m; ++q)
                        Srow[cols[q] - s0] -= lv * ub[q];
                }
            }
        }
        else
        {
            double wj = w[j];
            w[j] = 0.0;
            double lkj = wj * dinv[j];
            l_ax[p] = lkj;
            if (lkj != 0.0)
            {
                _uint_t ujs = u_ap[j] + 1, ujt = u_s0_pos[j], uje = u_ap[j + 1];
                for (_uint_t q = ujs; q < ujt; ++q)
                    w[u_ai[q]] -= lkj * u_ax[q];
                for (_uint_t q = ujt; q < uje; ++q)
                    Srow[u_ai[q] - s0] -= lkj * u_ax[q];
            }
            p++;
        }
    }
    return NICS_OK;
}

/* ============================================================================
 * Mixed-Precision FP32 Dense Kernels (AVX-512F ZMM 6x48 SGEMM, STRSM, Panel,
 * SLASWP, and FP64-Accumulated Schur Complement Assembly)
 * ============================================================================ */

#ifdef NICS_TD_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline void td32_sgemm_6x48_zmm(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t klen)
{
    float *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc;
    float *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
    __m512 t00 = _mm512_loadu_ps(c0), t01 = _mm512_loadu_ps(c0 + 16), t02 = _mm512_loadu_ps(c0 + 32);
    __m512 t10 = _mm512_loadu_ps(c1), t11 = _mm512_loadu_ps(c1 + 16), t12 = _mm512_loadu_ps(c1 + 32);
    __m512 t20 = _mm512_loadu_ps(c2), t21 = _mm512_loadu_ps(c2 + 16), t22 = _mm512_loadu_ps(c2 + 32);
    __m512 t30 = _mm512_loadu_ps(c3), t31 = _mm512_loadu_ps(c3 + 16), t32 = _mm512_loadu_ps(c3 + 32);
    __m512 t40 = _mm512_loadu_ps(c4), t41 = _mm512_loadu_ps(c4 + 16), t42 = _mm512_loadu_ps(c4 + 32);
    __m512 t50 = _mm512_loadu_ps(c5), t51 = _mm512_loadu_ps(c5 + 16), t52 = _mm512_loadu_ps(c5 + 32);
    const float *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda;
    const float *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
    for (_uint_t k = 0; k < klen; ++k)
    {
        const float *bk = B + (size_t)k * ldb;
        __m512 b0 = _mm512_loadu_ps(bk);
        __m512 b1 = _mm512_loadu_ps(bk + 16);
        __m512 b2 = _mm512_loadu_ps(bk + 32);
        __m512 av;
        av = _mm512_set1_ps(a0[k]); t00 = _mm512_fnmadd_ps(av, b0, t00); t01 = _mm512_fnmadd_ps(av, b1, t01); t02 = _mm512_fnmadd_ps(av, b2, t02);
        av = _mm512_set1_ps(a1[k]); t10 = _mm512_fnmadd_ps(av, b0, t10); t11 = _mm512_fnmadd_ps(av, b1, t11); t12 = _mm512_fnmadd_ps(av, b2, t12);
        av = _mm512_set1_ps(a2[k]); t20 = _mm512_fnmadd_ps(av, b0, t20); t21 = _mm512_fnmadd_ps(av, b1, t21); t22 = _mm512_fnmadd_ps(av, b2, t22);
        av = _mm512_set1_ps(a3[k]); t30 = _mm512_fnmadd_ps(av, b0, t30); t31 = _mm512_fnmadd_ps(av, b1, t31); t32 = _mm512_fnmadd_ps(av, b2, t32);
        av = _mm512_set1_ps(a4[k]); t40 = _mm512_fnmadd_ps(av, b0, t40); t41 = _mm512_fnmadd_ps(av, b1, t41); t42 = _mm512_fnmadd_ps(av, b2, t42);
        av = _mm512_set1_ps(a5[k]); t50 = _mm512_fnmadd_ps(av, b0, t50); t51 = _mm512_fnmadd_ps(av, b1, t51); t52 = _mm512_fnmadd_ps(av, b2, t52);
    }
    _mm512_storeu_ps(c0, t00); _mm512_storeu_ps(c0 + 16, t01); _mm512_storeu_ps(c0 + 32, t02);
    _mm512_storeu_ps(c1, t10); _mm512_storeu_ps(c1 + 16, t11); _mm512_storeu_ps(c1 + 32, t12);
    _mm512_storeu_ps(c2, t20); _mm512_storeu_ps(c2 + 16, t21); _mm512_storeu_ps(c2 + 32, t22);
    _mm512_storeu_ps(c3, t30); _mm512_storeu_ps(c3 + 16, t31); _mm512_storeu_ps(c3 + 32, t32);
    _mm512_storeu_ps(c4, t40); _mm512_storeu_ps(c4 + 16, t41); _mm512_storeu_ps(c4 + 32, t42);
    _mm512_storeu_ps(c5, t50); _mm512_storeu_ps(c5 + 16, t51); _mm512_storeu_ps(c5 + 32, t52);
}

__attribute__((target("avx512f,fma")))
static void td32_sgemm_sub_avx512(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    const _uint_t NC = 384U;
    for (_uint_t jj = j0; jj < j1; jj += NC)
    {
        _uint_t je = (jj + NC > j1) ? j1 : (jj + NC);
        _uint_t i = i0;
        for (; i + 5 < i1; i += 6)
        {
            _uint_t j = jj;
            for (; j + 47 < je; j += 48)
                td32_sgemm_6x48_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
            for (; j + 31 < je; j += 32)
            {
                float *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                float *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                __m512 t00 = _mm512_loadu_ps(c0), t01 = _mm512_loadu_ps(c0 + 16);
                __m512 t10 = _mm512_loadu_ps(c1), t11 = _mm512_loadu_ps(c1 + 16);
                __m512 t20 = _mm512_loadu_ps(c2), t21 = _mm512_loadu_ps(c2 + 16);
                __m512 t30 = _mm512_loadu_ps(c3), t31 = _mm512_loadu_ps(c3 + 16);
                __m512 t40 = _mm512_loadu_ps(c4), t41 = _mm512_loadu_ps(c4 + 16);
                __m512 t50 = _mm512_loadu_ps(c5), t51 = _mm512_loadu_ps(c5 + 16);
                const float *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                const float *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    const float *bk = B + (size_t)k * ldb + j;
                    __m512 b0 = _mm512_loadu_ps(bk), b1 = _mm512_loadu_ps(bk + 16);
                    __m512 av;
                    av = _mm512_set1_ps(a0[k]); t00 = _mm512_fnmadd_ps(av, b0, t00); t01 = _mm512_fnmadd_ps(av, b1, t01);
                    av = _mm512_set1_ps(a1[k]); t10 = _mm512_fnmadd_ps(av, b0, t10); t11 = _mm512_fnmadd_ps(av, b1, t11);
                    av = _mm512_set1_ps(a2[k]); t20 = _mm512_fnmadd_ps(av, b0, t20); t21 = _mm512_fnmadd_ps(av, b1, t21);
                    av = _mm512_set1_ps(a3[k]); t30 = _mm512_fnmadd_ps(av, b0, t30); t31 = _mm512_fnmadd_ps(av, b1, t31);
                    av = _mm512_set1_ps(a4[k]); t40 = _mm512_fnmadd_ps(av, b0, t40); t41 = _mm512_fnmadd_ps(av, b1, t41);
                    av = _mm512_set1_ps(a5[k]); t50 = _mm512_fnmadd_ps(av, b0, t50); t51 = _mm512_fnmadd_ps(av, b1, t51);
                }
                _mm512_storeu_ps(c0, t00); _mm512_storeu_ps(c0 + 16, t01);
                _mm512_storeu_ps(c1, t10); _mm512_storeu_ps(c1 + 16, t11);
                _mm512_storeu_ps(c2, t20); _mm512_storeu_ps(c2 + 16, t21);
                _mm512_storeu_ps(c3, t30); _mm512_storeu_ps(c3 + 16, t31);
                _mm512_storeu_ps(c4, t40); _mm512_storeu_ps(c4 + 16, t41);
                _mm512_storeu_ps(c5, t50); _mm512_storeu_ps(c5 + 16, t51);
            }
            for (; j + 15 < je; j += 16)
            {
                float *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                float *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                __m512 t0 = _mm512_loadu_ps(c0), t1 = _mm512_loadu_ps(c1), t2 = _mm512_loadu_ps(c2);
                __m512 t3 = _mm512_loadu_ps(c3), t4 = _mm512_loadu_ps(c4), t5 = _mm512_loadu_ps(c5);
                const float *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                const float *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 bv = _mm512_loadu_ps(B + (size_t)k * ldb + j);
                    t0 = _mm512_fnmadd_ps(_mm512_set1_ps(a0[k]), bv, t0);
                    t1 = _mm512_fnmadd_ps(_mm512_set1_ps(a1[k]), bv, t1);
                    t2 = _mm512_fnmadd_ps(_mm512_set1_ps(a2[k]), bv, t2);
                    t3 = _mm512_fnmadd_ps(_mm512_set1_ps(a3[k]), bv, t3);
                    t4 = _mm512_fnmadd_ps(_mm512_set1_ps(a4[k]), bv, t4);
                    t5 = _mm512_fnmadd_ps(_mm512_set1_ps(a5[k]), bv, t5);
                }
                _mm512_storeu_ps(c0, t0); _mm512_storeu_ps(c1, t1); _mm512_storeu_ps(c2, t2);
                _mm512_storeu_ps(c3, t3); _mm512_storeu_ps(c4, t4); _mm512_storeu_ps(c5, t5);
            }
            for (; j < je; ++j)
            {
                for (_uint_t r = 0; r < 6; ++r)
                {
                    float acc = C[(size_t)(i + r) * ldc + j];
                    const float *ar = A + (size_t)(i + r) * lda;
                    for (_uint_t k = 0; k < klen; ++k) acc -= ar[k] * B[(size_t)k * ldb + j];
                    C[(size_t)(i + r) * ldc + j] = acc;
                }
            }
        }
        for (; i < i1; ++i)
        {
            float *ci = C + (size_t)i * ldc;
            const float *ai = A + (size_t)i * lda;
            _uint_t j = jj;
            for (; j + 31 < je; j += 32)
            {
                __m512 t0 = _mm512_loadu_ps(ci + j), t1 = _mm512_loadu_ps(ci + j + 16);
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 av = _mm512_set1_ps(ai[k]);
                    const float *bk = B + (size_t)k * ldb + j;
                    t0 = _mm512_fnmadd_ps(av, _mm512_loadu_ps(bk), t0);
                    t1 = _mm512_fnmadd_ps(av, _mm512_loadu_ps(bk + 16), t1);
                }
                _mm512_storeu_ps(ci + j, t0); _mm512_storeu_ps(ci + j + 16, t1);
            }
            for (; j + 15 < je; j += 16)
            {
                __m512 t0 = _mm512_loadu_ps(ci + j);
                for (_uint_t k = 0; k < klen; ++k)
                    t0 = _mm512_fnmadd_ps(_mm512_set1_ps(ai[k]), _mm512_loadu_ps(B + (size_t)k * ldb + j), t0);
                _mm512_storeu_ps(ci + j, t0);
            }
            for (; j < je; ++j)
            {
                float acc = ci[j];
                for (_uint_t k = 0; k < klen; ++k) acc -= ai[k] * B[(size_t)k * ldb + j];
                ci[j] = acc;
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void td32_strsm_u_avx512(float *S, size_t ld, _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    for (_uint_t i = 1; i < kb; ++i)
    {
        float *sr = S + (size_t)(k0 + i) * ld;
        _uint_t j = c0;
        for (; j + 31 < c1; j += 32)
        {
            __m512 t0 = _mm512_loadu_ps(sr + j), t1 = _mm512_loadu_ps(sr + j + 16);
            for (_uint_t p = 0; p < i; ++p)
            {
                __m512 lv = _mm512_set1_ps(sr[k0 + p]);
                const float *sp = S + (size_t)(k0 + p) * ld + j;
                t0 = _mm512_fnmadd_ps(lv, _mm512_loadu_ps(sp), t0);
                t1 = _mm512_fnmadd_ps(lv, _mm512_loadu_ps(sp + 16), t1);
            }
            _mm512_storeu_ps(sr + j, t0);
            _mm512_storeu_ps(sr + j + 16, t1);
        }
        for (; j + 15 < c1; j += 16)
        {
            __m512 t0 = _mm512_loadu_ps(sr + j);
            for (_uint_t p = 0; p < i; ++p)
                t0 = _mm512_fnmadd_ps(_mm512_set1_ps(sr[k0 + p]), _mm512_loadu_ps(S + (size_t)(k0 + p) * ld + j), t0);
            _mm512_storeu_ps(sr + j, t0);
        }
        for (; j < c1; ++j)
        {
            float acc = sr[j];
            for (_uint_t p = 0; p < i; ++p) acc -= sr[k0 + p] * S[(size_t)(k0 + p) * ld + j];
            sr[j] = acc;
        }
    }
}

__attribute__((target("avx512f,fma")))
static int td32_factor_panel_piv_avx512(NicsLUContext *ctx, NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
    float *S = td->S32;
    _uint_t K = td->K, ld = td->ld32;
    _uint_t next_piv = k0;
    float next_max = 0.0f;

    for (_uint_t r = k0; r < K; ++r)
    {
        float v = fabsf(S[(size_t)r * ld + k0]);
        if (v > next_max) { next_max = v; next_piv = r; }
    }

    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = next_piv;
        float max_a = next_max;
        td->piv_loc[k] = piv_r;
        if (!isfinite(max_a) || max_a < 1e-25f)
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return NICS_ERR_ABNORMAL_VAL;
        }
        if (piv_r != k)
        {
            float *rk = S + (size_t)k * ld;
            float *rp = S + (size_t)piv_r * ld;
            for (_uint_t c = k0; c < k1; ++c)
            {
                float tmp = rk[c]; rk[c] = rp[c]; rp[c] = tmp;
            }
        }
        float piv = S[(size_t)k * ld + k];
        float inv = 1.0f / piv;
        if (!isfinite(inv))
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return NICS_ERR_ABNORMAL_VAL;
        }
        td->dinv32[k] = inv;

        _uint_t c0 = k + 1;
        if (c0 >= k1)
        {
            for (_uint_t r = k + 1; r < K; ++r)
                S[(size_t)r * ld + k] *= inv;
            continue;
        }

        _uint_t rem = k1 - c0;
        next_piv = k + 1;
        next_max = -1.0f;

        const float * __restrict sk = S + (size_t)k * ld + c0;
        __m512 p[4];
        __mmask16 mk[4];
        _uint_t nv = (rem + 15U) >> 4;
        if (nv > 4U) nv = 4U;
        for (_uint_t v = 0; v < nv; ++v)
        {
            _uint_t off = v << 4;
            _uint_t left = rem - off;
            mk[v] = (left >= 16U) ? (__mmask16)0xFFFFU : (__mmask16)((1U << left) - 1U);
            p[v] = _mm512_maskz_loadu_ps(mk[v], sk + off);
        }

        if (rem <= 64U)
        {
            for (_uint_t r = k + 1; r < K; ++r)
            {
                float * __restrict sr = S + (size_t)r * ld;
                float lval = sr[k] * inv;
                sr[k] = lval;
                float * __restrict sc = sr + c0;
                if (lval != 0.0f)
                {
                    __m512 lv = _mm512_set1_ps(lval);
                    for (_uint_t v = 0; v < nv; ++v)
                    {
                        _uint_t off = v << 4;
                        __m512 tv = _mm512_maskz_loadu_ps(mk[v], sc + off);
                        tv = _mm512_fnmadd_ps(lv, p[v], tv);
                        _mm512_mask_storeu_ps(sc + off, mk[v], tv);
                    }
                }
                float av = fabsf(sc[0]);
                if (av > next_max) { next_max = av; next_piv = r; }
            }
        }
        else
        {
            for (_uint_t r = k + 1; r < K; ++r)
            {
                float * __restrict sr = S + (size_t)r * ld;
                float lval = sr[k] * inv;
                sr[k] = lval;
                if (lval != 0.0f)
                {
                    const float * __restrict skf = S + (size_t)k * ld;
                    for (_uint_t c = c0; c < k1; ++c)
                        sr[c] -= lval * skf[c];
                }
                float av = fabsf(sr[c0]);
                if (av > next_max) { next_max = av; next_piv = r; }
            }
        }
    }
    return NICS_OK;
}

__attribute__((target("avx512f,fma")))
static void td32_slaswp_cols_avx512(float *S, size_t ld, const _uint_t *piv_loc, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    _uint_t len = c1 - c0;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = piv_loc[k];
        if (piv_r == k) continue;
        float * __restrict rk = S + (size_t)k * ld + c0;
        float * __restrict rp = S + (size_t)piv_r * ld + c0;
        _uint_t j = 0;
        for (; j + 15 < len; j += 16)
        {
            __m512 a = _mm512_loadu_ps(rk + j);
            __m512 b = _mm512_loadu_ps(rp + j);
            _mm512_storeu_ps(rk + j, b);
            _mm512_storeu_ps(rp + j, a);
        }
        for (; j < len; ++j)
        {
            float tmp = rk[j]; rk[j] = rp[j]; rp[j] = tmp;
        }
    }
}
#endif

static void td32_sgemm_sub(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    if (i0 >= i1 || j0 >= j1 || klen == 0) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td32_sgemm_sub_avx512(C, ldc, A, lda, B, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif
    for (_uint_t i = i0; i < i1; ++i)
    {
        float *ci = C + (size_t)i * ldc;
        const float *ai = A + (size_t)i * lda;
        for (_uint_t k = 0; k < klen; ++k)
        {
            float av = ai[k];
            if (av == 0.0f) continue;
            const float *bk = B + (size_t)k * ldb;
            _uint_t j = j0;
#ifdef NICS_TD_CAN_AVX2
            __m256 avv = _mm256_set1_ps(av);
            for (; j + 15 < j1; j += 16)
            {
                __m256 c0 = _mm256_loadu_ps(ci + j);
                __m256 c1 = _mm256_loadu_ps(ci + j + 8);
                c0 = _mm256_fnmadd_ps(avv, _mm256_loadu_ps(bk + j), c0);
                c1 = _mm256_fnmadd_ps(avv, _mm256_loadu_ps(bk + j + 8), c1);
                _mm256_storeu_ps(ci + j, c0);
                _mm256_storeu_ps(ci + j + 8, c1);
            }
#endif
            for (; j < j1; ++j) ci[j] -= av * bk[j];
        }
    }
}

static void td32_strsm_u(float *S, size_t ld, _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    if (c0 >= c1 || kb <= 1) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td32_strsm_u_avx512(S, ld, k0, kb, c0, c1);
        return;
    }
#endif
    for (_uint_t i = 1; i < kb; ++i)
    {
        float *sr = S + (size_t)(k0 + i) * ld;
        for (_uint_t p = 0; p < i; ++p)
        {
            float lv = sr[k0 + p];
            if (lv == 0.0f) continue;
            const float *sp = S + (size_t)(k0 + p) * ld;
            _uint_t j = c0;
#ifdef NICS_TD_CAN_AVX2
            __m256 lvv = _mm256_set1_ps(lv);
            for (; j + 7 < c1; j += 8)
            {
                __m256 t = _mm256_loadu_ps(sr + j);
                t = _mm256_fnmadd_ps(lvv, _mm256_loadu_ps(sp + j), t);
                _mm256_storeu_ps(sr + j, t);
            }
#endif
            for (; j < c1; ++j) sr[j] -= lv * sp[j];
        }
    }
}

static int td32_factor_panel_piv(NicsLUContext *ctx, NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f() && (k1 - k0) <= 64U)
        return td32_factor_panel_piv_avx512(ctx, td, k0, k1, sing_row);
#endif
    float *S = td->S32;
    _uint_t K = td->K, ld = td->ld32;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = k;
        float max_a = fabsf(S[(size_t)k * ld + k]);
        for (_uint_t r = k + 1; r < K; ++r)
        {
            float v = fabsf(S[(size_t)r * ld + k]);
            if (v > max_a) { max_a = v; piv_r = r; }
        }
        td->piv_loc[k] = piv_r;
        if (!isfinite(max_a) || max_a < 1e-25f)
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return NICS_ERR_ABNORMAL_VAL;
        }
        if (piv_r != k)
        {
            float *rk = S + (size_t)k * ld;
            float *rp = S + (size_t)piv_r * ld;
            for (_uint_t c = k0; c < k1; ++c)
            {
                float tmp = rk[c]; rk[c] = rp[c]; rp[c] = tmp;
            }
        }
        float piv = S[(size_t)k * ld + k];
        float inv = 1.0f / piv;
        if (!isfinite(inv))
        {
            *sing_row = ctx->row_perm[td->s0 + k];
            return NICS_ERR_ABNORMAL_VAL;
        }
        td->dinv32[k] = inv;
        for (_uint_t r = k + 1; r < K; ++r)
        {
            float *sr = S + (size_t)r * ld;
            float lval = sr[k] * inv;
            sr[k] = lval;
            if (lval != 0.0f)
            {
                const float *sk = S + (size_t)k * ld;
                for (_uint_t c = k + 1; c < k1; ++c)
                    sr[c] -= lval * sk[c];
            }
        }
    }
    return NICS_OK;
}

static void td32_slaswp_cols(NicsTailDense *td, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    float *S = td->S32;
    _uint_t ld = td->ld32;
    if (c0 >= c1) return;
#ifdef NICS_TD_CAN_AVX512
    if (td_use_avx512f())
    {
        td32_slaswp_cols_avx512(S, ld, td->piv_loc, k0, k1, c0, c1);
        return;
    }
#endif
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = td->piv_loc[k];
        if (piv_r == k) continue;
        float *rk = S + (size_t)k * ld + c0;
        float *rp = S + (size_t)piv_r * ld + c0;
        _uint_t len = c1 - c0;
        for (_uint_t j = 0; j < len; ++j)
        {
            float tmp = rk[j]; rk[j] = rp[j]; rp[j] = tmp;
        }
    }
}

/* Assemble Schur row r in full FP64 using ws->w_real[s0..n) as zero-alloc row accumulator,
 * validate finiteness and FP32 range, then narrow to S32[r, 0..K). */
static int td32_assemble_row(NicsLUContext *ctx, NicsTailDense *td, NicsThreadWork *ws, const _double_t *ax, _uint_t r)
{
    _uint_t s0 = td->s0, K = td->K, ld32 = td->ld32;
    _uint_t k = s0 + r;
    double * __restrict w = ws->w_real;
    double * __restrict drow = w + s0;
    float * __restrict S32row = td->S32 + (size_t)r * ld32;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _int_t  * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sns;
    const _uint_t * __restrict u_s0_pos = td->u_s0_pos;
    const _uint_t * __restrict sn_s0_pos = td->sn_s0_pos;
    const _double_t * __restrict rscale = ctx->row_scale;
    const _double_t * __restrict cscale = ctx->col_scale;
    const int has_scale = ctx->has_static_scale;
    double rs = (has_scale && rscale) ? rscale[ctx->row_perm[k]] : 1.0;

    memset(drow, 0, (size_t)K * sizeof(double));

    for (_uint_t p = b_ap[k]; p < b_ap[k + 1]; ++p)
    {
        _uint_t orig_c = b_ai[p];
        _uint_t sc = b_step ? b_step[p] : col_to_step[orig_c];
        double val = ax[b_map[p]];
        if (has_scale)
        {
            double cs = cscale ? cscale[orig_c] : 1.0;
            val = rs * val * cs;
        }
        if (sc < s0) w[sc] = val;
        else drow[sc - s0] = val;
    }

    _uint_t p = l_ap[k], le = l_ap[k + 1];
    while (p < le)
    {
        _uint_t j = l_ai[p];
        if (j >= s0) break;
        _int_t sid = row_to_sn ? row_to_sn[j] : -1;
        if (sid >= 0 && sns && (_uint_t)sid < td->sn_s0_cnt)
        {
            const NicsSupernode *sn = &sns[sid];
            _uint_t sn0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t tri_stride = sn->tri_stride, stride = sn->stride;
            const double * __restrict tri = sn->tri;
            const double * __restrict up = sn->u_panel;
            const _uint_t * __restrict cols = sn->cols;
            double * __restrict ws0 = w + sn0;
            _uint_t * __restrict rows_b = ws->sn_rows_buf;
            double  * __restrict lvals_b = ws->sn_lval_buf;
            _uint_t nb = 0;
            while (p < le && l_ai[p] < s0 && row_to_sn[l_ai[p]] == sid)
            {
                _uint_t jj = l_ai[p];
                _uint_t rj = jj - sn0;
                double wjj = ws0[rj];
                ws0[rj] = 0.0;
                double lkj = wjj * dinv[jj];
                l_ax[p] = lkj;
                if (lkj != 0.0)
                {
                    const double * __restrict tr = tri + (size_t)rj * tri_stride;
                    for (_uint_t c = rj + 1; c < bs; ++c) ws0[c] -= lkj * tr[c];
                    rows_b[nb] = rj;
                    lvals_b[nb] = lkj;
                    nb++;
                }
                p++;
            }
            if (nb > 0 && m > 0)
            {
                _uint_t qt = sn_s0_pos[sid];
                for (_uint_t b = 0; b < nb; ++b)
                {
                    double lv = lvals_b[b];
                    const double * __restrict ub = up + (size_t)rows_b[b] * stride;
                    for (_uint_t q = 0; q < qt; ++q)
                        w[cols[q]] -= lv * ub[q];
                }
                _uint_t b = 0;
                for (; b + 3 < nb; b += 4)
                {
                    double l0 = lvals_b[b], l1 = lvals_b[b + 1], l2 = lvals_b[b + 2], l3 = lvals_b[b + 3];
                    const double * __restrict u0 = up + (size_t)rows_b[b]     * stride;
                    const double * __restrict u1 = up + (size_t)rows_b[b + 1] * stride;
                    const double * __restrict u2 = up + (size_t)rows_b[b + 2] * stride;
                    const double * __restrict u3 = up + (size_t)rows_b[b + 3] * stride;
                    for (_uint_t q = qt; q < m; ++q)
                        drow[cols[q] - s0] -= (l0 * u0[q] + l1 * u1[q]) + (l2 * u2[q] + l3 * u3[q]);
                }
                for (; b < nb; ++b)
                {
                    double lv = lvals_b[b];
                    const double * __restrict ub = up + (size_t)rows_b[b] * stride;
                    for (_uint_t q = qt; q < m; ++q)
                        drow[cols[q] - s0] -= lv * ub[q];
                }
            }
        }
        else
        {
            double wj = w[j];
            w[j] = 0.0;
            double lkj = wj * dinv[j];
            l_ax[p] = lkj;
            if (lkj != 0.0)
            {
                _uint_t ujs = u_ap[j] + 1, ujt = u_s0_pos[j], uje = u_ap[j + 1];
                for (_uint_t q = ujs; q < ujt; ++q)
                    w[u_ai[q]] -= lkj * u_ax[q];
                for (_uint_t q = ujt; q < uje; ++q)
                    drow[u_ai[q] - s0] -= lkj * u_ax[q];
            }
            p++;
        }
    }

    for (_uint_t c = 0; c < K; ++c)
    {
        double v = drow[c];
        if (!isfinite(v) || fabs(v) > 1e30)
            return NICS_ERR_ABNORMAL_VAL;
        S32row[c] = (float)v;
    }
    return NICS_OK;
}

/* ============================================================================
 * Build / Free / Factor / Worker / Solve / Sync
 * ============================================================================ */

void nics_td_free(NicsLUContext *ctx)
{
    NicsTailDense *td = (NicsTailDense *)ctx->tail_dense;
    if (!td) { ctx->tail_dense_valid = 0; ctx->tail_dense_dirty = 0; return; }
    free(td->S);
    free(td->dinv);
    free(td->solve_tmp);
    free(td->piv_loc);
    free(td->pref_lv_ptr);
    free(td->pref_lv_rows);
    free(td->u_s0_pos);
    free(td->sn_s0_pos);
    free(td->S32);
    free(td->dinv32);
    free(td->solve_tmp32);
    free(td->ir_r);
    free(td->ir_dx);
    free(td->ir_b);
    free(td);
    ctx->tail_dense = NULL;
    ctx->tail_dense_valid = 0;
    ctx->tail_dense_dirty = 0;
}

static int td32_ensure_bufs(NicsTailDense *td)
{
    if (td->S32 && td->dinv32 && td->solve_tmp32) return NICS_OK;
    _uint_t K = td->K, ld32 = (K + 15U) & ~15U;
    void *pS = NULL, *pt = NULL;
    if (!td->S32)
    {
        if (posix_memalign(&pS, 64, (size_t)K * (size_t)ld32 * sizeof(float)) != 0)
            return NICS_ERR_OOM;
        td->S32 = (float *)pS;
    }
    if (!td->solve_tmp32)
    {
        if (posix_memalign(&pt, 64, (size_t)ld32 * sizeof(float)) != 0)
            return NICS_ERR_OOM;
        td->solve_tmp32 = (float *)pt;
    }
    if (!td->dinv32)
    {
        td->dinv32 = (float *)malloc((size_t)K * sizeof(float));
        if (!td->dinv32) return NICS_ERR_OOM;
    }
    td->ld32 = ld32;
    return NICS_OK;
}

int nics_td_build(NicsLUContext *ctx)
{
    _uint_t n = ctx->n;
    nics_td_free(ctx);
    if (!ctx || ctx->is_complex || ctx->btf_active || ctx->mf_valid || !ctx->has_sym_lu || !ctx->use_flat_lu)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0 || n < 2000)
        return NICS_OK;
    if (!ctx->sns && ctx->sn_count == 0)
        nics_build_supernodes(ctx);

    /* Measure total row-update flops proxy across matrix */
    double tot_fl = 0.0;
    for (_uint_t k = 0; k < n; ++k)
    {
        for (_uint_t p = ctx->lu_l_ap[k]; p < ctx->lu_l_ap[k + 1]; ++p)
        {
            _uint_t j = ctx->lu_l_ai[p];
            tot_fl += 2.0 * (double)(ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j] - 1);
        }
    }
    if (tot_fl < 3e7) return NICS_OK;

    /* Select largest trailing dense K x K block with L_dens >= 0.45 && U_dens >= 0.45 */
    static const _uint_t cand_K[] = { 2560, 2048, 1536, 1024, 768, 512, 384, 256 };
    _uint_t best_K = 0;
    for (int ci = 0; ci < 8; ++ci)
    {
        _uint_t K = cand_K[ci];
        if (K > n / 2U || K < 256U) continue;
        _uint_t s0 = n - K;
        size_t lnnz = 0, unnz = 0;
        double tail_fl = 0.0;
        for (_uint_t r = s0; r < n; ++r)
        {
            for (_uint_t p = ctx->lu_l_ap[r]; p < ctx->lu_l_ap[r + 1]; ++p)
            {
                _uint_t j = ctx->lu_l_ai[p];
                if (j >= s0) lnnz++;
                tail_fl += 2.0 * (double)(ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j] - 1);
            }
            unnz += (ctx->lu_u_ap[r + 1] - ctx->lu_u_ap[r] - 1);
        }
        double tri = 0.5 * (double)K * (double)(K - 1);
        double ld_r = (double)lnnz / tri, ud_r = (double)unnz / tri;
        if (ld_r >= 0.45 && ud_r >= 0.45 && (tail_fl / tot_fl) >= 0.40)
        {
            best_K = K;
            break;
        }
    }
    if (best_K == 0) return NICS_OK;

    _uint_t s0 = n - best_K;
    /* Align s0 down so NO supernode straddles s0 */
    if (ctx->row_to_sn && ctx->sns && ctx->row_to_sn[s0] >= 0)
    {
        _uint_t sid = (_uint_t)ctx->row_to_sn[s0];
        s0 = ctx->sns[sid].start;
        best_K = n - s0;
        if (best_K > 3072U || best_K < 256U) return NICS_OK;
    }

    _uint_t ld = (best_K + 15U) & ~15U;
    NicsTailDense *td = (NicsTailDense *)calloc(1, sizeof(NicsTailDense));
    if (!td) return NICS_ERR_OOM;
    td->n = n; td->s0 = s0; td->K = best_K; td->ld = ld;

    void *pS = NULL, *pt = NULL;
    if (posix_memalign(&pS, 64, (size_t)best_K * (size_t)ld * sizeof(double)) != 0 ||
        posix_memalign(&pt, 64, (size_t)ld * sizeof(double)) != 0)
    {
        free(pS); free(pt); free(td); return NICS_ERR_OOM;
    }
    td->S = (double *)pS;
    td->solve_tmp = (double *)pt;
    td->dinv = (double *)malloc((size_t)best_K * sizeof(double));
    td->piv_loc = (_uint_t *)malloc((size_t)best_K * sizeof(_uint_t));
    td->u_s0_pos = (_uint_t *)malloc((size_t)s0 * sizeof(_uint_t));
    td->pref_lv_ptr = (_uint_t *)malloc(((size_t)ctx->num_levels + 1) * sizeof(_uint_t));
    td->pref_lv_rows = (_uint_t *)malloc((size_t)s0 * sizeof(_uint_t));
    if (!td->dinv || !td->piv_loc || !td->u_s0_pos || !td->pref_lv_ptr || !td->pref_lv_rows)
    {
        ctx->tail_dense = td; nics_td_free(ctx); return NICS_ERR_OOM;
    }

    /* Count prefix supernodes strictly < s0 */
    _uint_t sn_pref = 0;
    while (sn_pref < ctx->sn_count && ctx->sns[sn_pref].start + ctx->sns[sn_pref].size <= s0)
        sn_pref++;
    td->sn_s0_cnt = sn_pref;
    td->sn_s0_pos = (_uint_t *)malloc((sn_pref ? (size_t)sn_pref : 1) * sizeof(_uint_t));
    if (!td->sn_s0_pos) { ctx->tail_dense = td; nics_td_free(ctx); return NICS_ERR_OOM; }

    for (_uint_t sid = 0; sid < sn_pref; ++sid)
    {
        const NicsSupernode *sn = &ctx->sns[sid];
        _uint_t lo = 0, hi = sn->col_cnt;
        while (lo < hi)
        {
            _uint_t mid = lo + ((hi - lo) >> 1);
            if (sn->cols[mid] < s0) lo = mid + 1;
            else hi = mid;
        }
        td->sn_s0_pos[sid] = lo;
    }

    for (_uint_t j = 0; j < s0; ++j)
    {
        _uint_t lo = ctx->lu_u_ap[j] + 1, hi = ctx->lu_u_ap[j + 1];
        while (lo < hi)
        {
            _uint_t mid = lo + ((hi - lo) >> 1);
            if (ctx->lu_u_ai[mid] < s0) lo = mid + 1;
            else hi = mid;
        }
        td->u_s0_pos[j] = lo;
    }

    /* Restrict level_rows to prefix k < s0 */
    _uint_t plv = 0, wpos = 0;
    td->pref_lv_ptr[0] = 0;
    for (_uint_t lv = 0; lv < ctx->num_levels; ++lv)
    {
        _uint_t start = wpos;
        for (_uint_t q = ctx->level_ptr[lv]; q < ctx->level_ptr[lv + 1]; ++q)
        {
            _uint_t k = ctx->level_rows[q];
            if (k < s0) td->pref_lv_rows[wpos++] = k;
        }
        if (wpos > start)
            td->pref_lv_ptr[++plv] = wpos;
    }
    td->pref_n_lv = plv;

    ctx->tail_dense = td;
    ctx->tail_dense_valid = 1;
    ctx->tail_dense_dirty = 0;
    return NICS_OK;
}

static void td_run_phase1_row_range(NicsLUContext *ctx, NicsTailDense *td, NicsThreadWork *ws, int nth, int *ep)
{
    int tid = ws->tid;
    _uint_t s0 = td->s0;
    _uint_t dgen = ctx->par_done_gen;
    _uint_t pipe_start = s0;
    _uint_t cluster_thresh = (_uint_t)(nth * 16);

    if (tid == 0) ctx->par_need_wait = 0;
    for (_uint_t lv = 0; lv < td->pref_n_lv; ++lv)
    {
        _uint_t ls = td->pref_lv_ptr[lv], le = td->pref_lv_ptr[lv + 1], lsz = le - ls;
        if (lsz < cluster_thresh) { pipe_start = ls; break; }
        _uint_t chunk = lsz / (_uint_t)(nth * 3);
        if (chunk < 1) chunk = 1;
        if (chunk > 64) chunk = 64;

        if (tid == 0) __atomic_store_n(&td->tile_next, ls, __ATOMIC_RELAXED);
        td_barrier(td, nth);

        for (;;)
        {
            _uint_t p0 = __atomic_fetch_add(&td->tile_next, chunk, __ATOMIC_RELAXED);
            if (p0 >= le) break;
            _uint_t p1 = (p0 + chunk > le) ? le : (p0 + chunk);
            for (_uint_t q = p0; q < p1; ++q)
            {
                _uint_t k = td->pref_lv_rows[q];
                int rc = nics_refactorize_real_row(ctx, ws, td->ax, k);
                if (rc != NICS_OK)
                {
                    int exp = NICS_OK;
                    if (__atomic_compare_exchange_n(&td->par_err_slot[*ep], &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                        td->par_sing = ws->singular_row;
                    break;
                }
                __atomic_store_n(&ctx->par_row_done[k], dgen, __ATOMIC_RELAXED);
            }
        }
        td_barrier(td, nth);
        if (__atomic_load_n(&td->par_err_slot[*ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        *ep ^= 1;
    }

    if (pipe_start < s0)
    {
        if (tid == 0)
        {
            ctx->par_need_wait = 1;
            __atomic_store_n(&td->tile_next, pipe_start, __ATOMIC_RELAXED);
        }
        td_barrier(td, nth);

        for (;;)
        {
            _uint_t pos = __atomic_fetch_add(&td->tile_next, 1, __ATOMIC_RELAXED);
            if (pos >= s0) break;
            if (__atomic_load_n(&td->par_err_slot[*ep], __ATOMIC_RELAXED) != NICS_OK) break;
            _uint_t k = td->pref_lv_rows[pos];
            int rc = nics_refactorize_real_row(ctx, ws, td->ax, k);
            if (rc != NICS_OK)
            {
                int exp = NICS_OK;
                if (__atomic_compare_exchange_n(&td->par_err_slot[*ep], &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                    td->par_sing = ws->singular_row;
                break;
            }
            __atomic_store_n(&ctx->par_row_done[k], dgen, __ATOMIC_RELEASE);
        }
        td_barrier(td, nth);
        if (__atomic_load_n(&td->par_err_slot[*ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        *ep ^= 1;
    }
    if (tid == 0) ctx->par_need_wait = 0;
}

static int td32_verify_probe(NicsLUContext *ctx, NicsTailDense *td, const _double_t *ax);

void nics_td_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws)
{
    NicsTailDense *td = (NicsTailDense *)ctx->tail_dense;
    int tid = ws->tid, nth = (int)td->n_act;
    _uint_t n = td->n, K = td->K, ld = td->ld, ld32 = td->ld32;
    double *S = td->S;
    float *S32 = td->S32;
    int use_fp32 = td->use_fp32;
    int ep = 1;

    if (nics_ws_ensure(ws, n, 0) != NICS_OK)
    {
        int exp = NICS_OK;
        __atomic_compare_exchange_n(&td->par_err_slot[0], &exp, NICS_ERR_OOM, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    td_barrier(td, nth);
    if (__atomic_load_n(&td->par_err_slot[0], __ATOMIC_ACQUIRE) != NICS_OK) return;

    if (ws->w_dirty) memset(ws->w_real, 0, (size_t)n * sizeof(_double_t));
    ws->w_dirty = 1;
    ws->flops = 0.0;
    ws->status = NICS_OK;

    /* Phase 1: Sparse prefix [0..s0) */
    td_run_phase1_row_range(ctx, td, ws, nth, &ep);
    if (__atomic_load_n(&td->par_err_slot[0], __ATOMIC_ACQUIRE) != NICS_OK ||
        __atomic_load_n(&td->par_err_slot[1], __ATOMIC_ACQUIRE) != NICS_OK) return;

    /* Phase 2: Parallel L1d-resident Schur complement assembly S[r, 0..K) */
    if (tid == 0) __atomic_store_n(&td->tile_next, 0, __ATOMIC_RELAXED);
    td_barrier(td, nth);

    if (use_fp32)
    {
        for (;;)
        {
            _uint_t r0 = __atomic_fetch_add(&td->tile_next, 8U, __ATOMIC_RELAXED);
            if (r0 >= K) break;
            if (__atomic_load_n(&td->par_err_slot[ep], __ATOMIC_RELAXED) != NICS_OK) break;
            _uint_t r1 = (r0 + 8U > K) ? K : (r0 + 8U);
            for (_uint_t r = r0; r < r1; ++r)
            {
                int rc = td32_assemble_row(ctx, td, ws, td->ax, r);
                if (rc != NICS_OK)
                {
                    int exp = NICS_OK;
                    __atomic_compare_exchange_n(&td->par_err_slot[ep], &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
                    break;
                }
            }
        }
        ws->w_dirty = 1;
        td_barrier(td, nth);
        if (__atomic_load_n(&td->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;
    }
    else
    {
        for (;;)
        {
            _uint_t r0 = __atomic_fetch_add(&td->tile_next, 8U, __ATOMIC_RELAXED);
            if (r0 >= K) break;
            _uint_t r1 = (r0 + 8U > K) ? K : (r0 + 8U);
            for (_uint_t r = r0; r < r1; ++r)
                td_assemble_row(ctx, td, ws, td->ax, r);
        }
        ws->w_dirty = 0;
        td_barrier(td, nth);
    }

    /* Phase 3: Blocked partial-pivoted GETRF on K x K dense matrix S / S32 */
    const _uint_t PB = (K >= 1024U) ? 64U : 32U;
    for (_uint_t k0 = 0; k0 < K; k0 += PB)
    {
        _uint_t k1 = (k0 + PB > K) ? K : (k0 + PB);
        _uint_t kb = k1 - k0;

        if (tid == 0)
        {
            _uint_t sr = 0;
            int rc = use_fp32
                     ? td32_factor_panel_piv(ctx, td, k0, k1, &sr)
                     : td_factor_panel_piv(ctx, td, k0, k1, &sr);
            if (rc != NICS_OK)
            {
                td->par_sing = sr;
                __atomic_store_n(&td->par_err_slot[ep], rc, __ATOMIC_RELEASE);
            }
            td->cur_k0 = k0; td->cur_k1 = k1;
            __atomic_store_n(&td->tile_next, k1, __ATOMIC_RELAXED);
        }
        td_barrier(td, nth);
        if (__atomic_load_n(&td->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;

        if (k1 >= K) break;

        /* Fused parallel right-LASWP + TRSM across trailing column tiles [k1..K) */
        for (;;)
        {
            _uint_t c0 = __atomic_fetch_add(&td->tile_next, 64U, __ATOMIC_RELAXED);
            if (c0 >= K) break;
            _uint_t c1 = (c0 + 64U > K) ? K : (c0 + 64U);
            if (use_fp32)
            {
                td32_slaswp_cols(td, k0, k1, c0, c1);
                td32_strsm_u(S32, ld32, k0, kb, c0, c1);
            }
            else
            {
                td_dlaswp_cols(td, k0, k1, c0, c1);
                td_dtrsm_u(S, ld, k0, kb, c0, c1);
            }
        }
        /* Barrier + last thread resets tile_next = k1 for GEMM (hybrid spin-then-futex) */
        {
            int gen = __atomic_load_n(&td->bar_gen, __ATOMIC_RELAXED);
            int arr = __atomic_add_fetch(&td->bar_cnt, 1, __ATOMIC_ACQ_REL);
            if (arr == nth)
            {
                __atomic_store_n(&td->tile_next, k1, __ATOMIC_RELAXED);
                __atomic_store_n(&td->bar_cnt, 0, __ATOMIC_RELAXED);
                __atomic_add_fetch(&td->bar_gen, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
                if (__atomic_load_n(&td->bar_waiters, __ATOMIC_SEQ_CST) > 0)
                    nics_futex_wake_all(&td->bar_gen);
#endif
            }
            else
            {
                int spins = 0;
                while (__atomic_load_n(&td->bar_gen, __ATOMIC_ACQUIRE) == gen)
                {
                    if (++spins < 512)
                    {
#if defined(__x86_64__) || defined(_M_X64)
                        __asm__ __volatile__("pause");
#endif
                    }
                    else
                    {
#if defined(__linux__)
                        __atomic_fetch_add(&td->bar_waiters, 1, __ATOMIC_SEQ_CST);
                        if (__atomic_load_n(&td->bar_gen, __ATOMIC_SEQ_CST) == gen)
                            nics_futex_wait_eq(&td->bar_gen, gen);
                        __atomic_fetch_sub(&td->bar_waiters, 1, __ATOMIC_RELAXED);
#else
                        sched_yield(); spins = 0;
#endif
                    }
                }
            }
        }

        /* Parallel AVX-512F ZMM GEMM on trailing rows [k1..K) */
        for (;;)
        {
            _uint_t r0 = __atomic_fetch_add(&td->tile_next, 24U, __ATOMIC_RELAXED);
            if (r0 >= K) break;
            _uint_t r1 = (r0 + 24U > K) ? K : (r0 + 24U);
            if (use_fp32)
            {
                td32_sgemm_sub(S32 + (size_t)k1 * ld32 + k1, ld32,
                               S32 + (size_t)k1 * ld32 + k0, ld32,
                               S32 + (size_t)k0 * ld32 + k1, ld32,
                               r0 - k1, r1 - k1, 0, K - k1, kb);
            }
            else
            {
                td_dgemm_sub(S + (size_t)k1 * ld + k1, ld,
                             S + (size_t)k1 * ld + k0, ld,
                             S + (size_t)k0 * ld + k1, ld,
                             r0 - k1, r1 - k1, 0, K - k1, kb);
            }
        }
        td_barrier(td, nth);
    }

    /* Single parallel deferred left-LASWP pass over panel column blocks [c0..c1) */
    if (K > PB)
    {
        if (tid == 0) __atomic_store_n(&td->tile_next, 0, __ATOMIC_RELAXED);
        td_barrier(td, nth);
        for (;;)
        {
            _uint_t c0 = __atomic_fetch_add(&td->tile_next, PB, __ATOMIC_RELAXED);
            _uint_t c1 = c0 + PB;
            if (c1 >= K) break;
            if (use_fp32) td32_slaswp_cols(td, c1, K, c0, c1);
            else td_dlaswp_cols(td, c1, K, c0, c1);
        }
        td_barrier(td, nth);
    }
}

int nics_td_factor(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsTailDense *td = (NicsTailDense *)ctx->tail_dense;
    int tried_fp32 = 0;
    if (!td) return NICS_ERR_NOT_ANALYZED;

retry_fp64:
    ctx->par_perturb_eps = 0.0;
    ctx->par_do_dyn_scale = 0;
    ctx->par_check_piv_stab = 1;
    ctx->par_error = NICS_OK;
    ctx->par_mode = 0;

    if (!td->fp32_disabled && td->K >= 1024U && ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        if (td32_ensure_bufs(td) == NICS_OK)
        {
            td->use_fp32 = 1;
            tried_fp32 = 1;
        }
        else
        {
            td->use_fp32 = 0;
            td->fp32_disabled = 1;
        }
    }
    else
    {
        td->use_fp32 = 0;
    }

    if (threads <= 1 || !ctx->threads_created || ctx->pool_size <= 1)
    {
        /* Serial path */
        _uint_t s0 = td->s0, K = td->K, ld = td->ld, ld32 = td->ld32, sr = 0;
        double *S = td->S;
        float *S32 = td->S32;
        int use_fp32 = td->use_fp32;
        int rc;
        ctx->active_threads = 1;
        ctx->par_need_wait = 0;
        if (nics_ws_ensure(&ctx->serial_ws, ctx->n, 0) != NICS_OK) return NICS_ERR_OOM;
        if (ctx->serial_ws.w_dirty) memset(ctx->serial_ws.w_real, 0, (size_t)ctx->n * sizeof(_double_t));
        ctx->serial_ws.w_dirty = 1;
        for (_uint_t k = 0; k < s0; ++k)
        {
            rc = nics_refactorize_real_row(ctx, &ctx->serial_ws, ax, k);
            if (rc != NICS_OK) { ctx->stat[18] = (double)ctx->serial_ws.singular_row; return rc; }
        }
        if (use_fp32)
        {
            for (_uint_t r = 0; r < K; ++r)
            {
                rc = td32_assemble_row(ctx, td, &ctx->serial_ws, ax, r);
                if (rc != NICS_OK)
                {
                    td->fp32_disabled = 1; td->use_fp32 = 0; tried_fp32 = 0;
                    free(td->S32); td->S32 = NULL;
                    free(td->dinv32); td->dinv32 = NULL;
                    free(td->solve_tmp32); td->solve_tmp32 = NULL;
                    goto retry_fp64;
                }
            }
            ctx->serial_ws.w_dirty = 1;
        }
        else
        {
            for (_uint_t r = 0; r < K; ++r)
                td_assemble_row(ctx, td, &ctx->serial_ws, ax, r);
            ctx->serial_ws.w_dirty = 0;
        }
        const _uint_t PB = (K >= 1024U) ? 64U : 32U;
        for (_uint_t k0 = 0; k0 < K; k0 += PB)
        {
            _uint_t k1 = (k0 + PB > K) ? K : (k0 + PB);
            _uint_t kb = k1 - k0;
            rc = use_fp32
                 ? td32_factor_panel_piv(ctx, td, k0, k1, &sr)
                 : td_factor_panel_piv(ctx, td, k0, k1, &sr);
            if (rc != NICS_OK)
            {
                if (tried_fp32)
                {
                    td->fp32_disabled = 1; td->use_fp32 = 0; tried_fp32 = 0;
                    free(td->S32); td->S32 = NULL;
                    free(td->dinv32); td->dinv32 = NULL;
                    free(td->solve_tmp32); td->solve_tmp32 = NULL;
                    goto retry_fp64;
                }
                ctx->stat[18] = (double)sr;
                return rc;
            }
            if (use_fp32)
            {
                td32_slaswp_cols(td, k0, k1, 0, k0);
                if (k1 < K)
                {
                    td32_slaswp_cols(td, k0, k1, k1, K);
                    td32_strsm_u(S32, ld32, k0, kb, k1, K);
                    td32_sgemm_sub(S32 + (size_t)k1 * ld32 + k1, ld32,
                                   S32 + (size_t)k1 * ld32 + k0, ld32,
                                   S32 + (size_t)k0 * ld32 + k1, ld32,
                                   0, K - k1, 0, K - k1, kb);
                }
            }
            else
            {
                td_dlaswp_cols(td, k0, k1, 0, k0);
                if (k1 < K)
                {
                    td_dlaswp_cols(td, k0, k1, k1, K);
                    td_dtrsm_u(S, ld, k0, kb, k1, K);
                    td_dgemm_sub(S + (size_t)k1 * ld + k1, ld,
                                 S + (size_t)k1 * ld + k0, ld,
                                 S + (size_t)k0 * ld + k1, ld,
                                 0, K - k1, 0, K - k1, kb);
                }
            }
        }
    }
    else
    {
        if (!ctx->has_sym_deps) nics_build_refactor_deps(ctx);
        int use_t = (threads < ctx->pool_size) ? threads : ctx->pool_size;
        if (use_t > 256) use_t = 256;
        ctx->active_threads = use_t;
        ctx->par_done_gen++;
        if (ctx->par_done_gen == 0)
        {
            memset(ctx->par_row_done, 0, (size_t)ctx->n * sizeof(_uint_t));
            ctx->par_done_gen = 1;
        }
        td->ax = ax;
        td->n_act = (_uint_t)use_t;
        td->bar_cnt = 0;
        td->bar_gen = 0;
        td->bar_waiters = 0;
        td->tile_next = 0;
        td->par_err = NICS_OK;
        td->par_err_slot[0] = NICS_OK;
        td->par_err_slot[1] = NICS_OK;
        td->par_sing = 0;
        td->check_stab = 1;

        int rc = nics_parallel_dispatch(ctx, NICS_JOB_TAIL_DENSE);
        if (rc != NICS_OK) return rc;
        if (td->par_err == NICS_OK)
        {
            if (td->par_err_slot[0] != NICS_OK) td->par_err = td->par_err_slot[0];
            else if (td->par_err_slot[1] != NICS_OK) td->par_err = td->par_err_slot[1];
        }
        if (td->par_err != NICS_OK)
        {
            if (tried_fp32 && td->par_err == NICS_ERR_ABNORMAL_VAL)
            {
                td->fp32_disabled = 1; td->use_fp32 = 0; tried_fp32 = 0;
                free(td->S32); td->S32 = NULL;
                free(td->dinv32); td->dinv32 = NULL;
                free(td->solve_tmp32); td->solve_tmp32 = NULL;
                goto retry_fp64;
            }
            ctx->stat[18] = (double)td->par_sing;
            return td->par_err;
        }
    }

    ctx->par_check_piv_stab = 0;
    ctx->det_valid = 0;
    ctx->tail_dense_dirty = 1;
    ctx->sn_dirty = (ctx->sn_count > 0) ? 1 : 0;

    if (td->use_fp32 && !td->fp32_verified)
    {
        if (td32_verify_probe(ctx, td, ax) == NICS_OK)
        {
            td->fp32_verified = 1;
        }
        else
        {
            td->fp32_disabled = 1; td->use_fp32 = 0; tried_fp32 = 0;
            free(td->S32); td->S32 = NULL;
            free(td->dinv32); td->dinv32 = NULL;
            free(td->solve_tmp32); td->solve_tmp32 = NULL;
            goto retry_fp64;
        }
    }

    ctx->stat[14] += 1.0;
    ctx->stat[17] = 4.0; /* Phase-2 Dense Schur Complement LU */
    return NICS_OK;
}

#ifdef NICS_TD_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline double td_dot_avx512(const double * __restrict a, const double * __restrict b, _uint_t len)
{
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
    _uint_t c = 0;
    for (; c + 15 < len; c += 16)
    {
        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c),     _mm512_loadu_pd(b + c),     a0);
        a1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c + 8), _mm512_loadu_pd(b + c + 8), a1);
    }
    for (; c + 7 < len; c += 8)
        a0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c), _mm512_loadu_pd(b + c), a0);
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}
#endif

static inline double td_dot_pd(const double * __restrict a, const double * __restrict b, _uint_t len)
{
    _uint_t c = 0;
    double sum = 0.0;
#ifdef NICS_TD_CAN_AVX512
    if (len >= 128U && td_use_avx512f())
        return td_dot_avx512(a, b, len);
#endif
#ifdef NICS_TD_CAN_AVX2
    if (len >= 8U)
    {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        for (; c + 7 < len; c += 8)
        {
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c),     _mm256_loadu_pd(b + c),     a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c + 4), _mm256_loadu_pd(b + c + 4), a1);
        }
        double t[4]; _mm256_storeu_pd(t, _mm256_add_pd(a0, a1));
        sum = (t[0] + t[1]) + (t[2] + t[3]);
    }
#endif
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

static inline void td_dot4(
    const double * __restrict p0, const double * __restrict p1,
    const double * __restrict p2, const double * __restrict p3,
    const double * __restrict y, _uint_t len,
    double *d0, double *d1, double *d2, double *d3)
{
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    _uint_t c = 0;
#ifdef NICS_TD_CAN_AVX2
    if (len >= 4U)
    {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        for (; c + 3U < len; c += 4U)
        {
            __m256d yv = _mm256_loadu_pd(y + c);
            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(p0 + c), yv, a0);
            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(p1 + c), yv, a1);
            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(p2 + c), yv, a2);
            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(p3 + c), yv, a3);
        }
        double t[4];
        _mm256_storeu_pd(t, a0); s0 = (t[0] + t[1]) + (t[2] + t[3]);
        _mm256_storeu_pd(t, a1); s1 = (t[0] + t[1]) + (t[2] + t[3]);
        _mm256_storeu_pd(t, a2); s2 = (t[0] + t[1]) + (t[2] + t[3]);
        _mm256_storeu_pd(t, a3); s3 = (t[0] + t[1]) + (t[2] + t[3]);
    }
#endif
    for (; c < len; ++c)
    {
        double yv = y[c];
        s0 += p0[c] * yv; s1 += p1[c] * yv;
        s2 += p2[c] * yv; s3 += p3[c] * yv;
    }
    *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
}

#ifdef NICS_TD_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline float td32_dot_avx512(const float * __restrict a, const float * __restrict b, _uint_t len)
{
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    _uint_t c = 0;
    for (; c + 31U < len; c += 32U)
    {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c),      _mm512_loadu_ps(b + c),      a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c + 16), _mm512_loadu_ps(b + c + 16), a1);
    }
    for (; c + 15U < len; c += 16U)
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c), a0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

__attribute__((target("avx512f,fma")))
static inline void td32_dot4_avx512(
    const float * __restrict p0, const float * __restrict p1,
    const float * __restrict p2, const float * __restrict p3,
    const float * __restrict y, _uint_t len,
    float *d0, float *d1, float *d2, float *d3)
{
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
    _uint_t c = 0;
    for (; c + 15U < len; c += 16U)
    {
        __m512 yv = _mm512_loadu_ps(y + c);
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(p0 + c), yv, a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(p1 + c), yv, a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(p2 + c), yv, a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(p3 + c), yv, a3);
    }
    float s0 = _mm512_reduce_add_ps(a0);
    float s1 = _mm512_reduce_add_ps(a1);
    float s2 = _mm512_reduce_add_ps(a2);
    float s3 = _mm512_reduce_add_ps(a3);
    for (; c < len; ++c)
    {
        float yv = y[c];
        s0 += p0[c] * yv; s1 += p1[c] * yv;
        s2 += p2[c] * yv; s3 += p3[c] * yv;
    }
    *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
}
#endif

static inline float td32_dot_ps(const float * __restrict a, const float * __restrict b, _uint_t len)
{
    _uint_t c = 0;
    float sum = 0.0f;
#ifdef NICS_TD_CAN_AVX512
    if (len >= 64U && td_use_avx512f())
        return td32_dot_avx512(a, b, len);
#endif
#ifdef NICS_TD_CAN_AVX2
    if (len >= 16U)
    {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (; c + 15U < len; c += 16U)
        {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c),     _mm256_loadu_ps(b + c),     a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), a1);
        }
        float t[8]; _mm256_storeu_ps(t, _mm256_add_ps(a0, a1));
        sum = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    }
#endif
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

static inline void td32_dot4_ps(
    const float * __restrict p0, const float * __restrict p1,
    const float * __restrict p2, const float * __restrict p3,
    const float * __restrict y, _uint_t len,
    float *d0, float *d1, float *d2, float *d3)
{
#ifdef NICS_TD_CAN_AVX512
    if (len >= 64U && td_use_avx512f())
    {
        td32_dot4_avx512(p0, p1, p2, p3, y, len, d0, d1, d2, d3);
        return;
    }
#endif
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    _uint_t c = 0;
#ifdef NICS_TD_CAN_AVX2
    if (len >= 8U)
    {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        for (; c + 7U < len; c += 8U)
        {
            __m256 yv = _mm256_loadu_ps(y + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + c), yv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + c), yv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + c), yv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + c), yv, a3);
        }
        float t[8];
        _mm256_storeu_ps(t, a0); s0 = ((t[0]+t[1])+(t[2]+t[3])) + ((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, a1); s1 = ((t[0]+t[1])+(t[2]+t[3])) + ((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, a2); s2 = ((t[0]+t[1])+(t[2]+t[3])) + ((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, a3); s3 = ((t[0]+t[1])+(t[2]+t[3])) + ((t[4]+t[5])+(t[6]+t[7]));
    }
#endif
    for (; c < len; ++c)
    {
        float yv = y[c];
        s0 += p0[c] * yv; s1 += p1[c] * yv;
        s2 += p2[c] * yv; s3 += p3[c] * yv;
    }
    *d0 = s0; *d1 = s1; *d2 = s2; *d3 = s3;
}

int nics_td_is_fp32(const NicsLUContext *ctx)
{
    const NicsTailDense *td = (ctx && ctx->tail_dense) ? (const NicsTailDense *)ctx->tail_dense : NULL;
    return (td && td->use_fp32) ? 1 : 0;
}

/* Dense triangular forward/backward solve on K x K matrix S (FP64) or S32 (FP32) */
int nics_td_solve_raw(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    NicsTailDense *td = (NicsTailDense *)ctx->tail_dense;
    _uint_t n = td->n, s0 = td->s0, K = td->K, ld = td->ld;
    int sret = nics_ensure_solve_bufs(ctx);
    if (sret != NICS_OK) return sret;
    double * __restrict y = ctx->solve_y;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _int_t * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sns;
    const double * __restrict S = td->S;
    const double * __restrict sdinv = td->dinv;
    double * __restrict y2 = y + s0;

    /* 1. Permute & scale RHS */
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t r = rp[k];
        y[k] = (rs ? rs[r] : 1.0) * b[r];
    }

    /* 2. Sparse forward solve L_11 y_1 = b_1 on [0..s0) */
    for (_uint_t k = 0; k < s0; ++k)
    {
        _uint_t p = l_ap[k], pe = l_ap[k + 1];
        double sum = y[k];
        for (; p + 3 < pe; p += 4)
            sum -= l_ax[p] * y[l_ai[p]] + l_ax[p+1] * y[l_ai[p+1]] + l_ax[p+2] * y[l_ai[p+2]] + l_ax[p+3] * y[l_ai[p+3]];
        for (; p < pe; ++p) sum -= l_ax[p] * y[l_ai[p]];
        y[k] = sum;
    }

    /* 3. Update y_2 = b_2 - L_21 y_1 (only entries with j < s0, 4x unrolled) */
    for (_uint_t r = 0; r < K; ++r)
    {
        _uint_t k = s0 + r;
        _uint_t p = l_ap[k], pe = l_ap[k + 1];
        double sum = y2[r];
        for (; p + 3U < pe && l_ai[p + 3U] < s0; p += 4U)
            sum -= l_ax[p] * y[l_ai[p]] + l_ax[p+1] * y[l_ai[p+1]] + l_ax[p+2] * y[l_ai[p+2]] + l_ax[p+3] * y[l_ai[p+3]];
        for (; p < pe && l_ai[p] < s0; ++p)
            sum -= l_ax[p] * y[l_ai[p]];
        y2[r] = sum;
    }

    /* 4. Apply local partial pivot permutation P_loc to y_2 */
    for (_uint_t r = 0; r < K; ++r)
    {
        _uint_t pr = td->piv_loc[r];
        if (pr != r) { double tmp = y2[r]; y2[r] = y2[pr]; y2[pr] = tmp; }
    }

    /* 5 & 6. Dense forward/backward triangular solves L_22 / U_22 */
    if (td->use_fp32)
    {
        const float * __restrict S32 = td->S32;
        const float * __restrict sdinv32 = td->dinv32;
        float * __restrict yf = td->solve_tmp32;
        _uint_t ld32 = td->ld32;
        for (_uint_t r = 0; r < K; ++r) yf[r] = (float)y2[r];

        /* 5. Dense FP32 forward solve L_22 yf = yf */
        {
            _uint_t r = 0;
            for (; r + 3U < K; r += 4U)
            {
                const float * __restrict sr0 = S32 + (size_t)r * ld32;
                const float * __restrict sr1 = sr0 + ld32;
                const float * __restrict sr2 = sr1 + ld32;
                const float * __restrict sr3 = sr2 + ld32;
                if (r > 0)
                {
                    float d0, d1, d2, d3;
                    td32_dot4_ps(sr0, sr1, sr2, sr3, yf, r, &d0, &d1, &d2, &d3);
                    yf[r] -= d0; yf[r + 1] -= d1; yf[r + 2] -= d2; yf[r + 3] -= d3;
                }
                float y0 = yf[r];
                float y1 = yf[r + 1] - sr1[r] * y0;
                float y2v = yf[r + 2] - sr2[r] * y0 - sr2[r + 1] * y1;
                float y3 = yf[r + 3] - sr3[r] * y0 - sr3[r + 1] * y1 - sr3[r + 2] * y2v;
                yf[r + 1] = y1; yf[r + 2] = y2v; yf[r + 3] = y3;
            }
            for (; r < K; ++r)
                yf[r] -= td32_dot_ps(S32 + (size_t)r * ld32, yf, r);
        }

        /* 6. Dense FP32 backward solve U_22 yf = yf */
        {
            _uint_t r = K;
            while (r >= 4U)
            {
                r -= 4U;
                const float * __restrict sr0 = S32 + (size_t)r * ld32;
                const float * __restrict sr1 = sr0 + ld32;
                const float * __restrict sr2 = sr1 + ld32;
                const float * __restrict sr3 = sr2 + ld32;
                _uint_t c0 = r + 4U, len = K - c0;
                if (len > 0)
                {
                    float d0, d1, d2, d3;
                    td32_dot4_ps(sr0 + c0, sr1 + c0, sr2 + c0, sr3 + c0, yf + c0, len, &d0, &d1, &d2, &d3);
                    yf[r] -= d0; yf[r + 1] -= d1; yf[r + 2] -= d2; yf[r + 3] -= d3;
                }
                float y3 = yf[r + 3] * sdinv32[r + 3];
                float y2v = (yf[r + 2] - sr2[r + 3] * y3) * sdinv32[r + 2];
                float y1 = (yf[r + 1] - sr1[r + 2] * y2v - sr1[r + 3] * y3) * sdinv32[r + 1];
                float y0 = (yf[r] - sr0[r + 1] * y1 - sr0[r + 2] * y2v - sr0[r + 3] * y3) * sdinv32[r];
                yf[r] = y0; yf[r + 1] = y1; yf[r + 2] = y2v; yf[r + 3] = y3;
            }
            while (r > 0)
            {
                --r;
                yf[r] = (yf[r] - td32_dot_ps(S32 + (size_t)r * ld32 + r + 1, yf + r + 1, K - r - 1)) * sdinv32[r];
            }
        }
        for (_uint_t r = 0; r < K; ++r) y2[r] = (double)yf[r];
    }
    else
    {
        /* 5. Dense FP64 forward solve L_22 y_2 = y_2 (4-row blocked AVX-512F/AVX2+FMA) */
        {
            _uint_t r = 0;
            for (; r + 3U < K; r += 4U)
            {
                const double * __restrict sr0 = S + (size_t)r * ld;
                const double * __restrict sr1 = sr0 + ld;
                const double * __restrict sr2 = sr1 + ld;
                const double * __restrict sr3 = sr2 + ld;
                if (r > 0)
                {
                    double d0, d1, d2, d3;
                    td_dot4(sr0, sr1, sr2, sr3, y2, r, &d0, &d1, &d2, &d3);
                    y2[r] -= d0; y2[r + 1] -= d1; y2[r + 2] -= d2; y2[r + 3] -= d3;
                }
                double y0 = y2[r];
                double y1 = y2[r + 1] - sr1[r] * y0;
                double y2v = y2[r + 2] - sr2[r] * y0 - sr2[r + 1] * y1;
                double y3 = y2[r + 3] - sr3[r] * y0 - sr3[r + 1] * y1 - sr3[r + 2] * y2v;
                y2[r + 1] = y1; y2[r + 2] = y2v; y2[r + 3] = y3;
            }
            for (; r < K; ++r)
                y2[r] -= td_dot_pd(S + (size_t)r * ld, y2, r);
        }

        /* 6. Dense FP64 backward solve U_22 y_2 = y_2 (4-row blocked AVX-512F/AVX2+FMA) */
        {
            _uint_t r = K;
            while (r >= 4U)
            {
                r -= 4U;
                const double * __restrict sr0 = S + (size_t)r * ld;
                const double * __restrict sr1 = sr0 + ld;
                const double * __restrict sr2 = sr1 + ld;
                const double * __restrict sr3 = sr2 + ld;
                _uint_t c0 = r + 4U, len = K - c0;
                if (len > 0)
                {
                    double d0, d1, d2, d3;
                    td_dot4(sr0 + c0, sr1 + c0, sr2 + c0, sr3 + c0, y2 + c0, len, &d0, &d1, &d2, &d3);
                    y2[r] -= d0; y2[r + 1] -= d1; y2[r + 2] -= d2; y2[r + 3] -= d3;
                }
                double y3 = y2[r + 3] * sdinv[r + 3];
                double y2v = (y2[r + 2] - sr2[r + 3] * y3) * sdinv[r + 2];
                double y1 = (y2[r + 1] - sr1[r + 2] * y2v - sr1[r + 3] * y3) * sdinv[r + 1];
                double y0 = (y2[r] - sr0[r + 1] * y1 - sr0[r + 2] * y2v - sr0[r + 3] * y3) * sdinv[r];
                y2[r] = y0; y2[r + 1] = y1; y2[r + 2] = y2v; y2[r + 3] = y3;
            }
            while (r > 0)
            {
                --r;
                y2[r] = (y2[r] - td_dot_pd(S + (size_t)r * ld + r + 1, y2 + r + 1, K - r - 1)) * sdinv[r];
            }
        }
    }

    /* 7. Sparse backward solve U_11 y_1 = z_1 - U_12 y_2 on [0..s0) */
    double * __restrict ztmp = ctx->solve_z;
    for (_uint_t k = s0; k > 0; )
    {
        _uint_t kk = k - 1;
        _int_t sid = row_to_sn ? row_to_sn[kk] : -1;
        if (sid >= 0 && sns && (_uint_t)sid < td->sn_s0_cnt)
        {
            const NicsSupernode *sn = &sns[sid];
            _uint_t sn0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t stride = sn->stride, tri_stride = sn->tri_stride;
            if (m > 0 && ztmp)
            {
                for (_uint_t q = 0; q < m; ++q) ztmp[q] = y[sn->cols[q]];
                for (_uint_t q = m; q < stride; ++q) ztmp[q] = 0.0;
            }
            for (_uint_t r = bs; r > 0; )
            {
                --r;
                double sum = y[sn0 + r];
                if (m > 0 && ztmp)
                {
                    const double * __restrict ur = sn->u_panel + (size_t)r * stride;
                    _uint_t q = 0;
#ifdef NICS_TD_CAN_AVX2
                    if (m >= 8)
                    {
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        for (; q + 7 < m; q += 8)
                        {
                            a0 = _mm256_fmadd_pd(_mm256_load_pd(ur + q),     _mm256_loadu_pd(ztmp + q),     a0);
                            a1 = _mm256_fmadd_pd(_mm256_load_pd(ur + q + 4), _mm256_loadu_pd(ztmp + q + 4), a1);
                        }
                        double t[4]; _mm256_storeu_pd(t, _mm256_add_pd(a0, a1));
                        sum -= (t[0] + t[1]) + (t[2] + t[3]);
                    }
#endif
                    for (; q < m; ++q) sum -= ur[q] * ztmp[q];
                }
                const double * __restrict tr = sn->tri + (size_t)r * tri_stride;
                for (_uint_t c = r + 1; c < bs; ++c) sum -= tr[c] * y[sn0 + c];
                y[sn0 + r] = sum * dinv[sn0 + r];
            }
            k = sn0;
        }
        else
        {
            _uint_t p = u_ap[kk] + 1, pe = u_ap[kk + 1];
            double sum = y[kk];
            for (; p + 3 < pe; p += 4)
                sum -= u_ax[p] * y[u_ai[p]] + u_ax[p+1] * y[u_ai[p+1]] + u_ax[p+2] * y[u_ai[p+2]] + u_ax[p+3] * y[u_ai[p+3]];
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            y[kk] = sum * dinv[kk];
            k = kk;
        }
    }

    /* 8. Unpermute & unscale */
    for (_uint_t k = 0; k < n; ++k)
    {
        _uint_t c = cp[k];
        x[c] = (cs ? cs[c] : 1.0) * y[k];
    }
    return NICS_OK;
}

int nics_td_solve(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    return nics_td_solve_raw(ctx, b, x);
}

static int td32_ensure_ir_bufs(NicsTailDense *td, _uint_t n)
{
    if (!td->ir_r)
    {
        td->ir_r = (double *)malloc((size_t)n * sizeof(double));
        if (!td->ir_r) return NICS_ERR_OOM;
    }
    if (!td->ir_dx)
    {
        td->ir_dx = (double *)malloc((size_t)n * sizeof(double));
        if (!td->ir_dx) return NICS_ERR_OOM;
    }
    if (!td->ir_b)
    {
        td->ir_b = (double *)malloc((size_t)n * sizeof(double));
        if (!td->ir_b) return NICS_ERR_OOM;
    }
    return NICS_OK;
}

static void td32_vec_norms(const double *v, _uint_t n, double *out_l2, double *out_linf)
{
    double vmax = 0.0, s2 = 0.0;
    for (_uint_t i = 0; i < n; ++i)
    {
        double av = fabs(v[i]);
        if (!isfinite(av)) { *out_l2 = INFINITY; *out_linf = INFINITY; return; }
        if (av > vmax) vmax = av;
    }
    if (vmax == 0.0) { *out_l2 = 0.0; *out_linf = 0.0; return; }
    for (_uint_t i = 0; i < n; ++i)
    {
        double t = v[i] / vmax;
        s2 += t * t;
    }
    *out_linf = vmax;
    *out_l2 = vmax * sqrt(s2);
}

static void td32_compute_res(
    const NicsLUContext *ctx, const _double_t *ax64, const _double_t *b_in,
    const _double_t *x, int use_wb, double *r, double *out_r2, double *out_rinf)
{
    _uint_t n = ctx->n;
    const _uint_t *ap = ctx->a_ap;
    const _uint_t *ai = ctx->a_ai;
    double s2 = 0.0, rmax = 0.0;
    for (_uint_t i = 0; i < n; ++i)
    {
        double s = b_in[i];
        size_t p = ap[i], pe = ap[i + 1U];
        for (; p + 3U < pe; p += 4U)
            s -= ax64[p] * x[ai[p]] + ax64[p+1] * x[ai[p+1]] + ax64[p+2] * x[ai[p+2]] + ax64[p+3] * x[ai[p+3]];
        for (; p < pe; ++p) s -= ax64[p] * x[ai[p]];
        r[i] = s;
        if (!use_wb)
        {
            double av = fabs(s);
            s2 += s * s;
            if (av > rmax) rmax = av;
        }
    }
    if (use_wb)
    {
        nics_inc_wb_add_ax(ctx, x, r, 1);
        td32_vec_norms(r, n, out_r2, out_rinf);
    }
    else if (!isfinite(s2) || !isfinite(rmax) ||
             (rmax > 0.0 && (s2 == 0.0 || s2 > 1e200 || s2 < 1e-200)))
    {
        td32_vec_norms(r, n, out_r2, out_rinf);
    }
    else
    {
        *out_rinf = rmax;
        *out_r2 = sqrt(s2);
    }
}

static inline int td32_ir_converged(double r2, double r_inf, double b2, double b_inf)
{
    return isfinite(r2) && isfinite(r_inf) && (r2 / b2) < 1e-10 && (r_inf / b_inf) < 1e-9;
}

static int td32_solve_and_refine_impl(
    NicsLUContext *ctx, const _double_t *base_ax, const _double_t *b, _double_t *x,
    int max_ir, int use_wb, int allow_fb, double *out_rel2)
{
    NicsTailDense *td = (NicsTailDense *)ctx->tail_dense;
    _uint_t n = ctx->n;
    const _double_t *b_in = b;
    double *r, *dx;
    double b2 = 0.0, b_inf = 0.0, r2 = 0.0, r_inf = 0.0;
    int rc;

    if (!td || !base_ax || !b || !x) return NICS_ERR_ARGUMENT;
    if (n == 0) { if (out_rel2) *out_rel2 = 0.0; return NICS_OK; }

    rc = td32_ensure_ir_bufs(td, n);
    if (rc != NICS_OK) return rc;
    r = td->ir_r;
    dx = td->ir_dx;
    if (x == b)
    {
        memcpy(td->ir_b, b, (size_t)n * sizeof(double));
        b_in = td->ir_b;
    }

    td32_vec_norms(b_in, n, &b2, &b_inf);
    if (!isfinite(b2) || !isfinite(b_inf)) return NICS_ERR_ABNORMAL_VAL;
    if (b2 == 0.0 || b_inf == 0.0)
    {
        memset(x, 0, (size_t)n * sizeof(double));
        if (out_rel2) *out_rel2 = 0.0;
        return NICS_OK;
    }

    rc = nics_td_solve_raw(ctx, b_in, x);
    if (rc == NICS_OK && use_wb)
        rc = nics_inc_wb_apply(ctx, x);
    if (rc != NICS_OK) goto fallback;

    td32_compute_res(ctx, base_ax, b_in, x, use_wb, r, &r2, &r_inf);
    if (out_rel2) *out_rel2 = isfinite(r2) ? (r2 / b2) : 1e300;
    if (td32_ir_converged(r2, r_inf, b2, b_inf)) return NICS_OK;

    if (isfinite(r2) && (r2 / b2) < 0.05)
    {
        int cap = (max_ir > 0) ? max_ir : 6;
        for (int it = 0; it < cap; ++it)
        {
            double prev_r2 = r2, prev_rinf = r_inf;
            double r2_new = 0.0, rinf_new = 0.0;
            rc = nics_td_solve_raw(ctx, r, dx);
            if (rc == NICS_OK && use_wb)
                rc = nics_inc_wb_apply(ctx, dx);
            if (rc != NICS_OK) break;
            for (_uint_t i = 0; i < n; ++i) x[i] += dx[i];
            td32_compute_res(ctx, base_ax, b_in, x, use_wb, r, &r2_new, &rinf_new);
            if (!isfinite(r2_new) || r2_new >= prev_r2)
            {
                for (_uint_t i = 0; i < n; ++i) x[i] -= dx[i];
                r2 = prev_r2; r_inf = prev_rinf;
                break;
            }
            r2 = r2_new; r_inf = rinf_new;
            if (out_rel2) *out_rel2 = r2 / b2;
            if (td32_ir_converged(r2, r_inf, b2, b_inf)) return NICS_OK;
        }
    }

    if (out_rel2) *out_rel2 = isfinite(r2) ? (r2 / b2) : 1e300;
    if (td32_ir_converged(r2, r_inf, b2, b_inf)) return NICS_OK;

fallback:
    if (!allow_fb) return NICS_ERR_NUM_SINGULAR;
    td->fp32_disabled = 1;
    td->use_fp32 = 0;
    free(td->S32); td->S32 = NULL;
    free(td->dinv32); td->dinv32 = NULL;
    free(td->solve_tmp32); td->solve_tmp32 = NULL;
    if (use_wb)
        rc = nics_inc_materialize_if_wb(ctx);
    else
    {
        int use_t = (ctx->active_threads > 1 && ctx->threads_created && ctx->pool_size > 1)
                    ? ctx->active_threads : 1;
        rc = nics_td_factor(ctx, base_ax, use_t);
    }
    if (rc != NICS_OK) return rc;
    return nics_solve_base(ctx, b_in, x);
}

int nics_td_solve_and_refine(NicsLUContext *ctx, const _double_t *base_ax, const _double_t *b, _double_t *x, int max_ir)
{
    int use_wb = nics_inc_wb_active(ctx);
    return td32_solve_and_refine_impl(ctx, base_ax, b, x, max_ir, use_wb, 1, NULL);
}

static int td32_verify_probe(NicsLUContext *ctx, NicsTailDense *td, const _double_t *ax)
{
    _uint_t n = ctx->n;
    double *x_t, *b_t, *x_out;
    double rel2 = 1e300;
    int rc;
    (void)td;
    if (n == 0) return NICS_OK;

    x_t = (double *)malloc((size_t)n * sizeof(double));
    b_t = (double *)malloc((size_t)n * sizeof(double));
    x_out = (double *)malloc((size_t)n * sizeof(double));
    if (!x_t || !b_t || !x_out)
    {
        free(x_t); free(b_t); free(x_out);
        return NICS_ERR_OOM;
    }

    for (_uint_t i = 0; i < n; ++i)
        x_t[i] = 1.0 + 0.01 * (double)((int)(i % 17U) - 8);
    for (_uint_t i = 0; i < n; ++i)
    {
        double s = 0.0;
        size_t p0 = ctx->a_ap[i], p1 = ctx->a_ap[i + 1U];
        for (size_t pt = p0; pt < p1; ++pt) s += ax[pt] * x_t[ctx->a_ai[pt]];
        b_t[i] = s;
    }

    rc = td32_solve_and_refine_impl(ctx, ax, b_t, x_out, 4, 0, 0, &rel2);
    free(x_t); free(b_t); free(x_out);
    if (rc != NICS_OK || !isfinite(rel2) || rel2 >= 1e-10)
        return NICS_ERR_NUM_SINGULAR;
    return NICS_OK;
}

void nics_td_sync_to_flat(NicsLUContext *ctx)
{
    /* Prefix flat LU is already up-to-date; tail uses dense S / S32 directly in nics_td_solve_raw. */
    (void)ctx;
}
