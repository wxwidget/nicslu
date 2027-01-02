/*
 * nicslu_mf_real.c
 *
 * Cache-friendly right-looking / multifrontal supernodal LU engine for real
 * structurally-symmetric sparse matrices (common in RC/RLC/MNA circuit meshes,
 * 2D/3D grids, and subcircuit networks).
 *
 * Key design choices:
 *   - Compact permanent L/U storage: only [D (bs x bs), U (bs x m), L (m x bs)]
 *     are kept in memory (no permanent contribution-block arrays).
 *   - Per-worker LIFO CB stack keeps temporary Schur complements hot in L2/L3.
 *   - Zero-mutex parallel execution reusing the solver's persistent pthread pool:
 *       1. Independent subtrees (bottom-up up to spine threshold) run lock-free
 *          via LPT atomic work-stealing over a coarse subtree list.
 *       2. Large spine supernodes near the root execute dense panel LU and then
 *          collaboratively split the CB -= L * U DGEMM across ALL active threads.
 *   - Register-blocked 4x12 AVX2+FMA DGEMM micro-kernel (+ SSE2 & scalar fallbacks).
 *   - Seamless static-pivot stability guard falling back to Gilbert-Peierls if
 *     any pivot is zero, NaN/Inf, or smaller than 1e-12 * max(|row|).
 */

#include "hyperlu_internal.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

typedef struct NicsMFScat
{
    size_t  ax_pos;
    _uint_t r;
    _uint_t c;
} NicsMFScat;

typedef struct NicsMFSN
{
    _uint_t s0;
    _uint_t bs;
    _uint_t m;
    _uint_t bs_ld;      /* (bs + 3) & ~3 */
    _uint_t m_ld;       /* (m  + 3) & ~3 */
    _uint_t parent;     /* NICS_EMPTY if root */
    _uint_t ch_off;
    _uint_t nchild;
    _uint_t *cols;      /* m trailing global step indices (also row indices of L) */
    _uint_t *rel;       /* m relative indices in parent front [0 .. bs_p + m_p - 1] */
    NicsMFScat *scats;  /* precomputed scatter entries from A (b_step/b_map) */
    _uint_t nscat;
    double *D;          /* bs * bs_ld row-major (L unit-lower + U upper) */
    double *U;          /* bs * m_ld  row-major */
    double *L;          /* m  * bs_ld row-major */
    double *spine_cb;   /* allocated ONLY for spine nodes (cb_ld = m_ld) */
    double *lazy_cb;    /* persistent per-spine CB buffer allocated lazily on partial refactor */
    float  *D32;        /* lazy FP32 mixed-precision factors (Wave 8A) */
    float  *U32;
    float  *L32;
    float  *spine_cb32;
    float  *lazy_cb32;
    size_t  spine_cb_off;
    int     is_spine;
    int     subtree_id; /* >= 0 if inside a coarse leaf subtree */
    double  self_flops;
    double  sub_flops;
} NicsMFSN;

typedef struct NicsMFPlan
{
    _uint_t n;
    _uint_t nsn;
    _uint_t *r2s;
    NicsMFSN *sns;
    _uint_t *children;
    size_t  *ch_sp_buf;
    _uint_t *cols_pool;
    _uint_t *rel_pool;
    NicsMFScat *scat_pool;
    double  *lu_pool;     /* single 32-byte aligned buffer holding all D, U, L */
    size_t   lu_pool_sz;
    double  *spine_pool;  /* single 32-byte aligned buffer holding spine CBs */
    size_t   spine_pool_sz;

    /* Coarse lock-free subtree schedule + ordered spine list */
    _uint_t *subtrees;
    _uint_t  n_subtrees;
    _uint_t *spine_order;
    _uint_t  n_spine;

    /* Max CB stack depth needed per worker subtree */
    size_t   max_sub_cb;
    size_t   max_full_cb;
    size_t   sub_cb_tot;
    size_t   spine_pool_req;
    size_t   max_front_d;

    /* Dynamic execution state (reused across calls) */
    double  *cb_stacks[256];
    size_t   cb_caps[256];
    double  *front_bufs[256];
    size_t   front_caps[256];
    int      alloc_threads;

    /* Atomic counters for parallel execution (cache-line isolated) */
    _Alignas(64) volatile int par_next_sub;
    _Alignas(64) volatile int par_barrier_cnt;
    _Alignas(64) volatile int par_barrier_gen;
    _Alignas(64) volatile int par_barrier_waiters;
    _Alignas(64) volatile int par_error;
    _Alignas(64) volatile int par_err_slot[2];
    _uint_t      par_sing_row;
    const double *par_ax;
    double      *shared_M;
    _uint_t      shared_ld;
    _uint_t      shared_last_b0;
    double      *solve_y;
    /* Lazy hybrid parallel triangular-solve buffers (CKTSO TCAD'25 style) */
    _int_t      *solve_spine_pos;   /* n: >=0 index in solve_spine_rows, -1 if subtree row */
    _uint_t     *solve_spine_rows;  /* solve_n_sp_rows global step indices */
    _uint_t      solve_n_sp_rows;
    _uint_t     *solve_sub_off;     /* n_subtrees + 1 offsets into solve_sub_sns */
    _uint_t     *solve_sub_sns;     /* nsn supernode IDs grouped per subtree in postorder */
    double      *solve_acc[256];    /* per-worker spine accumulator (solve_n_sp_rows) */
    const double *solve_b;
    double      *solve_x;
    int          solve_ready;       /* 1 if built, -1 if disabled */

    /* Lazy persistent spine-CB partial recompute state (Wave 7) */
    double      *lazy_spine_pool;
    size_t       lazy_spine_pool_sz;
    int          lazy_cb_valid;
    int          sub_cbs_valid;
    uint8_t     *dirty_sn;
    _uint_t     *dirty_subs;
    _uint_t      n_dirty_subs;
    int          par_partial_mode;  /* 0=normal, 1=refresh lazy_cb, 2=partial dirty only, 3=subtree skip only */

    /* Sparse-Tree Middle-Woodbury state (Wave 7b) */
    double       total_flops;
    double      *mwb_ws[256];
    _uint_t     *mwb_path[256];
    const _uint_t *mwb_steps;
    const uint8_t *mwb_is_ut;
    int          mwb_n_tasks;
    _uint_t    **mwb_out_sns;
    double     **mwb_out_vals;
    _uint_t     *mwb_out_nsn;
    _uint_t     *mwb_out_len;
    _Alignas(64) volatile int mwb_next_task;
    _Alignas(64) volatile int mwb_err;

    /* Lazy Mixed-Precision FP32 MF + FP64 IR/GMRES(6) state (Wave 8A) */
    float       *lu_pool32;
    float       *spine_pool32;
    float       *lazy_spine_pool32;
    size_t       lazy_spine_pool32_sz;
    float       *diag_inv32;
    size_t       max_front32_d;
    float       *cb_stacks32[256];
    size_t       cb_caps32[256];
    float       *front_bufs32[256];
    size_t       front_caps32[256];
    float       *solve_y32;
    float       *solve_acc32[256];
    int          alloc_threads32;
    int          sub_cbs32_valid;
    int          lazy_cb32_valid;
    float       *shared_M32;
    double      *ir_r;
    double      *ir_dx;
    double      *ir_b_save;
    double      *ir_gmres_v; /* lazy: 7 * n */
    double      *ir_gmres_z; /* lazy: 6 * n */
    double      *ir_gmres_w; /* lazy: n */
    _uint_t      ir_cap_n;
    _uint_t      ir_gmres_cap_n;
    double       mf32_bscale;
    double      *mf32_dscale_r;
    double      *mf32_dscale_c;
    int          mf32_has_dscale;
} NicsMFPlan;

/* ============================================================================
 * Dense DGEMM & TRSM Micro-Kernels (C -= A * B)
 * Runtime-dispatched AVX-512F (ZMM 6x24 / 4x24 / 6x16 / 6x8) + AVX2 (4x12)
 * + SSE2 + scalar fallbacks.
 * ============================================================================ */

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#define NICS_MF_CAN_AVX512 1
static int mf_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

__attribute__((target("avx512f,fma")))
static inline void mf_dgemm_6x24_zmm(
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
    _uint_t k;
    for (k = 0; k < klen; ++k)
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
static inline void mf_dgemm_4x24_zmm(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    double *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
    __m512d t00 = _mm512_loadu_pd(c0), t01 = _mm512_loadu_pd(c0 + 8), t02 = _mm512_loadu_pd(c0 + 16);
    __m512d t10 = _mm512_loadu_pd(c1), t11 = _mm512_loadu_pd(c1 + 8), t12 = _mm512_loadu_pd(c1 + 16);
    __m512d t20 = _mm512_loadu_pd(c2), t21 = _mm512_loadu_pd(c2 + 8), t22 = _mm512_loadu_pd(c2 + 16);
    __m512d t30 = _mm512_loadu_pd(c3), t31 = _mm512_loadu_pd(c3 + 8), t32 = _mm512_loadu_pd(c3 + 16);
    const double *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk), b1 = _mm512_loadu_pd(bk + 8), b2 = _mm512_loadu_pd(bk + 16);
        __m512d av;
        av = _mm512_set1_pd(a0[k]); t00 = _mm512_fnmadd_pd(av, b0, t00); t01 = _mm512_fnmadd_pd(av, b1, t01); t02 = _mm512_fnmadd_pd(av, b2, t02);
        av = _mm512_set1_pd(a1[k]); t10 = _mm512_fnmadd_pd(av, b0, t10); t11 = _mm512_fnmadd_pd(av, b1, t11); t12 = _mm512_fnmadd_pd(av, b2, t12);
        av = _mm512_set1_pd(a2[k]); t20 = _mm512_fnmadd_pd(av, b0, t20); t21 = _mm512_fnmadd_pd(av, b1, t21); t22 = _mm512_fnmadd_pd(av, b2, t22);
        av = _mm512_set1_pd(a3[k]); t30 = _mm512_fnmadd_pd(av, b0, t30); t31 = _mm512_fnmadd_pd(av, b1, t31); t32 = _mm512_fnmadd_pd(av, b2, t32);
    }
    _mm512_storeu_pd(c0, t00); _mm512_storeu_pd(c0 + 8, t01); _mm512_storeu_pd(c0 + 16, t02);
    _mm512_storeu_pd(c1, t10); _mm512_storeu_pd(c1 + 8, t11); _mm512_storeu_pd(c1 + 16, t12);
    _mm512_storeu_pd(c2, t20); _mm512_storeu_pd(c2 + 8, t21); _mm512_storeu_pd(c2 + 16, t22);
    _mm512_storeu_pd(c3, t30); _mm512_storeu_pd(c3 + 8, t31); _mm512_storeu_pd(c3 + 16, t32);
}

__attribute__((target("avx512f,fma")))
static void mf_dgemm_sub_avx512(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i, j;
    if (klen == 1)
    {
        for (i = i0; i < i1; ++i)
        {
            double av = A[(size_t)i * lda];
            if (av == 0.0) continue;
            double *ci = C + (size_t)i * ldc;
            __m512d avv = _mm512_set1_pd(av);
            j = j0;
            for (; j + 15 < j1; j += 16)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j);
                __m512d t1 = _mm512_loadu_pd(ci + j + 8);
                t0 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j), t0);
                t1 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j + 8), t1);
                _mm512_storeu_pd(ci + j, t0);
                _mm512_storeu_pd(ci + j + 8, t1);
            }
            for (; j + 7 < j1; j += 8)
            {
                __m512d t0 = _mm512_loadu_pd(ci + j);
                t0 = _mm512_fnmadd_pd(avv, _mm512_loadu_pd(B + j), t0);
                _mm512_storeu_pd(ci + j, t0);
            }
            for (; j < j1; ++j) ci[j] -= av * B[j];
        }
        return;
    }

    /* Cache-blocked NC/KC tiling for large fronts */
    {
        const _uint_t NC = 192U;
        _uint_t jj;
        for (jj = j0; jj < j1; jj += NC)
        {
            _uint_t je = jj + NC;
            if (je > j1) je = j1;
            i = i0;
            for (; i + 5 < i1; i += 6)
            {
                j = jj;
                for (; j + 23 < je; j += 24)
                    mf_dgemm_6x24_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
                for (; j + 7 < je; j += 8)
                {
                    double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                    double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                    __m512d t0 = _mm512_loadu_pd(c0), t1 = _mm512_loadu_pd(c1), t2 = _mm512_loadu_pd(c2);
                    __m512d t3 = _mm512_loadu_pd(c3), t4 = _mm512_loadu_pd(c4), t5 = _mm512_loadu_pd(c5);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                        t4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), b0, t4);
                        t5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), b0, t5);
                    }
                    _mm512_storeu_pd(c0, t0); _mm512_storeu_pd(c1, t1); _mm512_storeu_pd(c2, t2);
                    _mm512_storeu_pd(c3, t3); _mm512_storeu_pd(c4, t4); _mm512_storeu_pd(c5, t5);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc;
                    double *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, c0), t1 = _mm512_maskz_loadu_pd(mk, c1);
                    __m512d t2 = _mm512_maskz_loadu_pd(mk, c2), t3 = _mm512_maskz_loadu_pd(mk, c3);
                    __m512d t4 = _mm512_maskz_loadu_pd(mk, c4), t5 = _mm512_maskz_loadu_pd(mk, c5);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda;
                    const double *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                        t4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), b0, t4);
                        t5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), b0, t5);
                    }
                    _mm512_mask_storeu_pd(c0, mk, t0); _mm512_mask_storeu_pd(c1, mk, t1);
                    _mm512_mask_storeu_pd(c2, mk, t2); _mm512_mask_storeu_pd(c3, mk, t3);
                    _mm512_mask_storeu_pd(c4, mk, t4); _mm512_mask_storeu_pd(c5, mk, t5);
                }
            }
            for (; i + 3 < i1; i += 4)
            {
                j = jj;
                for (; j + 23 < je; j += 24)
                    mf_dgemm_4x24_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
                for (; j + 7 < je; j += 8)
                {
                    double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                    __m512d t0 = _mm512_loadu_pd(c0), t1 = _mm512_loadu_pd(c1);
                    __m512d t2 = _mm512_loadu_pd(c2), t3 = _mm512_loadu_pd(c3);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                    }
                    _mm512_storeu_pd(c0, t0); _mm512_storeu_pd(c1, t1);
                    _mm512_storeu_pd(c2, t2); _mm512_storeu_pd(c3, t3);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, c0), t1 = _mm512_maskz_loadu_pd(mk, c1);
                    __m512d t2 = _mm512_maskz_loadu_pd(mk, c2), t3 = _mm512_maskz_loadu_pd(mk, c3);
                    const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                    {
                        __m512d b0 = _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j);
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), b0, t0);
                        t1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), b0, t1);
                        t2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), b0, t2);
                        t3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), b0, t3);
                    }
                    _mm512_mask_storeu_pd(c0, mk, t0); _mm512_mask_storeu_pd(c1, mk, t1);
                    _mm512_mask_storeu_pd(c2, mk, t2); _mm512_mask_storeu_pd(c3, mk, t3);
                }
            }
            for (; i < i1; ++i)
            {
                double *ci = C + (size_t)i * ldc;
                const double *ai = A + (size_t)i * lda;
                j = jj;
                for (; j + 15 < je; j += 16)
                {
                    __m512d t0 = _mm512_loadu_pd(ci + j), t1 = _mm512_loadu_pd(ci + j + 8);
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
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
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(ai[k]), _mm512_loadu_pd(B + (size_t)k * ldb + j), t0);
                    _mm512_storeu_pd(ci + j, t0);
                }
                if (j < je)
                {
                    _uint_t rem = je - j;
                    __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, ci + j);
                    _uint_t k;
                    for (k = 0; k < klen; ++k)
                        t0 = _mm512_fnmadd_pd(_mm512_set1_pd(ai[k]), _mm512_maskz_loadu_pd(mk, B + (size_t)k * ldb + j), t0);
                    _mm512_mask_storeu_pd(ci + j, mk, t0);
                }
            }
        }
    }
}
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline void mf_dgemm_4x12(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    double *c0 = C, *c1 = C + ldc, *c2 = C + 2 * ldc, *c3 = C + 3 * ldc;
    __m256d t00 = _mm256_loadu_pd(c0), t01 = _mm256_loadu_pd(c0 + 4), t02 = _mm256_loadu_pd(c0 + 8);
    __m256d t10 = _mm256_loadu_pd(c1), t11 = _mm256_loadu_pd(c1 + 4), t12 = _mm256_loadu_pd(c1 + 8);
    __m256d t20 = _mm256_loadu_pd(c2), t21 = _mm256_loadu_pd(c2 + 4), t22 = _mm256_loadu_pd(c2 + 8);
    __m256d t30 = _mm256_loadu_pd(c3), t31 = _mm256_loadu_pd(c3 + 4), t32 = _mm256_loadu_pd(c3 + 8);
    const double *a0 = A, *a1 = A + lda, *a2 = A + 2 * lda, *a3 = A + 3 * lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double *bk = B + (size_t)k * ldb;
        __m256d b0 = _mm256_loadu_pd(bk);
        __m256d b1 = _mm256_loadu_pd(bk + 4);
        __m256d b2 = _mm256_loadu_pd(bk + 8);
        __m256d av;
        av = _mm256_set1_pd(a0[k]); t00 = _mm256_fnmadd_pd(av, b0, t00); t01 = _mm256_fnmadd_pd(av, b1, t01); t02 = _mm256_fnmadd_pd(av, b2, t02);
        av = _mm256_set1_pd(a1[k]); t10 = _mm256_fnmadd_pd(av, b0, t10); t11 = _mm256_fnmadd_pd(av, b1, t11); t12 = _mm256_fnmadd_pd(av, b2, t12);
        av = _mm256_set1_pd(a2[k]); t20 = _mm256_fnmadd_pd(av, b0, t20); t21 = _mm256_fnmadd_pd(av, b1, t21); t22 = _mm256_fnmadd_pd(av, b2, t22);
        av = _mm256_set1_pd(a3[k]); t30 = _mm256_fnmadd_pd(av, b0, t30); t31 = _mm256_fnmadd_pd(av, b1, t31); t32 = _mm256_fnmadd_pd(av, b2, t32);
    }
    _mm256_storeu_pd(c0, t00); _mm256_storeu_pd(c0 + 4, t01); _mm256_storeu_pd(c0 + 8, t02);
    _mm256_storeu_pd(c1, t10); _mm256_storeu_pd(c1 + 4, t11); _mm256_storeu_pd(c1 + 8, t12);
    _mm256_storeu_pd(c2, t20); _mm256_storeu_pd(c2 + 4, t21); _mm256_storeu_pd(c2 + 8, t22);
    _mm256_storeu_pd(c3, t30); _mm256_storeu_pd(c3 + 4, t31); _mm256_storeu_pd(c3 + 8, t32);
}
#endif

static void mf_dgemm_sub(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i = i0;
    if (klen == 0 || i0 >= i1 || j0 >= j1) return;

#if defined(NICS_MF_CAN_AVX512)
    if (mf_use_avx512f() && (j1 - j0) >= 8U)
    {
        mf_dgemm_sub_avx512(C, ldc, A, lda, B, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif

    /* Fast path for rank-1 outer product (bs == 1 supernodes!) */
    if (klen == 1)
    {
        for (; i < i1; ++i)
        {
            double av = A[(size_t)i * lda];
            if (av == 0.0) continue;
            double *ci = C + (size_t)i * ldc;
            _uint_t j = j0;
#if defined(__AVX2__) && defined(__FMA__)
            __m256d avv = _mm256_set1_pd(av);
            for (; j + 7 < j1; j += 8)
            {
                __m256d t0 = _mm256_loadu_pd(ci + j);
                __m256d t1 = _mm256_loadu_pd(ci + j + 4);
                t0 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j), t0);
                t1 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j + 4), t1);
                _mm256_storeu_pd(ci + j, t0);
                _mm256_storeu_pd(ci + j + 4, t1);
            }
            for (; j + 3 < j1; j += 4)
            {
                __m256d t0 = _mm256_loadu_pd(ci + j);
                t0 = _mm256_fnmadd_pd(avv, _mm256_loadu_pd(B + j), t0);
                _mm256_storeu_pd(ci + j, t0);
            }
#elif defined(__SSE2__)
            __m128d avv = _mm_set1_pd(av);
            for (; j + 3 < j1; j += 4)
            {
                __m128d t0 = _mm_loadu_pd(ci + j);
                __m128d t1 = _mm_loadu_pd(ci + j + 2);
                t0 = _mm_sub_pd(t0, _mm_mul_pd(avv, _mm_loadu_pd(B + j)));
                t1 = _mm_sub_pd(t1, _mm_mul_pd(avv, _mm_loadu_pd(B + j + 2)));
                _mm_storeu_pd(ci + j, t0);
                _mm_storeu_pd(ci + j + 2, t1);
            }
#endif
            for (; j < j1; ++j) ci[j] -= av * B[j];
        }
        return;
    }

#if defined(__AVX2__) && defined(__FMA__)
    for (; i + 3 < i1; i += 4)
    {
        _uint_t j = j0;
        for (; j + 11 < j1; j += 12)
        {
            mf_dgemm_4x12(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
        }
        for (; j + 3 < j1; j += 4)
        {
            double *c0 = C + (size_t)i * ldc + j;
            double *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
            __m256d t0 = _mm256_loadu_pd(c0), t1 = _mm256_loadu_pd(c1);
            __m256d t2 = _mm256_loadu_pd(c2), t3 = _mm256_loadu_pd(c3);
            const double *a0 = A + (size_t)i * lda;
            const double *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                __m256d b0 = _mm256_loadu_pd(B + (size_t)k * ldb + j);
                t0 = _mm256_fnmadd_pd(_mm256_set1_pd(a0[k]), b0, t0);
                t1 = _mm256_fnmadd_pd(_mm256_set1_pd(a1[k]), b0, t1);
                t2 = _mm256_fnmadd_pd(_mm256_set1_pd(a2[k]), b0, t2);
                t3 = _mm256_fnmadd_pd(_mm256_set1_pd(a3[k]), b0, t3);
            }
            _mm256_storeu_pd(c0, t0); _mm256_storeu_pd(c1, t1);
            _mm256_storeu_pd(c2, t2); _mm256_storeu_pd(c3, t3);
        }
        for (; j < j1; ++j)
        {
            double t0 = C[(size_t)i * ldc + j], t1 = C[(size_t)(i + 1) * ldc + j];
            double t2 = C[(size_t)(i + 2) * ldc + j], t3 = C[(size_t)(i + 3) * ldc + j];
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                double bk = B[(size_t)k * ldb + j];
                t0 -= A[(size_t)i * lda + k] * bk;
                t1 -= A[(size_t)(i + 1) * lda + k] * bk;
                t2 -= A[(size_t)(i + 2) * lda + k] * bk;
                t3 -= A[(size_t)(i + 3) * lda + k] * bk;
            }
            C[(size_t)i * ldc + j] = t0; C[(size_t)(i + 1) * ldc + j] = t1;
            C[(size_t)(i + 2) * ldc + j] = t2; C[(size_t)(i + 3) * ldc + j] = t3;
        }
    }
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j = j0;
        for (; j + 7 < j1; j += 8)
        {
            __m256d t0 = _mm256_loadu_pd(ci + j), t1 = _mm256_loadu_pd(ci + j + 4);
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                __m256d av = _mm256_set1_pd(ai[k]);
                const double *bk = B + (size_t)k * ldb + j;
                t0 = _mm256_fnmadd_pd(av, _mm256_loadu_pd(bk), t0);
                t1 = _mm256_fnmadd_pd(av, _mm256_loadu_pd(bk + 4), t1);
            }
            _mm256_storeu_pd(ci + j, t0); _mm256_storeu_pd(ci + j + 4, t1);
        }
        for (; j + 3 < j1; j += 4)
        {
            __m256d t0 = _mm256_loadu_pd(ci + j);
            _uint_t k;
            for (k = 0; k < klen; ++k)
                t0 = _mm256_fnmadd_pd(_mm256_set1_pd(ai[k]), _mm256_loadu_pd(B + (size_t)k * ldb + j), t0);
            _mm256_storeu_pd(ci + j, t0);
        }
        for (; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#elif defined(__SSE2__)
    for (; i + 1 < i1; i += 2)
    {
        _uint_t j = j0;
        for (; j + 7 < j1; j += 8)
        {
            double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc;
            __m128d t00 = _mm_loadu_pd(c0),     t01 = _mm_loadu_pd(c0 + 2);
            __m128d t02 = _mm_loadu_pd(c0 + 4), t03 = _mm_loadu_pd(c0 + 6);
            __m128d t10 = _mm_loadu_pd(c1),     t11 = _mm_loadu_pd(c1 + 2);
            __m128d t12 = _mm_loadu_pd(c1 + 4), t13 = _mm_loadu_pd(c1 + 6);
            const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda;
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                const double *bk = B + (size_t)k * ldb + j;
                __m128d b0 = _mm_loadu_pd(bk), b1 = _mm_loadu_pd(bk + 2);
                __m128d b2 = _mm_loadu_pd(bk + 4), b3 = _mm_loadu_pd(bk + 6);
                __m128d av0 = _mm_set1_pd(a0[k]), av1 = _mm_set1_pd(a1[k]);
                t00 = _mm_sub_pd(t00, _mm_mul_pd(av0, b0)); t01 = _mm_sub_pd(t01, _mm_mul_pd(av0, b1));
                t02 = _mm_sub_pd(t02, _mm_mul_pd(av0, b2)); t03 = _mm_sub_pd(t03, _mm_mul_pd(av0, b3));
                t10 = _mm_sub_pd(t10, _mm_mul_pd(av1, b0)); t11 = _mm_sub_pd(t11, _mm_mul_pd(av1, b1));
                t12 = _mm_sub_pd(t12, _mm_mul_pd(av1, b2)); t13 = _mm_sub_pd(t13, _mm_mul_pd(av1, b3));
            }
            _mm_storeu_pd(c0, t00); _mm_storeu_pd(c0 + 2, t01); _mm_storeu_pd(c0 + 4, t02); _mm_storeu_pd(c0 + 6, t03);
            _mm_storeu_pd(c1, t10); _mm_storeu_pd(c1 + 2, t11); _mm_storeu_pd(c1 + 4, t12); _mm_storeu_pd(c1 + 6, t13);
        }
        for (; j < j1; ++j)
        {
            double t0 = C[(size_t)i * ldc + j], t1 = C[(size_t)(i + 1) * ldc + j];
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                double bk = B[(size_t)k * ldb + j];
                t0 -= A[(size_t)i * lda + k] * bk;
                t1 -= A[(size_t)(i + 1) * lda + k] * bk;
            }
            C[(size_t)i * ldc + j] = t0; C[(size_t)(i + 1) * ldc + j] = t1;
        }
    }
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j;
        for (j = j0; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#else
    for (; i < i1; ++i)
    {
        double *ci = C + (size_t)i * ldc;
        const double *ai = A + (size_t)i * lda;
        _uint_t j;
        for (j = j0; j < j1; ++j)
        {
            double t = ci[j];
            _uint_t k;
            for (k = 0; k < klen; ++k) t -= ai[k] * B[(size_t)k * ldb + j];
            ci[j] = t;
        }
    }
#endif
}

/* ============================================================================
 * Free & Build Plan
 * ============================================================================ */

void nics_mf_free(NicsLUContext *ctx)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int i;
    if (!p) { ctx->mf_valid = 0; return; }
    for (i = 0; i < 256; ++i)
    {
        free(p->cb_stacks[i]);
        free(p->front_bufs[i]);
        free(p->solve_acc[i]);
        free(p->mwb_ws[i]);
        free(p->mwb_path[i]);
        free(p->cb_stacks32[i]);
        free(p->front_bufs32[i]);
        free(p->solve_acc32[i]);
    }
    free(p->r2s);
    free(p->sns);
    free(p->children);
    free(p->ch_sp_buf);
    free(p->cols_pool);
    free(p->rel_pool);
    free(p->scat_pool);
    free(p->lu_pool);
    free(p->spine_pool);
    free(p->subtrees);
    free(p->spine_order);
    free(p->solve_y);
    free(p->solve_spine_pos);
    free(p->solve_spine_rows);
    free(p->solve_sub_off);
    free(p->solve_sub_sns);
    free(p->lazy_spine_pool);
    free(p->dirty_sn);
    free(p->dirty_subs);
    free(p->lu_pool32);
    free(p->spine_pool32);
    free(p->lazy_spine_pool32);
    free(p->diag_inv32);
    free(p->solve_y32);
    free(p->ir_r);
    free(p->ir_dx);
    free(p->ir_b_save);
    free(p->ir_gmres_v);
    free(p->ir_gmres_z);
    free(p->ir_gmres_w);
    free(p->mf32_dscale_r);
    free(p->mf32_dscale_c);
    free(p);
    ctx->mf_plan = NULL;
    ctx->mf_valid = 0;
}

void nics_mf_invalidate_lazy_cb(NicsLUContext *ctx)
{
    NicsMFPlan *p;
    if (!ctx || !ctx->mf_plan || ctx->mf_is_complex || ctx->mf_is_ext) return;
    p = (NicsMFPlan *)ctx->mf_plan;
    p->lazy_cb_valid = 0;
    p->sub_cbs_valid = 0;
    p->lazy_cb32_valid = 0;
    p->sub_cbs32_valid = 0;
}

static void mf_mark_spine(NicsMFPlan *p, _uint_t s)
{
    while (s != NICS_EMPTY && !p->sns[s].is_spine)
    {
        p->sns[s].is_spine = 1;
        s = p->sns[s].parent;
    }
}

static void mf_compute_cb_stack_req(const NicsMFPlan *p, _uint_t s, size_t cur_used, size_t *max_req)
{
    const NicsMFSN *sn = &p->sns[s];
    size_t my_cb = (size_t)sn->m * sn->m_ld;
    size_t sum_ch = 0;
    _uint_t ci;
    if (my_cb + cur_used > *max_req) *max_req = my_cb + cur_used;
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        _uint_t ch = p->children[sn->ch_off + ci];
        size_t ch_cb = (size_t)p->sns[ch].m * p->sns[ch].m_ld;
        mf_compute_cb_stack_req(p, ch, cur_used + sum_ch, max_req);
        sum_ch += ch_cb;
    }
    if (sum_ch + my_cb + cur_used > *max_req) *max_req = sum_ch + my_cb + cur_used;
}

static void mf_tag_sub(NicsMFPlan *p, _uint_t s, int sid)
{
    _uint_t ci;
    p->sns[s].subtree_id = sid;
    for (ci = 0; ci < p->sns[s].nchild; ++ci)
        mf_tag_sub(p, p->children[p->sns[s].ch_off + ci], sid);
}

static int mf_build_finish(NicsLUContext *ctx, NicsMFPlan *p)
{
    _uint_t n = ctx->n, k, s;
    _uint_t *ch_cnt = NULL, *pos_map = NULL, *sc_cnt = NULL, *sc_off = NULL;
    _uint_t *b_r = NULL, *b_c = NULL;
    int *en_head = NULL, *en_next = NULL;
    size_t bnz;

    /* 3. Build supernodal elimination tree & child lists */
    ch_cnt = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
    if (!ch_cnt) goto FAIL;
    for (s = 0; s < p->nsn; ++s)
    {
        if (p->sns[s].m > 0)
        {
            _uint_t par = p->r2s[p->sns[s].cols[0]];
            p->sns[s].parent = par;
            ch_cnt[par]++;
        }
        else p->sns[s].parent = NICS_EMPTY;
    }
    {
        _uint_t tot_ch = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            p->sns[s].ch_off = tot_ch;
            tot_ch += ch_cnt[s];
            p->sns[s].nchild = 0;
        }
        p->children  = (_uint_t *)malloc((tot_ch ? tot_ch : 1) * sizeof(_uint_t));
        p->ch_sp_buf = (size_t *)malloc((tot_ch ? tot_ch : 1) * sizeof(size_t));
        if (!p->children || !p->ch_sp_buf) goto FAIL;
        for (s = 0; s < p->nsn; ++s)
        {
            _uint_t par = p->sns[s].parent;
            if (par != NICS_EMPTY)
                p->children[p->sns[par].ch_off + p->sns[par].nchild++] = s;
        }
    }

    /* 4. Precompute rel[q] maps */
    pos_map = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!pos_map) goto FAIL;
    for (k = 0; k < n; ++k) pos_map[k] = NICS_EMPTY;
    for (s = 0; s < p->nsn; ++s)
    {
        _uint_t par = p->sns[s].parent;
        _uint_t r, q;
        NicsMFSN *ps;
        if (par == NICS_EMPTY || p->sns[s].m == 0) continue;
        ps = &p->sns[par];
        for (r = 0; r < ps->bs; ++r) pos_map[ps->s0 + r] = r;
        for (q = 0; q < ps->m; ++q)  pos_map[ps->cols[q]] = ps->bs + q;
        for (q = 0; q < p->sns[s].m; ++q)
        {
            _uint_t rv = pos_map[p->sns[s].cols[q]];
            if (rv == NICS_EMPTY) goto FAIL;
            p->sns[s].rel[q] = rv;
        }
        for (r = 0; r < ps->bs; ++r) pos_map[ps->s0 + r] = NICS_EMPTY;
        for (q = 0; q < ps->m; ++q)  pos_map[ps->cols[q]] = NICS_EMPTY;
    }

    /* 5. Precompute direct scatter entries from A (b_step/b_map) into each supernode [D U; L 0] */
    bnz = (size_t)ctx->b_ap[n];
    sc_cnt  = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
    sc_off  = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
    en_head = (int *)malloc((size_t)p->nsn * sizeof(int));
    en_next = (int *)malloc((bnz ? bnz : 1) * sizeof(int));
    b_r     = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
    b_c     = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
    p->scat_pool = (NicsMFScat *)malloc((bnz ? bnz : 1) * sizeof(NicsMFScat));
    if (!sc_cnt || !sc_off || !en_head || !en_next || !b_r || !b_c || !p->scat_pool) goto FAIL;

    for (s = 0; s < p->nsn; ++s) en_head[s] = -1;
    for (k = 0; k < n; ++k)
    {
        _uint_t sr = p->r2s[k];
        size_t q;
        for (q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t c = ctx->b_step[q];
            _uint_t sc = p->r2s[c];
            _uint_t own = (sc >= sr) ? sr : sc;
            sc_cnt[own]++;
            b_r[q] = k;
            b_c[q] = c;
            en_next[q] = en_head[own];
            en_head[own] = (int)q;
        }
    }
    {
        size_t soff = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsMFSN *sn = &p->sns[s];
            _uint_t r, q;
            int e;
            sn->scats = p->scat_pool + soff;
            sn->nscat = 0;
            soff += sc_cnt[s];

            for (r = 0; r < sn->bs; ++r) pos_map[sn->s0 + r] = r;
            for (q = 0; q < sn->m; ++q)  pos_map[sn->cols[q]] = sn->bs + q;
            e = en_head[s];
            while (e >= 0)
            {
                _uint_t lr = pos_map[b_r[e]], lc = pos_map[b_c[e]];
                NicsMFScat *sc;
                if (lr == NICS_EMPTY || lc == NICS_EMPTY) goto FAIL;
                sc = &sn->scats[sn->nscat++];
                sc->ax_pos = ctx->b_map[e];
                sc->r = lr;
                sc->c = lc;
                e = en_next[e];
            }
            for (r = 0; r < sn->bs; ++r) pos_map[sn->s0 + r] = NICS_EMPTY;
            for (q = 0; q < sn->m; ++q)  pos_map[sn->cols[q]] = NICS_EMPTY;
        }
    }

    /* 6. Compute flops & partition into coarse lock-free subtrees + root spine */
    {
        double tot_fl = 0.0, sub_thresh;
        size_t lu_tot = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsMFSN *sn = &p->sns[s];
            double bs = (double)sn->bs, m = (double)sn->m;
            double sf = (2.0 / 3.0) * bs * bs * bs + 2.0 * bs * bs * m + 2.0 * bs * m * m;
            _uint_t ci;
            double cf = 0.0;
            sn->self_flops = sf;
            for (ci = 0; ci < sn->nchild; ++ci)
                cf += p->sns[p->children[sn->ch_off + ci]].sub_flops;
            sn->sub_flops = sf + cf;
            if (sn->parent == NICS_EMPTY) tot_fl += sn->sub_flops;

            lu_tot += (((size_t)sn->bs * sn->bs_ld + 3U) & ~3ULL);
            lu_tot += (((size_t)sn->bs * sn->m_ld  + 3U) & ~3ULL);
            lu_tot += (((size_t)sn->m  * sn->bs_ld + 3U) & ~3ULL);
        }

        sub_thresh = tot_fl * 0.45;
        if (sub_thresh < 4.0e6) sub_thresh = 4.0e6;
        for (s = 0; s < p->nsn; ++s)
        {
            if (p->sns[s].sub_flops >= sub_thresh || p->sns[s].self_flops >= 40.0e6)
                mf_mark_spine(p, s);
        }
        p->subtrees    = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        p->spine_order = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        if (!p->subtrees || !p->spine_order) goto FAIL;
        p->n_subtrees = 0;
        p->n_spine = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsMFSN *sn = &p->sns[s];
            if (sn->is_spine)
            {
                p->spine_order[p->n_spine++] = s;
            }
            else if (sn->parent == NICS_EMPTY || p->sns[sn->parent].is_spine)
            {
                int sid = (int)p->n_subtrees;
                p->subtrees[p->n_subtrees++] = s;
                mf_tag_sub(p, s, sid);
            }
        }
        for (s = 1; s < p->n_subtrees; ++s)
        {
            _uint_t key = p->subtrees[s];
            double kf = p->sns[key].sub_flops;
            _uint_t t = s;
            while (t > 0 && p->sns[p->subtrees[t - 1]].sub_flops < kf)
            {
                p->subtrees[t] = p->subtrees[t - 1];
                t--;
            }
            p->subtrees[t] = key;
        }

        {
            void *plu = NULL;
            size_t loff = 0;
            size_t sub_cb_tot = 0, sp_peak = 0, sp_cur = 0, top = 0;
            int lifo_ok = 1;
            if (posix_memalign(&plu, 32, (lu_tot ? lu_tot : 4) * sizeof(double)) != 0) goto FAIL;
            p->lu_pool = (double *)plu;
            p->lu_pool_sz = lu_tot;
            for (s = 0; s < p->nsn; ++s)
            {
                NicsMFSN *sn = &p->sns[s];
                size_t ds = (((size_t)sn->bs * sn->bs_ld + 3U) & ~3ULL);
                size_t us = (((size_t)sn->bs * sn->m_ld  + 3U) & ~3ULL);
                size_t ls = (((size_t)sn->m  * sn->bs_ld + 3U) & ~3ULL);
                sn->D = p->lu_pool + loff; loff += ds;
                sn->U = (sn->m > 0) ? (p->lu_pool + loff) : NULL; loff += us;
                sn->L = (sn->m > 0) ? (p->lu_pool + loff) : NULL; loff += ls;
                sn->spine_cb = NULL;
                sn->spine_cb_off = (size_t)-1;
            }
            for (s = 0; s < p->n_subtrees; ++s)
            {
                NicsMFSN *sn = &p->sns[p->subtrees[s]];
                if (sn->m > 0 && sn->parent != NICS_EMPTY)
                {
                    size_t cs = (((size_t)sn->m * sn->m_ld + 3U) & ~3ULL);
                    sn->spine_cb_off = sub_cb_tot;
                    sub_cb_tot += cs;
                }
            }
            if (p->n_spine > 0)
            {
                _uint_t *stk_sn = (_uint_t *)malloc((size_t)p->n_spine * sizeof(_uint_t));
                size_t *stk_off = (size_t *)malloc((size_t)p->n_spine * sizeof(size_t));
                if (!stk_sn || !stk_off) { free(stk_sn); free(stk_off); goto FAIL; }
                for (_uint_t i = 0; i < p->n_spine; ++i)
                {
                    _uint_t sid = p->spine_order[i];
                    NicsMFSN *sn = &p->sns[sid];
                    _uint_t ci;
                    for (ci = sn->nchild; ci > 0; --ci)
                    {
                        _uint_t ch = p->children[sn->ch_off + ci - 1];
                        if (p->sns[ch].is_spine && p->sns[ch].m > 0)
                        {
                            if (top > 0 && stk_sn[top - 1] == ch)
                            {
                                top--;
                                sp_cur = stk_off[top];
                            }
                            else
                            {
                                lifo_ok = 0;
                                break;
                            }
                        }
                    }
                    if (!lifo_ok) break;
                    if (sn->m > 0 && sn->parent != NICS_EMPTY)
                    {
                        size_t cs = (((size_t)sn->m * sn->m_ld + 3U) & ~3ULL);
                        sn->spine_cb_off = sub_cb_tot + sp_cur;
                        stk_sn[top] = sid;
                        stk_off[top] = sp_cur;
                        top++;
                        sp_cur += cs;
                        if (sp_cur > sp_peak) sp_peak = sp_cur;
                    }
                }
                if (!lifo_ok)
                {
                    sp_peak = 0;
                    for (_uint_t i = 0; i < p->n_spine; ++i)
                    {
                        NicsMFSN *sn = &p->sns[p->spine_order[i]];
                        if (sn->m > 0 && sn->parent != NICS_EMPTY)
                        {
                            size_t cs = (((size_t)sn->m * sn->m_ld + 3U) & ~3ULL);
                            sn->spine_cb_off = sub_cb_tot + sp_peak;
                            sp_peak += cs;
                        }
                    }
                }
                free(stk_sn);
                free(stk_off);
            }
            p->sub_cb_tot = sub_cb_tot;
            p->spine_pool_req = sub_cb_tot + sp_peak;
        }

        {
            size_t max_cb = 0, max_full_cb = 0, max_fd = 0;
            for (s = 0; s < p->n_subtrees; ++s)
                mf_compute_cb_stack_req(p, p->subtrees[s], 0, &max_cb);
            for (s = 0; s < p->nsn; ++s)
            {
                size_t F = (size_t)p->sns[s].bs + p->sns[s].m;
                size_t ld = (F + 3U) & ~3ULL;
                if (F * ld > max_fd) max_fd = F * ld;
                if (p->sns[s].parent == NICS_EMPTY)
                    mf_compute_cb_stack_req(p, s, 0, &max_full_cb);
            }
            p->max_sub_cb = max_cb + 16;
            p->max_full_cb = max_full_cb + 16;
            p->max_front_d = max_fd + 16;
        }
    }

    p->solve_y = (double *)malloc((size_t)n * sizeof(double));
    if (!p->solve_y) goto FAIL;

    ctx->mf_plan = p;
    ctx->mf_valid = 1;

    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off);
    free(b_r); free(b_c); free(en_head); free(en_next);
    return NICS_OK;

FAIL:
    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off);
    free(b_r); free(b_c); free(en_head); free(en_next);
    ctx->mf_plan = p;
    nics_mf_free(ctx);
    return -1;
}

int nics_mf_build_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel)
{
    _uint_t n, s;
    NicsMFPlan *p = NULL;
    size_t tot_cols;

    nics_mf_free(ctx);
    if (!ctx || !skel || ctx->is_complex || ctx->btf_active || ctx->n < 512)
        return NICS_OK;
    n = ctx->n;
    if (ctx->has_static_scale || ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;
    if (skel->tot_flops < 1.5e7)
        return NICS_OK;
    if (skel->nnz_l <= n || (skel->tot_flops / (2.0 * (double)(skel->nnz_l - n))) < 30.0)
        return NICS_OK;

    p = (NicsMFPlan *)calloc(1, sizeof(NicsMFPlan));
    if (!p) return NICS_OK;
    p->n = n;
    p->nsn = skel->nsn;
    p->r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    p->sns = (NicsMFSN *)calloc((size_t)p->nsn, sizeof(NicsMFSN));
    tot_cols = (size_t)skel->cols_off[skel->nsn];
    p->cols_pool = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
    p->rel_pool  = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
    if (!p->r2s || !p->sns || !p->cols_pool || !p->rel_pool)
    {
        ctx->mf_plan = p;
        nics_mf_free(ctx);
        return NICS_OK;
    }
    memcpy(p->r2s, skel->r2s, (size_t)n * sizeof(_uint_t));
    if (tot_cols > 0) memcpy(p->cols_pool, skel->cols_pool, tot_cols * sizeof(_uint_t));
    for (s = 0; s < p->nsn; ++s)
    {
        NicsMFSN *sn = &p->sns[s];
        sn->s0 = skel->s0[s];
        sn->bs = skel->bs[s];
        sn->m  = skel->m[s];
        sn->bs_ld = (sn->bs >= 4U) ? ((sn->bs + 3U) & ~3U) : sn->bs;
        sn->m_ld  = (sn->m  >= 4U) ? ((sn->m  + 3U) & ~3U) : sn->m;
        sn->subtree_id = -1;
        if (sn->m > 0)
        {
            sn->cols = p->cols_pool + skel->cols_off[s];
            sn->rel  = p->rel_pool + skel->cols_off[s];
        }
    }
    (void)mf_build_finish(ctx, p);
    return NICS_OK;
}

int nics_mf_build(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k, j, s, s0;
    _uint_t *lc_cnt = NULL, *lc_ap = NULL, *lc_ai = NULL, *cur = NULL;
    _uint_t *r2s = NULL;
    NicsMFSN *sns = NULL;
    NicsMFPlan *p = NULL;
    size_t lnz;

    nics_mf_free(ctx);

    /* Eligibility guards: real, flat CSR LU, no BTF border, no custom scaling/perturbation */
    if (ctx->is_complex || !ctx->use_flat_lu || ctx->btf_active || n < 512)
        return NICS_OK;
    if (ctx->stat[3] > 0.0 && ctx->stat[3] < 1.5e7)
        return NICS_OK;
    if (ctx->stat[3] > 0.0 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) < 30.0)
        return NICS_OK;
    if (ctx->has_static_scale || ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;

    /* 1. Build CSC of L (off-diagonal) & verify exact structural symmetry U == L^T */
    if (!ctx->sym_lu_exact_sym)
    {
        lc_cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        lc_ap  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
        cur    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!lc_cnt || !lc_ap || !cur) goto FAIL;

        for (k = 0; k < n; ++k)
            for (j = ctx->lu_l_ap[k]; j < ctx->lu_l_ap[k + 1]; ++j)
                lc_cnt[ctx->lu_l_ai[j]]++;
        lc_ap[0] = 0;
        for (j = 0; j < n; ++j) lc_ap[j + 1] = lc_ap[j] + lc_cnt[j];
        lnz = (size_t)lc_ap[n];
        lc_ai = (_uint_t *)malloc((lnz ? lnz : 1) * sizeof(_uint_t));
        if (!lc_ai) goto FAIL;
        memcpy(cur, lc_ap, (size_t)n * sizeof(_uint_t));
        for (k = 0; k < n; ++k)
            for (j = ctx->lu_l_ap[k]; j < ctx->lu_l_ap[k + 1]; ++j)
                lc_ai[cur[ctx->lu_l_ai[j]]++] = k;

        /* Verify strict symmetry (L row/col matches U row/col in ascending order) */
        for (j = 0; j < n; ++j)
        {
            _uint_t ul = ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j] - 1;
            _uint_t ll = lc_ap[j + 1] - lc_ap[j];
            _uint_t us = ctx->lu_u_ap[j] + 1;
            _uint_t ls = lc_ap[j];
            _uint_t q;
            if (ul != ll) goto FAIL;
            for (q = 0; q < ul; ++q)
                if (ctx->lu_u_ai[us + q] != lc_ai[ls + q]) goto FAIL;
        }
    }
    free(lc_cnt); free(lc_ap); free(lc_ai); free(cur);
    lc_cnt = lc_ap = lc_ai = cur = NULL;

    /* 2. Partition [0..n) into exact symmetric supernodes (min_bs = 1) */
    p = (NicsMFPlan *)calloc(1, sizeof(NicsMFPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (NicsMFSN *)calloc((size_t)n, sizeof(NicsMFSN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;

    {
        _uint_t nsn = 0;
        size_t tot_cols = 0;
        s0 = 0;
        while (s0 < n)
        {
            _uint_t s1 = s0 + 1;
            while (s1 < n)
            {
                _uint_t us0 = ctx->lu_u_ap[s1 - 1], ue0 = ctx->lu_u_ap[s1], ul0 = ue0 - us0;
                _uint_t us1 = ctx->lu_u_ap[s1],     ue1 = ctx->lu_u_ap[s1 + 1], ul1 = ue1 - us1;
                _uint_t q;
                int ok = (ul0 == ul1 + 1) && (ul1 >= 1) && (ctx->lu_u_ai[us0 + 1] == s1);
                if (ok)
                {
                    for (q = 0; q < ul1; ++q)
                        if (ctx->lu_u_ai[us0 + 1 + q] != ctx->lu_u_ai[us1 + q]) { ok = 0; break; }
                }
                if (ok) s1++; else break;
            }
            {
                NicsMFSN *sn = &sns[nsn];
                _uint_t last = s1 - 1;
                sn->s0 = s0;
                sn->bs = s1 - s0;
                sn->m  = ctx->lu_u_ap[last + 1] - ctx->lu_u_ap[last] - 1;
                sn->bs_ld = (sn->bs >= 4U) ? ((sn->bs + 3U) & ~3U) : sn->bs;
                sn->m_ld  = (sn->m  >= 4U) ? ((sn->m  + 3U) & ~3U) : sn->m;
                sn->subtree_id = -1;
                tot_cols += sn->m;
                for (k = s0; k < s1; ++k) r2s[k] = nsn;
                nsn++;
                s0 = s1;
            }
        }
        p->nsn = nsn;
        p->r2s = r2s;
        p->sns = sns;
        r2s = NULL; sns = NULL;

        /* Copy trailing column lists into one flat pool */
        p->cols_pool = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
        p->rel_pool  = (_uint_t *)malloc((tot_cols ? tot_cols : 1) * sizeof(_uint_t));
        if (!p->cols_pool || !p->rel_pool) goto FAIL;
        {
            size_t coff = 0;
            for (s = 0; s < p->nsn; ++s)
            {
                NicsMFSN *sn = &p->sns[s];
                _uint_t last = sn->s0 + sn->bs - 1;
                if (sn->m > 0)
                {
                    sn->cols = p->cols_pool + coff;
                    sn->rel  = p->rel_pool + coff;
                    memcpy(sn->cols, ctx->lu_u_ai + ctx->lu_u_ap[last] + 1, (size_t)sn->m * sizeof(_uint_t));
                    coff += sn->m;
                }
            }
        }
    }

    (void)mf_build_finish(ctx, p);
    return NICS_OK;

FAIL:
    free(lc_cnt); free(lc_ap); free(lc_ai); free(cur);
    free(r2s); free(sns);
    if (p)
    {
        ctx->mf_plan = p;
        nics_mf_free(ctx);
    }
    return NICS_OK; /* Non-fatal: simply stay on left-looking path */
}

/* ============================================================================
 * Factorize Single Supernode (Panel LU + Extract D,U,L + CB DGEMM)
 * ============================================================================ */

static int mf_ensure_worker_bufs(NicsMFPlan *p, int tid, size_t need_cb, size_t need_front)
{
    if (need_cb > p->cb_caps[tid])
    {
        void *np = NULL;
        free(p->cb_stacks[tid]);
        if (posix_memalign(&np, 32, need_cb * sizeof(double)) != 0)
        { p->cb_stacks[tid] = NULL; p->cb_caps[tid] = 0; return NICS_ERR_OOM; }
        p->cb_stacks[tid] = (double *)np;
        p->cb_caps[tid] = need_cb;
    }
    if (need_front > p->front_caps[tid])
    {
        void *np = NULL;
        free(p->front_bufs[tid]);
        if (posix_memalign(&np, 32, need_front * sizeof(double)) != 0)
        { p->front_bufs[tid] = NULL; p->front_caps[tid] = 0; return NICS_ERR_OOM; }
        p->front_bufs[tid] = (double *)np;
        p->front_caps[tid] = need_front;
    }
    return NICS_OK;
}

static int mf_panel_and_copy(
    NicsLUContext *ctx,
    NicsMFPlan *p,
    NicsMFSN *sn,
    double *M,
    _uint_t ld,
    const double *ax,
    int check_stab,
    _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, i, b0, b;
    double *diag_inv = ctx->diag_inv;
    const _uint_t PB = 32U;

    /* Blocked panel LU on [D | U; L] (CB is updated separately after panel) */
    for (b0 = 0; b0 < bs; b0 += PB)
    {
        _uint_t b1 = b0 + PB;
        if (b1 > bs) b1 = bs;
        for (b = b0; b < b1; ++b)
        {
            double piv = M[(size_t)b * ld + b];
            double inv, apiv = fabs(piv);
            if (check_stab)
            {
                double rmax = apiv;
                _uint_t c;
                for (c = b + 1; c < F; ++c)
                {
                    double av = fabs(M[(size_t)b * ld + c]);
                    if (av > rmax) rmax = av;
                }
                if (apiv == 0.0 || apiv < 1e-12 * rmax)
                {
                    *sing_row = ctx->row_perm[sn->s0 + b];
                    return NICS_ERR_NUM_SINGULAR;
                }
            }
            else if (apiv == 0.0)
            {
                *sing_row = ctx->row_perm[sn->s0 + b];
                return NICS_ERR_NUM_SINGULAR;
            }
            if (nics_is_bad_double(piv))
            {
                *sing_row = ctx->row_perm[sn->s0 + b];
                return NICS_ERR_ABNORMAL_VAL;
            }
            inv = 1.0 / piv;
            diag_inv[sn->s0 + b] = inv;
            {
                const double *u_row = M + (size_t)b * ld;
                _uint_t r;
                for (r = b + 1; r < F; ++r)
                {
                    double *mr = M + (size_t)r * ld;
                    double lval = mr[b] * inv;
                    mr[b] = lval;
                    if (lval != 0.0)
                    {
                        _uint_t c;
                        for (c = b + 1; c < b1; ++c)
                            mr[c] -= lval * u_row[c];
                    }
                }
            }
        }
        if (b1 < F)
        {
            for (b = b0; b < b1; ++b)
            {
                const double *u_b = M + (size_t)b * ld;
                _uint_t r;
                for (r = b + 1; r < b1; ++r)
                {
                    double lval = M[(size_t)r * ld + b];
                    double *u_r = M + (size_t)r * ld;
                    _uint_t c = b1;
                    if (lval == 0.0) continue;
#if defined(__AVX2__) && defined(__FMA__)
                    {
                        __m256d lv = _mm256_set1_pd(lval);
                        for (; c + 7 < F; c += 8)
                        {
                            __m256d v0 = _mm256_loadu_pd(u_r + c);
                            __m256d v1 = _mm256_loadu_pd(u_r + c + 4);
                            v0 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c), v0);
                            v1 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c + 4), v1);
                            _mm256_storeu_pd(u_r + c, v0);
                            _mm256_storeu_pd(u_r + c + 4, v1);
                        }
                    }
#elif defined(__SSE2__)
                    {
                        __m128d lv = _mm_set1_pd(lval);
                        for (; c + 3 < F; c += 4)
                        {
                            __m128d v0 = _mm_loadu_pd(u_r + c);
                            __m128d v1 = _mm_loadu_pd(u_r + c + 2);
                            v0 = _mm_sub_pd(v0, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c)));
                            v1 = _mm_sub_pd(v1, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c + 2)));
                            _mm_storeu_pd(u_r + c, v0);
                            _mm_storeu_pd(u_r + c + 2, v1);
                        }
                    }
#endif
                    for (; c < F; ++c) u_r[c] -= lval * u_b[c];
                }
            }
            /* Only update trailing rows/cols inside [b1..bs) if more panels remain;
             * for CB [bs..F) x [bs..F), defer full DGEMM so spine nodes can parallelize it! */
            if (b1 < bs)
            {
                mf_dgemm_sub(M + (size_t)b1 * ld + b1, ld,
                             M + (size_t)b1 * ld + b0, ld,
                             M + (size_t)b0 * ld + b1, ld,
                             0, F - b1, 0, F - b1, b1 - b0);
            }
        }
    }

    /* Copy permanent compact D, U, L out of front M */
    for (i = 0; i < bs; ++i)
        memcpy(sn->D + (size_t)i * sn->bs_ld, M + (size_t)i * ld, (size_t)bs * sizeof(double));
    if (m > 0)
    {
        for (i = 0; i < bs; ++i)
            memcpy(sn->U + (size_t)i * sn->m_ld, M + (size_t)i * ld + bs, (size_t)m * sizeof(double));
        for (i = 0; i < m; ++i)
            memcpy(sn->L + (size_t)i * sn->bs_ld, M + (size_t)(bs + i) * ld, (size_t)bs * sizeof(double));
    }
    (void)p; (void)ax;
    return NICS_OK;
}

/* Recursively factorize a non-spine subtree using worker-private LIFO CB stack.
 * Writes this node's CB of size (m * m_ld) starting at cb_stack[sp] and returns new sp. */
static inline void mf_extend_add_rows(
    double * __restrict M, _uint_t ld, const double * __restrict cb, _uint_t cld,
    const _uint_t * __restrict rel, _uint_t cm, _uint_t r0, _uint_t r1);

static int mf_run_subtree(
    NicsLUContext *ctx,
    NicsMFPlan *p,
    _uint_t s,
    int tid,
    const double *ax,
    int check_stab,
    size_t sp_in,
    size_t *sp_out)
{
    NicsMFSN *sn = &p->sns[s];
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = (F + 3U) & ~3U;
    _uint_t ci, i;
    size_t *ch_sp_ptr = p->ch_sp_buf + sn->ch_off;
    size_t sp = sp_in;
    double *cb_stack = p->cb_stacks[tid];
    double *M = p->front_bufs[tid];
    int rc;

    /* 1. Recurse on children (all CBs pushed on worker's private L2-hot stack) */
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        _uint_t ch = p->children[sn->ch_off + ci];
        ch_sp_ptr[ci] = sp;
        rc = mf_run_subtree(ctx, p, ch, tid, ax, check_stab, sp, &sp);
        if (rc != NICS_OK) return rc;
    }

    /* 2. Zero front & scatter A */
    memset(M, 0, (size_t)F * ld * sizeof(double));
    for (i = 0; i < sn->nscat; ++i)
    {
        const NicsMFScat *sc = &sn->scats[i];
        M[(size_t)sc->r * ld + sc->c] = ax[sc->ax_pos];
    }

    /* 3. Extend-Add children CBs into front M (AVX2/AVX-512 contiguous runs) */
    for (ci = 0; ci < sn->nchild; ++ci)
    {
        const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        const double *cb = cb_stack + ch_sp_ptr[ci];
        mf_extend_add_rows(M, ld, cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
    }

    /* 4. Factorize panel [D U; L] and copy to permanent storage */
    rc = mf_panel_and_copy(ctx, p, sn, M, ld, ax, check_stab, &p->par_sing_row);
    if (rc != NICS_OK) return rc;

    /* 5. Update last-panel CB [bs..F) x [bs..F) & push CB to stack */
    if (m > 0)
    {
        _uint_t PB = 32U;
        _uint_t last_b0 = (bs > 0) ? (((bs - 1U) / PB) * PB) : 0;
        _uint_t klen = bs - last_b0;
        double *cb_out;
        mf_dgemm_sub(M + (size_t)bs * ld + bs, ld,
                     M + (size_t)bs * ld + last_b0, ld,
                     M + (size_t)last_b0 * ld + bs, ld,
                     0, m, 0, m, klen);
        cb_out = cb_stack + sp_in;
        for (i = 0; i < m; ++i)
            memcpy(cb_out + (size_t)i * sn->m_ld, M + (size_t)(bs + i) * ld + bs, (size_t)m * sizeof(double));
        *sp_out = sp_in + (size_t)m * sn->m_ld;
    }
    else
    {
        *sp_out = sp_in;
    }
    return NICS_OK;
}

/* Note: allocate spine_cb for direct-child subtree roots of spine nodes! */
static inline void mf_barrier_wait(NicsMFPlan *p, int n_act, int *my_gen)
{
    nics_fast_barrier_wait(&p->par_barrier_cnt, &p->par_barrier_gen, &p->par_barrier_waiters, n_act);
    (*my_gen)++;
}

/* Ensure direct-child subtree roots of spine nodes have a spine_cb slot! */
static int mf_ensure_subtree_cbs(NicsMFPlan *p)
{
    _uint_t s;
    if (p->alloc_threads) return NICS_OK;
    if (p->spine_pool_req > 0)
    {
        void *np = NULL;
        if (posix_memalign(&np, 64, p->spine_pool_req * sizeof(double)) != 0)
            return NICS_ERR_OOM;
        p->spine_pool = (double *)np;
        p->spine_pool_sz = p->spine_pool_req;
        for (s = 0; s < p->nsn; ++s)
        {
            size_t off = p->sns[s].spine_cb_off;
            p->sns[s].spine_cb = (off != (size_t)-1) ? (p->spine_pool + off) : NULL;
        }
    }
    p->alloc_threads = 1;
    return NICS_OK;
}

/* ============================================================================
 * Public Entry Points: Serial & Parallel Multifrontal Factorize + Solve
 * ============================================================================ */

int nics_mf_factor_serial(NicsLUContext *ctx, const _double_t *ax)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    _uint_t i;
    int rc;
    int check_stab = ctx->par_check_piv_stab;
    if (!p) return NICS_ERR_NOT_ANALYZED;

    rc = mf_ensure_worker_bufs(p, 0, p->max_full_cb, p->max_front_d);
    if (rc != NICS_OK) return rc;

    p->par_ax = ax;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;

    /* Run full elimination forest on worker 0's L2-hot LIFO stack with AVX-512/AVX2 extend-add */
    for (i = 0; i < p->nsn; ++i)
    {
        if (p->sns[i].parent == NICS_EMPTY)
        {
            size_t sp_out = 0;
            rc = mf_run_subtree(ctx, p, i, 0, ax, check_stab, 0, &sp_out);
            if (rc != NICS_OK) { ctx->stat[18] = (double)p->par_sing_row; return rc; }
        }
    }

    p->sub_cbs_valid = 0;
    p->lazy_cb_valid = 0;
    p->sub_cbs32_valid = 0;
    p->lazy_cb32_valid = 0;
    ctx->total_factor_flops = (p->total_flops > 0.0) ? p->total_flops : ctx->stat[3];
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

/* Vectorized extend-add over rows [r0..r1) of child contribution block cb (cm x cld) into front M (ld).
 * Detects contiguous runs in rel[j] so dense supernodal overlaps run at full AVX2 speed.
 * Safe to parallelize over r because rel[r] is strictly injective (distinct destination rows!). */
#if defined(NICS_MF_CAN_AVX512)
__attribute__((target("avx512f,fma")))
static void mf_trsm_u12_avx512(
    double * __restrict M,
    _uint_t ld,
    _uint_t b0,
    _uint_t b1,
    _uint_t c0,
    _uint_t c1)
{
    _uint_t b, r;
    for (b = b0; b < b1; ++b)
    {
        const double * __restrict u_b = M + (size_t)b * ld;
        for (r = b + 1; r < b1; ++r)
        {
            double lval = M[(size_t)r * ld + b];
            double * __restrict u_r = M + (size_t)r * ld;
            _uint_t c = c0;
            __m512d lv;
            if (lval == 0.0) continue;
            lv = _mm512_set1_pd(lval);
            for (; c + 15 < c1; c += 16)
            {
                __m512d v0 = _mm512_loadu_pd(u_r + c);
                __m512d v1 = _mm512_loadu_pd(u_r + c + 8);
                v0 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c), v0);
                v1 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c + 8), v1);
                _mm512_storeu_pd(u_r + c, v0);
                _mm512_storeu_pd(u_r + c + 8, v1);
            }
            for (; c + 7 < c1; c += 8)
            {
                __m512d v0 = _mm512_loadu_pd(u_r + c);
                v0 = _mm512_fnmadd_pd(lv, _mm512_loadu_pd(u_b + c), v0);
                _mm512_storeu_pd(u_r + c, v0);
            }
            if (c < c1)
            {
                _uint_t rem = c1 - c;
                __mmask8 mk = (__mmask8)((1U << rem) - 1U);
                __m512d v0 = _mm512_maskz_loadu_pd(mk, u_r + c);
                v0 = _mm512_fnmadd_pd(lv, _mm512_maskz_loadu_pd(mk, u_b + c), v0);
                _mm512_mask_storeu_pd(u_r + c, mk, v0);
            }
        }
    }
}

__attribute__((target("avx512f")))
static void mf_extend_add_rows_avx512(
    double * __restrict M,
    _uint_t ld,
    const double * __restrict cb,
    _uint_t cld,
    const _uint_t * __restrict rel,
    _uint_t cm,
    _uint_t r0,
    _uint_t r1)
{
    _uint_t r, j;
    for (r = r0; r < r1; ++r)
    {
        double * __restrict dst = M + (size_t)rel[r] * ld;
        const double * __restrict src = cb + (size_t)r * cld;
        j = 0;
        while (j + 7 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 7] == q + 7)
            {
                __m512d dv = _mm512_loadu_pd(dst + q);
                __m512d sv = _mm512_loadu_pd(src + j);
                _mm512_storeu_pd(dst + q, _mm512_add_pd(dv, sv));
                j += 8;
            }
            else if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        while (j + 3 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}
#endif

static inline void mf_extend_add_rows(
    double * __restrict M,
    _uint_t ld,
    const double * __restrict cb,
    _uint_t cld,
    const _uint_t * __restrict rel,
    _uint_t cm,
    _uint_t r0,
    _uint_t r1)
{
    _uint_t r, j;
#if defined(NICS_MF_CAN_AVX512)
    if (mf_use_avx512f() && cm >= 8U)
    {
        mf_extend_add_rows_avx512(M, ld, cb, cld, rel, cm, r0, r1);
        return;
    }
#endif
    for (r = r0; r < r1; ++r)
    {
        double * __restrict dst = M + (size_t)rel[r] * ld;
        const double * __restrict src = cb + (size_t)r * cld;
        j = 0;
#if defined(__AVX2__)
        while (j + 3 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 3] == q + 3)
            {
                __m256d dv = _mm256_loadu_pd(dst + q);
                __m256d sv = _mm256_loadu_pd(src + j);
                _mm256_storeu_pd(dst + q, _mm256_add_pd(dv, sv));
                j += 4;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
#elif defined(__SSE2__)
        while (j + 1 < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 1] == q + 1)
            {
                __m128d dv = _mm_loadu_pd(dst + q);
                __m128d sv = _mm_loadu_pd(src + j);
                _mm_storeu_pd(dst + q, _mm_add_pd(dv, sv));
                j += 2;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
#endif
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}

static inline void mf_record_err(NicsMFPlan *p, int ep, int rc, int has_sr, _uint_t sr)
{
    int exp = NICS_OK;
    if (__atomic_compare_exchange_n(&p->par_err_slot[ep], &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) && has_sr)
        p->par_sing_row = sr;
}

static inline void mf_merge_err(NicsMFPlan *p)
{
    if (p->par_error == NICS_OK)
    {
        if (p->par_err_slot[0] != NICS_OK) p->par_error = p->par_err_slot[0];
        else if (p->par_err_slot[1] != NICS_OK) p->par_error = p->par_err_slot[1];
    }
}

void nics_mf_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int n_act = ctx->workers_active;
    int my_gen = 0;
    int ep = 0;
    int check_stab = ctx->par_check_piv_stab;
    const double *ax = p->par_ax;
    _uint_t i;

    if (mf_ensure_worker_bufs(p, tid, p->max_sub_cb, p->max_front_d) != NICS_OK)
        mf_record_err(p, ep, NICS_ERR_OOM, 0, 0);
    mf_barrier_wait(p, n_act, &my_gen);
    if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
    ep ^= 1;

    int pmode = p->par_partial_mode;
    int skip_clean_subs = (pmode == 2 || pmode == 3 || (pmode == 1 && p->sub_cbs_valid));
    int use_lazy_cb = (pmode == 1 || pmode == 2);
    int sub_limit = skip_clean_subs ? (int)p->n_dirty_subs : (int)p->n_subtrees;

    /* Phase 1: Lock-free coarse LPT subtrees (ZERO mutexes, L2-hot CB stacks!) */
    for (;;)
    {
        int idx;
        _uint_t s;
        NicsMFSN *sn;
        size_t sp_out = 0;
        int rc;
        if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_RELAXED) != NICS_OK) break;
        idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        if (idx >= sub_limit) break;
        s = skip_clean_subs ? p->dirty_subs[idx] : p->subtrees[idx];
        sn = &p->sns[s];
        rc = mf_run_subtree(ctx, p, s, tid, ax, check_stab, 0, &sp_out);
        if (rc != NICS_OK)
        {
            mf_record_err(p, ep, rc, 0, 0);
            break;
        }
        if (sn->m > 0 && sn->spine_cb)
            memcpy(sn->spine_cb, p->cb_stacks[tid], (size_t)sn->m * sn->m_ld * sizeof(double));
    }

    /* Phase 2: Collaborative spine supernodes — batch small spines on tid 0 with zero barriers! */
    if (p->n_spine > 0)
    {
        int synced = 1;
        mf_barrier_wait(p, n_act, &my_gen);
        if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;
        for (i = 0; i < p->n_spine; ++i)
        {
            _uint_t s = p->spine_order[i];
            NicsMFSN *sn = &p->sns[s];
            if (pmode == 2 && !p->dirty_sn[s]) continue;
            _uint_t bs = sn->bs, m = sn->m, F = bs + m;
            _uint_t ld = (F + 3U) & ~3U;
            double *M = p->front_bufs[0];
            double *dst_cb = use_lazy_cb ? sn->lazy_cb : sn->spine_cb;
            const _uint_t PB = 32U;
            _uint_t b0;
            int is_par = (sn->self_flops >= 2.0e6 && F >= 128U && n_act > 1);

            if (!is_par)
            {
                if (tid == 0 && __atomic_load_n(&p->par_err_slot[ep], __ATOMIC_RELAXED) == NICS_OK)
                {
                    _uint_t ci, r;
                    int rc;
                    memset(M, 0, (size_t)F * ld * sizeof(double));
                    for (r = 0; r < sn->nscat; ++r)
                    {
                        const NicsMFScat *sc = &sn->scats[r];
                        M[(size_t)sc->r * ld + sc->c] = ax[sc->ax_pos];
                    }
                    for (ci = 0; ci < sn->nchild; ++ci)
                    {
                        const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                        const double *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb : ch->spine_cb;
                        mf_extend_add_rows(M, ld, ch_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
                    }
                    rc = mf_panel_and_copy(ctx, p, sn, M, ld, ax, check_stab, &p->par_sing_row);
                    if (rc != NICS_OK)
                        mf_record_err(p, ep, rc, 0, 0);
                    else if (m > 0 && dst_cb)
                    {
                        _uint_t last_b0 = (bs > 0) ? (((bs - 1U) / 32U) * 32U) : 0;
                        mf_dgemm_sub(M + (size_t)bs * ld + bs, ld,
                                     M + (size_t)bs * ld + last_b0, ld,
                                     M + (size_t)last_b0 * ld + bs, ld,
                                     0, m, 0, m, bs - last_b0);
                        for (r = 0; r < m; ++r)
                            memcpy(dst_cb + (size_t)r * sn->m_ld, M + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
                    }
                }
                synced = 0;
                continue;
            }

            if (!synced)
            {
                mf_barrier_wait(p, n_act, &my_gen);
                if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
                ep ^= 1;
            }

        /* 1. Parallel zero of front M */
        {
            _uint_t z0 = ((_uint_t)tid * F) / (_uint_t)n_act;
            _uint_t z1 = ((_uint_t)(tid + 1) * F) / (_uint_t)n_act;
            if (z0 < z1)
                memset(M + (size_t)z0 * ld, 0, (size_t)(z1 - z0) * ld * sizeof(double));
        }
        mf_barrier_wait(p, n_act, &my_gen);

        /* 2. Scatter original A entries on thread 0 (tiny) */
        if (tid == 0)
        {
            _uint_t r;
            for (r = 0; r < sn->nscat; ++r)
            {
                const NicsMFScat *sc = &sn->scats[r];
                M[(size_t)sc->r * ld + sc->c] = ax[sc->ax_pos];
            }
            p->shared_M = M;
            p->shared_ld = ld;
        }
        /* Wait for scatter (only if nscat > 0 and multiple threads; keep barrier so scatter never races extend-add!) */
        mf_barrier_wait(p, n_act, &my_gen);

        /* 3. Parallel AVX2-run extend-add of EVERY child CB into M (race-free: barrier per large child!) */
        {
            _uint_t ci;
            for (ci = 0; ci < sn->nchild; ++ci)
            {
                const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                const double *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb : ch->spine_cb;
                _uint_t cm = ch->m;
                if (cm >= 32U)
                {
                    _uint_t r0 = ((_uint_t)tid * cm) / (_uint_t)n_act;
                    _uint_t r1 = ((_uint_t)(tid + 1) * cm) / (_uint_t)n_act;
                    if (r0 < r1)
                        mf_extend_add_rows(M, ld, ch_cb, ch->m_ld, ch->rel, cm, r0, r1);
                    mf_barrier_wait(p, n_act, &my_gen);
                }
            }
            if (tid == 0)
            {
                for (ci = 0; ci < sn->nchild; ++ci)
                {
                    const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                    if (ch->m < 32U && ch->m > 0)
                    {
                        const double *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb : ch->spine_cb;
                        mf_extend_add_rows(M, ld, ch_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
                    }
                }
            }
        }

        /* Parallel DGETRF-style blocked panel LU across ALL active threads:
         *   1. tid==0 factors ONLY the tiny diagonal block D11 [b0..b1) x [b0..b1).
         *   2. ALL threads solve L21 [b1..F, b0..b1) AND U12 [b0..b1, b1..F) in ONE
         *      barrier-free step (disjoint writes!).
         *   3. ALL threads execute AVX-512F/AVX2 DGEMM on [b1..F) x [b1..F). */
        for (b0 = 0; b0 < bs; b0 += PB)
        {
            _uint_t b1 = b0 + PB;
            if (b1 > bs) b1 = bs;

            /* Ensure assembly / previous panel DGEMM is complete before thread 0 factors D11 */
            mf_barrier_wait(p, n_act, &my_gen);

            if (tid == 0)
            {
                double *diag_inv = ctx->diag_inv;
                _uint_t b;
                for (b = b0; b < b1; ++b)
                {
                    double piv = M[(size_t)b * ld + b];
                    double apiv = fabs(piv), inv;
                    if (check_stab)
                    {
                        double rmax = apiv;
                        _uint_t c;
                        for (c = b + 1; c < b1; ++c)
                        {
                            double av = fabs(M[(size_t)b * ld + c]);
                            if (av > rmax) rmax = av;
                        }
                        if (apiv == 0.0 || apiv < 1e-12 * rmax)
                        {
                            mf_record_err(p, ep, NICS_ERR_NUM_SINGULAR, 1, ctx->row_perm[sn->s0 + b]);
                            break;
                        }
                    }
                    else if (apiv == 0.0)
                    {
                        mf_record_err(p, ep, NICS_ERR_NUM_SINGULAR, 1, ctx->row_perm[sn->s0 + b]);
                        break;
                    }
                    if (nics_is_bad_double(piv))
                    {
                        mf_record_err(p, ep, NICS_ERR_ABNORMAL_VAL, 1, ctx->row_perm[sn->s0 + b]);
                        break;
                    }
                    inv = 1.0 / piv;
                    diag_inv[sn->s0 + b] = inv;
                    {
                        const double *u_row = M + (size_t)b * ld;
                        _uint_t r;
                        for (r = b + 1; r < b1; ++r)
                        {
                            double *mr = M + (size_t)r * ld;
                            double lval = mr[b] * inv;
                            mr[b] = lval;
                            if (lval != 0.0)
                            {
                                _uint_t c;
                                for (c = b + 1; c < b1; ++c)
                                    mr[c] -= lval * u_row[c];
                            }
                        }
                    }
                }
            }

            mf_barrier_wait(p, n_act, &my_gen);
            if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
            ep ^= 1;

            if (b1 < F)
            {
                _uint_t ncol = F - b1;
                const double *diag_inv = ctx->diag_inv;
                /* 2a. Parallel L21 solve: M[r, b0..b1) *= U11^{-1} (disjoint rows per thread!) */
                {
                    _uint_t r0 = b1 + ((_uint_t)tid * ncol) / (_uint_t)n_act;
                    _uint_t r1 = b1 + ((_uint_t)(tid + 1) * ncol) / (_uint_t)n_act;
                    _uint_t r, b;
                    for (r = r0; r < r1; ++r)
                    {
                        double *mr = M + (size_t)r * ld;
                        for (b = b0; b < b1; ++b)
                        {
                            double lval = mr[b] * diag_inv[sn->s0 + b];
                            mr[b] = lval;
                            if (lval != 0.0)
                            {
                                const double *u_row = M + (size_t)b * ld;
                                _uint_t c;
                                for (c = b + 1; c < b1; ++c)
                                    mr[c] -= lval * u_row[c];
                            }
                        }
                    }
                }
                /* 2b. Parallel U12 solve: M[b0..b1, c0..c1) = L11^{-1} * M[b0..b1, c0..c1) (disjoint cols!) */
                {
                    _uint_t nblk16 = (ncol + 15U) / 16U;
                    _uint_t c0 = b1 + (((_uint_t)tid * nblk16) / (_uint_t)n_act) * 16U;
                    _uint_t c1 = b1 + (((_uint_t)(tid + 1) * nblk16) / (_uint_t)n_act) * 16U;
                    if (c0 > F) c0 = F;
                    if (c1 > F) c1 = F;
                    if (c0 < c1)
                    {
#if defined(NICS_MF_CAN_AVX512)
                        if (mf_use_avx512f())
                            mf_trsm_u12_avx512(M, ld, b0, b1, c0, c1);
                        else
#endif
                        {
                            _uint_t b, r;
                            for (b = b0; b < b1; ++b)
                            {
                                const double *u_b = M + (size_t)b * ld;
                                for (r = b + 1; r < b1; ++r)
                                {
                                    double lval = M[(size_t)r * ld + b];
                                    double *u_r = M + (size_t)r * ld;
                                    _uint_t c = c0;
                                    if (lval == 0.0) continue;
#if defined(__AVX2__) && defined(__FMA__)
                                    {
                                        __m256d lv = _mm256_set1_pd(lval);
                                        for (; c + 7 < c1; c += 8)
                                        {
                                            __m256d v0 = _mm256_loadu_pd(u_r + c);
                                            __m256d v1 = _mm256_loadu_pd(u_r + c + 4);
                                            v0 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c), v0);
                                            v1 = _mm256_fnmadd_pd(lv, _mm256_loadu_pd(u_b + c + 4), v1);
                                            _mm256_storeu_pd(u_r + c, v0);
                                            _mm256_storeu_pd(u_r + c + 4, v1);
                                        }
                                    }
#elif defined(__SSE2__)
                                    {
                                        __m128d lv = _mm_set1_pd(lval);
                                        for (; c + 3 < c1; c += 4)
                                        {
                                            __m128d v0 = _mm_loadu_pd(u_r + c);
                                            __m128d v1 = _mm_loadu_pd(u_r + c + 2);
                                            v0 = _mm_sub_pd(v0, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c)));
                                            v1 = _mm_sub_pd(v1, _mm_mul_pd(lv, _mm_loadu_pd(u_b + c + 2)));
                                            _mm_storeu_pd(u_r + c, v0);
                                            _mm_storeu_pd(u_r + c + 2, v1);
                                        }
                                    }
#endif
                                    for (; c < c1; ++c) u_r[c] -= lval * u_b[c];
                                }
                            }
                        }
                        if (check_stab)
                        {
                            _uint_t b, c;
                            for (b = b0; b < b1; ++b)
                            {
                                double apiv = fabs(M[(size_t)b * ld + b]);
                                double thr = apiv * 1e12;
                                const double *u_b = M + (size_t)b * ld;
                                for (c = c0; c < c1; ++c)
                                {
                                    if (fabs(u_b[c]) > thr)
                                    {
                                        mf_record_err(p, ep, NICS_ERR_NUM_SINGULAR, 1, ctx->row_perm[sn->s0 + b]);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                mf_barrier_wait(p, n_act, &my_gen);
                if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
                ep ^= 1;

                /* Parallel DGEMM: split rows [b1..F) in chunks of 6 (matches AVX-512F 6x24 micro-kernel!) */
                {
                    _uint_t nrow = F - b1;
                    _uint_t blk = 4U;
#if defined(NICS_MF_CAN_AVX512)
                    if (mf_use_avx512f()) blk = 6U;
#endif
                    _uint_t nblk = (nrow + blk - 1U) / blk;
                    _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)n_act) * blk;
                    _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)n_act) * blk;
                    if (r0 > nrow) r0 = nrow;
                    if (r1 > nrow) r1 = nrow;
                    if (r0 < r1)
                    {
                        mf_dgemm_sub(M + (size_t)b1 * ld + b1, ld,
                                     M + (size_t)b1 * ld + b0, ld,
                                     M + (size_t)b0 * ld + b1, ld,
                                     r0, r1, 0, ncol, b1 - b0);
                        /* If last panel, immediately copy this thread's CB slice into dst_cb! */
                        if (b1 == bs && m > 0 && dst_cb)
                        {
                            _uint_t r;
                            for (r = r0; r < r1; ++r)
                                memcpy(dst_cb + (size_t)r * sn->m_ld, M + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
                        }
                    }
                }
            }
        }

        /* Parallel extraction of permanent D, U, L after final panel completes */
        mf_barrier_wait(p, n_act, &my_gen);
        if (__atomic_load_n(&p->par_err_slot[0], __ATOMIC_ACQUIRE) != NICS_OK ||
            __atomic_load_n(&p->par_err_slot[1], __ATOMIC_ACQUIRE) != NICS_OK) break;
        {
            _uint_t r;
            if (tid == 0)
            {
                for (r = 0; r < bs; ++r)
                    memcpy(sn->D + (size_t)r * sn->bs_ld, M + (size_t)r * ld, (size_t)bs * sizeof(double));
            }
            if (m > 0)
            {
                _uint_t u0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
                _uint_t u1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
                _uint_t l0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                _uint_t l1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                for (r = u0; r < u1; ++r)
                    memcpy(sn->U + (size_t)r * sn->m_ld, M + (size_t)r * ld + bs, (size_t)m * sizeof(double));
                for (r = l0; r < l1; ++r)
                    memcpy(sn->L + (size_t)r * sn->bs_ld, M + (size_t)(bs + r) * ld, (size_t)bs * sizeof(double));
            }
        }
            mf_barrier_wait(p, n_act, &my_gen);
            synced = 1;
        }
    }
}

void nics_mf_partial_worker_entry(NicsLUContext *ctx, int tid)
{
    nics_mf_worker_entry(ctx, tid);
}

int nics_mf_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int rc;
    if (!p) return NICS_ERR_NOT_ANALYZED;
    rc = mf_ensure_subtree_cbs(p);
    if (rc != NICS_OK) return rc;

    p->par_partial_mode = 0;
    p->par_ax = ax;
    p->par_next_sub = 0;
    p->par_barrier_cnt = 0;
    p->par_barrier_gen = 0;
    p->par_barrier_waiters = 0;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;
    ctx->active_threads = threads;

    nics_parallel_dispatch(ctx, NICS_JOB_MF_REAL);
    mf_merge_err(p);
    if (p->par_error != NICS_OK)
    {
        p->sub_cbs_valid = 0;
        p->lazy_cb_valid = 0;
        p->sub_cbs32_valid = 0;
        p->lazy_cb32_valid = 0;
        ctx->stat[18] = (double)p->par_sing_row;
        return p->par_error;
    }

    p->sub_cbs_valid = 1;
    p->lazy_cb_valid = 0;
    p->sub_cbs32_valid = 0;
    p->lazy_cb32_valid = 0;
    ctx->total_factor_flops = (p->total_flops > 0.0) ? p->total_flops : ctx->stat[3];
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

static int mf32_factor_partial_real(
    NicsLUContext *ctx,
    const _double_t *ax,
    int threads,
    const _uint_t *chg_rows,
    _uint_t n_chg_rows,
    const _uint_t *chg_cols,
    _uint_t n_chg_cols,
    int *did_partial);

int nics_mf_factor_partial_real(
    NicsLUContext *ctx,
    const _double_t *ax,
    int threads,
    const _uint_t *chg_rows,
    _uint_t n_chg_rows,
    const _uint_t *chg_cols,
    _uint_t n_chg_cols,
    int *did_partial)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t i, nd = 0;
    double dirty_fl = 0.0, total_fl = 0.0;
    double dirty_sub_fl = 0.0, total_sub_fl = 0.0;
    double dirty_sp_fl = 0.0, total_sp_fl = 0.0;
    int mode = 0;
    int rc, use_t;

    if (did_partial) *did_partial = 0;
    if (!p || ctx->mf_is_complex || ctx->mf_is_ext || p->n_subtrees == 0 || p->nsn == 0)
        return NICS_OK;
    if (ctx->mf32_active && p->lu_pool32)
        return mf32_factor_partial_real(ctx, ax, threads, chg_rows, n_chg_rows, chg_cols, n_chg_cols, did_partial);
    if (!ctx->row_inv || !ctx->col_to_step)
        return NICS_OK;

    if (!p->dirty_sn)
    {
        p->dirty_sn = (uint8_t *)calloc((size_t)p->nsn, sizeof(uint8_t));
        if (!p->dirty_sn) return NICS_OK;
    }
    if (!p->dirty_subs)
    {
        p->dirty_subs = (_uint_t *)malloc((size_t)p->n_subtrees * sizeof(_uint_t));
        if (!p->dirty_subs) return NICS_OK;
    }

    memset(p->dirty_sn, 0, (size_t)p->nsn * sizeof(uint8_t));
    for (i = 0; i < n_chg_rows; ++i)
    {
        _uint_t s = p->r2s[ctx->row_inv[chg_rows[i]]];
        while (s != NICS_EMPTY && !p->dirty_sn[s])
        {
            p->dirty_sn[s] = 1;
            s = p->sns[s].parent;
        }
    }
    for (i = 0; i < n_chg_cols; ++i)
    {
        _uint_t s = p->r2s[ctx->col_to_step[chg_cols[i]]];
        while (s != NICS_EMPTY && !p->dirty_sn[s])
        {
            p->dirty_sn[s] = 1;
            s = p->sns[s].parent;
        }
    }

    for (i = 0; i < p->nsn; ++i)
    {
        const NicsMFSN *sn = &p->sns[i];
        double fl = sn->self_flops;
        total_fl += fl;
        if (p->dirty_sn[i]) dirty_fl += fl;
        if (sn->is_spine)
        {
            total_sp_fl += fl;
            if (p->dirty_sn[i]) dirty_sp_fl += fl;
        }
        else
        {
            total_sub_fl += fl;
            if (p->dirty_sn[i]) dirty_sub_fl += fl;
        }
    }
    if (total_fl <= 0.0)
        return NICS_OK;

    if (dirty_fl < 0.55 * total_fl && (total_sp_fl <= 0.0 || dirty_sp_fl < 0.75 * total_sp_fl))
    {
        int pool_ok = 1;
        /* Lazily allocate persistent per-spine CB pool ONLY when warm spine reuse qualifies */
        if (!p->lazy_spine_pool)
        {
            size_t need = 0, off = 0;
            const size_t cap = (size_t)32ULL * 1024ULL * 1024ULL; /* 256 MB */
            void *np = NULL;
            for (i = 0; i < p->n_spine; ++i)
            {
                const NicsMFSN *sn = &p->sns[p->spine_order[i]];
                if (sn->m > 0) need += (size_t)sn->m * sn->m_ld;
            }
            if (need > cap)
            {
                pool_ok = 0;
            }
            else if (need > 0)
            {
                if (posix_memalign(&np, 64, need * sizeof(double)) != 0)
                {
                    pool_ok = 0;
                }
                else
                {
                    p->lazy_spine_pool = (double *)np;
                    p->lazy_spine_pool_sz = need;
                    for (i = 0; i < p->n_spine; ++i)
                    {
                        NicsMFSN *sn = &p->sns[p->spine_order[i]];
                        if (sn->m > 0)
                        {
                            sn->lazy_cb = p->lazy_spine_pool + off;
                            off += (size_t)sn->m * sn->m_ld;
                        }
                        else
                        {
                            sn->lazy_cb = NULL;
                        }
                    }
                }
            }
        }
        if (pool_ok)
            mode = (p->lazy_cb_valid && p->sub_cbs_valid) ? 2 : 1;
    }

    if (mode == 0 && p->sub_cbs_valid && dirty_fl < 0.80 * total_fl &&
        (total_sub_fl - dirty_sub_fl) >= 0.15 * total_fl)
    {
        mode = 3; /* subtree-skip-only: ZERO lazy_cb allocation/copy! */
    }

    if (mode == 0)
        return NICS_OK;

    rc = mf_ensure_subtree_cbs(p);
    if (rc != NICS_OK) return rc;

    for (i = 0; i < p->n_subtrees; ++i)
    {
        _uint_t s = p->subtrees[i];
        if (p->dirty_sn[s]) p->dirty_subs[nd++] = s;
    }
    p->n_dirty_subs = nd;

    p->par_partial_mode = mode;
    p->par_ax = ax;
    p->par_next_sub = 0;
    p->par_barrier_cnt = 0;
    p->par_barrier_gen = 0;
    p->par_barrier_waiters = 0;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;

    use_t = (threads > 1 && ctx->threads_created && ctx->pool_size > 1) ? threads : 1;
    if (use_t > ctx->pool_size) use_t = ctx->pool_size > 0 ? ctx->pool_size : 1;
    ctx->active_threads = use_t;

    if (use_t > 1)
    {
        nics_parallel_dispatch(ctx, NICS_JOB_MF_PARTIAL);
    }
    else
    {
        int old_wa = ctx->workers_active;
        ctx->workers_active = 1;
        nics_mf_worker_entry(ctx, 0);
        ctx->workers_active = old_wa;
    }
    p->par_partial_mode = 0;
    mf_merge_err(p);

    if (p->par_error != NICS_OK)
    {
        p->sub_cbs_valid = 0;
        p->lazy_cb_valid = 0;
        ctx->stat[18] = (double)p->par_sing_row;
        if (did_partial) *did_partial = 1;
        return p->par_error;
    }

    p->sub_cbs_valid = 1;
    p->lazy_cb_valid = (mode == 1 || mode == 2) ? 1 : 0;
    ctx->mf_dirty = 1;
    ctx->sn_dirty = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
    ctx->stat[15] += 1.0;
    if (did_partial) *did_partial = 1;
    return NICS_OK;
}

/* ============================================================================
 * Hybrid Parallel Triangular Solve (CKTSO TCAD'25 + SubtreeLU style)
 *   - Independent subtrees execute lock-free in parallel, accumulating only
 *     their boundary updates into compact per-worker spine accumulators.
 *   - Large spine supernodes split L rows (forward) / U rows (backward) across
 *     all active threads using AVX-512F/AVX2 dot products.
 * ============================================================================ */

static int mf_build_solve_plan(NicsMFPlan *p, int n_threads)
{
    _uint_t n = p->n, s, k, nsp = 0, i;
    _uint_t *sub_cnt, *sub_cur;
    int t;
    if (p->solve_ready != 0) return (p->solve_ready > 0) ? NICS_OK : NICS_ERR_OOM;
    if (p->n_subtrees < 2) { p->solve_ready = -1; return NICS_ERR_ARGUMENT; }

    p->solve_spine_pos  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    p->solve_spine_rows = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    p->solve_sub_off    = (_uint_t *)calloc((size_t)p->n_subtrees + 1, sizeof(_uint_t));
    p->solve_sub_sns    = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
    sub_cnt = (_uint_t *)calloc((size_t)p->n_subtrees, sizeof(_uint_t));
    sub_cur = (_uint_t *)malloc((size_t)p->n_subtrees * sizeof(_uint_t));
    if (!p->solve_spine_pos || !p->solve_spine_rows || !p->solve_sub_off ||
        !p->solve_sub_sns || !sub_cnt || !sub_cur)
    {
        free(sub_cnt); free(sub_cur);
        p->solve_ready = -1;
        return NICS_ERR_OOM;
    }

    for (k = 0; k < n; ++k) p->solve_spine_pos[k] = -1;
    for (s = 0; s < p->nsn; ++s)
    {
        const NicsMFSN *sn = &p->sns[s];
        if (sn->is_spine)
        {
            for (i = 0; i < sn->bs; ++i)
            {
                p->solve_spine_pos[sn->s0 + i] = (_int_t)nsp;
                p->solve_spine_rows[nsp++] = sn->s0 + i;
            }
        }
        else if (sn->subtree_id >= 0 && (_uint_t)sn->subtree_id < p->n_subtrees)
        {
            sub_cnt[sn->subtree_id]++;
        }
    }
    p->solve_n_sp_rows = nsp;
    p->solve_sub_off[0] = 0;
    for (s = 0; s < p->n_subtrees; ++s)
    {
        p->solve_sub_off[s + 1] = p->solve_sub_off[s] + sub_cnt[s];
        sub_cur[s] = p->solve_sub_off[s];
    }
    for (s = 0; s < p->nsn; ++s)
    {
        int sid = p->sns[s].subtree_id;
        if (!p->sns[s].is_spine && sid >= 0 && (_uint_t)sid < p->n_subtrees)
            p->solve_sub_sns[sub_cur[sid]++] = s;
    }
    free(sub_cnt);
    free(sub_cur);

    for (t = 0; t < n_threads && t < 256; ++t)
    {
        if (!p->solve_acc[t])
        {
            p->solve_acc[t] = (double *)calloc((nsp ? (size_t)nsp : 1), sizeof(double));
            if (!p->solve_acc[t]) { p->solve_ready = -1; return NICS_ERR_OOM; }
        }
    }
    p->solve_ready = 1;
    return NICS_OK;
}

#if defined(NICS_MF_CAN_AVX512)
__attribute__((target("avx512f,fma")))
static inline double mf_dot_pd_avx512(const double * __restrict a, const double * __restrict b, _uint_t len)
{
    __m512d acc0 = _mm512_setzero_pd(), acc1 = _mm512_setzero_pd();
    _uint_t c = 0;
    for (; c + 15 < len; c += 16)
    {
        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c),     _mm512_loadu_pd(b + c),     acc0);
        acc1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c + 8), _mm512_loadu_pd(b + c + 8), acc1);
    }
    for (; c + 7 < len; c += 8)
        acc0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + c), _mm512_loadu_pd(b + c), acc0);
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}
#endif

static inline double mf_dot_pd(const double * __restrict a, const double * __restrict b, _uint_t len)
{
    _uint_t c = 0;
    double sum = 0.0;
#if defined(NICS_MF_CAN_AVX512)
    if (len >= 128U && mf_use_avx512f())
        return mf_dot_pd_avx512(a, b, len);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (len >= 8)
    {
        __m256d acc0 = _mm256_setzero_pd(), acc1 = _mm256_setzero_pd();
        for (; c + 7 < len; c += 8)
        {
            acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c), _mm256_loadu_pd(b + c), acc0);
            acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + c + 4), _mm256_loadu_pd(b + c + 4), acc1);
        }
        acc0 = _mm256_add_pd(acc0, acc1);
        {
            double t[4];
            _mm256_storeu_pd(t, acc0);
            sum = (t[0] + t[1]) + (t[2] + t[3]);
        }
    }
#endif
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

static inline void mf_l21_4row(
    const double * __restrict L, _uint_t bld,
    const double * __restrict ys, _uint_t bs,
    _uint_t r0, _uint_t r1,
    const _uint_t * __restrict cols, double * __restrict y,
    const _int_t * __restrict sp_pos, double * __restrict my_acc)
{
    _uint_t i = r0;
    if (r0 >= r1) return;
#if defined(NICS_MF_CAN_AVX512)
    if (bs >= 128U && mf_use_avx512f())
    {
        for (; i < r1; ++i)
        {
            double sum = mf_dot_pd_avx512(L + (size_t)i * bld, ys, bs);
            _uint_t col = cols[i];
            if (sp_pos)
            {
                _int_t sp = sp_pos[col];
                if (sp >= 0) my_acc[sp] += sum;
                else y[col] -= sum;
            }
            else y[col] -= sum;
        }
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (bs >= 4U)
    {
        for (; i + 3U < r1; i += 4U)
        {
            const double *l0 = L + (size_t)i * bld;
            const double *l1 = l0 + bld;
            const double *l2 = l1 + bld;
            const double *l3 = l2 + bld;
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            _uint_t c = 0;
            for (; c + 3U < bs; c += 4U)
            {
                __m256d yv = _mm256_loadu_pd(ys + c);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(l0 + c), yv, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(l1 + c), yv, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(l2 + c), yv, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(l3 + c), yv, a3);
            }
            double t[4];
            double s0, s1, s2, s3;
            _mm256_storeu_pd(t, a0); s0 = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a1); s1 = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a2); s2 = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a3); s3 = (t[0] + t[1]) + (t[2] + t[3]);
            for (; c < bs; ++c)
            {
                double yv = ys[c];
                s0 += l0[c] * yv; s1 += l1[c] * yv;
                s2 += l2[c] * yv; s3 += l3[c] * yv;
            }
            _uint_t c0 = cols[i], c1 = cols[i + 1], c2 = cols[i + 2], c3 = cols[i + 3];
            if (sp_pos)
            {
                _int_t p0 = sp_pos[c0], p1 = sp_pos[c1], p2 = sp_pos[c2], p3 = sp_pos[c3];
                if (p0 >= 0) my_acc[p0] += s0; else y[c0] -= s0;
                if (p1 >= 0) my_acc[p1] += s1; else y[c1] -= s1;
                if (p2 >= 0) my_acc[p2] += s2; else y[c2] -= s2;
                if (p3 >= 0) my_acc[p3] += s3; else y[c3] -= s3;
            }
            else
            {
                y[c0] -= s0; y[c1] -= s1; y[c2] -= s2; y[c3] -= s3;
            }
        }
    }
#endif
    for (; i < r1; ++i)
    {
        double sum = mf_dot_pd(L + (size_t)i * bld, ys, bs);
        _uint_t col = cols[i];
        if (sp_pos)
        {
            _int_t sp = sp_pos[col];
            if (sp >= 0) my_acc[sp] += sum;
            else y[col] -= sum;
        }
        else y[col] -= sum;
    }
}

static inline void mf_u12_4row_sub(
    const double * __restrict U, _uint_t uld,
    const double * __restrict ztmp, _uint_t m,
    double * __restrict y_s0, _uint_t r0, _uint_t r1)
{
    _uint_t r = r0;
    if (m == 0 || r0 >= r1) return;
#if defined(NICS_MF_CAN_AVX512)
    if (m >= 128U && mf_use_avx512f())
    {
        for (; r < r1; ++r)
            y_s0[r] -= mf_dot_pd_avx512(U + (size_t)r * uld, ztmp, m);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (m >= 4U)
    {
        for (; r + 3U < r1; r += 4U)
        {
            const double *u0 = U + (size_t)r * uld;
            const double *u1 = u0 + uld;
            const double *u2 = u1 + uld;
            const double *u3 = u2 + uld;
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
            _uint_t q = 0;
            for (; q + 3U < m; q += 4U)
            {
                __m256d yv = _mm256_loadu_pd(ztmp + q);
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(u0 + q), yv, a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(u1 + q), yv, a1);
                a2 = _mm256_fmadd_pd(_mm256_loadu_pd(u2 + q), yv, a2);
                a3 = _mm256_fmadd_pd(_mm256_loadu_pd(u3 + q), yv, a3);
            }
            double t[4];
            double s0v, s1v, s2v, s3v;
            _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
            _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
            for (; q < m; ++q)
            {
                double yv = ztmp[q];
                s0v += u0[q] * yv; s1v += u1[q] * yv;
                s2v += u2[q] * yv; s3v += u3[q] * yv;
            }
            y_s0[r] -= s0v; y_s0[r + 1] -= s1v;
            y_s0[r + 2] -= s2v; y_s0[r + 3] -= s3v;
        }
    }
#endif
    for (; r < r1; ++r)
        y_s0[r] -= mf_dot_pd(U + (size_t)r * uld, ztmp, m);
}

void nics_mf_solve_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int n_act = ctx->active_threads;
    int my_gen = 0;
    _uint_t n = p->n, nsp = p->solve_n_sp_rows;
    double *y = p->solve_y;
    const double *b = p->solve_b;
    double *x = p->solve_x;
    const double *diag_inv = ctx->diag_inv;
    const _int_t *sp_pos = p->solve_spine_pos;
    double *my_acc = p->solve_acc[tid];
    double ztmp_loc[2048];
    double *ztmp = ztmp_loc;
    _uint_t zcap = 2048U;
    _uint_t k, i;

    if (tid >= n_act) return;

    /* 1. Parallel gather y[k] = b[row_perm[k]] + zero private spine accumulator */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *rp = ctx->row_perm;
        for (k = k0; k < k1; ++k) y[k] = b[rp[k]];
        if (nsp > 0) memset(my_acc, 0, (size_t)nsp * sizeof(double));
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 2. Forward L Phase 1: independent subtrees run lock-free in parallel */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1];
        for (q = p0; q < p1; ++q)
        {
            const NicsMFSN *sn = &p->sns[p->solve_sub_sns[q]];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _uint_t r, c;
            if (bs == 1)
            {
                double ys = y[s0];
                for (i = 0; i < m; ++i)
                {
                    _uint_t col = cols[i];
                    _int_t sp = sp_pos[col];
                    if (sp >= 0) my_acc[sp] += L[(size_t)i * bld] * ys;
                    else y[col] -= L[(size_t)i * bld] * ys;
                }
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                double v = y[s0 + r];
                const double *dr = D + (size_t)r * bld;
                for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + r] = v;
            }
            if (m > 0)
                mf_l21_4row(L, bld, y + s0, bs, 0, m, cols, y, sp_pos, my_acc);
        }
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 3. Reduce per-worker spine accumulators in parallel across nsp */
    if (nsp > 0)
    {
        _uint_t j0 = ((_uint_t)tid * nsp) / (_uint_t)n_act;
        _uint_t j1 = ((_uint_t)(tid + 1) * nsp) / (_uint_t)n_act;
        const _uint_t *sp_rows = p->solve_spine_rows;
        _uint_t j;
        int t;
        for (j = j0; j < j1; ++j)
        {
            double s = 0.0;
            for (t = 0; t < n_act; ++t) s += p->solve_acc[t][j];
            y[sp_rows[j]] -= s;
        }
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 4. Forward L Phase 2: spine nodes in postorder (coalesce consecutive small nodes into 1 barrier) */
    for (i = 0; i < p->n_spine; )
    {
        const NicsMFSN *sn = &p->sns[p->spine_order[i]];
        if (sn->m >= 128U && sn->bs >= 32U)
        {
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            if (tid == 0)
            {
                for (_uint_t r = 0; r < bs; ++r)
                    y[s0 + r] -= mf_dot_pd(D + (size_t)r * bld, y + s0, r);
            }
            mf_barrier_wait(p, n_act, &my_gen);
            {
                _uint_t r0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                _uint_t r1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                mf_l21_4row(L, bld, y + s0, bs, r0, r1, cols, y, NULL, NULL);
            }
            mf_barrier_wait(p, n_act, &my_gen);
            ++i;
        }
        else
        {
            _uint_t j = i;
            while (j < p->n_spine)
            {
                const NicsMFSN *s2 = &p->sns[p->spine_order[j]];
                if (s2->m >= 128U && s2->bs >= 32U) break;
                if (tid == 0)
                {
                    _uint_t bs = s2->bs, m = s2->m, bld = s2->bs_ld, s0 = s2->s0;
                    const double *D = s2->D, *L = s2->L;
                    const _uint_t *cols = s2->cols;
                    if (bs == 1)
                    {
                        double ys = y[s0];
                        for (_uint_t ri = 0; ri < m; ++ri)
                            y[cols[ri]] -= L[(size_t)ri * bld] * ys;
                    }
                    else
                    {
                        for (_uint_t r = 0; r < bs; ++r)
                            y[s0 + r] -= mf_dot_pd(D + (size_t)r * bld, y + s0, r);
                        if (m > 0)
                            mf_l21_4row(L, bld, y + s0, bs, 0, m, cols, y, NULL, NULL);
                    }
                }
                ++j;
            }
            mf_barrier_wait(p, n_act, &my_gen);
            i = j;
        }
    }

    /* Middle-Woodbury correction: L (I + U_hat M V_hat^T) U (only when active) */
    if (nics_inc_mwb_active(ctx))
    {
        if (tid == 0) nics_inc_mwb_apply_y(ctx, y);
        mf_barrier_wait(p, n_act, &my_gen);
    }

    /* 5. Backward U Phase 1: spine nodes in reverse postorder (coalesced small runs + 4-row U12) */
    for (i = p->n_spine; i > 0; )
    {
        const NicsMFSN *sn = &p->sns[p->spine_order[i - 1]];
        if (sn->m >= 128U && sn->bs >= 32U)
        {
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            if (m > zcap)
            {
                double *nz = (double *)malloc((size_t)m * sizeof(double));
                if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
            }
            _uint_t r0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
            _uint_t r1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
            if (m <= zcap)
            {
                for (_uint_t q = 0; q < m; ++q) ztmp[q] = y[cols[q]];
                mf_u12_4row_sub(U, uld, ztmp, m, y + s0, r0, r1);
            }
            else
            {
                for (_uint_t ru = r0; ru < r1; ++ru)
                {
                    const double *ur = U + (size_t)ru * uld;
                    double s = 0.0;
                    for (_uint_t q = 0; q < m; ++q) s += ur[q] * y[cols[q]];
                    y[s0 + ru] -= s;
                }
            }
            mf_barrier_wait(p, n_act, &my_gen);
            if (tid == 0)
            {
                for (_int_t r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r;
                    double v = y[s0 + ru] - mf_dot_pd(D + (size_t)ru * bld + ru + 1, y + s0 + ru + 1, bs - ru - 1);
                    y[s0 + ru] = v * diag_inv[s0 + ru];
                }
            }
            mf_barrier_wait(p, n_act, &my_gen);
            --i;
        }
        else
        {
            _uint_t j = i;
            while (j > 0)
            {
                const NicsMFSN *s2 = &p->sns[p->spine_order[j - 1]];
                if (s2->m >= 128U && s2->bs >= 32U) break;
                if (tid == 0)
                {
                    _uint_t bs = s2->bs, m = s2->m, bld = s2->bs_ld, uld = s2->m_ld, s0 = s2->s0;
                    const double *D = s2->D, *U = s2->U;
                    const _uint_t *cols = s2->cols;
                    if (bs == 1)
                    {
                        double v = y[s0];
                        for (_uint_t q = 0; q < m; ++q) v -= U[q] * y[cols[q]];
                        y[s0] = v * diag_inv[s0];
                    }
                    else
                    {
                        if (m > zcap)
                        {
                            double *nz = (double *)malloc((size_t)m * sizeof(double));
                            if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
                        }
                        if (m > 0 && m <= zcap)
                        {
                            for (_uint_t q = 0; q < m; ++q) ztmp[q] = y[cols[q]];
                            mf_u12_4row_sub(U, uld, ztmp, m, y + s0, 0, bs);
                            for (_int_t r = (_int_t)bs - 1; r >= 0; --r)
                            {
                                _uint_t ru = (_uint_t)r;
                                double v = y[s0 + ru] - mf_dot_pd(D + (size_t)ru * bld + ru + 1, y + s0 + ru + 1, bs - ru - 1);
                                y[s0 + ru] = v * diag_inv[s0 + ru];
                            }
                        }
                        else
                        {
                            for (_int_t r = (_int_t)bs - 1; r >= 0; --r)
                            {
                                _uint_t ru = (_uint_t)r;
                                double v = y[s0 + ru];
                                const double *ur = U + (size_t)ru * uld;
                                for (_uint_t q = 0; q < m; ++q) v -= ur[q] * y[cols[q]];
                                v -= mf_dot_pd(D + (size_t)ru * bld + ru + 1, y + s0 + ru + 1, bs - ru - 1);
                                y[s0 + ru] = v * diag_inv[s0 + ru];
                            }
                        }
                    }
                }
                --j;
            }
            mf_barrier_wait(p, n_act, &my_gen);
            i = j;
        }
    }

    /* 6. Backward U Phase 2: independent subtrees run lock-free in parallel (spine y[] is read-only!) */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_error, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1];
        for (q = p1; q > p0; --q)
        {
            const NicsMFSN *sn = &p->sns[p->solve_sub_sns[q - 1]];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            if (bs == 1)
            {
                double v = y[s0];
                for (_uint_t j = 0; j < m; ++j) v -= U[j] * y[cols[j]];
                y[s0] = v * diag_inv[s0];
                continue;
            }
            if (m > zcap)
            {
                double *nz = (double *)malloc((size_t)m * sizeof(double));
                if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
            }
            if (m > 0 && m <= zcap)
            {
                for (_uint_t j = 0; j < m; ++j) ztmp[j] = y[cols[j]];
                mf_u12_4row_sub(U, uld, ztmp, m, y + s0, 0, bs);
                for (_int_t r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r;
                    double v = y[s0 + ru] - mf_dot_pd(D + (size_t)ru * bld + ru + 1, y + s0 + ru + 1, bs - ru - 1);
                    y[s0 + ru] = v * diag_inv[s0 + ru];
                }
            }
            else
            {
                for (_int_t r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r;
                    double v = y[s0 + ru];
                    const double *ur = U + (size_t)ru * uld;
                    for (_uint_t j = 0; j < m; ++j) v -= ur[j] * y[cols[j]];
                    v -= mf_dot_pd(D + (size_t)ru * bld + ru + 1, y + s0 + ru + 1, bs - ru - 1);
                    y[s0 + ru] = v * diag_inv[s0 + ru];
                }
            }
        }
    }
    if (ztmp != ztmp_loc) free(ztmp);
    mf_barrier_wait(p, n_act, &my_gen);

    /* 7. Parallel scatter x[col_perm[k]] = y[k] */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *cp = ctx->col_perm;
        for (k = k0; k < k1; ++k) x[cp[k]] = y[k];
    }
}

/* Fast dense-supernode forward/backward solve (handles both normal and transpose!) */
int nics_mf_solve_real(NicsLUContext *ctx, const double *b, double *x, int trans)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    _uint_t n = ctx->n, k;
    double *y = p->solve_y;
    const double *diag_inv = ctx->diag_inv;
    _uint_t s;

    /* Parallel hybrid solve for large MF matrices (memory-bandwidth bound -> 2x-2.8x on 4 cores!) */
    if (!trans && p->lu_pool_sz >= 2000000ULL &&
        ctx->threads_created && ctx->pool_size > 1 && p->n_subtrees >= 2)
    {
        int nt = ctx->pool_size;
        if (nt > 256) nt = 256;
        if (mf_build_solve_plan(p, nt) == NICS_OK && p->solve_ready == 1)
        {
            p->solve_b = b;
            p->solve_x = x;
            p->par_next_sub = 0;
            p->par_error = 0; /* reused as backward subtree work index */
            p->par_barrier_cnt = 0;
            p->par_barrier_gen = 0;
            p->par_barrier_waiters = 0;
            ctx->active_threads = nt;
            nics_parallel_dispatch(ctx, NICS_JOB_MF_SOLVE_REAL);
            return NICS_OK;
        }
    }

    if (!trans)
    {
        for (k = 0; k < n; ++k) y[k] = b[ctx->row_perm[k]];
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            if (bs == 1)
            {
                double ys = y[s0];
                for (i = 0; i < m; ++i)
                    y[cols[i]] -= L[(size_t)i * bld] * ys;
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                const double *dr = D + (size_t)r * bld;
                if (r >= 16U)
                {
                    y[s0 + r] -= mf_dot_pd(dr, y + s0, r);
                }
                else
                {
                    double v = y[s0 + r];
                    for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + r] = v;
                }
            }
            if (m > 0)
                mf_l21_4row(L, bld, y + s0, bs, 0, m, cols, y, NULL, NULL);
        }
        if (nics_inc_mwb_active(ctx))
            nics_inc_mwb_apply_y(ctx, y);
        for (s = p->nsn; s > 0; --s)
        {
            const NicsMFSN *sn = &p->sns[s - 1];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (bs == 1)
            {
                double v = y[s0];
                _uint_t i;
                for (i = 0; i < m; ++i) v -= U[i] * y[cols[i]];
                y[s0] = v * diag_inv[s0];
                continue;
            }
            if (m > 0 && bs >= 4 && m <= 2048)
            {
                double ytmp[2048];
                _uint_t i;
                for (i = 0; i < m; ++i) ytmp[i] = y[cols[i]];
                r = (_int_t)bs - 1;
                for (; r >= 3; r -= 4)
                {
                    _uint_t ru0 = (_uint_t)r, ru1 = ru0 - 1, ru2 = ru0 - 2, ru3 = ru0 - 3;
                    const double *u0 = U + (size_t)ru0 * uld;
                    const double *u1 = U + (size_t)ru1 * uld;
                    const double *u2 = U + (size_t)ru2 * uld;
                    const double *u3 = U + (size_t)ru3 * uld;
                    double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                    _uint_t c;
                    i = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (m >= 4)
                    {
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                        for (; i + 3 < m; i += 4)
                        {
                            __m256d yv = _mm256_loadu_pd(ytmp + i);
                            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(u0 + i), yv, a0);
                            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(u1 + i), yv, a1);
                            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(u2 + i), yv, a2);
                            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(u3 + i), yv, a3);
                        }
                        {
                            double t[4];
                            _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
                            _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
                        }
                    }
#endif
                    for (; i < m; ++i)
                    {
                        double yv = ytmp[i];
                        s0v += u0[i] * yv; s1v += u1[i] * yv;
                        s2v += u2[i] * yv; s3v += u3[i] * yv;
                    }
                    {
                        double v0 = y[s0 + ru0] - s0v;
                        const double *d0 = D + (size_t)ru0 * bld;
                        for (c = ru0 + 1; c < bs; ++c) v0 -= d0[c] * y[s0 + c];
                        y[s0 + ru0] = v0 * diag_inv[s0 + ru0];
                    }
                    {
                        double v1 = y[s0 + ru1] - s1v;
                        const double *d1 = D + (size_t)ru1 * bld;
                        for (c = ru1 + 1; c < bs; ++c) v1 -= d1[c] * y[s0 + c];
                        y[s0 + ru1] = v1 * diag_inv[s0 + ru1];
                    }
                    {
                        double v2 = y[s0 + ru2] - s2v;
                        const double *d2 = D + (size_t)ru2 * bld;
                        for (c = ru2 + 1; c < bs; ++c) v2 -= d2[c] * y[s0 + c];
                        y[s0 + ru2] = v2 * diag_inv[s0 + ru2];
                    }
                    {
                        double v3 = y[s0 + ru3] - s3v;
                        const double *d3 = D + (size_t)ru3 * bld;
                        for (c = ru3 + 1; c < bs; ++c) v3 -= d3[c] * y[s0 + c];
                        y[s0 + ru3] = v3 * diag_inv[s0 + ru3];
                    }
                }
                for (; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r, c;
                    double v = y[s0 + ru];
                    const double *dr = D + (size_t)ru * bld;
                    const double *ur = U + (size_t)ru * uld;
                    for (i = 0; i < m; ++i) v -= ur[i] * ytmp[i];
                    for (c = ru + 1; c < bs; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + ru] = v * diag_inv[s0 + ru];
                }
                continue;
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                double v = y[s0 + (_uint_t)r];
                const double *dr = D + (size_t)r * bld;
                _uint_t c, i;
                if (m > 0)
                {
                    const double *ur = U + (size_t)r * uld;
                    for (i = 0; i < m; ++i) v -= ur[i] * y[cols[i]];
                }
                for (c = (_uint_t)r + 1; c < bs; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + (_uint_t)r] = v * diag_inv[s0 + (_uint_t)r];
            }
        }
        for (k = 0; k < n; ++k) x[ctx->col_perm[k]] = y[k];
    }
    else
    {
        /* U^T y = b, L^T z = y */
        for (k = 0; k < n; ++k) y[k] = b[ctx->col_perm[k]];
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const double *D = sn->D, *U = sn->U;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            for (r = 0; r < bs; ++r)
            {
                double yr = y[s0 + r] * diag_inv[s0 + r];
                y[s0 + r] = yr;
                for (c = r + 1; c < bs; ++c)
                    y[s0 + c] -= D[(size_t)r * bld + c] * yr;
                if (m > 0)
                {
                    const double *ur = U + (size_t)r * uld;
                    for (i = 0; i < m; ++i) y[cols[i]] -= ur[i] * yr;
                }
            }
        }
        for (s = p->nsn; s > 0; --s)
        {
            const NicsMFSN *sn = &p->sns[s - 1];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const double *D = sn->D, *L = sn->L;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (m > 0)
            {
                _uint_t i, c;
                for (i = 0; i < m; ++i)
                {
                    double yc = y[cols[i]];
                    const double *lr = L + (size_t)i * bld;
                    for (c = 0; c < bs; ++c) y[s0 + c] -= lr[c] * yc;
                }
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                double yr = y[s0 + (_uint_t)r];
                _int_t c;
                for (c = r - 1; c >= 0; --c)
                    y[s0 + (_uint_t)c] -= D[(size_t)r * bld + (_uint_t)c] * yr;
            }
        }
        for (k = 0; k < n; ++k) x[ctx->row_perm[k]] = y[k];
    }
    return NICS_OK;
}

/* Sync compact MF factors back into flat CSR lu_l_ax / lu_u_ax (rarely called: DumpLU/ConditionNumber) */
void nics_mf_sync_to_flat_lu(NicsLUContext *ctx)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    _uint_t s;
    if (!p || !ctx->use_flat_lu) return;
    if (!ctx->mf_dirty && ctx->lu_l_ap && ctx->lu_u_ap && ctx->lu_l_ai && ctx->lu_u_ai && ctx->lu_l_ax && ctx->lu_u_ax)
        return;

    /* Lazy materialization of flat CSR LU pattern & value arrays when built from skeleton */
    if (!ctx->lu_l_ap || !ctx->lu_u_ap || !ctx->lu_l_ai || !ctx->lu_u_ai || !ctx->lu_l_ax || !ctx->lu_u_ax)
    {
        _uint_t n = ctx->n, r, c, q;
        _uint_t *l_cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        _uint_t *l_ap  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
        _uint_t *u_ap  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
        _uint_t *l_cur = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *l_ai = NULL, *u_ai = NULL;
        _double_t *l_ax = NULL, *u_ax = NULL;
        size_t l_tot = 0, u_tot = 0;
        if (!l_cnt || !l_ap || !u_ap || !l_cur)
        { free(l_cnt); free(l_ap); free(u_ap); free(l_cur); return; }

        u_ap[0] = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0;
            for (r = 0; r < bs; ++r)
            {
                l_cnt[s0 + r] += r;
                u_tot += (size_t)(bs - r) + (size_t)m;
                u_ap[s0 + r + 1] = (_uint_t)u_tot;
            }
            for (q = 0; q < m; ++q)
                l_cnt[sn->cols[q]] += bs;
        }
        l_ap[0] = 0;
        for (r = 0; r < n; ++r)
        {
            l_cur[r] = (_uint_t)l_tot;
            l_tot += (size_t)l_cnt[r];
            l_ap[r + 1] = (_uint_t)l_tot;
        }
        free(l_cnt);

        l_ai = (_uint_t *)malloc((l_tot ? l_tot : 1) * sizeof(_uint_t));
        u_ai = (_uint_t *)malloc((u_tot ? u_tot : 1) * sizeof(_uint_t));
        l_ax = (_double_t *)malloc((l_tot ? l_tot : 1) * sizeof(_double_t));
        u_ax = (_double_t *)malloc((u_tot ? u_tot : 1) * sizeof(_double_t));
        if (!l_ai || !u_ai || !l_ax || !u_ax)
        { free(l_ap); free(u_ap); free(l_cur); free(l_ai); free(u_ai); free(l_ax); free(u_ax); return; }

        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0;
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r, us = u_ap[row];
                for (c = 0; c < r; ++c) l_ai[l_cur[row]++] = s0 + c;
                for (c = r; c < bs; ++c) u_ai[us + (c - r)] = s0 + c;
                for (q = 0; q < m; ++q)  u_ai[us + (bs - r) + q] = sn->cols[q];
            }
            for (q = 0; q < m; ++q)
            {
                _uint_t row = sn->cols[q];
                for (c = 0; c < bs; ++c) l_ai[l_cur[row]++] = s0 + c;
            }
        }
        free(l_cur);

        free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
        free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
        ctx->lu_l_ap = l_ap; ctx->lu_l_ai = l_ai; ctx->lu_l_ax = l_ax;
        ctx->lu_u_ap = u_ap; ctx->lu_u_ai = u_ai; ctx->lu_u_ax = u_ax;
        ctx->flat_l_cap = l_tot ? l_tot : 1;
        ctx->flat_u_cap = u_tot ? u_tot : 1;
        ctx->flat_alloc_bytes = ctx->flat_l_cap * (sizeof(_uint_t) + sizeof(_double_t))
                              + ctx->flat_u_cap * (sizeof(_uint_t) + sizeof(_double_t));
    }

    /* For each supernode s, D[r, c] holds U (c>=r) and L (c<r); U[r, q] holds U[s0+r, cols[q]];
     * L[i, c] holds L[cols[i], s0+c].
     * Scatter directly using ascending order (exact match with sorted flat CSR!). */
    {
        _uint_t n = ctx->n;
        _uint_t *l_cur = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!l_cur) return;
        memcpy(l_cur, ctx->lu_l_ap, (size_t)n * sizeof(_uint_t));

        if (ctx->mf32_active && p->lu_pool32)
        {
            for (s = 0; s < n; ++s) ctx->diag_inv[s] = (double)p->diag_inv32[s];
            for (s = 0; s < p->nsn; ++s)
            {
                const NicsMFSN *sn = &p->sns[s];
                _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
                _uint_t r, c, q;
                for (r = 0; r < bs; ++r)
                {
                    _uint_t row = s0 + r;
                    _uint_t us = ctx->lu_u_ap[row];
                    const float *dr = sn->D32 + (size_t)r * bld;
                    for (c = 0; c < r; ++c)
                        ctx->lu_l_ax[l_cur[row]++] = (double)dr[c];
                    for (c = r; c < bs; ++c)
                        ctx->lu_u_ax[us + (c - r)] = (double)dr[c];
                    for (q = 0; q < m; ++q)
                        ctx->lu_u_ax[us + (bs - r) + q] = (double)sn->U32[(size_t)r * uld + q];
                }
                for (q = 0; q < m; ++q)
                {
                    _uint_t row = sn->cols[q];
                    const float *lr = sn->L32 + (size_t)q * bld;
                    for (c = 0; c < bs; ++c)
                        ctx->lu_l_ax[l_cur[row]++] = (double)lr[c];
                }
            }
        }
        else
        {
            for (s = 0; s < p->nsn; ++s)
            {
                const NicsMFSN *sn = &p->sns[s];
                _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
                _uint_t r, c, q;
                for (r = 0; r < bs; ++r)
                {
                    _uint_t row = s0 + r;
                    _uint_t us = ctx->lu_u_ap[row];
                    const double *dr = sn->D + (size_t)r * bld;
                    for (c = 0; c < r; ++c)
                        ctx->lu_l_ax[l_cur[row]++] = dr[c];
                    for (c = r; c < bs; ++c)
                        ctx->lu_u_ax[us + (c - r)] = dr[c];
                    for (q = 0; q < m; ++q)
                        ctx->lu_u_ax[us + (bs - r) + q] = sn->U[(size_t)r * uld + q];
                }
                for (q = 0; q < m; ++q)
                {
                    _uint_t row = sn->cols[q];
                    const double *lr = sn->L + (size_t)q * bld;
                    for (c = 0; c < bs; ++c)
                        ctx->lu_l_ax[l_cur[row]++] = lr[c];
                }
            }
        }
        free(l_cur);
    }
    ctx->mf_dirty = 0;
}

/* ============================================================================
 * Sparse-Tree Middle-Woodbury Helpers (Wave 7b)
 *   For real MF: A = L U + U_s M V_s^T = L (I + U_hat M V_hat^T) U
 *   where U_hat[:, i] = L^{-1} e_{step_r} and V_hat[:, j] = U^{-T} e_{step_c}.
 *   Because L and U follow the elimination tree, each basis vector is nonzero
 *   ONLY on the ancestor path from r2s[step] to the tree root!
 * ============================================================================ */

double nics_mf_mwb_path_flops(NicsLUContext *ctx, _uint_t step_k, double *out_total_fl)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t s, i;
    double fl = 0.0;

    if (!p || !p->r2s || step_k >= p->n)
    {
        if (out_total_fl) *out_total_fl = 0.0;
        return 1e300;
    }
    if (p->total_flops <= 0.0)
    {
        double tot = 0.0;
        for (i = 0; i < p->nsn; ++i)
            tot += p->sns[i].self_flops;
        p->total_flops = tot;
    }
    if (out_total_fl) *out_total_fl = p->total_flops;

    s = p->r2s[step_k];
    while (s != NICS_EMPTY)
    {
        const NicsMFSN *sn = &p->sns[s];
        fl += (double)sn->bs * ((double)sn->bs + 2.0 * (double)sn->m);
        s = sn->parent;
    }
    return fl;
}

static int mf_mwb_solve_one(
    const NicsLUContext *ctx,
    const NicsMFPlan *p,
    _uint_t step_k,
    int is_ut,
    _uint_t *path,
    double *ws,
    _uint_t **out_sns,
    double **out_vals,
    _uint_t *out_nsn,
    _uint_t *out_len)
{
    _uint_t s = p->r2s[step_k];
    _uint_t plen = 0, tot_len = 0, pi, off = 0;
    _uint_t *sns_arr;
    double *vals_arr;
    const double *diag_inv = ctx->diag_inv;

    while (s != NICS_EMPTY)
    {
        if (plen >= p->nsn) return NICS_ERR_ARGUMENT;
        if (plen > 0 && s <= path[plen - 1]) return NICS_ERR_ARGUMENT;
        path[plen++] = s;
        tot_len += p->sns[s].bs;
        s = p->sns[s].parent;
    }
    if (plen == 0) return NICS_ERR_ARGUMENT;

    sns_arr = (_uint_t *)malloc((size_t)plen * sizeof(_uint_t));
    vals_arr = (double *)malloc((tot_len ? (size_t)tot_len : 1U) * sizeof(double));
    if (!sns_arr || !vals_arr)
    {
        free(sns_arr);
        free(vals_arr);
        return NICS_ERR_OOM;
    }

    for (pi = 0; pi < plen; ++pi)
    {
        const NicsMFSN *sn = &p->sns[path[pi]];
        memset(ws + sn->s0, 0, (size_t)sn->bs * sizeof(double));
    }
    ws[step_k] = 1.0;

    if (!is_ut)
    {
        if (ctx->mf32_active && p->lu_pool32)
        {
            for (pi = 0; pi < plen; ++pi)
            {
                const NicsMFSN *sn = &p->sns[path[pi]];
                _uint_t s0 = sn->s0, bs = sn->bs, m = sn->m, bld = sn->bs_ld;
                _uint_t r0 = (pi == 0) ? (step_k - s0) : 0U;
                _uint_t r, c, i;
                if (bs == 1U)
                {
                    double ys = ws[s0];
                    const _uint_t *cols = sn->cols;
                    const float *L = sn->L32;
                    for (i = 0; i < m; ++i)
                        ws[cols[i]] -= (double)L[(size_t)i * bld] * ys;
                }
                else
                {
                    const float *D = sn->D32;
                    for (r = (pi == 0) ? (r0 + 1U) : 1U; r < bs; ++r)
                    {
                        const float *dr = D + (size_t)r * bld;
                        double v = ws[s0 + r];
                        for (c = r0; c < r; ++c) v -= (double)dr[c] * ws[s0 + c];
                        ws[s0 + r] = v;
                    }
                    if (m > 0)
                    {
                        const float *L = sn->L32;
                        const _uint_t *cols = sn->cols;
                        for (i = 0; i < m; ++i)
                        {
                            const float *lr = L + (size_t)i * bld;
                            double sum = 0.0;
                            for (c = r0; c < bs; ++c) sum += (double)lr[c] * ws[s0 + c];
                            ws[cols[i]] -= sum;
                        }
                    }
                }
                sns_arr[pi] = path[pi];
                memcpy(vals_arr + off, ws + s0, (size_t)bs * sizeof(double));
                off += bs;
            }
        }
        else
        {
            for (pi = 0; pi < plen; ++pi)
            {
                const NicsMFSN *sn = &p->sns[path[pi]];
                _uint_t s0 = sn->s0, bs = sn->bs, m = sn->m, bld = sn->bs_ld;
                _uint_t r0 = (pi == 0) ? (step_k - s0) : 0U;
                _uint_t r, c, i;
                if (bs == 1U)
                {
                    double ys = ws[s0];
                    const _uint_t *cols = sn->cols;
                    const double *L = sn->L;
                    for (i = 0; i < m; ++i)
                        ws[cols[i]] -= L[(size_t)i * bld] * ys;
                }
                else
                {
                    const double *D = sn->D;
                    for (r = (pi == 0) ? (r0 + 1U) : 1U; r < bs; ++r)
                    {
                        const double *dr = D + (size_t)r * bld;
                        _uint_t len = r - r0;
                        if (len >= 16U)
                        {
                            ws[s0 + r] -= mf_dot_pd(dr + r0, ws + s0 + r0, len);
                        }
                        else
                        {
                            double v = ws[s0 + r];
                            for (c = r0; c < r; ++c) v -= dr[c] * ws[s0 + c];
                            ws[s0 + r] = v;
                        }
                    }
                    if (m > 0)
                    {
                        const double *L = sn->L;
                        const _uint_t *cols = sn->cols;
                        if (r0 == 0U)
                        {
                            mf_l21_4row(L, bld, ws + s0, bs, 0, m, cols, ws, NULL, NULL);
                        }
                        else
                        {
                            _uint_t len = bs - r0;
                            for (i = 0; i < m; ++i)
                                ws[cols[i]] -= mf_dot_pd(L + (size_t)i * bld + r0, ws + s0 + r0, len);
                        }
                    }
                }
                sns_arr[pi] = path[pi];
                memcpy(vals_arr + off, ws + s0, (size_t)bs * sizeof(double));
                off += bs;
            }
        }
    }
    else
    {
        if (ctx->mf32_active && p->lu_pool32)
        {
            const float *dinv32 = p->diag_inv32;
            for (pi = 0; pi < plen; ++pi)
            {
                const NicsMFSN *sn = &p->sns[path[pi]];
                _uint_t s0 = sn->s0, bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld;
                _uint_t r0 = (pi == 0) ? (step_k - s0) : 0U;
                _uint_t r, c, i;
                const float *D = sn->D32;
                const float *U = sn->U32;
                const _uint_t *cols = sn->cols;
                for (r = r0; r < bs; ++r)
                {
                    double yr = ws[s0 + r] * (double)dinv32[s0 + r];
                    ws[s0 + r] = yr;
                    if (yr != 0.0)
                    {
                        const float *dr = D + (size_t)r * bld;
                        for (c = r + 1U; c < bs; ++c)
                            ws[s0 + c] -= (double)dr[c] * yr;
                        if (m > 0)
                        {
                            const float *ur = U + (size_t)r * uld;
                            for (i = 0; i < m; ++i)
                                ws[cols[i]] -= (double)ur[i] * yr;
                        }
                    }
                }
                sns_arr[pi] = path[pi];
                memcpy(vals_arr + off, ws + s0, (size_t)bs * sizeof(double));
                off += bs;
            }
        }
        else
        {
            for (pi = 0; pi < plen; ++pi)
            {
                const NicsMFSN *sn = &p->sns[path[pi]];
                _uint_t s0 = sn->s0, bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld;
                _uint_t r0 = (pi == 0) ? (step_k - s0) : 0U;
                _uint_t r, c, i;
                const double *D = sn->D;
                const double *U = sn->U;
                const _uint_t *cols = sn->cols;
                for (r = r0; r < bs; ++r)
                {
                    double yr = ws[s0 + r] * diag_inv[s0 + r];
                    ws[s0 + r] = yr;
                    if (yr != 0.0)
                    {
                        const double *dr = D + (size_t)r * bld;
                        for (c = r + 1U; c < bs; ++c)
                            ws[s0 + c] -= dr[c] * yr;
                        if (m > 0)
                        {
                            const double *ur = U + (size_t)r * uld;
                            for (i = 0; i < m; ++i)
                                ws[cols[i]] -= ur[i] * yr;
                        }
                    }
                }
                sns_arr[pi] = path[pi];
                memcpy(vals_arr + off, ws + s0, (size_t)bs * sizeof(double));
                off += bs;
            }
        }
    }

    *out_sns = sns_arr;
    *out_vals = vals_arr;
    *out_nsn = plen;
    *out_len = tot_len;
    return NICS_OK;
}

double nics_mf_mwb_vec_dot(
    const NicsLUContext *ctx,
    const _uint_t *sns_a, const double *vals_a, _uint_t n_a,
    const _uint_t *sns_b, const double *vals_b, _uint_t n_b)
{
    const NicsMFPlan *p = (const NicsMFPlan *)ctx->mf_plan;
    _uint_t ia = 0, ib = 0, off_a = 0, off_b = 0;
    double sum = 0.0;
    while (ia < n_a && ib < n_b)
    {
        _uint_t sa = sns_a[ia], sb = sns_b[ib];
        if (sa == sb)
        {
            _uint_t bs = p->sns[sa].bs;
            sum += mf_dot_pd(vals_a + off_a, vals_b + off_b, bs);
            off_a += bs;
            off_b += bs;
            ia++;
            ib++;
        }
        else if (sa < sb)
        {
            off_a += p->sns[sa].bs;
            ia++;
        }
        else
        {
            off_b += p->sns[sb].bs;
            ib++;
        }
    }
    return sum;
}

double nics_mf_mwb_vec_dot_y(
    const NicsLUContext *ctx,
    const _uint_t *sns, const double *vals, _uint_t n_sn,
    const double *y)
{
    const NicsMFPlan *p = (const NicsMFPlan *)ctx->mf_plan;
    _uint_t i, off = 0;
    double sum = 0.0;
    for (i = 0; i < n_sn; ++i)
    {
        const NicsMFSN *sn = &p->sns[sns[i]];
        _uint_t bs = sn->bs;
        sum += mf_dot_pd(vals + off, y + sn->s0, bs);
        off += bs;
    }
    return sum;
}

void nics_mf_mwb_vec_axpy_y(
    const NicsLUContext *ctx,
    const _uint_t *sns, const double *vals, _uint_t n_sn,
    double alpha, double *y)
{
    const NicsMFPlan *p = (const NicsMFPlan *)ctx->mf_plan;
    _uint_t i, off = 0;
    if (alpha == 0.0) return;
    for (i = 0; i < n_sn; ++i)
    {
        const NicsMFSN *sn = &p->sns[sns[i]];
        _uint_t bs = sn->bs, c = 0;
        double * __restrict dst = y + sn->s0;
        const double * __restrict src = vals + off;
#if defined(__AVX2__) && defined(__FMA__)
        if (bs >= 4U)
        {
            __m256d av = _mm256_set1_pd(alpha);
            for (; c + 3U < bs; c += 4U)
                _mm256_storeu_pd(dst + c, _mm256_fnmadd_pd(av, _mm256_loadu_pd(src + c), _mm256_loadu_pd(dst + c)));
        }
#endif
        for (; c < bs; ++c) dst[c] -= alpha * src[c];
        off += bs;
    }
}

void nics_mf_mwb_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    if (!p || tid < 0 || tid >= 256) return;

    if (!p->mwb_ws[tid])
        p->mwb_ws[tid] = (double *)malloc((p->n ? (size_t)p->n : 1U) * sizeof(double));
    if (!p->mwb_path[tid])
        p->mwb_path[tid] = (_uint_t *)malloc((p->nsn ? (size_t)p->nsn : 1U) * sizeof(_uint_t));
    if (!p->mwb_ws[tid] || !p->mwb_path[tid])
    {
        int exp = NICS_OK;
        __atomic_compare_exchange_n(&p->mwb_err, &exp, NICS_ERR_OOM, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
        return;
    }

    for (;;)
    {
        int idx, rc;
        if (__atomic_load_n(&p->mwb_err, __ATOMIC_RELAXED) != NICS_OK) break;
        idx = __atomic_fetch_add(&p->mwb_next_task, 1, __ATOMIC_RELAXED);
        if (idx >= p->mwb_n_tasks) break;
        rc = mf_mwb_solve_one(ctx, p,
                              p->mwb_steps[idx], (int)p->mwb_is_ut[idx],
                              p->mwb_path[tid], p->mwb_ws[tid],
                              &p->mwb_out_sns[idx], &p->mwb_out_vals[idx],
                              &p->mwb_out_nsn[idx], &p->mwb_out_len[idx]);
        if (rc != NICS_OK)
        {
            int exp = NICS_OK;
            __atomic_compare_exchange_n(&p->mwb_err, &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            break;
        }
    }
}

int nics_mf_mwb_run_batch(
    NicsLUContext *ctx, int threads,
    const _uint_t *steps, const uint8_t *is_ut, int n_tasks,
    _uint_t **out_sns, double **out_vals, _uint_t *out_nsn, _uint_t *out_len)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    int i, use_t;
    if (!p || n_tasks <= 0) return NICS_OK;

    for (i = 0; i < n_tasks; ++i)
    {
        out_sns[i] = NULL;
        out_vals[i] = NULL;
        out_nsn[i] = 0;
        out_len[i] = 0;
    }

    p->mwb_steps = steps;
    p->mwb_is_ut = is_ut;
    p->mwb_n_tasks = n_tasks;
    p->mwb_out_sns = out_sns;
    p->mwb_out_vals = out_vals;
    p->mwb_out_nsn = out_nsn;
    p->mwb_out_len = out_len;
    p->mwb_next_task = 0;
    p->mwb_err = NICS_OK;

    if (n_tasks >= 4 && threads > 1 && ctx->threads_created && ctx->pool_size > 1)
    {
        use_t = threads < ctx->pool_size ? threads : ctx->pool_size;
        if (use_t > n_tasks) use_t = n_tasks;
        if (use_t > 256) use_t = 256;
        ctx->active_threads = use_t;
        nics_parallel_dispatch(ctx, NICS_JOB_MF_MWB);
    }
    else
    {
        nics_mf_mwb_worker_entry(ctx, 0);
    }
    return p->mwb_err;
}

/* ============================================================================
 * Wave 8A: Mixed-Precision FP32 AVX-512F (6x48 ZMM) Multifrontal LU
 *   - 2x FLOP/s and 2x memory bandwidth vs FP64 (16 floats / ZMM)
 *   - Strict pivot stability guard (1e-5f * rmax) & input range guard
 *   - Automatic FP64 IR / Right-Preconditioned GMRES(6)-IR & FP64 fallback
 * ============================================================================ */

static inline unsigned int mf32_enter_ftz_daz(void)
{
#if defined(__SSE__) || defined(__x86_64__)
    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040U); /* FTZ (bit 15) + DAZ (bit 6) */
    return old_csr;
#else
    return 0U;
#endif
}

static inline void mf32_leave_ftz_daz(unsigned int old_csr)
{
#if defined(__SSE__) || defined(__x86_64__)
    _mm_setcsr(old_csr);
#else
    (void)old_csr;
#endif
}

#if defined(NICS_MF_CAN_AVX512)
__attribute__((target("avx512f,fma")))
static inline void mf_sgemm_6x48_zmm(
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
    _uint_t k;
    for (k = 0; k < klen; ++k)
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
static inline void mf_sgemm_6x32_zmm(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t klen)
{
    float *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc;
    float *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
    __m512 t00 = _mm512_loadu_ps(c0), t01 = _mm512_loadu_ps(c0 + 16);
    __m512 t10 = _mm512_loadu_ps(c1), t11 = _mm512_loadu_ps(c1 + 16);
    __m512 t20 = _mm512_loadu_ps(c2), t21 = _mm512_loadu_ps(c2 + 16);
    __m512 t30 = _mm512_loadu_ps(c3), t31 = _mm512_loadu_ps(c3 + 16);
    __m512 t40 = _mm512_loadu_ps(c4), t41 = _mm512_loadu_ps(c4 + 16);
    __m512 t50 = _mm512_loadu_ps(c5), t51 = _mm512_loadu_ps(c5 + 16);
    const float *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda;
    const float *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const float *bk = B + (size_t)k * ldb;
        __m512 b0 = _mm512_loadu_ps(bk);
        __m512 b1 = _mm512_loadu_ps(bk + 16);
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

__attribute__((target("avx512f,fma")))
static inline void mf_sgemm_6x16_mask_zmm(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t klen, __mmask16 mk)
{
    float *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc;
    float *c3 = c2 + ldc, *c4 = c3 + ldc, *c5 = c4 + ldc;
    __m512 t0 = _mm512_maskz_loadu_ps(mk, c0), t1 = _mm512_maskz_loadu_ps(mk, c1);
    __m512 t2 = _mm512_maskz_loadu_ps(mk, c2), t3 = _mm512_maskz_loadu_ps(mk, c3);
    __m512 t4 = _mm512_maskz_loadu_ps(mk, c4), t5 = _mm512_maskz_loadu_ps(mk, c5);
    const float *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda;
    const float *a3 = a2 + lda, *a4 = a3 + lda, *a5 = a4 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        __m512 b0 = _mm512_maskz_loadu_ps(mk, B + (size_t)k * ldb);
        t0 = _mm512_fnmadd_ps(_mm512_set1_ps(a0[k]), b0, t0);
        t1 = _mm512_fnmadd_ps(_mm512_set1_ps(a1[k]), b0, t1);
        t2 = _mm512_fnmadd_ps(_mm512_set1_ps(a2[k]), b0, t2);
        t3 = _mm512_fnmadd_ps(_mm512_set1_ps(a3[k]), b0, t3);
        t4 = _mm512_fnmadd_ps(_mm512_set1_ps(a4[k]), b0, t4);
        t5 = _mm512_fnmadd_ps(_mm512_set1_ps(a5[k]), b0, t5);
    }
    _mm512_mask_storeu_ps(c0, mk, t0); _mm512_mask_storeu_ps(c1, mk, t1);
    _mm512_mask_storeu_ps(c2, mk, t2); _mm512_mask_storeu_ps(c3, mk, t3);
    _mm512_mask_storeu_ps(c4, mk, t4); _mm512_mask_storeu_ps(c5, mk, t5);
}

__attribute__((target("avx512f,fma")))
static inline void mf_sgemm_4x48_zmm(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t klen)
{
    float *c0 = C, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
    __m512 t00 = _mm512_loadu_ps(c0), t01 = _mm512_loadu_ps(c0 + 16), t02 = _mm512_loadu_ps(c0 + 32);
    __m512 t10 = _mm512_loadu_ps(c1), t11 = _mm512_loadu_ps(c1 + 16), t12 = _mm512_loadu_ps(c1 + 32);
    __m512 t20 = _mm512_loadu_ps(c2), t21 = _mm512_loadu_ps(c2 + 16), t22 = _mm512_loadu_ps(c2 + 32);
    __m512 t30 = _mm512_loadu_ps(c3), t31 = _mm512_loadu_ps(c3 + 16), t32 = _mm512_loadu_ps(c3 + 32);
    const float *a0 = A, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
    _uint_t k;
    for (k = 0; k < klen; ++k)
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
    }
    _mm512_storeu_ps(c0, t00); _mm512_storeu_ps(c0 + 16, t01); _mm512_storeu_ps(c0 + 32, t02);
    _mm512_storeu_ps(c1, t10); _mm512_storeu_ps(c1 + 16, t11); _mm512_storeu_ps(c1 + 32, t12);
    _mm512_storeu_ps(c2, t20); _mm512_storeu_ps(c2 + 16, t21); _mm512_storeu_ps(c2 + 32, t22);
    _mm512_storeu_ps(c3, t30); _mm512_storeu_ps(c3 + 16, t31); _mm512_storeu_ps(c3 + 32, t32);
}

__attribute__((target("avx512f,fma")))
static void mf_sgemm_sub_avx512(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t r0, _uint_t r1, _uint_t c0, _uint_t c1, _uint_t klen)
{
    _uint_t r = r0, c;
    if (klen == 0 || r0 >= r1 || c0 >= c1) return;
    for (; r + 5U < r1; r += 6U)
    {
        c = c0;
        for (; c + 47U < c1; c += 48U)
            mf_sgemm_6x48_zmm(C + (size_t)r * ldc + c, ldc, A + (size_t)r * lda, lda, B + c, ldb, klen);
        for (; c + 31U < c1; c += 32U)
            mf_sgemm_6x32_zmm(C + (size_t)r * ldc + c, ldc, A + (size_t)r * lda, lda, B + c, ldb, klen);
        for (; c + 15U < c1; c += 16U)
            mf_sgemm_6x16_mask_zmm(C + (size_t)r * ldc + c, ldc, A + (size_t)r * lda, lda, B + c, ldb, klen, (__mmask16)0xFFFFU);
        if (c < c1)
            mf_sgemm_6x16_mask_zmm(C + (size_t)r * ldc + c, ldc, A + (size_t)r * lda, lda, B + c, ldb, klen, (__mmask16)((1U << (c1 - c)) - 1U));
    }
    if (r + 3U < r1)
    {
        c = c0;
        for (; c + 47U < c1; c += 48U)
            mf_sgemm_4x48_zmm(C + (size_t)r * ldc + c, ldc, A + (size_t)r * lda, lda, B + c, ldb, klen);
        for (; c < c1; c += 16U)
        {
            _uint_t rem = c1 - c;
            __mmask16 mk = (rem >= 16U) ? (__mmask16)0xFFFFU : (__mmask16)((1U << rem) - 1U);
            float *p0 = C + (size_t)r * ldc + c, *p1 = p0 + ldc, *p2 = p1 + ldc, *p3 = p2 + ldc;
            __m512 t0 = _mm512_maskz_loadu_ps(mk, p0), t1 = _mm512_maskz_loadu_ps(mk, p1);
            __m512 t2 = _mm512_maskz_loadu_ps(mk, p2), t3 = _mm512_maskz_loadu_ps(mk, p3);
            const float *a0 = A + (size_t)r * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
            _uint_t k;
            for (k = 0; k < klen; ++k)
            {
                __m512 b0 = _mm512_maskz_loadu_ps(mk, B + (size_t)k * ldb + c);
                t0 = _mm512_fnmadd_ps(_mm512_set1_ps(a0[k]), b0, t0);
                t1 = _mm512_fnmadd_ps(_mm512_set1_ps(a1[k]), b0, t1);
                t2 = _mm512_fnmadd_ps(_mm512_set1_ps(a2[k]), b0, t2);
                t3 = _mm512_fnmadd_ps(_mm512_set1_ps(a3[k]), b0, t3);
            }
            _mm512_mask_storeu_ps(p0, mk, t0); _mm512_mask_storeu_ps(p1, mk, t1);
            _mm512_mask_storeu_ps(p2, mk, t2); _mm512_mask_storeu_ps(p3, mk, t3);
        }
        r += 4U;
    }
    for (; r < r1; ++r)
    {
        float *cr = C + (size_t)r * ldc;
        const float *ar = A + (size_t)r * lda;
        _uint_t k;
        for (k = 0; k < klen; ++k)
        {
            float av = ar[k];
            if (av == 0.0f) continue;
            __m512 avv = _mm512_set1_ps(av);
            const float *bk = B + (size_t)k * ldb;
            c = c0;
            for (; c + 15U < c1; c += 16U)
                _mm512_storeu_ps(cr + c, _mm512_fnmadd_ps(avv, _mm512_loadu_ps(bk + c), _mm512_loadu_ps(cr + c)));
            if (c < c1)
            {
                __mmask16 mk = (__mmask16)((1U << (c1 - c)) - 1U);
                _mm512_mask_storeu_ps(cr + c, mk, _mm512_fnmadd_ps(avv, _mm512_maskz_loadu_ps(mk, bk + c), _mm512_maskz_loadu_ps(mk, cr + c)));
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void mf_trsm_u12_f32_avx512(float * __restrict M, _uint_t ld, _uint_t b0, _uint_t b1, _uint_t c0, _uint_t c1)
{
    _uint_t b, r, c;
    for (b = b0; b < b1; ++b)
    {
        const float * __restrict u_b = M + (size_t)b * ld;
        for (r = b + 1U; r < b1; ++r)
        {
            float lval = M[(size_t)r * ld + b];
            float * __restrict u_r = M + (size_t)r * ld;
            __m512 lv;
            if (lval == 0.0f) continue;
            lv = _mm512_set1_ps(lval);
            c = c0;
            for (; c + 31U < c1; c += 32U)
            {
                __m512 v0 = _mm512_loadu_ps(u_r + c);
                __m512 v1 = _mm512_loadu_ps(u_r + c + 16);
                v0 = _mm512_fnmadd_ps(lv, _mm512_loadu_ps(u_b + c), v0);
                v1 = _mm512_fnmadd_ps(lv, _mm512_loadu_ps(u_b + c + 16), v1);
                _mm512_storeu_ps(u_r + c, v0);
                _mm512_storeu_ps(u_r + c + 16, v1);
            }
            for (; c + 15U < c1; c += 16U)
                _mm512_storeu_ps(u_r + c, _mm512_fnmadd_ps(lv, _mm512_loadu_ps(u_b + c), _mm512_loadu_ps(u_r + c)));
            if (c < c1)
            {
                __mmask16 mk = (__mmask16)((1U << (c1 - c)) - 1U);
                _mm512_mask_storeu_ps(u_r + c, mk, _mm512_fnmadd_ps(lv, _mm512_maskz_loadu_ps(mk, u_b + c), _mm512_maskz_loadu_ps(mk, u_r + c)));
            }
        }
    }
}

__attribute__((target("avx512f")))
static void mf_extend_add_rows_f32_avx512(
    float * __restrict M, _uint_t ld,
    const float * __restrict cb, _uint_t cld,
    const _uint_t * __restrict rel, _uint_t cm, _uint_t r0, _uint_t r1)
{
    _uint_t r, j;
    for (r = r0; r < r1; ++r)
    {
        float * __restrict dst = M + (size_t)rel[r] * ld;
        const float * __restrict src = cb + (size_t)r * cld;
        j = 0;
        while (j + 15U < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 15U] == q + 15U)
            {
                _mm512_storeu_ps(dst + q, _mm512_add_ps(_mm512_loadu_ps(dst + q), _mm512_loadu_ps(src + j)));
                j += 16U;
            }
            else if (rel[j + 7U] == q + 7U)
            {
                _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_loadu_ps(src + j)));
                j += 8U;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        while (j + 7U < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 7U] == q + 7U)
            {
                _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_loadu_ps(src + j)));
                j += 8U;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}

__attribute__((target("avx512f,fma")))
static inline float mf_dot_ps_avx512(const float * __restrict a, const float * __restrict b, _uint_t len)
{
    __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
    _uint_t c = 0;
    for (; c + 31U < len; c += 32U)
    {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c),      _mm512_loadu_ps(b + c),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c + 16), _mm512_loadu_ps(b + c + 16), acc1);
    }
    for (; c + 15U < len; c += 16U)
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c), acc0);
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}
#endif /* NICS_MF_CAN_AVX512 */

static void mf_sgemm_sub(
    float * __restrict C, size_t ldc,
    const float * __restrict A, size_t lda,
    const float * __restrict B, size_t ldb,
    _uint_t r0, _uint_t r1, _uint_t c0, _uint_t c1, _uint_t klen)
{
    _uint_t r, c, k;
    if (klen == 0 || r0 >= r1 || c0 >= c1) return;
#if defined(NICS_MF_CAN_AVX512)
    if (mf_use_avx512f())
    {
        mf_sgemm_sub_avx512(C, ldc, A, lda, B, ldb, r0, r1, c0, c1, klen);
        return;
    }
#endif
    r = r0;
#if defined(__AVX2__) && defined(__FMA__)
    for (; r + 3U < r1; r += 4U)
    {
        float *p0 = C + (size_t)r * ldc, *p1 = p0 + ldc, *p2 = p1 + ldc, *p3 = p2 + ldc;
        const float *a0 = A + (size_t)r * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
        c = c0;
        for (; c + 23U < c1; c += 24U)
        {
            __m256 t00 = _mm256_loadu_ps(p0 + c), t01 = _mm256_loadu_ps(p0 + c + 8), t02 = _mm256_loadu_ps(p0 + c + 16);
            __m256 t10 = _mm256_loadu_ps(p1 + c), t11 = _mm256_loadu_ps(p1 + c + 8), t12 = _mm256_loadu_ps(p1 + c + 16);
            __m256 t20 = _mm256_loadu_ps(p2 + c), t21 = _mm256_loadu_ps(p2 + c + 8), t22 = _mm256_loadu_ps(p2 + c + 16);
            __m256 t30 = _mm256_loadu_ps(p3 + c), t31 = _mm256_loadu_ps(p3 + c + 8), t32 = _mm256_loadu_ps(p3 + c + 16);
            for (k = 0; k < klen; ++k)
            {
                const float *bk = B + (size_t)k * ldb + c;
                __m256 b0 = _mm256_loadu_ps(bk), b1 = _mm256_loadu_ps(bk + 8), b2 = _mm256_loadu_ps(bk + 16);
                __m256 av;
                av = _mm256_set1_ps(a0[k]); t00 = _mm256_fnmadd_ps(av, b0, t00); t01 = _mm256_fnmadd_ps(av, b1, t01); t02 = _mm256_fnmadd_ps(av, b2, t02);
                av = _mm256_set1_ps(a1[k]); t10 = _mm256_fnmadd_ps(av, b0, t10); t11 = _mm256_fnmadd_ps(av, b1, t11); t12 = _mm256_fnmadd_ps(av, b2, t12);
                av = _mm256_set1_ps(a2[k]); t20 = _mm256_fnmadd_ps(av, b0, t20); t21 = _mm256_fnmadd_ps(av, b1, t21); t22 = _mm256_fnmadd_ps(av, b2, t22);
                av = _mm256_set1_ps(a3[k]); t30 = _mm256_fnmadd_ps(av, b0, t30); t31 = _mm256_fnmadd_ps(av, b1, t31); t32 = _mm256_fnmadd_ps(av, b2, t32);
            }
            _mm256_storeu_ps(p0 + c, t00); _mm256_storeu_ps(p0 + c + 8, t01); _mm256_storeu_ps(p0 + c + 16, t02);
            _mm256_storeu_ps(p1 + c, t10); _mm256_storeu_ps(p1 + c + 8, t11); _mm256_storeu_ps(p1 + c + 16, t12);
            _mm256_storeu_ps(p2 + c, t20); _mm256_storeu_ps(p2 + c + 8, t21); _mm256_storeu_ps(p2 + c + 16, t22);
            _mm256_storeu_ps(p3 + c, t30); _mm256_storeu_ps(p3 + c + 8, t31); _mm256_storeu_ps(p3 + c + 16, t32);
        }
        for (; c < c1; ++c)
        {
            float s0 = p0[c], s1 = p1[c], s2 = p2[c], s3 = p3[c];
            for (k = 0; k < klen; ++k)
            {
                float bv = B[(size_t)k * ldb + c];
                s0 -= a0[k] * bv; s1 -= a1[k] * bv; s2 -= a2[k] * bv; s3 -= a3[k] * bv;
            }
            p0[c] = s0; p1[c] = s1; p2[c] = s2; p3[c] = s3;
        }
    }
#endif
    for (; r < r1; ++r)
    {
        float *cr = C + (size_t)r * ldc;
        const float *ar = A + (size_t)r * lda;
        for (k = 0; k < klen; ++k)
        {
            float av = ar[k];
            const float *bk = B + (size_t)k * ldb;
            if (av == 0.0f) continue;
            for (c = c0; c < c1; ++c) cr[c] -= av * bk[c];
        }
    }
}

static inline void mf_extend_add_rows_f32(
    float * __restrict M, _uint_t ld,
    const float * __restrict cb, _uint_t cld,
    const _uint_t * __restrict rel, _uint_t cm, _uint_t r0, _uint_t r1)
{
    _uint_t r, j;
#if defined(NICS_MF_CAN_AVX512)
    if (mf_use_avx512f() && cm >= 8U)
    {
        mf_extend_add_rows_f32_avx512(M, ld, cb, cld, rel, cm, r0, r1);
        return;
    }
#endif
    for (r = r0; r < r1; ++r)
    {
        float * __restrict dst = M + (size_t)rel[r] * ld;
        const float * __restrict src = cb + (size_t)r * cld;
        j = 0;
#if defined(__AVX2__)
        while (j + 7U < cm)
        {
            _uint_t q = rel[j];
            if (rel[j + 7U] == q + 7U)
            {
                _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_loadu_ps(src + j)));
                j += 8U;
            }
            else
            {
                dst[q] += src[j];
                j++;
            }
        }
#endif
        for (; j < cm; ++j)
            dst[rel[j]] += src[j];
    }
}

static inline float mf_dot_ps(const float * __restrict a, const float * __restrict b, _uint_t len)
{
    _uint_t c = 0;
    float sum = 0.0f;
#if defined(NICS_MF_CAN_AVX512)
    if (len >= 64U && mf_use_avx512f())
        return mf_dot_ps_avx512(a, b, len);
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (len >= 16U)
    {
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        float t[8];
        for (; c + 15U < len; c += 16U)
        {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c),     _mm256_loadu_ps(b + c),     acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), acc1);
        }
        _mm256_storeu_ps(t, _mm256_add_ps(acc0, acc1));
        sum = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    }
#endif
    for (; c < len; ++c) sum += a[c] * b[c];
    return sum;
}

static int mf32_ensure_pools(NicsMFPlan *p)
{
    _uint_t s;
    if (!p->lu_pool32)
    {
        void *np = NULL;
        size_t sz = p->lu_pool_sz ? p->lu_pool_sz : 1ULL;
        if (posix_memalign(&np, 64, sz * sizeof(float)) != 0)
            return NICS_ERR_OOM;
        p->lu_pool32 = (float *)np;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsMFSN *sn = &p->sns[s];
            sn->D32 = sn->D ? (p->lu_pool32 + (size_t)(sn->D - p->lu_pool)) : NULL;
            sn->U32 = sn->U ? (p->lu_pool32 + (size_t)(sn->U - p->lu_pool)) : NULL;
            sn->L32 = sn->L ? (p->lu_pool32 + (size_t)(sn->L - p->lu_pool)) : NULL;
        }
    }
    if (!p->diag_inv32)
    {
        p->diag_inv32 = (float *)malloc((p->n ? (size_t)p->n : 1ULL) * sizeof(float));
        if (!p->diag_inv32) return NICS_ERR_OOM;
    }
    if (!p->solve_y32)
    {
        p->solve_y32 = (float *)malloc((p->n ? (size_t)p->n : 1ULL) * sizeof(float));
        if (!p->solve_y32) return NICS_ERR_OOM;
    }
    if (!p->mf32_dscale_r)
    {
        p->mf32_dscale_r = (double *)malloc((p->n ? (size_t)p->n : 1ULL) * sizeof(double));
        if (!p->mf32_dscale_r) return NICS_ERR_OOM;
    }
    if (!p->mf32_dscale_c)
    {
        p->mf32_dscale_c = (double *)malloc((p->n ? (size_t)p->n : 1ULL) * sizeof(double));
        if (!p->mf32_dscale_c) return NICS_ERR_OOM;
    }
    if (p->max_front32_d == 0)
    {
        size_t mf = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            _uint_t F = p->sns[s].bs + p->sns[s].m;
            _uint_t ld = (F + 15U) & ~15U;
            size_t need = (size_t)F * (size_t)ld;
            if (need > mf) mf = need;
        }
        p->max_front32_d = mf ? mf : 16ULL;
    }
    return NICS_OK;
}

static void mf32_prepare_dscale(const NicsLUContext *ctx, NicsMFPlan *p, const double *ax)
{
    _uint_t n = ctx->n, i, k;
    const _uint_t *ap = ctx->a_ap;
    const _uint_t *ai = ctx->a_ai;
    double gmax = 0.0, smin = 1e300, smax = 0.0;

    if (!p->mf32_dscale_r || !p->mf32_dscale_c || !p->solve_y || n == 0)
    {
        p->mf32_has_dscale = 0;
        return;
    }
    for (i = 0; i < n; ++i)
    {
        size_t p0 = ap[i], p1 = ap[i + 1U], pt;
        double rm = 0.0, da = 0.0, sv;
        for (pt = p0; pt < p1; ++pt)
        {
            double av = fabs(ax[pt]);
            if (av > rm) rm = av;
            if (ai[pt] == i) da = av;
        }
        sv = (da > 1e-4 * rm) ? da : rm;
        p->mf32_dscale_c[i] = sv; /* scratch */
        if (rm > gmax) gmax = rm;
        if (sv > 0.0 && isfinite(sv))
        {
            if (sv < smin) smin = sv;
            if (sv > smax) smax = sv;
        }
    }
    if (gmax > 0.0 && isfinite(gmax) && smin >= 1e-4 && smax <= 1e4 && (smax / smin) <= 1e3)
    {
        p->mf32_has_dscale = 0;
        return;
    }
    p->mf32_has_dscale = 1;
    for (i = 0; i < n; ++i)
    {
        double sv = p->mf32_dscale_c[i];
        double d = 1.0;
        if (sv > 0.0 && isfinite(sv))
        {
            int e = 0;
            (void)frexp(sv, &e);
            d = ldexp(1.0, -(e >> 1));
        }
        p->solve_y[i] = d;
    }
    for (k = 0; k < n; ++k)
    {
        p->mf32_dscale_r[k] = p->solve_y[ctx->row_perm[k]];
        p->mf32_dscale_c[k] = p->solve_y[ctx->col_perm[k]];
    }
}

double nics_mf32_mwb_entry_scale(const NicsLUContext *ctx, _uint_t step_r, _uint_t step_c)
{
    const NicsMFPlan *p = ctx ? (const NicsMFPlan *)ctx->mf_plan : NULL;
    if (!ctx || !ctx->mf32_active || !p || !p->mf32_has_dscale) return 1.0;
    if (!p->mf32_dscale_r || !p->mf32_dscale_c || step_r >= p->n || step_c >= p->n) return 1.0;
    return p->mf32_dscale_r[step_r] * p->mf32_dscale_c[step_c];
}

static int mf32_ensure_subtree_cbs(NicsMFPlan *p)
{
    _uint_t s;
    if (p->alloc_threads32) return NICS_OK;
    if (p->spine_pool_req > 0)
    {
        void *np = NULL;
        if (posix_memalign(&np, 64, p->spine_pool_req * sizeof(float)) != 0)
            return NICS_ERR_OOM;
        p->spine_pool32 = (float *)np;
        for (s = 0; s < p->nsn; ++s)
        {
            size_t off = p->sns[s].spine_cb_off;
            p->sns[s].spine_cb32 = (off != (size_t)-1) ? (p->spine_pool32 + off) : NULL;
        }
    }
    p->alloc_threads32 = 1;
    return NICS_OK;
}

static int mf32_ensure_worker_bufs(NicsMFPlan *p, int tid, size_t need_cb, size_t need_front)
{
    if (need_cb > p->cb_caps32[tid])
    {
        void *np = NULL;
        free(p->cb_stacks32[tid]);
        if (posix_memalign(&np, 64, (need_cb ? need_cb : 16ULL) * sizeof(float)) != 0)
        { p->cb_stacks32[tid] = NULL; p->cb_caps32[tid] = 0; return NICS_ERR_OOM; }
        p->cb_stacks32[tid] = (float *)np;
        p->cb_caps32[tid] = need_cb ? need_cb : 16ULL;
    }
    if (need_front > p->front_caps32[tid])
    {
        void *np = NULL;
        free(p->front_bufs32[tid]);
        if (posix_memalign(&np, 64, (need_front ? need_front : 16ULL) * sizeof(float)) != 0)
        { p->front_bufs32[tid] = NULL; p->front_caps32[tid] = 0; return NICS_ERR_OOM; }
        p->front_bufs32[tid] = (float *)np;
        p->front_caps32[tid] = need_front ? need_front : 16ULL;
    }
    return NICS_OK;
}

static inline int mf32_bad_input(double v)
{
    if (v == 0.0) return 0;
    if (nics_is_bad_double(v)) return 1;
    return (fabs(v) > 1e18);
}

static inline int mf32_bad_pivot(float piv, float rmax)
{
    float ap = fabsf(piv);
    if (!isfinite(piv) || ap == 0.0f || ap <= 1e-30f || ap >= 1e30f) return 1;
    return (ap < 1e-5f * rmax);
}

static int mf32_panel_and_copy(
    const NicsLUContext *ctx,
    NicsMFPlan *p,
    NicsMFSN *sn,
    float *M,
    _uint_t ld,
    _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, i, b0, b;
    float *diag_inv32 = p->diag_inv32;
    const _uint_t PB = 32U;

    for (b0 = 0; b0 < bs; b0 += PB)
    {
        _uint_t b1 = b0 + PB;
        if (b1 > bs) b1 = bs;
        for (b = b0; b < b1; ++b)
        {
            float piv = M[(size_t)b * ld + b];
            float apiv = fabsf(piv), rmax = apiv, inv;
            _uint_t c, r;
            for (c = b + 1U; c < b1; ++c)
            {
                float av = fabsf(M[(size_t)b * ld + c]);
                if (av > rmax) rmax = av;
            }
            if (mf32_bad_pivot(piv, rmax))
            {
                *sing_row = ctx->row_perm[sn->s0 + b];
                return NICS_ERR_NUM_SINGULAR;
            }
            inv = 1.0f / piv;
            diag_inv32[sn->s0 + b] = inv;
            {
                const float *u_row = M + (size_t)b * ld;
                for (r = b + 1U; r < F; ++r)
                {
                    float *mr = M + (size_t)r * ld;
                    float lval = mr[b] * inv;
                    mr[b] = lval;
                    if (lval != 0.0f)
                    {
                        for (c = b + 1U; c < b1; ++c)
                            mr[c] -= lval * u_row[c];
                    }
                }
            }
        }
        if (b1 < F)
        {
#if defined(NICS_MF_CAN_AVX512)
            if (mf_use_avx512f())
                mf_trsm_u12_f32_avx512(M, ld, b0, b1, b1, F);
            else
#endif
            {
                _uint_t r, c;
                for (b = b0; b < b1; ++b)
                {
                    const float *u_b = M + (size_t)b * ld;
                    for (r = b + 1U; r < b1; ++r)
                    {
                        float lval = M[(size_t)r * ld + b];
                        float *u_r = M + (size_t)r * ld;
                        if (lval == 0.0f) continue;
                        for (c = b1; c < F; ++c) u_r[c] -= lval * u_b[c];
                    }
                }
            }
            if (ctx->par_check_piv_stab)
            {
                _uint_t c;
                for (b = b0; b < b1; ++b)
                {
                    float apiv = fabsf(M[(size_t)b * ld + b]);
                    float thr = apiv * 1e5f;
                    const float *u_b = M + (size_t)b * ld;
                    for (c = b1; c < F; ++c)
                    {
                        float av = fabsf(u_b[c]);
                        if (!isfinite(av) || av > thr)
                        {
                            *sing_row = ctx->row_perm[sn->s0 + b];
                            return NICS_ERR_NUM_SINGULAR;
                        }
                    }
                }
            }
            if (b1 < bs)
            {
                mf_sgemm_sub(M + (size_t)b1 * ld + b1, ld,
                             M + (size_t)b1 * ld + b0, ld,
                             M + (size_t)b0 * ld + b1, ld,
                             0, F - b1, 0, F - b1, b1 - b0);
            }
        }
    }

    for (i = 0; i < bs; ++i)
        memcpy(sn->D32 + (size_t)i * sn->bs_ld, M + (size_t)i * ld, (size_t)bs * sizeof(float));
    if (m > 0)
    {
        for (i = 0; i < bs; ++i)
            memcpy(sn->U32 + (size_t)i * sn->m_ld, M + (size_t)i * ld + bs, (size_t)m * sizeof(float));
        for (i = 0; i < m; ++i)
            memcpy(sn->L32 + (size_t)i * sn->bs_ld, M + (size_t)(bs + i) * ld, (size_t)bs * sizeof(float));
    }
    return NICS_OK;
}

static int mf32_run_subtree(
    NicsLUContext *ctx,
    NicsMFPlan *p,
    _uint_t s,
    int tid,
    const double *ax,
    size_t sp_in,
    size_t *sp_out)
{
    NicsMFSN *sn = &p->sns[s];
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = (F + 15U) & ~15U;
    _uint_t ci, i;
    size_t *ch_sp_ptr = p->ch_sp_buf + sn->ch_off;
    size_t sp = sp_in;
    float *cb_stack = p->cb_stacks32[tid];
    float *M = p->front_bufs32[tid];
    int rc;

    for (ci = 0; ci < sn->nchild; ++ci)
    {
        _uint_t ch = p->children[sn->ch_off + ci];
        ch_sp_ptr[ci] = sp;
        rc = mf32_run_subtree(ctx, p, ch, tid, ax, sp, &sp);
        if (rc != NICS_OK) return rc;
    }

    memset(M, 0, (size_t)F * ld * sizeof(float));
    if (p->mf32_has_dscale)
    {
        const double *dr = p->mf32_dscale_r;
        const double *dc = p->mf32_dscale_c;
        const _uint_t *cols = sn->cols;
        _uint_t s0 = sn->s0;
        for (i = 0; i < sn->nscat; ++i)
        {
            const NicsMFScat *sc = &sn->scats[i];
            _uint_t gr = (sc->r < bs) ? (s0 + sc->r) : cols[sc->r - bs];
            _uint_t gc = (sc->c < bs) ? (s0 + sc->c) : cols[sc->c - bs];
            double v = ax[sc->ax_pos] * (dr[gr] * dc[gc]);
            if (mf32_bad_input(v))
            {
                p->par_sing_row = ctx->row_perm[s0];
                return NICS_ERR_ABNORMAL_VAL;
            }
            M[(size_t)sc->r * ld + sc->c] = (float)v;
        }
    }
    else
    {
        for (i = 0; i < sn->nscat; ++i)
        {
            const NicsMFScat *sc = &sn->scats[i];
            double v = ax[sc->ax_pos];
            if (mf32_bad_input(v))
            {
                p->par_sing_row = ctx->row_perm[sn->s0];
                return NICS_ERR_ABNORMAL_VAL;
            }
            M[(size_t)sc->r * ld + sc->c] = (float)v;
        }
    }

    for (ci = 0; ci < sn->nchild; ++ci)
    {
        const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        const float *cb = cb_stack + ch_sp_ptr[ci];
        mf_extend_add_rows_f32(M, ld, cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
    }

    rc = mf32_panel_and_copy(ctx, p, sn, M, ld, &p->par_sing_row);
    if (rc != NICS_OK) return rc;

    if (m > 0)
    {
        _uint_t PB = 32U;
        _uint_t last_b0 = (bs > 0) ? (((bs - 1U) / PB) * PB) : 0;
        _uint_t klen = bs - last_b0;
        float *cb_out;
        mf_sgemm_sub(M + (size_t)bs * ld + bs, ld,
                     M + (size_t)bs * ld + last_b0, ld,
                     M + (size_t)last_b0 * ld + bs, ld,
                     0, m, 0, m, klen);
        cb_out = cb_stack + sp_in;
        for (i = 0; i < m; ++i)
            memcpy(cb_out + (size_t)i * sn->m_ld, M + (size_t)(bs + i) * ld + bs, (size_t)m * sizeof(float));
        *sp_out = sp_in + (size_t)m * sn->m_ld;
    }
    else
    {
        *sp_out = sp_in;
    }
    return NICS_OK;
}

void nics_mf32_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int n_act = ctx->workers_active;
    int my_gen = 0;
    int ep = 0;
    const double *ax = p->par_ax;
    _uint_t i;
    unsigned int old_csr = mf32_enter_ftz_daz();

    if (mf32_ensure_worker_bufs(p, tid, p->max_sub_cb, p->max_front32_d) != NICS_OK)
        mf_record_err(p, ep, NICS_ERR_OOM, 0, 0);
    mf_barrier_wait(p, n_act, &my_gen);
    if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK)
    {
        mf32_leave_ftz_daz(old_csr);
        return;
    }
    ep ^= 1;

    int pmode = p->par_partial_mode;
    int skip_clean_subs = (pmode == 2 || pmode == 3 || (pmode == 1 && p->sub_cbs32_valid));
    int use_lazy_cb = (pmode == 1 || pmode == 2);
    int sub_limit = skip_clean_subs ? (int)p->n_dirty_subs : (int)p->n_subtrees;

    for (;;)
    {
        int idx, rc;
        _uint_t s;
        NicsMFSN *sn;
        size_t sp_out = 0;
        if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_RELAXED) != NICS_OK) break;
        idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        if (idx >= sub_limit) break;
        s = skip_clean_subs ? p->dirty_subs[idx] : p->subtrees[idx];
        sn = &p->sns[s];
        rc = mf32_run_subtree(ctx, p, s, tid, ax, 0, &sp_out);
        if (rc != NICS_OK)
        {
            mf_record_err(p, ep, rc, 0, 0);
            break;
        }
        if (sn->m > 0 && sn->spine_cb32)
            memcpy(sn->spine_cb32, p->cb_stacks32[tid], (size_t)sn->m * sn->m_ld * sizeof(float));
    }

    if (p->n_spine > 0)
    {
        int synced = 1;
        mf_barrier_wait(p, n_act, &my_gen);
        if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK)
        {
            mf32_leave_ftz_daz(old_csr);
            return;
        }
        ep ^= 1;
        for (i = 0; i < p->n_spine; ++i)
        {
            _uint_t s = p->spine_order[i];
            NicsMFSN *sn = &p->sns[s];
            if (pmode == 2 && !p->dirty_sn[s]) continue;
            _uint_t bs = sn->bs, m = sn->m, F = bs + m;
            _uint_t ld = (F + 15U) & ~15U;
            float *M = p->front_bufs32[0];
            float *dst_cb = use_lazy_cb ? sn->lazy_cb32 : sn->spine_cb32;
            const _uint_t PB = 32U;
            _uint_t b0;
            int is_par = (sn->self_flops >= 2.0e6 && F >= 128U && n_act > 1);

            if (!is_par)
            {
                if (tid == 0 && __atomic_load_n(&p->par_err_slot[ep], __ATOMIC_RELAXED) == NICS_OK)
                {
                    _uint_t ci, r;
                    int rc = NICS_OK;
                    memset(M, 0, (size_t)F * ld * sizeof(float));
                    if (p->mf32_has_dscale)
                    {
                        const double *dr = p->mf32_dscale_r, *dc = p->mf32_dscale_c;
                        const _uint_t *cols = sn->cols;
                        _uint_t s0 = sn->s0;
                        for (r = 0; r < sn->nscat; ++r)
                        {
                            const NicsMFScat *sc = &sn->scats[r];
                            _uint_t gr = (sc->r < bs) ? (s0 + sc->r) : cols[sc->r - bs];
                            _uint_t gc = (sc->c < bs) ? (s0 + sc->c) : cols[sc->c - bs];
                            double v = ax[sc->ax_pos] * (dr[gr] * dc[gc]);
                            if (mf32_bad_input(v)) { rc = NICS_ERR_ABNORMAL_VAL; break; }
                            M[(size_t)sc->r * ld + sc->c] = (float)v;
                        }
                    }
                    else
                    {
                        for (r = 0; r < sn->nscat; ++r)
                        {
                            const NicsMFScat *sc = &sn->scats[r];
                            double v = ax[sc->ax_pos];
                            if (mf32_bad_input(v)) { rc = NICS_ERR_ABNORMAL_VAL; break; }
                            M[(size_t)sc->r * ld + sc->c] = (float)v;
                        }
                    }
                    if (rc == NICS_OK)
                    {
                        for (ci = 0; ci < sn->nchild; ++ci)
                        {
                            const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                            const float *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb32 : ch->spine_cb32;
                            mf_extend_add_rows_f32(M, ld, ch_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
                        }
                        rc = mf32_panel_and_copy(ctx, p, sn, M, ld, &p->par_sing_row);
                    }
                    if (rc != NICS_OK)
                        mf_record_err(p, ep, rc, 0, 0);
                    else if (m > 0 && dst_cb)
                    {
                        _uint_t last_b0 = (bs > 0) ? (((bs - 1U) / 32U) * 32U) : 0;
                        mf_sgemm_sub(M + (size_t)bs * ld + bs, ld,
                                     M + (size_t)bs * ld + last_b0, ld,
                                     M + (size_t)last_b0 * ld + bs, ld,
                                     0, m, 0, m, bs - last_b0);
                        for (r = 0; r < m; ++r)
                            memcpy(dst_cb + (size_t)r * sn->m_ld, M + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(float));
                    }
                }
                synced = 0;
                continue;
            }

            if (!synced)
            {
                mf_barrier_wait(p, n_act, &my_gen);
                if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
                ep ^= 1;
            }

            {
                _uint_t z0 = ((_uint_t)tid * F) / (_uint_t)n_act;
                _uint_t z1 = ((_uint_t)(tid + 1) * F) / (_uint_t)n_act;
                if (z0 < z1)
                    memset(M + (size_t)z0 * ld, 0, (size_t)(z1 - z0) * ld * sizeof(float));
            }
            mf_barrier_wait(p, n_act, &my_gen);

            if (tid == 0)
            {
                _uint_t r;
                if (p->mf32_has_dscale)
                {
                    const double *dr = p->mf32_dscale_r, *dc = p->mf32_dscale_c;
                    const _uint_t *cols = sn->cols;
                    _uint_t s0 = sn->s0;
                    for (r = 0; r < sn->nscat; ++r)
                    {
                        const NicsMFScat *sc = &sn->scats[r];
                        _uint_t gr = (sc->r < bs) ? (s0 + sc->r) : cols[sc->r - bs];
                        _uint_t gc = (sc->c < bs) ? (s0 + sc->c) : cols[sc->c - bs];
                        double v = ax[sc->ax_pos] * (dr[gr] * dc[gc]);
                        if (mf32_bad_input(v))
                        {
                            mf_record_err(p, ep, NICS_ERR_ABNORMAL_VAL, 1, ctx->row_perm[s0]);
                            break;
                        }
                        M[(size_t)sc->r * ld + sc->c] = (float)v;
                    }
                }
                else
                {
                    for (r = 0; r < sn->nscat; ++r)
                    {
                        const NicsMFScat *sc = &sn->scats[r];
                        double v = ax[sc->ax_pos];
                        if (mf32_bad_input(v))
                        {
                            mf_record_err(p, ep, NICS_ERR_ABNORMAL_VAL, 1, ctx->row_perm[sn->s0]);
                            break;
                        }
                        M[(size_t)sc->r * ld + sc->c] = (float)v;
                    }
                }
                p->shared_M32 = M;
                p->shared_ld = ld;
            }
            mf_barrier_wait(p, n_act, &my_gen);
            if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
            ep ^= 1;

            {
                _uint_t ci;
                for (ci = 0; ci < sn->nchild; ++ci)
                {
                    const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                    const float *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb32 : ch->spine_cb32;
                    _uint_t cm = ch->m;
                    if (cm >= 32U)
                    {
                        _uint_t r0 = ((_uint_t)tid * cm) / (_uint_t)n_act;
                        _uint_t r1 = ((_uint_t)(tid + 1) * cm) / (_uint_t)n_act;
                        if (r0 < r1)
                            mf_extend_add_rows_f32(M, ld, ch_cb, ch->m_ld, ch->rel, cm, r0, r1);
                        mf_barrier_wait(p, n_act, &my_gen);
                    }
                }
                if (tid == 0)
                {
                    for (ci = 0; ci < sn->nchild; ++ci)
                    {
                        const NicsMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
                        if (ch->m < 32U && ch->m > 0)
                        {
                            const float *ch_cb = (use_lazy_cb && ch->is_spine) ? ch->lazy_cb32 : ch->spine_cb32;
                            mf_extend_add_rows_f32(M, ld, ch_cb, ch->m_ld, ch->rel, ch->m, 0, ch->m);
                        }
                    }
                }
            }

            for (b0 = 0; b0 < bs; b0 += PB)
            {
                _uint_t b1 = b0 + PB;
                if (b1 > bs) b1 = bs;

                mf_barrier_wait(p, n_act, &my_gen);

                if (tid == 0)
                {
                    float *diag_inv32 = p->diag_inv32;
                    _uint_t b;
                    for (b = b0; b < b1; ++b)
                    {
                        float piv = M[(size_t)b * ld + b];
                        float apiv = fabsf(piv), rmax = apiv, inv;
                        _uint_t c, r;
                        for (c = b + 1U; c < b1; ++c)
                        {
                            float av = fabsf(M[(size_t)b * ld + c]);
                            if (av > rmax) rmax = av;
                        }
                        if (mf32_bad_pivot(piv, rmax))
                        {
                            mf_record_err(p, ep, NICS_ERR_NUM_SINGULAR, 1, ctx->row_perm[sn->s0 + b]);
                            break;
                        }
                        inv = 1.0f / piv;
                        diag_inv32[sn->s0 + b] = inv;
                        {
                            const float *u_row = M + (size_t)b * ld;
                            for (r = b + 1U; r < b1; ++r)
                            {
                                float *mr = M + (size_t)r * ld;
                                float lval = mr[b] * inv;
                                mr[b] = lval;
                                if (lval != 0.0f)
                                {
                                    for (c = b + 1U; c < b1; ++c)
                                        mr[c] -= lval * u_row[c];
                                }
                            }
                        }
                    }
                }

                mf_barrier_wait(p, n_act, &my_gen);
                if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
                ep ^= 1;

                if (b1 < F)
                {
                    _uint_t ncol = F - b1;
                    const float *diag_inv32 = p->diag_inv32;
                    {
                        _uint_t r0 = b1 + ((_uint_t)tid * ncol) / (_uint_t)n_act;
                        _uint_t r1 = b1 + ((_uint_t)(tid + 1) * ncol) / (_uint_t)n_act;
                        _uint_t r, b, c;
                        for (r = r0; r < r1; ++r)
                        {
                            float *mr = M + (size_t)r * ld;
                            for (b = b0; b < b1; ++b)
                            {
                                float lval = mr[b] * diag_inv32[sn->s0 + b];
                                mr[b] = lval;
                                if (lval != 0.0f)
                                {
                                    const float *u_row = M + (size_t)b * ld;
                                    for (c = b + 1U; c < b1; ++c)
                                        mr[c] -= lval * u_row[c];
                                }
                            }
                        }
                    }
                    {
                        _uint_t nblk16 = (ncol + 15U) / 16U;
                        _uint_t c0 = b1 + (((_uint_t)tid * nblk16) / (_uint_t)n_act) * 16U;
                        _uint_t c1 = b1 + (((_uint_t)(tid + 1) * nblk16) / (_uint_t)n_act) * 16U;
                        if (c0 > F) c0 = F;
                        if (c1 > F) c1 = F;
                        if (c0 < c1)
                        {
#if defined(NICS_MF_CAN_AVX512)
                            if (mf_use_avx512f())
                                mf_trsm_u12_f32_avx512(M, ld, b0, b1, c0, c1);
                            else
#endif
                            {
                                _uint_t b, r, c;
                                for (b = b0; b < b1; ++b)
                                {
                                    const float *u_b = M + (size_t)b * ld;
                                    for (r = b + 1U; r < b1; ++r)
                                    {
                                        float lval = M[(size_t)r * ld + b];
                                        float *u_r = M + (size_t)r * ld;
                                        if (lval == 0.0f) continue;
                                        for (c = c0; c < c1; ++c) u_r[c] -= lval * u_b[c];
                                    }
                                }
                            }
                            if (ctx->par_check_piv_stab)
                            {
                                _uint_t b, c;
                                for (b = b0; b < b1; ++b)
                                {
                                    float apiv = fabsf(M[(size_t)b * ld + b]);
                                    float thr = apiv * 1e5f;
                                    const float *u_b = M + (size_t)b * ld;
                                    for (c = c0; c < c1; ++c)
                                    {
                                        float av = fabsf(u_b[c]);
                                        if (!isfinite(av) || av > thr)
                                        {
                                            mf_record_err(p, ep, NICS_ERR_NUM_SINGULAR, 1, ctx->row_perm[sn->s0 + b]);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    mf_barrier_wait(p, n_act, &my_gen);
                    if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) break;
                    ep ^= 1;

                    {
                        _uint_t nrow = F - b1;
                        _uint_t blk = 4U;
#if defined(NICS_MF_CAN_AVX512)
                        if (mf_use_avx512f()) blk = 6U;
#endif
                        _uint_t nblk = (nrow + blk - 1U) / blk;
                        _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)n_act) * blk;
                        _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)n_act) * blk;
                        if (r0 > nrow) r0 = nrow;
                        if (r1 > nrow) r1 = nrow;
                        if (r0 < r1)
                        {
                            mf_sgemm_sub(M + (size_t)b1 * ld + b1, ld,
                                         M + (size_t)b1 * ld + b0, ld,
                                         M + (size_t)b0 * ld + b1, ld,
                                         r0, r1, 0, ncol, b1 - b0);
                            if (b1 == bs && m > 0 && dst_cb)
                            {
                                _uint_t r;
                                for (r = r0; r < r1; ++r)
                                    memcpy(dst_cb + (size_t)r * sn->m_ld, M + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(float));
                            }
                        }
                    }
                }
            }

            mf_barrier_wait(p, n_act, &my_gen);
            if (__atomic_load_n(&p->par_err_slot[0], __ATOMIC_ACQUIRE) != NICS_OK ||
                __atomic_load_n(&p->par_err_slot[1], __ATOMIC_ACQUIRE) != NICS_OK) break;
            {
                _uint_t r;
                if (tid == 0)
                {
                    for (r = 0; r < bs; ++r)
                        memcpy(sn->D32 + (size_t)r * sn->bs_ld, M + (size_t)r * ld, (size_t)bs * sizeof(float));
                }
                if (m > 0)
                {
                    _uint_t u0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
                    _uint_t u1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
                    _uint_t l0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                    _uint_t l1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                    for (r = u0; r < u1; ++r)
                        memcpy(sn->U32 + (size_t)r * sn->m_ld, M + (size_t)r * ld + bs, (size_t)m * sizeof(float));
                    for (r = l0; r < l1; ++r)
                        memcpy(sn->L32 + (size_t)r * sn->bs_ld, M + (size_t)(bs + r) * ld, (size_t)bs * sizeof(float));
                }
            }
            mf_barrier_wait(p, n_act, &my_gen);
            synced = 1;
        }
    }
    mf32_leave_ftz_daz(old_csr);
}

int nics_mf32_factor_serial(NicsLUContext *ctx, const _double_t *ax)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t i;
    int rc;
    unsigned int old_csr;
    if (!p) return NICS_ERR_NOT_ANALYZED;
    rc = mf32_ensure_pools(p);
    if (rc != NICS_OK) return rc;
    mf32_prepare_dscale(ctx, p, ax);
    rc = mf32_ensure_worker_bufs(p, 0, p->max_full_cb, p->max_front32_d);
    if (rc != NICS_OK) return rc;

    p->par_ax = ax;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;
    old_csr = mf32_enter_ftz_daz();
    for (i = 0; i < p->nsn; ++i)
    {
        if (p->sns[i].parent == NICS_EMPTY)
        {
            size_t sp_out = 0;
            rc = mf32_run_subtree(ctx, p, i, 0, ax, 0, &sp_out);
            if (rc != NICS_OK)
            {
                mf32_leave_ftz_daz(old_csr);
                p->sub_cbs32_valid = 0;
                p->lazy_cb32_valid = 0;
                ctx->stat[18] = (double)p->par_sing_row;
                return rc;
            }
        }
    }
    mf32_leave_ftz_daz(old_csr);
    p->sub_cbs_valid = 0;
    p->lazy_cb_valid = 0;
    p->sub_cbs32_valid = 0;
    p->lazy_cb32_valid = 0;
    ctx->total_factor_flops = (p->total_flops > 0.0) ? p->total_flops : ctx->stat[3];
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

int nics_mf32_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    int rc;
    if (!p) return NICS_ERR_NOT_ANALYZED;
    rc = mf32_ensure_pools(p);
    if (rc != NICS_OK) return rc;
    mf32_prepare_dscale(ctx, p, ax);
    rc = mf32_ensure_subtree_cbs(p);
    if (rc != NICS_OK) return rc;

    p->par_partial_mode = 0;
    p->par_ax = ax;
    p->par_next_sub = 0;
    p->par_barrier_cnt = 0;
    p->par_barrier_gen = 0;
    p->par_barrier_waiters = 0;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;
    ctx->active_threads = threads;

    nics_parallel_dispatch(ctx, NICS_JOB_MF32_REAL);
    mf_merge_err(p);
    if (p->par_error != NICS_OK)
    {
        p->sub_cbs32_valid = 0;
        p->lazy_cb32_valid = 0;
        ctx->stat[18] = (double)p->par_sing_row;
        return p->par_error;
    }

    p->sub_cbs_valid = 0;
    p->lazy_cb_valid = 0;
    p->sub_cbs32_valid = 1;
    p->lazy_cb32_valid = 0;
    ctx->total_factor_flops = (p->total_flops > 0.0) ? p->total_flops : ctx->stat[3];
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

static int mf32_factor_partial_real(
    NicsLUContext *ctx,
    const _double_t *ax,
    int threads,
    const _uint_t *chg_rows,
    _uint_t n_chg_rows,
    const _uint_t *chg_cols,
    _uint_t n_chg_cols,
    int *did_partial)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t i, nd = 0;
    double dirty_fl = 0.0, total_fl = 0.0;
    double dirty_sub_fl = 0.0, total_sub_fl = 0.0;
    double dirty_sp_fl = 0.0, total_sp_fl = 0.0;
    int mode = 0, rc, use_t;

    if (did_partial) *did_partial = 0;
    if (!p || !ctx->row_inv || !ctx->col_to_step) return NICS_OK;
    if (!p->dirty_sn)
    {
        p->dirty_sn = (uint8_t *)calloc((size_t)p->nsn, sizeof(uint8_t));
        if (!p->dirty_sn) return NICS_OK;
    }
    if (!p->dirty_subs)
    {
        p->dirty_subs = (_uint_t *)malloc((size_t)p->n_subtrees * sizeof(_uint_t));
        if (!p->dirty_subs) return NICS_OK;
    }

    memset(p->dirty_sn, 0, (size_t)p->nsn * sizeof(uint8_t));
    for (i = 0; i < n_chg_rows; ++i)
    {
        _uint_t s = p->r2s[ctx->row_inv[chg_rows[i]]];
        while (s != NICS_EMPTY && !p->dirty_sn[s]) { p->dirty_sn[s] = 1; s = p->sns[s].parent; }
    }
    for (i = 0; i < n_chg_cols; ++i)
    {
        _uint_t s = p->r2s[ctx->col_to_step[chg_cols[i]]];
        while (s != NICS_EMPTY && !p->dirty_sn[s]) { p->dirty_sn[s] = 1; s = p->sns[s].parent; }
    }

    for (i = 0; i < p->nsn; ++i)
    {
        const NicsMFSN *sn = &p->sns[i];
        double fl = sn->self_flops;
        total_fl += fl;
        if (p->dirty_sn[i]) dirty_fl += fl;
        if (sn->is_spine) { total_sp_fl += fl; if (p->dirty_sn[i]) dirty_sp_fl += fl; }
        else              { total_sub_fl += fl; if (p->dirty_sn[i]) dirty_sub_fl += fl; }
    }
    if (total_fl <= 0.0) return NICS_OK;

    if (dirty_fl < 0.55 * total_fl && (total_sp_fl <= 0.0 || dirty_sp_fl < 0.75 * total_sp_fl))
    {
        int pool_ok = 1;
        if (!p->lazy_spine_pool32)
        {
            size_t need = 0, off = 0;
            const size_t cap = (size_t)32ULL * 1024ULL * 1024ULL; /* 128 MB in floats */
            void *np = NULL;
            for (i = 0; i < p->n_spine; ++i)
            {
                const NicsMFSN *sn = &p->sns[p->spine_order[i]];
                if (sn->m > 0) need += (size_t)sn->m * sn->m_ld;
            }
            if (need > cap) pool_ok = 0;
            else if (need > 0)
            {
                if (posix_memalign(&np, 64, need * sizeof(float)) != 0) pool_ok = 0;
                else
                {
                    p->lazy_spine_pool32 = (float *)np;
                    p->lazy_spine_pool32_sz = need;
                    for (i = 0; i < p->n_spine; ++i)
                    {
                        NicsMFSN *sn = &p->sns[p->spine_order[i]];
                        if (sn->m > 0) { sn->lazy_cb32 = p->lazy_spine_pool32 + off; off += (size_t)sn->m * sn->m_ld; }
                        else sn->lazy_cb32 = NULL;
                    }
                }
            }
        }
        if (pool_ok) mode = (p->lazy_cb32_valid && p->sub_cbs32_valid) ? 2 : 1;
    }
    if (mode == 0 && p->sub_cbs32_valid && dirty_fl < 0.80 * total_fl &&
        (total_sub_fl - dirty_sub_fl) >= 0.15 * total_fl)
        mode = 3;
    if (mode == 0) return NICS_OK;

    rc = mf32_ensure_subtree_cbs(p);
    if (rc != NICS_OK) return rc;

    for (i = 0; i < p->n_subtrees; ++i)
    {
        _uint_t s = p->subtrees[i];
        if (p->dirty_sn[s]) p->dirty_subs[nd++] = s;
    }
    p->n_dirty_subs = nd;

    p->par_partial_mode = mode;
    p->par_ax = ax;
    p->par_next_sub = 0;
    p->par_barrier_cnt = 0;
    p->par_barrier_gen = 0;
    p->par_barrier_waiters = 0;
    p->par_error = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;

    use_t = (threads > 1 && ctx->threads_created && ctx->pool_size > 1) ? threads : 1;
    if (use_t > ctx->pool_size) use_t = ctx->pool_size > 0 ? ctx->pool_size : 1;
    ctx->active_threads = use_t;

    if (use_t > 1) nics_parallel_dispatch(ctx, NICS_JOB_MF32_REAL);
    else
    {
        int old_wa = ctx->workers_active;
        ctx->workers_active = 1;
        nics_mf32_worker_entry(ctx, 0);
        ctx->workers_active = old_wa;
    }
    p->par_partial_mode = 0;
    mf_merge_err(p);

    if (p->par_error != NICS_OK)
    {
        p->sub_cbs32_valid = 0;
        p->lazy_cb32_valid = 0;
        ctx->mf32_active = 0;
        ctx->mf32_disabled = 1;
        ctx->stat[18] = (double)p->par_sing_row;
        if (did_partial) *did_partial = 0;
        return NICS_OK;
    }

    p->sub_cbs32_valid = 1;
    p->lazy_cb32_valid = (mode == 1 || mode == 2) ? 1 : 0;
    ctx->mf_dirty = 1;
    ctx->sn_dirty = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
    ctx->stat[15] += 1.0;
    if (did_partial) *did_partial = 1;
    return NICS_OK;
}

/* ============================================================================
 * Wave 8A Part 2: FP32 Triangular Solve + FP64 IR / GMRES(6)-IR
 * ============================================================================ */

#if defined(NICS_MF_CAN_AVX512)
__attribute__((target("avx512f,fma")))
static void mf_l21_4row_f32_avx512(
    const float * __restrict L, _uint_t bld,
    const float * __restrict ys, _uint_t bs,
    _uint_t r0, _uint_t r1,
    const _uint_t * __restrict cols, float * __restrict y,
    const _int_t * __restrict sp_pos, float * __restrict my_acc)
{
    _uint_t i = r0;
    for (; i + 3U < r1; i += 4U)
    {
        const float *l0 = L + (size_t)i * bld;
        const float *l1 = l0 + bld;
        const float *l2 = l1 + bld;
        const float *l3 = l2 + bld;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        _uint_t c = 0, c0, c1, c2, c3;
        float s0, s1, s2, s3;
        for (; c + 15U < bs; c += 16U)
        {
            __m512 yv = _mm512_loadu_ps(ys + c);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(l0 + c), yv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(l1 + c), yv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(l2 + c), yv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(l3 + c), yv, a3);
        }
        s0 = _mm512_reduce_add_ps(a0);
        s1 = _mm512_reduce_add_ps(a1);
        s2 = _mm512_reduce_add_ps(a2);
        s3 = _mm512_reduce_add_ps(a3);
        for (; c < bs; ++c)
        {
            float yv = ys[c];
            s0 += l0[c] * yv; s1 += l1[c] * yv;
            s2 += l2[c] * yv; s3 += l3[c] * yv;
        }
        c0 = cols[i]; c1 = cols[i + 1U]; c2 = cols[i + 2U]; c3 = cols[i + 3U];
        if (sp_pos)
        {
            _int_t p0 = sp_pos[c0], p1 = sp_pos[c1], p2 = sp_pos[c2], p3 = sp_pos[c3];
            if (p0 >= 0) my_acc[p0] += s0; else y[c0] -= s0;
            if (p1 >= 0) my_acc[p1] += s1; else y[c1] -= s1;
            if (p2 >= 0) my_acc[p2] += s2; else y[c2] -= s2;
            if (p3 >= 0) my_acc[p3] += s3; else y[c3] -= s3;
        }
        else
        {
            y[c0] -= s0; y[c1] -= s1; y[c2] -= s2; y[c3] -= s3;
        }
    }
    for (; i < r1; ++i)
    {
        float sum = mf_dot_ps_avx512(L + (size_t)i * bld, ys, bs);
        _uint_t col = cols[i];
        if (sp_pos)
        {
            _int_t sp = sp_pos[col];
            if (sp >= 0) my_acc[sp] += sum;
            else y[col] -= sum;
        }
        else y[col] -= sum;
    }
}

__attribute__((target("avx512f,fma")))
static void mf_u12_4row_sub_f32_avx512(
    const float * __restrict U, _uint_t uld,
    const float * __restrict ztmp, _uint_t m,
    float * __restrict y_s0, _uint_t r0, _uint_t r1)
{
    _uint_t r = r0;
    for (; r + 3U < r1; r += 4U)
    {
        const float *u0 = U + (size_t)r * uld;
        const float *u1 = u0 + uld;
        const float *u2 = u1 + uld;
        const float *u3 = u2 + uld;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        _uint_t q = 0;
        float s0v, s1v, s2v, s3v;
        for (; q + 15U < m; q += 16U)
        {
            __m512 yv = _mm512_loadu_ps(ztmp + q);
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(u0 + q), yv, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(u1 + q), yv, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(u2 + q), yv, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(u3 + q), yv, a3);
        }
        s0v = _mm512_reduce_add_ps(a0);
        s1v = _mm512_reduce_add_ps(a1);
        s2v = _mm512_reduce_add_ps(a2);
        s3v = _mm512_reduce_add_ps(a3);
        for (; q < m; ++q)
        {
            float yv = ztmp[q];
            s0v += u0[q] * yv; s1v += u1[q] * yv;
            s2v += u2[q] * yv; s3v += u3[q] * yv;
        }
        y_s0[r] -= s0v; y_s0[r + 1U] -= s1v;
        y_s0[r + 2U] -= s2v; y_s0[r + 3U] -= s3v;
    }
    for (; r < r1; ++r)
        y_s0[r] -= mf_dot_ps_avx512(U + (size_t)r * uld, ztmp, m);
}
#endif

static inline void mf_l21_4row_f32(
    const float * __restrict L, _uint_t bld,
    const float * __restrict ys, _uint_t bs,
    _uint_t r0, _uint_t r1,
    const _uint_t * __restrict cols, float * __restrict y,
    const _int_t * __restrict sp_pos, float * __restrict my_acc)
{
    _uint_t i = r0;
    if (r0 >= r1) return;
#if defined(NICS_MF_CAN_AVX512)
    if (bs >= 16U && mf_use_avx512f())
    {
        mf_l21_4row_f32_avx512(L, bld, ys, bs, r0, r1, cols, y, sp_pos, my_acc);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (bs >= 8U)
    {
        for (; i + 3U < r1; i += 4U)
        {
            const float *l0 = L + (size_t)i * bld;
            const float *l1 = l0 + bld;
            const float *l2 = l1 + bld;
            const float *l3 = l2 + bld;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            _uint_t c = 0;
            float t[8];
            float s0, s1, s2, s3;
            _uint_t c0, c1, c2, c3;
            for (; c + 7U < bs; c += 8U)
            {
                __m256 yv = _mm256_loadu_ps(ys + c);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(l0 + c), yv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(l1 + c), yv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(l2 + c), yv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(l3 + c), yv, a3);
            }
            _mm256_storeu_ps(t, a0); s0 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a1); s1 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a2); s2 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a3); s3 = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            for (; c < bs; ++c)
            {
                float yv = ys[c];
                s0 += l0[c] * yv; s1 += l1[c] * yv;
                s2 += l2[c] * yv; s3 += l3[c] * yv;
            }
            c0 = cols[i]; c1 = cols[i + 1U]; c2 = cols[i + 2U]; c3 = cols[i + 3U];
            if (sp_pos)
            {
                _int_t p0 = sp_pos[c0], p1 = sp_pos[c1], p2 = sp_pos[c2], p3 = sp_pos[c3];
                if (p0 >= 0) my_acc[p0] += s0; else y[c0] -= s0;
                if (p1 >= 0) my_acc[p1] += s1; else y[c1] -= s1;
                if (p2 >= 0) my_acc[p2] += s2; else y[c2] -= s2;
                if (p3 >= 0) my_acc[p3] += s3; else y[c3] -= s3;
            }
            else
            {
                y[c0] -= s0; y[c1] -= s1; y[c2] -= s2; y[c3] -= s3;
            }
        }
    }
#endif
    for (; i < r1; ++i)
    {
        float sum = mf_dot_ps(L + (size_t)i * bld, ys, bs);
        _uint_t col = cols[i];
        if (sp_pos)
        {
            _int_t sp = sp_pos[col];
            if (sp >= 0) my_acc[sp] += sum;
            else y[col] -= sum;
        }
        else y[col] -= sum;
    }
}

static inline void mf_u12_4row_sub_f32(
    const float * __restrict U, _uint_t uld,
    const float * __restrict ztmp, _uint_t m,
    float * __restrict y_s0, _uint_t r0, _uint_t r1)
{
    _uint_t r = r0;
    if (m == 0 || r0 >= r1) return;
#if defined(NICS_MF_CAN_AVX512)
    if (m >= 16U && mf_use_avx512f())
    {
        mf_u12_4row_sub_f32_avx512(U, uld, ztmp, m, y_s0, r0, r1);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (m >= 8U)
    {
        for (; r + 3U < r1; r += 4U)
        {
            const float *u0 = U + (size_t)r * uld;
            const float *u1 = u0 + uld;
            const float *u2 = u1 + uld;
            const float *u3 = u2 + uld;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            _uint_t q = 0;
            float t[8];
            float s0v, s1v, s2v, s3v;
            for (; q + 7U < m; q += 8U)
            {
                __m256 yv = _mm256_loadu_ps(ztmp + q);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(u0 + q), yv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(u1 + q), yv, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(u2 + q), yv, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(u3 + q), yv, a3);
            }
            _mm256_storeu_ps(t, a0); s0v = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a1); s1v = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a2); s2v = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            _mm256_storeu_ps(t, a3); s3v = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
            for (; q < m; ++q)
            {
                float yv = ztmp[q];
                s0v += u0[q] * yv; s1v += u1[q] * yv;
                s2v += u2[q] * yv; s3v += u3[q] * yv;
            }
            y_s0[r] -= s0v; y_s0[r + 1U] -= s1v;
            y_s0[r + 2U] -= s2v; y_s0[r + 3U] -= s3v;
        }
    }
#endif
    for (; r < r1; ++r)
        y_s0[r] -= mf_dot_ps(U + (size_t)r * uld, ztmp, m);
}

void nics_mf32_solve_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsMFPlan *p = (NicsMFPlan *)ctx->mf_plan;
    int n_act = ctx->active_threads;
    int my_gen = 0;
    _uint_t n = p->n, nsp = p->solve_n_sp_rows;
    float *y = p->solve_y32;
    const double *b = p->solve_b;
    double *x = p->solve_x;
    const float *diag_inv32 = p->diag_inv32;
    const _int_t *sp_pos = p->solve_spine_pos;
    float *my_acc = p->solve_acc32[tid];
    float ztmp_loc[2048];
    float *ztmp = ztmp_loc;
    _uint_t zcap = 2048U;
    _uint_t k, i;

    if (tid >= n_act) return;
    unsigned int old_csr = mf32_enter_ftz_daz();

    /* 1. Parallel scaled gather y32[k] = (float)(b[row_perm[k]] * dscale_r[k] / mf32_bscale) */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *rp = ctx->row_perm;
        double inv_s = 1.0 / p->mf32_bscale;
        if (p->mf32_has_dscale)
        {
            const double *dr = p->mf32_dscale_r;
            for (k = k0; k < k1; ++k) y[k] = (float)((b[rp[k]] * dr[k]) * inv_s);
        }
        else
        {
            for (k = k0; k < k1; ++k) y[k] = (float)(b[rp[k]] * inv_s);
        }
        if (nsp > 0) memset(my_acc, 0, (size_t)nsp * sizeof(float));
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 2. Forward L Phase 1: independent subtrees run lock-free in parallel */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_next_sub, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1U];
        for (q = p0; q < p1; ++q)
        {
            const NicsMFSN *sn = &p->sns[p->solve_sub_sns[q]];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const float *D = sn->D32, *L = sn->L32;
            const _uint_t *cols = sn->cols;
            _uint_t r, c;
            if (bs == 1U)
            {
                float ys = y[s0];
                for (i = 0; i < m; ++i)
                {
                    _uint_t col = cols[i];
                    _int_t sp = sp_pos[col];
                    if (sp >= 0) my_acc[sp] += L[(size_t)i * bld] * ys;
                    else y[col] -= L[(size_t)i * bld] * ys;
                }
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                float v = y[s0 + r];
                const float *dr = D + (size_t)r * bld;
                for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + r] = v;
            }
            if (m > 0)
                mf_l21_4row_f32(L, bld, y + s0, bs, 0, m, cols, y, sp_pos, my_acc);
        }
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 3. Reduce per-worker spine accumulators */
    if (nsp > 0)
    {
        _uint_t j0 = ((_uint_t)tid * nsp) / (_uint_t)n_act;
        _uint_t j1 = ((_uint_t)(tid + 1) * nsp) / (_uint_t)n_act;
        const _uint_t *sp_rows = p->solve_spine_rows;
        _uint_t j;
        int t;
        for (j = j0; j < j1; ++j)
        {
            float s = 0.0f;
            for (t = 0; t < n_act; ++t) s += p->solve_acc32[t][j];
            y[sp_rows[j]] -= s;
        }
    }
    mf_barrier_wait(p, n_act, &my_gen);

    /* 4. Forward L Phase 2: spine nodes in postorder */
    for (i = 0; i < p->n_spine; )
    {
        const NicsMFSN *sn = &p->sns[p->spine_order[i]];
        if (sn->m >= 128U && sn->bs >= 32U)
        {
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const float *D = sn->D32, *L = sn->L32;
            const _uint_t *cols = sn->cols;
            if (tid == 0)
            {
                _uint_t r;
                for (r = 0; r < bs; ++r)
                    y[s0 + r] -= mf_dot_ps(D + (size_t)r * bld, y + s0, r);
            }
            mf_barrier_wait(p, n_act, &my_gen);
            {
                _uint_t r0 = ((_uint_t)tid * m) / (_uint_t)n_act;
                _uint_t r1 = ((_uint_t)(tid + 1) * m) / (_uint_t)n_act;
                mf_l21_4row_f32(L, bld, y + s0, bs, r0, r1, cols, y, NULL, NULL);
            }
            mf_barrier_wait(p, n_act, &my_gen);
            ++i;
        }
        else
        {
            _uint_t j = i;
            while (j < p->n_spine)
            {
                const NicsMFSN *s2 = &p->sns[p->spine_order[j]];
                if (s2->m >= 128U && s2->bs >= 32U) break;
                if (tid == 0)
                {
                    _uint_t bs = s2->bs, m = s2->m, bld = s2->bs_ld, s0 = s2->s0;
                    const float *D = s2->D32, *L = s2->L32;
                    const _uint_t *cols = s2->cols;
                    if (bs == 1U)
                    {
                        float ys = y[s0];
                        _uint_t ri;
                        for (ri = 0; ri < m; ++ri)
                            y[cols[ri]] -= L[(size_t)ri * bld] * ys;
                    }
                    else
                    {
                        _uint_t r;
                        for (r = 0; r < bs; ++r)
                            y[s0 + r] -= mf_dot_ps(D + (size_t)r * bld, y + s0, r);
                        if (m > 0)
                            mf_l21_4row_f32(L, bld, y + s0, bs, 0, m, cols, y, NULL, NULL);
                    }
                }
                ++j;
            }
            mf_barrier_wait(p, n_act, &my_gen);
            i = j;
        }
    }

    /* Middle-Woodbury correction in double precision when active */
    if (nics_inc_mwb_active(ctx))
    {
        if (tid == 0 && p->solve_y)
        {
            double *yd = p->solve_y;
            for (k = 0; k < n; ++k) yd[k] = (double)y[k];
            mf32_leave_ftz_daz(old_csr);
            nics_inc_mwb_apply_y(ctx, yd);
            old_csr = mf32_enter_ftz_daz();
            for (k = 0; k < n; ++k) y[k] = (float)yd[k];
        }
        mf_barrier_wait(p, n_act, &my_gen);
    }

    /* 5. Backward U Phase 1: spine nodes in reverse postorder */
    for (i = p->n_spine; i > 0; )
    {
        const NicsMFSN *sn = &p->sns[p->spine_order[i - 1U]];
        if (sn->m >= 128U && sn->bs >= 32U)
        {
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const float *D = sn->D32, *U = sn->U32;
            const _uint_t *cols = sn->cols;
            _uint_t r0, r1;
            if (m > zcap)
            {
                float *nz = (float *)malloc((size_t)m * sizeof(float));
                if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
            }
            r0 = ((_uint_t)tid * bs) / (_uint_t)n_act;
            r1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)n_act;
            if (m <= zcap)
            {
                _uint_t q;
                for (q = 0; q < m; ++q) ztmp[q] = y[cols[q]];
                mf_u12_4row_sub_f32(U, uld, ztmp, m, y + s0, r0, r1);
            }
            else
            {
                _uint_t ru, q;
                for (ru = r0; ru < r1; ++ru)
                {
                    const float *ur = U + (size_t)ru * uld;
                    float s = 0.0f;
                    for (q = 0; q < m; ++q) s += ur[q] * y[cols[q]];
                    y[s0 + ru] -= s;
                }
            }
            mf_barrier_wait(p, n_act, &my_gen);
            if (tid == 0)
            {
                _int_t r;
                for (r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r;
                    float v = y[s0 + ru] - mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                    y[s0 + ru] = v * diag_inv32[s0 + ru];
                }
            }
            mf_barrier_wait(p, n_act, &my_gen);
            --i;
        }
        else
        {
            _uint_t j = i;
            while (j > 0)
            {
                const NicsMFSN *s2 = &p->sns[p->spine_order[j - 1U]];
                if (s2->m >= 128U && s2->bs >= 32U) break;
                if (tid == 0)
                {
                    _uint_t bs = s2->bs, m = s2->m, bld = s2->bs_ld, uld = s2->m_ld, s0 = s2->s0;
                    const float *D = s2->D32, *U = s2->U32;
                    const _uint_t *cols = s2->cols;
                    if (bs == 1U)
                    {
                        float v = y[s0];
                        _uint_t q;
                        for (q = 0; q < m; ++q) v -= U[q] * y[cols[q]];
                        y[s0] = v * diag_inv32[s0];
                    }
                    else
                    {
                        if (m > zcap)
                        {
                            float *nz = (float *)malloc((size_t)m * sizeof(float));
                            if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
                        }
                        if (m > 0 && m <= zcap)
                        {
                            _uint_t q;
                            _int_t r;
                            for (q = 0; q < m; ++q) ztmp[q] = y[cols[q]];
                            mf_u12_4row_sub_f32(U, uld, ztmp, m, y + s0, 0, bs);
                            for (r = (_int_t)bs - 1; r >= 0; --r)
                            {
                                _uint_t ru = (_uint_t)r;
                                float v = y[s0 + ru] - mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                                y[s0 + ru] = v * diag_inv32[s0 + ru];
                            }
                        }
                        else
                        {
                            _int_t r;
                            for (r = (_int_t)bs - 1; r >= 0; --r)
                            {
                                _uint_t ru = (_uint_t)r, q;
                                float v = y[s0 + ru];
                                const float *ur = U + (size_t)ru * uld;
                                for (q = 0; q < m; ++q) v -= ur[q] * y[cols[q]];
                                v -= mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                                y[s0 + ru] = v * diag_inv32[s0 + ru];
                            }
                        }
                    }
                }
                --j;
            }
            mf_barrier_wait(p, n_act, &my_gen);
            i = j;
        }
    }

    /* 6. Backward U Phase 2: independent subtrees run lock-free in parallel */
    for (;;)
    {
        int idx = __atomic_fetch_add(&p->par_error, 1, __ATOMIC_RELAXED);
        _uint_t p0, p1, q;
        if (idx >= (int)p->n_subtrees) break;
        p0 = p->solve_sub_off[idx];
        p1 = p->solve_sub_off[idx + 1U];
        for (q = p1; q > p0; --q)
        {
            const NicsMFSN *sn = &p->sns[p->solve_sub_sns[q - 1U]];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const float *D = sn->D32, *U = sn->U32;
            const _uint_t *cols = sn->cols;
            if (bs == 1U)
            {
                float v = y[s0];
                _uint_t j;
                for (j = 0; j < m; ++j) v -= U[j] * y[cols[j]];
                y[s0] = v * diag_inv32[s0];
                continue;
            }
            if (m > zcap)
            {
                float *nz = (float *)malloc((size_t)m * sizeof(float));
                if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
            }
            if (m > 0 && m <= zcap)
            {
                _uint_t j;
                _int_t r;
                for (j = 0; j < m; ++j) ztmp[j] = y[cols[j]];
                mf_u12_4row_sub_f32(U, uld, ztmp, m, y + s0, 0, bs);
                for (r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r;
                    float v = y[s0 + ru] - mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                    y[s0 + ru] = v * diag_inv32[s0 + ru];
                }
            }
            else
            {
                _int_t r;
                for (r = (_int_t)bs - 1; r >= 0; --r)
                {
                    _uint_t ru = (_uint_t)r, j;
                    float v = y[s0 + ru];
                    const float *ur = U + (size_t)ru * uld;
                    for (j = 0; j < m; ++j) v -= ur[j] * y[cols[j]];
                    v -= mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                    y[s0 + ru] = v * diag_inv32[s0 + ru];
                }
            }
        }
    }
    if (ztmp != ztmp_loc) free(ztmp);
    mf_barrier_wait(p, n_act, &my_gen);

    /* 7. Parallel rescaled scatter x[col_perm[k]] = (double)y32[k] * mf32_bscale * dscale_c[k] */
    {
        _uint_t k0 = ((_uint_t)tid * n) / (_uint_t)n_act;
        _uint_t k1 = ((_uint_t)(tid + 1) * n) / (_uint_t)n_act;
        const _uint_t *cp = ctx->col_perm;
        double s = p->mf32_bscale;
        if (p->mf32_has_dscale)
        {
            const double *dc = p->mf32_dscale_c;
            for (k = k0; k < k1; ++k) x[cp[k]] = (double)y[k] * (s * dc[k]);
        }
        else
        {
            for (k = k0; k < k1; ++k) x[cp[k]] = (double)y[k] * s;
        }
    }
    mf32_leave_ftz_daz(old_csr);
}

int nics_mf32_solve_raw(NicsLUContext *ctx, const double *b, double *x, int trans)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t n = ctx ? ctx->n : 0, k, s;
    double bmax = 0.0, inv_s;
    float *y;
    const float *diag_inv32;
    unsigned int old_csr;

    if (!p || !p->lu_pool32 || !p->diag_inv32 || !p->solve_y32)
        return NICS_ERR_NOT_FACTORIZED;
    if (n == 0) return NICS_OK;

    if (p->mf32_has_dscale)
    {
        if (!trans)
        {
            const _uint_t *rp = ctx->row_perm;
            const double *dr = p->mf32_dscale_r;
            for (k = 0; k < n; ++k)
            {
                double av = fabs(b[rp[k]] * dr[k]);
                if (!isfinite(av)) return NICS_ERR_ABNORMAL_VAL;
                if (av > bmax) bmax = av;
            }
        }
        else
        {
            const _uint_t *cp = ctx->col_perm;
            const double *dc = p->mf32_dscale_c;
            for (k = 0; k < n; ++k)
            {
                double av = fabs(b[cp[k]] * dc[k]);
                if (!isfinite(av)) return NICS_ERR_ABNORMAL_VAL;
                if (av > bmax) bmax = av;
            }
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            double av = fabs(b[k]);
            if (!isfinite(av)) return NICS_ERR_ABNORMAL_VAL;
            if (av > bmax) bmax = av;
        }
    }
    if (bmax == 0.0)
    {
        memset(x, 0, (size_t)n * sizeof(double));
        return NICS_OK;
    }
    p->mf32_bscale = bmax;
    inv_s = 1.0 / bmax;

    /* Parallel hybrid FP32 solve for large MF matrices */
    if (!trans && p->lu_pool_sz >= 2000000ULL &&
        ctx->threads_created && ctx->pool_size > 1 && p->n_subtrees >= 2)
    {
        int nt = ctx->pool_size;
        if (nt > 256) nt = 256;
        if (mf_build_solve_plan(p, nt) == NICS_OK && p->solve_ready == 1)
        {
            int t, ok = 1;
            _uint_t nsp = p->solve_n_sp_rows;
            for (t = 0; t < nt; ++t)
            {
                if (!p->solve_acc32[t])
                {
                    p->solve_acc32[t] = (float *)calloc((nsp ? (size_t)nsp : 1U), sizeof(float));
                    if (!p->solve_acc32[t]) { ok = 0; break; }
                }
            }
            if (ok)
            {
                p->solve_b = b;
                p->solve_x = x;
                p->par_next_sub = 0;
                p->par_error = 0;
                p->par_barrier_cnt = 0;
                p->par_barrier_gen = 0;
                p->par_barrier_waiters = 0;
                ctx->active_threads = nt;
                nics_parallel_dispatch(ctx, NICS_JOB_MF32_SOLVE);
                return NICS_OK;
            }
        }
    }

    y = p->solve_y32;
    diag_inv32 = p->diag_inv32;
    old_csr = mf32_enter_ftz_daz();

    if (!trans)
    {
        float ztmp_loc[2048];
        float *ztmp = ztmp_loc;
        _uint_t zcap = 2048U;
        if (p->mf32_has_dscale)
        {
            const _uint_t *rp = ctx->row_perm;
            const double *dr = p->mf32_dscale_r;
            for (k = 0; k < n; ++k) y[k] = (float)((b[rp[k]] * dr[k]) * inv_s);
        }
        else
        {
            for (k = 0; k < n; ++k) y[k] = (float)(b[ctx->row_perm[k]] * inv_s);
        }
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const float *D = sn->D32, *L = sn->L32;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            if (bs == 1U)
            {
                float ys = y[s0];
                for (i = 0; i < m; ++i)
                    y[cols[i]] -= L[(size_t)i * bld] * ys;
                continue;
            }
            for (r = 0; r < bs; ++r)
            {
                const float *dr = D + (size_t)r * bld;
                if (r >= 16U)
                    y[s0 + r] -= mf_dot_ps(dr, y + s0, r);
                else
                {
                    float v = y[s0 + r];
                    for (c = 0; c < r; ++c) v -= dr[c] * y[s0 + c];
                    y[s0 + r] = v;
                }
            }
            if (m > 0)
                mf_l21_4row_f32(L, bld, y + s0, bs, 0, m, cols, y, NULL, NULL);
        }
        if (nics_inc_mwb_active(ctx) && p->solve_y)
        {
            double *yd = p->solve_y;
            for (k = 0; k < n; ++k) yd[k] = (double)y[k];
            mf32_leave_ftz_daz(old_csr);
            nics_inc_mwb_apply_y(ctx, yd);
            old_csr = mf32_enter_ftz_daz();
            for (k = 0; k < n; ++k) y[k] = (float)yd[k];
        }
        for (s = p->nsn; s > 0; --s)
        {
            const NicsMFSN *sn = &p->sns[s - 1U];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const float *D = sn->D32, *U = sn->U32;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (bs == 1U)
            {
                float v = y[s0];
                _uint_t i;
                for (i = 0; i < m; ++i) v -= U[i] * y[cols[i]];
                y[s0] = v * diag_inv32[s0];
                continue;
            }
            if (m > 0)
            {
                if (m > zcap)
                {
                    float *nz = (float *)malloc((size_t)m * sizeof(float));
                    if (nz) { if (ztmp != ztmp_loc) free(ztmp); ztmp = nz; zcap = m; }
                }
                if (m <= zcap)
                {
                    _uint_t i;
                    for (i = 0; i < m; ++i) ztmp[i] = y[cols[i]];
                    mf_u12_4row_sub_f32(U, uld, ztmp, m, y + s0, 0, bs);
                    for (r = (_int_t)bs - 1; r >= 0; --r)
                    {
                        _uint_t ru = (_uint_t)r;
                        float v = y[s0 + ru] - mf_dot_ps(D + (size_t)ru * bld + ru + 1U, y + s0 + ru + 1U, bs - ru - 1U);
                        y[s0 + ru] = v * diag_inv32[s0 + ru];
                    }
                    continue;
                }
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                _uint_t ru = (_uint_t)r, c, i;
                float v = y[s0 + ru];
                const float *dr = D + (size_t)ru * bld;
                if (m > 0)
                {
                    const float *ur = U + (size_t)ru * uld;
                    for (i = 0; i < m; ++i) v -= ur[i] * y[cols[i]];
                }
                for (c = ru + 1U; c < bs; ++c) v -= dr[c] * y[s0 + c];
                y[s0 + ru] = v * diag_inv32[s0 + ru];
            }
        }
        if (ztmp != ztmp_loc) free(ztmp);
        if (p->mf32_has_dscale)
        {
            const _uint_t *cp = ctx->col_perm;
            const double *dc = p->mf32_dscale_c;
            for (k = 0; k < n; ++k) x[cp[k]] = (double)y[k] * (bmax * dc[k]);
        }
        else
        {
            for (k = 0; k < n; ++k) x[ctx->col_perm[k]] = (double)y[k] * bmax;
        }
    }
    else
    {
        /* U^T y = b, L^T z = y */
        if (p->mf32_has_dscale)
        {
            const _uint_t *cp = ctx->col_perm;
            const double *dc = p->mf32_dscale_c;
            for (k = 0; k < n; ++k) y[k] = (float)(b[cp[k]] * (dc[k] * inv_s));
        }
        else
        {
            for (k = 0; k < n; ++k) y[k] = (float)(b[ctx->col_perm[k]] * inv_s);
        }
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsMFSN *sn = &p->sns[s];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, uld = sn->m_ld, s0 = sn->s0;
            const float *D = sn->D32, *U = sn->U32;
            const _uint_t *cols = sn->cols;
            _uint_t r, c, i;
            for (r = 0; r < bs; ++r)
            {
                float yr = y[s0 + r] * diag_inv32[s0 + r];
                y[s0 + r] = yr;
                for (c = r + 1U; c < bs; ++c)
                    y[s0 + c] -= D[(size_t)r * bld + c] * yr;
                if (m > 0)
                {
                    const float *ur = U + (size_t)r * uld;
                    for (i = 0; i < m; ++i) y[cols[i]] -= ur[i] * yr;
                }
            }
        }
        for (s = p->nsn; s > 0; --s)
        {
            const NicsMFSN *sn = &p->sns[s - 1U];
            _uint_t bs = sn->bs, m = sn->m, bld = sn->bs_ld, s0 = sn->s0;
            const float *D = sn->D32, *L = sn->L32;
            const _uint_t *cols = sn->cols;
            _int_t r;
            if (m > 0)
            {
                _uint_t i, c;
                for (i = 0; i < m; ++i)
                {
                    float yc = y[cols[i]];
                    const float *lr = L + (size_t)i * bld;
                    for (c = 0; c < bs; ++c) y[s0 + c] -= lr[c] * yc;
                }
            }
            for (r = (_int_t)bs - 1; r >= 0; --r)
            {
                float yr = y[s0 + (_uint_t)r];
                _int_t c;
                for (c = r - 1; c >= 0; --c)
                    y[s0 + (_uint_t)c] -= D[(size_t)r * bld + (_uint_t)c] * yr;
            }
        }
        if (p->mf32_has_dscale)
        {
            const _uint_t *rp = ctx->row_perm;
            const double *dr = p->mf32_dscale_r;
            for (k = 0; k < n; ++k) x[rp[k]] = (double)y[k] * (bmax * dr[k]);
        }
        else
        {
            for (k = 0; k < n; ++k) x[ctx->row_perm[k]] = (double)y[k] * bmax;
        }
    }
    mf32_leave_ftz_daz(old_csr);
    return NICS_OK;
}

static void mf32_vec_norms(const double *v, _uint_t n, double *out_l2, double *out_linf)
{
    double vmax = 0.0, s2 = 0.0;
    _uint_t i;
    for (i = 0; i < n; ++i)
    {
        double av = fabs(v[i]);
        if (!isfinite(av)) { *out_l2 = av; *out_linf = av; return; }
        if (av > vmax) vmax = av;
    }
    if (vmax == 0.0) { *out_l2 = 0.0; *out_linf = 0.0; return; }
    for (i = 0; i < n; ++i)
    {
        double t = v[i] / vmax;
        s2 += t * t;
    }
    *out_linf = vmax;
    *out_l2 = vmax * sqrt(s2);
}

static inline int mf32_ir_converged(double r2, double r_inf, double b2, double b_inf)
{
    return isfinite(r2) && isfinite(r_inf) && (r2 / b2) < 1e-10 && (r_inf / b_inf) < 1e-9;
}

static void mf32_compute_res(
    const NicsLUContext *ctx,
    const double *ax64,
    const double *b_in,
    const double *x,
    double *r,
    double *out_r2,
    double *out_rinf)
{
    _uint_t n = ctx->n, i;
    const _uint_t *ap = ctx->a_ap;
    const _uint_t *ai = ctx->a_ai;
    if (!nics_inc_mwb_active(ctx))
    {
        double s2 = 0.0, rmax = 0.0;
        for (i = 0; i < n; ++i)
        {
            double s = b_in[i], av;
            size_t p0 = ap[i], p1 = ap[i + 1U], pt;
            for (pt = p0; pt < p1; ++pt) s -= ax64[pt] * x[ai[pt]];
            r[i] = s;
            av = fabs(s);
            s2 += s * s;
            if (av > rmax) rmax = av;
        }
        if (!isfinite(s2) || !isfinite(rmax) ||
            (rmax > 0.0 && (s2 == 0.0 || s2 > 1e200 || s2 < 1e-200)))
            mf32_vec_norms(r, n, out_r2, out_rinf);
        else
        {
            *out_rinf = rmax;
            *out_r2 = sqrt(s2);
        }
        return;
    }
    for (i = 0; i < n; ++i)
    {
        double s = b_in[i];
        size_t p0 = ap[i], p1 = ap[i + 1U], pt;
        for (pt = p0; pt < p1; ++pt) s -= ax64[pt] * x[ai[pt]];
        r[i] = s;
    }
    nics_inc_mwb_sub_ax(ctx, x, r);
    mf32_vec_norms(r, n, out_r2, out_rinf);
}

static int mf32_fallback_fp64_solve(NicsLUContext *ctx, const double *ax64, const double *b_in, double *x)
{
    int rc;
    ctx->mf32_disabled = 1;
    ctx->mf32_active = 0;
    if (nics_inc_mwb_active(ctx))
    {
        rc = nics_inc_materialize_if_wb(ctx);
    }
    else
    {
        int use_t = (ctx->active_threads > 1 && ctx->threads_created && ctx->pool_size > 1) ? ctx->active_threads : 1;
        if (use_t > ctx->pool_size && ctx->pool_size > 0) use_t = ctx->pool_size;
        if (use_t > 1)
            rc = nics_mf_factor_parallel(ctx, ax64, use_t);
        else
        {
            ctx->active_threads = 1;
            rc = nics_mf_factor_serial(ctx, ax64);
        }
        if (rc == NICS_OK)
        {
            ctx->mf_dirty = 1;
            ctx->sn_dirty = 0;
            ctx->det_valid = 0;
            ctx->cond_buf_valid = 0;
        }
    }
    if (rc != NICS_OK) return rc;
    return nics_mf_solve_real(ctx, b_in, x, 0);
}

int nics_mf32_solve_and_refine(
    NicsLUContext *ctx,
    const double *ax64,
    const double *b,
    double *x,
    int allow_fallback,
    int max_steps_override)
{
    NicsMFPlan *p = ctx ? (NicsMFPlan *)ctx->mf_plan : NULL;
    _uint_t n = ctx ? ctx->n : 0, i;
    const double *b_in = b;
    double *r, *dx;
    double b2 = 0.0, b_inf = 0.0, r2 = 0.0, r_inf = 0.0, rel = 1e300;
    int max_steps, iter_done = 0, rc;

    if (!p || !ax64 || !b || !x) return NICS_ERR_ARGUMENT;
    if (n == 0) return NICS_OK;

    if (p->ir_cap_n < n)
    {
        free(p->ir_r); p->ir_r = NULL;
        free(p->ir_dx); p->ir_dx = NULL;
        free(p->ir_b_save); p->ir_b_save = NULL;
        p->ir_cap_n = 0;
        p->ir_r = (double *)malloc((size_t)n * sizeof(double));
        p->ir_dx = (double *)malloc((size_t)n * sizeof(double));
        p->ir_b_save = (double *)malloc((size_t)n * sizeof(double));
        if (!p->ir_r || !p->ir_dx || !p->ir_b_save)
        {
            free(p->ir_r); p->ir_r = NULL;
            free(p->ir_dx); p->ir_dx = NULL;
            free(p->ir_b_save); p->ir_b_save = NULL;
            return NICS_ERR_OOM;
        }
        p->ir_cap_n = n;
    }
    r = p->ir_r;
    dx = p->ir_dx;
    if (b == x)
    {
        memcpy(p->ir_b_save, b, (size_t)n * sizeof(double));
        b_in = p->ir_b_save;
    }

    {
        double bs2 = 0.0, bmx = 0.0;
        for (i = 0; i < n; ++i)
        {
            double v = b_in[i], av = fabs(v);
            bs2 += v * v;
            if (av > bmx) bmx = av;
        }
        if (!isfinite(bs2) || !isfinite(bmx) ||
            (bmx > 0.0 && (bs2 == 0.0 || bs2 > 1e200 || bs2 < 1e-200)))
            mf32_vec_norms(b_in, n, &b2, &b_inf);
        else
        {
            b_inf = bmx;
            b2 = sqrt(bs2);
        }
    }
    if (!isfinite(b2) || !isfinite(b_inf)) return NICS_ERR_ABNORMAL_VAL;
    if (b2 == 0.0 || b_inf == 0.0)
    {
        memset(x, 0, (size_t)n * sizeof(double));
        return NICS_OK;
    }

    max_steps = (max_steps_override > 0) ? max_steps_override : 6;

    /* Initial FP32 solve */
    rc = nics_mf32_solve_raw(ctx, b_in, x, 0);
    if (rc != NICS_OK)
        return allow_fallback ? mf32_fallback_fp64_solve(ctx, ax64, b_in, x) : rc;

    mf32_compute_res(ctx, ax64, b_in, x, r, &r2, &r_inf);
    if (mf32_ir_converged(r2, r_inf, b2, b_inf)) return NICS_OK;
    rel = (isfinite(r2) && isfinite(r_inf)) ? (r2 / b2) : 1e300;

    /* Plain FP64 IR (up to min(2, max_steps) steps when initial residual is reasonable) */
    if (isfinite(rel) && rel < 0.05)
    {
        int ir_cap = (max_steps < 2) ? max_steps : 2;
        int it;
        for (it = 0; it < ir_cap; ++it)
        {
            double prev_rel = rel, rel_new;
            rc = nics_mf32_solve_raw(ctx, r, dx, 0);
            if (rc != NICS_OK) break;
            for (i = 0; i < n; ++i) x[i] += dx[i];
            iter_done++;
            mf32_compute_res(ctx, ax64, b_in, x, r, &r2, &r_inf);
            if (mf32_ir_converged(r2, r_inf, b2, b_inf)) return NICS_OK;
            rel_new = (isfinite(r2) && isfinite(r_inf)) ? (r2 / b2) : 1e300;
            if (!isfinite(rel_new) || rel_new >= prev_rel)
            {
                for (i = 0; i < n; ++i) x[i] -= dx[i];
                mf32_compute_res(ctx, ax64, b_in, x, r, &r2, &r_inf);
                rel = (isfinite(r2) && isfinite(r_inf)) ? (r2 / b2) : 1e300;
                break;
            }
            rel = rel_new;
            if (rel_new >= 0.08 * prev_rel) break;
        }
    }

    /* Escalate to right-preconditioned GMRES(m), m <= 6 */
    if (isfinite(rel) && !mf32_ir_converged(r2, r_inf, b2, b_inf) && r2 > 0.0 && iter_done < max_steps)
    {
        int m = max_steps - iter_done;
        if (m > 6) m = 6;
        if (p->ir_gmres_cap_n < n)
        {
            free(p->ir_gmres_v); p->ir_gmres_v = NULL;
            free(p->ir_gmres_z); p->ir_gmres_z = NULL;
            free(p->ir_gmres_w); p->ir_gmres_w = NULL;
            p->ir_gmres_cap_n = 0;
            p->ir_gmres_v = (double *)malloc((size_t)7U * (size_t)n * sizeof(double));
            p->ir_gmres_z = (double *)malloc((size_t)6U * (size_t)n * sizeof(double));
            p->ir_gmres_w = (double *)malloc((size_t)n * sizeof(double));
            if (!p->ir_gmres_v || !p->ir_gmres_z || !p->ir_gmres_w)
            {
                free(p->ir_gmres_v); p->ir_gmres_v = NULL;
                free(p->ir_gmres_z); p->ir_gmres_z = NULL;
                free(p->ir_gmres_w); p->ir_gmres_w = NULL;
                return allow_fallback ? mf32_fallback_fp64_solve(ctx, ax64, b_in, x) : NICS_ERR_OOM;
            }
            p->ir_gmres_cap_n = n;
        }
        {
            double *V = p->ir_gmres_v;
            double *Z = p->ir_gmres_z;
            double *w = p->ir_gmres_w;
            double H[7][6];
            double cs[6], sn[6], g[7], gy[6];
            const _uint_t *ap = ctx->a_ap;
            const _uint_t *ai = ctx->a_ai;
            double inv_r2 = 1.0 / r2;
            int j, k, pass, k_done = 0, bs_ok = 1;

            memset(H, 0, sizeof(H));
            memset(cs, 0, sizeof(cs));
            memset(sn, 0, sizeof(sn));
            memset(g, 0, sizeof(g));
            memset(gy, 0, sizeof(gy));
            for (i = 0; i < n; ++i) V[i] = r[i] * inv_r2;
            g[0] = r2;

            for (j = 0; j < m; ++j)
            {
                double *vj = V + (size_t)j * (size_t)n;
                double *zj = Z + (size_t)j * (size_t)n;
                double *vj1 = V + (size_t)(j + 1) * (size_t)n;
                double h_next = 0.0, w_inf = 0.0, den, t;

                rc = nics_mf32_solve_raw(ctx, vj, zj, 0);
                if (rc != NICS_OK) break;

                for (i = 0; i < n; ++i)
                {
                    double s = 0.0;
                    size_t p0 = ap[i], p1 = ap[i + 1U], pt;
                    for (pt = p0; pt < p1; ++pt) s += ax64[pt] * zj[ai[pt]];
                    w[i] = s;
                }
                nics_inc_mwb_add_ax(ctx, zj, w);

                for (pass = 0; pass < 2; ++pass)
                {
                    for (k = 0; k <= j; ++k)
                    {
                        const double *vk = V + (size_t)k * (size_t)n;
                        double h = mf_dot_pd(vk, w, n);
                        H[k][j] += h;
                        for (i = 0; i < n; ++i) w[i] -= h * vk[i];
                    }
                }
                mf32_vec_norms(w, n, &h_next, &w_inf);
                H[j + 1][j] = h_next;
                if (h_next > 0.0 && isfinite(h_next))
                {
                    double inv_h = 1.0 / h_next;
                    for (i = 0; i < n; ++i) vj1[i] = w[i] * inv_h;
                }
                for (k = 0; k < j; ++k)
                {
                    t = cs[k] * H[k][j] + sn[k] * H[k + 1][j];
                    H[k + 1][j] = -sn[k] * H[k][j] + cs[k] * H[k + 1][j];
                    H[k][j] = t;
                }
                den = hypot(H[j][j], H[j + 1][j]);
                if (den == 0.0) { cs[j] = 1.0; sn[j] = 0.0; }
                else { cs[j] = H[j][j] / den; sn[j] = H[j + 1][j] / den; }
                H[j][j] = cs[j] * H[j][j] + sn[j] * H[j + 1][j];
                H[j + 1][j] = 0.0;
                t = cs[j] * g[j] + sn[j] * g[j + 1];
                g[j + 1] = -sn[j] * g[j] + cs[j] * g[j + 1];
                g[j] = t;
                k_done = j + 1;
                if (!isfinite(h_next) || h_next == 0.0 || fabs(g[j + 1]) / b2 < 1e-10)
                    break;
            }

            if (k_done > 0)
            {
                for (j = k_done - 1; j >= 0; --j)
                {
                    double s = g[j];
                    for (k = j + 1; k < k_done; ++k) s -= H[j][k] * gy[k];
                    if (fabs(H[j][j]) <= 1e-300 || !isfinite(s)) { bs_ok = 0; break; }
                    gy[j] = s / H[j][j];
                }
                if (bs_ok)
                {
                    for (k = 0; k < k_done; ++k)
                    {
                        const double *zk = Z + (size_t)k * (size_t)n;
                        double yk = gy[k];
                        for (i = 0; i < n; ++i) x[i] += yk * zk[i];
                    }
                    mf32_compute_res(ctx, ax64, b_in, x, r, &r2, &r_inf);
                }
            }
        }
    }

    if (mf32_ir_converged(r2, r_inf, b2, b_inf))
        return NICS_OK;

    if (allow_fallback)
        return mf32_fallback_fp64_solve(ctx, ax64, b_in, x);

    return NICS_ERR_NUM_SINGULAR;
}

int nics_mf32_verify_probe(NicsLUContext *ctx, const double *csr_ax)
{
    _uint_t n, i;
    double *x_t, *b_t, *x_out;
    int max_st, rc;
    if (!ctx || !csr_ax) return NICS_ERR_ARGUMENT;
    n = ctx->n;
    if (n == 0) return NICS_OK;

    x_t = (double *)malloc((size_t)n * sizeof(double));
    b_t = (double *)malloc((size_t)n * sizeof(double));
    x_out = (double *)malloc((size_t)n * sizeof(double));
    if (!x_t || !b_t || !x_out)
    {
        free(x_t); free(b_t); free(x_out);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
        x_t[i] = 1.0 + 0.01 * (double)((int)(i % 17U) - 8);
    for (i = 0; i < n; ++i)
    {
        double s = 0.0;
        size_t p0 = ctx->a_ap[i], p1 = ctx->a_ap[i + 1U], pt;
        for (pt = p0; pt < p1; ++pt) s += csr_ax[pt] * x_t[ctx->a_ai[pt]];
        b_t[i] = s;
    }

    max_st = (ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 450.0) ? 4 : 2;
    rc = nics_mf32_solve_and_refine(ctx, csr_ax, b_t, x_out, 0, max_st);
    free(x_t);
    free(b_t);
    free(x_out);
    return rc;
}

int nics_mf32_materialize_fp64(NicsLUContext *ctx)
{
    const double *ax64;
    int rc;
    if (!ctx || !ctx->mf32_active) return NICS_OK;
    if (nics_inc_mwb_active(ctx))
    {
        int saved_dis = ctx->mf32_disabled;
        ctx->mf32_disabled = 1;
        ctx->mf32_active = 0;
        rc = nics_inc_materialize_if_wb(ctx);
        ctx->mf32_disabled = saved_dis;
        return rc;
    }
    ax64 = nics_inc_get_base_ax(ctx);
    if (!ax64) return NICS_OK;
    if (ctx->active_threads > 1 && ctx->threads_created && ctx->pool_size > 1)
    {
        int use_t = ctx->active_threads;
        if (use_t > ctx->pool_size) use_t = ctx->pool_size;
        rc = nics_mf_factor_parallel(ctx, ax64, use_t);
    }
    else
    {
        ctx->active_threads = 1;
        rc = nics_mf_factor_serial(ctx, ax64);
    }
    if (rc == NICS_OK)
    {
        ctx->mf32_active = 0;
        ctx->mf_dirty = 1;
        ctx->sn_dirty = 0;
        ctx->det_valid = 0;
        ctx->cond_buf_valid = 0;
    }
    return rc;
}
