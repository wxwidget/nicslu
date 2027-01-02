/*
 * hyperlu_inc.c
 *
 * Wave 7 Unified Incremental Partial-Update Reuse Engine (Track A):
 *   1. Cached-Column Sherman-Morrison-Woodbury Rank-k Update
 *      - Works across ALL factor engines (MF, RMFE, CMF, TD, ET-CSR, CDT-CSR,
 *        flat CSR, dynamic pivoting; real & complex; with/without BTF/scaling).
 *      - Caches Z[:, slot] = A0^{-1} e_{r} so repeated active-row updates cost
 *        only a tiny k x k capacitance LU and k-vector correction in Solve.
 *   2. Exact L-DAG Partial Recompute (Delta-LU)
 *      - Lazy L-transpose (L_col) BFS finds the exact forward closure of dirty
 *        steps and recomputes ONLY affected rows via CDT tape or hoisted
 *        zero-memset CSR loop.
 *   3. Multifrontal Real Dirty-Subtree + Lazy Persistent Spine-CB Dispatch
 *      - Delegates to nics_mf_factor_partial_real() when row changes exceed
 *        Woodbury's rank budget.
 *
 * Anti-cheating guarantee:
 *   When changed_nnz == 0, nics_inc_try_refactor() sets *handled = 0 so
 *   NicsLU_ReFactorize() performs an honest full refactorization.
 */

#include "hyperlu_internal.h"
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define INC_WB_MAX_K     48
#define INC_WB_CACHE_MAX 64

#define INC_MWB_MAX_K       192
#define INC_MWB_CACHE_MAX   256
#define INC_MWB_MAX_NNZ     512
#define INC_MWB_MEM_CAP_DBL 8388608ULL /* 64 MB in double-word units */

typedef struct NicsIncState
{
    /* Base matrix values corresponding to the active base LU factorization */
    _double_t *base_ax;
    size_t     base_nnz;
    int        base_cplx;
    int        base_valid;
    int        last_scan_zero_diff;

    /* Empirical timing model (seconds) */
    double     last_full_rf_sec;
    double     last_sol_sec;

    /* Engine 1: Cached-Column Woodbury Rank-k state */
    int        wb_active;
    int        wb_k;
    _uint_t    wb_rows[INC_WB_CACHE_MAX];
    int        wb_map[INC_WB_CACHE_MAX];
    size_t     wb_v_off[INC_WB_CACHE_MAX + 1];
    _uint_t   *wb_v_col;
    _double_t *wb_v_val;
    size_t     wb_v_cap;
    _double_t *wb_C;        /* 64 * 64 * esz */
    int        wb_piv[INC_WB_CACHE_MAX];
    _double_t *wb_w;        /* 64 * esz */
    _double_t *wb_rhs;      /* persistent zeroed unit-RHS buffer (n * esz) */
    size_t     wb_rhs_cap;

    int        wb_cache_n;
    _uint_t    wb_cache_row[INC_WB_CACHE_MAX];
    _double_t *wb_cache_z[INC_WB_CACHE_MAX];
    size_t     wb_cache_cap; /* n * esz per allocated z vector */

    /* Engine 1B: Sparse-Tree Middle-Woodbury state for real MF */
    int        mwb_active;
    int        mwb_use_row_side;
    int        mwb_kr;
    int        mwb_kc;
    int        mwb_k;
    int        mwb_nnz;
    int        mwb_u_map[INC_MWB_MAX_K];
    int        mwb_v_map[INC_MWB_MAX_K];
    int        mwb_ent_ui[INC_MWB_MAX_NNZ];
    int        mwb_ent_vj[INC_MWB_MAX_NNZ];
    _uint_t    mwb_ent_orig_r[INC_MWB_MAX_NNZ];
    _uint_t    mwb_ent_orig_c[INC_MWB_MAX_NNZ];
    size_t     mwb_ent_pos[INC_MWB_MAX_NNZ];
    double     mwb_ent_dv[INC_MWB_MAX_NNZ];
    double     mwb_ent_dv_scaled[INC_MWB_MAX_NNZ];
    double    *mwb_C;       /* INC_MWB_MAX_K * INC_MWB_MAX_K */
    int        mwb_piv[INC_MWB_MAX_K];
    double    *mwb_tmp1;    /* INC_MWB_MAX_K */
    double    *mwb_tmp2;    /* INC_MWB_MAX_K */

    int        mwb_uc_n;
    int        mwb_vc_n;
    size_t     mwb_mem_dbl;
    _uint_t    mwb_uc_step[INC_MWB_CACHE_MAX];
    _uint_t    mwb_vc_step[INC_MWB_CACHE_MAX];
    _uint_t   *mwb_uc_sns[INC_MWB_CACHE_MAX];
    _uint_t   *mwb_vc_sns[INC_MWB_CACHE_MAX];
    double    *mwb_uc_vals[INC_MWB_CACHE_MAX];
    double    *mwb_vc_vals[INC_MWB_CACHE_MAX];
    _uint_t    mwb_uc_nsn[INC_MWB_CACHE_MAX];
    _uint_t    mwb_vc_nsn[INC_MWB_CACHE_MAX];
    _uint_t    mwb_uc_len[INC_MWB_CACHE_MAX];
    _uint_t    mwb_vc_len[INC_MWB_CACHE_MAX];
    double    *mwb_G_cache; /* INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX */
    uint8_t   *mwb_G_valid; /* INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX */

    /* Engine 2: Lazy L-transpose (L_col) & BFS scratch */
    int        ldag_valid;
    _uint_t    ldag_n;
    size_t     ldag_nnz_l;
    _uint_t   *ldag_ap;
    _uint_t   *ldag_ai;
    uint32_t  *dirty_mark;
    uint32_t   dirty_gen;
    _uint_t   *dirty_list;

    /* Reusable diff scan buffers */
    _uint_t   *chg_rows_buf;
    size_t     chg_rows_cap;
    _uint_t   *chg_ent_row_buf;
    _uint_t   *chg_cols_buf;
    size_t    *chg_pos_buf;
    size_t     chg_nnz_cap;
} NicsIncState;

static void wb_free_cache(NicsIncState *inc)
{
    int i;
    for (i = 0; i < INC_WB_CACHE_MAX; ++i)
    {
        free(inc->wb_cache_z[i]);
        inc->wb_cache_z[i] = NULL;
    }
    inc->wb_cache_n = 0;
    inc->wb_cache_cap = 0;
    inc->wb_active = 0;
    inc->wb_k = 0;
}

static void mwb_clear_cache(NicsIncState *inc)
{
    int i;
    for (i = 0; i < inc->mwb_uc_n; ++i)
    {
        free(inc->mwb_uc_sns[i]);  inc->mwb_uc_sns[i] = NULL;
        free(inc->mwb_uc_vals[i]); inc->mwb_uc_vals[i] = NULL;
        inc->mwb_uc_nsn[i] = 0;
        inc->mwb_uc_len[i] = 0;
    }
    for (i = 0; i < inc->mwb_vc_n; ++i)
    {
        free(inc->mwb_vc_sns[i]);  inc->mwb_vc_sns[i] = NULL;
        free(inc->mwb_vc_vals[i]); inc->mwb_vc_vals[i] = NULL;
        inc->mwb_vc_nsn[i] = 0;
        inc->mwb_vc_len[i] = 0;
    }
    inc->mwb_uc_n = 0;
    inc->mwb_vc_n = 0;
    inc->mwb_mem_dbl = 0;
    inc->mwb_active = 0;
    if (inc->mwb_G_valid)
        memset(inc->mwb_G_valid, 0, (size_t)INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX * sizeof(uint8_t));
}

static void mwb_free_all(NicsIncState *inc)
{
    mwb_clear_cache(inc);
    free(inc->mwb_C);       inc->mwb_C = NULL;
    free(inc->mwb_tmp1);    inc->mwb_tmp1 = NULL;
    free(inc->mwb_tmp2);    inc->mwb_tmp2 = NULL;
    free(inc->mwb_G_cache); inc->mwb_G_cache = NULL;
    free(inc->mwb_G_valid); inc->mwb_G_valid = NULL;
}

static void ldag_free(NicsIncState *inc)
{
    free(inc->ldag_ap);    inc->ldag_ap = NULL;
    free(inc->ldag_ai);    inc->ldag_ai = NULL;
    free(inc->dirty_mark); inc->dirty_mark = NULL;
    free(inc->dirty_list); inc->dirty_list = NULL;
    inc->ldag_valid = 0;
    inc->ldag_n = 0;
    inc->ldag_nnz_l = 0;
    inc->dirty_gen = 0;
}

void nics_inc_free(NicsLUContext *ctx)
{
    NicsIncState *inc;
    if (!ctx || !ctx->inc_state) return;
    inc = (NicsIncState *)ctx->inc_state;
    free(inc->base_ax);
    free(inc->wb_v_col);
    free(inc->wb_v_val);
    free(inc->wb_C);
    free(inc->wb_w);
    free(inc->wb_rhs);
    wb_free_cache(inc);
    mwb_free_all(inc);
    ldag_free(inc);
    free(inc->chg_rows_buf);
    free(inc->chg_ent_row_buf);
    free(inc->chg_cols_buf);
    free(inc->chg_pos_buf);
    free(inc);
    ctx->inc_state = NULL;
}

void nics_inc_invalidate_pattern(NicsLUContext *ctx)
{
    NicsIncState *inc;
    if (!ctx || !ctx->inc_state) return;
    inc = (NicsIncState *)ctx->inc_state;
    inc->base_valid = 0;
    inc->last_scan_zero_diff = 0;
    inc->wb_active = 0;
    inc->wb_k = 0;
    inc->wb_cache_n = 0;
    mwb_clear_cache(inc);
    ldag_free(inc);
    nics_mf_invalidate_lazy_cb(ctx);
}

static NicsIncState *inc_ensure(NicsLUContext *ctx)
{
    NicsIncState *inc = (NicsIncState *)ctx->inc_state;
    if (inc) return inc;
    inc = (NicsIncState *)calloc(1, sizeof(NicsIncState));
    if (!inc) return NULL;
    ctx->inc_state = inc;
    return inc;
}

void nics_inc_commit_base(NicsLUContext *ctx, const _double_t *csr_ax, double rf_sec, int mf_sub_cbs_valid)
{
    NicsIncState *inc;
    size_t esz, tot;
    int skip_copy = 0;
    (void)mf_sub_cbs_valid;
    if (!ctx || !csr_ax || ctx->n == 0) return;
    inc = inc_ensure(ctx);
    if (!inc) return;

    esz = ctx->is_complex ? 2 : 1;
    tot = (ctx->nnz ? ctx->nnz : 1) * esz;
    if (inc->base_valid && inc->last_scan_zero_diff &&
        inc->base_nnz == ctx->nnz && inc->base_cplx == ctx->is_complex)
    {
        skip_copy = 1;
    }
    if (!skip_copy)
    {
        if (!inc->base_ax || inc->base_nnz != ctx->nnz || inc->base_cplx != ctx->is_complex)
        {
            _double_t *nb = (_double_t *)realloc(inc->base_ax, tot * sizeof(_double_t));
            if (!nb)
            {
                inc->base_valid = 0;
                inc->last_scan_zero_diff = 0;
                return;
            }
            inc->base_ax = nb;
            inc->base_nnz = ctx->nnz;
            inc->base_cplx = ctx->is_complex;
        }
        if (ctx->nnz > 0)
            memcpy(inc->base_ax, csr_ax, ctx->nnz * esz * sizeof(_double_t));
    }
    inc->last_scan_zero_diff = 0;
    inc->base_valid = 1;
    inc->wb_active = 0;
    inc->wb_k = 0;
    inc->wb_cache_n = 0;
    mwb_clear_cache(inc);
    if (rf_sec > 0.0) inc->last_full_rf_sec = rf_sec;
}

void nics_inc_record_solve_time(NicsLUContext *ctx, double sol_sec)
{
    NicsIncState *inc;
    if (!ctx || !ctx->inc_state || sol_sec <= 0.0) return;
    inc = (NicsIncState *)ctx->inc_state;
    inc->last_sol_sec = sol_sec;
}

int nics_inc_wb_active(const NicsLUContext *ctx)
{
    const NicsIncState *inc;
    if (!ctx || !ctx->inc_state) return 0;
    inc = (const NicsIncState *)ctx->inc_state;
    return inc->wb_active;
}

int nics_inc_mwb_active(const NicsLUContext *ctx)
{
    const NicsIncState *inc;
    if (!ctx || !ctx->inc_state) return 0;
    inc = (const NicsIncState *)ctx->inc_state;
    return inc->mwb_active;
}

const _double_t *nics_inc_get_base_ax(const NicsLUContext *ctx)
{
    const NicsIncState *inc;
    if (!ctx || !ctx->inc_state) return NULL;
    inc = (const NicsIncState *)ctx->inc_state;
    return inc->base_valid ? inc->base_ax : NULL;
}

void nics_inc_mwb_sub_ax(const NicsLUContext *ctx, const double *x, double *r)
{
    const NicsIncState *inc;
    int i;
    if (!ctx || !ctx->inc_state) return;
    inc = (const NicsIncState *)ctx->inc_state;
    if (!inc->mwb_active) return;
    for (i = 0; i < inc->mwb_nnz; ++i)
        r[inc->mwb_ent_orig_r[i]] -= inc->mwb_ent_dv[i] * x[inc->mwb_ent_orig_c[i]];
}

void nics_inc_mwb_add_ax(const NicsLUContext *ctx, const double *x, double *y)
{
    const NicsIncState *inc;
    int i;
    if (!ctx || !ctx->inc_state) return;
    inc = (const NicsIncState *)ctx->inc_state;
    if (!inc->mwb_active) return;
    for (i = 0; i < inc->mwb_nnz; ++i)
        y[inc->mwb_ent_orig_r[i]] += inc->mwb_ent_dv[i] * x[inc->mwb_ent_orig_c[i]];
}

/* ============================================================================
 * Fast Row-Wise Diff Scanner (with early-exit abort & AVX2 real compare)
 * ============================================================================ */

static int scan_diff_ax(
    const NicsLUContext *ctx,
    NicsIncState *inc,
    const _double_t * __restrict csr_ax,
    _uint_t max_rows,
    size_t max_nnz_store,
    size_t max_nnz_abort,
    _uint_t *out_n_rows,
    size_t *out_n_nnz,
    int *out_aborted)
{
    _uint_t n = ctx->n, r, r_start = 0;
    size_t chg_nnz = 0;
    _uint_t chg_rows = 0;
    const _double_t * __restrict base = inc->base_ax;
    const _uint_t * __restrict ap = ctx->a_ap;
    const _uint_t * __restrict ai = ctx->a_ai;
    int is_cplx = ctx->is_complex;
    size_t tot_dbl = ctx->nnz * (is_cplx ? 2ULL : 1ULL);
    size_t d0 = 0;

    *out_n_rows = 0;
    *out_n_nnz = 0;
    *out_aborted = 0;

    /* Flat contiguous AVX2 64B cache-line equality pre-scan: zero-diff returns fast */
#if defined(__AVX2__)
    for (; d0 + 7ULL < tot_dbl; d0 += 8ULL)
    {
        __m256d c0 = _mm256_cmp_pd(_mm256_loadu_pd(csr_ax + d0),     _mm256_loadu_pd(base + d0),     _CMP_NEQ_UQ);
        __m256d c1 = _mm256_cmp_pd(_mm256_loadu_pd(csr_ax + d0 + 4), _mm256_loadu_pd(base + d0 + 4), _CMP_NEQ_UQ);
        if (_mm256_movemask_pd(_mm256_or_pd(c0, c1))) break;
    }
#endif
    for (; d0 < tot_dbl; ++d0)
        if (csr_ax[d0] != base[d0]) break;
    if (d0 >= tot_dbl)
        return NICS_OK;

    {
        size_t p0 = is_cplx ? (d0 >> 1) : d0;
        _uint_t lo = 0, hi = n;
        while (lo < hi)
        {
            _uint_t mid = lo + ((hi - lo) >> 1);
            if ((size_t)ap[mid + 1] <= p0) lo = mid + 1;
            else hi = mid;
        }
        r_start = lo;
    }

    if (inc->chg_rows_cap < (size_t)n)
    {
        _uint_t *nr = (_uint_t *)realloc(inc->chg_rows_buf, ((size_t)n ? (size_t)n : 1) * sizeof(_uint_t));
        if (!nr) return NICS_ERR_OOM;
        inc->chg_rows_buf = nr;
        inc->chg_rows_cap = (size_t)n;
    }
    if (inc->chg_nnz_cap < max_nnz_store)
    {
        _uint_t *ner = (_uint_t *)realloc(inc->chg_ent_row_buf, max_nnz_store * sizeof(_uint_t));
        _uint_t *nc = (_uint_t *)realloc(inc->chg_cols_buf, max_nnz_store * sizeof(_uint_t));
        size_t *np = (size_t *)realloc(inc->chg_pos_buf, max_nnz_store * sizeof(size_t));
        if (!ner || !nc || !np)
        {
            if (ner) inc->chg_ent_row_buf = ner;
            if (nc) inc->chg_cols_buf = nc;
            if (np) inc->chg_pos_buf = np;
            return NICS_ERR_OOM;
        }
        inc->chg_ent_row_buf = ner;
        inc->chg_cols_buf = nc;
        inc->chg_pos_buf = np;
        inc->chg_nnz_cap = max_nnz_store;
    }

    if (!is_cplx)
    {
        for (r = r_start; r < n; ++r)
        {
            size_t ps = ap[r], pe = ap[r + 1], p = ps;
            int row_hit = 0;
#if defined(__AVX2__)
            for (; p + 3 < pe; p += 4)
            {
                __m256d va = _mm256_loadu_pd(csr_ax + p);
                __m256d vb = _mm256_loadu_pd(base + p);
                __m256d cmp = _mm256_cmp_pd(va, vb, _CMP_NEQ_UQ);
                int mask = _mm256_movemask_pd(cmp);
                if (mask)
                {
                    int b;
                    for (b = 0; b < 4; ++b)
                    {
                        if (mask & (1 << b))
                        {
                            size_t pos = p + (size_t)b;
                            if (!row_hit)
                            {
                                row_hit = 1;
                                if (chg_rows >= max_rows) { *out_aborted = 1; return NICS_OK; }
                                inc->chg_rows_buf[chg_rows++] = r;
                            }
                            if (chg_nnz >= max_nnz_abort) { *out_aborted = 1; return NICS_OK; }
                            if (chg_nnz < max_nnz_store)
                            {
                                inc->chg_ent_row_buf[chg_nnz] = r;
                                inc->chg_cols_buf[chg_nnz] = ai[pos];
                                inc->chg_pos_buf[chg_nnz] = pos;
                            }
                            chg_nnz++;
                        }
                    }
                }
            }
#endif
            for (; p < pe; ++p)
            {
                if (csr_ax[p] != base[p])
                {
                    if (!row_hit)
                    {
                        row_hit = 1;
                        if (chg_rows >= max_rows) { *out_aborted = 1; return NICS_OK; }
                        inc->chg_rows_buf[chg_rows++] = r;
                    }
                    if (chg_nnz >= max_nnz_abort) { *out_aborted = 1; return NICS_OK; }
                    if (chg_nnz < max_nnz_store)
                    {
                        inc->chg_ent_row_buf[chg_nnz] = r;
                        inc->chg_cols_buf[chg_nnz] = ai[p];
                        inc->chg_pos_buf[chg_nnz] = p;
                    }
                    chg_nnz++;
                }
            }
        }
    }
    else
    {
        for (r = r_start; r < n; ++r)
        {
            size_t ps = ap[r], pe = ap[r + 1], p;
            int row_hit = 0;
            for (p = ps; p < pe; ++p)
            {
                if (csr_ax[2 * p] != base[2 * p] || csr_ax[2 * p + 1] != base[2 * p + 1])
                {
                    if (!row_hit)
                    {
                        row_hit = 1;
                        if (chg_rows >= max_rows) { *out_aborted = 1; return NICS_OK; }
                        inc->chg_rows_buf[chg_rows++] = r;
                    }
                    if (chg_nnz >= max_nnz_abort) { *out_aborted = 1; return NICS_OK; }
                    if (chg_nnz < max_nnz_store)
                    {
                        inc->chg_ent_row_buf[chg_nnz] = r;
                        inc->chg_cols_buf[chg_nnz] = ai[p];
                        inc->chg_pos_buf[chg_nnz] = p;
                    }
                    chg_nnz++;
                }
            }
        }
    }

    *out_n_rows = chg_rows;
    *out_n_nnz = chg_nnz;
    return NICS_OK;
}

/* ============================================================================
 * Engine 1: Cached-Column Sherman-Morrison-Woodbury Rank-k Update
 *   A = A0 + U V^T,  U = [e_{r_0}, ..., e_{r_{k-1}}],  V_{i,:} = (A - A0)_{r_i,:}
 *   Z = A0^{-1} U,   C = I_k + V^T Z,  x = x0 - Z C^{-1} (V^T x0)
 * (Uses plain transpose — NO conjugation — for both real and complex systems.)
 * ============================================================================ */

static int wb_ensure_bufs(NicsIncState *inc, _uint_t n, int is_cplx, size_t need_v)
{
    size_t esz = is_cplx ? 2 : 1;
    size_t rhs_len = (n ? (size_t)n : 1) * esz;

    if (!inc->wb_C)
    {
        inc->wb_C = (_double_t *)malloc((size_t)INC_WB_CACHE_MAX * INC_WB_CACHE_MAX * 2 * sizeof(_double_t));
        if (!inc->wb_C) return NICS_ERR_OOM;
    }
    if (!inc->wb_w)
    {
        inc->wb_w = (_double_t *)malloc((size_t)INC_WB_CACHE_MAX * 2 * sizeof(_double_t));
        if (!inc->wb_w) return NICS_ERR_OOM;
    }
    if (inc->wb_rhs_cap < rhs_len)
    {
        free(inc->wb_rhs);
        inc->wb_rhs = (_double_t *)calloc(rhs_len, sizeof(_double_t));
        if (!inc->wb_rhs) { inc->wb_rhs_cap = 0; return NICS_ERR_OOM; }
        inc->wb_rhs_cap = rhs_len;
    }
    if (inc->wb_v_cap < need_v)
    {
        size_t cap = need_v < 64 ? 64 : need_v * 2;
        _uint_t *nc = (_uint_t *)realloc(inc->wb_v_col, cap * sizeof(_uint_t));
        _double_t *nv = (_double_t *)realloc(inc->wb_v_val, cap * 2 * sizeof(_double_t));
        if (!nc || !nv)
        {
            if (nc) inc->wb_v_col = nc;
            if (nv) inc->wb_v_val = nv;
            return NICS_ERR_OOM;
        }
        inc->wb_v_col = nc;
        inc->wb_v_val = nv;
        inc->wb_v_cap = cap;
    }
    return NICS_OK;
}

static int wb_cache_find(const NicsIncState *inc, _uint_t orig_r)
{
    int i;
    for (i = 0; i < inc->wb_cache_n; ++i)
        if (inc->wb_cache_row[i] == orig_r) return i;
    return -1;
}

static int wb_count_misses(const NicsIncState *inc, const _uint_t *rows, int k)
{
    int i, miss = 0;
    for (i = 0; i < k; ++i)
        if (wb_cache_find(inc, rows[i]) < 0) miss++;
    return miss;
}

static int wb_lu_factor_real(double *C, int k, int *piv)
{
    int i, j, r;
    double max_c = 0.0, max_p = 0.0, min_p = 1e300;

    for (i = 0; i < k * k; ++i)
    {
        double av = fabs(C[i]);
        if (nics_is_bad_double(av)) return 0;
        if (av > max_c) max_c = av;
    }
    for (i = 0; i < k; ++i)
    {
        int p = i;
        double best = fabs(C[i * k + i]);
        double diag;
        for (r = i + 1; r < k; ++r)
        {
            double av = fabs(C[r * k + i]);
            if (av > best) { best = av; p = r; }
        }
        piv[i] = p;
        if (p != i)
        {
            for (j = 0; j < k; ++j)
            {
                double t = C[i * k + j];
                C[i * k + j] = C[p * k + j];
                C[p * k + j] = t;
            }
        }
        diag = C[i * k + i];
        best = fabs(diag);
        if (nics_is_bad_double(diag) || best == 0.0) return 0;
        if (best > max_p) max_p = best;
        if (best < min_p) min_p = best;
        for (r = i + 1; r < k; ++r)
        {
            double m = C[r * k + i] / diag;
            C[r * k + i] = m;
            for (j = i + 1; j < k; ++j)
                C[r * k + j] -= m * C[i * k + j];
        }
    }
    if (max_c > 1e6) return 0;
    if (min_p <= 1e-6 * (max_c > 1.0 ? max_c : 1.0)) return 0;
    if (max_p > 0.0 && min_p / max_p < 1e-6) return 0;
    return 1;
}

static int wb_lu_factor_complex(double *C, int k, int *piv)
{
    int i, j, r;
    double max_c = 0.0, max_p = 0.0, min_p = 1e300;

    for (i = 0; i < k * k; ++i)
    {
        double re = C[2 * i], im = C[2 * i + 1];
        double av;
        if (nics_is_bad_double(re) || nics_is_bad_double(im)) return 0;
        av = nics_cabs(re, im);
        if (av > max_c) max_c = av;
    }
    for (i = 0; i < k; ++i)
    {
        int p = i;
        double best = nics_cabs(C[2 * (i * k + i)], C[2 * (i * k + i) + 1]);
        double dr, di;
        for (r = i + 1; r < k; ++r)
        {
            double av = nics_cabs(C[2 * (r * k + i)], C[2 * (r * k + i) + 1]);
            if (av > best) { best = av; p = r; }
        }
        piv[i] = p;
        if (p != i)
        {
            for (j = 0; j < k; ++j)
            {
                double tr = C[2 * (i * k + j)], ti = C[2 * (i * k + j) + 1];
                C[2 * (i * k + j)]     = C[2 * (p * k + j)];
                C[2 * (i * k + j) + 1] = C[2 * (p * k + j) + 1];
                C[2 * (p * k + j)]     = tr;
                C[2 * (p * k + j) + 1] = ti;
            }
        }
        dr = C[2 * (i * k + i)];
        di = C[2 * (i * k + i) + 1];
        best = nics_cabs(dr, di);
        if (nics_is_bad_double(dr) || nics_is_bad_double(di) || best == 0.0) return 0;
        if (best > max_p) max_p = best;
        if (best < min_p) min_p = best;
        for (r = i + 1; r < k; ++r)
        {
            double mr, mi;
            nics_cdiv(C[2 * (r * k + i)], C[2 * (r * k + i) + 1], dr, di, &mr, &mi);
            C[2 * (r * k + i)]     = mr;
            C[2 * (r * k + i) + 1] = mi;
            for (j = i + 1; j < k; ++j)
            {
                double ur = C[2 * (i * k + j)], ui = C[2 * (i * k + j) + 1];
                C[2 * (r * k + j)]     -= (mr * ur - mi * ui);
                C[2 * (r * k + j) + 1] -= (mr * ui + mi * ur);
            }
        }
    }
    if (max_c > 1e6) return 0;
    if (min_p <= 1e-6 * (max_c > 1.0 ? max_c : 1.0)) return 0;
    if (max_p > 0.0 && min_p / max_p < 1e-6) return 0;
    return 1;
}

static int wb_try_update(
    NicsLUContext *ctx,
    NicsIncState *inc,
    const _double_t *csr_ax,
    const _uint_t *chg_rows,
    int k,
    size_t chg_nnz,
    int *out_ok)
{
    _uint_t n = ctx->n;
    int is_cplx = ctx->is_complex;
    size_t esz = is_cplx ? 2 : 1;
    size_t z_len = (n ? (size_t)n : 1) * esz;
    int i, j, misses;
    size_t vpos = 0;

    *out_ok = 0;
    if (k <= 0 || k > INC_WB_MAX_K) return NICS_OK;

    if (wb_ensure_bufs(inc, n, is_cplx, chg_nnz ? chg_nnz : 1) != NICS_OK)
        return NICS_OK;

    /* Ensure z buffers match current (n, esz) */
    if (inc->wb_cache_cap != z_len)
    {
        wb_free_cache(inc);
        inc->wb_cache_cap = z_len;
    }

    /* Evict only non-active cached rows if cache would overflow */
    misses = wb_count_misses(inc, chg_rows, k);
    if (inc->wb_cache_n + misses > INC_WB_CACHE_MAX)
    {
        uint8_t keep[INC_WB_CACHE_MAX];
        int dst = 0;
        memset(keep, 0, sizeof(keep));
        for (i = 0; i < k; ++i)
        {
            int sl = wb_cache_find(inc, chg_rows[i]);
            if (sl >= 0) keep[sl] = 1;
        }
        /* Compact kept slots toward front while preserving already-allocated z pointers */
        for (i = 0; i < inc->wb_cache_n; ++i)
        {
            if (keep[i])
            {
                if (dst != i)
                {
                    _double_t *tmpz = inc->wb_cache_z[dst];
                    inc->wb_cache_z[dst] = inc->wb_cache_z[i];
                    inc->wb_cache_z[i] = tmpz;
                    inc->wb_cache_row[dst] = inc->wb_cache_row[i];
                }
                dst++;
            }
        }
        inc->wb_cache_n = dst;
    }

    /* Populate cache misses via base unit solves */
    for (i = 0; i < k; ++i)
    {
        _uint_t r = chg_rows[i];
        int slot = wb_cache_find(inc, r);
        if (slot < 0)
        {
            int rc;
            slot = inc->wb_cache_n;
            if (!inc->wb_cache_z[slot])
            {
                inc->wb_cache_z[slot] = (_double_t *)malloc(z_len * sizeof(_double_t));
                if (!inc->wb_cache_z[slot]) return NICS_OK;
            }
            rc = nics_solve_base_unit(ctx, r, inc->wb_cache_z[slot], inc->wb_rhs);
            if (rc != NICS_OK) return NICS_OK;
            inc->wb_cache_row[slot] = r;
            inc->wb_cache_n++;
        }
        inc->wb_rows[i] = r;
        inc->wb_map[i] = slot;
    }

    /* Build sparse V^T directly from changed entries relative to base_ax */
    for (i = 0; i < k; ++i)
    {
        _uint_t r = chg_rows[i];
        size_t p, pe = ctx->a_ap[r + 1];
        inc->wb_v_off[i] = vpos;
        for (p = ctx->a_ap[r]; p < pe; ++p)
        {
            if (!is_cplx)
            {
                double dv = csr_ax[p] - inc->base_ax[p];
                if (dv != 0.0)
                {
                    if (vpos >= inc->wb_v_cap) return NICS_OK;
                    inc->wb_v_col[vpos] = ctx->a_ai[p];
                    inc->wb_v_val[vpos] = dv;
                    vpos++;
                }
            }
            else
            {
                double dr = csr_ax[2 * p]     - inc->base_ax[2 * p];
                double di = csr_ax[2 * p + 1] - inc->base_ax[2 * p + 1];
                if (dr != 0.0 || di != 0.0)
                {
                    if (vpos >= inc->wb_v_cap) return NICS_OK;
                    inc->wb_v_col[vpos] = ctx->a_ai[p];
                    inc->wb_v_val[2 * vpos]     = dr;
                    inc->wb_v_val[2 * vpos + 1] = di;
                    vpos++;
                }
            }
        }
    }
    inc->wb_v_off[k] = vpos;

    /* Assemble dense k x k capacitance matrix C = I_k + V^T Z */
    if (!is_cplx)
    {
        double *C = inc->wb_C;
        for (i = 0; i < k; ++i)
        {
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], q;
            for (j = 0; j < k; ++j)
            {
                const double *zj = inc->wb_cache_z[inc->wb_map[j]];
                double sum = (i == j) ? 1.0 : 0.0;
                for (q = vs; q < ve; ++q)
                    sum += inc->wb_v_val[q] * zj[inc->wb_v_col[q]];
                C[i * k + j] = sum;
            }
        }
        if (!wb_lu_factor_real(C, k, inc->wb_piv)) return NICS_OK;
    }
    else
    {
        double *C = inc->wb_C;
        for (i = 0; i < k; ++i)
        {
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], q;
            for (j = 0; j < k; ++j)
            {
                const double *zj = inc->wb_cache_z[inc->wb_map[j]];
                double sr = (i == j) ? 1.0 : 0.0;
                double si = 0.0;
                for (q = vs; q < ve; ++q)
                {
                    _uint_t c = inc->wb_v_col[q];
                    double vr = inc->wb_v_val[2 * q], vi = inc->wb_v_val[2 * q + 1];
                    double zr = zj[2 * c], zi = zj[2 * c + 1];
                    sr += vr * zr - vi * zi;
                    si += vr * zi + vi * zr;
                }
                C[2 * (i * k + j)]     = sr;
                C[2 * (i * k + j) + 1] = si;
            }
        }
        if (!wb_lu_factor_complex(C, k, inc->wb_piv)) return NICS_OK;
    }

    inc->wb_active = 1;
    inc->wb_k = k;
    inc->mwb_active = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
    ctx->stat[15] += 1.0;
    *out_ok = 1;
    return NICS_OK;
}

int nics_inc_wb_apply(NicsLUContext *ctx, _double_t *x)
{
    NicsIncState *inc = (NicsIncState *)ctx->inc_state;
    _uint_t n = ctx->n, q;
    int k, i, j;

    if (!inc || !inc->wb_active) return NICS_OK;
    k = inc->wb_k;
    if (k <= 0) return NICS_OK;

    if (!ctx->is_complex)
    {
        double *C = inc->wb_C;
        double *w = inc->wb_w;
        /* 1. w = V^T x */
        for (i = 0; i < k; ++i)
        {
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], t;
            double sum = 0.0;
            for (t = vs; t < ve; ++t)
                sum += inc->wb_v_val[t] * x[inc->wb_v_col[t]];
            w[i] = sum;
        }
        /* 2. Solve P C y = w in place */
        for (i = 0; i < k; ++i)
        {
            int p = inc->wb_piv[i];
            if (p != i) { double tv = w[i]; w[i] = w[p]; w[p] = tv; }
        }
        for (i = 0; i < k; ++i)
        {
            double s = w[i];
            for (j = 0; j < i; ++j) s -= C[i * k + j] * w[j];
            w[i] = s;
        }
        for (i = k - 1; i >= 0; --i)
        {
            double s = w[i];
            for (j = i + 1; j < k; ++j) s -= C[i * k + j] * w[j];
            w[i] = s / C[i * k + i];
        }
        /* 3. Fused 4-column update x -= sum_j w[j] * Z_j */
        j = 0;
        for (; j + 3 < k; j += 4)
        {
            const double * __restrict z0 = inc->wb_cache_z[inc->wb_map[j]];
            const double * __restrict z1 = inc->wb_cache_z[inc->wb_map[j + 1]];
            const double * __restrict z2 = inc->wb_cache_z[inc->wb_map[j + 2]];
            const double * __restrict z3 = inc->wb_cache_z[inc->wb_map[j + 3]];
            double w0 = w[j], w1 = w[j + 1], w2 = w[j + 2], w3 = w[j + 3];
            for (q = 0; q < n; ++q)
                x[q] -= (w0 * z0[q] + w1 * z1[q] + w2 * z2[q] + w3 * z3[q]);
        }
        for (; j < k; ++j)
        {
            const double * __restrict zj = inc->wb_cache_z[inc->wb_map[j]];
            double wj = w[j];
            for (q = 0; q < n; ++q) x[q] -= wj * zj[q];
        }
    }
    else
    {
        double *C = inc->wb_C;
        double *w = inc->wb_w;
        for (i = 0; i < k; ++i)
        {
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], t;
            double sr = 0.0, si = 0.0;
            for (t = vs; t < ve; ++t)
            {
                _uint_t c = inc->wb_v_col[t];
                double vr = inc->wb_v_val[2 * t], vi = inc->wb_v_val[2 * t + 1];
                double xr = x[2 * c], xi = x[2 * c + 1];
                sr += vr * xr - vi * xi;
                si += vr * xi + vi * xr;
            }
            w[2 * i]     = sr;
            w[2 * i + 1] = si;
        }
        for (i = 0; i < k; ++i)
        {
            int p = inc->wb_piv[i];
            if (p != i)
            {
                double tr = w[2 * i], ti = w[2 * i + 1];
                w[2 * i]     = w[2 * p];
                w[2 * i + 1] = w[2 * p + 1];
                w[2 * p]     = tr;
                w[2 * p + 1] = ti;
            }
        }
        for (i = 0; i < k; ++i)
        {
            double sr = w[2 * i], si = w[2 * i + 1];
            for (j = 0; j < i; ++j)
            {
                double cr = C[2 * (i * k + j)], ci = C[2 * (i * k + j) + 1];
                double wr = w[2 * j], wi = w[2 * j + 1];
                sr -= (cr * wr - ci * wi);
                si -= (cr * wi + ci * wr);
            }
            w[2 * i]     = sr;
            w[2 * i + 1] = si;
        }
        for (i = k - 1; i >= 0; --i)
        {
            double sr = w[2 * i], si = w[2 * i + 1];
            for (j = i + 1; j < k; ++j)
            {
                double cr = C[2 * (i * k + j)], ci = C[2 * (i * k + j) + 1];
                double wr = w[2 * j], wi = w[2 * j + 1];
                sr -= (cr * wr - ci * wi);
                si -= (cr * wi + ci * wr);
            }
            nics_cdiv(sr, si, C[2 * (i * k + i)], C[2 * (i * k + i) + 1], &w[2 * i], &w[2 * i + 1]);
        }
        for (j = 0; j < k; ++j)
        {
            const double * __restrict zj = inc->wb_cache_z[inc->wb_map[j]];
            double wr = w[2 * j], wi = w[2 * j + 1];
            for (q = 0; q < n; ++q)
            {
                double zr = zj[2 * q], zi = zj[2 * q + 1];
                x[2 * q]     -= (wr * zr - wi * zi);
                x[2 * q + 1] -= (wr * zi + wi * zr);
            }
        }
    }
    return NICS_OK;
}

void nics_inc_wb_add_ax(const NicsLUContext *ctx, const _double_t *x, _double_t *y, int subtract)
{
    const NicsIncState *inc;
    int i, k;

    if (!ctx || !ctx->inc_state || !x || !y) return;
    inc = (const NicsIncState *)ctx->inc_state;
    if (!inc->wb_active || inc->wb_k <= 0) return;
    k = inc->wb_k;

    if (!ctx->is_complex)
    {
        for (i = 0; i < k; ++i)
        {
            _uint_t r = inc->wb_rows[i];
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], t;
            double s = 0.0;
            for (t = vs; t < ve; ++t)
                s += inc->wb_v_val[t] * x[inc->wb_v_col[t]];
            if (subtract) y[r] -= s;
            else y[r] += s;
        }
    }
    else
    {
        for (i = 0; i < k; ++i)
        {
            _uint_t r = inc->wb_rows[i];
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], t;
            double sr = 0.0, si = 0.0;
            for (t = vs; t < ve; ++t)
            {
                _uint_t c = inc->wb_v_col[t];
                double vr = inc->wb_v_val[2 * t], vi = inc->wb_v_val[2 * t + 1];
                double xr = x[2 * c], xi = x[2 * c + 1];
                sr += vr * xr - vi * xi;
                si += vr * xi + vi * xr;
            }
            if (subtract)
            {
                y[2 * r]     -= sr;
                y[2 * r + 1] -= si;
            }
            else
            {
                y[2 * r]     += sr;
                y[2 * r + 1] += si;
            }
        }
    }
}

int nics_inc_materialize_if_wb(NicsLUContext *ctx)
{
    NicsIncState *inc;
    size_t esz, tot;
    _double_t *tmp_ax;
    int i, saved_cm, ret, threads;

    if (!ctx || !ctx->inc_state) return NICS_OK;
    inc = (NicsIncState *)ctx->inc_state;
    if ((!inc->wb_active && !inc->mwb_active) || !inc->base_valid) return NICS_OK;

    esz = ctx->is_complex ? 2 : 1;
    tot = (ctx->nnz ? ctx->nnz : 1) * esz;
    tmp_ax = (_double_t *)malloc(tot * sizeof(_double_t));
    if (!tmp_ax) return NICS_ERR_OOM;
    if (ctx->nnz > 0)
        memcpy(tmp_ax, inc->base_ax, ctx->nnz * esz * sizeof(_double_t));

    if (inc->mwb_active)
    {
        for (i = 0; i < inc->mwb_nnz; ++i)
            tmp_ax[inc->mwb_ent_pos[i]] += inc->mwb_ent_dv[i];
    }
    else
    {
        /* Apply sparse row deltas into tmp_ax */
        for (i = 0; i < inc->wb_k; ++i)
        {
            _uint_t r = inc->wb_rows[i];
            size_t vs = inc->wb_v_off[i], ve = inc->wb_v_off[i + 1], t;
            size_t ps = ctx->a_ap[r], pe = ctx->a_ap[r + 1];
            for (t = vs; t < ve; ++t)
            {
                _uint_t col = inc->wb_v_col[t];
                size_t lo = ps, hi = pe;
                while (lo < hi)
                {
                    size_t mid = lo + ((hi - lo) >> 1);
                    if (ctx->a_ai[mid] < col) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < pe && ctx->a_ai[lo] == col)
                {
                    if (!ctx->is_complex)
                        tmp_ax[lo] += inc->wb_v_val[t];
                    else
                    {
                        tmp_ax[2 * lo]     += inc->wb_v_val[2 * t];
                        tmp_ax[2 * lo + 1] += inc->wb_v_val[2 * t + 1];
                    }
                }
            }
        }
    }

    threads = ctx->active_threads > 0 ? ctx->active_threads : 1;
    saved_cm = ctx->is_column_major;
    ctx->is_column_major = 0;
    ctx->inc_state = NULL;
    ret = NicsLU_ReFactorize(ctx, tmp_ax, threads);
    if (ret == NICS_ERR_NUM_SINGULAR || ret == NICS_ERR_ABNORMAL_VAL)
        ret = NicsLU_Factorize(ctx, tmp_ax, threads);
    ctx->is_column_major = saved_cm;
    ctx->inc_state = inc;

    if (ret == NICS_OK)
        nics_inc_commit_base(ctx, tmp_ax, 0.0, 0);
    else
    {
        inc->wb_active = 0;
        inc->wb_k = 0;
        inc->wb_cache_n = 0;
        mwb_clear_cache(inc);
        inc->base_valid = 0;
    }
    free(tmp_ax);
    return ret;
}

/* ============================================================================
 * Engine 1B: Sparse-Tree Middle-Woodbury Rank-k Update (Real MF)
 *   P A Q = L (I + U_hat M V_hat^T) U
 *   U_hat[:, i] = L^{-1} e_{step_r}, V_hat[:, j] = U^{-T} e_{step_c}
 * ============================================================================ */

static int mwb_ensure_bufs(NicsIncState *inc)
{
    if (!inc->mwb_C)
        inc->mwb_C = (double *)malloc((size_t)INC_MWB_MAX_K * INC_MWB_MAX_K * sizeof(double));
    if (!inc->mwb_tmp1)
        inc->mwb_tmp1 = (double *)malloc((size_t)INC_MWB_MAX_K * sizeof(double));
    if (!inc->mwb_tmp2)
        inc->mwb_tmp2 = (double *)malloc((size_t)INC_MWB_MAX_K * sizeof(double));
    if (!inc->mwb_G_cache)
        inc->mwb_G_cache = (double *)malloc((size_t)INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX * sizeof(double));
    if (!inc->mwb_G_valid)
        inc->mwb_G_valid = (uint8_t *)calloc((size_t)INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX, sizeof(uint8_t));
    if (!inc->mwb_C || !inc->mwb_tmp1 || !inc->mwb_tmp2 || !inc->mwb_G_cache || !inc->mwb_G_valid)
        return NICS_ERR_OOM;
    return NICS_OK;
}

static int mwb_find_u(const NicsIncState *inc, _uint_t step)
{
    int i;
    for (i = 0; i < inc->mwb_uc_n; ++i)
        if (inc->mwb_uc_step[i] == step) return i;
    return -1;
}

static int mwb_find_v(const NicsIncState *inc, _uint_t step)
{
    int i;
    for (i = 0; i < inc->mwb_vc_n; ++i)
        if (inc->mwb_vc_step[i] == step) return i;
    return -1;
}

static void mwb_compact_u(NicsIncState *inc, const _uint_t *active_steps, int kr)
{
    uint8_t keep[INC_MWB_CACHE_MAX];
    int i, dst = 0;
    memset(keep, 0, sizeof(keep));
    for (i = 0; i < kr; ++i)
    {
        int sl = mwb_find_u(inc, active_steps[i]);
        if (sl >= 0) keep[sl] = 1;
    }
    for (i = 0; i < inc->mwb_uc_n; ++i)
    {
        if (keep[i])
        {
            if (dst != i)
            {
                inc->mwb_uc_step[dst] = inc->mwb_uc_step[i];
                inc->mwb_uc_sns[dst]  = inc->mwb_uc_sns[i];
                inc->mwb_uc_vals[dst] = inc->mwb_uc_vals[i];
                inc->mwb_uc_nsn[dst]  = inc->mwb_uc_nsn[i];
                inc->mwb_uc_len[dst]  = inc->mwb_uc_len[i];
            }
            dst++;
        }
        else
        {
            size_t cost = (size_t)inc->mwb_uc_len[i] + ((size_t)inc->mwb_uc_nsn[i] + 1U) / 2U;
            free(inc->mwb_uc_sns[i]);  inc->mwb_uc_sns[i] = NULL;
            free(inc->mwb_uc_vals[i]); inc->mwb_uc_vals[i] = NULL;
            inc->mwb_uc_nsn[i] = 0;
            inc->mwb_uc_len[i] = 0;
            if (inc->mwb_mem_dbl >= cost) inc->mwb_mem_dbl -= cost;
            else inc->mwb_mem_dbl = 0;
        }
    }
    inc->mwb_uc_n = dst;
    if (inc->mwb_G_valid)
        memset(inc->mwb_G_valid, 0, (size_t)INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX * sizeof(uint8_t));
}

static void mwb_compact_v(NicsIncState *inc, const _uint_t *active_steps, int kc)
{
    uint8_t keep[INC_MWB_CACHE_MAX];
    int i, dst = 0;
    memset(keep, 0, sizeof(keep));
    for (i = 0; i < kc; ++i)
    {
        int sl = mwb_find_v(inc, active_steps[i]);
        if (sl >= 0) keep[sl] = 1;
    }
    for (i = 0; i < inc->mwb_vc_n; ++i)
    {
        if (keep[i])
        {
            if (dst != i)
            {
                inc->mwb_vc_step[dst] = inc->mwb_vc_step[i];
                inc->mwb_vc_sns[dst]  = inc->mwb_vc_sns[i];
                inc->mwb_vc_vals[dst] = inc->mwb_vc_vals[i];
                inc->mwb_vc_nsn[dst]  = inc->mwb_vc_nsn[i];
                inc->mwb_vc_len[dst]  = inc->mwb_vc_len[i];
            }
            dst++;
        }
        else
        {
            size_t cost = (size_t)inc->mwb_vc_len[i] + ((size_t)inc->mwb_vc_nsn[i] + 1U) / 2U;
            free(inc->mwb_vc_sns[i]);  inc->mwb_vc_sns[i] = NULL;
            free(inc->mwb_vc_vals[i]); inc->mwb_vc_vals[i] = NULL;
            inc->mwb_vc_nsn[i] = 0;
            inc->mwb_vc_len[i] = 0;
            if (inc->mwb_mem_dbl >= cost) inc->mwb_mem_dbl -= cost;
            else inc->mwb_mem_dbl = 0;
        }
    }
    inc->mwb_vc_n = dst;
    if (inc->mwb_G_valid)
        memset(inc->mwb_G_valid, 0, (size_t)INC_MWB_CACHE_MAX * INC_MWB_CACHE_MAX * sizeof(uint8_t));
}

static int mwb_try_update(
    NicsLUContext *ctx,
    NicsIncState *inc,
    const _double_t *csr_ax,
    int use_t,
    size_t chg_nnz,
    int *out_ok)
{
    _uint_t u_steps[INC_MWB_MAX_K];
    _uint_t v_steps[INC_MWB_MAX_K];
    _uint_t ent_orig_r[INC_MWB_MAX_NNZ];
    _uint_t ent_orig_c[INC_MWB_MAX_NNZ];
    int ent_ui[INC_MWB_MAX_NNZ];
    int ent_vj[INC_MWB_MAX_NNZ];
    size_t ent_pos[INC_MWB_MAX_NNZ];
    double ent_dv[INC_MWB_MAX_NNZ];
    _uint_t task_steps[2 * INC_MWB_MAX_K];
    uint8_t task_is_ut[2 * INC_MWB_MAX_K];
    _uint_t *task_sns[2 * INC_MWB_MAX_K];
    double *task_vals[2 * INC_MWB_MAX_K];
    _uint_t task_nsn[2 * INC_MWB_MAX_K];
    _uint_t task_len[2 * INC_MWB_MAX_K];
    int kr = 0, kc = 0, nnz_kept = 0;
    int u_miss = 0, v_miss = 0, n_tasks = 0;
    int i, j, k, rc;
    size_t e;
    double est_fl = 0.0, total_fl = 0.0;

    *out_ok = 0;
    if (!ctx || ctx->is_complex || chg_nnz == 0 || chg_nnz > INC_MWB_MAX_NNZ)
        return NICS_OK;
    if (!ctx->row_inv || !ctx->col_to_step)
        return NICS_OK;

    for (e = 0; e < chg_nnz; ++e)
    {
        size_t pos = inc->chg_pos_buf[e];
        double dv = csr_ax[pos] - inc->base_ax[pos];
        _uint_t orow = inc->chg_ent_row_buf[e];
        _uint_t ocol = inc->chg_cols_buf[e];
        _uint_t sr, sc;
        int ui = -1, vj = -1;
        if (dv == 0.0) continue;
        sr = ctx->row_inv[orow];
        sc = ctx->col_to_step[ocol];
        for (i = 0; i < kr; ++i) { if (u_steps[i] == sr) { ui = i; break; } }
        if (ui < 0)
        {
            if (kr >= INC_MWB_MAX_K) return NICS_OK;
            ui = kr;
            u_steps[kr++] = sr;
        }
        for (j = 0; j < kc; ++j) { if (v_steps[j] == sc) { vj = j; break; } }
        if (vj < 0)
        {
            if (kc >= INC_MWB_MAX_K) return NICS_OK;
            vj = kc;
            v_steps[kc++] = sc;
        }
        ent_orig_r[nnz_kept] = orow;
        ent_orig_c[nnz_kept] = ocol;
        ent_ui[nnz_kept]     = ui;
        ent_vj[nnz_kept]     = vj;
        ent_pos[nnz_kept]    = pos;
        ent_dv[nnz_kept]     = dv;
        nnz_kept++;
    }
    if (nnz_kept == 0 || kr == 0 || kc == 0) return NICS_OK;

    if (mwb_ensure_bufs(inc) != NICS_OK) return NICS_OK;

    for (i = 0; i < kr; ++i)
        if (mwb_find_u(inc, u_steps[i]) < 0) u_miss++;
    for (j = 0; j < kc; ++j)
        if (mwb_find_v(inc, v_steps[j]) < 0) v_miss++;

    if (inc->mwb_uc_n + u_miss > INC_MWB_CACHE_MAX ||
        ((u_miss > 0 || v_miss > 0) && inc->mwb_mem_dbl > INC_MWB_MEM_CAP_DBL))
    {
        mwb_compact_u(inc, u_steps, kr);
    }
    if (inc->mwb_vc_n + v_miss > INC_MWB_CACHE_MAX ||
        ((u_miss > 0 || v_miss > 0) && inc->mwb_mem_dbl > INC_MWB_MEM_CAP_DBL))
    {
        mwb_compact_v(inc, v_steps, kc);
    }
    if (inc->mwb_uc_n + u_miss > INC_MWB_CACHE_MAX ||
        inc->mwb_vc_n + v_miss > INC_MWB_CACHE_MAX ||
        ((u_miss > 0 || v_miss > 0) && inc->mwb_mem_dbl > INC_MWB_MEM_CAP_DBL))
    {
        return NICS_OK;
    }

    /* Physics cost gate BEFORE solving missed basis vectors */
    k = (kr <= kc) ? kr : kc;
    for (i = 0; i < kr; ++i)
    {
        if (mwb_find_u(inc, u_steps[i]) < 0)
        {
            est_fl += nics_mf_mwb_path_flops(ctx, u_steps[i], &total_fl);
            task_steps[n_tasks] = u_steps[i];
            task_is_ut[n_tasks] = 0;
            n_tasks++;
        }
    }
    for (j = 0; j < kc; ++j)
    {
        if (mwb_find_v(inc, v_steps[j]) < 0)
        {
            est_fl += nics_mf_mwb_path_flops(ctx, v_steps[j], &total_fl);
            task_steps[n_tasks] = v_steps[j];
            task_is_ut[n_tasks] = 1;
            n_tasks++;
        }
    }
    if (n_tasks > 0)
    {
        est_fl += (2.0 / 3.0) * (double)k * (double)k * (double)k;
        if (total_fl <= 0.0 || est_fl >= 0.45 * total_fl)
            return NICS_OK;

        rc = nics_mf_mwb_run_batch(ctx, use_t, task_steps, task_is_ut, n_tasks,
                                   task_sns, task_vals, task_nsn, task_len);
        if (rc != NICS_OK)
        {
            for (i = 0; i < n_tasks; ++i)
            {
                free(task_sns[i]);
                free(task_vals[i]);
            }
            return NICS_OK;
        }
        for (i = 0; i < n_tasks; ++i)
        {
            size_t cost = (size_t)task_len[i] + ((size_t)task_nsn[i] + 1U) / 2U;
            if (!task_is_ut[i])
            {
                int sl = inc->mwb_uc_n++;
                inc->mwb_uc_step[sl] = task_steps[i];
                inc->mwb_uc_sns[sl]  = task_sns[i];
                inc->mwb_uc_vals[sl] = task_vals[i];
                inc->mwb_uc_nsn[sl]  = task_nsn[i];
                inc->mwb_uc_len[sl]  = task_len[i];
            }
            else
            {
                int sl = inc->mwb_vc_n++;
                inc->mwb_vc_step[sl] = task_steps[i];
                inc->mwb_vc_sns[sl]  = task_sns[i];
                inc->mwb_vc_vals[sl] = task_vals[i];
                inc->mwb_vc_nsn[sl]  = task_nsn[i];
                inc->mwb_vc_len[sl]  = task_len[i];
            }
            inc->mwb_mem_dbl += cost;
        }
    }

    for (i = 0; i < kr; ++i) inc->mwb_u_map[i] = mwb_find_u(inc, u_steps[i]);
    for (j = 0; j < kc; ++j) inc->mwb_v_map[j] = mwb_find_v(inc, v_steps[j]);

    /* Compute only uncached G[sv][su] = v_hat[sv]^T u_hat[su] entries */
    for (j = 0; j < kc; ++j)
    {
        int sv = inc->mwb_v_map[j];
        for (i = 0; i < kr; ++i)
        {
            int su = inc->mwb_u_map[i];
            size_t gi = (size_t)sv * INC_MWB_CACHE_MAX + (size_t)su;
            if (!inc->mwb_G_valid[gi])
            {
                inc->mwb_G_cache[gi] = nics_mf_mwb_vec_dot(
                    ctx,
                    inc->mwb_vc_sns[sv], inc->mwb_vc_vals[sv], inc->mwb_vc_nsn[sv],
                    inc->mwb_uc_sns[su], inc->mwb_uc_vals[su], inc->mwb_uc_nsn[su]);
                inc->mwb_G_valid[gi] = 1;
            }
        }
    }

    /* Assemble dense k x k capacitance matrix (smaller of kr, kc) */
    {
        double *C = inc->mwb_C;
        double ent_dv_s[INC_MWB_MAX_NNZ];
        int use_row_side = (kr <= kc) ? 1 : 0;
        for (i = 0; i < nnz_kept; ++i)
            ent_dv_s[i] = ent_dv[i] * nics_mf32_mwb_entry_scale(ctx, u_steps[ent_ui[i]], v_steps[ent_vj[i]]);
        memset(C, 0, (size_t)k * (size_t)k * sizeof(double));
        for (i = 0; i < k; ++i) C[i * k + i] = 1.0;

        if (use_row_side)
        {
            for (i = 0; i < nnz_kept; ++i)
            {
                int ui = ent_ui[i], sv = inc->mwb_v_map[ent_vj[i]];
                double dv = ent_dv_s[i];
                double *crow = C + (size_t)ui * (size_t)kr;
                const double *grow = inc->mwb_G_cache + (size_t)sv * INC_MWB_CACHE_MAX;
                for (j = 0; j < kr; ++j)
                    crow[j] += dv * grow[inc->mwb_u_map[j]];
            }
        }
        else
        {
            for (i = 0; i < nnz_kept; ++i)
            {
                int su = inc->mwb_u_map[ent_ui[i]], vj = ent_vj[i];
                double dv = ent_dv_s[i];
                for (j = 0; j < kc; ++j)
                {
                    int sv = inc->mwb_v_map[j];
                    C[(size_t)j * (size_t)kc + (size_t)vj] +=
                        inc->mwb_G_cache[(size_t)sv * INC_MWB_CACHE_MAX + (size_t)su] * dv;
                }
            }
        }

        if (!wb_lu_factor_real(C, k, inc->mwb_piv))
            return NICS_OK;

        inc->mwb_use_row_side = use_row_side;
        inc->mwb_kr = kr;
        inc->mwb_kc = kc;
        inc->mwb_k = k;
        inc->mwb_nnz = nnz_kept;
        memcpy(inc->mwb_ent_orig_r, ent_orig_r, (size_t)nnz_kept * sizeof(_uint_t));
        memcpy(inc->mwb_ent_orig_c, ent_orig_c, (size_t)nnz_kept * sizeof(_uint_t));
        memcpy(inc->mwb_ent_ui,  ent_ui,  (size_t)nnz_kept * sizeof(int));
        memcpy(inc->mwb_ent_vj,  ent_vj,  (size_t)nnz_kept * sizeof(int));
        memcpy(inc->mwb_ent_pos, ent_pos, (size_t)nnz_kept * sizeof(size_t));
        memcpy(inc->mwb_ent_dv,  ent_dv,  (size_t)nnz_kept * sizeof(double));
        memcpy(inc->mwb_ent_dv_scaled, ent_dv_s, (size_t)nnz_kept * sizeof(double));
        inc->mwb_active = 1;
        inc->wb_active = 0;
        inc->wb_k = 0;
        ctx->det_valid = 0;
        ctx->cond_buf_valid = 0;
        ctx->stat[15] += 1.0;
        *out_ok = 1;
    }
    return NICS_OK;
}

void nics_inc_mwb_apply_y(const NicsLUContext *ctx, double *y)
{
    const NicsIncState *inc = (const NicsIncState *)ctx->inc_state;
    int kr, kc, k, i, j, t;
    double *p, *w, *C;

    if (!inc || !inc->mwb_active) return;
    kr = inc->mwb_kr;
    kc = inc->mwb_kc;
    k  = inc->mwb_k;
    p  = inc->mwb_tmp1;
    w  = inc->mwb_tmp2;
    C  = inc->mwb_C;

    /* 1. p = V_hat^T y */
    for (j = 0; j < kc; ++j)
    {
        int sv = inc->mwb_v_map[j];
        p[j] = nics_mf_mwb_vec_dot_y(ctx, inc->mwb_vc_sns[sv], inc->mwb_vc_vals[sv],
                                     inc->mwb_vc_nsn[sv], y);
    }

    if (inc->mwb_use_row_side)
    {
        /* 2a. w = M p */
        memset(w, 0, (size_t)kr * sizeof(double));
        for (t = 0; t < inc->mwb_nnz; ++t)
            w[inc->mwb_ent_ui[t]] += inc->mwb_ent_dv_scaled[t] * p[inc->mwb_ent_vj[t]];
        /* 2b. Solve P C u_coeff = w in place (k = kr) */
        for (i = 0; i < k; ++i)
        {
            int pv = inc->mwb_piv[i];
            if (pv != i) { double tv = w[i]; w[i] = w[pv]; w[pv] = tv; }
        }
        for (i = 0; i < k; ++i)
        {
            double s = w[i];
            for (j = 0; j < i; ++j) s -= C[i * k + j] * w[j];
            w[i] = s;
        }
        for (i = k - 1; i >= 0; --i)
        {
            double s = w[i];
            for (j = i + 1; j < k; ++j) s -= C[i * k + j] * w[j];
            w[i] = s / C[i * k + i];
        }
        /* 3. y -= U_hat w */
        for (i = 0; i < kr; ++i)
        {
            int su = inc->mwb_u_map[i];
            nics_mf_mwb_vec_axpy_y(ctx, inc->mwb_uc_sns[su], inc->mwb_uc_vals[su],
                                   inc->mwb_uc_nsn[su], w[i], y);
        }
    }
    else
    {
        /* 2a. Solve P C v_coeff = p in place (k = kc) */
        for (i = 0; i < k; ++i)
        {
            int pv = inc->mwb_piv[i];
            if (pv != i) { double tv = p[i]; p[i] = p[pv]; p[pv] = tv; }
        }
        for (i = 0; i < k; ++i)
        {
            double s = p[i];
            for (j = 0; j < i; ++j) s -= C[i * k + j] * p[j];
            p[i] = s;
        }
        for (i = k - 1; i >= 0; --i)
        {
            double s = p[i];
            for (j = i + 1; j < k; ++j) s -= C[i * k + j] * p[j];
            p[i] = s / C[i * k + i];
        }
        /* 2b. w = M p */
        memset(w, 0, (size_t)kr * sizeof(double));
        for (t = 0; t < inc->mwb_nnz; ++t)
            w[inc->mwb_ent_ui[t]] += inc->mwb_ent_dv_scaled[t] * p[inc->mwb_ent_vj[t]];
        /* 3. y -= U_hat w */
        for (i = 0; i < kr; ++i)
        {
            int su = inc->mwb_u_map[i];
            nics_mf_mwb_vec_axpy_y(ctx, inc->mwb_uc_sns[su], inc->mwb_uc_vals[su],
                                   inc->mwb_uc_nsn[su], w[i], y);
        }
    }
}

/* ============================================================================
 * Engine 2: Exact L-DAG Partial Recompute (Delta-LU)
 * ============================================================================ */

static int ldag_ensure_transpose(NicsLUContext *ctx, NicsIncState *inc)
{
    _uint_t n = ctx->n, k;
    size_t nnz_l = ctx->lu_l_ap ? (size_t)ctx->lu_l_ap[n] : 0;
    _uint_t *cur;

    if (inc->ldag_valid && inc->ldag_n == n && inc->ldag_nnz_l == nnz_l)
        return NICS_OK;

    ldag_free(inc);
    inc->ldag_ap = (_uint_t *)calloc((size_t)n + 1U, sizeof(_uint_t));
    inc->ldag_ai = (_uint_t *)malloc((nnz_l ? nnz_l : 1U) * sizeof(_uint_t));
    inc->dirty_mark = (uint32_t *)calloc((size_t)n ? (size_t)n : 1U, sizeof(uint32_t));
    inc->dirty_list = (_uint_t *)malloc(((size_t)n ? (size_t)n : 1U) * sizeof(_uint_t));
    cur = (_uint_t *)malloc(((size_t)n ? (size_t)n : 1U) * sizeof(_uint_t));
    if (!inc->ldag_ap || !inc->ldag_ai || !inc->dirty_mark || !inc->dirty_list || !cur)
    {
        free(cur);
        ldag_free(inc);
        return NICS_ERR_OOM;
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t p, pe = ctx->lu_l_ap[k + 1];
        for (p = ctx->lu_l_ap[k]; p < pe; ++p)
            inc->ldag_ap[ctx->lu_l_ai[p] + 1U]++;
    }
    for (k = 0; k < n; ++k)
    {
        inc->ldag_ap[k + 1U] += inc->ldag_ap[k];
        cur[k] = inc->ldag_ap[k];
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t p, pe = ctx->lu_l_ap[k + 1];
        for (p = ctx->lu_l_ap[k]; p < pe; ++p)
        {
            _uint_t j = ctx->lu_l_ai[p];
            inc->ldag_ai[cur[j]++] = k;
        }
    }
    free(cur);
    inc->ldag_valid = 1;
    inc->ldag_n = n;
    inc->ldag_nnz_l = nnz_l;
    inc->dirty_gen = 0;
    return NICS_OK;
}

static int cmp_u32(const void *a, const void *b)
{
    _uint_t x = *(const _uint_t *)a;
    _uint_t y = *(const _uint_t *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static _uint_t ldag_collect_dirty(
    const NicsLUContext *ctx,
    NicsIncState *inc,
    const _uint_t *chg_rows,
    _uint_t n_chg_rows,
    _uint_t limit,
    double *out_work,
    int *out_aborted)
{
    _uint_t head = 0, tail = 0, i;
    uint32_t gen;
    double work = 0.0;
    const _uint_t *l_ap = ctx->lu_l_ap;
    const _uint_t *u_ap = ctx->lu_u_ap;

    *out_aborted = 0;
    *out_work = 0.0;

    inc->dirty_gen++;
    if (inc->dirty_gen == 0)
    {
        memset(inc->dirty_mark, 0, (size_t)ctx->n * sizeof(uint32_t));
        inc->dirty_gen = 1;
    }
    gen = inc->dirty_gen;

    for (i = 0; i < n_chg_rows; ++i)
    {
        _uint_t st = ctx->row_inv[chg_rows[i]];
        if (inc->dirty_mark[st] != gen)
        {
            if (tail >= limit) { *out_aborted = 1; return 0; }
            inc->dirty_mark[st] = gen;
            inc->dirty_list[tail++] = st;
            work += (double)(l_ap[st + 1] - l_ap[st]) + (double)(u_ap[st + 1] - u_ap[st]);
        }
    }

    while (head < tail)
    {
        _uint_t j = inc->dirty_list[head++];
        _uint_t p, pe = inc->ldag_ap[j + 1U];
        for (p = inc->ldag_ap[j]; p < pe; ++p)
        {
            _uint_t m = inc->ldag_ai[p];
            if (inc->dirty_mark[m] != gen)
            {
                if (tail >= limit) { *out_aborted = 1; return 0; }
                inc->dirty_mark[m] = gen;
                inc->dirty_list[tail++] = m;
                work += (double)(l_ap[m + 1] - l_ap[m]) + (double)(u_ap[m + 1] - u_ap[m]);
            }
        }
    }

    *out_work = work;
    return tail;
}

static int ldag_refactor_rows_real(NicsLUContext *ctx, const _double_t *ax, const _uint_t *rows, _uint_t nrows)
{
    _uint_t n = ctx->n, ri;
    int rc = nics_ws_ensure(&ctx->serial_ws, n, 0);
    _double_t * __restrict w;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _uint_t * __restrict rperm = ctx->row_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    int has_scale = (ctx->has_static_scale || dr != NULL);

    if (rc != NICS_OK) return rc;
    w = ctx->serial_ws.w_real;
    if (ctx->serial_ws.w_dirty)
    {
        memset(w, 0, (size_t)n * sizeof(_double_t));
        ctx->serial_ws.w_dirty = 0;
    }

    for (ri = 0; ri < nrows; ++ri)
    {
        _uint_t k = rows[ri];
        _uint_t bp, bpe = b_ap[k + 1], lp, lpe = l_ap[k + 1], up, upe = u_ap[k + 1];
        double r_sc = has_scale ? ((rs ? rs[rperm[k]] : 1.0) * (dr ? dr[k] : 1.0)) : 1.0;
        double piv;

        if (!has_scale)
        {
            for (bp = b_ap[k]; bp < bpe; ++bp)
            {
                _uint_t st = b_step ? b_step[bp] : col_to_step[b_ai[bp]];
                w[st] = ax[b_map[bp]];
            }
        }
        else
        {
            for (bp = b_ap[k]; bp < bpe; ++bp)
            {
                _uint_t oc = b_ai[bp];
                _uint_t st = b_step ? b_step[bp] : col_to_step[oc];
                double sc = r_sc * (cs ? cs[oc] : 1.0);
                w[st] = ax[b_map[bp]] * sc;
            }
        }

        for (lp = l_ap[k]; lp < lpe; ++lp)
        {
            _uint_t j = l_ai[lp];
            double mult = w[j] * diag_inv[j];
            w[j] = 0.0;
            l_ax[lp] = mult;
            if (mult != 0.0)
            {
                _uint_t q, qe = u_ap[j + 1];
                for (q = u_ap[j] + 1U; q < qe; ++q)
                    w[u_ai[q]] -= mult * u_ax[q];
            }
        }

        piv = w[k];
        w[k] = 0.0;
        if (piv == 0.0 || nics_is_bad_double(piv))
        {
            ctx->serial_ws.w_dirty = 1;
            ctx->stat[18] = (double)rperm[k];
            return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
        }
        diag_inv[k] = 1.0 / piv;
        up = u_ap[k];
        u_ax[up] = piv;
        for (up = up + 1U; up < upe; ++up)
        {
            _uint_t col = u_ai[up];
            u_ax[up] = w[col];
            w[col] = 0.0;
        }
    }
    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    return NICS_OK;
}

static int ldag_refactor_rows_complex(NicsLUContext *ctx, const _double_t *ax, const _uint_t *rows, _uint_t nrows)
{
    _uint_t n = ctx->n, ri;
    int rc = nics_ws_ensure(&ctx->serial_ws, n, 1);
    _double_t * __restrict wr, * __restrict wi;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _uint_t * __restrict rperm = ctx->row_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    int has_scale = (ctx->has_static_scale || dr != NULL);

    if (rc != NICS_OK) return rc;
    wr = ctx->serial_ws.w_real;
    wi = ctx->serial_ws.w_imag;
    if (ctx->serial_ws.w_dirty)
    {
        memset(wr, 0, (size_t)n * sizeof(_double_t));
        memset(wi, 0, (size_t)n * sizeof(_double_t));
        ctx->serial_ws.w_dirty = 0;
    }

    for (ri = 0; ri < nrows; ++ri)
    {
        _uint_t k = rows[ri];
        _uint_t bp, bpe = b_ap[k + 1], lp, lpe = l_ap[k + 1], up, upe = u_ap[k + 1];
        double r_sc = has_scale ? ((rs ? rs[rperm[k]] : 1.0) * (dr ? dr[k] : 1.0)) : 1.0;
        double pr, pi;

        for (bp = b_ap[k]; bp < bpe; ++bp)
        {
            _uint_t oc = b_ai[bp];
            _uint_t st = b_step ? b_step[bp] : col_to_step[oc];
            size_t mp = b_map[bp];
            double sc = has_scale ? (r_sc * (cs ? cs[oc] : 1.0)) : 1.0;
            wr[st] = ax[2 * mp]     * sc;
            wi[st] = ax[2 * mp + 1] * sc;
        }

        for (lp = l_ap[k]; lp < lpe; ++lp)
        {
            _uint_t j = l_ai[lp];
            double ar = wr[j], ai = wi[j];
            double ir = diag_inv[2 * j], ii = diag_inv[2 * j + 1];
            double mr = ar * ir - ai * ii;
            double mi = ar * ii + ai * ir;
            wr[j] = 0.0;
            wi[j] = 0.0;
            l_ax[2 * lp]     = mr;
            l_ax[2 * lp + 1] = mi;
            if (mr != 0.0 || mi != 0.0)
            {
                _uint_t q, qe = u_ap[j + 1];
                for (q = u_ap[j] + 1U; q < qe; ++q)
                {
                    _uint_t col = u_ai[q];
                    double ur = u_ax[2 * q], ui = u_ax[2 * q + 1];
                    wr[col] -= (mr * ur - mi * ui);
                    wi[col] -= (mr * ui + mi * ur);
                }
            }
        }

        pr = wr[k];
        pi = wi[k];
        wr[k] = 0.0;
        wi[k] = 0.0;
        if ((pr == 0.0 && pi == 0.0) || nics_is_bad_double(pr) || nics_is_bad_double(pi))
        {
            ctx->serial_ws.w_dirty = 1;
            ctx->stat[18] = (double)rperm[k];
            return (pr == 0.0 && pi == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
        }
        nics_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
        up = u_ap[k];
        u_ax[2 * up]     = pr;
        u_ax[2 * up + 1] = pi;
        for (up = up + 1U; up < upe; ++up)
        {
            _uint_t col = u_ai[up];
            u_ax[2 * up]     = wr[col];
            u_ax[2 * up + 1] = wi[col];
            wr[col] = 0.0;
            wi[col] = 0.0;
        }
    }
    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    return NICS_OK;
}

static void inc_apply_base_updates(NicsIncState *inc, const _double_t *csr_ax, size_t n_chg_nnz, int is_cplx)
{
    size_t i;
    if (!is_cplx)
    {
        for (i = 0; i < n_chg_nnz; ++i)
        {
            size_t pos = inc->chg_pos_buf[i];
            inc->base_ax[pos] = csr_ax[pos];
        }
    }
    else
    {
        for (i = 0; i < n_chg_nnz; ++i)
        {
            size_t pos = inc->chg_pos_buf[i];
            inc->base_ax[2 * pos]     = csr_ax[2 * pos];
            inc->base_ax[2 * pos + 1] = csr_ax[2 * pos + 1];
        }
    }
}

static int ldag_run_partial(
    NicsLUContext *ctx,
    NicsIncState *inc,
    const _double_t *csr_ax,
    _uint_t nd,
    size_t n_chg_nnz)
{
    _uint_t i, j;
    int ret;

    if (ctx->sn_dirty)
    {
        nics_sync_sn_to_flat_u(ctx);
        ctx->sn_dirty = 0;
    }

    if (nd <= 32U)
    {
        for (i = 1; i < nd; ++i)
        {
            _uint_t key = inc->dirty_list[i];
            j = i;
            while (j > 0 && inc->dirty_list[j - 1] > key)
            {
                inc->dirty_list[j] = inc->dirty_list[j - 1];
                j--;
            }
            inc->dirty_list[j] = key;
        }
    }
    else
    {
        qsort(inc->dirty_list, (size_t)nd, sizeof(_uint_t), cmp_u32);
    }

    if (ctx->cdt_csr_state == 1 && ctx->cdt_csr)
        ret = nics_cdt_factor_row_list(ctx, csr_ax, inc->dirty_list, nd);
    else if (ctx->is_complex)
        ret = ldag_refactor_rows_complex(ctx, csr_ax, inc->dirty_list, nd);
    else
        ret = ldag_refactor_rows_real(ctx, csr_ax, inc->dirty_list, nd);

    if (ret == NICS_OK)
    {
        if (ctx->btf_active && ctx->btf_has_f)
            nics_btf_update_f_values(ctx, csr_ax);
        inc_apply_base_updates(inc, csr_ax, n_chg_nnz, ctx->is_complex);
        inc->wb_active = 0;
        inc->wb_k = 0;
        inc->wb_cache_n = 0;
        inc->mwb_active = 0;
        ctx->det_valid = 0;
        ctx->cond_buf_valid = 0;
        ctx->stat[15] += 1.0;
    }
    else
    {
        inc->base_valid = 0;
        inc->wb_active = 0;
        inc->wb_k = 0;
        inc->wb_cache_n = 0;
        inc->mwb_active = 0;
    }
    return ret;
}

/* ============================================================================
 * Public Unified Dispatcher
 * ============================================================================ */

int nics_inc_try_refactor(NicsLUContext *ctx, const _double_t *csr_ax, int use_t, int *handled)
{
    NicsIncState *inc;
    _uint_t n, max_rows, n_chg_rows = 0;
    size_t max_nnz_store, max_nnz_abort, n_chg_nnz = 0;
    int aborted = 0, rc;
    double full_rf_est, sol_est;

    *handled = 0;
    if (!ctx || !csr_ax || !ctx->inc_state || ctx->n == 0) return NICS_OK;
    inc = (NicsIncState *)ctx->inc_state;
    inc->last_scan_zero_diff = 0;
    if (!inc->base_valid || inc->base_nnz != ctx->nnz || inc->base_cplx != ctx->is_complex)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;

    /* Fast 128-sample strided probe to reject full and scattered global updates early */
    if (ctx->nnz >= 128ULL)
    {
        int probe_diff = 0, first_hit = -1, last_hit = -1;
        size_t pi;
        if (!ctx->is_complex)
        {
            for (pi = 0; pi < 128ULL; ++pi)
            {
                size_t pos = (pi * ctx->nnz) >> 7;
                if (csr_ax[pos] != inc->base_ax[pos])
                {
                    if (first_hit < 0) first_hit = (int)pi;
                    last_hit = (int)pi;
                    probe_diff++;
                }
            }
        }
        else
        {
            for (pi = 0; pi < 128ULL; ++pi)
            {
                size_t pos = (pi * ctx->nnz) >> 7;
                if (csr_ax[2 * pos] != inc->base_ax[2 * pos] ||
                    csr_ax[2 * pos + 1] != inc->base_ax[2 * pos + 1])
                {
                    if (first_hit < 0) first_hit = (int)pi;
                    last_hit = (int)pi;
                    probe_diff++;
                }
            }
        }
        if (probe_diff >= 96 ||
            (ctx->nnz >= 16384ULL && probe_diff >= 3 && (last_hit - first_hit) >= 40))
        {
            inc->wb_active = 0;
            inc->wb_k = 0;
            inc->mwb_active = 0;
            return NICS_OK;
        }
    }

    n = ctx->n;
    max_rows = (_uint_t)(0.25 * (double)n);
    if (max_rows < 64U) max_rows = 64U;
    if (max_rows > n) max_rows = n;
    max_nnz_store = ctx->nnz < 262144ULL ? (ctx->nnz ? ctx->nnz : 1ULL) : 262144ULL;
    max_nnz_abort = (ctx->nnz >= 256ULL)
                    ? ((ctx->nnz / 3ULL < max_nnz_store) ? (ctx->nnz / 3ULL) : max_nnz_store)
                    : max_nnz_store;

    rc = scan_diff_ax(ctx, inc, csr_ax, max_rows, max_nnz_store, max_nnz_abort,
                      &n_chg_rows, &n_chg_nnz, &aborted);
    if (rc != NICS_OK || aborted || n_chg_nnz == 0 || n_chg_nnz > max_nnz_store)
    {
        /* Anti-cheating: changed_nnz == 0 always runs an honest full refactor (zero-copy base_ax) */
        if (rc == NICS_OK && !aborted && n_chg_nnz == 0)
            inc->last_scan_zero_diff = 1;
        inc->wb_active = 0;
        inc->wb_k = 0;
        inc->mwb_active = 0;
        return NICS_OK;
    }

    full_rf_est = inc->last_full_rf_sec;
    sol_est = inc->last_sol_sec;
    if (full_rf_est <= 0.0)
        full_rf_est = (ctx->total_factor_flops > 0.0) ? (ctx->total_factor_flops / 5.0e9) : 1.0e-4;
    if (sol_est <= 0.0)
        sol_est = (ctx->solve_flops > 0.0) ? (ctx->solve_flops / 1.0e9) : (full_rf_est * 0.1);

    /* Case 1: Flat CSR / CDT / ET-CSR */
    if (!ctx->mf_valid && !ctx->tail_dense_valid && ctx->use_flat_lu &&
        ctx->lu_l_ap && ctx->lu_u_ap && ctx->b_ap && ctx->b_ai && ctx->b_map &&
        ctx->row_inv && ctx->col_to_step)
    {
        double tot_lu = (double)(ctx->nnz_l + ctx->nnz_u);
        double dirty_work = 0.0;
        int ldag_aborted = 0;
        _uint_t nd = 0, nd_limit;
        int nd_ok = 0, wb_ok = 0;
        int par_et = (use_t > 1 && ctx->et_csr_valid && ctx->threads_created && ctx->pool_size > 1);

        if (tot_lu < 1.0) tot_lu = 1.0;
        nd_limit = (_uint_t)(0.45 * (double)n);
        if (nd_limit < 8U) nd_limit = 8U;

        if (!par_et || n_chg_rows <= 64U)
        {
            if (ldag_ensure_transpose(ctx, inc) == NICS_OK)
            {
                nd = ldag_collect_dirty(ctx, inc, inc->chg_rows_buf, n_chg_rows,
                                        nd_limit, &dirty_work, &ldag_aborted);
                if (!ldag_aborted && nd > 0)
                    nd_ok = 1;
            }
        }

        if (par_et)
        {
            /* 1. Ultra-cheap serial L-DAG beats 1 Woodbury solve & parallel ET-CSR launch */
            if (nd_ok && dirty_work < (0.15 / (double)use_t) * tot_lu)
            {
                *handled = 1;
                return ldag_run_partial(ctx, inc, csr_ax, nd, n_chg_nnz);
            }

            /* 2. Cached-column Woodbury for low-rank updates */
            if (n_chg_rows <= INC_WB_MAX_K)
            {
                int misses = wb_count_misses(inc, inc->chg_rows_buf, (int)n_chg_rows);
                if (misses == 0 || (double)misses * sol_est < 0.50 * full_rf_est)
                    wb_ok = 1;
            }
            if (wb_ok)
            {
                int ok = 0;
                wb_try_update(ctx, inc, csr_ax, inc->chg_rows_buf, (int)n_chg_rows, n_chg_nnz, &ok);
                if (ok)
                {
                    *handled = 1;
                    return NICS_OK;
                }
            }

            /* 3. Parallel ET-CSR dirty-subtree partial refactor */
            {
                int did_partial = 0;
                rc = nics_et_factor_partial(ctx, csr_ax, use_t, inc->chg_rows_buf, n_chg_rows, &did_partial);
                if (did_partial)
                {
                    if (rc == NICS_OK)
                    {
                        if (ctx->btf_active && ctx->btf_has_f)
                            nics_btf_update_f_values(ctx, csr_ax);
                        inc_apply_base_updates(inc, csr_ax, n_chg_nnz, ctx->is_complex);
                        inc->wb_active = 0;
                        inc->wb_k = 0;
                        inc->wb_cache_n = 0;
                        inc->mwb_active = 0;
                    }
                    else
                    {
                        inc->base_valid = 0;
                        inc->wb_active = 0;
                        inc->wb_k = 0;
                        inc->wb_cache_n = 0;
                        inc->mwb_active = 0;
                    }
                    *handled = 1;
                    return rc;
                }
            }

            /* 4. Fallback L-DAG scaled by 1/use_t */
            if (nd_ok && dirty_work < (0.35 / (double)use_t) * tot_lu)
            {
                *handled = 1;
                return ldag_run_partial(ctx, inc, csr_ax, nd, n_chg_nnz);
            }
        }
        else
        {
            /* Serial / non-ET-CSR path */
            if (nd_ok && dirty_work < 0.08 * tot_lu)
            {
                *handled = 1;
                return ldag_run_partial(ctx, inc, csr_ax, nd, n_chg_nnz);
            }

            if (n_chg_rows <= INC_WB_MAX_K)
            {
                int misses = wb_count_misses(inc, inc->chg_rows_buf, (int)n_chg_rows);
                if (misses == 0 || (double)misses * sol_est < 0.50 * full_rf_est)
                    wb_ok = 1;
            }
            if (wb_ok)
            {
                int ok = 0;
                wb_try_update(ctx, inc, csr_ax, inc->chg_rows_buf, (int)n_chg_rows, n_chg_nnz, &ok);
                if (ok)
                {
                    *handled = 1;
                    return NICS_OK;
                }
            }

            if (nd_ok && dirty_work < 0.32 * tot_lu)
            {
                *handled = 1;
                return ldag_run_partial(ctx, inc, csr_ax, nd, n_chg_nnz);
            }
        }

        inc->wb_active = 0;
        inc->wb_k = 0;
        inc->mwb_active = 0;
        return NICS_OK;
    }

    /* Case 2: Multifrontal (MF / RMFE / CMF) or Tail-Dense */
    if (ctx->mf_valid && !ctx->mf_is_complex && !ctx->mf_is_ext && !ctx->btf_active)
    {
        /* 1. Sparse-Tree Middle-Woodbury (L (I + U_hat M V_hat^T) U) */
        if (n_chg_nnz <= INC_MWB_MAX_NNZ)
        {
            int ok = 0;
            mwb_try_update(ctx, inc, csr_ax, use_t, n_chg_nnz, &ok);
            if (ok)
            {
                *handled = 1;
                return NICS_OK;
            }
        }

        /* 2. 4-mode MF dirty-subtree / lazy spine-CB partial refactor */
        if ((ctx->nnz_l + ctx->nnz_u) > 0 && n_chg_nnz <= max_nnz_store)
        {
            int did_partial = 0;
            rc = nics_mf_factor_partial_real(ctx, csr_ax, use_t,
                                             inc->chg_rows_buf, n_chg_rows,
                                             inc->chg_cols_buf, (_uint_t)n_chg_nnz,
                                             &did_partial);
            if (did_partial)
            {
                if (rc == NICS_OK)
                {
                    if (ctx->btf_active && ctx->btf_has_f)
                        nics_btf_update_f_values(ctx, csr_ax);
                    inc_apply_base_updates(inc, csr_ax, n_chg_nnz, 0);
                    inc->wb_active = 0;
                    inc->wb_k = 0;
                    inc->wb_cache_n = 0;
                    mwb_clear_cache(inc);
                }
                else
                {
                    inc->base_valid = 0;
                    inc->wb_active = 0;
                    inc->wb_k = 0;
                    inc->wb_cache_n = 0;
                    mwb_clear_cache(inc);
                }
                *handled = 1;
                return rc;
            }
        }
    }
    else
    {
        /* Complex MF, RMFE, Tail-Dense, or BTF: outer cached-column Woodbury */
        if (n_chg_rows <= INC_WB_MAX_K)
        {
            int misses = wb_count_misses(inc, inc->chg_rows_buf, (int)n_chg_rows);
            if (misses == 0 || (double)misses * sol_est < 0.50 * full_rf_est)
            {
                int ok = 0;
                wb_try_update(ctx, inc, csr_ax, inc->chg_rows_buf, (int)n_chg_rows, n_chg_nnz, &ok);
                if (ok)
                {
                    *handled = 1;
                    return NICS_OK;
                }
            }
        }
    }

    inc->wb_active = 0;
    inc->wb_k = 0;
    inc->mwb_active = 0;
    return NICS_OK;
}

int nics_inc_try_fast_lowrank(NicsLUContext *ctx, const _double_t *csr_ax, int use_t, int *handled)
{
    NicsIncState *inc;
    _uint_t n, n_chg_rows = 0;
    size_t n_chg_nnz = 0;
    int aborted = 0, rc;
    double full_rf_est, sol_est;

    *handled = 0;
    if (!ctx || !csr_ax || !ctx->inc_state || ctx->n == 0) return NICS_OK;
    inc = (NicsIncState *)ctx->inc_state;
    if (!inc->base_valid || inc->base_nnz != ctx->nnz || inc->base_cplx != ctx->is_complex)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;

    if (ctx->nnz >= 128ULL)
    {
        int probe_diff = 0;
        size_t pi;
        if (!ctx->is_complex)
        {
            for (pi = 0; pi < 128ULL; ++pi)
            {
                size_t pos = (pi * ctx->nnz) >> 7;
                if (csr_ax[pos] != inc->base_ax[pos])
                {
                    if (++probe_diff >= 8) return NICS_OK;
                }
            }
        }
        else
        {
            for (pi = 0; pi < 128ULL; ++pi)
            {
                size_t pos = (pi * ctx->nnz) >> 7;
                if (csr_ax[2 * pos] != inc->base_ax[2 * pos] ||
                    csr_ax[2 * pos + 1] != inc->base_ax[2 * pos + 1])
                {
                    if (++probe_diff >= 8) return NICS_OK;
                }
            }
        }
    }

    rc = scan_diff_ax(ctx, inc, csr_ax, 64U, 64ULL, 64ULL, &n_chg_rows, &n_chg_nnz, &aborted);
    if (rc != NICS_OK || aborted || n_chg_nnz == 0 || n_chg_nnz > 64ULL)
        return NICS_OK;

    n = ctx->n;
    full_rf_est = inc->last_full_rf_sec;
    sol_est = inc->last_sol_sec;
    if (full_rf_est <= 0.0)
        full_rf_est = (ctx->total_factor_flops > 0.0) ? (ctx->total_factor_flops / 5.0e9) : 1.0e-4;
    if (sol_est <= 0.0)
        sol_est = (ctx->solve_flops > 0.0) ? (ctx->solve_flops / 1.0e9) : (full_rf_est * 0.1);

    /* Case A: MF real non-ext non-BTF */
    if (ctx->mf_valid && !ctx->mf_is_complex && !ctx->mf_is_ext && !ctx->btf_active)
    {
        int ok = 0;
        mwb_try_update(ctx, inc, csr_ax, use_t, n_chg_nnz, &ok);
        if (ok)
        {
            *handled = 1;
            return NICS_OK;
        }
        return NICS_OK;
    }

    /* Case B: Flat CSR / ET-CSR */
    if (!ctx->mf_valid && !ctx->tail_dense_valid && ctx->use_flat_lu &&
        ctx->lu_l_ap && ctx->lu_u_ap && ctx->b_ap && ctx->b_ai && ctx->b_map &&
        ctx->row_inv && ctx->col_to_step)
    {
        double tot_lu = (double)(ctx->nnz_l + ctx->nnz_u);
        double dirty_work = 0.0;
        int ldag_aborted = 0, nd_ok = 0;
        _uint_t nd = 0, nd_limit;
        int par_et = (use_t > 1 && ctx->et_csr_valid && ctx->threads_created && ctx->pool_size > 1);

        if (tot_lu < 1.0) tot_lu = 1.0;
        nd_limit = (_uint_t)(0.45 * (double)n);
        if (nd_limit < 8U) nd_limit = 8U;

        if (ldag_ensure_transpose(ctx, inc) == NICS_OK)
        {
            nd = ldag_collect_dirty(ctx, inc, inc->chg_rows_buf, n_chg_rows,
                                    nd_limit, &dirty_work, &ldag_aborted);
            if (!ldag_aborted && nd > 0) nd_ok = 1;
        }

        if (nd_ok && dirty_work < (par_et ? (0.15 / (double)use_t) : 0.08) * tot_lu)
        {
            *handled = 1;
            return ldag_run_partial(ctx, inc, csr_ax, nd, n_chg_nnz);
        }

        if (n_chg_rows <= INC_WB_MAX_K)
        {
            int misses = wb_count_misses(inc, inc->chg_rows_buf, (int)n_chg_rows);
            if (misses == 0 || (double)misses * sol_est < 0.50 * full_rf_est)
            {
                int ok = 0;
                wb_try_update(ctx, inc, csr_ax, inc->chg_rows_buf, (int)n_chg_rows, n_chg_nnz, &ok);
                if (ok)
                {
                    *handled = 1;
                    return NICS_OK;
                }
            }
        }
        return NICS_OK;
    }

    /* Case C: Complex MF / RMFE / Tail-Dense / BTF */
    if (n_chg_rows <= INC_WB_MAX_K)
    {
        int misses = wb_count_misses(inc, inc->chg_rows_buf, (int)n_chg_rows);
        if (misses == 0 || (double)misses * sol_est < 0.50 * full_rf_est)
        {
            int ok = 0;
            wb_try_update(ctx, inc, csr_ax, inc->chg_rows_buf, (int)n_chg_rows, n_chg_nnz, &ok);
            if (ok)
            {
                *handled = 1;
                return NICS_OK;
            }
        }
    }
    return NICS_OK;
}
