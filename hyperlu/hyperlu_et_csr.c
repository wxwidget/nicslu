/*
 * hyperlu_et_csr.c
 *
 * Zero-Barrier Elimination-Tree Forest Parallel Left-Looking CSR LU (ET-CSR)
 * and Zero-Accumulator Parallel Triangular Solve (ET-Solve).
 *
 * Designed for large, wide, low-to-medium fill circuit and grid matrices
 * (e.g., hcircuit, bcircuit, memplus, circuit_3) where classic level-by-level
 * parallelization incurs 100-500 barriers, O(n) per-thread workspace memset,
 * and per-row atomic polling.
 *
 * Algorithm:
 *   1. Exact Dependency-Closure Forest Cut:
 *      Decomposes the L-dependency DAG into S >= 4 provably independent subtrees
 *      and a tiny top spine (< 2% of rows). An iterative closure pass promotes any
 *      asymmetric cross-subtree target into the spine, guaranteeing cross == 0.
 *   2. ET-CSR Factorization / Refactorization:
 *      - Phase 1: Workers grab whole subtrees (1 atomic fetch per subtree) and run
 *        the hoisted flat-CSR inner loop with on-the-fly workspace zeroing (zero
 *        memset(w, 0, n), zero par_row_done[] atomics, zero level barriers).
 *      - 1 single hybrid spin-futex barrier.
 *      - Phase 2: Thread 0 factors the tiny spine in ascending order.
 *   3. ET-Solve (Row-Major CSR Zero-Accumulator Parallel Solve):
 *      - Because row-CSR L[k, *] only writes y[k], all subtrees solve L_t y_t = b_t
 *        in parallel with ZERO atomics and ZERO spine-accumulator buffers.
 *      - 1 barrier -> Thread 0 solves L_spine and U_spine -> 1 barrier ->
 *        all subtrees solve U_t x_t = y_t in reverse order reading read-only y[spine].
 */

#include "hyperlu_internal.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct
{
    _uint_t  n;
    _uint_t  n_sub;
    _uint_t  n_spine;
    _uint_t *sub_off;      /* length n_sub + 1 */
    _uint_t *sub_rows;     /* length n - n_spine (each subtree strictly ascending) */
    _uint_t *spine_rows;   /* length n_spine (strictly ascending) */

    /* Parallel dispatch state */
    const _double_t *ax;
    const _double_t *solve_b;
    _double_t       *solve_x;
    _uint_t          n_act;
    int              check_stab;
    _Alignas(64) volatile _uint_t sub_next;
    _Alignas(64) volatile int     bar_cnt;
    _Alignas(64) volatile int     bar_gen;
    _Alignas(64) volatile int     bar_waiters;
    _Alignas(64) volatile int     par_err;
    _Alignas(64) volatile _uint_t par_sing;

    /* Partial dirty-subtree refactor state (Wave 7b) */
    _uint_t *row_to_sub;      /* length n: bucket id or NICS_EMPTY if spine */
    uint8_t *dirty_sub_mark;  /* length n_sub */
    _uint_t *dirty_sub_list;  /* length n_sub */
    _uint_t  n_dirty_sub;
    int      partial_mode;
} NicsETCSR;

typedef struct
{
    _uint_t   n;
    _uint_t   max_rlen;
    size_t    total_fmas;
    int       has_scale;
    int       is_complex;
    size_t   *tape_row_ptr; /* length n + 1 */
    uint16_t *tape_off;     /* length total_fmas */
    uint16_t *b_off;        /* length b_ap[n] */
    uint32_t *b_map32;      /* length b_ap[n] */
    double   *b_scale;      /* length b_ap[n] if has_scale else NULL */
} NicsCDTCSR;

typedef struct
{
    _uint_t id;
    double  fl;
} EtSubSort;

static int cmp_sub_desc(const void *a, const void *b)
{
    double fa = ((const EtSubSort *)a)->fl;
    double fb = ((const EtSubSort *)b)->fl;
    if (fb > fa) return 1;
    if (fb < fa) return -1;
    return 0;
}

void nics_cdt_free(NicsLUContext *ctx)
{
    NicsCDTCSR *cdt;
    if (!ctx) return;
    cdt = (NicsCDTCSR *)ctx->cdt_csr;
    if (!cdt) { ctx->cdt_csr_state = 0; return; }
    free(cdt->tape_row_ptr);
    free(cdt->tape_off);
    free(cdt->b_off);
    free(cdt->b_map32);
    free(cdt->b_scale);
    free(cdt);
    ctx->cdt_csr = NULL;
    ctx->cdt_csr_state = 0;
}

int nics_cdt_build(NicsLUContext *ctx)
{
    _uint_t n, k, max_rlen = 0;
    size_t total_fmas = 0, bnz, tpos = 0;
    const _uint_t *l_ap, *l_ai, *u_ap, *u_ai, *b_ap, *b_ai, *b_step, *col_to_step, *rperm;
    const size_t *b_map;
    const _double_t *rscale, *cscale;
    NicsCDTCSR *cdt = NULL;
    uint16_t *col_to_loc = NULL;
    _uint_t *col_mark = NULL;

    if (!ctx) return NICS_OK;
    nics_cdt_free(ctx);
    ctx->cdt_csr_state = -1;

    if (ctx->mf_valid || ctx->tail_dense_valid ||
        !ctx->use_flat_lu || !ctx->lu_l_ap || !ctx->lu_l_ai ||
        !ctx->lu_u_ap || !ctx->lu_u_ai || !ctx->b_ap || !ctx->b_ai || !ctx->b_map ||
        ctx->n == 0 || ctx->nnz > (size_t)0xFFFFFFFFULL)
        return NICS_OK;

    n = ctx->n;
    l_ap = ctx->lu_l_ap;
    l_ai = ctx->lu_l_ai;
    u_ap = ctx->lu_u_ap;
    u_ai = ctx->lu_u_ai;
    b_ap = ctx->b_ap;
    b_ai = ctx->b_ai;
    b_step = ctx->b_step;
    b_map = ctx->b_map;
    col_to_step = ctx->col_to_step;
    rperm = ctx->row_perm;
    rscale = ctx->row_scale;
    cscale = ctx->col_scale;
    if (!b_step && !col_to_step) return NICS_OK;

    /* Pass 1: validate row lengths, diagonal placement, topological indices, and FMA cap */
    {
        const _uint_t rlen_cap = ctx->is_complex ? 2048U : 4096U;
        for (k = 0; k < n; ++k)
        {
            _uint_t ls = l_ap[k], le = l_ap[k + 1];
            _uint_t us = u_ap[k], ue = u_ap[k + 1];
            _uint_t l_len, u_len, rlen, p;
            if (le < ls || ue <= us || u_ai[us] != k) return NICS_OK;
            l_len = le - ls;
            u_len = ue - us;
            if (l_len > rlen_cap || u_len > rlen_cap - l_len) return NICS_OK;
            rlen = l_len + u_len;
            if (rlen > max_rlen) max_rlen = rlen;
            for (p = ls; p < le; ++p)
            {
                _uint_t j = l_ai[p];
                if (j >= k || u_ap[j + 1] <= u_ap[j]) return NICS_OK;
                total_fmas += (size_t)(u_ap[j + 1] - u_ap[j] - 1U);
                if (total_fmas > 32000000ULL) return NICS_OK;
            }
        }
    }

    if (ctx->is_complex && ctx->sn_count > 32U)
        return NICS_OK;

    /* Arithmetic-intensity window:
     *  - < 1.5 FMAs/nnzLU: rows are too sparse to amortize local buffer + tape reads
     *  - > 25.0 FMAs/nnzLU (12.0 for complex): AVX2+FMA supernode panels beat scalar tape updates */
    {
        size_t nnzlu = (ctx->nnz_l + ctx->nnz_u > (size_t)n)
                       ? (ctx->nnz_l + ctx->nnz_u - (size_t)n) : 1U;
        const size_t max_ratio = ctx->is_complex ? 12ULL : 25ULL;
        if (total_fmas > max_ratio * nnzlu) return NICS_OK;
        if (total_fmas * 2ULL < 3ULL * nnzlu) return NICS_OK;
    }

    bnz = (size_t)b_ap[n];
    cdt = (NicsCDTCSR *)calloc(1, sizeof(NicsCDTCSR));
    if (!cdt) return NICS_OK;
    cdt->n = n;
    cdt->max_rlen = max_rlen;
    cdt->total_fmas = total_fmas;
    cdt->has_scale = ctx->has_static_scale ? 1 : 0;
    cdt->is_complex = ctx->is_complex ? 1 : 0;

    cdt->tape_row_ptr = (size_t *)malloc(((size_t)n + 1U) * sizeof(size_t));
    cdt->tape_off     = (uint16_t *)malloc((total_fmas ? total_fmas : 1U) * sizeof(uint16_t));
    cdt->b_off        = (uint16_t *)malloc((bnz ? bnz : 1U) * sizeof(uint16_t));
    cdt->b_map32      = (uint32_t *)malloc((bnz ? bnz : 1U) * sizeof(uint32_t));
    if (cdt->has_scale)
        cdt->b_scale  = (double *)malloc((bnz ? bnz : 1U) * sizeof(double));
    col_to_loc = (uint16_t *)malloc((size_t)n * sizeof(uint16_t));
    col_mark   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!cdt->tape_row_ptr || !cdt->tape_off || !cdt->b_off || !cdt->b_map32 ||
        (cdt->has_scale && !cdt->b_scale) || !col_to_loc || !col_mark)
        goto FAIL_ABORT;

    /* Pass 2: compile direct-address local offsets and verify exact closure */
    for (k = 0; k < n; ++k)
    {
        _uint_t ls = l_ap[k], le = l_ap[k + 1], l_len = le - ls;
        _uint_t us = u_ap[k], ue = u_ap[k + 1], u_len = ue - us;
        _uint_t bs = b_ap[k], be = b_ap[k + 1];
        _uint_t mk = k + 1U;
        _uint_t i, t, p;
        double rs = (cdt->has_scale && rscale) ? rscale[rperm[k]] : 1.0;

        for (i = 0; i < l_len; ++i)
        {
            _uint_t c = l_ai[ls + i];
            if (col_mark[c] == mk) goto FAIL_ABORT;
            col_mark[c] = mk;
            col_to_loc[c] = (uint16_t)i;
        }
        for (t = 0; t < u_len; ++t)
        {
            _uint_t c = u_ai[us + t];
            if (col_mark[c] == mk) goto FAIL_ABORT;
            col_mark[c] = mk;
            col_to_loc[c] = (uint16_t)(l_len + t);
        }

        for (p = bs; p < be; ++p)
        {
            _uint_t orig_c = b_ai[p];
            _uint_t sc = b_step ? b_step[p] : col_to_step[orig_c];
            if (sc >= n || col_mark[sc] != mk) goto FAIL_ABORT;
            cdt->b_off[p] = col_to_loc[sc];
            cdt->b_map32[p] = (uint32_t)b_map[p];
            if (cdt->b_scale)
            {
                double cs = cscale ? cscale[orig_c] : 1.0;
                cdt->b_scale[p] = rs * cs;
            }
        }

        cdt->tape_row_ptr[k] = tpos;
        for (i = 0; i < l_len; ++i)
        {
            _uint_t j = l_ai[ls + i];
            _uint_t q = u_ap[j] + 1U, qe = u_ap[j + 1];
            for (; q < qe; ++q)
            {
                _uint_t c = u_ai[q];
                uint16_t loc;
                if (col_mark[c] != mk) goto FAIL_ABORT;
                loc = col_to_loc[c];
                if (loc <= (uint16_t)i) goto FAIL_ABORT;
                cdt->tape_off[tpos++] = loc;
            }
        }
    }
    cdt->tape_row_ptr[n] = tpos;

    free(col_to_loc);
    free(col_mark);
    ctx->cdt_csr = cdt;
    ctx->cdt_csr_state = 1;
    return NICS_OK;

FAIL_ABORT:
    free(col_to_loc);
    free(col_mark);
    if (cdt)
    {
        free(cdt->tape_row_ptr);
        free(cdt->tape_off);
        free(cdt->b_off);
        free(cdt->b_map32);
        free(cdt->b_scale);
        free(cdt);
    }
    ctx->cdt_csr = NULL;
    ctx->cdt_csr_state = -1;
    return NICS_OK;
}

static inline int cdt_factor_rows_impl(
    const NicsLUContext *ctx,
    const NicsCDTCSR *cdt,
    const _double_t * __restrict ax,
    const _uint_t * __restrict rows,
    _uint_t cnt,
    int has_scale,
    _uint_t *sing_row)
{
    double rb[4096] __attribute__((aligned(64)));
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict rperm = ctx->row_perm;
    const size_t * __restrict tape_row_ptr = cdt->tape_row_ptr;
    const uint16_t * __restrict tape_off = cdt->tape_off;
    const uint16_t * __restrict b_off = cdt->b_off;
    const uint32_t * __restrict b_map32 = cdt->b_map32;
    const double * __restrict b_scale = cdt->b_scale;

    for (_uint_t idx = 0; idx < cnt; ++idx)
    {
        _uint_t k = rows ? rows[idx] : idx;
        _uint_t ls = l_ap[k], le = l_ap[k + 1], l_len = le - ls;
        _uint_t us = u_ap[k], ue = u_ap[k + 1], u_len = ue - us;
        _uint_t bs = b_ap[k], be = b_ap[k + 1];

        /* Leaf fast-path: zero predecessor rows */
        if (l_len == 0U)
        {
            double piv;
            if (u_len == 1U && be == bs + 1U)
            {
                piv = has_scale ? (b_scale[bs] * ax[b_map32[bs]]) : ax[b_map32[bs]];
                if (piv == 0.0 || nics_is_bad_double(piv))
                {
                    *sing_row = rperm[k];
                    return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
                }
                u_ax[us] = piv;
                diag_inv[k] = 1.0 / piv;
                continue;
            }
            if (u_len <= 32U)
            {
                for (_uint_t t = 0; t < u_len; ++t) u_ax[us + t] = 0.0;
            }
            else
            {
                memset(u_ax + us, 0, (size_t)u_len * sizeof(_double_t));
            }
            if (has_scale)
            {
                for (_uint_t p = bs; p < be; ++p)
                    u_ax[us + b_off[p]] = b_scale[p] * ax[b_map32[p]];
            }
            else
            {
                for (_uint_t p = bs; p < be; ++p)
                    u_ax[us + b_off[p]] = ax[b_map32[p]];
            }
            piv = u_ax[us];
            if (piv == 0.0 || nics_is_bad_double(piv))
            {
                *sing_row = rperm[k];
                return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            diag_inv[k] = 1.0 / piv;
            continue;
        }

        /* General row: L1d-resident local buffer + direct-address update tape */
        {
            _uint_t rlen = l_len + u_len;
            const uint16_t * __restrict toff = tape_off + tape_row_ptr[k];
            double piv;

            if (rlen <= 32U)
            {
                for (_uint_t t = 0; t < rlen; ++t) rb[t] = 0.0;
            }
            else
            {
                memset(rb, 0, (size_t)rlen * sizeof(double));
            }

            if (has_scale)
            {
                for (_uint_t p = bs; p < be; ++p)
                    rb[b_off[p]] = b_scale[p] * ax[b_map32[p]];
            }
            else
            {
                for (_uint_t p = bs; p < be; ++p)
                    rb[b_off[p]] = ax[b_map32[p]];
            }

            for (_uint_t i = 0; i < l_len; ++i)
            {
                _uint_t p = ls + i;
                _uint_t j = l_ai[p];
                double lkj = rb[i] * diag_inv[j];
                _uint_t q = u_ap[j] + 1U;
                _uint_t uc = u_ap[j + 1] - q;
                l_ax[p] = lkj;
                if (lkj != 0.0)
                {
                    const _double_t * __restrict ux = u_ax + q;
                    _uint_t t = 0;
                    for (; t + 3U < uc; t += 4U)
                    {
                        rb[toff[t]]      -= lkj * ux[t];
                        rb[toff[t + 1U]] -= lkj * ux[t + 1U];
                        rb[toff[t + 2U]] -= lkj * ux[t + 2U];
                        rb[toff[t + 3U]] -= lkj * ux[t + 3U];
                    }
                    for (; t < uc; ++t)
                        rb[toff[t]] -= lkj * ux[t];
                }
                toff += uc;
            }

            piv = rb[l_len];
            if (piv == 0.0 || nics_is_bad_double(piv))
            {
                *sing_row = rperm[k];
                return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            diag_inv[k] = 1.0 / piv;
            if (u_len <= 16U)
            {
                for (_uint_t t = 0; t < u_len; ++t) u_ax[us + t] = rb[l_len + t];
            }
            else
            {
                memcpy(u_ax + us, rb + l_len, (size_t)u_len * sizeof(_double_t));
            }
        }
    }
    return NICS_OK;
}

static inline int cdt_factor_rows_complex_impl(
    const NicsLUContext *ctx,
    const NicsCDTCSR *cdt,
    const _double_t * __restrict ax,
    const _uint_t * __restrict rows,
    _uint_t cnt,
    int has_scale,
    _uint_t *sing_row)
{
    double rbr[2048] __attribute__((aligned(64)));
    double rbi[2048] __attribute__((aligned(64)));
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict rperm = ctx->row_perm;
    const size_t * __restrict tape_row_ptr = cdt->tape_row_ptr;
    const uint16_t * __restrict tape_off = cdt->tape_off;
    const uint16_t * __restrict b_off = cdt->b_off;
    const uint32_t * __restrict b_map32 = cdt->b_map32;
    const double * __restrict b_scale = cdt->b_scale;

    for (_uint_t idx = 0; idx < cnt; ++idx)
    {
        _uint_t k = rows ? rows[idx] : idx;
        _uint_t ls = l_ap[k], le = l_ap[k + 1], l_len = le - ls;
        _uint_t us = u_ap[k], ue = u_ap[k + 1], u_len = ue - us;
        _uint_t bs = b_ap[k], be = b_ap[k + 1];

        if (l_len == 0U)
        {
            double pr, pi;
            if (u_len == 1U && be == bs + 1U)
            {
                size_t mp = (size_t)b_map32[bs];
                if (has_scale)
                {
                    double s = b_scale[bs];
                    pr = s * ax[2 * mp];
                    pi = s * ax[2 * mp + 1];
                }
                else
                {
                    pr = ax[2 * mp];
                    pi = ax[2 * mp + 1];
                }
                if ((pr == 0.0 && pi == 0.0) || nics_is_bad_double(pr) || nics_is_bad_double(pi))
                {
                    *sing_row = rperm[k];
                    return (pr == 0.0 && pi == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
                }
                u_ax[2 * us] = pr;
                u_ax[2 * us + 1] = pi;
                nics_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
                continue;
            }
            if (u_len <= 16U)
            {
                for (_uint_t t = 0; t < 2U * u_len; ++t) u_ax[2 * us + t] = 0.0;
            }
            else
            {
                memset(u_ax + 2 * us, 0, (size_t)u_len * 2U * sizeof(_double_t));
            }
            if (has_scale)
            {
                for (_uint_t p = bs; p < be; ++p)
                {
                    size_t dst = (size_t)(us + b_off[p]) * 2U;
                    size_t mp = (size_t)b_map32[p];
                    double s = b_scale[p];
                    u_ax[dst]     = s * ax[2 * mp];
                    u_ax[dst + 1] = s * ax[2 * mp + 1];
                }
            }
            else
            {
                for (_uint_t p = bs; p < be; ++p)
                {
                    size_t dst = (size_t)(us + b_off[p]) * 2U;
                    size_t mp = (size_t)b_map32[p];
                    u_ax[dst]     = ax[2 * mp];
                    u_ax[dst + 1] = ax[2 * mp + 1];
                }
            }
            pr = u_ax[2 * us];
            pi = u_ax[2 * us + 1];
            if ((pr == 0.0 && pi == 0.0) || nics_is_bad_double(pr) || nics_is_bad_double(pi))
            {
                *sing_row = rperm[k];
                return (pr == 0.0 && pi == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            nics_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
            continue;
        }

        {
            _uint_t rlen = l_len + u_len;
            const uint16_t * __restrict toff = tape_off + tape_row_ptr[k];
            double pr, pi;

            if (rlen <= 32U)
            {
                for (_uint_t t = 0; t < rlen; ++t) { rbr[t] = 0.0; rbi[t] = 0.0; }
            }
            else
            {
                memset(rbr, 0, (size_t)rlen * sizeof(double));
                memset(rbi, 0, (size_t)rlen * sizeof(double));
            }

            if (has_scale)
            {
                for (_uint_t p = bs; p < be; ++p)
                {
                    uint16_t off = b_off[p];
                    size_t mp = (size_t)b_map32[p];
                    double s = b_scale[p];
                    rbr[off] = s * ax[2 * mp];
                    rbi[off] = s * ax[2 * mp + 1];
                }
            }
            else
            {
                for (_uint_t p = bs; p < be; ++p)
                {
                    uint16_t off = b_off[p];
                    size_t mp = (size_t)b_map32[p];
                    rbr[off] = ax[2 * mp];
                    rbi[off] = ax[2 * mp + 1];
                }
            }

            for (_uint_t i = 0; i < l_len; ++i)
            {
                _uint_t p = ls + i;
                _uint_t j = l_ai[p];
                double lr, li;
                _uint_t q = u_ap[j] + 1U;
                _uint_t uc = u_ap[j + 1] - q;
                nics_cmul(rbr[i], rbi[i], diag_inv[2 * j], diag_inv[2 * j + 1], &lr, &li);
                l_ax[2 * p] = lr;
                l_ax[2 * p + 1] = li;
                if (lr != 0.0 || li != 0.0)
                {
                    const _double_t * __restrict ux = u_ax + 2 * q;
                    _uint_t t = 0;
                    for (; t + 3U < uc; t += 4U)
                    {
                        uint16_t o0 = toff[t], o1 = toff[t + 1U], o2 = toff[t + 2U], o3 = toff[t + 3U];
                        double u0r = ux[2 * t],     u0i = ux[2 * t + 1];
                        double u1r = ux[2 * t + 2], u1i = ux[2 * t + 3];
                        double u2r = ux[2 * t + 4], u2i = ux[2 * t + 5];
                        double u3r = ux[2 * t + 6], u3i = ux[2 * t + 7];
                        rbr[o0] -= (lr * u0r - li * u0i); rbi[o0] -= (lr * u0i + li * u0r);
                        rbr[o1] -= (lr * u1r - li * u1i); rbi[o1] -= (lr * u1i + li * u1r);
                        rbr[o2] -= (lr * u2r - li * u2i); rbi[o2] -= (lr * u2i + li * u2r);
                        rbr[o3] -= (lr * u3r - li * u3i); rbi[o3] -= (lr * u3i + li * u3r);
                    }
                    for (; t < uc; ++t)
                    {
                        uint16_t o = toff[t];
                        double ur = ux[2 * t], ui = ux[2 * t + 1];
                        rbr[o] -= (lr * ur - li * ui);
                        rbi[o] -= (lr * ui + li * ur);
                    }
                }
                toff += uc;
            }

            pr = rbr[l_len];
            pi = rbi[l_len];
            if ((pr == 0.0 && pi == 0.0) || nics_is_bad_double(pr) || nics_is_bad_double(pi))
            {
                *sing_row = rperm[k];
                return (pr == 0.0 && pi == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            nics_cdiv(1.0, 0.0, pr, pi, &diag_inv[2 * k], &diag_inv[2 * k + 1]);
            for (_uint_t t = 0; t < u_len; ++t)
            {
                u_ax[2 * (us + t)]     = rbr[l_len + t];
                u_ax[2 * (us + t) + 1] = rbi[l_len + t];
            }
        }
    }
    return NICS_OK;
}

static int cdt_factor_row_list(
    const NicsLUContext *ctx,
    const _double_t * __restrict ax,
    const _uint_t * __restrict rows,
    _uint_t cnt,
    _uint_t *sing_row)
{
    const NicsCDTCSR *cdt = (const NicsCDTCSR *)ctx->cdt_csr;
    if (cdt->is_complex)
    {
        if (cdt->has_scale)
            return cdt_factor_rows_complex_impl(ctx, cdt, ax, rows, cnt, 1, sing_row);
        return cdt_factor_rows_complex_impl(ctx, cdt, ax, rows, cnt, 0, sing_row);
    }
    if (cdt->has_scale)
        return cdt_factor_rows_impl(ctx, cdt, ax, rows, cnt, 1, sing_row);
    return cdt_factor_rows_impl(ctx, cdt, ax, rows, cnt, 0, sing_row);
}

int nics_cdt_factor_serial(NicsLUContext *ctx, const _double_t *ax)
{
    _uint_t sr = 0;
    int rc = cdt_factor_row_list(ctx, ax, NULL, ctx->n, &sr);
    if (rc != NICS_OK)
    {
        ctx->stat[18] = (double)sr;
        return rc;
    }
    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    ctx->det_valid = 0;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

int nics_cdt_factor_row_list(NicsLUContext *ctx, const _double_t *ax, const _uint_t *rows, _uint_t nrows)
{
    _uint_t sr = 0;
    int rc;
    if (!ctx || !ax || ctx->cdt_csr_state != 1 || !ctx->cdt_csr) return NICS_ERR_ARGUMENT;
    if (nrows == 0) return NICS_OK;
    rc = cdt_factor_row_list(ctx, ax, rows, nrows, &sr);
    if (rc != NICS_OK)
    {
        ctx->stat[18] = (double)sr;
        return rc;
    }
    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    ctx->det_valid = 0;
    return NICS_OK;
}

void nics_et_free(NicsLUContext *ctx)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    if (!et) { ctx->et_csr_valid = 0; return; }
    free(et->sub_off);
    free(et->sub_rows);
    free(et->spine_rows);
    free(et->row_to_sub);
    free(et->dirty_sub_mark);
    free(et->dirty_sub_list);
    free(et);
    ctx->et_csr = NULL;
    ctx->et_csr_valid = 0;
}

int nics_et_build(NicsLUContext *ctx)
{
    _uint_t n = ctx->n;
    nics_et_free(ctx);

    if (!ctx || ctx->is_complex || (ctx->mf_valid && !(ctx->mf_is_ext && nics_mf_real_ext_is_flat(ctx))) || ctx->tail_dense_valid || ctx->btf_active)
        return NICS_OK;
    if (!ctx->has_sym_lu || !ctx->use_flat_lu || n < 2000U)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;

    _uint_t *par = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    double  *fl_row = (double *)calloc((size_t)n, sizeof(double));
    double  *fl_sub = (double *)calloc((size_t)n, sizeof(double));
    unsigned char *in_spine = (unsigned char *)calloc((size_t)n, 1);
    _uint_t *sub_id = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!par || !fl_row || !fl_sub || !in_spine || !sub_id)
    {
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_ERR_OOM;
    }

    for (_uint_t k = 0; k < n; ++k) par[k] = NICS_EMPTY;
    double tot_fl = 0.0;
    for (_uint_t k = 0; k < n; ++k)
    {
        double f = 0.0;
        for (_uint_t p = ctx->lu_l_ap[k]; p < ctx->lu_l_ap[k + 1]; ++p)
        {
            _uint_t j = ctx->lu_l_ai[p];
            if (par[j] == NICS_EMPTY) par[j] = k;
            f += 2.0 * (double)(ctx->lu_u_ap[j + 1] - ctx->lu_u_ap[j] - 1U);
        }
        fl_row[k] = f + (double)(ctx->lu_u_ap[k + 1] - ctx->lu_u_ap[k]) + 1.0;
        tot_fl += fl_row[k];
    }

    for (_uint_t k = 0; k < n; ++k)
    {
        fl_sub[k] += fl_row[k];
        if (par[k] != NICS_EMPTY) fl_sub[par[k]] += fl_sub[k];
    }

    /* Cut into balanced subtrees (target <= tot_fl / 16 per subtree for 4-core load balance) */
    double cut_fl = tot_fl / 16.0;
    for (_int_t ki = (_int_t)n - 1; ki >= 0; --ki)
    {
        _uint_t k = (_uint_t)ki;
        if (fl_sub[k] > cut_fl) in_spine[k] = 1;
    }
    for (_uint_t k = 0; k < n; ++k)
        if (in_spine[k] && par[k] != NICS_EMPTY) in_spine[par[k]] = 1;

    /* Assign initial subtree IDs & run exact asymmetric dependency closure */
    _uint_t n_sub = 0;
    for (int iter = 0; iter < 16; ++iter)
    {
        n_sub = 0;
        for (_uint_t k = 0; k < n; ++k) sub_id[k] = NICS_EMPTY;
        for (_int_t ki = (_int_t)n - 1; ki >= 0; --ki)
        {
            _uint_t k = (_uint_t)ki;
            if (in_spine[k]) continue;
            if (par[k] == NICS_EMPTY || in_spine[par[k]]) sub_id[k] = n_sub++;
            else sub_id[k] = sub_id[par[k]];
        }
        int promoted = 0;
        for (_uint_t k = 0; k < n; ++k)
        {
            if (in_spine[k]) continue;
            _uint_t sk = sub_id[k];
            for (_uint_t p = ctx->lu_l_ap[k]; p < ctx->lu_l_ap[k + 1]; ++p)
            {
                _uint_t j = ctx->lu_l_ai[p];
                if (in_spine[j] || sub_id[j] != sk)
                {
                    _uint_t u = k;
                    while (u != NICS_EMPTY && !in_spine[u])
                    {
                        in_spine[u] = 1;
                        u = par[u];
                    }
                    promoted = 1;
                    break;
                }
            }
        }
        if (!promoted) break;
    }

    /* Final verification & statistics */
    n_sub = 0;
    for (_uint_t k = 0; k < n; ++k) sub_id[k] = NICS_EMPTY;
    for (_int_t ki = (_int_t)n - 1; ki >= 0; --ki)
    {
        _uint_t k = (_uint_t)ki;
        if (in_spine[k]) continue;
        if (par[k] == NICS_EMPTY || in_spine[par[k]]) sub_id[k] = n_sub++;
        else sub_id[k] = sub_id[par[k]];
    }

    _uint_t n_spine = 0;
    double spine_fl = 0.0;
    int bad_cross = 0;
    for (_uint_t k = 0; k < n; ++k)
    {
        if (in_spine[k]) { n_spine++; spine_fl += fl_row[k]; }
        else
        {
            _uint_t sk = sub_id[k];
            for (_uint_t p = ctx->lu_l_ap[k]; p < ctx->lu_l_ap[k + 1]; ++p)
            {
                _uint_t j = ctx->lu_l_ai[p];
                if (in_spine[j] || sub_id[j] != sk) { bad_cross = 1; break; }
            }
            if (bad_cross) break;
        }
    }

    if (bad_cross || n_sub < 4U || n_spine >= n / 4U || spine_fl > 0.50 * tot_fl)
    {
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_OK;
    }

    /* Compute per-subtree row counts & flops, sort subtrees by descending flops (LPT scheduling) */
    _uint_t *scnt = (_uint_t *)calloc((size_t)n_sub, sizeof(_uint_t));
    EtSubSort *ssort = (EtSubSort *)malloc((size_t)n_sub * sizeof(EtSubSort));
    _uint_t *remap = (_uint_t *)malloc((size_t)n_sub * sizeof(_uint_t));
    if (!scnt || !ssort || !remap)
    {
        free(scnt); free(ssort); free(remap);
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_ERR_OOM;
    }
    for (_uint_t s = 0; s < n_sub; ++s) { ssort[s].id = s; ssort[s].fl = 0.0; }
    for (_uint_t k = 0; k < n; ++k)
    {
        if (!in_spine[k])
        {
            _uint_t s = sub_id[k];
            scnt[s]++;
            ssort[s].fl += fl_row[k];
        }
    }
    qsort(ssort, (size_t)n_sub, sizeof(EtSubSort), cmp_sub_desc);

    /* Coalesce tiny leaf subtrees into ~64 balanced buckets so atomic fetch overhead is zero */
    _uint_t max_buckets = 64U;
    _uint_t n_bkt = (n_sub <= max_buckets) ? n_sub : max_buckets;
    double *bkt_fl = (double *)calloc((size_t)n_bkt, sizeof(double));
    _uint_t *bkt_cnt = (_uint_t *)calloc((size_t)n_bkt, sizeof(_uint_t));
    if (!bkt_fl || !bkt_cnt)
    {
        free(bkt_fl); free(bkt_cnt); free(scnt); free(ssort); free(remap);
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_ERR_OOM;
    }
    for (_uint_t i = 0; i < n_sub; ++i)
    {
        _uint_t orig_s = ssort[i].id;
        _uint_t best_b = 0;
        if (i < n_bkt) best_b = i;
        else
        {
            for (_uint_t b = 1; b < n_bkt; ++b)
                if (bkt_fl[b] < bkt_fl[best_b]) best_b = b;
        }
        remap[orig_s] = best_b;
        bkt_fl[best_b] += ssort[i].fl;
        bkt_cnt[best_b] += scnt[orig_s];
    }

    NicsETCSR *et = (NicsETCSR *)calloc(1, sizeof(NicsETCSR));
    if (!et)
    {
        free(bkt_fl); free(bkt_cnt); free(scnt); free(ssort); free(remap);
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_ERR_OOM;
    }
    et->n = n;
    et->n_sub = n_bkt;
    et->n_spine = n_spine;
    et->sub_off = (_uint_t *)malloc(((size_t)n_bkt + 1U) * sizeof(_uint_t));
    et->sub_rows = (_uint_t *)malloc(((size_t)(n - n_spine) ? (size_t)(n - n_spine) : 1U) * sizeof(_uint_t));
    et->spine_rows = (_uint_t *)malloc(((size_t)n_spine ? (size_t)n_spine : 1U) * sizeof(_uint_t));
    et->row_to_sub = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    et->dirty_sub_mark = (uint8_t *)calloc((size_t)n_bkt, sizeof(uint8_t));
    et->dirty_sub_list = (_uint_t *)malloc((size_t)n_bkt * sizeof(_uint_t));
    if (!et->sub_off || !et->sub_rows || !et->spine_rows ||
        !et->row_to_sub || !et->dirty_sub_mark || !et->dirty_sub_list)
    {
        ctx->et_csr = et; nics_et_free(ctx);
        free(bkt_fl); free(bkt_cnt); free(scnt); free(ssort); free(remap);
        free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);
        return NICS_ERR_OOM;
    }

    et->sub_off[0] = 0;
    for (_uint_t b = 0; b < n_bkt; ++b)
    {
        et->sub_off[b + 1] = et->sub_off[b] + bkt_cnt[b];
        bkt_cnt[b] = et->sub_off[b];
    }
    _uint_t sp_pos = 0;
    /* Because we scan k = 0..n-1 in ascending order, every bucket's rows are strictly ascending! */
    for (_uint_t k = 0; k < n; ++k)
    {
        if (in_spine[k])
        {
            et->spine_rows[sp_pos++] = k;
            et->row_to_sub[k] = NICS_EMPTY;
        }
        else
        {
            _uint_t b = remap[sub_id[k]];
            et->sub_rows[bkt_cnt[b]++] = k;
            et->row_to_sub[k] = b;
        }
    }

    free(bkt_fl); free(bkt_cnt); free(scnt); free(ssort); free(remap);
    free(par); free(fl_row); free(fl_sub); free(in_spine); free(sub_id);

    ctx->et_csr = et;
    ctx->et_csr_valid = 1;
    return NICS_OK;
}

/* Hoisted flat-CSR factorization loop over a topologically sorted row list (zero atomics!) */
static int et_factor_row_list(
    NicsLUContext *ctx, NicsThreadWork *ws, const _double_t * __restrict ax,
    const _uint_t * __restrict rows, _uint_t cnt, int check_stab, _uint_t *sing_row)
{
    double * __restrict w = ws->w_real;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    const _double_t * __restrict rscale = ctx->row_scale;
    const _double_t * __restrict cscale = ctx->col_scale;
    const _uint_t * __restrict rperm = ctx->row_perm;
    const int has_scale = ctx->has_static_scale;

    for (_uint_t idx = 0; idx < cnt; ++idx)
    {
        _uint_t k = rows[idx];
        _uint_t p, pe;

        /* 1. Scatter B[k, *] into w[] */
        if (!has_scale)
        {
            for (p = b_ap[k], pe = b_ap[k + 1]; p < pe; ++p)
                w[b_step ? b_step[p] : col_to_step[b_ai[p]]] = ax[b_map[p]];
        }
        else
        {
            double rs = rscale ? rscale[rperm[k]] : 1.0;
            for (p = b_ap[k], pe = b_ap[k + 1]; p < pe; ++p)
            {
                _uint_t orig_c = b_ai[p];
                double cs = cscale ? cscale[orig_c] : 1.0;
                w[b_step ? b_step[p] : col_to_step[orig_c]] = rs * ax[b_map[p]] * cs;
            }
        }

        /* 2. Left-looking L[k, 0..k-1] updates */
        for (p = l_ap[k], pe = l_ap[k + 1]; p < pe; ++p)
        {
            _uint_t j = l_ai[p];
            double wj = w[j];
            w[j] = 0.0;
            double lkj = wj * diag_inv[j];
            l_ax[p] = lkj;
            if (lkj != 0.0)
            {
                _uint_t q = u_ap[j] + 1U, qe = u_ap[j + 1];
                for (; q + 3U < qe; q += 4U)
                {
                    w[u_ai[q]]      -= lkj * u_ax[q];
                    w[u_ai[q + 1U]] -= lkj * u_ax[q + 1U];
                    w[u_ai[q + 2U]] -= lkj * u_ax[q + 2U];
                    w[u_ai[q + 3U]] -= lkj * u_ax[q + 3U];
                }
                for (; q < qe; ++q)
                    w[u_ai[q]] -= lkj * u_ax[q];
            }
        }

        /* 3. Extract pivot and U[k, k..n-1] while zeroing w[] */
        {
            double piv = w[k];
            w[k] = 0.0;
            _uint_t us = u_ap[k], ue = u_ap[k + 1];
            double apiv = fabs(piv);
            if (nics_is_bad_double(piv) || piv == 0.0)
            {
                for (p = us + 1U; p < ue; ++p) w[u_ai[p]] = 0.0;
                *sing_row = rperm[k];
                return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            u_ax[us] = piv;
            diag_inv[k] = 1.0 / piv;
            if (check_stab)
            {
                double rmax = apiv;
                for (p = us + 1U; p < ue; ++p)
                {
                    _uint_t c = u_ai[p];
                    double v = w[c];
                    w[c] = 0.0;
                    u_ax[p] = v;
                    double av = fabs(v);
                    if (av > rmax) rmax = av;
                }
                if (apiv < 1e-12 * rmax)
                {
                    *sing_row = rperm[k];
                    return NICS_ERR_NUM_SINGULAR;
                }
            }
            else
            {
                for (p = us + 1U; p < ue; ++p)
                {
                    _uint_t c = u_ai[p];
                    u_ax[p] = w[c];
                    w[c] = 0.0;
                }
            }
        }
    }
    return NICS_OK;
}

void nics_et_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    int tid = ws->tid, nth = (int)et->n_act;
    if (tid >= nth) return;

    if (nics_ws_ensure(ws, et->n, 0) != NICS_OK)
    {
        int exp = NICS_OK;
        __atomic_compare_exchange_n(&et->par_err, &exp, NICS_ERR_OOM, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    else
    {
        if (ws->w_dirty)
        {
            memset(ws->w_real, 0, (size_t)et->n * sizeof(_double_t));
            ws->w_dirty = 0;
        }
        /* Phase 1: Zero-barrier independent subtree buckets */
        _uint_t sub_limit = et->partial_mode ? et->n_dirty_sub : et->n_sub;
        for (;;)
        {
            if (__atomic_load_n(&et->par_err, __ATOMIC_RELAXED) != NICS_OK) break;
            _uint_t idx = __atomic_fetch_add(&et->sub_next, 1U, __ATOMIC_RELAXED);
            if (idx >= sub_limit) break;
            _uint_t b = et->partial_mode ? et->dirty_sub_list[idx] : idx;
            _uint_t s0 = et->sub_off[b], s1 = et->sub_off[b + 1];
            _uint_t sr = 0;
            int rc = et_factor_row_list(ctx, ws, et->ax, et->sub_rows + s0, s1 - s0, et->check_stab, &sr);
            if (rc != NICS_OK)
            {
                int exp = NICS_OK;
                if (__atomic_compare_exchange_n(&et->par_err, &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                    et->par_sing = sr;
                ws->w_dirty = 1;
                break;
            }
        }
    }

    /* Single barrier between independent forest and tiny top spine */
    nics_fast_barrier_wait(&et->bar_cnt, &et->bar_gen, &et->bar_waiters, nth);
    if (__atomic_load_n(&et->par_err, __ATOMIC_ACQUIRE) != NICS_OK) return;

    /* Phase 2: Thread 0 factors the tiny top spine */
    if (tid == 0 && et->n_spine > 0)
    {
        _uint_t sr = 0;
        int rc = et_factor_row_list(ctx, ws, et->ax, et->spine_rows, et->n_spine, et->check_stab, &sr);
        if (rc != NICS_OK)
        {
            int exp = NICS_OK;
            if (__atomic_compare_exchange_n(&et->par_err, &exp, rc, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                et->par_sing = sr;
            ws->w_dirty = 1;
        }
    }
}

int nics_et_factor(NicsLUContext *ctx, const _double_t *ax, int threads, int check_stab)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    if (!et) return NICS_ERR_NOT_ANALYZED;
    int use_t = (threads < ctx->pool_size) ? threads : ctx->pool_size;
    if (use_t > 256) use_t = 256;

    ctx->active_threads = use_t;
    et->partial_mode = 0;
    et->ax = ax;
    et->n_act = (_uint_t)use_t;
    et->check_stab = check_stab;
    et->sub_next = 0;
    et->bar_cnt = 0;
    et->bar_gen = 0;
    et->bar_waiters = 0;
    et->par_err = NICS_OK;
    et->par_sing = 0;

    int rc = nics_parallel_dispatch(ctx, NICS_JOB_ET_CSR);
    if (rc != NICS_OK) return rc;
    if (et->par_err != NICS_OK)
    {
        ctx->stat[18] = (double)et->par_sing;
        return et->par_err;
    }

    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    ctx->det_valid = 0;
    ctx->stat[17] = 5.0; /* Zero-Barrier ETree-Forest CSR */
    return NICS_OK;
}

int nics_et_factor_partial(NicsLUContext *ctx, const _double_t *ax, int threads,
                           const _uint_t *chg_rows, _uint_t n_chg_rows, int *did_partial)
{
    NicsETCSR *et = ctx ? (NicsETCSR *)ctx->et_csr : NULL;
    _uint_t i, nd = 0, dirty_rows;
    int use_t, rc;

    if (did_partial) *did_partial = 0;
    if (!et || !ctx->row_inv || !et->row_to_sub || !et->dirty_sub_mark || !et->dirty_sub_list)
        return NICS_OK;
    if (!ctx->threads_created || ctx->pool_size <= 1)
        return NICS_OK;

    memset(et->dirty_sub_mark, 0, (size_t)et->n_sub * sizeof(uint8_t));
    for (i = 0; i < n_chg_rows; ++i)
    {
        _uint_t st = ctx->row_inv[chg_rows[i]];
        _uint_t b = et->row_to_sub[st];
        if (b != NICS_EMPTY) et->dirty_sub_mark[b] = 1;
    }

    dirty_rows = et->n_spine;
    for (i = 0; i < et->n_sub; ++i)
    {
        if (et->dirty_sub_mark[i])
        {
            et->dirty_sub_list[nd++] = i;
            dirty_rows += et->sub_off[i + 1] - et->sub_off[i];
        }
    }
    if ((double)dirty_rows >= 0.55 * (double)et->n)
        return NICS_OK;

    use_t = (threads < ctx->pool_size) ? threads : ctx->pool_size;
    if (use_t > 256) use_t = 256;
    if (use_t < 1) use_t = 1;

    ctx->active_threads = use_t;
    et->partial_mode = 1;
    et->n_dirty_sub = nd;
    et->ax = ax;
    et->n_act = (_uint_t)use_t;
    et->check_stab = 0;
    et->sub_next = 0;
    et->bar_cnt = 0;
    et->bar_gen = 0;
    et->bar_waiters = 0;
    et->par_err = NICS_OK;
    et->par_sing = 0;

    rc = nics_parallel_dispatch(ctx, NICS_JOB_ET_CSR);
    et->partial_mode = 0;
    if (rc != NICS_OK)
    {
        if (did_partial) *did_partial = 1;
        return rc;
    }
    if (et->par_err != NICS_OK)
    {
        ctx->stat[18] = (double)et->par_sing;
        if (did_partial) *did_partial = 1;
        return et->par_err;
    }

    ctx->sn_dirty = 0;
    ctx->mf_dirty = 0;
    ctx->tail_dense_dirty = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
    ctx->stat[15] += 1.0;
    if (did_partial) *did_partial = 1;
    return NICS_OK;
}

/* ============================================================================
 * Zero-Accumulator Parallel Triangular Solve (ET-Solve)
 * ============================================================================ */

static inline void et_solve_l_rows_fused(
    const NicsLUContext *ctx, double * __restrict y, const double * __restrict b,
    const _uint_t * __restrict rows, _uint_t cnt)
{
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    if (rs)
    {
        for (_uint_t idx = 0; idx < cnt; ++idx)
        {
            _uint_t k = rows[idx];
            _uint_t r = rp[k];
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            double sum = rs[r] * b[r];
            for (; p + 3U < pe; p += 4U)
                sum -= l_ax[p] * y[l_ai[p]] + l_ax[p + 1U] * y[l_ai[p + 1U]]
                     + l_ax[p + 2U] * y[l_ai[p + 2U]] + l_ax[p + 3U] * y[l_ai[p + 3U]];
            for (; p < pe; ++p) sum -= l_ax[p] * y[l_ai[p]];
            y[k] = sum;
        }
    }
    else
    {
        for (_uint_t idx = 0; idx < cnt; ++idx)
        {
            _uint_t k = rows[idx];
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            double sum = b[rp[k]];
            for (; p + 3U < pe; p += 4U)
                sum -= l_ax[p] * y[l_ai[p]] + l_ax[p + 1U] * y[l_ai[p + 1U]]
                     + l_ax[p + 2U] * y[l_ai[p + 2U]] + l_ax[p + 3U] * y[l_ai[p + 3U]];
            for (; p < pe; ++p) sum -= l_ax[p] * y[l_ai[p]];
            y[k] = sum;
        }
    }
}

static inline void et_solve_u_rows_rev_fused(
    const NicsLUContext *ctx, double * __restrict y, double * __restrict x,
    const _uint_t * __restrict rows, _uint_t cnt)
{
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict cs = ctx->col_scale;
    if (cs)
    {
        for (_uint_t idx = cnt; idx > 0; )
        {
            _uint_t k = rows[--idx];
            _uint_t p = u_ap[k] + 1U, pe = u_ap[k + 1];
            double sum = y[k], val;
            _uint_t c_orig = cp[k];
            for (; p + 3U < pe; p += 4U)
                sum -= u_ax[p] * y[u_ai[p]] + u_ax[p + 1U] * y[u_ai[p + 1U]]
                     + u_ax[p + 2U] * y[u_ai[p + 2U]] + u_ax[p + 3U] * y[u_ai[p + 3U]];
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            val = sum * dinv[k];
            y[k] = val;
            x[c_orig] = cs[c_orig] * val;
        }
    }
    else
    {
        for (_uint_t idx = cnt; idx > 0; )
        {
            _uint_t k = rows[--idx];
            _uint_t p = u_ap[k] + 1U, pe = u_ap[k + 1];
            double sum = y[k], val;
            for (; p + 3U < pe; p += 4U)
                sum -= u_ax[p] * y[u_ai[p]] + u_ax[p + 1U] * y[u_ai[p + 1U]]
                     + u_ax[p + 2U] * y[u_ai[p + 2U]] + u_ax[p + 3U] * y[u_ai[p + 3U]];
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            val = sum * dinv[k];
            y[k] = val;
            x[cp[k]] = val;
        }
    }
}

void nics_et_solve_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    int tid = ws->tid, nth = (int)et->n_act;
    if (tid >= nth) return;
    double * __restrict y = ctx->solve_y;
    const double *b = et->solve_b;
    double *x = et->solve_x;

    /* 1. Parallel fused perm/scale + forward L on independent subtree buckets */
    for (;;)
    {
        _uint_t bkt = __atomic_fetch_add(&et->sub_next, 1U, __ATOMIC_RELAXED);
        if (bkt >= et->n_sub) break;
        _uint_t s0 = et->sub_off[bkt], s1 = et->sub_off[bkt + 1];
        et_solve_l_rows_fused(ctx, y, b, et->sub_rows + s0, s1 - s0);
    }
    nics_fast_barrier_wait(&et->bar_cnt, &et->bar_gen, &et->bar_waiters, nth);

    /* 2. Thread 0 solves top spine (all b[] reads finish before any x[] write -> safe for x==b) */
    if (tid == 0)
    {
        if (et->n_spine > 0)
        {
            et_solve_l_rows_fused(ctx, y, b, et->spine_rows, et->n_spine);
            et_solve_u_rows_rev_fused(ctx, y, x, et->spine_rows, et->n_spine);
        }
        __atomic_store_n(&et->sub_next, 0, __ATOMIC_RELAXED);
    }
    nics_fast_barrier_wait(&et->bar_cnt, &et->bar_gen, &et->bar_waiters, nth);

    /* 3. Parallel backward U fused with unperm/unscale on independent subtree buckets */
    for (;;)
    {
        _uint_t bkt = __atomic_fetch_add(&et->sub_next, 1U, __ATOMIC_RELAXED);
        if (bkt >= et->n_sub) break;
        _uint_t s0 = et->sub_off[bkt], s1 = et->sub_off[bkt + 1];
        et_solve_u_rows_rev_fused(ctx, y, x, et->sub_rows + s0, s1 - s0);
    }
}

int nics_et_solve(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    if (!et) return NICS_ERR_NOT_FACTORIZED;
    int use_t = ctx->pool_size;
    if (use_t > 256) use_t = 256;

    ctx->active_threads = use_t;
    et->solve_b = b;
    et->solve_x = x;
    et->n_act = (_uint_t)use_t;
    et->sub_next = 0;
    et->bar_cnt = 0;
    et->bar_gen = 0;
    et->bar_waiters = 0;
    return nics_parallel_dispatch(ctx, NICS_JOB_ET_SOLVE);
}
