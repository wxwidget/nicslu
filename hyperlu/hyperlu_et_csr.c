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
} NicsETCSR;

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

void nics_et_free(NicsLUContext *ctx)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    if (!et) { ctx->et_csr_valid = 0; return; }
    free(et->sub_off);
    free(et->sub_rows);
    free(et->spine_rows);
    free(et);
    ctx->et_csr = NULL;
    ctx->et_csr_valid = 0;
}

int nics_et_build(NicsLUContext *ctx)
{
    _uint_t n = ctx->n;
    nics_et_free(ctx);

    if (!ctx || ctx->is_complex || ctx->mf_valid || ctx->tail_dense_valid || ctx->btf_active)
        return NICS_OK;
    if (!ctx->has_sym_lu || !ctx->use_flat_lu || n < 4000U)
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
    if (!et->sub_off || !et->sub_rows || !et->spine_rows)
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
        if (in_spine[k]) et->spine_rows[sp_pos++] = k;
        else et->sub_rows[bkt_cnt[remap[sub_id[k]]]++] = k;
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
        for (;;)
        {
            if (__atomic_load_n(&et->par_err, __ATOMIC_RELAXED) != NICS_OK) break;
            _uint_t b = __atomic_fetch_add(&et->sub_next, 1U, __ATOMIC_RELAXED);
            if (b >= et->n_sub) break;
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

/* ============================================================================
 * Zero-Accumulator Parallel Triangular Solve (ET-Solve)
 * ============================================================================ */

static inline void et_solve_l_rows_fused(
    const NicsLUContext *ctx, const _double_t * __restrict b, double * __restrict y,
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
    const NicsLUContext *ctx, double * __restrict y, _double_t * __restrict x,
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
            double sum = y[k];
            for (; p + 3U < pe; p += 4U)
                sum -= u_ax[p] * y[u_ai[p]] + u_ax[p + 1U] * y[u_ai[p + 1U]]
                     + u_ax[p + 2U] * y[u_ai[p + 2U]] + u_ax[p + 3U] * y[u_ai[p + 3U]];
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            double yk = sum * dinv[k];
            _uint_t c = cp[k];
            y[k] = yk;
            x[c] = cs[c] * yk;
        }
    }
    else
    {
        for (_uint_t idx = cnt; idx > 0; )
        {
            _uint_t k = rows[--idx];
            _uint_t p = u_ap[k] + 1U, pe = u_ap[k + 1];
            double sum = y[k];
            for (; p + 3U < pe; p += 4U)
                sum -= u_ax[p] * y[u_ai[p]] + u_ax[p + 1U] * y[u_ai[p + 1U]]
                     + u_ax[p + 2U] * y[u_ai[p + 2U]] + u_ax[p + 3U] * y[u_ai[p + 3U]];
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            double yk = sum * dinv[k];
            y[k] = yk;
            x[cp[k]] = yk;
        }
    }
}

void nics_et_solve_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws)
{
    NicsETCSR *et = (NicsETCSR *)ctx->et_csr;
    int tid = ws->tid, nth = (int)et->n_act;
    if (tid >= nth) return;
    double * __restrict y = ctx->solve_y;
    const double * __restrict b = et->solve_b;
    double * __restrict x = et->solve_x;

    /* 1. Fused permute/scale + forward L on independent subtree buckets (ZERO atomics!) */
    for (;;)
    {
        _uint_t bkt = __atomic_fetch_add(&et->sub_next, 1U, __ATOMIC_RELAXED);
        if (bkt >= et->n_sub) break;
        _uint_t s0 = et->sub_off[bkt], s1 = et->sub_off[bkt + 1];
        et_solve_l_rows_fused(ctx, b, y, et->sub_rows + s0, s1 - s0);
    }
    nics_fast_barrier_wait(&et->bar_cnt, &et->bar_gen, &et->bar_waiters, nth);

    /* 2. Thread 0 solves tiny top spine (fused L_spine forward + U_spine backward + unpermute/unscale) */
    if (tid == 0)
    {
        if (et->n_spine > 0)
        {
            et_solve_l_rows_fused(ctx, b, y, et->spine_rows, et->n_spine);
            et_solve_u_rows_rev_fused(ctx, y, x, et->spine_rows, et->n_spine);
        }
        __atomic_store_n(&et->sub_next, 0, __ATOMIC_RELAXED);
    }
    nics_fast_barrier_wait(&et->bar_cnt, &et->bar_gen, &et->bar_waiters, nth);

    /* 3. Fused backward U + unpermute/unscale on independent subtree buckets (read-only y[spine]) */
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
