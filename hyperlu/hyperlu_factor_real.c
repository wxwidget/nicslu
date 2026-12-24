/*
 * nicslu_factor_real.c
 *
 * Real-valued Gilbert-Peierls left-looking sparse LU factorization
 * with threshold partial pivoting (preserving ordering via preferred pivot),
 * plus zero-DFS flat-CSR ReFactorize (serial and thread-safe per-row kernels).
 */

#include "hyperlu_internal.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define NICS_REAL_CAN_AVX512 1
static int real_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}
#endif
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

static inline int ensure_row_cap_real(
    NicsArena *arena, NicsRowFactor *rf, _uint_t need_l, _uint_t need_u)
{
    if (need_l > rf->l_cap)
    {
        _uint_t ncap = need_l;
        _uint_t *ni = (_uint_t *)nics_arena_alloc(arena, (size_t)ncap * sizeof(_uint_t), 8);
        _double_t *nv = (_double_t *)nics_arena_alloc(arena, (size_t)ncap * sizeof(_double_t), 16);
        if (!ni || !nv) return NICS_ERR_OOM;
        rf->l_idx = ni;
        rf->l_val = nv;
        rf->l_cap = ncap;
    }
    if (need_u > rf->u_cap)
    {
        _uint_t ncap = need_u;
        _uint_t *ni = (_uint_t *)nics_arena_alloc(arena, (size_t)ncap * sizeof(_uint_t), 8);
        _double_t *nv = (_double_t *)nics_arena_alloc(arena, (size_t)ncap * sizeof(_double_t), 16);
        if (!ni || !nv) return NICS_ERR_OOM;
        rf->u_idx = ni;
        rf->u_val = nv;
        rf->u_cap = ncap;
    }
    return NICS_OK;
}

/*
 * Symbolic reach (DFS on upper factor U) + numeric accumulation for row k.
 * mode:
 *   allow_pivoting = 1: full threshold partial pivoting (serial only, updates col_to_step/piv_col)
 *   allow_pivoting = 0: fixed column order (safe for parallel Factorize when col_to_step is pre-filled!)
 */
static int factor_real_row_impl(
    NicsLUContext *ctx,
    NicsThreadWork *ws,
    const _double_t *ax,
    _uint_t k,
    int allow_pivoting,
    double pivot_tol,
    double perturb_eps,
    int do_dyn_scale)
{
    _uint_t n = ctx->n;
    _uint_t *flag = ws->flag;
    _uint_t *stack = ws->stack;
    _uint_t *xi = ws->xi;
    _uint_t *dfs_pos = ws->dfs_pos;
    _double_t *w = ws->w_real;
    _uint_t *col_to_step = ctx->col_to_step;
    _uint_t *piv_col = ctx->piv_col;
    NicsRowFactor *rows = ctx->rows;
    _double_t *diag_inv = ctx->diag_inv;
    _uint_t top = n; /* DFS post-order stack growing downward in xi[top..n-1] */
    _uint_t b_start = ctx->b_ap[k], b_end = ctx->b_ap[k + 1], p;
    _uint_t r_orig = ctx->row_perm[k];
    double rs = ctx->row_scale ? ctx->row_scale[r_orig] : 1.0;
    double row_max_a = 0.0;
    _uint_t u_cnt = 0, l_cnt = 0, q;
    _uint_t *u_list = ws->seen_tag;
    int is_parallel = !allow_pivoting;
    _uint_t mark = ws->tag_gen;
    _uint_t mark_dfs;
    ws->tag_gen += 2;
    if (ws->tag_gen >= (_uint_t)0x70000000U)
    {
        memset(flag, 0, (size_t)n * sizeof(_uint_t));
        mark = 1;
        ws->tag_gen = 3;
    }
    mark_dfs = mark + 1;

    /* Optional dynamic row scaling (computed on original row values before static col_scale) */
    if (do_dyn_scale != 0)
    {
        double acc = 0.0;
        for (p = b_start; p < b_end; ++p)
        {
            double v = fabs(ax[ctx->b_map[p]]);
            if (do_dyn_scale > 0) { if (v > acc) acc = v; }
            else acc += v;
        }
        if (ctx->btf_active && ctx->btf_has_f && ctx->btf_f_ap)
        {
            for (p = ctx->btf_f_ap[k]; p < ctx->btf_f_ap[k + 1]; ++p)
            {
                double v = fabs(ax[ctx->btf_f_map[p]]);
                if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                else acc += v;
            }
        }
        if (acc > 1e-300)
        {
            double dr = 1.0 / acc;
            ctx->dyn_rscale[k] = dr;
            rs *= dr;
        }
        else
        {
            ctx->dyn_rscale[k] = 1.0;
        }
    }
    else if (ctx->dyn_rscale)
    {
        ctx->dyn_rscale[k] = 1.0;
    }

    /* 1a. Pass 1: Scatter ALL entries of row k of B into w[] and mark with `mark` */
    for (p = b_start; p < b_end; ++p)
    {
        _uint_t orig_c = ctx->b_ai[p];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        double val = rs * ax[ctx->b_map[p]] * cs;
        double av = fabs(val);
        if (av > row_max_a) row_max_a = av;
        w[orig_c] = val;
        flag[orig_c] = mark;
    }

    /* 1b. Pass 2: DFS reach over U using `mark_dfs` so every node is visited EXACTLY once */
    for (p = b_start; p < b_end; ++p)
    {
        _uint_t orig_c = ctx->b_ai[p];
        _uint_t step;

        if (flag[orig_c] == mark_dfs) continue;
        flag[orig_c] = mark_dfs;

        step = col_to_step[orig_c];
        if (step < k)
        {
            _int_t head = 0;
            if (is_parallel && ctx->par_need_wait)
            {
                _uint_t dgen = ctx->par_done_gen;
                while (__atomic_load_n(&ctx->par_row_done[step], __ATOMIC_ACQUIRE) != dgen)
                {
                    {
                        int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                        if (err_rc) return err_rc;
                    }
#if defined(__x86_64__) || defined(_M_X64)
                    __asm__ __volatile__("pause");
#endif
                }
            }
            stack[0] = step;
            dfs_pos[0] = 1; /* skip diagonal slot 0 */

            while (head >= 0)
            {
                _uint_t j = stack[head];
                _uint_t ulen = rows[j].u_len;
                _uint_t *ui = rows[j].u_idx;
                _uint_t pp = dfs_pos[head];
                int pushed = 0;

                while (pp < ulen)
                {
                    _uint_t nb_c = ui[pp++];
                    if (flag[nb_c] != mark_dfs)
                    {
                        _uint_t nb_step;
                        if (flag[nb_c] != mark) w[nb_c] = 0.0;
                        flag[nb_c] = mark_dfs;
                        nb_step = col_to_step[nb_c];
                        if (nb_step < k)
                        {
                            if (is_parallel && ctx->par_need_wait)
                            {
                                _uint_t dgen = ctx->par_done_gen;
                                int spins = 0;
                                while (__atomic_load_n(&ctx->par_row_done[nb_step], __ATOMIC_ACQUIRE) != dgen)
                                {
                                    {
                                        int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                                        if (err_rc) return err_rc;
                                    }
                                    if (++spins < 512)
                                    {
#if defined(__x86_64__) || defined(_M_X64)
                                        __asm__ __volatile__("pause");
#endif
                                    }
                                    else { sched_yield(); spins = 0; }
                                }
                            }
                            dfs_pos[head] = pp;
                            head++;
                            stack[head] = nb_step;
                            dfs_pos[head] = 1;
                            pushed = 1;
                            break;
                        }
                        else
                        {
                            u_list[u_cnt++] = nb_c;
                        }
                    }
                }
                if (!pushed)
                {
                    xi[--top] = j;
                    head--;
                }
            }
        }
        else
        {
            u_list[u_cnt++] = orig_c;
        }
    }

    /* 2. Numeric left-looking elimination in exact topological order xi[top..n-1] */
    l_cnt = n - top;
    {
        _uint_t need_l = l_cnt;
        _uint_t need_u = (u_cnt > 0) ? u_cnt : 1;
        int rc = ensure_row_cap_real(&ws->arena, &rows[k], need_l, need_u);
        if (rc != NICS_OK)
        {
            ws->status = rc;
            return rc;
        }
    }

    {
        _uint_t *li = rows[k].l_idx;
        _double_t *lv = rows[k].l_val;
        _uint_t lw = 0;
        double fl = 0.0;

        for (q = top; q < n; ++q)
        {
            _uint_t j = xi[q];
            _uint_t pc = piv_col[j];
            double lkj = w[pc] * diag_inv[j];
            li[lw] = j;
            lv[lw] = lkj;
            lw++;

            if (lkj != 0.0)
            {
                _uint_t ulen = rows[j].u_len;
                const _uint_t * __restrict ui = rows[j].u_idx;
                const _double_t * __restrict uv = rows[j].u_val;
                _uint_t s = 1;
                /* Unrolled scatter-subtract */
                for (; s + 3 < ulen; s += 4)
                {
                    w[ui[s]]     -= lkj * uv[s];
                    w[ui[s + 1]] -= lkj * uv[s + 1];
                    w[ui[s + 2]] -= lkj * uv[s + 2];
                    w[ui[s + 3]] -= lkj * uv[s + 3];
                }
                for (; s < ulen; ++s)
                {
                    w[ui[s]] -= lkj * uv[s];
                }
                fl += 2.0 * (double)(ulen - 1) + 1.0;
            }
        }
        rows[k].l_len = lw;
        ws->flops += fl;
        ws->nnz_l += lw;
    }

    /* 3. Pivot selection among unpivoted columns in u_list[0..u_cnt-1] */
    {
        _uint_t piv_idx_in_u = NICS_EMPTY;
        _uint_t chosen_c = NICS_EMPTY;
        double max_abs = 0.0;
        _uint_t max_pos = NICS_EMPTY;
        _uint_t pref_c = allow_pivoting ? ctx->col_perm_init[k] : ctx->piv_col[k];
        _uint_t pref_pos = NICS_EMPTY;
        double pref_abs = 0.0;
        double piv_val;

        for (q = 0; q < u_cnt; ++q)
        {
            _uint_t c = u_list[q];
            double av = fabs(w[c]);
            if (c == pref_c)
            {
                pref_pos = q;
                pref_abs = av;
            }
            if (av > max_abs)
            {
                max_abs = av;
                max_pos = q;
            }
        }

        if (allow_pivoting)
        {
            if (pref_pos != NICS_EMPTY && pref_abs >= pivot_tol * max_abs && pref_abs > 0.0)
            {
                piv_idx_in_u = pref_pos;
            }
            else if (max_pos != NICS_EMPTY && max_abs > 0.0)
            {
                piv_idx_in_u = max_pos;
                if (u_list[max_pos] != pref_c) ws->offdiag_pivots++;
            }
            else if (pref_pos != NICS_EMPTY)
            {
                piv_idx_in_u = pref_pos;
            }
            else if (u_cnt > 0)
            {
                piv_idx_in_u = 0;
            }
            else
            {
                /* Structurally or numerically zero row */
                if (perturb_eps > 0.0)
                {
                    chosen_c = (col_to_step[pref_c] == NICS_EMPTY) ? pref_c : NICS_EMPTY;
                    if (chosen_c == NICS_EMPTY)
                    {
                        for (q = 0; q < n; ++q)
                        {
                            if (col_to_step[ctx->col_perm_init[q]] == NICS_EMPTY)
                            {
                                chosen_c = ctx->col_perm_init[q];
                                break;
                            }
                        }
                    }
                    piv_val = perturb_eps;
                    ws->perturbed_pivots++;
                    piv_col[k] = chosen_c;
                    col_to_step[chosen_c] = k;
                    rows[k].u_idx[0] = k;
                    rows[k].u_val[0] = piv_val;
                    rows[k].u_len = 1;
                    diag_inv[k] = 1.0 / piv_val;
                    ws->nnz_u += 1;
                    return NICS_OK;
                }
                ws->singular_row = r_orig;
                ws->status = NICS_ERR_NUM_SINGULAR;
                return NICS_ERR_NUM_SINGULAR;
            }
            chosen_c = u_list[piv_idx_in_u];
            piv_val = w[chosen_c];
        }
        else
        {
            /* Parallel static pivoting: must use pre-assigned column pref_c */
            chosen_c = pref_c;
            if (pref_pos == NICS_EMPTY)
            {
                /* Static pivot missing -> ask caller to fall back to serial partial pivoting */
                ws->singular_row = r_orig;
                ws->status = NICS_ERR_NUM_SINGULAR;
                return NICS_ERR_NUM_SINGULAR;
            }
            piv_idx_in_u = pref_pos;
            piv_val = w[chosen_c];
            if (fabs(piv_val) < 1e-13 * (max_abs > row_max_a ? max_abs : row_max_a) && perturb_eps <= 0.0)
            {
                /* Potentially unstable static pivot -> trigger serial partial pivoting fallback */
                ws->singular_row = r_orig;
                ws->status = NICS_ERR_NUM_SINGULAR;
                return NICS_ERR_NUM_SINGULAR;
            }
        }

        if (fabs(piv_val) == 0.0 || (perturb_eps > 0.0 && fabs(piv_val) < perturb_eps))
        {
            if (perturb_eps > 0.0)
            {
                piv_val = (piv_val < 0.0) ? -perturb_eps : perturb_eps;
                ws->perturbed_pivots++;
            }
            else
            {
                ws->singular_row = r_orig;
                ws->status = NICS_ERR_NUM_SINGULAR;
                return NICS_ERR_NUM_SINGULAR;
            }
        }

        /* Commit pivot choice */
        if (allow_pivoting)
        {
            piv_col[k] = chosen_c;
            col_to_step[chosen_c] = k;
        }
        rows[k].u_idx[0] = k;
        rows[k].u_val[0] = piv_val;
        diag_inv[k] = 1.0 / piv_val;

        /* Write off-diagonal entries of U[k] */
        {
            _uint_t *ui = rows[k].u_idx;
            _double_t *uv = rows[k].u_val;
            _uint_t uw = 1;
            for (q = 0; q < u_cnt; ++q)
            {
                if (q == piv_idx_in_u) continue;
                _uint_t c = u_list[q];
                ui[uw] = c;
                uv[uw] = w[c];
                uw++;
            }
            rows[k].u_len = uw;
            ws->nnz_u += uw;
        }
    }

    return NICS_OK;
}

int nics_factorize_real_row(
    NicsLUContext *ctx,
    NicsThreadWork *ws,
    const _double_t *ax,
    _uint_t k)
{
    return factor_real_row_impl(ctx, ws, ax, k, 0,
                                ctx->par_pivot_tol, ctx->par_perturb_eps,
                                ctx->par_do_dyn_scale);
}

int nics_factorize_real_serial(NicsLUContext *ctx, const _double_t *ax)
{
    _uint_t n = ctx->n, k;
    int ret;
    double pivot_tol = ctx->cfg[1];
    double perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    int do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);

    if (pivot_tol < 0.0) pivot_tol = 0.0;
    if (pivot_tol > 1.0) pivot_tol = 1.0;
    ctx->serial_ws.w_dirty = 1;

    ret = nics_ws_ensure(&ctx->serial_ws, n, 0);
    if (ret != NICS_OK) return ret;
    nics_reset_factors(ctx);

    for (k = 0; k < n; ++k)
    {
        ctx->col_to_step[k] = NICS_EMPTY;
        ctx->piv_col[k] = NICS_EMPTY;
        if (ctx->sym_prune) ctx->sym_prune[k] = NICS_EMPTY;
    }

    ctx->serial_ws.flops = 0.0;
    ctx->serial_ws.nnz_l = 0;
    ctx->serial_ws.nnz_u = 0;
    ctx->serial_ws.offdiag_pivots = 0;
    ctx->serial_ws.perturbed_pivots = 0;
    ctx->serial_ws.status = NICS_OK;

    for (k = 0; k < n; ++k)
    {
        ret = factor_real_row_impl(ctx, &ctx->serial_ws, ax, k, 1,
                                   pivot_tol, perturb_eps, do_dyn_scale);
        if (ret != NICS_OK)
        {
            ctx->stat[18] = (double)ctx->serial_ws.singular_row;
            return ret;
        }
    }

    ret = nics_flatten_factors(ctx);
    if (ret != NICS_OK) return ret;

    ret = nics_build_refactor_deps(ctx);
    if (ret != NICS_OK) return ret;

    ctx->total_factor_flops = ctx->serial_ws.flops;
    ctx->solve_flops = 2.0 * (double)(ctx->nnz_l + ctx->nnz_u - n) + (double)n;
    ctx->factor_mem_bytes = ctx->serial_ws.arena.total_bytes;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[11] = (double)ctx->serial_ws.offdiag_pivots;
    ctx->stat[13] = (double)ctx->serial_ws.perturbed_pivots;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 0.0; /* left-looking row-wise Gilbert-Peierls */
    return NICS_OK;
}

/* ============================================================================
 * Zero-DFS Fast ReFactorize (uses flat CSR L and U with step indices!)
 * ============================================================================ */

/* Register-tiled AVX2+FMA supernode trailing panel update:
 *   tmp[0..m-1] -= sum_{b=0..nb-1} lvals[b] * u_panel[rows[b] * stride + 0..m-1]
 * Keeps 32 doubles (8 YMM registers) resident across ALL nb rows of the supernode! */
#ifdef NICS_REAL_CAN_AVX512
__attribute__((target("avx512f,fma")))
static void sn_apply_panel_avx512(
    double * __restrict tmp,
    const double * __restrict u_panel,
    _uint_t stride,
    _uint_t m,
    const _uint_t * __restrict rows_b,
    const double * __restrict lvals_b,
    _uint_t nb)
{
    _uint_t q = 0, b;
    /* 64-double tile (8 ZMM accumulators) across 4 rows per inner step */
    for (; q + 63 < m; q += 64)
    {
        __m512d t0 = _mm512_loadu_pd(tmp + q);
        __m512d t1 = _mm512_loadu_pd(tmp + q + 8);
        __m512d t2 = _mm512_loadu_pd(tmp + q + 16);
        __m512d t3 = _mm512_loadu_pd(tmp + q + 24);
        __m512d t4 = _mm512_loadu_pd(tmp + q + 32);
        __m512d t5 = _mm512_loadu_pd(tmp + q + 40);
        __m512d t6 = _mm512_loadu_pd(tmp + q + 48);
        __m512d t7 = _mm512_loadu_pd(tmp + q + 56);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m512d l0 = _mm512_set1_pd(lvals_b[b]);
            __m512d l1 = _mm512_set1_pd(lvals_b[b + 1]);
            __m512d l2 = _mm512_set1_pd(lvals_b[b + 2]);
            __m512d l3 = _mm512_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0),      t0);
            t1 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 16), t2);
            t3 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 24), t3);
            t4 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 32), t4);
            t5 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 40), t5);
            t6 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 48), t6);
            t7 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 56), t7);

            t0 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1),      t0);
            t1 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 16), t2);
            t3 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 24), t3);
            t4 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 32), t4);
            t5 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 40), t5);
            t6 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 48), t6);
            t7 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 56), t7);

            t0 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2),      t0);
            t1 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 16), t2);
            t3 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 24), t3);
            t4 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 32), t4);
            t5 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 40), t5);
            t6 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 48), t6);
            t7 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 56), t7);

            t0 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3),      t0);
            t1 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 16), t2);
            t3 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 24), t3);
            t4 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 32), t4);
            t5 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 40), t5);
            t6 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 48), t6);
            t7 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 56), t7);
        }
        for (; b < nb; ++b)
        {
            __m512d lb = _mm512_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub),      t0);
            t1 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 8),  t1);
            t2 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 16), t2);
            t3 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 24), t3);
            t4 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 32), t4);
            t5 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 40), t5);
            t6 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 48), t6);
            t7 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 56), t7);
        }
        _mm512_storeu_pd(tmp + q,      t0);
        _mm512_storeu_pd(tmp + q + 8,  t1);
        _mm512_storeu_pd(tmp + q + 16, t2);
        _mm512_storeu_pd(tmp + q + 24, t3);
        _mm512_storeu_pd(tmp + q + 32, t4);
        _mm512_storeu_pd(tmp + q + 40, t5);
        _mm512_storeu_pd(tmp + q + 48, t6);
        _mm512_storeu_pd(tmp + q + 56, t7);
    }
    for (; q + 31 < m; q += 32)
    {
        __m512d t0 = _mm512_loadu_pd(tmp + q);
        __m512d t1 = _mm512_loadu_pd(tmp + q + 8);
        __m512d t2 = _mm512_loadu_pd(tmp + q + 16);
        __m512d t3 = _mm512_loadu_pd(tmp + q + 24);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m512d l0 = _mm512_set1_pd(lvals_b[b]);
            __m512d l1 = _mm512_set1_pd(lvals_b[b + 1]);
            __m512d l2 = _mm512_set1_pd(lvals_b[b + 2]);
            __m512d l3 = _mm512_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0),      t0);
            t1 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 16), t2);
            t3 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 24), t3);
            t0 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1),      t0);
            t1 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 16), t2);
            t3 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 24), t3);
            t0 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2),      t0);
            t1 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 16), t2);
            t3 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 24), t3);
            t0 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3),      t0);
            t1 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 16), t2);
            t3 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 24), t3);
        }
        for (; b < nb; ++b)
        {
            __m512d lb = _mm512_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub),      t0);
            t1 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 8),  t1);
            t2 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 16), t2);
            t3 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 24), t3);
        }
        _mm512_storeu_pd(tmp + q,      t0);
        _mm512_storeu_pd(tmp + q + 8,  t1);
        _mm512_storeu_pd(tmp + q + 16, t2);
        _mm512_storeu_pd(tmp + q + 24, t3);
    }
    for (; q + 7 < m; q += 8)
    {
        __m512d t0 = _mm512_loadu_pd(tmp + q);
        for (b = 0; b < nb; ++b)
        {
            __m512d lb = _mm512_set1_pd(lvals_b[b]);
            t0 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(u_panel + (size_t)rows_b[b] * stride + q), t0);
        }
        _mm512_storeu_pd(tmp + q, t0);
    }
    if (q < m)
    {
        __mmask8 mk = (__mmask8)((1U << (m - q)) - 1U);
        __m512d t0 = _mm512_maskz_loadu_pd(mk, tmp + q);
        for (b = 0; b < nb; ++b)
        {
            __m512d lb = _mm512_set1_pd(lvals_b[b]);
            t0 = _mm512_fnmadd_pd(lb, _mm512_maskz_loadu_pd(mk, u_panel + (size_t)rows_b[b] * stride + q), t0);
        }
        _mm512_mask_storeu_pd(tmp + q, mk, t0);
    }
}

__attribute__((target("avx512f,fma")))
static void sn_apply_w_avx512(
    double * __restrict w,
    const _uint_t * __restrict cols,
    const double * __restrict u_panel,
    _uint_t stride,
    _uint_t m,
    const _uint_t * __restrict rows_b,
    const double * __restrict lvals_b,
    _uint_t nb)
{
    _uint_t q = 0, b;
    for (; q + 31 < m; q += 32)
    {
        __m256i idx0 = _mm256_loadu_si256((const __m256i *)(cols + q));
        __m256i idx1 = _mm256_loadu_si256((const __m256i *)(cols + q + 8));
        __m256i idx2 = _mm256_loadu_si256((const __m256i *)(cols + q + 16));
        __m256i idx3 = _mm256_loadu_si256((const __m256i *)(cols + q + 24));
        __m512d t0 = _mm512_i32gather_pd(idx0, w, 8);
        __m512d t1 = _mm512_i32gather_pd(idx1, w, 8);
        __m512d t2 = _mm512_i32gather_pd(idx2, w, 8);
        __m512d t3 = _mm512_i32gather_pd(idx3, w, 8);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m512d l0 = _mm512_set1_pd(lvals_b[b]);
            __m512d l1 = _mm512_set1_pd(lvals_b[b + 1]);
            __m512d l2 = _mm512_set1_pd(lvals_b[b + 2]);
            __m512d l3 = _mm512_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0),      t0);
            t1 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 16), t2);
            t3 = _mm512_fnmadd_pd(l0, _mm512_loadu_pd(u0 + 24), t3);
            t0 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1),      t0);
            t1 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 16), t2);
            t3 = _mm512_fnmadd_pd(l1, _mm512_loadu_pd(u1 + 24), t3);
            t0 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2),      t0);
            t1 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 16), t2);
            t3 = _mm512_fnmadd_pd(l2, _mm512_loadu_pd(u2 + 24), t3);
            t0 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3),      t0);
            t1 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 8),  t1);
            t2 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 16), t2);
            t3 = _mm512_fnmadd_pd(l3, _mm512_loadu_pd(u3 + 24), t3);
        }
        for (; b < nb; ++b)
        {
            __m512d lb = _mm512_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub),      t0);
            t1 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 8),  t1);
            t2 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 16), t2);
            t3 = _mm512_fnmadd_pd(lb, _mm512_loadu_pd(ub + 24), t3);
        }
        _mm512_i32scatter_pd(w, idx0, t0, 8);
        _mm512_i32scatter_pd(w, idx1, t1, 8);
        _mm512_i32scatter_pd(w, idx2, t2, 8);
        _mm512_i32scatter_pd(w, idx3, t3, 8);
    }
    for (; q + 7 < m; q += 8)
    {
        __m256i idx0 = _mm256_loadu_si256((const __m256i *)(cols + q));
        __m512d t0 = _mm512_i32gather_pd(idx0, w, 8);
        for (b = 0; b < nb; ++b)
            t0 = _mm512_fnmadd_pd(_mm512_set1_pd(lvals_b[b]),
                                  _mm512_loadu_pd(u_panel + (size_t)rows_b[b] * stride + q), t0);
        _mm512_i32scatter_pd(w, idx0, t0, 8);
    }
    for (; q < m; ++q)
    {
        double v = w[cols[q]];
        for (b = 0; b < nb; ++b)
            v -= lvals_b[b] * u_panel[(size_t)rows_b[b] * stride + q];
        w[cols[q]] = v;
    }
}
#endif

static inline void sn_apply_panel(
    double * __restrict tmp,
    const double * __restrict u_panel,
    _uint_t stride,
    _uint_t m,
    const _uint_t * __restrict rows_b,
    const double * __restrict lvals_b,
    _uint_t nb)
{
    _uint_t q = 0, b;
#ifdef NICS_REAL_CAN_AVX512
    if (m >= 16U && real_use_avx512f())
    {
        sn_apply_panel_avx512(tmp, u_panel, stride, m, rows_b, lvals_b, nb);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    /* 32-double tile (8 YMM accumulators) across 4 rows per inner step */
    for (; q + 31 < m; q += 32)
    {
        __m256d t0 = _mm256_load_pd(tmp + q);
        __m256d t1 = _mm256_load_pd(tmp + q + 4);
        __m256d t2 = _mm256_load_pd(tmp + q + 8);
        __m256d t3 = _mm256_load_pd(tmp + q + 12);
        __m256d t4 = _mm256_load_pd(tmp + q + 16);
        __m256d t5 = _mm256_load_pd(tmp + q + 20);
        __m256d t6 = _mm256_load_pd(tmp + q + 24);
        __m256d t7 = _mm256_load_pd(tmp + q + 28);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m256d l0 = _mm256_set1_pd(lvals_b[b]);
            __m256d l1 = _mm256_set1_pd(lvals_b[b + 1]);
            __m256d l2 = _mm256_set1_pd(lvals_b[b + 2]);
            __m256d l3 = _mm256_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0),      t0);
            t1 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 12), t3);
            t4 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 16), t4);
            t5 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 20), t5);
            t6 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 24), t6);
            t7 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 28), t7);

            t0 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1),      t0);
            t1 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 12), t3);
            t4 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 16), t4);
            t5 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 20), t5);
            t6 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 24), t6);
            t7 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 28), t7);

            t0 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2),      t0);
            t1 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 12), t3);
            t4 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 16), t4);
            t5 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 20), t5);
            t6 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 24), t6);
            t7 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 28), t7);

            t0 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3),      t0);
            t1 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 12), t3);
            t4 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 16), t4);
            t5 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 20), t5);
            t6 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 24), t6);
            t7 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 28), t7);
        }
        for (; b < nb; ++b)
        {
            __m256d lb = _mm256_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub),      t0);
            t1 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 4),  t1);
            t2 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 8),  t2);
            t3 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 12), t3);
            t4 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 16), t4);
            t5 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 20), t5);
            t6 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 24), t6);
            t7 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 28), t7);
        }
        _mm256_store_pd(tmp + q,      t0);
        _mm256_store_pd(tmp + q + 4,  t1);
        _mm256_store_pd(tmp + q + 8,  t2);
        _mm256_store_pd(tmp + q + 12, t3);
        _mm256_store_pd(tmp + q + 16, t4);
        _mm256_store_pd(tmp + q + 20, t5);
        _mm256_store_pd(tmp + q + 24, t6);
        _mm256_store_pd(tmp + q + 28, t7);
    }
    /* 16-double tile */
    for (; q + 15 < m; q += 16)
    {
        __m256d t0 = _mm256_load_pd(tmp + q);
        __m256d t1 = _mm256_load_pd(tmp + q + 4);
        __m256d t2 = _mm256_load_pd(tmp + q + 8);
        __m256d t3 = _mm256_load_pd(tmp + q + 12);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m256d l0 = _mm256_set1_pd(lvals_b[b]);
            __m256d l1 = _mm256_set1_pd(lvals_b[b + 1]);
            __m256d l2 = _mm256_set1_pd(lvals_b[b + 2]);
            __m256d l3 = _mm256_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0),      t0);
            t1 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 12), t3);
            t0 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1),      t0);
            t1 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 12), t3);
            t0 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2),      t0);
            t1 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 12), t3);
            t0 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3),      t0);
            t1 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 12), t3);
        }
        for (; b < nb; ++b)
        {
            __m256d lb = _mm256_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub),      t0);
            t1 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 4),  t1);
            t2 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 8),  t2);
            t3 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 12), t3);
        }
        _mm256_store_pd(tmp + q,      t0);
        _mm256_store_pd(tmp + q + 4,  t1);
        _mm256_store_pd(tmp + q + 8,  t2);
        _mm256_store_pd(tmp + q + 12, t3);
    }
    for (; q + 3 < stride; q += 4)
    {
        __m256d t0 = _mm256_load_pd(tmp + q);
        for (b = 0; b < nb; ++b)
        {
            __m256d lb = _mm256_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub), t0);
        }
        _mm256_store_pd(tmp + q, t0);
    }
#elif defined(__SSE2__)
    /* Register-tiled 16-double (8 XMM) SSE2 kernel across 4 rows per inner step (no FMA/AVX2 required!) */
    for (; q + 15 < m; q += 16)
    {
        __m128d t0 = _mm_load_pd(tmp + q);
        __m128d t1 = _mm_load_pd(tmp + q + 2);
        __m128d t2 = _mm_load_pd(tmp + q + 4);
        __m128d t3 = _mm_load_pd(tmp + q + 6);
        __m128d t4 = _mm_load_pd(tmp + q + 8);
        __m128d t5 = _mm_load_pd(tmp + q + 10);
        __m128d t6 = _mm_load_pd(tmp + q + 12);
        __m128d t7 = _mm_load_pd(tmp + q + 14);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m128d l0 = _mm_set1_pd(lvals_b[b]);
            __m128d l1 = _mm_set1_pd(lvals_b[b + 1]);
            __m128d l2 = _mm_set1_pd(lvals_b[b + 2]);
            __m128d l3 = _mm_set1_pd(lvals_b[b + 3]);
            const double *u0 = u_panel + (size_t)rows_b[b]     * stride + q;
            const double *u1 = u_panel + (size_t)rows_b[b + 1] * stride + q;
            const double *u2 = u_panel + (size_t)rows_b[b + 2] * stride + q;
            const double *u3 = u_panel + (size_t)rows_b[b + 3] * stride + q;
            t0 = _mm_sub_pd(t0, _mm_mul_pd(l0, _mm_load_pd(u0)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(l0, _mm_load_pd(u0 + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(l0, _mm_load_pd(u0 + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(l0, _mm_load_pd(u0 + 6)));
            t4 = _mm_sub_pd(t4, _mm_mul_pd(l0, _mm_load_pd(u0 + 8)));
            t5 = _mm_sub_pd(t5, _mm_mul_pd(l0, _mm_load_pd(u0 + 10)));
            t6 = _mm_sub_pd(t6, _mm_mul_pd(l0, _mm_load_pd(u0 + 12)));
            t7 = _mm_sub_pd(t7, _mm_mul_pd(l0, _mm_load_pd(u0 + 14)));
            t0 = _mm_sub_pd(t0, _mm_mul_pd(l1, _mm_load_pd(u1)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(l1, _mm_load_pd(u1 + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(l1, _mm_load_pd(u1 + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(l1, _mm_load_pd(u1 + 6)));
            t4 = _mm_sub_pd(t4, _mm_mul_pd(l1, _mm_load_pd(u1 + 8)));
            t5 = _mm_sub_pd(t5, _mm_mul_pd(l1, _mm_load_pd(u1 + 10)));
            t6 = _mm_sub_pd(t6, _mm_mul_pd(l1, _mm_load_pd(u1 + 12)));
            t7 = _mm_sub_pd(t7, _mm_mul_pd(l1, _mm_load_pd(u1 + 14)));
            t0 = _mm_sub_pd(t0, _mm_mul_pd(l2, _mm_load_pd(u2)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(l2, _mm_load_pd(u2 + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(l2, _mm_load_pd(u2 + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(l2, _mm_load_pd(u2 + 6)));
            t4 = _mm_sub_pd(t4, _mm_mul_pd(l2, _mm_load_pd(u2 + 8)));
            t5 = _mm_sub_pd(t5, _mm_mul_pd(l2, _mm_load_pd(u2 + 10)));
            t6 = _mm_sub_pd(t6, _mm_mul_pd(l2, _mm_load_pd(u2 + 12)));
            t7 = _mm_sub_pd(t7, _mm_mul_pd(l2, _mm_load_pd(u2 + 14)));
            t0 = _mm_sub_pd(t0, _mm_mul_pd(l3, _mm_load_pd(u3)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(l3, _mm_load_pd(u3 + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(l3, _mm_load_pd(u3 + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(l3, _mm_load_pd(u3 + 6)));
            t4 = _mm_sub_pd(t4, _mm_mul_pd(l3, _mm_load_pd(u3 + 8)));
            t5 = _mm_sub_pd(t5, _mm_mul_pd(l3, _mm_load_pd(u3 + 10)));
            t6 = _mm_sub_pd(t6, _mm_mul_pd(l3, _mm_load_pd(u3 + 12)));
            t7 = _mm_sub_pd(t7, _mm_mul_pd(l3, _mm_load_pd(u3 + 14)));
        }
        for (; b < nb; ++b)
        {
            __m128d lb = _mm_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm_sub_pd(t0, _mm_mul_pd(lb, _mm_load_pd(ub)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(lb, _mm_load_pd(ub + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(lb, _mm_load_pd(ub + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(lb, _mm_load_pd(ub + 6)));
            t4 = _mm_sub_pd(t4, _mm_mul_pd(lb, _mm_load_pd(ub + 8)));
            t5 = _mm_sub_pd(t5, _mm_mul_pd(lb, _mm_load_pd(ub + 10)));
            t6 = _mm_sub_pd(t6, _mm_mul_pd(lb, _mm_load_pd(ub + 12)));
            t7 = _mm_sub_pd(t7, _mm_mul_pd(lb, _mm_load_pd(ub + 14)));
        }
        _mm_store_pd(tmp + q,      t0);
        _mm_store_pd(tmp + q + 2,  t1);
        _mm_store_pd(tmp + q + 4,  t2);
        _mm_store_pd(tmp + q + 6,  t3);
        _mm_store_pd(tmp + q + 8,  t4);
        _mm_store_pd(tmp + q + 10, t5);
        _mm_store_pd(tmp + q + 12, t6);
        _mm_store_pd(tmp + q + 14, t7);
    }
    for (; q + 7 < m; q += 8)
    {
        __m128d t0 = _mm_load_pd(tmp + q);
        __m128d t1 = _mm_load_pd(tmp + q + 2);
        __m128d t2 = _mm_load_pd(tmp + q + 4);
        __m128d t3 = _mm_load_pd(tmp + q + 6);
        for (b = 0; b < nb; ++b)
        {
            __m128d lb = _mm_set1_pd(lvals_b[b]);
            const double *ub = u_panel + (size_t)rows_b[b] * stride + q;
            t0 = _mm_sub_pd(t0, _mm_mul_pd(lb, _mm_load_pd(ub)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(lb, _mm_load_pd(ub + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(lb, _mm_load_pd(ub + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(lb, _mm_load_pd(ub + 6)));
        }
        _mm_store_pd(tmp + q,     t0);
        _mm_store_pd(tmp + q + 2, t1);
        _mm_store_pd(tmp + q + 4, t2);
        _mm_store_pd(tmp + q + 6, t3);
    }
    for (; q + 1 < stride; q += 2)
    {
        __m128d t0 = _mm_load_pd(tmp + q);
        for (b = 0; b < nb; ++b)
        {
            __m128d lb = _mm_set1_pd(lvals_b[b]);
            t0 = _mm_sub_pd(t0, _mm_mul_pd(lb, _mm_load_pd(u_panel + (size_t)rows_b[b] * stride + q)));
        }
        _mm_store_pd(tmp + q, t0);
    }
#else
    for (; q < m; ++q)
    {
        double t = tmp[q];
        for (b = 0; b < nb; ++b)
            t -= lvals_b[b] * u_panel[(size_t)rows_b[b] * stride + q];
        tmp[q] = t;
    }
#endif
}

/* Register-tiled supernode upper-triangle update directly on w[s0+q_start..s0+bs-1]:
 *   w[s0 + q] -= sum_{b=0..nb-1} lvals_b[b] * tri[rows_b[b] * tri_stride + q]
 * Only columns >= q_start (strictly past the last processed L[k, j] in this supernode)
 * are modified, so w[] never leaks dirty entries even if an intermediate row had lkj == 0.0. */
static inline void sn_apply_tri_w(
    double * __restrict ws0,
    const double * __restrict tri,
    _uint_t tri_stride,
    _uint_t bs,
    _uint_t q_start,
    const _uint_t * __restrict rows_b,
    const double * __restrict lvals_b,
    _uint_t nb)
{
    _uint_t q = q_start;
    _uint_t b;
    if (q >= bs) return;
    if (nb == 1)
    {
        const double * __restrict tr0 = tri + (size_t)rows_b[0] * tri_stride;
        double l0 = lvals_b[0];
#if defined(__AVX2__) && defined(__FMA__)
        {
            _uint_t qe = (q + 3U) & ~3U;
            __m256d lv = _mm256_set1_pd(l0);
            if (qe > bs) qe = bs;
            for (; q < qe; ++q) ws0[q] -= l0 * tr0[q];
            for (; q + 3 < bs; q += 4)
            {
                __m256d wv = _mm256_loadu_pd(ws0 + q);
                wv = _mm256_fnmadd_pd(lv, _mm256_load_pd(tr0 + q), wv);
                _mm256_storeu_pd(ws0 + q, wv);
            }
        }
#endif
        for (; q < bs; ++q) ws0[q] -= l0 * tr0[q];
        return;
    }
#if defined(__AVX2__) && defined(__FMA__)
    {
        _uint_t q_aln = (q + 3U) & ~3U;
        if (q_aln > bs) q_aln = bs;
        for (; q < q_aln; ++q)
        {
            double t = ws0[q];
            for (b = 0; b < nb; ++b)
                t -= lvals_b[b] * tri[(size_t)rows_b[b] * tri_stride + q];
            ws0[q] = t;
        }
    }
    for (; q + 31 < bs; q += 32)
    {
        __m256d t0 = _mm256_loadu_pd(ws0 + q);
        __m256d t1 = _mm256_loadu_pd(ws0 + q + 4);
        __m256d t2 = _mm256_loadu_pd(ws0 + q + 8);
        __m256d t3 = _mm256_loadu_pd(ws0 + q + 12);
        __m256d t4 = _mm256_loadu_pd(ws0 + q + 16);
        __m256d t5 = _mm256_loadu_pd(ws0 + q + 20);
        __m256d t6 = _mm256_loadu_pd(ws0 + q + 24);
        __m256d t7 = _mm256_loadu_pd(ws0 + q + 28);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m256d l0 = _mm256_set1_pd(lvals_b[b]);
            __m256d l1 = _mm256_set1_pd(lvals_b[b + 1]);
            __m256d l2 = _mm256_set1_pd(lvals_b[b + 2]);
            __m256d l3 = _mm256_set1_pd(lvals_b[b + 3]);
            const double *u0 = tri + (size_t)rows_b[b]     * tri_stride + q;
            const double *u1 = tri + (size_t)rows_b[b + 1] * tri_stride + q;
            const double *u2 = tri + (size_t)rows_b[b + 2] * tri_stride + q;
            const double *u3 = tri + (size_t)rows_b[b + 3] * tri_stride + q;
            t0 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0),      t0);
            t1 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 12), t3);
            t4 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 16), t4);
            t5 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 20), t5);
            t6 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 24), t6);
            t7 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 28), t7);

            t0 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1),      t0);
            t1 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 12), t3);
            t4 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 16), t4);
            t5 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 20), t5);
            t6 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 24), t6);
            t7 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 28), t7);

            t0 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2),      t0);
            t1 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 12), t3);
            t4 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 16), t4);
            t5 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 20), t5);
            t6 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 24), t6);
            t7 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 28), t7);

            t0 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3),      t0);
            t1 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 12), t3);
            t4 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 16), t4);
            t5 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 20), t5);
            t6 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 24), t6);
            t7 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 28), t7);
        }
        for (; b < nb; ++b)
        {
            __m256d lb = _mm256_set1_pd(lvals_b[b]);
            const double *ub = tri + (size_t)rows_b[b] * tri_stride + q;
            t0 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub),      t0);
            t1 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 4),  t1);
            t2 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 8),  t2);
            t3 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 12), t3);
            t4 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 16), t4);
            t5 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 20), t5);
            t6 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 24), t6);
            t7 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 28), t7);
        }
        _mm256_storeu_pd(ws0 + q,      t0);
        _mm256_storeu_pd(ws0 + q + 4,  t1);
        _mm256_storeu_pd(ws0 + q + 8,  t2);
        _mm256_storeu_pd(ws0 + q + 12, t3);
        _mm256_storeu_pd(ws0 + q + 16, t4);
        _mm256_storeu_pd(ws0 + q + 20, t5);
        _mm256_storeu_pd(ws0 + q + 24, t6);
        _mm256_storeu_pd(ws0 + q + 28, t7);
    }
    for (; q + 15 < bs; q += 16)
    {
        __m256d t0 = _mm256_loadu_pd(ws0 + q);
        __m256d t1 = _mm256_loadu_pd(ws0 + q + 4);
        __m256d t2 = _mm256_loadu_pd(ws0 + q + 8);
        __m256d t3 = _mm256_loadu_pd(ws0 + q + 12);
        b = 0;
        for (; b + 3 < nb; b += 4)
        {
            __m256d l0 = _mm256_set1_pd(lvals_b[b]);
            __m256d l1 = _mm256_set1_pd(lvals_b[b + 1]);
            __m256d l2 = _mm256_set1_pd(lvals_b[b + 2]);
            __m256d l3 = _mm256_set1_pd(lvals_b[b + 3]);
            const double *u0 = tri + (size_t)rows_b[b]     * tri_stride + q;
            const double *u1 = tri + (size_t)rows_b[b + 1] * tri_stride + q;
            const double *u2 = tri + (size_t)rows_b[b + 2] * tri_stride + q;
            const double *u3 = tri + (size_t)rows_b[b + 3] * tri_stride + q;
            t0 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0),      t0);
            t1 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l0, _mm256_load_pd(u0 + 12), t3);
            t0 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1),      t0);
            t1 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l1, _mm256_load_pd(u1 + 12), t3);
            t0 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2),      t0);
            t1 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l2, _mm256_load_pd(u2 + 12), t3);
            t0 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3),      t0);
            t1 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 4),  t1);
            t2 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 8),  t2);
            t3 = _mm256_fnmadd_pd(l3, _mm256_load_pd(u3 + 12), t3);
        }
        for (; b < nb; ++b)
        {
            __m256d lb = _mm256_set1_pd(lvals_b[b]);
            const double *ub = tri + (size_t)rows_b[b] * tri_stride + q;
            t0 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub),      t0);
            t1 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 4),  t1);
            t2 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 8),  t2);
            t3 = _mm256_fnmadd_pd(lb, _mm256_load_pd(ub + 12), t3);
        }
        _mm256_storeu_pd(ws0 + q,      t0);
        _mm256_storeu_pd(ws0 + q + 4,  t1);
        _mm256_storeu_pd(ws0 + q + 8,  t2);
        _mm256_storeu_pd(ws0 + q + 12, t3);
    }
    for (; q + 3 < bs; q += 4)
    {
        __m256d t0 = _mm256_loadu_pd(ws0 + q);
        for (b = 0; b < nb; ++b)
            t0 = _mm256_fnmadd_pd(_mm256_set1_pd(lvals_b[b]),
                                  _mm256_load_pd(tri + (size_t)rows_b[b] * tri_stride + q), t0);
        _mm256_storeu_pd(ws0 + q, t0);
    }
#elif defined(__SSE2__)
    for (; q + 7 < bs; q += 8)
    {
        __m128d t0 = _mm_loadu_pd(ws0 + q);
        __m128d t1 = _mm_loadu_pd(ws0 + q + 2);
        __m128d t2 = _mm_loadu_pd(ws0 + q + 4);
        __m128d t3 = _mm_loadu_pd(ws0 + q + 6);
        for (b = 0; b < nb; ++b)
        {
            __m128d lb = _mm_set1_pd(lvals_b[b]);
            const double *ub = tri + (size_t)rows_b[b] * tri_stride + q;
            t0 = _mm_sub_pd(t0, _mm_mul_pd(lb, _mm_load_pd(ub)));
            t1 = _mm_sub_pd(t1, _mm_mul_pd(lb, _mm_load_pd(ub + 2)));
            t2 = _mm_sub_pd(t2, _mm_mul_pd(lb, _mm_load_pd(ub + 4)));
            t3 = _mm_sub_pd(t3, _mm_mul_pd(lb, _mm_load_pd(ub + 6)));
        }
        _mm_storeu_pd(ws0 + q,     t0);
        _mm_storeu_pd(ws0 + q + 2, t1);
        _mm_storeu_pd(ws0 + q + 4, t2);
        _mm_storeu_pd(ws0 + q + 6, t3);
    }
    for (; q + 1 < bs; q += 2)
    {
        __m128d t0 = _mm_loadu_pd(ws0 + q);
        for (b = 0; b < nb; ++b)
            t0 = _mm_sub_pd(t0, _mm_mul_pd(_mm_set1_pd(lvals_b[b]),
                                           _mm_load_pd(tri + (size_t)rows_b[b] * tri_stride + q)));
        _mm_storeu_pd(ws0 + q, t0);
    }
#endif
    for (; q < bs; ++q)
    {
        double t = ws0[q];
        for (b = 0; b < nb; ++b)
            t -= lvals_b[b] * tri[(size_t)rows_b[b] * tri_stride + q];
        ws0[q] = t;
    }
}

static inline void wait_row_ready(NicsLUContext *ctx, _uint_t j)
{
    _uint_t dgen = ctx->par_done_gen;
    int spins = 0;
    while (__atomic_load_n(&ctx->par_row_done[j], __ATOMIC_ACQUIRE) != dgen)
    {
        if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED))
            return;
        if (++spins < 512)
        {
#if defined(__x86_64__) || defined(_M_X64)
            __asm__ __volatile__("pause");
#endif
        }
        else { sched_yield(); spins = 0; }
    }
}

int nics_refactorize_real_row(
    NicsLUContext *ctx,
    NicsThreadWork *ws,
    const _double_t *ax,
    _uint_t k)
{
    _double_t * __restrict w = ws->w_real;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    _double_t * __restrict u_ax = ctx->lu_u_ax;
    _double_t * __restrict diag_inv = ctx->diag_inv;
    const _uint_t * __restrict col_to_step = ctx->col_to_step;
    const _uint_t * __restrict b_ap = ctx->b_ap;
    const _uint_t * __restrict b_ai = ctx->b_ai;
    const _uint_t * __restrict b_step = ctx->b_step;
    const size_t  * __restrict b_map = ctx->b_map;
    const _int_t  * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sns;
    _uint_t ls = l_ap[k], le = l_ap[k + 1];
    _uint_t us = u_ap[k], ue = u_ap[k + 1];
    _uint_t p, q;
    _uint_t r_orig = ctx->row_perm[k];
    double rs = ctx->row_scale ? ctx->row_scale[r_orig] : 1.0;
    double perturb_eps = ctx->par_perturb_eps;
    int do_dyn_scale = ctx->par_do_dyn_scale;
    int is_parallel = ctx->par_need_wait;
    double fl = 0.0;
    double piv_val;
    _int_t my_sid = row_to_sn ? row_to_sn[k] : -1;

    /* Ultra-fast singleton row path (common in MNA voltage sources & BTF blocks) */
    if (ls == le && ue == us + 1 && do_dyn_scale == 0 && b_ap[k + 1] == b_ap[k] + 1)
    {
        _uint_t bp = b_ap[k];
        _uint_t orig_c = b_ai[bp];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        piv_val = rs * ax[b_map[bp]] * cs;
        if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;
        if (fabs(piv_val) == 0.0 || (perturb_eps > 0.0 && fabs(piv_val) < perturb_eps))
        {
            if (perturb_eps > 0.0) { piv_val = (piv_val < 0.0) ? -perturb_eps : perturb_eps; ws->perturbed_pivots++; }
            else { ws->singular_row = r_orig; ws->status = NICS_ERR_NUM_SINGULAR; return NICS_ERR_NUM_SINGULAR; }
        }
        if (nics_is_bad_double(piv_val))
        {
            ws->singular_row = r_orig; ws->status = NICS_ERR_ABNORMAL_VAL; return NICS_ERR_ABNORMAL_VAL;
        }
        u_ax[us] = piv_val;
        diag_inv[k] = 1.0 / piv_val;
        return NICS_OK;
    }

    /* Optional dynamic row scaling */
    if (do_dyn_scale != 0)
    {
        double acc = 0.0;
        for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
        {
            double v = fabs(ax[b_map[p]]);
            if (do_dyn_scale > 0) { if (v > acc) acc = v; }
            else acc += v;
        }
        if (ctx->btf_active && ctx->btf_has_f && ctx->btf_f_ap)
        {
            for (p = ctx->btf_f_ap[k]; p < ctx->btf_f_ap[k + 1]; ++p)
            {
                double v = fabs(ax[ctx->btf_f_map[p]]);
                if (do_dyn_scale > 0) { if (v > acc) acc = v; }
                else acc += v;
            }
        }
        if (acc > 1e-300)
        {
            double dr = 1.0 / acc;
            ctx->dyn_rscale[k] = dr;
            rs *= dr;
        }
        else ctx->dyn_rscale[k] = 1.0;
    }
    else if (ctx->dyn_rscale)
    {
        ctx->dyn_rscale[k] = 1.0;
    }

    /* Scatter B[k, *] directly by pivot step (w[] is guaranteed 0.0 on entry via zero-on-consume!) */
    if (!ctx->has_static_scale && do_dyn_scale == 0)
    {
        if (b_step)
        {
            for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
                w[b_step[p]] = ax[b_map[p]];
        }
        else
        {
            for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
                w[col_to_step[b_ai[p]]] = ax[b_map[p]];
        }
    }
    else
    {
        for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
        {
            _uint_t orig_c = b_ai[p];
            _uint_t sc = b_step ? b_step[p] : col_to_step[orig_c];
            double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
            w[sc] = rs * ax[b_map[p]] * cs;
        }
    }

    /* Accumulate contributions from L[k, *] (sorted ascending -> adaptive scalar/supernodal!) */
    p = ls;
    while (p < le)
    {
        _uint_t j = l_ai[p];
        _int_t sid = row_to_sn ? row_to_sn[j] : -1;

        if (sid >= 0 && sns != NULL)
        {
            /* Batched supernode panel update with register-blocked triangular sweep! */
            const NicsSupernode *sn = &sns[sid];
            _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t tri_stride = sn->tri_stride, stride = sn->stride;
            const double * __restrict tri = sn->tri;
            double * __restrict ws0 = w + s0;
            _uint_t * __restrict rows_b = ws->sn_rows_buf;
            double  * __restrict lvals_b = ws->sn_lval_buf;
            _uint_t nb = 0, tri_base = 0, b;

            if (bs >= 32U)
            {
                _uint_t last_rj = 0;
                while (p < le && row_to_sn[l_ai[p]] == sid)
                {
                    _uint_t jj = l_ai[p];
                    _uint_t rj = jj - s0;
                    double wjj, lkj;
                    if (is_parallel)
                    {
                        wait_row_ready(ctx, jj);
                        {
                            int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                            if (err_rc)
                            {
                                for (_uint_t z = ls; z < le; ++z) w[l_ai[z]] = 0.0;
                                for (_uint_t z = us; z < ue; ++z) w[u_ai[z]] = 0.0;
                                return err_rc;
                            }
                        }
                    }
                    last_rj = rj;
                    wjj = ws0[rj];
                    ws0[rj] = 0.0;
                    for (b = tri_base; b < nb; ++b)
                        wjj -= lvals_b[b] * tri[(size_t)rows_b[b] * tri_stride + rj];
                    lkj = wjj * diag_inv[jj];
                    l_ax[p] = lkj;
                    if (lkj != 0.0)
                    {
                        fl += 2.0 * (double)(bs - rj - 1) + 1.0;
                        rows_b[nb] = rj;
                        lvals_b[nb] = lkj;
                        nb++;
                        if (nb - tri_base == 16U)
                        {
                            sn_apply_tri_w(ws0, tri, tri_stride, bs, rj + 1U, rows_b + tri_base, lvals_b + tri_base, 16U);
                            tri_base = nb;
                        }
                    }
                    p++;
                }

                if (nb > tri_base)
                {
                    sn_apply_tri_w(ws0, tri, tri_stride, bs, last_rj + 1U, rows_b + tri_base, lvals_b + tri_base, nb - tri_base);
                }
            }
            else
            {
                while (p < le && row_to_sn[l_ai[p]] == sid)
                {
                    _uint_t jj = l_ai[p];
                    _uint_t rj = jj - s0;
                    double wjj, lkj;
                    if (is_parallel)
                    {
                        wait_row_ready(ctx, jj);
                        {
                            int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                            if (err_rc)
                            {
                                for (_uint_t z = ls; z < le; ++z) w[l_ai[z]] = 0.0;
                                for (_uint_t z = us; z < ue; ++z) w[u_ai[z]] = 0.0;
                                return err_rc;
                            }
                        }
                    }
                    wjj = ws0[rj];
                    ws0[rj] = 0.0;
                    lkj = wjj * diag_inv[jj];
                    l_ax[p] = lkj;
                    if (lkj != 0.0)
                    {
                        const double * __restrict tr = tri + (size_t)rj * tri_stride;
                        _uint_t c = rj + 1;
#if defined(__AVX2__) && defined(__FMA__)
                        {
                            _uint_t c_end_scalar = (c + 3U) & ~3U;
                            __m256d lv = _mm256_set1_pd(lkj);
                            if (c_end_scalar > bs) c_end_scalar = bs;
                            for (; c < c_end_scalar; ++c) ws0[c] -= lkj * tr[c];
                            for (; c + 3 < bs; c += 4)
                            {
                                __m256d wv = _mm256_loadu_pd(ws0 + c);
                                wv = _mm256_fnmadd_pd(lv, _mm256_load_pd(tr + c), wv);
                                _mm256_storeu_pd(ws0 + c, wv);
                            }
                        }
#endif
                        for (; c < bs; ++c) ws0[c] -= lkj * tr[c];
                        fl += 2.0 * (double)(bs - rj - 1) + 1.0;
                        rows_b[nb] = rj;
                        lvals_b[nb] = lkj;
                        nb++;
                    }
                    p++;
                }
            }

            if (nb > 0 && m > 0)
            {
                const _uint_t * __restrict cols = sn->cols;
#ifdef NICS_REAL_CAN_AVX512
                if (sizeof(_uint_t) == 4 && ctx->n <= (_uint_t)0x7FFFFFFFU &&
                    m >= 8U && nb >= 2U && real_use_avx512f())
                {
                    sn_apply_w_avx512(w, cols, sn->u_panel, stride, m, rows_b, lvals_b, nb);
                }
                else
#endif
                if (nb == 1)
                {
                    const double * __restrict u0 = sn->u_panel + (size_t)rows_b[0] * stride;
                    double l0 = lvals_b[0];
                    for (q = 0; q + 3 < m; q += 4)
                    {
                        w[cols[q]]     -= l0 * u0[q];
                        w[cols[q + 1]] -= l0 * u0[q + 1];
                        w[cols[q + 2]] -= l0 * u0[q + 2];
                        w[cols[q + 3]] -= l0 * u0[q + 3];
                    }
                    for (; q < m; ++q)
                        w[cols[q]] -= l0 * u0[q];
                }
                else if (nb == 2)
                {
                    const double * __restrict u0 = sn->u_panel + (size_t)rows_b[0] * stride;
                    const double * __restrict u1 = sn->u_panel + (size_t)rows_b[1] * stride;
                    double l0 = lvals_b[0], l1 = lvals_b[1];
                    for (q = 0; q + 3 < m; q += 4)
                    {
                        w[cols[q]]     -= l0 * u0[q]     + l1 * u1[q];
                        w[cols[q + 1]] -= l0 * u0[q + 1] + l1 * u1[q + 1];
                        w[cols[q + 2]] -= l0 * u0[q + 2] + l1 * u1[q + 2];
                        w[cols[q + 3]] -= l0 * u0[q + 3] + l1 * u1[q + 3];
                    }
                    for (; q < m; ++q)
                        w[cols[q]] -= l0 * u0[q] + l1 * u1[q];
                }
                else
                {
                    double * __restrict tmp = ws->sn_tmp;
                    for (q = 0; q + 3 < m; q += 4)
                    {
                        tmp[q]     = w[cols[q]];
                        tmp[q + 1] = w[cols[q + 1]];
                        tmp[q + 2] = w[cols[q + 2]];
                        tmp[q + 3] = w[cols[q + 3]];
                    }
                    for (; q < m; ++q) tmp[q] = w[cols[q]];
                    for (; q < stride; ++q) tmp[q] = 0.0;
                    sn_apply_panel(tmp, sn->u_panel, stride, m, rows_b, lvals_b, nb);
                    for (q = 0; q + 3 < m; q += 4)
                    {
                        w[cols[q]]     = tmp[q];
                        w[cols[q + 1]] = tmp[q + 1];
                        w[cols[q + 2]] = tmp[q + 2];
                        w[cols[q + 3]] = tmp[q + 3];
                    }
                    for (; q < m; ++q) w[cols[q]] = tmp[q];
                }
                fl += 2.0 * (double)nb * (double)m;
            }
        }
        else
        {
            /* Fast scalar left-looking update */
            double wj, lkj;
            if (is_parallel)
            {
                wait_row_ready(ctx, j);
                {
                    int err_rc = __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED);
                    if (err_rc)
                    {
                        for (_uint_t z = ls; z < le; ++z) w[l_ai[z]] = 0.0;
                        for (_uint_t z = us; z < ue; ++z) w[u_ai[z]] = 0.0;
                        return err_rc;
                    }
                }
            }
            wj = w[j];
            w[j] = 0.0;
            lkj = wj * diag_inv[j];
            l_ax[p] = lkj;
            if (lkj != 0.0)
            {
                _uint_t ujs = u_ap[j] + 1;
                _uint_t uje = u_ap[j + 1];
                q = ujs;
                for (; q + 3 < uje; q += 4)
                {
                    w[u_ai[q]]     -= lkj * u_ax[q];
                    w[u_ai[q + 1]] -= lkj * u_ax[q + 1];
                    w[u_ai[q + 2]] -= lkj * u_ax[q + 2];
                    w[u_ai[q + 3]] -= lkj * u_ax[q + 3];
                }
                for (; q < uje; ++q)
                {
                    w[u_ai[q]] -= lkj * u_ax[q];
                }
                fl += 2.0 * (double)(uje - ujs) + 1.0;
            }
            p++;
        }
    }

    /* Diagonal pivot check + fused gather & rmax stability check + zero-on-consume w[] clear! */
    piv_val = w[k];
    w[k] = 0.0;
    {
        int check_stab = (ctx->par_check_piv_stab && perturb_eps <= 0.0);
        double rmax = fabs(piv_val);

        if (my_sid >= 0 && sns != NULL)
        {
            const NicsSupernode *sn = &sns[my_sid];
            _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t rk = k - s0, c;
            double * __restrict tr = sn->tri + (size_t)rk * sn->tri_stride;
            double * __restrict up = sn->u_panel + (size_t)rk * sn->stride;
            _uint_t tri_len = bs - rk;
            if (check_stab)
            {
                for (c = 1; c < tri_len; ++c)
                {
                    double v = w[s0 + rk + c];
                    double av = fabs(v);
                    w[s0 + rk + c] = 0.0;
                    tr[rk + c] = v;
                    if (av > rmax) rmax = av;
                }
                for (q = 0; q < m; ++q)
                {
                    _uint_t cq = sn->cols[q];
                    double v = w[cq];
                    double av = fabs(v);
                    w[cq] = 0.0;
                    up[q] = v;
                    if (av > rmax) rmax = av;
                }
                if (fabs(piv_val) < 1e-12 * rmax)
                {
                    ws->singular_row = r_orig;
                    ws->status = NICS_ERR_NUM_SINGULAR;
                    return NICS_ERR_NUM_SINGULAR;
                }
            }
            else
            {
                for (c = 1; c < tri_len; ++c)
                {
                    tr[rk + c] = w[s0 + rk + c];
                    w[s0 + rk + c] = 0.0;
                }
                for (q = 0; q < m; ++q)
                {
                    _uint_t cq = sn->cols[q];
                    up[q] = w[cq];
                    w[cq] = 0.0;
                }
            }
            if (fabs(piv_val) == 0.0 || (perturb_eps > 0.0 && fabs(piv_val) < perturb_eps))
            {
                if (perturb_eps > 0.0) { piv_val = (piv_val < 0.0) ? -perturb_eps : perturb_eps; ws->perturbed_pivots++; }
                else { ws->singular_row = r_orig; ws->status = NICS_ERR_NUM_SINGULAR; return NICS_ERR_NUM_SINGULAR; }
            }
            if (nics_is_bad_double(piv_val))
            {
                ws->singular_row = r_orig; ws->status = NICS_ERR_ABNORMAL_VAL; return NICS_ERR_ABNORMAL_VAL;
            }
            tr[rk] = piv_val;
            u_ax[us] = piv_val;
            diag_inv[k] = 1.0 / piv_val;
        }
        else
        {
            if (check_stab)
            {
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    double v = w[col];
                    double av = fabs(v);
                    w[col] = 0.0;
                    u_ax[p] = v;
                    if (av > rmax) rmax = av;
                }
                if (fabs(piv_val) < 1e-12 * rmax)
                {
                    ws->singular_row = r_orig;
                    ws->status = NICS_ERR_NUM_SINGULAR;
                    return NICS_ERR_NUM_SINGULAR;
                }
            }
            else
            {
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    u_ax[p] = w[col];
                    w[col] = 0.0;
                }
            }
            if (fabs(piv_val) == 0.0 || (perturb_eps > 0.0 && fabs(piv_val) < perturb_eps))
            {
                if (perturb_eps > 0.0) { piv_val = (piv_val < 0.0) ? -perturb_eps : perturb_eps; ws->perturbed_pivots++; }
                else { ws->singular_row = r_orig; ws->status = NICS_ERR_NUM_SINGULAR; return NICS_ERR_NUM_SINGULAR; }
            }
            if (nics_is_bad_double(piv_val))
            {
                ws->singular_row = r_orig; ws->status = NICS_ERR_ABNORMAL_VAL; return NICS_ERR_ABNORMAL_VAL;
            }
            u_ax[us] = piv_val;
            diag_inv[k] = 1.0 / piv_val;
        }
    }

    ws->flops += fl;
    return NICS_OK;
}

int nics_refactorize_real_serial(NicsLUContext *ctx, const _double_t *ax)
{
    _uint_t n = ctx->n, k;
    int ret;

    if (!ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    ret = nics_ws_ensure(&ctx->serial_ws, n, 0);
    if (ret != NICS_OK) return ret;
    if (n > 0 && ctx->serial_ws.w_dirty) memset(ctx->serial_ws.w_real, 0, (size_t)n * sizeof(_double_t));
    ctx->serial_ws.w_dirty = 1;

    ctx->par_mode = 0;
    ctx->par_need_wait = 0;
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);

    ctx->serial_ws.flops = 0.0;
    ctx->serial_ws.perturbed_pivots = 0;
    ctx->serial_ws.status = NICS_OK;

    if (ctx->par_do_dyn_scale == 0 && ctx->par_perturb_eps == 0.0)
    {
        /* Hoisted ultra-tight supernode-aware left-looking loop */
        _double_t * __restrict w = ctx->serial_ws.w_real;
        const _uint_t * __restrict l_ap = ctx->lu_l_ap;
        const _uint_t * __restrict l_ai = ctx->lu_l_ai;
        _double_t * __restrict l_ax = ctx->lu_l_ax;
        const _uint_t * __restrict u_ap = ctx->lu_u_ap;
        const _uint_t * __restrict u_ai = ctx->lu_u_ai;
        _double_t * __restrict u_ax = ctx->lu_u_ax;
        _double_t * __restrict diag_inv = ctx->diag_inv;
        const _uint_t * __restrict col_to_step = ctx->col_to_step;
        const _uint_t * __restrict b_ap = ctx->b_ap;
        const _uint_t * __restrict b_ai = ctx->b_ai;
        const _uint_t * __restrict b_step = ctx->b_step;
        const size_t  * __restrict b_map = ctx->b_map;
        const _int_t  * __restrict row_to_sn = ctx->row_to_sn;
        const _double_t * __restrict rscale = ctx->row_scale;
        const _double_t * __restrict cscale = ctx->col_scale;
        const _uint_t * __restrict rperm = ctx->row_perm;
        const int has_scale = ctx->has_static_scale;
        const int check_stab = ctx->par_check_piv_stab;
        double tot_fl = 0.0;

        for (k = 0; k < n; ++k)
        {
            _uint_t ls = l_ap[k], le = l_ap[k + 1];
            _uint_t us = u_ap[k], ue = u_ap[k + 1];
            _uint_t p, q;
            double piv;

            if (ls == le && ue == us + 1 && b_ap[k + 1] == b_ap[k] + 1)
            {
                _uint_t bp = b_ap[k];
                piv = ax[b_map[bp]];
                if (has_scale)
                {
                    double rs = rscale ? rscale[rperm[k]] : 1.0;
                    double cs = cscale ? cscale[b_ai[bp]] : 1.0;
                    piv = rs * piv * cs;
                }
                if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;
                if (piv == 0.0 || nics_is_bad_double(piv))
                {
                    ctx->stat[18] = (double)rperm[k];
                    return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
                }
                u_ax[us] = piv;
                diag_inv[k] = 1.0 / piv;
                continue;
            }
            if (row_to_sn && row_to_sn[k] >= 0)
            {
                ret = nics_refactorize_real_row(ctx, &ctx->serial_ws, ax, k);
                if (ret != NICS_OK) { ctx->stat[18] = (double)ctx->serial_ws.singular_row; return ret; }
                continue;
            }

            if (ctx->dyn_rscale) ctx->dyn_rscale[k] = 1.0;
            if (!has_scale)
            {
                if (b_step)
                {
                    for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
                        w[b_step[p]] = ax[b_map[p]];
                }
                else
                {
                    for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
                        w[col_to_step[b_ai[p]]] = ax[b_map[p]];
                }
            }
            else
            {
                double rs = rscale ? rscale[rperm[k]] : 1.0;
                for (p = b_ap[k]; p < b_ap[k + 1]; ++p)
                {
                    _uint_t orig_c = b_ai[p];
                    _uint_t sc = b_step ? b_step[p] : col_to_step[orig_c];
                    double cs = cscale ? cscale[orig_c] : 1.0;
                    w[sc] = rs * ax[b_map[p]] * cs;
                }
            }

            for (p = ls; p < le; ++p)
            {
                _uint_t j = l_ai[p];
                double wj = w[j];
                double lkj;
                w[j] = 0.0;
                if (row_to_sn && row_to_sn[j] >= 0)
                {
                    const NicsSupernode *sn = &ctx->sns[row_to_sn[j]];
                    _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
                    _uint_t rj = j - s0, c;
                    lkj = wj * diag_inv[j];
                    l_ax[p] = lkj;
                    if (lkj != 0.0)
                    {
                        const double *tr = sn->tri + (size_t)rj * sn->tri_stride;
                        const double *up = sn->u_panel + (size_t)rj * sn->stride;
                        for (c = rj + 1; c < bs; ++c) w[s0 + c] -= lkj * tr[c];
                        for (q = 0; q < m; ++q) w[sn->cols[q]] -= lkj * up[q];
                        tot_fl += 2.0 * (double)(bs - rj - 1 + m) + 1.0;
                    }
                    continue;
                }
                lkj = wj * diag_inv[j];
                l_ax[p] = lkj;
                if (lkj != 0.0)
                {
                    _uint_t ujs = u_ap[j] + 1, uje = u_ap[j + 1];
                    for (q = ujs; q < uje; ++q)
                        w[u_ai[q]] -= lkj * u_ax[q];
                    tot_fl += 2.0 * (double)(uje - ujs) + 1.0;
                }
            }

            piv = w[k];
            w[k] = 0.0;
            if (check_stab)
            {
                double apiv = fabs(piv), rmax = apiv;
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    double val = w[col];
                    double av = fabs(val);
                    u_ax[p] = val;
                    w[col] = 0.0;
                    if (av > rmax) rmax = av;
                }
                if (apiv < 1e-12 * rmax)
                {
                    ctx->stat[18] = (double)rperm[k];
                    return NICS_ERR_NUM_SINGULAR;
                }
            }
            else
            {
                for (p = us + 1; p < ue; ++p)
                {
                    _uint_t col = u_ai[p];
                    u_ax[p] = w[col];
                    w[col] = 0.0;
                }
            }
            if (piv == 0.0 || nics_is_bad_double(piv))
            {
                ctx->stat[18] = (double)rperm[k];
                return (piv == 0.0) ? NICS_ERR_NUM_SINGULAR : NICS_ERR_ABNORMAL_VAL;
            }
            u_ax[us] = piv;
            diag_inv[k] = 1.0 / piv;
        }
        ctx->serial_ws.flops += tot_fl;
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            ret = nics_refactorize_real_row(ctx, &ctx->serial_ws, ax, k);
            if (ret != NICS_OK)
            {
                ctx->stat[18] = (double)ctx->serial_ws.singular_row;
                return ret;
            }
        }
    }

    ctx->serial_ws.w_dirty = 0;
    ctx->total_factor_flops = ctx->serial_ws.flops;
    ctx->det_valid = 0;
    ctx->sn_dirty = (ctx->sn_count > 0) ? 1 : 0;
    ctx->stat[13] = (double)ctx->serial_ws.perturbed_pivots;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}
