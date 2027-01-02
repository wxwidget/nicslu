/*
 * hyperlu_reuse_solve.c
 *
 * Track B opt-in solve-only reuse engine (NicsLU_ReuseSolve):
 *   - Safeguarded historical solution predictor (x_prev or 2*x_prev - x_prev2)
 *   - Preconditioned step using existing LU factor (raw FP32/FP64 + Woodbury)
 *   - Fast plain IR shortcut when contraction >= 50x
 *   - Right-preconditioned GMRES(m) with MGS re-orthogonalization & Givens QR
 *   - Cost-adaptive Krylov budget, wall-clock/rate early abort, cooldown
 *   - Exact final residual verification (||b - A_new * x||_2 <= tol * ||b||_2)
 *   - Transparent fallback to NicsLU_ReFactorize / NicsLU_Factorize + Solve
 */

#include "hyperlu_internal.h"
#include "hyperlu_ext.h"

#define RS_GM_MAX 12

typedef struct NicsReuseSolveState
{
    int     is_complex;
    _uint_t n;
    size_t  n_dbl;

    double *x_prev;
    double *x_prev2;
    double *b_prev;
    double *r;
    double *dx;
    double *b_copy;
    double *V;      /* (RS_GM_MAX + 1) * n_dbl */
    double *Z;      /* RS_GM_MAX * n_dbl */

    int     has_prev;
    int     has_prev2;
    int     has_b_prev;
    int     extrap_good;
    int     consec_fb;
    int     cooldown_lvl;
    int     skip_left;

    double  t_rf_est;
    double  t_sol_est;

    unsigned long long hits;
    unsigned long long fallbacks;
    unsigned long long total_iters;
} NicsReuseSolveState;

static void rs_free_bufs(NicsReuseSolveState *rs)
{
    free(rs->x_prev);  rs->x_prev  = NULL;
    free(rs->x_prev2); rs->x_prev2 = NULL;
    free(rs->b_prev);  rs->b_prev  = NULL;
    free(rs->r);       rs->r       = NULL;
    free(rs->dx);      rs->dx      = NULL;
    free(rs->b_copy);  rs->b_copy  = NULL;
    free(rs->V);       rs->V       = NULL;
    free(rs->Z);       rs->Z       = NULL;
    rs->n = 0;
    rs->n_dbl = 0;
    rs->has_prev = 0;
    rs->has_prev2 = 0;
    rs->has_b_prev = 0;
    rs->extrap_good = 0;
}

void nics_reuse_solve_free(NicsLUContext *ctx)
{
    NicsReuseSolveState *rs;
    if (!ctx || !ctx->reuse_state) return;
    rs = (NicsReuseSolveState *)ctx->reuse_state;
    rs_free_bufs(rs);
    free(rs);
    ctx->reuse_state = NULL;
}

static NicsReuseSolveState *rs_ensure(NicsLUContext *ctx)
{
    NicsReuseSolveState *rs = (NicsReuseSolveState *)ctx->reuse_state;
    int is_c = ctx->is_complex ? 1 : 0;
    _uint_t n = ctx->n;
    size_t n_dbl = (size_t)n * (size_t)(is_c ? 2 : 1);

    if (!rs)
    {
        rs = (NicsReuseSolveState *)calloc(1, sizeof(*rs));
        if (!rs) return NULL;
        ctx->reuse_state = rs;
        if (ctx->stat[1] > 0.0 && isfinite(ctx->stat[1])) rs->t_rf_est = ctx->stat[1];
        if (ctx->stat[2] > 0.0 && isfinite(ctx->stat[2])) rs->t_sol_est = ctx->stat[2];
    }

    if (rs->n != n || rs->is_complex != is_c || (n_dbl > 0 && !rs->x_prev))
    {
        rs_free_bufs(rs);
        rs->is_complex = is_c;
        rs->n = n;
        rs->n_dbl = n_dbl;
        if (n_dbl > 0)
        {
            rs->x_prev  = (double *)malloc(n_dbl * sizeof(double));
            rs->x_prev2 = (double *)malloc(n_dbl * sizeof(double));
            rs->b_prev  = (double *)malloc(n_dbl * sizeof(double));
            rs->r       = (double *)malloc(n_dbl * sizeof(double));
            rs->dx      = (double *)malloc(n_dbl * sizeof(double));
            rs->b_copy  = (double *)malloc(n_dbl * sizeof(double));
            rs->V       = (double *)malloc((size_t)(RS_GM_MAX + 1) * n_dbl * sizeof(double));
            rs->Z       = (double *)malloc((size_t)RS_GM_MAX * n_dbl * sizeof(double));
            if (!rs->x_prev || !rs->x_prev2 || !rs->b_prev || !rs->r || !rs->dx || !rs->b_copy || !rs->V || !rs->Z)
            {
                rs_free_bufs(rs);
                return NULL;
            }
        }
    }
    return rs;
}

void nics_reuse_solve_on_factor(NicsLUContext *ctx, double fac_sec)
{
    NicsReuseSolveState *rs;
    if (!ctx || !ctx->reuse_state) return;
    rs = (NicsReuseSolveState *)ctx->reuse_state;
    if (fac_sec > 0.0 && isfinite(fac_sec))
        rs->t_rf_est = (rs->t_rf_est > 0.0) ? (0.7 * rs->t_rf_est + 0.3 * fac_sec) : fac_sec;
}

void nics_reuse_solve_record_x(NicsLUContext *ctx, const _double_t *x, double sol_sec)
{
    NicsReuseSolveState *rs;
    int is_c;
    if (!ctx || !ctx->reuse_state || !x) return;
    rs = (NicsReuseSolveState *)ctx->reuse_state;
    is_c = ctx->is_complex ? 1 : 0;
    if (rs->n != ctx->n || rs->is_complex != is_c || rs->n_dbl == 0 || !rs->x_prev) return;

    if (sol_sec > 0.0 && isfinite(sol_sec))
        rs->t_sol_est = (rs->t_sol_est > 0.0) ? (0.5 * rs->t_sol_est + 0.5 * sol_sec) : sol_sec;

    if (rs->has_prev)
    {
        memcpy(rs->x_prev2, rs->x_prev, rs->n_dbl * sizeof(double));
        rs->has_prev2 = 1;
    }
    memcpy(rs->x_prev, x, rs->n_dbl * sizeof(double));
    rs->has_prev = 1;
}

void NicsLU_ReuseSolveReset(INicsLU inst)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    NicsReuseSolveState *rs;
    if (!ctx) return;
    rs = rs_ensure(ctx);
    if (!rs) return;
    rs->has_prev = 0;
    rs->has_prev2 = 0;
    rs->has_b_prev = 0;
    rs->extrap_good = 0;
    rs->consec_fb = 0;
    rs->cooldown_lvl = 0;
    rs->skip_left = 0;
    rs->t_rf_est = (ctx->stat[1] > 0.0 && isfinite(ctx->stat[1])) ? ctx->stat[1] : 0.0;
    rs->t_sol_est = (ctx->stat[2] > 0.0 && isfinite(ctx->stat[2])) ? ctx->stat[2] : 0.0;
    rs->hits = 0;
    rs->fallbacks = 0;
    rs->total_iters = 0;
}

int NicsLU_ReuseSolveStats(
    INicsLU inst,
    unsigned long long *out_hits,
    unsigned long long *out_fallbacks,
    unsigned long long *out_iters)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    const NicsReuseSolveState *rs;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    rs = (const NicsReuseSolveState *)ctx->reuse_state;
    if (out_hits)      *out_hits      = rs ? rs->hits : 0ULL;
    if (out_fallbacks) *out_fallbacks = rs ? rs->fallbacks : 0ULL;
    if (out_iters)     *out_iters     = rs ? rs->total_iters : 0ULL;
    return NICS_OK;
}

static const _double_t *rs_get_csr_ax(NicsLUContext *ctx, const _double_t *ax)
{
    size_t i, nnz;
    if (!ctx->is_column_major) return ax;
    nnz = ctx->nnz;
    if (ctx->is_complex)
    {
        for (i = 0; i < nnz; ++i)
        {
            _uint_t src = ctx->csc_to_csr[i];
            ctx->ax_work[2U * i]      = ax[2U * src];
            ctx->ax_work[2U * i + 1U] = ax[2U * src + 1U];
        }
    }
    else
    {
        for (i = 0; i < nnz; ++i)
            ctx->ax_work[i] = ax[ctx->csc_to_csr[i]];
    }
    return ctx->ax_work;
}

static double rs_vec_norm2(const double *v, size_t len)
{
    double vmax = 0.0, s2 = 0.0;
    size_t i;
    for (i = 0; i < len; ++i)
    {
        double av = fabs(v[i]);
        if (!isfinite(av)) return av;
        if (av > vmax) vmax = av;
    }
    if (vmax == 0.0) return 0.0;
    double inv = 1.0 / vmax;
    for (i = 0; i < len; ++i)
    {
        double t = v[i] * inv;
        s2 += t * t;
    }
    return vmax * sqrt(s2);
}

static double rs_vec_diff_norm2(const double *a, const double *b, size_t len)
{
    double vmax = 0.0, s2 = 0.0;
    size_t i;
    for (i = 0; i < len; ++i)
    {
        double av = fabs(a[i] - b[i]);
        if (!isfinite(av)) return av;
        if (av > vmax) vmax = av;
    }
    if (vmax == 0.0) return 0.0;
    double inv = 1.0 / vmax;
    for (i = 0; i < len; ++i)
    {
        double t = (a[i] - b[i]) * inv;
        s2 += t * t;
    }
    return vmax * sqrt(s2);
}

static double rs_matvec_sub(
    const NicsLUContext *ctx, const _double_t * __restrict csr_ax,
    const double * __restrict b_in, const double * __restrict x_vec, double * __restrict r_out)
{
    _uint_t n = ctx->n, i;
    const _uint_t * __restrict ap = ctx->a_ap;
    const _uint_t * __restrict ai = ctx->a_ai;
    if (!ctx->is_complex)
    {
        for (i = 0; i < n; ++i)
        {
            double s = b_in[i];
            size_t p0 = ap[i], p1 = ap[i + 1U], q = p0;
            for (; q + 3U < p1; q += 4U)
            {
                s -= csr_ax[q]      * x_vec[ai[q]]
                   + csr_ax[q + 1U] * x_vec[ai[q + 1U]]
                   + csr_ax[q + 2U] * x_vec[ai[q + 2U]]
                   + csr_ax[q + 3U] * x_vec[ai[q + 3U]];
            }
            for (; q < p1; ++q)
                s -= csr_ax[q] * x_vec[ai[q]];
            r_out[i] = s;
        }
        return rs_vec_norm2(r_out, (size_t)n);
    }
    else
    {
        for (i = 0; i < n; ++i)
        {
            double sr = b_in[2U * i], si = b_in[2U * i + 1U];
            size_t p0 = ap[i], p1 = ap[i + 1U], q;
            for (q = p0; q < p1; ++q)
            {
                _uint_t j = ai[q];
                double ar = csr_ax[2U * q], ai_v = csr_ax[2U * q + 1U];
                double xr = x_vec[2U * j], xi = x_vec[2U * j + 1U];
                sr -= (ar * xr - ai_v * xi);
                si -= (ar * xi + ai_v * xr);
            }
            r_out[2U * i]      = sr;
            r_out[2U * i + 1U] = si;
        }
        return rs_vec_norm2(r_out, 2U * (size_t)n);
    }
}

static void rs_matvec_add(
    const NicsLUContext *ctx, const _double_t * __restrict csr_ax,
    const double * __restrict z_vec, double * __restrict w_out)
{
    _uint_t n = ctx->n, i;
    const _uint_t * __restrict ap = ctx->a_ap;
    const _uint_t * __restrict ai = ctx->a_ai;
    if (!ctx->is_complex)
    {
        for (i = 0; i < n; ++i)
        {
            double s = 0.0;
            size_t p0 = ap[i], p1 = ap[i + 1U], q = p0;
            for (; q + 3U < p1; q += 4U)
            {
                s += csr_ax[q]      * z_vec[ai[q]]
                   + csr_ax[q + 1U] * z_vec[ai[q + 1U]]
                   + csr_ax[q + 2U] * z_vec[ai[q + 2U]]
                   + csr_ax[q + 3U] * z_vec[ai[q + 3U]];
            }
            for (; q < p1; ++q)
                s += csr_ax[q] * z_vec[ai[q]];
            w_out[i] = s;
        }
    }
    else
    {
        for (i = 0; i < n; ++i)
        {
            double sr = 0.0, si = 0.0;
            size_t p0 = ap[i], p1 = ap[i + 1U], q;
            for (q = p0; q < p1; ++q)
            {
                _uint_t j = ai[q];
                double ar = csr_ax[2U * q], ai_v = csr_ax[2U * q + 1U];
                double zr = z_vec[2U * j], zi = z_vec[2U * j + 1U];
                sr += (ar * zr - ai_v * zi);
                si += (ar * zi + ai_v * zr);
            }
            w_out[2U * i]      = sr;
            w_out[2U * i + 1U] = si;
        }
    }
}

static int rs_apply_precond(NicsLUContext *ctx, const double *v, double *z)
{
    int rc = nics_solve_base(ctx, v, z);
    if (rc == NICS_OK && nics_inc_wb_active(ctx))
        rc = nics_inc_wb_apply(ctx, z);
    return rc;
}

int NicsLU_ReuseSolve(
    INicsLU inst,
    const _double_t ax[],
    _double_t b[],
    _double_t x[],
    int threads,
    double tol)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    NicsReuseSolveState *rs;
    _uint_t n;
    size_t n_dbl, i;
    int is_c, rc = NICS_OK, max_solves, solves_used = 0;
    int from_cooldown = 0, b_norm_valid = 0, x_recorded = 0, use_t = 1;
    double t_start, b_norm = 0.0, r0_norm, r1_norm;
    _double_t *dst;
    const _double_t *b_in, *csr_ax = NULL;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax || !b) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    n = ctx->n;
    if (n == 0U) return NICS_OK;

    if (nics_ensure_solve_bufs(ctx) != NICS_OK) return NICS_ERR_OOM;
    rs = rs_ensure(ctx);
    if (!rs) return NICS_ERR_OOM;

    if (!(tol > 0.0 && isfinite(tol))) tol = 1e-10;
    is_c = ctx->is_complex ? 1 : 0;
    n_dbl = rs->n_dbl;

    t_start = nics_now_sec();

    dst = x ? x : b;
    if (dst == b)
    {
        memcpy(rs->b_copy, b, n_dbl * sizeof(double));
        b_in = rs->b_copy;
    }
    else
    {
        b_in = b;
    }

    if (threads > 0 && ctx->threads_created && ctx->pool_size > 1)
    {
        use_t = (threads > ctx->pool_size) ? ctx->pool_size : threads;
        ctx->active_threads = use_t;
    }
    else if (threads == 1)
    {
        use_t = 1;
        ctx->active_threads = 1;
    }
    else
    {
        use_t = (ctx->active_threads > 0) ? ctx->active_threads : 1;
    }

    /* Zero-overhead cooldown fast path (skip SpMV & b_norm!) */
    if (rs->skip_left > 0)
    {
        rs->skip_left--;
        from_cooldown = 1;
        goto FALLBACK;
    }

    csr_ax = rs_get_csr_ax(ctx, ax);
    b_norm = rs_vec_norm2(b_in, n_dbl);
    b_norm_valid = 1;
    if (!isfinite(b_norm)) return NICS_ERR_ABNORMAL_VAL;
    if (b_norm == 0.0)
    {
        memset(dst, 0, n_dbl * sizeof(double));
        nics_reuse_solve_record_x(ctx, dst, nics_now_sec() - t_start);
        x_recorded = 1;
        rs->hits++;
        memcpy(rs->b_prev, b_in, n_dbl * sizeof(double));
        rs->has_b_prev = 1;
        ctx->stat[1] = 0.0;
        ctx->stat[2] = nics_now_sec() - t_start;
        return NICS_OK;
    }

    /* Low-rank fast path BEFORE Krylov (1 solve instead of multi-iter GMRES!) */
    {
        int lr_handled = 0;
        if (nics_inc_try_fast_lowrank(ctx, csr_ax, use_t, &lr_handled) == NICS_OK && lr_handled)
        {
            rc = NicsLU_Solve(inst, (_double_t *)b_in, dst);
            if (rc == NICS_OK)
            {
                solves_used = 1;
                x_recorded = 1;
                goto HIT;
            }
            goto FALLBACK;
        }
    }

    /* Sharp cost-adaptive Krylov budget */
    if (rs->t_rf_est > 0.0 && rs->t_sol_est > 0.0)
    {
        double ratio = rs->t_rf_est / rs->t_sol_est;
        if (ratio < 2.2) goto FALLBACK;
        max_solves = (int)(0.65 * ratio);
        if (max_solves < 2) max_solves = 2;
        if (max_solves > RS_GM_MAX) max_solves = RS_GM_MAX;
    }
    else
    {
        max_solves = 8;
    }

    /* Safeguarded historical solution predictor gated by cheap O(n) ||b - b_prev||_2 */
    if (rs->has_prev && rs->has_b_prev && rs_vec_diff_norm2(b_in, rs->b_prev, n_dbl) < 0.35 * b_norm)
    {
        if (rs->has_prev2 && rs->extrap_good)
        {
            for (i = 0; i < n_dbl; ++i)
                dst[i] = 2.0 * rs->x_prev[i] - rs->x_prev2[i];
        }
        else
        {
            memcpy(dst, rs->x_prev, n_dbl * sizeof(double));
        }
        r0_norm = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
        if (isfinite(r0_norm) && r0_norm <= tol * b_norm)
            goto HIT;
        if (!isfinite(r0_norm) || r0_norm >= 0.85 * b_norm)
        {
            rs->extrap_good = 0;
            memset(dst, 0, n_dbl * sizeof(double));
            memcpy(rs->r, b_in, n_dbl * sizeof(double));
            r0_norm = b_norm;
        }
        else
        {
            rs->extrap_good = (r0_norm < 0.5 * b_norm);
        }
    }
    else
    {
        memset(dst, 0, n_dbl * sizeof(double));
        memcpy(rs->r, b_in, n_dbl * sizeof(double));
        r0_norm = b_norm;
    }

    /* Initial preconditioned step (solve #1) */
    {
        double ts0 = nics_now_sec();
        rc = rs_apply_precond(ctx, rs->r, rs->dx);
        double dt_s = nics_now_sec() - ts0;
        if (dt_s > 0.0 && isfinite(dt_s))
            rs->t_sol_est = (rs->t_sol_est > 0.0) ? (0.5 * rs->t_sol_est + 0.5 * dt_s) : dt_s;
    }
    if (rc != NICS_OK) goto FALLBACK;
    for (i = 0; i < n_dbl; ++i) dst[i] += rs->dx[i];
    solves_used = 1;

    r1_norm = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
    if (!isfinite(r1_norm)) goto FALLBACK;
    if (r1_norm <= tol * b_norm) goto HIT;
    if (r1_norm >= 0.85 * r0_norm) goto FALLBACK;

    /* Fast plain IR shortcut when contraction >= 50x */
    if (solves_used < max_solves && r1_norm <= 0.02 * r0_norm)
    {
        while (solves_used < max_solves)
        {
            rc = rs_apply_precond(ctx, rs->r, rs->dx);
            if (rc != NICS_OK) goto FALLBACK;
            for (i = 0; i < n_dbl; ++i) dst[i] += rs->dx[i];
            solves_used++;

            double rn = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
            if (!isfinite(rn)) goto FALLBACK;
            if (rn <= tol * b_norm) goto HIT;
            if (rn > 0.05 * r1_norm)
            {
                r1_norm = rn;
                break;
            }
            r1_norm = rn;
            if (rs->t_rf_est > 0.0 && (nics_now_sec() - t_start) > 0.70 * rs->t_rf_est && rn > 1e-5 * b_norm)
                goto FALLBACK;
        }
    }

    /* Right-preconditioned GMRES(mk) */
    {
        int mk = max_solves - solves_used;
        if (mk > RS_GM_MAX) mk = RS_GM_MAX;
        if (mk >= 1)
        {
            double *V = rs->V, *Z = rs->Z;
            double beta = r1_norm, inv_beta = 1.0 / beta;
            double cur_res = beta, prev_res = beta;
            int k_done = 0, gmres_conv = 0;

            for (i = 0; i < n_dbl; ++i) V[i] = rs->r[i] * inv_beta;

            if (!is_c)
            {
                double H[RS_GM_MAX + 1][RS_GM_MAX];
                double cs[RS_GM_MAX], sn[RS_GM_MAX];
                double g[RS_GM_MAX + 1];
                memset(H, 0, sizeof(H));
                memset(g, 0, sizeof(g));
                g[0] = beta;

                for (int j = 0; j < mk; ++j)
                {
                    if (j >= 1 && rs->t_rf_est > 0.0)
                    {
                        double elapsed = nics_now_sec() - t_start;
                        double cap = (cur_res <= 1e-6 * b_norm) ? 0.75 : 0.40;
                        if (elapsed > cap * rs->t_rf_est) break;
                    }
                    double *vj = V + (size_t)j * n_dbl;
                    double *zj = Z + (size_t)j * n_dbl;
                    double *w  = V + (size_t)(j + 1) * n_dbl;
                    rc = rs_apply_precond(ctx, vj, zj);
                    if (rc != NICS_OK) break;
                    solves_used++;

                    rs_matvec_add(ctx, csr_ax, zj, w);
                    double w_orig = rs_vec_norm2(w, n_dbl);

                    for (int l = 0; l <= j; ++l)
                    {
                        const double *vl = V + (size_t)l * n_dbl;
                        double h = 0.0;
                        for (i = 0; i < n_dbl; ++i) h += w[i] * vl[i];
                        H[l][j] = h;
                        for (i = 0; i < n_dbl; ++i) w[i] -= h * vl[i];
                    }
                    double hn = rs_vec_norm2(w, n_dbl);
                    /* One re-orthogonalization pass for numerical stability (e.g. rank-1 updates) */
                    if (hn > 0.0 && hn < 0.25 * w_orig)
                    {
                        for (int l = 0; l <= j; ++l)
                        {
                            const double *vl = V + (size_t)l * n_dbl;
                            double dh = 0.0;
                            for (i = 0; i < n_dbl; ++i) dh += w[i] * vl[i];
                            H[l][j] += dh;
                            for (i = 0; i < n_dbl; ++i) w[i] -= dh * vl[i];
                        }
                        hn = rs_vec_norm2(w, n_dbl);
                    }
                    H[j + 1][j] = hn;
                    if (hn > 0.0)
                    {
                        double inv_h = 1.0 / hn;
                        for (i = 0; i < n_dbl; ++i) w[i] *= inv_h;
                    }

                    for (int l = 0; l < j; ++l)
                    {
                        double x0 = H[l][j], x1 = H[l + 1][j];
                        H[l][j]     =  cs[l] * x0 + sn[l] * x1;
                        H[l + 1][j] = -sn[l] * x0 + cs[l] * x1;
                    }
                    {
                        double a = H[j][j], bv = H[j + 1][j];
                        double t = hypot(a, bv);
                        if (t == 0.0) { cs[j] = 1.0; sn[j] = 0.0; }
                        else { cs[j] = a / t; sn[j] = bv / t; }
                        H[j][j] = cs[j] * a + sn[j] * bv;
                        H[j + 1][j] = 0.0;
                        double g0 = g[j], g1 = g[j + 1];
                        g[j]     =  cs[j] * g0 + sn[j] * g1;
                        g[j + 1] = -sn[j] * g0 + cs[j] * g1;
                    }

                    double res_k = fabs(g[j + 1]);
                    cur_res = res_k;
                    k_done = j + 1;
                    if (!isfinite(res_k)) break;
                    if (res_k <= 0.85 * tol * b_norm) { gmres_conv = 1; break; }
                    if (j == 1 && res_k > 0.35 * beta) break;
                    if (j >= 2)
                    {
                        double q = pow(res_k / beta, 1.0 / (double)(j + 1));
                        if (!isfinite(q) || q >= 0.72) break;
                        if (rs->t_rf_est > 0.0 && rs->t_sol_est > 0.0 && q > 0.0 && res_k > tol * b_norm)
                        {
                            double k_rem = log(res_k / (tol * b_norm)) / (-log(q));
                            if ((double)(solves_used + k_rem) * rs->t_sol_est > 0.85 * rs->t_rf_est) break;
                        }
                    }
                    if (j >= 4 && res_k > 0.70 * prev_res && res_k > 1e-4 * b_norm) break;
                    prev_res = res_k;
                }

                if (k_done > 0 && (gmres_conv || cur_res <= 2.0 * tol * b_norm))
                {
                    double y[RS_GM_MAX];
                    for (int row = k_done - 1; row >= 0; --row)
                    {
                        double s = g[row];
                        for (int col = row + 1; col < k_done; ++col)
                            s -= H[row][col] * y[col];
                        double d = H[row][row];
                        y[row] = (d != 0.0 && isfinite(d)) ? (s / d) : 0.0;
                    }
                    for (int col = 0; col < k_done; ++col)
                    {
                        const double *zc = Z + (size_t)col * n_dbl;
                        double yc = y[col];
                        for (i = 0; i < n_dbl; ++i) dst[i] += yc * zc[i];
                    }
                    double final_r = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
                    if (isfinite(final_r) && final_r <= tol * b_norm)
                        goto HIT;
                }
            }
            else
            {
                double Hr[RS_GM_MAX + 1][RS_GM_MAX], Hi[RS_GM_MAX + 1][RS_GM_MAX];
                double cs[RS_GM_MAX], snr[RS_GM_MAX], sni[RS_GM_MAX];
                double gr[RS_GM_MAX + 1], gi[RS_GM_MAX + 1];
                memset(Hr, 0, sizeof(Hr)); memset(Hi, 0, sizeof(Hi));
                memset(gr, 0, sizeof(gr)); memset(gi, 0, sizeof(gi));
                gr[0] = beta;

                for (int j = 0; j < mk; ++j)
                {
                    if (j >= 1 && rs->t_rf_est > 0.0)
                    {
                        double elapsed = nics_now_sec() - t_start;
                        double cap = (cur_res <= 1e-6 * b_norm) ? 0.75 : 0.40;
                        if (elapsed > cap * rs->t_rf_est) break;
                    }
                    double *vj = V + (size_t)j * n_dbl;
                    double *zj = Z + (size_t)j * n_dbl;
                    double *w  = V + (size_t)(j + 1) * n_dbl;
                    rc = rs_apply_precond(ctx, vj, zj);
                    if (rc != NICS_OK) break;
                    solves_used++;

                    rs_matvec_add(ctx, csr_ax, zj, w);
                    double w_orig = rs_vec_norm2(w, n_dbl);

                    for (int l = 0; l <= j; ++l)
                    {
                        const double *vl = V + (size_t)l * n_dbl;
                        double hr = 0.0, hi = 0.0;
                        for (i = 0; i < n; ++i)
                        {
                            double wr = w[2U * i], wi = w[2U * i + 1U];
                            double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                            hr += wr * vlr + wi * vli;
                            hi += wi * vlr - wr * vli;
                        }
                        Hr[l][j] = hr; Hi[l][j] = hi;
                        for (i = 0; i < n; ++i)
                        {
                            double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                            w[2U * i]      -= (hr * vlr - hi * vli);
                            w[2U * i + 1U] -= (hr * vli + hi * vlr);
                        }
                    }
                    double hn = rs_vec_norm2(w, n_dbl);
                    if (hn > 0.0 && hn < 0.25 * w_orig)
                    {
                        for (int l = 0; l <= j; ++l)
                        {
                            const double *vl = V + (size_t)l * n_dbl;
                            double dhr = 0.0, dhi = 0.0;
                            for (i = 0; i < n; ++i)
                            {
                                double wr = w[2U * i], wi = w[2U * i + 1U];
                                double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                                dhr += wr * vlr + wi * vli;
                                dhi += wi * vlr - wr * vli;
                            }
                            Hr[l][j] += dhr; Hi[l][j] += dhi;
                            for (i = 0; i < n; ++i)
                            {
                                double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                                w[2U * i]      -= (dhr * vlr - dhi * vli);
                                w[2U * i + 1U] -= (dhr * vli + dhi * vlr);
                            }
                        }
                        hn = rs_vec_norm2(w, n_dbl);
                    }
                    Hr[j + 1][j] = hn; Hi[j + 1][j] = 0.0;
                    if (hn > 0.0)
                    {
                        double inv_h = 1.0 / hn;
                        for (i = 0; i < n_dbl; ++i) w[i] *= inv_h;
                    }

                    for (int l = 0; l < j; ++l)
                    {
                        double xr = Hr[l][j], xi = Hi[l][j];
                        double yr = Hr[l + 1][j], yi = Hi[l + 1][j];
                        double csl = cs[l], srl = snr[l], sil = sni[l];
                        Hr[l][j]     = csl * xr + (srl * yr - sil * yi);
                        Hi[l][j]     = csl * xi + (srl * yi + sil * yr);
                        Hr[l + 1][j] = -(srl * xr + sil * xi) + csl * yr;
                        Hi[l + 1][j] = -(srl * xi - sil * xr) + csl * yi;
                    }
                    {
                        double ar = Hr[j][j], ai = Hi[j][j];
                        double br = Hr[j + 1][j], bi = Hi[j + 1][j];
                        double aa = hypot(ar, ai), bb = hypot(br, bi);
                        if (bb == 0.0)
                        {
                            cs[j] = 1.0; snr[j] = 0.0; sni[j] = 0.0;
                        }
                        else if (aa == 0.0)
                        {
                            cs[j] = 0.0; snr[j] = br / bb; sni[j] = -bi / bb;
                        }
                        else
                        {
                            double t = hypot(aa, bb);
                            double ur = ar / aa, ui = ai / aa;
                            double cbr = br / t, cbi = -bi / t;
                            cs[j] = aa / t;
                            snr[j] = ur * cbr - ui * cbi;
                            sni[j] = ur * cbi + ui * cbr;
                        }
                        double csl = cs[j], srl = snr[j], sil = sni[j];
                        double nHr = csl * ar + (srl * br - sil * bi);
                        double nHi = csl * ai + (srl * bi + sil * br);
                        Hr[j][j] = nHr; Hi[j][j] = nHi;
                        Hr[j + 1][j] = 0.0; Hi[j + 1][j] = 0.0;
                        double g0r = gr[j], g0i = gi[j];
                        double g1r = gr[j + 1], g1i = gi[j + 1];
                        gr[j]     = csl * g0r + (srl * g1r - sil * g1i);
                        gi[j]     = csl * g0i + (srl * g1i + sil * g1r);
                        gr[j + 1] = -(srl * g0r + sil * g0i) + csl * g1r;
                        gi[j + 1] = -(srl * g0i - sil * g0r) + csl * g1i;
                    }

                    double res_k = hypot(gr[j + 1], gi[j + 1]);
                    cur_res = res_k;
                    k_done = j + 1;
                    if (!isfinite(res_k)) break;
                    if (res_k <= 0.85 * tol * b_norm) { gmres_conv = 1; break; }
                    if (j == 1 && res_k > 0.35 * beta) break;
                    if (j >= 2)
                    {
                        double q = pow(res_k / beta, 1.0 / (double)(j + 1));
                        if (!isfinite(q) || q >= 0.72) break;
                        if (rs->t_rf_est > 0.0 && rs->t_sol_est > 0.0 && q > 0.0 && res_k > tol * b_norm)
                        {
                            double k_rem = log(res_k / (tol * b_norm)) / (-log(q));
                            if ((double)(solves_used + k_rem) * rs->t_sol_est > 0.85 * rs->t_rf_est) break;
                        }
                    }
                    if (j >= 4 && res_k > 0.70 * prev_res && res_k > 1e-4 * b_norm) break;
                    prev_res = res_k;
                }

                if (k_done > 0 && (gmres_conv || cur_res <= 2.0 * tol * b_norm))
                {
                    double yr[RS_GM_MAX], yi[RS_GM_MAX];
                    for (int row = k_done - 1; row >= 0; --row)
                    {
                        double sr = gr[row], si = gi[row];
                        for (int col = row + 1; col < k_done; ++col)
                        {
                            sr -= (Hr[row][col] * yr[col] - Hi[row][col] * yi[col]);
                            si -= (Hr[row][col] * yi[col] + Hi[row][col] * yr[col]);
                        }
                        double dr = Hr[row][row], di = Hi[row][row];
                        double d2 = dr * dr + di * di;
                        if (d2 == 0.0 || !isfinite(d2)) { yr[row] = 0.0; yi[row] = 0.0; }
                        else { yr[row] = (sr * dr + si * di) / d2; yi[row] = (si * dr - sr * di) / d2; }
                    }
                    for (int col = 0; col < k_done; ++col)
                    {
                        const double *zc = Z + (size_t)col * n_dbl;
                        double cr = yr[col], ci = yi[col];
                        for (i = 0; i < n; ++i)
                        {
                            double zr = zc[2U * i], zi = zc[2U * i + 1U];
                            dst[2U * i]      += (cr * zr - ci * zi);
                            dst[2U * i + 1U] += (cr * zi + ci * zr);
                        }
                    }
                    double final_r = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
                    if (isfinite(final_r) && final_r <= tol * b_norm)
                        goto HIT;
                }
            }
        }
    }

FALLBACK:
    {
        double tr0 = nics_now_sec();
        rc = NicsLU_ReFactorize(inst, ax, use_t);
        if (rc != NICS_OK)
            rc = NicsLU_Factorize(inst, ax, use_t);
        double dt_rf = nics_now_sec() - tr0;
        if (rc != NICS_OK) return rc;

        rc = NicsLU_Solve(inst, (_double_t *)b_in, dst);
        if (rc != NICS_OK) return rc;

        if (nics_inc_wb_active(ctx) || nics_inc_mwb_active(ctx) || ctx->mf32_active ||
            (!ctx->mf_valid && !ctx->tail_dense_valid && ctx->cfg[23] != 0.0))
        {
            if (!csr_ax) csr_ax = rs_get_csr_ax(ctx, ax);
            if (!b_norm_valid) { b_norm = rs_vec_norm2(b_in, n_dbl); b_norm_valid = 1; }
            double check_r = rs_matvec_sub(ctx, csr_ax, b_in, dst, rs->r);
            if (!isfinite(check_r) || check_r >= 1e-8 * b_norm)
            {
                double saved_cfg23 = ctx->cfg[23];
                ctx->cfg[23] = 0.0;
                double tr1 = nics_now_sec();
                rc = NicsLU_Factorize(inst, ax, use_t);
                dt_rf += nics_now_sec() - tr1;
                ctx->cfg[23] = saved_cfg23;
                if (rc != NICS_OK) return rc;
                rc = NicsLU_Solve(inst, (_double_t *)b_in, dst);
                if (rc != NICS_OK) return rc;
            }
        }

        if (dt_rf > 0.0 && isfinite(dt_rf))
            rs->t_rf_est = (rs->t_rf_est > 0.0)
                         ? ((dt_rf < rs->t_rf_est) ? (0.25 * rs->t_rf_est + 0.75 * dt_rf)
                                                   : (0.50 * rs->t_rf_est + 0.50 * dt_rf))
                         : dt_rf;
        memcpy(rs->b_prev, b_in, n_dbl * sizeof(double));
        rs->has_b_prev = 1;
        rs->fallbacks++;
        if (!from_cooldown)
        {
            rs->consec_fb++;
            if (rs->consec_fb >= 1)
            {
                if (rs->cooldown_lvl < 3) rs->cooldown_lvl++;
                rs->skip_left = (rs->cooldown_lvl == 1) ? 4 : ((rs->cooldown_lvl == 2) ? 8 : 16);
                rs->consec_fb = 0;
            }
        }
        double dt_tot = nics_now_sec() - t_start;
        ctx->stat[1] = dt_rf;
        ctx->stat[2] = (dt_tot > dt_rf) ? (dt_tot - dt_rf) : 0.0;
        return NICS_OK;
    }

HIT:
    if (!x_recorded)
    {
        if (rs->has_prev)
        {
            memcpy(rs->x_prev2, rs->x_prev, n_dbl * sizeof(double));
            rs->has_prev2 = 1;
        }
        memcpy(rs->x_prev, dst, n_dbl * sizeof(double));
        rs->has_prev = 1;
    }
    memcpy(rs->b_prev, b_in, n_dbl * sizeof(double));
    rs->has_b_prev = 1;
    rs->consec_fb = 0;
    rs->cooldown_lvl = 0;
    rs->hits++;
    rs->total_iters += (unsigned long long)solves_used;
    {
        double dt = nics_now_sec() - t_start;
        ctx->stat[1] = 0.0;
        ctx->stat[2] = dt;
    }
    return NICS_OK;
}
