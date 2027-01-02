/*
 * nicslu_solve.c
 *
 * Forward/backward substitution (real & complex, plus transpose for condition estimation),
 * iterative refinement (extended precision residual), Higham 1-norm condition estimator,
 * determinant, flop counts, memory traffic, memory usage, performance model,
 * GetFactors, and DrawFactors.
 */

#include "hyperlu_internal.h"
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
static inline double hsum256_pd(__m256d v)
{
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    lo = _mm_add_pd(lo, hi);
    hi = _mm_unpackhi_pd(lo, lo);
    lo = _mm_add_sd(lo, hi);
    return _mm_cvtsd_f64(lo);
}
#endif

/* Direct U[s0..s1) backward solve reading dense supernode tri/u_panel directly (AVX2+FMA, zero lazy sync!) */
static inline void solve_u_range_real(
    _uint_t s0, _uint_t s1,
    _double_t * __restrict y,
    _double_t * __restrict ztmp,
    const _uint_t * __restrict u_ap,
    const _uint_t * __restrict u_ai,
    const _double_t * __restrict u_ax,
    const _double_t * __restrict dinv,
    const _int_t * __restrict row_to_sn,
    const NicsSupernode *sns)
{
    _uint_t k = s1;
    while (k > s0)
    {
        _uint_t kk = k - 1;
        _int_t sid = row_to_sn ? row_to_sn[kk] : -1;
        if (sid >= 0 && sns != NULL && sns[sid].start >= s0)
        {
            const NicsSupernode *sn = &sns[sid];
            _uint_t sn0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t stride = sn->stride, tri_stride = sn->tri_stride;
            const _uint_t * __restrict cols = sn->cols;
            const double * __restrict up = sn->u_panel;
            const double * __restrict tri = sn->tri;
            _uint_t q, r, c;

            /* Gather trailing RHS vector once for the entire supernode (contiguous for AVX2!) */
            if (m > 0 && ztmp)
            {
                for (q = 0; q < m; ++q) ztmp[q] = y[cols[q]];
                for (; q < stride; ++q) ztmp[q] = 0.0;
            }

            for (r = bs; r > 0; )
            {
                double sum;
                const double * __restrict tr;
                --r;
                sum = y[sn0 + r];

                if (m > 0 && ztmp)
                {
                    const double * __restrict ur = up + (size_t)r * stride;
                    q = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (m >= 8)
                    {
                        __m256d acc0 = _mm256_setzero_pd();
                        __m256d acc1 = _mm256_setzero_pd();
                        for (; q + 7 < m; q += 8)
                        {
                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(ur + q),     _mm256_loadu_pd(ztmp + q),     acc0);
                            acc1 = _mm256_fmadd_pd(_mm256_load_pd(ur + q + 4), _mm256_loadu_pd(ztmp + q + 4), acc1);
                        }
                        for (; q + 3 < stride; q += 4)
                            acc0 = _mm256_fmadd_pd(_mm256_load_pd(ur + q), _mm256_loadu_pd(ztmp + q), acc0);
                        sum -= hsum256_pd(_mm256_add_pd(acc0, acc1));
                    }
                    else
#endif
                    {
                        for (; q < m; ++q) sum -= ur[q] * ztmp[q];
                    }
                }

                tr = tri + (size_t)r * tri_stride;
                c = r + 1;
#if defined(__AVX2__) && defined(__FMA__)
                if (bs - c >= 8)
                {
                    _uint_t c_al = (c + 3U) & ~3U;
                    __m256d acc = _mm256_setzero_pd();
                    for (; c < c_al; ++c) sum -= tr[c] * y[sn0 + c];
                    for (; c + 3 < bs; c += 4)
                        acc = _mm256_fmadd_pd(_mm256_load_pd(tr + c), _mm256_loadu_pd(y + sn0 + c), acc);
                    sum -= hsum256_pd(acc);
                }
#endif
                for (; c < bs; ++c) sum -= tr[c] * y[sn0 + c];
                y[sn0 + r] = sum * dinv[sn0 + r];
            }
            k = sn0;
        }
        else
        {
            _uint_t p = u_ap[kk] + 1, pe = u_ap[kk + 1];
            double sum = y[kk];
            for (; p + 3 < pe; p += 4)
            {
                sum -= u_ax[p]     * y[u_ai[p]]
                     + u_ax[p + 1] * y[u_ai[p + 1]]
                     + u_ax[p + 2] * y[u_ai[p + 2]]
                     + u_ax[p + 3] * y[u_ai[p + 3]];
            }
            for (; p < pe; ++p) sum -= u_ax[p] * y[u_ai[p]];
            y[kk] = sum * dinv[kk];
            k = kk;
        }
    }
}

/* ============================================================================
 * Forward & Backward Substitution
 *   L U z = D_dyn * D_r * P * b,   x = Q * D_c * z
 * ============================================================================ */

int nics_solve_real(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    _uint_t n = ctx->n, k;
    _double_t * __restrict y = ctx->solve_y;
    _double_t * __restrict ztmp = ctx->solve_z;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _int_t * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sn_dirty ? ctx->sns : NULL;

    /* Permute & scale RHS: y[k] = dyn_rscale[k] * row_scale[rp[k]] * b[rp[k]] */
    for (k = 0; k < n; ++k)
    {
        _uint_t r = rp[k];
        double s = (rs ? rs[r] : 1.0) * (dr ? dr[k] : 1.0);
        y[k] = s * b[r];
    }

    /* Forward/Backward block substitution for true BTF (or single LU) */
    if (ctx->btf_active && ctx->btf_has_f && ctx->btf_ptr)
    {
        const _uint_t * __restrict f_ap   = ctx->btf_f_ap;
        const _uint_t * __restrict f_step = ctx->btf_f_step;
        const _double_t * __restrict f_ax = ctx->btf_f_ax;
        _uint_t bi, nblk = ctx->btf_nblocks;
        for (bi = 0; bi < nblk; ++bi)
        {
            _uint_t s0 = ctx->btf_ptr[bi], s1 = ctx->btf_ptr[bi + 1];
            if (s1 == s0 + 1)
            {
                _uint_t fp = f_ap[s0], fe = f_ap[s0 + 1];
                double sum = y[s0];
                for (; fp < fe; ++fp) sum -= f_ax[fp] * y[f_step[fp]];
                y[s0] = sum * dinv[s0];
            }
            else
            {
                for (k = s0; k < s1; ++k)
                {
                    _uint_t fp = f_ap[k], fe = f_ap[k + 1];
                    double sum = y[k];
                    for (; fp < fe; ++fp) sum -= f_ax[fp] * y[f_step[fp]];
                    y[k] = sum;
                }
                for (k = s0; k < s1; ++k)
                {
                    _uint_t p = l_ap[k], pe = l_ap[k + 1];
                    double sum = y[k];
                    for (; p + 3 < pe; p += 4)
                    {
                        sum -= l_ax[p]     * y[l_ai[p]]
                             + l_ax[p + 1] * y[l_ai[p + 1]]
                             + l_ax[p + 2] * y[l_ai[p + 2]]
                             + l_ax[p + 3] * y[l_ai[p + 3]];
                    }
                    for (; p < pe; ++p) sum -= l_ax[p] * y[l_ai[p]];
                    y[k] = sum;
                }
                solve_u_range_real(s0, s1, y, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
            }
        }
    }
    else
    {
        /* Forward solve L y = y (unit lower triangular, CSR dot-product) */
        for (k = 0; k < n; ++k)
        {
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            double sum = y[k];
            for (; p + 3 < pe; p += 4)
            {
                sum -= l_ax[p]     * y[l_ai[p]]
                     + l_ax[p + 1] * y[l_ai[p + 1]]
                     + l_ax[p + 2] * y[l_ai[p + 2]]
                     + l_ax[p + 3] * y[l_ai[p + 3]];
            }
            for (; p < pe; ++p)
                sum -= l_ax[p] * y[l_ai[p]];
            y[k] = sum;
        }

        /* Backward solve U z = y (direct supernodal AVX2+FMA or scalar CSR) */
        solve_u_range_real(0, n, y, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
    }

    /* Column unpermute & unscale: x[cp[k]] = col_scale[cp[k]] * y[k] */
    for (k = 0; k < n; ++k)
    {
        _uint_t c = cp[k];
        x[c] = (cs ? cs[c] : 1.0) * y[k];
    }
    return NICS_OK;
}

/* Solve A^T x = b using existing LU: A^T = (Q D_c) U^T L^T (P^T D_r D_dyn) */
int nics_solve_trans_real(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    _uint_t n = ctx->n, k;
    _double_t * __restrict y = ctx->solve_y;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;

    /* y[k] = col_scale[cp[k]] * b[cp[k]] */
    for (k = 0; k < n; ++k)
    {
        _uint_t c = cp[k];
        y[k] = (cs ? cs[c] : 1.0) * b[c];
    }

    if (ctx->btf_active && ctx->btf_has_f && ctx->btf_ptr)
    {
        const _uint_t * __restrict f_ap   = ctx->btf_f_ap;
        const _uint_t * __restrict f_step = ctx->btf_f_step;
        const _double_t * __restrict f_ax = ctx->btf_f_ax;
        _uint_t bi = ctx->btf_nblocks;
        while (bi > 0)
        {
            _uint_t s0, s1;
            --bi;
            s0 = ctx->btf_ptr[bi];
            s1 = ctx->btf_ptr[bi + 1];
            if (s1 == s0 + 1)
            {
                _uint_t fp = f_ap[s0], fe = f_ap[s0 + 1];
                double yk = y[s0] * dinv[s0];
                y[s0] = yk;
                for (; fp < fe; ++fp) y[f_step[fp]] -= f_ax[fp] * yk;
            }
            else
            {
                for (k = s0; k < s1; ++k)
                {
                    _uint_t p = u_ap[k] + 1, pe = u_ap[k + 1];
                    double yk = y[k] * dinv[k];
                    y[k] = yk;
                    for (; p < pe; ++p) y[u_ai[p]] -= u_ax[p] * yk;
                }
                for (k = s1; k > s0; )
                {
                    _uint_t p, pe;
                    double yk;
                    --k;
                    yk = y[k];
                    p = l_ap[k];
                    pe = l_ap[k + 1];
                    for (; p < pe; ++p) y[l_ai[p]] -= l_ax[p] * yk;
                }
                for (k = s0; k < s1; ++k)
                {
                    _uint_t fp = f_ap[k], fe = f_ap[k + 1];
                    double yk = y[k];
                    for (; fp < fe; ++fp) y[f_step[fp]] -= f_ax[fp] * yk;
                }
            }
        }
    }
    else
    {
        /* Forward solve U^T y = y (scatter using CSR of U!) */
        for (k = 0; k < n; ++k)
        {
            _uint_t p = u_ap[k] + 1, pe = u_ap[k + 1];
            double yk = y[k] * dinv[k];
            y[k] = yk;
            for (; p < pe; ++p)
                y[u_ai[p]] -= u_ax[p] * yk;
        }

        /* Backward solve L^T y = y (scatter using CSR of L!) */
        for (k = n; k > 0; )
        {
            _uint_t p, pe;
            double yk;
            --k;
            yk = y[k];
            p = l_ap[k];
            pe = l_ap[k + 1];
            for (; p < pe; ++p)
                y[l_ai[p]] -= l_ax[p] * yk;
        }
    }

    /* x[rp[k]] = dyn_rscale[k] * row_scale[rp[k]] * y[k] */
    for (k = 0; k < n; ++k)
    {
        _uint_t r = rp[k];
        double s = (rs ? rs[r] : 1.0) * (dr ? dr[k] : 1.0);
        x[r] = s * y[k];
    }
    return NICS_OK;
}

static inline void solve_u_range_complex(
    _uint_t s0, _uint_t s1,
    _double_t * __restrict yr,
    _double_t * __restrict yi,
    _double_t * __restrict ztmp,
    const _uint_t * __restrict u_ap,
    const _uint_t * __restrict u_ai,
    const _double_t * __restrict u_ax,
    const _double_t * __restrict dinv,
    const _int_t * __restrict row_to_sn,
    const NicsSupernode *sns)
{
    _uint_t k = s1;
    while (k > s0)
    {
        _uint_t kk = k - 1;
        _int_t sid = row_to_sn ? row_to_sn[kk] : -1;
        if (sid >= 0 && sns != NULL && sns[sid].start >= s0)
        {
            const NicsSupernode *sn = &sns[sid];
            _uint_t sn0 = sn->start, bs = sn->size, m = sn->col_cnt;
            _uint_t stride = sn->stride, tri_stride = sn->tri_stride;
            size_t tri_plane = (size_t)bs * (size_t)tri_stride;
            size_t u_plane = (size_t)bs * (size_t)stride;
            const _uint_t * __restrict cols = sn->cols;
            const double * __restrict up_r = sn->u_panel;
            const double * __restrict up_i = sn->u_panel ? (sn->u_panel + u_plane) : NULL;
            const double * __restrict tri_r = sn->tri;
            const double * __restrict tri_i = sn->tri + tri_plane;
            double * __restrict ztr = ztmp;
            double * __restrict zti = ztmp ? (ztmp + stride) : NULL;
            _uint_t q, r, c;

            if (m > 0 && ztmp)
            {
                for (q = 0; q < m; ++q) { _uint_t cq = cols[q]; ztr[q] = yr[cq]; zti[q] = yi[cq]; }
                for (; q < stride; ++q) { ztr[q] = 0.0; zti[q] = 0.0; }
            }

            for (r = bs; r > 0; )
            {
                double sr, si, zr, zi;
                const double * __restrict tr_r;
                const double * __restrict tr_i;
                --r;
                sr = yr[sn0 + r];
                si = yi[sn0 + r];

                if (m > 0 && ztmp)
                {
                    const double * __restrict ur = up_r + (size_t)r * stride;
                    const double * __restrict ui = up_i + (size_t)r * stride;
                    q = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (m >= 8)
                    {
                        __m256d accr = _mm256_setzero_pd(), acci = _mm256_setzero_pd();
                        for (; q + 3 < stride; q += 4)
                        {
                            __m256d vr = _mm256_load_pd(ur + q), vi = _mm256_load_pd(ui + q);
                            __m256d xr = _mm256_load_pd(ztr + q), xi = _mm256_load_pd(zti + q);
                            accr = _mm256_fmadd_pd (vr, xr, accr);
                            accr = _mm256_fnmadd_pd(vi, xi, accr);
                            acci = _mm256_fmadd_pd (vr, xi, acci);
                            acci = _mm256_fmadd_pd (vi, xr, acci);
                        }
                        sr -= hsum256_pd(accr);
                        si -= hsum256_pd(acci);
                    }
                    else
#endif
                    {
                        for (; q < m; ++q)
                        {
                            sr -= (ur[q] * ztr[q] - ui[q] * zti[q]);
                            si -= (ur[q] * zti[q] + ui[q] * ztr[q]);
                        }
                    }
                }

                tr_r = tri_r + (size_t)r * tri_stride;
                tr_i = tri_i + (size_t)r * tri_stride;
                for (c = r + 1; c < bs; ++c)
                {
                    double ur = tr_r[c], ui = tr_i[c];
                    double ycr = yr[sn0 + c], yci = yi[sn0 + c];
                    sr -= (ur * ycr - ui * yci);
                    si -= (ur * yci + ui * ycr);
                }
                nics_cmul(sr, si, dinv[2 * (sn0 + r)], dinv[2 * (sn0 + r) + 1], &zr, &zi);
                yr[sn0 + r] = zr;
                yi[sn0 + r] = zi;
            }
            k = sn0;
        }
        else
        {
            _uint_t p = u_ap[kk] + 1, pe = u_ap[kk + 1];
            double sr = yr[kk], si = yi[kk], zr, zi;
            for (; p < pe; ++p)
            {
                _uint_t c = u_ai[p];
                double ur = u_ax[2 * p], ui = u_ax[2 * p + 1];
                double ycr = yr[c], yci = yi[c];
                sr -= (ur * ycr - ui * yci);
                si -= (ur * yci + ui * ycr);
            }
            nics_cmul(sr, si, dinv[2 * kk], dinv[2 * kk + 1], &zr, &zi);
            yr[kk] = zr;
            yi[kk] = zi;
            k = kk;
        }
    }
}

int nics_solve_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    _uint_t n = ctx->n, k;
    _double_t * __restrict yr = ctx->solve_y;
    _double_t * __restrict yi = ctx->solve_z;
    _double_t * __restrict ztmp = ctx->serial_ws.sn_tmp;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;
    const _int_t * __restrict row_to_sn = ctx->row_to_sn;
    const NicsSupernode *sns = ctx->sn_dirty ? ctx->sns : NULL;

    for (k = 0; k < n; ++k)
    {
        _uint_t r = rp[k];
        double s = (rs ? rs[r] : 1.0) * (dr ? dr[k] : 1.0);
        yr[k] = s * b[2 * r];
        yi[k] = s * b[2 * r + 1];
    }

    if (ctx->btf_active && ctx->btf_has_f && ctx->btf_ptr)
    {
        const _uint_t * __restrict f_ap   = ctx->btf_f_ap;
        const _uint_t * __restrict f_step = ctx->btf_f_step;
        const _double_t * __restrict f_ax = ctx->btf_f_ax;
        _uint_t bi, nblk = ctx->btf_nblocks;
        for (bi = 0; bi < nblk; ++bi)
        {
            _uint_t s0 = ctx->btf_ptr[bi], s1 = ctx->btf_ptr[bi + 1];
            for (k = s0; k < s1; ++k)
            {
                _uint_t fp = f_ap[k], fe = f_ap[k + 1];
                double sr = yr[k], si = yi[k];
                for (; fp < fe; ++fp)
                {
                    _uint_t c = f_step[fp];
                    double fr = f_ax[2 * fp], fi = f_ax[2 * fp + 1];
                    double ycr = yr[c], yci = yi[c];
                    sr -= (fr * ycr - fi * yci);
                    si -= (fr * yci + fi * ycr);
                }
                yr[k] = sr;
                yi[k] = si;
            }
            for (k = s0; k < s1; ++k)
            {
                _uint_t p = l_ap[k], pe = l_ap[k + 1];
                double sr = yr[k], si = yi[k];
                for (; p < pe; ++p)
                {
                    _uint_t c = l_ai[p];
                    double lr = l_ax[2 * p], li = l_ax[2 * p + 1];
                    double ycr = yr[c], yci = yi[c];
                    sr -= (lr * ycr - li * yci);
                    si -= (lr * yci + li * ycr);
                }
                yr[k] = sr;
                yi[k] = si;
            }
            solve_u_range_complex(s0, s1, yr, yi, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            double sr = yr[k], si = yi[k];
            for (; p < pe; ++p)
            {
                _uint_t c = l_ai[p];
                double lr = l_ax[2 * p], li = l_ax[2 * p + 1];
                double yc_r = yr[c], yc_i = yi[c];
                sr -= (lr * yc_r - li * yc_i);
                si -= (lr * yc_i + li * yc_r);
            }
            yr[k] = sr;
            yi[k] = si;
        }

        solve_u_range_complex(0, n, yr, yi, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t c = cp[k];
        double s = cs ? cs[c] : 1.0;
        x[2 * c]     = s * yr[k];
        x[2 * c + 1] = s * yi[k];
    }
    return NICS_OK;
}

/* Solve A^T x = b (or conjugate transpose if conj=1) for complex matrix */
int nics_solve_trans_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    _uint_t n = ctx->n, k;
    _double_t * __restrict yr = ctx->solve_y;
    _double_t * __restrict yi = ctx->solve_z;
    const _uint_t * __restrict rp = ctx->row_perm;
    const _uint_t * __restrict cp = ctx->col_perm;
    const _double_t * __restrict rs = ctx->row_scale;
    const _double_t * __restrict cs = ctx->col_scale;
    const _double_t * __restrict dr = ctx->dyn_rscale;
    const _uint_t * __restrict l_ap = ctx->lu_l_ap;
    const _uint_t * __restrict l_ai = ctx->lu_l_ai;
    const _double_t * __restrict l_ax = ctx->lu_l_ax;
    const _uint_t * __restrict u_ap = ctx->lu_u_ap;
    const _uint_t * __restrict u_ai = ctx->lu_u_ai;
    const _double_t * __restrict u_ax = ctx->lu_u_ax;
    const _double_t * __restrict dinv = ctx->diag_inv;

    /* Solve A^H x = b (conjugate transpose for complex 1-norm estimator) */
    for (k = 0; k < n; ++k)
    {
        _uint_t c = cp[k];
        double s = cs ? cs[c] : 1.0;
        yr[k] = s * b[2 * c];
        yi[k] = s * b[2 * c + 1];
    }

    if (ctx->btf_active && ctx->btf_has_f && ctx->btf_ptr)
    {
        const _uint_t * __restrict f_ap   = ctx->btf_f_ap;
        const _uint_t * __restrict f_step = ctx->btf_f_step;
        const _double_t * __restrict f_ax = ctx->btf_f_ax;
        _uint_t bi = ctx->btf_nblocks;
        while (bi > 0)
        {
            _uint_t s0, s1;
            --bi;
            s0 = ctx->btf_ptr[bi];
            s1 = ctx->btf_ptr[bi + 1];
            for (k = s0; k < s1; ++k)
            {
                _uint_t p = u_ap[k] + 1, pe = u_ap[k + 1];
                double ykr, yki;
                nics_cmul(yr[k], yi[k], dinv[2 * k], -dinv[2 * k + 1], &ykr, &yki);
                yr[k] = ykr; yi[k] = yki;
                for (; p < pe; ++p)
                {
                    _uint_t c = u_ai[p];
                    double ur = u_ax[2 * p], ui = -u_ax[2 * p + 1];
                    yr[c] -= (ur * ykr - ui * yki);
                    yi[c] -= (ur * yki + ui * ykr);
                }
            }
            for (k = s1; k > s0; )
            {
                _uint_t p, pe;
                double ykr, yki;
                --k;
                ykr = yr[k]; yki = yi[k];
                p = l_ap[k]; pe = l_ap[k + 1];
                for (; p < pe; ++p)
                {
                    _uint_t c = l_ai[p];
                    double lr = l_ax[2 * p], li = -l_ax[2 * p + 1];
                    yr[c] -= (lr * ykr - li * yki);
                    yi[c] -= (lr * yki + li * ykr);
                }
            }
            for (k = s0; k < s1; ++k)
            {
                _uint_t fp = f_ap[k], fe = f_ap[k + 1];
                double ykr = yr[k], yki = yi[k];
                for (; fp < fe; ++fp)
                {
                    _uint_t c = f_step[fp];
                    double fr = f_ax[2 * fp], fi = -f_ax[2 * fp + 1];
                    yr[c] -= (fr * ykr - fi * yki);
                    yi[c] -= (fr * yki + fi * ykr);
                }
            }
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t p = u_ap[k] + 1, pe = u_ap[k + 1];
            double ykr, yki;
            nics_cmul(yr[k], yi[k], dinv[2 * k], -dinv[2 * k + 1], &ykr, &yki);
            yr[k] = ykr;
            yi[k] = yki;
            for (; p < pe; ++p)
            {
                _uint_t c = u_ai[p];
                double ur = u_ax[2 * p], ui = -u_ax[2 * p + 1];
                yr[c] -= (ur * ykr - ui * yki);
                yi[c] -= (ur * yki + ui * ykr);
            }
        }

        for (k = n; k > 0; )
        {
            _uint_t p, pe;
            double ykr, yki;
            --k;
            ykr = yr[k];
            yki = yi[k];
            p = l_ap[k];
            pe = l_ap[k + 1];
            for (; p < pe; ++p)
            {
                _uint_t c = l_ai[p];
                double lr = l_ax[2 * p], li = -l_ax[2 * p + 1];
                yr[c] -= (lr * ykr - li * yki);
                yi[c] -= (lr * yki + li * ykr);
            }
        }
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t r = rp[k];
        double s = (rs ? rs[r] : 1.0) * (dr ? dr[k] : 1.0);
        x[2 * r]     = s * yr[k];
        x[2 * r + 1] = s * yi[k];
    }
    return NICS_OK;
}

/* ============================================================================
 * Public Solve / Refine / SolveAndRefine
 * ============================================================================ */

int nics_ensure_solve_bufs(NicsLUContext *ctx)
{
    _uint_t n = ctx->n;
    size_t nn = (n ? n : 1);
    if (!ctx->solve_y)
    {
        ctx->solve_y = (_double_t *)nics_malloc(ctx, (nn + 8) * sizeof(_double_t));
        if (!ctx->solve_y) return NICS_ERR_OOM;
    }
    if ((ctx->is_complex || ctx->sn_count > 0) && !ctx->solve_z)
    {
        ctx->solve_z = (_double_t *)nics_malloc(ctx, (nn + 8) * sizeof(_double_t));
        if (!ctx->solve_z) return NICS_ERR_OOM;
    }
    if (ctx->is_complex && ctx->sn_count > 0)
    {
        if (nics_ws_ensure(&ctx->serial_ws, n, 1) != NICS_OK) return NICS_ERR_OOM;
    }
    return NICS_OK;
}

int nics_solve_base(NicsLUContext *ctx, const _double_t *b, _double_t *x)
{
    if (ctx->is_complex)
    {
        if (ctx->mf_valid && ctx->mf_dirty)
            return ctx->mf32_active
                   ? nics_cmf32_solve_raw(ctx, b, x, 0)
                   : nics_mf_solve_complex(ctx, b, x, 0);
        return nics_solve_complex(ctx, b, x);
    }
    if (ctx->mf_valid && ctx->mf_dirty)
        return ctx->mf_is_ext
               ? nics_mf_solve_real_ext(ctx, b, x, 0)
               : (ctx->mf32_active ? nics_mf32_solve_raw(ctx, b, x, 0)
                                   : nics_mf_solve_real(ctx, b, x, 0));
    if (ctx->tail_dense_valid && ctx->tail_dense_dirty)
        return nics_td_solve_raw(ctx, b, x);
    if (ctx->et_csr_valid && !ctx->mf_dirty && !ctx->tail_dense_dirty && !ctx->sn_dirty &&
        ctx->threads_created && ctx->pool_size > 1 && (ctx->nnz_l + ctx->nnz_u) >= 250000ULL)
        return nics_et_solve(ctx, b, x);
    return nics_solve_real(ctx, b, x);
}

int nics_solve_base_unit(NicsLUContext *ctx, _uint_t orig_r, _double_t *x, _double_t *unit_rhs)
{
    _uint_t n = ctx->n, k;
    int ret = nics_ensure_solve_bufs(ctx);
    if (ret != NICS_OK) return ret;

    /* Fast path for flat non-BTF CSR: skip forward L rows [0 .. step_r] */
    if (!ctx->mf_valid && !ctx->tail_dense_valid && !ctx->btf_active && ctx->use_flat_lu &&
        ctx->lu_l_ap && ctx->lu_u_ap && ctx->row_inv)
    {
        _uint_t step_r = ctx->row_inv[orig_r];
        const _uint_t * __restrict cp = ctx->col_perm;
        const _double_t * __restrict rs = ctx->row_scale;
        const _double_t * __restrict cs = ctx->col_scale;
        const _double_t * __restrict dr = ctx->dyn_rscale;
        const _uint_t * __restrict l_ap = ctx->lu_l_ap;
        const _uint_t * __restrict l_ai = ctx->lu_l_ai;
        const _double_t * __restrict l_ax = ctx->lu_l_ax;
        const _uint_t * __restrict u_ap = ctx->lu_u_ap;
        const _uint_t * __restrict u_ai = ctx->lu_u_ai;
        const _double_t * __restrict u_ax = ctx->lu_u_ax;
        const _double_t * __restrict dinv = ctx->diag_inv;
        const _int_t * __restrict row_to_sn = ctx->row_to_sn;
        const NicsSupernode *sns = ctx->sn_dirty ? ctx->sns : NULL;
        double s = (rs ? rs[orig_r] : 1.0) * (dr ? dr[step_r] : 1.0);

        if (!ctx->is_complex)
        {
            _double_t * __restrict y = ctx->solve_y;
            _double_t * __restrict ztmp = ctx->solve_z;
            memset(y, 0, (size_t)n * sizeof(_double_t));
            y[step_r] = s;
            for (k = step_r + 1U; k < n; ++k)
            {
                _uint_t p = l_ap[k], pe = l_ap[k + 1];
                double sum = 0.0;
                for (; p + 3 < pe; p += 4)
                {
                    sum -= l_ax[p]     * y[l_ai[p]]
                         + l_ax[p + 1] * y[l_ai[p + 1]]
                         + l_ax[p + 2] * y[l_ai[p + 2]]
                         + l_ax[p + 3] * y[l_ai[p + 3]];
                }
                for (; p < pe; ++p) sum -= l_ax[p] * y[l_ai[p]];
                y[k] = sum;
            }
            solve_u_range_real(0, n, y, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
            for (k = 0; k < n; ++k)
            {
                _uint_t c = cp[k];
                x[c] = (cs ? cs[c] : 1.0) * y[k];
            }
            return NICS_OK;
        }
        else
        {
            _double_t * __restrict yr = ctx->solve_y;
            _double_t * __restrict yi = ctx->solve_z;
            _double_t * __restrict ztmp = ctx->serial_ws.sn_tmp;
            memset(yr, 0, (size_t)n * sizeof(_double_t));
            memset(yi, 0, (size_t)n * sizeof(_double_t));
            yr[step_r] = s;
            for (k = step_r + 1U; k < n; ++k)
            {
                _uint_t p = l_ap[k], pe = l_ap[k + 1];
                double sr = 0.0, si = 0.0;
                for (; p < pe; ++p)
                {
                    _uint_t c = l_ai[p];
                    double lr = l_ax[2 * p], li = l_ax[2 * p + 1];
                    double yc_r = yr[c], yc_i = yi[c];
                    sr -= (lr * yc_r - li * yc_i);
                    si -= (lr * yc_i + li * yc_r);
                }
                yr[k] = sr;
                yi[k] = si;
            }
            solve_u_range_complex(0, n, yr, yi, ztmp, u_ap, u_ai, u_ax, dinv, row_to_sn, sns);
            for (k = 0; k < n; ++k)
            {
                _uint_t c = cp[k];
                double sc = cs ? cs[c] : 1.0;
                x[2 * c]     = sc * yr[k];
                x[2 * c + 1] = sc * yi[k];
            }
            return NICS_OK;
        }
    }

    if (!unit_rhs) return NICS_ERR_ARGUMENT;
    if (ctx->is_complex)
    {
        unit_rhs[2 * orig_r]     = 1.0;
        unit_rhs[2 * orig_r + 1] = 0.0;
        ret = nics_solve_base(ctx, unit_rhs, x);
        unit_rhs[2 * orig_r]     = 0.0;
    }
    else
    {
        unit_rhs[orig_r] = 1.0;
        ret = nics_solve_base(ctx, unit_rhs, x);
        unit_rhs[orig_r] = 0.0;
    }
    return ret;
}

int NicsLU_Solve(INicsLU inst, _double_t b[], _double_t x[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    double t0 = 0.0;
    int ret, wb_on;
    _double_t *dst;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!b) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    if (ctx->n == 0) return NICS_OK;

    ret = nics_ensure_solve_bufs(ctx);
    if (ret != NICS_OK) return ret;

    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();
    dst = x ? x : b;
    wb_on = nics_inc_wb_active(ctx);

    if (ctx->mf_valid && ctx->mf32_active && ctx->is_complex && ctx->mf_is_complex)
    {
        const _double_t *base_ax = nics_inc_get_base_ax(ctx);
        if (base_ax)
            ret = nics_cmf32_solve_and_refine(ctx, base_ax, b, dst, 1, 6);
        else
        {
            ret = nics_cmf32_solve_raw(ctx, b, dst, 0);
            if (ret == NICS_OK && wb_on)
                ret = nics_inc_wb_apply(ctx, dst);
        }
    }
    else if (ctx->mf_valid && !ctx->is_complex && !ctx->mf_is_ext && ctx->mf32_active && !wb_on)
    {
        const _double_t *base_ax = nics_inc_get_base_ax(ctx);
        if (base_ax)
            ret = nics_mf32_solve_and_refine(ctx, base_ax, b, dst, 1, 6);
        else
            ret = nics_mf32_solve_raw(ctx, b, dst, 0);
    }
    else if (ctx->tail_dense_valid && ctx->tail_dense_dirty && nics_td_is_fp32(ctx))
    {
        const _double_t *base_ax = nics_inc_get_base_ax(ctx);
        if (base_ax)
            ret = nics_td_solve_and_refine(ctx, base_ax, b, dst, 6);
        else
        {
            ret = nics_td_solve_raw(ctx, b, dst);
            if (ret == NICS_OK && wb_on)
                ret = nics_inc_wb_apply(ctx, dst);
        }
    }
    else
    {
        ret = nics_solve_base(ctx, b, dst);
        if (ret == NICS_OK && wb_on)
            ret = nics_inc_wb_apply(ctx, dst);
    }

    if (ret == NICS_OK)
    {
        double dt = 0.0;
        if (ctx->cfg[0] != 0.0)
        {
            dt = nics_now_sec() - t0;
            ctx->stat[2] = dt;
            if (!wb_on) nics_inc_record_solve_time(ctx, dt);
        }
        if (ctx->reuse_state)
            nics_reuse_solve_record_x(ctx, dst, dt);
    }

    return ret;
}

static const _double_t *get_csr_ax(NicsLUContext *ctx, const _double_t *ax)
{
    if (!ctx->is_column_major) return ax;
    {
        size_t i, nnz = ctx->nnz;
        if (ctx->is_complex)
        {
            for (i = 0; i < nnz; ++i)
            {
                _uint_t src = ctx->csc_to_csr[i];
                ctx->ax_work[2 * i]     = ax[2 * src];
                ctx->ax_work[2 * i + 1] = ax[2 * src + 1];
            }
        }
        else
        {
            for (i = 0; i < nnz; ++i)
                ctx->ax_work[i] = ax[ctx->csc_to_csr[i]];
        }
        return ctx->ax_work;
    }
}

int NicsLU_Refine(INicsLU inst, const _double_t ax[], const _double_t b[], _double_t x[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    _uint_t n, i;
    size_t p, elem_sz;
    int max_iter, iter = 0;
    double tol, t0 = 0.0;
    const _double_t *csr_ax;
    _double_t *r, *dx;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax || !b || !x) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    n = ctx->n;
    if (n == 0) return NICS_OK;

    elem_sz = ctx->is_complex ? 2 : 1;
    max_iter = (int)ctx->cfg[14];
    tol = ctx->cfg[15];
    if (max_iter <= 0) { ctx->stat[6] = 0.0; ctx->stat[7] = 0.0; return NICS_OK; }

    if (!ctx->refine_r)
        ctx->refine_r = (_double_t *)nics_malloc(ctx, (size_t)n * elem_sz * sizeof(_double_t));
    if (!ctx->refine_dx)
        ctx->refine_dx = (_double_t *)nics_malloc(ctx, (size_t)n * elem_sz * sizeof(_double_t));
    if (!ctx->refine_r || !ctx->refine_dx) return NICS_ERR_OOM;

    if (nics_ensure_solve_bufs(ctx) != NICS_OK) return NICS_ERR_OOM;

    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();
    csr_ax = get_csr_ax(ctx, ax);
    r = ctx->refine_r;
    dx = ctx->refine_dx;

    /* Compute reference ||b||_inf */
    double bnorm = 0.0;
    for (i = 0; i < n; ++i)
    {
        double v = ctx->is_complex ? nics_cabs(b[2 * i], b[2 * i + 1]) : fabs(b[i]);
        if (v > bnorm) bnorm = v;
    }
    if (bnorm == 0.0) bnorm = 1.0;

    for (iter = 0; iter < max_iter; ++iter)
    {
        double rnorm = 0.0, dxnorm = 0.0, xnorm = 0.0;
        /* Compute r = b - A*x in extended precision */
        if (ctx->is_complex)
        {
            for (i = 0; i < n; ++i)
            {
                long double sr = (long double)b[2 * i];
                long double si = (long double)b[2 * i + 1];
                for (p = ctx->a_ap[i]; p < ctx->a_ap[i + 1]; ++p)
                {
                    _uint_t c = ctx->a_ai[p];
                    long double ar = csr_ax[2 * p], ai = csr_ax[2 * p + 1];
                    long double xr = x[2 * c], xi = x[2 * c + 1];
                    sr -= (ar * xr - ai * xi);
                    si -= (ar * xi + ai * xr);
                }
                r[2 * i]     = (double)sr;
                r[2 * i + 1] = (double)si;
                {
                    double av = nics_cabs(r[2 * i], r[2 * i + 1]);
                    if (av > rnorm) rnorm = av;
                }
            }
            if (rnorm / bnorm <= tol) break;
            nics_solve_base(ctx, r, dx);
            if (nics_inc_wb_active(ctx)) nics_inc_wb_apply(ctx, dx);
            for (i = 0; i < n; ++i)
            {
                x[2 * i]     += dx[2 * i];
                x[2 * i + 1] += dx[2 * i + 1];
                {
                    double d = nics_cabs(dx[2 * i], dx[2 * i + 1]);
                    double xv = nics_cabs(x[2 * i], x[2 * i + 1]);
                    if (d > dxnorm) dxnorm = d;
                    if (xv > xnorm) xnorm = xv;
                }
            }
        }
        else
        {
            for (i = 0; i < n; ++i)
            {
                long double s = (long double)b[i];
                for (p = ctx->a_ap[i]; p < ctx->a_ap[i + 1]; ++p)
                {
                    _uint_t c = ctx->a_ai[p];
                    s -= (long double)csr_ax[p] * (long double)x[c];
                }
                r[i] = (double)s;
                if (fabs(r[i]) > rnorm) rnorm = fabs(r[i]);
            }
            if (rnorm / bnorm <= tol) break;
            nics_solve_base(ctx, r, dx);
            if (nics_inc_wb_active(ctx)) nics_inc_wb_apply(ctx, dx);
            for (i = 0; i < n; ++i)
            {
                x[i] += dx[i];
                if (fabs(dx[i]) > dxnorm) dxnorm = fabs(dx[i]);
                if (fabs(x[i]) > xnorm) xnorm = fabs(x[i]);
            }
        }
        if (xnorm > 0.0 && dxnorm / xnorm <= DBL_EPSILON * 4.0)
        {
            iter++;
            break;
        }
    }

    if (ctx->cfg[0] != 0.0) ctx->stat[6] = nics_now_sec() - t0;
    ctx->stat[7] = (double)iter;
    return NICS_OK;
}

int NicsLU_SolveAndRefine(INicsLU inst, const _double_t ax[], const _double_t b[], _double_t x[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    int ret;
    double t0 = 0.0;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax || !b || !x) return NICS_ERR_ARGUMENT;
    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();

    ret = NicsLU_Solve(inst, (_double_t *)b, x);
    if (ret != NICS_OK) return ret;

    ret = NicsLU_Refine(inst, ax, b, x);
    if (ctx->cfg[0] != 0.0 && ret == NICS_OK)
        ctx->stat[2] = nics_now_sec() - t0;
    return ret;
}

/* ============================================================================
 * Higham 1-norm Condition Number Estimator
 *   cond_1(A) = ||A||_1 * ||A^{-1}||_1
 * ============================================================================ */

int NicsLU_ConditionNumber(INicsLU inst, const _double_t ax[], _double_t *cond)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    _uint_t n, i;
    size_t p;
    const _double_t *csr_ax;
    double *col_sum, anorm1 = 0.0, ainv_norm1 = 0.0;
    int iter;

    if (!ctx || !cond) return NICS_ERR_INVALID_HANDLE;
    if (!ax) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    { int rc_wb = nics_inc_materialize_if_wb(ctx); if (rc_wb != NICS_OK) return rc_wb; }
    if (ctx->mf32_active) { int rc_32 = ctx->is_complex ? nics_cmf32_materialize_fp64(ctx) : nics_mf32_materialize_fp64(ctx); if (rc_32 != NICS_OK) return rc_32; }
    if (ctx->mf_valid && (ctx->mf_dirty || !ctx->lu_l_ap || !ctx->lu_u_ap)) { if (ctx->is_complex) nics_mf_sync_complex_to_flat(ctx); else if (ctx->mf_is_ext) nics_mf_sync_real_ext_to_flat(ctx); else nics_mf_sync_to_flat_lu(ctx); }
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return NICS_ERR_OOM;
    if (ctx->sn_dirty) nics_sync_sn_to_flat_u(ctx);
    n = ctx->n;
    if (n == 0) { *cond = 1.0; return NICS_OK; }

    if (nics_ensure_solve_bufs(ctx) != NICS_OK) return NICS_ERR_OOM;

    csr_ax = get_csr_ax(ctx, ax);
    col_sum = (double *)calloc((size_t)n, sizeof(double));
    if (!col_sum) return NICS_ERR_OOM;

    /* Compute exact ||A||_1 (max column sum) */
    for (i = 0; i < n; ++i)
    {
        for (p = ctx->a_ap[i]; p < ctx->a_ap[i + 1]; ++p)
        {
            _uint_t c = ctx->a_ai[p];
            double v = ctx->is_complex ? nics_cabs(csr_ax[2 * p], csr_ax[2 * p + 1]) : fabs(csr_ax[p]);
            col_sum[c] += v;
        }
    }
    for (i = 0; i < n; ++i)
        if (col_sum[i] > anorm1) anorm1 = col_sum[i];
    free(col_sum);

    if (anorm1 == 0.0) { *cond = DBL_MAX; return NICS_OK; }

    /* Higham/Hager iterative estimator for ||A^{-1}||_1 */
    {
        size_t esz = ctx->is_complex ? 2 : 1;
        _double_t *v = (_double_t *)calloc((size_t)n * esz, sizeof(_double_t));
        _double_t *x = (_double_t *)calloc((size_t)n * esz, sizeof(_double_t));
        _double_t *xi = (_double_t *)calloc((size_t)n * esz, sizeof(_double_t));
        _double_t *z = (_double_t *)calloc((size_t)n * esz, sizeof(_double_t));
        _uint_t j_prev = NICS_EMPTY;

        if (!v || !x || !xi || !z)
        {
            free(v); free(x); free(xi); free(z);
            return NICS_ERR_OOM;
        }

        for (i = 0; i < n; ++i)
            v[i * esz] = 1.0 / (double)n;

        for (iter = 0; iter < 5; ++iter)
        {
            double est = 0.0, max_z = 0.0, ztv = 0.0;
            _uint_t j_max = 0;

            if (ctx->is_complex) nics_solve_complex(ctx, v, x);
            else nics_solve_real(ctx, v, x);

            for (i = 0; i < n; ++i)
            {
                if (ctx->is_complex)
                {
                    double av = nics_cabs(x[2 * i], x[2 * i + 1]);
                    est += av;
                    if (av > 0.0) { xi[2 * i] = x[2 * i] / av; xi[2 * i + 1] = x[2 * i + 1] / av; }
                    else { xi[2 * i] = 1.0; xi[2 * i + 1] = 0.0; }
                }
                else
                {
                    est += fabs(x[i]);
                    xi[i] = (x[i] >= 0.0) ? 1.0 : -1.0;
                }
            }

            if (iter > 0 && est <= ainv_norm1) break;
            ainv_norm1 = est;

            if (ctx->is_complex) nics_solve_trans_complex(ctx, xi, z);
            else nics_solve_trans_real(ctx, xi, z);

            for (i = 0; i < n; ++i)
            {
                double az = ctx->is_complex ? nics_cabs(z[2 * i], z[2 * i + 1]) : fabs(z[i]);
                if (ctx->is_complex)
                    ztv += z[2 * i] * v[2 * i] + z[2 * i + 1] * v[2 * i + 1];
                else
                    ztv += z[i] * v[i];
                if (az > max_z) { max_z = az; j_max = i; }
            }

            if (max_z <= ztv || (iter > 0 && j_max == j_prev)) break;
            j_prev = j_max;
            memset(v, 0, (size_t)n * esz * sizeof(_double_t));
            v[j_max * esz] = 1.0;
        }

        free(v); free(x); free(xi); free(z);
    }

    *cond = anorm1 * ainv_norm1;
    if (*cond < 1.0) *cond = 1.0;
    return NICS_OK;
}

/* ============================================================================
 * Determinant (coefficient * 10^exponent)
 * ============================================================================ */

int NicsLU_Determinant(INicsLU inst, _double_t *det_coef, _double_t *det_expn)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    _uint_t n, k;
    double exp10 = 0.0;

    if (!ctx || !det_coef || !det_expn) return NICS_ERR_ARGUMENT;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    { int rc_wb = nics_inc_materialize_if_wb(ctx); if (rc_wb != NICS_OK) return rc_wb; }
    if (ctx->mf32_active) { int rc_32 = ctx->is_complex ? nics_cmf32_materialize_fp64(ctx) : nics_mf32_materialize_fp64(ctx); if (rc_32 != NICS_OK) return rc_32; }
    if (ctx->mf_valid && (ctx->mf_dirty || !ctx->lu_l_ap || !ctx->lu_u_ap)) { if (ctx->is_complex) nics_mf_sync_complex_to_flat(ctx); else if (ctx->mf_is_ext) nics_mf_sync_real_ext_to_flat(ctx); else nics_mf_sync_to_flat_lu(ctx); }
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return NICS_ERR_OOM;
    if (ctx->sn_dirty) nics_sync_sn_to_flat_u(ctx);
    n = ctx->n;
    if (n == 0)
    {
        det_coef[0] = 1.0;
        if (ctx->is_complex) det_coef[1] = 0.0;
        *det_expn = 0.0;
        return NICS_OK;
    }

    if (ctx->is_complex)
    {
        double cr = (double)ctx->perm_parity, ci = 0.0;
        for (k = 0; k < n; ++k)
        {
            _uint_t us = ctx->lu_u_ap[k];
            double ur = ctx->lu_u_ax[2 * us], ui = ctx->lu_u_ax[2 * us + 1];
            double nr, ni, mag;
            nics_cmul(cr, ci, ur, ui, &nr, &ni);
            cr = nr; ci = ni;
            if (ctx->row_scale) { double s = ctx->row_scale[ctx->row_perm[k]]; if (s > 0.0) { cr /= s; ci /= s; } }
            if (ctx->col_scale) { double s = ctx->col_scale[ctx->col_perm[k]]; if (s > 0.0) { cr /= s; ci /= s; } }
            if (ctx->dyn_rscale) { double s = ctx->dyn_rscale[k]; if (s > 0.0) { cr /= s; ci /= s; } }
            mag = nics_cabs(cr, ci);
            if (mag == 0.0) { cr = 0.0; ci = 0.0; exp10 = 0.0; break; }
            while (mag >= 10.0) { cr *= 0.1; ci *= 0.1; mag *= 0.1; exp10 += 1.0; }
            while (mag < 1.0)   { cr *= 10.0; ci *= 10.0; mag *= 10.0; exp10 -= 1.0; }
        }
        det_coef[0] = cr;
        det_coef[1] = ci;
        *det_expn = exp10;
    }
    else
    {
        double coef = (double)ctx->perm_parity;
        for (k = 0; k < n; ++k)
        {
            _uint_t us = ctx->lu_u_ap[k];
            double u = ctx->lu_u_ax[us];
            double ac;
            if (ctx->row_scale) { double s = ctx->row_scale[ctx->row_perm[k]]; if (s > 0.0) u /= s; }
            if (ctx->col_scale) { double s = ctx->col_scale[ctx->col_perm[k]]; if (s > 0.0) u /= s; }
            if (ctx->dyn_rscale) { double s = ctx->dyn_rscale[k]; if (s > 0.0) u /= s; }
            coef *= u;
            ac = fabs(coef);
            if (ac == 0.0) { coef = 0.0; exp10 = 0.0; break; }
            while (ac >= 10.0) { coef *= 0.1; ac *= 0.1; exp10 += 1.0; }
            while (ac < 1.0)   { coef *= 10.0; ac *= 10.0; exp10 -= 1.0; }
        }
        *det_coef = coef;
        *det_expn = exp10;
    }
    return NICS_OK;
}

/* ============================================================================
 * Flops, MemoryTraffic, MemoryUsage, Performance
 * ============================================================================ */

int NicsLU_Flops(INicsLU inst, int threads, _double_t fflops[], _double_t *sflops)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    int i;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    if (threads < 1) threads = 1;

    if (fflops)
    {
        if (threads == 1 || !ctx->workers)
        {
            fflops[0] = ctx->total_factor_flops;
            for (i = 1; i < threads; ++i) fflops[i] = 0.0;
        }
        else
        {
            double tot = 0.0;
            for (i = 0; i < threads; ++i)
            {
                if (i < ctx->active_threads && i < ctx->pool_size)
                    fflops[i] = ctx->workers[i].flops;
                else
                    fflops[i] = 0.0;
                tot += fflops[i];
            }
            if (tot == 0.0) fflops[0] = ctx->total_factor_flops;
        }
    }
    if (sflops) *sflops = ctx->solve_flops;
    return NICS_OK;
}

int NicsLU_MemoryTraffic(INicsLU inst, _double_t *fcomm, _double_t *scomm)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    size_t esz;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    esz = ctx->is_complex ? 16 : 8;
    if (fcomm)
    {
        /* Approximate factorization memory traffic from FLOPs and factor entries */
        *fcomm = (double)(ctx->nnz_l + ctx->nnz_u) * (double)(esz + sizeof(_uint_t)) +
                 ctx->total_factor_flops * (double)(esz / 2);
    }
    if (scomm)
    {
        *scomm = (double)(ctx->nnz_l + ctx->nnz_u) * (double)(esz + sizeof(_uint_t)) +
                 (double)ctx->n * (double)(3 * esz);
    }
    return NICS_OK;
}

int NicsLU_MemoryUsage(INicsLU inst, _size_t *memuse)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    size_t tot = 0;
    int t;
    if (!ctx || !memuse) return NICS_ERR_ARGUMENT;

    tot += sizeof(NicsLUContext);
    tot += ctx->misc_mem_bytes;
    tot += ctx->flat_alloc_bytes;
    tot += ctx->sn_alloc_bytes;
    tot += ctx->serial_ws.arena.total_bytes;
    tot += ctx->serial_ws.scratch_n * (sizeof(_double_t) * (ctx->is_complex ? 2 : 1) + 4 * sizeof(_uint_t));
    if (ctx->workers)
    {
        for (t = 0; t < ctx->pool_size; ++t)
        {
            tot += ctx->workers[t].arena.total_bytes;
            tot += ctx->workers[t].scratch_n * (sizeof(_double_t) * (ctx->is_complex ? 2 : 1) + 4 * sizeof(_uint_t));
        }
    }
    *memuse = tot;
    return NICS_OK;
}

int NicsLU_Performance(INicsLU inst, int tsync, int threads, _double_t perf[4])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    double tot_fl, crit_fl, max_sp, sp, sync_cost, wait_ratio, sync_ratio;
    if (!ctx || !perf) return NICS_ERR_ARGUMENT;
    if (!ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    if (threads < 1) threads = 1;

    tot_fl = (ctx->total_factor_flops > 1.0) ? ctx->total_factor_flops : 1.0;
    crit_fl = (double)(ctx->num_levels ? ctx->num_levels : 1) * (tot_fl / (double)(ctx->n ? ctx->n : 1));
    if (crit_fl > tot_fl) crit_fl = tot_fl;

    max_sp = tot_fl / crit_fl;
    sync_cost = (double)(tsync > 0 ? tsync : 0) * (double)(ctx->num_levels ? ctx->num_levels : 1);
    sp = tot_fl / (crit_fl + (tot_fl - crit_fl) / (double)threads + sync_cost);
    if (sp > (double)threads) sp = (double)threads;
    if (sp < 1.0) sp = 1.0;

    wait_ratio = 1.0 - sp / (double)threads;
    if (wait_ratio < 0.0) wait_ratio = 0.0;
    sync_ratio = sync_cost / (tot_fl + sync_cost);

    perf[0] = max_sp;
    perf[1] = sp;
    perf[2] = wait_ratio;
    perf[3] = sync_ratio;
    return NICS_OK;
}

/* ============================================================================
 * GetFactors & DrawFactors
 * ============================================================================ */

typedef struct FactorEntry { _uint_t idx; double re; double im; } FactorEntry;

static int cmp_factor_entry(const void *a, const void *b)
{
    _uint_t x = ((const FactorEntry *)a)->idx;
    _uint_t y = ((const FactorEntry *)b)->idx;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

int NicsLU_GetFactors(
    INicsLU inst,
    _double_t lx[],
    _uint_t li[],
    _size_t lp[],
    _double_t ux[],
    _uint_t ui[],
    _size_t up[],
    _bool_t sort,
    _uint_t row_perm[],
    _uint_t col_perm[],
    _double_t row_scale[],
    _double_t col_scale[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    _uint_t n, k;
    size_t lpos = 0, upos = 0;
    FactorEntry *tmp = NULL;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    { int rc_wb = nics_inc_materialize_if_wb(ctx); if (rc_wb != NICS_OK) return rc_wb; }
    if (ctx->mf32_active) { int rc_32 = ctx->is_complex ? nics_cmf32_materialize_fp64(ctx) : nics_mf32_materialize_fp64(ctx); if (rc_32 != NICS_OK) return rc_32; }
    if (ctx->mf_valid && (ctx->mf_dirty || !ctx->lu_l_ap || !ctx->lu_u_ap)) { if (ctx->is_complex) nics_mf_sync_complex_to_flat(ctx); else if (ctx->mf_is_ext) nics_mf_sync_real_ext_to_flat(ctx); else nics_mf_sync_to_flat_lu(ctx); }
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return NICS_ERR_OOM;
    if (ctx->sn_dirty) nics_sync_sn_to_flat_u(ctx);
    n = ctx->n;

    if (sort && n > 0)
    {
        tmp = (FactorEntry *)malloc((size_t)n * sizeof(FactorEntry));
        if (!tmp) return NICS_ERR_OOM;
    }

    if (lp && li && lx)
    {
        lp[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t s = ctx->lu_l_ap[k], e = ctx->lu_l_ap[k + 1], len = e - s, q;
            if (sort && len > 0)
            {
                for (q = 0; q < len; ++q)
                {
                    tmp[q].idx = ctx->lu_l_ai[s + q];
                    if (ctx->is_complex)
                    {
                        tmp[q].re = ctx->lu_l_ax[2 * (s + q)];
                        tmp[q].im = ctx->lu_l_ax[2 * (s + q) + 1];
                    }
                    else
                    {
                        tmp[q].re = ctx->lu_l_ax[s + q];
                        tmp[q].im = 0.0;
                    }
                }
                qsort(tmp, len, sizeof(FactorEntry), cmp_factor_entry);
                for (q = 0; q < len; ++q)
                {
                    li[lpos] = tmp[q].idx;
                    if (ctx->is_complex) { lx[2 * lpos] = tmp[q].re; lx[2 * lpos + 1] = tmp[q].im; }
                    else lx[lpos] = tmp[q].re;
                    lpos++;
                }
            }
            else if (len > 0)
            {
                size_t esz = ctx->is_complex ? 2 : 1;
                memcpy(li + lpos, ctx->lu_l_ai + s, (size_t)len * sizeof(_uint_t));
                memcpy(lx + lpos * esz, ctx->lu_l_ax + (size_t)s * esz, (size_t)len * esz * sizeof(_double_t));
                lpos += len;
            }
            /* Unit diagonal of L */
            li[lpos] = k;
            if (ctx->is_complex) { lx[2 * lpos] = 1.0; lx[2 * lpos + 1] = 0.0; }
            else lx[lpos] = 1.0;
            lpos++;
            lp[k + 1] = lpos;
        }
    }

    if (up && ui && ux)
    {
        up[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t s = ctx->lu_u_ap[k], e = ctx->lu_u_ap[k + 1], len = e - s, q;
            if (sort && len > 0)
            {
                for (q = 0; q < len; ++q)
                {
                    tmp[q].idx = ctx->lu_u_ai[s + q];
                    if (ctx->is_complex)
                    {
                        tmp[q].re = ctx->lu_u_ax[2 * (s + q)];
                        tmp[q].im = ctx->lu_u_ax[2 * (s + q) + 1];
                    }
                    else
                    {
                        tmp[q].re = ctx->lu_u_ax[s + q];
                        tmp[q].im = 0.0;
                    }
                }
                qsort(tmp, len, sizeof(FactorEntry), cmp_factor_entry);
                for (q = 0; q < len; ++q)
                {
                    ui[upos] = tmp[q].idx;
                    if (ctx->is_complex) { ux[2 * upos] = tmp[q].re; ux[2 * upos + 1] = tmp[q].im; }
                    else ux[upos] = tmp[q].re;
                    upos++;
                }
            }
            else if (len > 0)
            {
                size_t esz = ctx->is_complex ? 2 : 1;
                memcpy(ui + upos, ctx->lu_u_ai + s, (size_t)len * sizeof(_uint_t));
                memcpy(ux + upos * esz, ctx->lu_u_ax + (size_t)s * esz, (size_t)len * esz * sizeof(_double_t));
                upos += len;
            }
            up[k + 1] = upos;
        }
    }

    free(tmp);

    if (row_perm && n > 0) memcpy(row_perm, ctx->row_perm, (size_t)n * sizeof(_uint_t));
    if (col_perm && n > 0) memcpy(col_perm, ctx->col_perm, (size_t)n * sizeof(_uint_t));
    if (row_scale && n > 0)
    {
        for (k = 0; k < n; ++k)
        {
            double s = ctx->row_scale ? ctx->row_scale[k] : 1.0;
            if (ctx->dyn_rscale) s *= ctx->dyn_rscale[ctx->row_inv[k]];
            row_scale[k] = s;
        }
    }
    if (col_scale && n > 0)
    {
        for (k = 0; k < n; ++k)
            col_scale[k] = ctx->col_scale ? ctx->col_scale[k] : 1.0;
    }

    return NICS_OK;
}

int NicsLU_DrawFactors(INicsLU inst, const char file[], int size)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    _uint_t n, k, *ap, *ai;
    size_t tot, pos = 0;
    int ret;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!file) return NICS_ERR_ARGUMENT;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    if (ctx->mf32_active) { int rc_32 = ctx->is_complex ? nics_cmf32_materialize_fp64(ctx) : nics_mf32_materialize_fp64(ctx); if (rc_32 != NICS_OK) return rc_32; }
    if (ctx->mf_valid && (ctx->mf_dirty || !ctx->lu_l_ap || !ctx->lu_u_ap)) { if (ctx->is_complex) nics_mf_sync_complex_to_flat(ctx); else if (ctx->mf_is_ext) nics_mf_sync_real_ext_to_flat(ctx); else nics_mf_sync_to_flat_lu(ctx); }
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return NICS_ERR_OOM;
    n = ctx->n;
    tot = (size_t)ctx->lu_l_ap[n] + (size_t)ctx->lu_u_ap[n]; /* L strict + U (with diag) */

    ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    ai = (_uint_t *)malloc((tot ? tot : 1) * sizeof(_uint_t));
    if (!ap || !ai) { free(ap); free(ai); return NICS_ERR_OOM; }

    ap[0] = 0;
    for (k = 0; k < n; ++k)
    {
        _uint_t ls = ctx->lu_l_ap[k], le = ctx->lu_l_ap[k + 1], ll = le - ls;
        _uint_t us = ctx->lu_u_ap[k], ue = ctx->lu_u_ap[k + 1], ul = ue - us;
        if (ll > 0) { memcpy(ai + pos, ctx->lu_l_ai + ls, (size_t)ll * sizeof(_uint_t)); pos += ll; }
        if (ul > 0) { memcpy(ai + pos, ctx->lu_u_ai + us, (size_t)ul * sizeof(_uint_t)); pos += ul; }
        ap[k + 1] = (_uint_t)pos;
    }

    ret = SparseDraw(n, ai, ap, file, size);
    free(ap);
    free(ai);
    return ret;
}
