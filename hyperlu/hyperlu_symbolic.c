/*
 * nicslu_symbolic.c
 *
 * CSC->CSR index map, reordered matrix B pattern, elimination tree & level sets,
 * refactorization dependency DAG, permutation parity, and flat LU factor packing.
 */

#include "hyperlu_internal.h"

int nics_build_csc_to_csr_map(
    _uint_t n,
    const _uint_t *csc_ap,
    const _uint_t *csc_ai,
    _uint_t **out_csr_ap,
    _uint_t **out_csr_ai,
    _uint_t **out_csc_to_csr)
{
    _uint_t c, r;
    size_t p, nnz;
    _uint_t *cnt, *csr_ap, *csr_ai, *map;

    if (n == 0)
    {
        csr_ap = (_uint_t *)calloc(1, sizeof(_uint_t));
        csr_ai = (_uint_t *)calloc(1, sizeof(_uint_t));
        map    = (_uint_t *)calloc(1, sizeof(_uint_t));
        if (!csr_ap || !csr_ai || !map)
        {
            free(csr_ap); free(csr_ai); free(map);
            return NICS_ERR_OOM;
        }
        *out_csr_ap = csr_ap;
        *out_csr_ai = csr_ai;
        *out_csc_to_csr = map;
        return NICS_OK;
    }

    nnz = csc_ap[n];
    cnt    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    csr_ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    csr_ai = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    map    = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    if (!cnt || !csr_ap || !csr_ai || !map)
    {
        free(cnt); free(csr_ap); free(csr_ai); free(map);
        return NICS_ERR_OOM;
    }

    for (p = 0; p < nnz; ++p) cnt[csc_ai[p]]++;
    csr_ap[0] = 0;
    for (r = 0; r < n; ++r)
    {
        csr_ap[r + 1] = csr_ap[r] + cnt[r];
        cnt[r] = csr_ap[r];
    }

    for (c = 0; c < n; ++c)
    {
        for (p = csc_ap[c]; p < csc_ap[c + 1]; ++p)
        {
            _uint_t row = csc_ai[p];
            _uint_t dst = cnt[row]++;
            csr_ai[dst] = c;
            map[dst] = (_uint_t)p; /* CSR position dst pulls value from CSC position p */
        }
    }

    free(cnt);
    *out_csr_ap = csr_ap;
    *out_csr_ai = csr_ai;
    *out_csc_to_csr = map;
    return NICS_OK;
}

int nics_build_reordered_b(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    size_t p, pos = 0, fpos = 0;

    nics_free(ctx, ctx->b_ap, ((size_t)n + 1) * sizeof(_uint_t));
    nics_free(ctx, ctx->b_ai, (ctx->nnz ? ctx->nnz : 1) * sizeof(_uint_t));
    nics_free(ctx, ctx->b_map, (ctx->nnz ? ctx->nnz : 1) * sizeof(size_t));

    free(ctx->btf_f_ap);   ctx->btf_f_ap = NULL;
    free(ctx->btf_f_ai);   ctx->btf_f_ai = NULL;
    free(ctx->btf_f_step); ctx->btf_f_step = NULL;
    free(ctx->btf_f_map);  ctx->btf_f_map = NULL;
    free(ctx->btf_f_ax);   ctx->btf_f_ax = NULL;
    ctx->btf_f_nnz = 0;
    ctx->btf_has_f = 0;

    ctx->b_ap  = (_uint_t *)nics_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    ctx->b_ai  = (_uint_t *)nics_malloc(ctx, (ctx->nnz ? ctx->nnz : 1) * sizeof(_uint_t));
    ctx->b_map = (size_t *)nics_malloc(ctx, (ctx->nnz ? ctx->nnz : 1) * sizeof(size_t));
    if (!ctx->b_ap || !ctx->b_ai || !ctx->b_map) return NICS_ERR_OOM;

    if (ctx->btf_active && ctx->btf_blk_of)
    {
        size_t f_cnt = 0;
        const _uint_t *blk_of = ctx->btf_blk_of;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            _uint_t myb = blk_of[ctx->col_perm[k]];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                if (blk_of[ctx->a_ai[p]] != myb) f_cnt++;
            }
        }
        ctx->btf_f_nnz = f_cnt;
        ctx->btf_has_f = (f_cnt > 0);
        if (f_cnt > 0)
        {
            size_t esz = ctx->is_complex ? 2 : 1;
            ctx->btf_f_ap   = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
            ctx->btf_f_ai   = (_uint_t *)malloc(f_cnt * sizeof(_uint_t));
            ctx->btf_f_step = (_uint_t *)malloc(f_cnt * sizeof(_uint_t));
            ctx->btf_f_map  = (size_t *)malloc(f_cnt * sizeof(size_t));
            ctx->btf_f_ax   = (_double_t *)calloc(f_cnt * esz, sizeof(_double_t));
            if (!ctx->btf_f_ap || !ctx->btf_f_ai || !ctx->btf_f_step || !ctx->btf_f_map || !ctx->btf_f_ax)
                return NICS_ERR_OOM;
            ctx->btf_f_ap[0] = 0;
        }
        ctx->b_ap[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            _uint_t myb = blk_of[ctx->col_perm[k]];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                _uint_t c = ctx->a_ai[p];
                if (blk_of[c] == myb)
                {
                    ctx->b_ai[pos] = c;
                    ctx->b_map[pos] = p;
                    pos++;
                }
                else
                {
                    ctx->btf_f_ai[fpos] = c;
                    ctx->btf_f_step[fpos] = ctx->col_inv[c];
                    ctx->btf_f_map[fpos] = p;
                    fpos++;
                }
            }
            ctx->b_ap[k + 1] = (_uint_t)pos;
            if (ctx->btf_f_ap) ctx->btf_f_ap[k + 1] = (_uint_t)fpos;
        }
    }
    else
    {
        ctx->b_ap[0] = 0;
        for (k = 0; k < n; ++k)
        {
            _uint_t r = ctx->row_perm[k];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                /* Store original column index c; dynamic pivoting maps c -> step! */
                ctx->b_ai[pos] = ctx->a_ai[p];
                ctx->b_map[pos] = p;
                pos++;
            }
            ctx->b_ap[k + 1] = (_uint_t)pos;
        }
    }
    return NICS_OK;
}

static _uint_t sym_uf_find(_uint_t *anc, _uint_t x)
{
    _uint_t r = x;
    while (anc[r] != r) r = anc[r];
    while (anc[x] != r)
    {
        _uint_t nxt = anc[x];
        anc[x] = r;
        x = nxt;
    }
    return r;
}

/* Build elimination tree and BFS/topological level sets from symmetrized graph */
int nics_build_etree_and_levels(NicsLUContext *ctx, _uint_t *sym_ap, _uint_t *sym_ai)
{
    _uint_t n = ctx->n, k;
    size_t p;
    _uint_t *anc, *level_cnt, *pos, *col_inv_ord;
    _uint_t max_lvl = 0;

    if (n == 0)
    {
        ctx->num_levels = 0;
        ctx->stat[5] = 0.0;
        return NICS_OK;
    }

    nics_free(ctx, ctx->etree, (size_t)n * sizeof(_uint_t));
    nics_free(ctx, ctx->row_level, (size_t)n * sizeof(_uint_t));
    nics_free(ctx, ctx->level_ptr, ((size_t)n + 1) * sizeof(_uint_t));
    nics_free(ctx, ctx->level_rows, (size_t)n * sizeof(_uint_t));

    ctx->etree      = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_level  = (_uint_t *)nics_calloc(ctx, (size_t)n, sizeof(_uint_t));
    ctx->level_ptr  = (_uint_t *)nics_calloc(ctx, (size_t)n + 1, sizeof(_uint_t));
    ctx->level_rows = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    anc             = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    col_inv_ord     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!ctx->etree || !ctx->row_level || !ctx->level_ptr || !ctx->level_rows ||
        !anc || !col_inv_ord)
    {
        free(anc); free(col_inv_ord);
        return NICS_ERR_OOM;
    }

    /* Map original vertex -> elimination step k using initial col_perm */
    for (k = 0; k < n; ++k)
    {
        col_inv_ord[ctx->col_perm[k]] = k;
        ctx->etree[k] = NICS_EMPTY;
        anc[k] = k;
    }

    /* Build exact etree of symmetric graph in step order */
    for (k = 0; k < n; ++k)
    {
        _uint_t orig = ctx->col_perm[k];
        if (sym_ap && sym_ai)
        {
            for (p = sym_ap[orig]; p < sym_ap[orig + 1]; ++p)
            {
                _uint_t j = col_inv_ord[sym_ai[p]];
                if (j < k)
                {
                    _uint_t root = sym_uf_find(anc, j);
                    if (root != k)
                    {
                        ctx->etree[root] = k;
                        anc[root] = k;
                    }
                }
            }
        }
        else if (ctx->btf_active && ctx->b_ap && ctx->b_ai)
        {
            for (p = ctx->b_ap[k]; p < ctx->b_ap[k + 1]; ++p)
            {
                _uint_t j = col_inv_ord[ctx->b_ai[p]];
                if (j < k)
                {
                    _uint_t root = sym_uf_find(anc, j);
                    if (root != k)
                    {
                        ctx->etree[root] = k;
                        anc[root] = k;
                    }
                }
            }
        }
        else
        {
            _uint_t r = ctx->row_perm[k];
            for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
            {
                _uint_t j = col_inv_ord[ctx->a_ai[p]];
                if (j < k)
                {
                    _uint_t root = sym_uf_find(anc, j);
                    if (root != k)
                    {
                        ctx->etree[root] = k;
                        anc[root] = k;
                    }
                }
            }
        }
    }

    /* Topological levels from etree (level[k] = 1 + max level[child], 0 for leaves) */
    for (k = 0; k < n; ++k)
    {
        _uint_t par = ctx->etree[k];
        if (ctx->row_level[k] > max_lvl) max_lvl = ctx->row_level[k];
        if (par != NICS_EMPTY && par > k)
        {
            if (ctx->row_level[k] + 1 > ctx->row_level[par])
                ctx->row_level[par] = ctx->row_level[k] + 1;
        }
    }
    ctx->num_levels = max_lvl + 1;
    ctx->stat[5] = (double)(max_lvl + 1);

    level_cnt = (_uint_t *)calloc((size_t)ctx->num_levels + 1, sizeof(_uint_t));
    pos       = (_uint_t *)malloc((size_t)ctx->num_levels * sizeof(_uint_t));
    if (!level_cnt || !pos)
    {
        free(anc); free(col_inv_ord); free(level_cnt); free(pos);
        return NICS_ERR_OOM;
    }

    for (k = 0; k < n; ++k) level_cnt[ctx->row_level[k]]++;
    ctx->level_ptr[0] = 0;
    for (k = 0; k < ctx->num_levels; ++k)
    {
        ctx->level_ptr[k + 1] = ctx->level_ptr[k] + level_cnt[k];
        pos[k] = ctx->level_ptr[k];
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t lv = ctx->row_level[k];
        ctx->level_rows[pos[lv]++] = k;
    }

    free(anc);
    free(col_inv_ord);
    free(level_cnt);
    free(pos);
    return NICS_OK;
}

/* Build exact minimal DAG level sets from completed L pattern for Cluster+Pipeline ReFactorize */
int nics_build_refactor_deps(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    _uint_t *level, *pos;
    _uint_t max_lvl = 0;

    if (n == 0) { ctx->has_sym_deps = 1; return NICS_OK; }

    level = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!level) return NICS_ERR_OOM;

    /* Use actual L[k, *] dependencies (exact minimal DAG levels for ReFactorize!) */
    if (ctx->use_flat_lu)
    {
        const _uint_t * __restrict l_ap = ctx->lu_l_ap;
        const _uint_t * __restrict l_ai = ctx->lu_l_ai;
        for (k = 0; k < n; ++k)
        {
            _uint_t p = l_ap[k], pe = l_ap[k + 1];
            _uint_t max_pred = 0;
            int has_pred = 0;
            for (; p < pe; ++p)
            {
                _uint_t j = l_ai[p];
                if (j < k)
                {
                    _uint_t lj = level[j] + 1;
                    if (lj > max_pred) { max_pred = lj; has_pred = 1; }
                }
            }
            level[k] = has_pred ? max_pred : 0;
            if (level[k] > max_lvl) max_lvl = level[k];
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t q, ll = ctx->rows[k].l_len;
            const _uint_t *li = ctx->rows[k].l_idx;
            _uint_t max_pred = 0;
            int has_pred = 0;
            for (q = 0; q < ll; ++q)
            {
                _uint_t j = li[q];
                if (j < k)
                {
                    _uint_t lj = level[j] + 1;
                    if (lj > max_pred) { max_pred = lj; has_pred = 1; }
                }
            }
            level[k] = has_pred ? max_pred : 0;
            if (level[k] > max_lvl) max_lvl = level[k];
        }
    }

    ctx->num_levels = max_lvl + 1;
    memcpy(ctx->row_level, level, (size_t)n * sizeof(_uint_t));
    memset(ctx->level_ptr, 0, ((size_t)ctx->num_levels + 1) * sizeof(_uint_t));
    for (k = 0; k < n; ++k) ctx->level_ptr[level[k] + 1]++;
    for (k = 0; k < ctx->num_levels; ++k) ctx->level_ptr[k + 1] += ctx->level_ptr[k];
    pos = (_uint_t *)malloc((size_t)ctx->num_levels * sizeof(_uint_t));
    if (pos)
    {
        memcpy(pos, ctx->level_ptr, (size_t)ctx->num_levels * sizeof(_uint_t));
        for (k = 0; k < n; ++k) ctx->level_rows[pos[level[k]]++] = k;
        free(pos);
    }

    free(level);
    ctx->has_sym_deps = 1;
    return NICS_OK;
}

static int perm_parity(_uint_t n, const _uint_t *p)
{
    _uint_t i, *vis;
    int parity = 1;
    if (n == 0 || !p) return 1;
    vis = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!vis) return 1;
    for (i = 0; i < n; ++i)
    {
        if (!vis[i])
        {
            _uint_t cur = i, len = 0;
            while (!vis[cur])
            {
                vis[cur] = 1;
                cur = p[cur];
                len++;
            }
            if ((len & 1) == 0) parity = -parity;
        }
    }
    free(vis);
    return parity;
}

void nics_compute_parity(NicsLUContext *ctx)
{
    int pr = perm_parity(ctx->n, ctx->row_perm);
    int pc = perm_parity(ctx->n, ctx->col_perm);
    ctx->perm_parity = pr * pc;
}

void nics_reset_factors(NicsLUContext *ctx)
{
    int t;
    nics_arena_reset(&ctx->serial_ws.arena);
    if (ctx->workers)
    {
        for (t = 0; t < ctx->pool_size; ++t)
            nics_arena_reset(&ctx->workers[t].arena);
    }
    if (ctx->rows && ctx->n > 0)
    {
        memset(ctx->rows, 0, (size_t)ctx->n * sizeof(NicsRowFactor));
    }
    nics_free_supernodes(ctx);
    nics_inc_invalidate_pattern(ctx);
    ctx->use_flat_lu = 0;
    ctx->has_sym_deps = 0;
    ctx->sym_lu_exact_sym = 0;
    ctx->factor_mem_bytes = 0;
    ctx->det_valid = 0;
    ctx->cond_buf_valid = 0;
    ctx->mf32_active = 0;
    ctx->mf32_disabled = 0;
    ctx->mf32_verified = 0;
}

/*
 * Pack per-row L and U (with U column indices converted from original col -> final pivot step!)
 * into contiguous flat CSR arrays for blazingly fast cache-friendly ReFactorize & Solve.
 */
static void sort_csr_pair_real_range(_uint_t *idx, _double_t *val, _int_t lo, _int_t hi)
{
    while (hi - lo > 16)
    {
        _uint_t piv = idx[lo + ((hi - lo) >> 1)];
        _int_t i = lo, j = hi;
        while (i <= j)
        {
            while (idx[i] < piv) i++;
            while (idx[j] > piv) j--;
            if (i <= j)
            {
                _uint_t ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                double  tv = val[i]; val[i] = val[j]; val[j] = tv;
                i++; j--;
            }
        }
        if (j - lo < hi - i) { if (lo < j) sort_csr_pair_real_range(idx, val, lo, j); lo = i; }
        else                 { if (i < hi) sort_csr_pair_real_range(idx, val, i, hi); hi = j; }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t ti = idx[i]; double tv = val[i]; _int_t j = i;
        while (j > lo && idx[j - 1] > ti) { idx[j] = idx[j - 1]; val[j] = val[j - 1]; j--; }
        idx[j] = ti; val[j] = tv;
    }
}

static void sort_csr_pair_real(_uint_t *idx, _double_t *val, _int_t len)
{
    if (len > 1) sort_csr_pair_real_range(idx, val, 0, len - 1);
}

static void sort_csr_pair_cplx_range(_uint_t *idx, _double_t *val, _int_t lo, _int_t hi)
{
    while (hi - lo > 16)
    {
        _uint_t piv = idx[lo + ((hi - lo) >> 1)];
        _int_t i = lo, j = hi;
        while (i <= j)
        {
            while (idx[i] < piv) i++;
            while (idx[j] > piv) j--;
            if (i <= j)
            {
                _uint_t ti = idx[i]; idx[i] = idx[j]; idx[j] = ti;
                double vr = val[2 * i], vi = val[2 * i + 1];
                val[2 * i] = val[2 * j]; val[2 * i + 1] = val[2 * j + 1];
                val[2 * j] = vr; val[2 * j + 1] = vi;
                i++; j--;
            }
        }
        if (j - lo < hi - i) { if (lo < j) sort_csr_pair_cplx_range(idx, val, lo, j); lo = i; }
        else                 { if (i < hi) sort_csr_pair_cplx_range(idx, val, i, hi); hi = j; }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t ti = idx[i]; double vr = val[2 * i], vi = val[2 * i + 1]; _int_t j = i;
        while (j > lo && idx[j - 1] > ti)
        {
            idx[j] = idx[j - 1];
            val[2 * j] = val[2 * (j - 1)]; val[2 * j + 1] = val[2 * (j - 1) + 1];
            j--;
        }
        idx[j] = ti; val[2 * j] = vr; val[2 * j + 1] = vi;
    }
}

static void sort_csr_pair_cplx(_uint_t *idx, _double_t *val, _int_t len)
{
    if (len > 1) sort_csr_pair_cplx_range(idx, val, 0, len - 1);
}

int nics_flatten_factors(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    size_t l_nnz = 0, u_nnz = 0, l_pos = 0, u_pos = 0;
    size_t elem_sz = ctx->is_complex ? 2 : 1;
    size_t need_l_bytes, need_u_bytes;

    for (k = 0; k < n; ++k)
    {
        l_nnz += ctx->rows[k].l_len;
        u_nnz += ctx->rows[k].u_len;
    }

    if (!ctx->lu_l_ap) ctx->lu_l_ap = (_uint_t *)nics_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    if (!ctx->lu_u_ap) ctx->lu_u_ap = (_uint_t *)nics_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
    if (!ctx->lu_l_ap || !ctx->lu_u_ap) return NICS_ERR_OOM;

    if (l_nnz > ctx->flat_l_cap || !ctx->lu_l_ai || !ctx->lu_l_ax)
    {
        size_t ncap = (size_t)((double)(l_nnz ? l_nnz : 1) * 1.15) + 16;
        free(ctx->lu_l_ai);
        free(ctx->lu_l_ax);
        ctx->lu_l_ai = (_uint_t *)malloc(ncap * sizeof(_uint_t));
        ctx->lu_l_ax = (_double_t *)malloc(ncap * elem_sz * sizeof(_double_t));
        if (!ctx->lu_l_ai || !ctx->lu_l_ax) return NICS_ERR_OOM;
        ctx->flat_l_cap = ncap;
    }
    if (u_nnz > ctx->flat_u_cap || !ctx->lu_u_ai || !ctx->lu_u_ax)
    {
        size_t ncap = (size_t)((double)(u_nnz ? u_nnz : 1) * 1.15) + 16;
        free(ctx->lu_u_ai);
        free(ctx->lu_u_ax);
        ctx->lu_u_ai = (_uint_t *)malloc(ncap * sizeof(_uint_t));
        ctx->lu_u_ax = (_double_t *)malloc(ncap * elem_sz * sizeof(_double_t));
        if (!ctx->lu_u_ai || !ctx->lu_u_ax) return NICS_ERR_OOM;
        ctx->flat_u_cap = ncap;
    }

    ctx->lu_l_ap[0] = 0;
    ctx->lu_u_ap[0] = 0;

    for (k = 0; k < n; ++k)
    {
        NicsRowFactor *rf = &ctx->rows[k];
        _uint_t q;

        if (rf->l_len > 0)
        {
            memcpy(ctx->lu_l_ai + l_pos, rf->l_idx, (size_t)rf->l_len * sizeof(_uint_t));
            memcpy(ctx->lu_l_ax + l_pos * elem_sz, rf->l_val, (size_t)rf->l_len * elem_sz * sizeof(_double_t));
            l_pos += rf->l_len;
        }
        ctx->lu_l_ap[k + 1] = (_uint_t)l_pos;

        /* U slot 0 is diagonal (step k) */
        ctx->lu_u_ai[u_pos] = k;
        if (ctx->is_complex)
        {
            ctx->lu_u_ax[2 * u_pos]     = rf->u_val[0];
            ctx->lu_u_ax[2 * u_pos + 1] = rf->u_val[1];
        }
        else
        {
            ctx->lu_u_ax[u_pos] = rf->u_val[0];
        }
        u_pos++;

        /* U off-diagonal entries: translate original col -> final pivot step */
        for (q = 1; q < rf->u_len; ++q)
        {
            _uint_t orig_c = rf->u_idx[q];
            _uint_t step_c = ctx->col_to_step[orig_c];
            ctx->lu_u_ai[u_pos] = step_c;
            if (ctx->is_complex)
            {
                ctx->lu_u_ax[2 * u_pos]     = rf->u_val[2 * q];
                ctx->lu_u_ax[2 * u_pos + 1] = rf->u_val[2 * q + 1];
            }
            else
            {
                ctx->lu_u_ax[u_pos] = rf->u_val[q];
            }
            u_pos++;
        }
        ctx->lu_u_ap[k + 1] = (_uint_t)u_pos;
    }

    need_l_bytes = ctx->flat_l_cap * (sizeof(_uint_t) + elem_sz * sizeof(_double_t));
    need_u_bytes = ctx->flat_u_cap * (sizeof(_uint_t) + elem_sz * sizeof(_double_t));
    ctx->flat_alloc_bytes = need_l_bytes + need_u_bytes;
    ctx->nnz_l = l_nnz + n; /* includes unit diagonal */
    ctx->nnz_u = u_nnz;     /* includes diagonal */
    ctx->use_flat_lu = 1;

    /* Update col_perm to match final dynamic pivot order */
    memcpy(ctx->col_perm, ctx->piv_col, (size_t)n * sizeof(_uint_t));
    memcpy(ctx->col_inv, ctx->col_to_step, (size_t)n * sizeof(_uint_t));
    nics_compute_parity(ctx);
    nics_btf_update_f_steps(ctx);

    /* Sort each row of L and off-diagonal U in ascending step order */
    if (n > 0)
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t ls = ctx->lu_l_ap[k], le = ctx->lu_l_ap[k + 1];
            _uint_t us = ctx->lu_u_ap[k] + 1, ue = ctx->lu_u_ap[k + 1];
            if (ctx->is_complex)
            {
                if (le > ls + 1) sort_csr_pair_cplx(ctx->lu_l_ai + ls, ctx->lu_l_ax + 2 * ls, (_int_t)(le - ls));
                if (ue > us + 1) sort_csr_pair_cplx(ctx->lu_u_ai + us, ctx->lu_u_ax + 2 * us, (_int_t)(ue - us));
            }
            else
            {
                if (le > ls + 1) sort_csr_pair_real(ctx->lu_l_ai + ls, ctx->lu_l_ax + ls, (_int_t)(le - ls));
                if (ue > us + 1) sort_csr_pair_real(ctx->lu_u_ai + us, ctx->lu_u_ax + us, (_int_t)(ue - us));
            }
        }
    }

    /* Build supernodes automatically for both real and complex matrices */
    nics_build_supernodes(ctx);

    return NICS_OK;
}

void nics_free_supernodes(NicsLUContext *ctx)
{
    _uint_t i;
    if (ctx->sns)
    {
        for (i = 0; i < ctx->sn_count; ++i)
        {
            free(ctx->sns[i].cols);
            free(ctx->sns[i].tri);
            free(ctx->sns[i].u_panel);
        }
        free(ctx->sns);
        ctx->sns = NULL;
    }
    free(ctx->row_to_sn);
    ctx->row_to_sn = NULL;
    ctx->sn_count = 0;
    ctx->sn_dirty = 0;
    ctx->sn_alloc_bytes = 0;
    if (ctx->mf_is_complex)
        nics_mf_free_complex(ctx);
    else if (ctx->mf_is_ext)
        nics_mf_free_real_ext(ctx);
    else
        nics_mf_free(ctx);
    ctx->mf_is_complex = 0;
    ctx->mf_is_ext = 0;
    nics_td_free(ctx);
    nics_et_free(ctx);
    nics_cdt_free(ctx);
}

int nics_build_supernodes(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k, s0, s1;
    _uint_t cap = 64, cnt = 0;
    const _uint_t min_bs = 4; /* adaptive threshold: >=4 rows enables AVX2+FMA panel kernel */
    size_t tot_bytes = 0;
    size_t esz = ctx->is_complex ? 2 : 1;

    nics_free_supernodes(ctx);
    if (n == 0 || !ctx->use_flat_lu) return NICS_OK;

    /* Precompute step-indexed column array for zero-indirection ReFactorize scatter */
    if (ctx->b_ap && ctx->b_ai && ctx->col_to_step)
    {
        size_t bnz = (size_t)ctx->b_ap[n];
        free(ctx->b_step);
        ctx->b_step = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
        if (ctx->b_step)
        {
            size_t p;
            for (p = 0; p < bnz; ++p)
                ctx->b_step[p] = ctx->col_to_step[ctx->b_ai[p]];
        }
    }

    ctx->row_to_sn = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    ctx->sns = (NicsSupernode *)malloc((size_t)cap * sizeof(NicsSupernode));
    if (!ctx->row_to_sn || !ctx->sns)
    {
        nics_free_supernodes(ctx);
        return NICS_ERR_OOM;
    }
    for (k = 0; k < n; ++k) ctx->row_to_sn[k] = -1;

    s0 = 0;
    while (s0 < n)
    {
        s1 = s0 + 1;
        while (s1 < n)
        {
            _uint_t a_s = ctx->lu_u_ap[s1 - 1], a_e = ctx->lu_u_ap[s1], a_l = a_e - a_s;
            _uint_t b_s = ctx->lu_u_ap[s1],     b_e = ctx->lu_u_ap[s1 + 1], b_l = b_e - b_s;
            _uint_t q;
            int match = (a_l == b_l + 1) && (b_l >= 1) && (ctx->lu_u_ai[a_s + 1] == s1);
            if (match)
            {
                for (q = 0; q < b_l; ++q)
                {
                    if (ctx->lu_u_ai[a_s + 1 + q] != ctx->lu_u_ai[b_s + q])
                    { match = 0; break; }
                }
            }
            if (match) s1++;
            else break;
        }

        {
            _uint_t bs = s1 - s0;
            if (bs >= min_bs)
            {
                _uint_t last_s = ctx->lu_u_ap[s1 - 1];
                _uint_t last_e = ctx->lu_u_ap[s1];
                _uint_t m = (last_e > last_s + 1) ? (last_e - last_s - 1) : 0;
                _uint_t stride = (m + 3U) & ~3U;
                _uint_t tri_stride = (bs + 3U) & ~3U;
                size_t tri_plane = (size_t)bs * (size_t)tri_stride;
                size_t u_plane = (size_t)bs * (size_t)stride;
                NicsSupernode *sn;
                void *pt = NULL, *pu = NULL;
                _uint_t r, c, q;

                if (cnt >= cap)
                {
                    _uint_t ncap = cap * 2;
                    NicsSupernode *ns = (NicsSupernode *)realloc(ctx->sns, (size_t)ncap * sizeof(NicsSupernode));
                    if (!ns) break;
                    ctx->sns = ns;
                    cap = ncap;
                }
                sn = &ctx->sns[cnt];
                memset(sn, 0, sizeof(*sn));
                sn->start = s0;
                sn->size = bs;
                sn->col_cnt = m;
                sn->stride = stride;
                sn->tri_stride = tri_stride;

                if (m > 0)
                {
                    sn->cols = (_uint_t *)malloc((size_t)m * sizeof(_uint_t));
                    if (sn->cols)
                        memcpy(sn->cols, ctx->lu_u_ai + last_s + 1, (size_t)m * sizeof(_uint_t));
                    if (posix_memalign(&pu, 32, u_plane * esz * sizeof(double)) != 0) pu = NULL;
                    sn->u_panel = (double *)pu;
                    if (sn->u_panel)
                        memset(sn->u_panel, 0, u_plane * esz * sizeof(double));
                }
                if (posix_memalign(&pt, 32, tri_plane * esz * sizeof(double)) != 0) pt = NULL;
                sn->tri = (double *)pt;
                if (sn->tri)
                    memset(sn->tri, 0, tri_plane * esz * sizeof(double));

                if (!sn->tri || (m > 0 && (!sn->cols || !sn->u_panel)))
                {
                    free(sn->cols); free(sn->tri); free(sn->u_panel);
                    break;
                }

                /* Pack upper triangle and trailing panel from flat U (split re/im planes for complex) */
                if (ctx->is_complex)
                {
                    double *tri_r = sn->tri, *tri_i = sn->tri + tri_plane;
                    double *up_r = sn->u_panel, *up_i = sn->u_panel ? (sn->u_panel + u_plane) : NULL;
                    for (r = 0; r < bs; ++r)
                    {
                        _uint_t row = s0 + r;
                        _uint_t us = ctx->lu_u_ap[row];
                        _uint_t tri_len = bs - r;
                        for (c = 0; c < tri_len; ++c)
                        {
                            tri_r[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[2 * (us + c)];
                            tri_i[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[2 * (us + c) + 1];
                        }
                        for (q = 0; q < m; ++q)
                        {
                            up_r[(size_t)r * stride + q] = ctx->lu_u_ax[2 * (us + tri_len + q)];
                            up_i[(size_t)r * stride + q] = ctx->lu_u_ax[2 * (us + tri_len + q) + 1];
                        }
                        ctx->row_to_sn[row] = (_int_t)cnt;
                    }
                }
                else
                {
                    for (r = 0; r < bs; ++r)
                    {
                        _uint_t row = s0 + r;
                        _uint_t us = ctx->lu_u_ap[row];
                        _uint_t tri_len = bs - r;
                        for (c = 0; c < tri_len; ++c)
                            sn->tri[(size_t)r * tri_stride + r + c] = ctx->lu_u_ax[us + c];
                        for (q = 0; q < m; ++q)
                            sn->u_panel[(size_t)r * stride + q] = ctx->lu_u_ax[us + tri_len + q];
                        ctx->row_to_sn[row] = (_int_t)cnt;
                    }
                }

                tot_bytes += (size_t)m * sizeof(_uint_t)
                           + (tri_plane + u_plane) * esz * sizeof(double);
                cnt++;
            }
        }
        s0 = s1;
    }

    ctx->sn_count = cnt;
    ctx->sn_alloc_bytes = tot_bytes + (size_t)n * sizeof(_int_t) + (size_t)cap * sizeof(NicsSupernode);
    ctx->num_supernodes = cnt;
    ctx->stat[12] = (double)cnt;
    ctx->sn_dirty = 0;
    return NICS_OK;
}

void nics_try_build_mf(NicsLUContext *ctx)
{
    _uint_t n = ctx->n;
    if (!ctx || n == 0 || !ctx->use_flat_lu) return;

    if (ctx->mf_is_complex)
        nics_mf_free_complex(ctx);
    else if (ctx->mf_is_ext)
        nics_mf_free_real_ext(ctx);
    else
        nics_mf_free(ctx);
    ctx->mf_is_complex = 0;
    ctx->mf_is_ext = 0;
    nics_td_free(ctx);
    nics_et_free(ctx);
    nics_cdt_free(ctx);

    if (ctx->b_ap && ctx->b_ai && ctx->col_to_step)
    {
        size_t bnz = (size_t)ctx->b_ap[n];
        free(ctx->b_step);
        ctx->b_step = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
        if (ctx->b_step)
        {
            for (size_t p = 0; p < bnz; ++p)
                ctx->b_step[p] = ctx->col_to_step[ctx->b_ai[p]];
        }
    }

    if (ctx->is_complex)
    {
        nics_mf_build_complex(ctx);
        ctx->mf_is_complex = ctx->mf_valid ? 1 : 0;
    }
    else
    {
        ctx->mf_is_ext = 0;
        nics_mf_build(ctx);
        if (!ctx->mf_valid)
            nics_mf_build_real_ext(ctx);
        ctx->mf_is_complex = 0;
    }
}

void nics_sync_sn_to_flat_u(NicsLUContext *ctx)
{
    _uint_t sid, r, c, q;
    if (!ctx->sn_dirty || !ctx->sns) { ctx->sn_dirty = 0; return; }

    for (sid = 0; sid < ctx->sn_count; ++sid)
    {
        const NicsSupernode *sn = &ctx->sns[sid];
        _uint_t s0 = sn->start, bs = sn->size, m = sn->col_cnt;
        _uint_t stride = sn->stride, tri_stride = sn->tri_stride;
        if (ctx->is_complex)
        {
            size_t tri_plane = (size_t)bs * (size_t)tri_stride;
            size_t u_plane = (size_t)bs * (size_t)stride;
            const double *tri_r = sn->tri, *tri_i = sn->tri + tri_plane;
            const double *up_r = sn->u_panel, *up_i = sn->u_panel ? (sn->u_panel + u_plane) : NULL;
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                _uint_t us = ctx->lu_u_ap[row];
                _uint_t tri_len = bs - r;
                for (c = 0; c < tri_len; ++c)
                {
                    ctx->lu_u_ax[2 * (us + c)]     = tri_r[(size_t)r * tri_stride + r + c];
                    ctx->lu_u_ax[2 * (us + c) + 1] = tri_i[(size_t)r * tri_stride + r + c];
                }
                for (q = 0; q < m; ++q)
                {
                    ctx->lu_u_ax[2 * (us + tri_len + q)]     = up_r[(size_t)r * stride + q];
                    ctx->lu_u_ax[2 * (us + tri_len + q) + 1] = up_i[(size_t)r * stride + q];
                }
            }
        }
        else
        {
            for (r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                _uint_t us = ctx->lu_u_ap[row];
                _uint_t tri_len = bs - r;
                for (c = 0; c < tri_len; ++c)
                    ctx->lu_u_ax[us + c] = sn->tri[(size_t)r * tri_stride + r + c];
                for (q = 0; q < m; ++q)
                    ctx->lu_u_ax[us + tri_len + q] = sn->u_panel[(size_t)r * stride + q];
            }
        }
    }
    ctx->sn_dirty = 0;
}

/*
 * Fast exact static-pivot symbolic LU factorization (integer-only, zero flops).
 * Assumes step k pivots on (row_perm[k], col_perm[k]).
 * Produces flat sorted CSR L/U patterns, dense supernode descriptors, and minimal
 * L dependency DAG so even the VERY FIRST NicsLU_Factorize call runs on the
 * 8-YMM AVX2+FMA supernodal kernel (falling back to full partial pivoting if
 * any numerical pivot becomes small/zero)!
 */
static void sort_uint_qsort(_uint_t *a, _int_t lo, _int_t hi)
{
    while (hi - lo > 24)
    {
        _int_t mid = lo + ((hi - lo) >> 1);
        _uint_t pivot, t;
        _int_t i = lo, j = hi;
        if (a[mid] < a[lo]) { t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
        if (a[hi]  < a[lo]) { t = a[lo]; a[lo] = a[hi];  a[hi]  = t; }
        if (a[hi]  < a[mid]){ t = a[mid];a[mid] = a[hi]; a[hi]  = t; }
        pivot = a[mid];
        while (i <= j)
        {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j)
            {
                t = a[i]; a[i] = a[j]; a[j] = t;
                i++; j--;
            }
        }
        if (j - lo < hi - i)
        {
            if (lo < j) sort_uint_qsort(a, lo, j);
            lo = i;
        }
        else
        {
            if (i < hi) sort_uint_qsort(a, i, hi);
            hi = j;
        }
    }
    for (_int_t i = lo + 1; i <= hi; ++i)
    {
        _uint_t v = a[i];
        _int_t j = i;
        while (j > lo && a[j - 1] > v) { a[j] = a[j - 1]; j--; }
        a[j] = v;
    }
}

static void sort_uint_asc(_uint_t *a, _uint_t len)
{
    if (len <= 1) return;
    sort_uint_qsort(a, 0, (_int_t)len - 1);
}

static void sym_free_skel(NicsSymSkel *sk)
{
    free(sk->s0); free(sk->bs); free(sk->m); free(sk->r2s);
    free(sk->cols_off); free(sk->cols_pool);
    memset(sk, 0, sizeof(*sk));
}

static int sym_is_postordered(_uint_t n, const _uint_t *etree)
{
    _uint_t k, root_exp = 0;
    _uint_t *sub_sz, *expect;
    int ok = 1;
    if (n == 0) return 1;
    sub_sz = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    expect = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!sub_sz || !expect) { free(sub_sz); free(expect); return 0; }
    for (k = 0; k < n; ++k) sub_sz[k] = 1U;
    for (k = 0; k < n; ++k)
    {
        _uint_t p = etree[k];
        if (p != NICS_EMPTY)
        {
            if (p <= k || p >= n) { ok = 0; break; }
            sub_sz[p] += sub_sz[k];
        }
    }
    if (ok)
    {
        for (k = 0; k < n; ++k)
        {
            if (sub_sz[k] > k + 1U) { ok = 0; break; }
            expect[k] = k + 1U - sub_sz[k];
        }
    }
    if (ok)
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t start = k + 1U - sub_sz[k];
            _uint_t p = etree[k];
            if (p == NICS_EMPTY)
            {
                if (start != root_exp) { ok = 0; break; }
                root_exp = k + 1U;
            }
            else
            {
                if (start != expect[p]) { ok = 0; break; }
                expect[p] = k + 1U;
            }
        }
        if (ok && root_exp != n) ok = 0;
        if (ok)
        {
            for (k = 0; k < n; ++k)
                if (expect[k] != k) { ok = 0; break; }
        }
    }
    free(sub_sz);
    free(expect);
    return ok;
}

static int sym_build_skel(
    NicsLUContext *ctx,
    const _uint_t *etree,
    int has_mismatch,
    NicsSymSkel *skel)
{
    _uint_t n = ctx->n, k, s, s0, mark = 1U;
    _uint_t *lo_ap = NULL, *lo_ai = NULL, *lo_cnt = NULL;
    _uint_t *anc = NULL, *first = NULL, *maxf = NULL, *prevl = NULL, *col_cnt = NULL;
    _int_t *delta = NULL;
    _uint_t *sn_par = NULL, *ch_cnt = NULL, *ch_off = NULL, *children = NULL, *flag = NULL;
    size_t nnz_l = 0, tot_m = 0, off_sum = 0;
    double tot_flops = 0.0;
    int eligible = 0;

    memset(skel, 0, sizeof(*skel));
    if (n < 400U || !sym_is_postordered(n, etree)) return 0;

    if (has_mismatch)
    {
        lo_cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        lo_ap  = (_uint_t *)malloc(((size_t)n + 1U) * sizeof(_uint_t));
        if (!lo_cnt || !lo_ap) goto SKEL_FAIL;
        for (k = 0; k < n; ++k)
        {
            for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
            {
                _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
                if (sc < k) lo_cnt[sc]++;
            }
        }
        lo_ap[0] = 0;
        for (k = 0; k < n; ++k) { lo_ap[k + 1U] = lo_ap[k] + lo_cnt[k]; lo_cnt[k] = lo_ap[k]; }
        lo_ai = (_uint_t *)malloc((lo_ap[n] ? lo_ap[n] : 1U) * sizeof(_uint_t));
        if (!lo_ai) goto SKEL_FAIL;
        for (k = 0; k < n; ++k)
        {
            for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
            {
                _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
                if (sc < k) lo_ai[lo_cnt[sc]++] = k;
            }
        }
        free(lo_cnt); lo_cnt = NULL;
    }

    anc     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    first   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    maxf    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    prevl   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    delta   = (_int_t *)calloc((size_t)n, sizeof(_int_t));
    col_cnt = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!anc || !first || !maxf || !prevl || !delta || !col_cnt) goto SKEL_FAIL;

    for (k = 0; k < n; ++k) { anc[k] = k; first[k] = NICS_EMPTY; prevl[k] = NICS_EMPTY; }
    for (k = 0; k < n; ++k)
    {
        _uint_t u = k;
        delta[k] = (first[k] == NICS_EMPTY) ? 1 : 0;
        for (; u != NICS_EMPTY && first[u] == NICS_EMPTY; u = etree[u])
            first[u] = k;
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t par = etree[k];
        if (par != NICS_EMPTY) delta[par]--;
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
        {
            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
            if (j > k)
            {
                if (prevl[j] == NICS_EMPTY || first[k] > maxf[j])
                {
                    delta[k]++;
                    if (prevl[j] != NICS_EMPTY)
                    {
                        _uint_t q = prevl[j];
                        while (anc[q] != q) { anc[q] = anc[anc[q]]; q = anc[q]; }
                        delta[q]--;
                    }
                    maxf[j] = first[k];
                    prevl[j] = k;
                }
            }
        }
        if (has_mismatch)
        {
            for (_uint_t p = lo_ap[k]; p < lo_ap[k + 1U]; ++p)
            {
                _uint_t j = lo_ai[p];
                if (prevl[j] == NICS_EMPTY || first[k] > maxf[j])
                {
                    delta[k]++;
                    if (prevl[j] != NICS_EMPTY)
                    {
                        _uint_t q = prevl[j];
                        while (anc[q] != q) { anc[q] = anc[anc[q]]; q = anc[q]; }
                        delta[q]--;
                    }
                    maxf[j] = first[k];
                    prevl[j] = k;
                }
            }
        }
        if (par != NICS_EMPTY) anc[k] = par;
    }
    for (k = 0; k < n; ++k)
    {
        _int_t c = delta[k];
        _uint_t par = etree[k];
        if (c < 1) c = 1;
        col_cnt[k] = (_uint_t)c;
        if (par != NICS_EMPTY) delta[par] += delta[k];
        nnz_l += (size_t)c;
        if (c > 1)
        {
            double off = (double)(c - 1);
            off_sum += (size_t)(c - 1);
            tot_flops += 2.0 * off * off;
        }
    }
    free(anc); free(first); free(maxf); free(prevl); free(delta);
    anc = first = maxf = prevl = NULL; delta = NULL;

    if (off_sum == 0 || nnz_l > 120000000ULL) goto SKEL_FAIL;
    if (ctx->is_complex)
    {
        if (n >= 1000U && tot_flops >= 1.5e6 && (tot_flops / (double)nnz_l) >= 35.0)
            eligible = 1;
    }
    else
    {
        if (!ctx->btf_active && n >= 512U && !ctx->has_static_scale &&
            tot_flops >= 1.5e7 && (tot_flops / (2.0 * (double)off_sum)) >= 30.0)
            eligible = 1;
        else if (n >= 400U && tot_flops >= 1.4e6 &&
                 (tot_flops / (2.0 * (double)off_sum + (double)n)) >= 25.0 &&
                 !(tot_flops < 2.0e6 && (tot_flops / (2.0 * (double)off_sum + (double)n)) < 40.0))
            eligible = 1;
    }
    if (!eligible) goto SKEL_FAIL;

    /* Partition [0..n) into exact fundamental supernodes respecting BTF boundaries */
    skel->n = n;
    skel->nnz_l = nnz_l;
    skel->tot_flops = tot_flops;
    skel->s0       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    skel->bs       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    skel->m        = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    skel->r2s      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    skel->cols_off = (_uint_t *)malloc(((size_t)n + 1U) * sizeof(_uint_t));
    if (!skel->s0 || !skel->bs || !skel->m || !skel->r2s || !skel->cols_off) goto SKEL_FAIL;

    {
        _uint_t cur_blk = 0, blk_end = (ctx->btf_active && ctx->btf_ptr) ? ctx->btf_ptr[1] : n;
        _uint_t nsn = 0;
        s0 = 0;
        while (s0 < n)
        {
            while (ctx->btf_active && ctx->btf_ptr && s0 >= blk_end && cur_blk + 1U < ctx->btf_nblocks)
            {
                cur_blk++;
                blk_end = ctx->btf_ptr[cur_blk + 1U];
            }
            _uint_t s1 = s0 + 1U;
            while (s1 < blk_end && etree[s1 - 1U] == s1 && col_cnt[s1 - 1U] == col_cnt[s1] + 1U)
                s1++;
            _uint_t ms = (col_cnt[s1 - 1U] > 1U) ? (col_cnt[s1 - 1U] - 1U) : 0U;
            skel->s0[nsn] = s0;
            skel->bs[nsn] = s1 - s0;
            skel->m[nsn]  = ms;
            skel->cols_off[nsn] = (_uint_t)tot_m;
            tot_m += (size_t)ms;
            if (tot_m > 0xFFFFFFFFULL) goto SKEL_FAIL;
            for (k = s0; k < s1; ++k) skel->r2s[k] = nsn;
            nsn++;
            s0 = s1;
        }
        skel->nsn = nsn;
        skel->cols_off[nsn] = (_uint_t)tot_m;
    }
    free(col_cnt); col_cnt = NULL;

    sn_par   = (_uint_t *)malloc((size_t)skel->nsn * sizeof(_uint_t));
    ch_cnt   = (_uint_t *)calloc((size_t)skel->nsn, sizeof(_uint_t));
    ch_off   = (_uint_t *)malloc(((size_t)skel->nsn + 1U) * sizeof(_uint_t));
    flag     = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    skel->cols_pool = (_uint_t *)malloc((tot_m ? tot_m : 1U) * sizeof(_uint_t));
    if (!sn_par || !ch_cnt || !ch_off || !flag || !skel->cols_pool) goto SKEL_FAIL;

    for (s = 0; s < skel->nsn; ++s)
    {
        if (skel->m[s] > 0U)
        {
            _uint_t last = skel->s0[s] + skel->bs[s] - 1U;
            _uint_t ep = etree[last];
            if (ep == NICS_EMPTY || ep <= last || ep >= n) goto SKEL_FAIL;
            sn_par[s] = skel->r2s[ep];
            ch_cnt[sn_par[s]]++;
        }
        else sn_par[s] = NICS_EMPTY;
    }
    ch_off[0] = 0;
    for (s = 0; s < skel->nsn; ++s) { ch_off[s + 1U] = ch_off[s] + ch_cnt[s]; ch_cnt[s] = ch_off[s]; }
    children = (_uint_t *)malloc((ch_off[skel->nsn] ? ch_off[skel->nsn] : 1U) * sizeof(_uint_t));
    if (!children) goto SKEL_FAIL;
    for (s = 0; s < skel->nsn; ++s)
        if (sn_par[s] != NICS_EMPTY) children[ch_cnt[sn_par[s]]++] = s;

    for (s = 0; s < skel->nsn; ++s)
    {
        _uint_t ss0 = skel->s0[s], ss1 = ss0 + skel->bs[s], ms = skel->m[s];
        _uint_t *dst = skel->cols_pool + skel->cols_off[s];
        _uint_t cnt = 0;
        mark++;
        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1U; }
        for (k = ss0; k < ss1; ++k)
        {
            for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
            {
                _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
                if (j >= ss1 && flag[j] != mark)
                {
                    if (cnt >= ms) goto SKEL_FAIL;
                    flag[j] = mark;
                    dst[cnt++] = j;
                }
            }
            if (has_mismatch)
            {
                for (_uint_t p = lo_ap[k]; p < lo_ap[k + 1U]; ++p)
                {
                    _uint_t j = lo_ai[p];
                    if (j >= ss1 && flag[j] != mark)
                    {
                        if (cnt >= ms) goto SKEL_FAIL;
                        flag[j] = mark;
                        dst[cnt++] = j;
                    }
                }
            }
        }
        for (_uint_t cp = ch_off[s]; cp < ch_off[s + 1U]; ++cp)
        {
            _uint_t ch = children[cp];
            const _uint_t *ccols = skel->cols_pool + skel->cols_off[ch];
            _uint_t cm = skel->m[ch];
            for (_uint_t q = 0; q < cm; ++q)
            {
                _uint_t j = ccols[q];
                if (j >= ss1 && flag[j] != mark)
                {
                    if (cnt >= ms) goto SKEL_FAIL;
                    flag[j] = mark;
                    dst[cnt++] = j;
                }
            }
        }
        if (cnt != ms) goto SKEL_FAIL;
        if (cnt > 1U) sort_uint_asc(dst, cnt);
    }

    free(lo_ap); free(lo_ai);
    free(sn_par); free(ch_cnt); free(ch_off); free(children); free(flag);
    return 1;

SKEL_FAIL:
    free(lo_cnt); free(lo_ap); free(lo_ai);
    free(anc); free(first); free(maxf); free(prevl); free(delta); free(col_cnt);
    free(sn_par); free(ch_cnt); free(ch_off); free(children); free(flag);
    sym_free_skel(skel);
    return 0;
}

int nics_materialize_sym_flat_pattern(NicsLUContext *ctx)
{
    _uint_t n, k, mark = 1U;
    size_t esz, hi_cnt = 0, sym_mismatch = 0, l_pos = 0, l_cap = 0, u_pos = 0;
    _uint_t *lo_deg = NULL, *hi_deg = NULL, *up_ap = NULL, *up_ai = NULL;
    _uint_t *sym_etree_buf = NULL, *sym_anc = NULL;
    const _uint_t *etree = NULL;
    _uint_t *flag = NULL, *xi = NULL, *l_ap = NULL, *u_ap = NULL, *l_ai = NULL, *u_ai = NULL;
    _double_t *l_ax = NULL, *u_ax = NULL;

    if (!ctx || ctx->n == 0 || !ctx->b_ap || !ctx->b_ai || !ctx->col_to_step)
        return NICS_ERR_ARGUMENT;
    if (ctx->lu_l_ap && ctx->lu_u_ap && ctx->lu_l_ai && ctx->lu_u_ai && ctx->lu_l_ax && ctx->lu_u_ax)
        return NICS_OK;

    n = ctx->n;
    esz = ctx->is_complex ? 2U : 1U;
    lo_deg = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    hi_deg = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    flag   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    xi     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    l_ap   = (_uint_t *)malloc(((size_t)n + 1U) * sizeof(_uint_t));
    u_ap   = (_uint_t *)malloc(((size_t)n + 1U) * sizeof(_uint_t));
    if (!lo_deg || !hi_deg || !flag || !xi || !l_ap || !u_ap) goto MAT_OOM;

    for (k = 0; k < n; ++k)
    {
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
        {
            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
            if (sc < k) lo_deg[k]++;
            else if (sc > k) { hi_deg[sc]++; hi_cnt++; }
        }
    }
    up_ap = (_uint_t *)malloc(((size_t)n + 1U) * sizeof(_uint_t));
    up_ai = (_uint_t *)malloc((hi_cnt ? hi_cnt : 1U) * sizeof(_uint_t));
    if (!up_ap || !up_ai) goto MAT_OOM;
    up_ap[0] = 0;
    for (k = 0; k < n; ++k) { up_ap[k + 1U] = up_ap[k] + hi_deg[k]; hi_deg[k] = up_ap[k]; }
    for (k = 0; k < n; ++k)
    {
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
        {
            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
            if (sc > k) up_ai[hi_deg[sc]++] = k;
        }
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t matched = 0;
        mark++;
        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1U; }
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
        {
            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
            if (sc < k) flag[sc] = mark;
        }
        for (_uint_t p = up_ap[k]; p < up_ap[k + 1U]; ++p)
        {
            if (flag[up_ai[p]] == mark) matched++;
            else sym_mismatch++;
        }
        sym_mismatch += (size_t)(lo_deg[k] - matched);
    }

    etree = ctx->etree;
    if (!etree || sym_mismatch > 0 || ctx->btf_active)
    {
        sym_etree_buf = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        sym_anc       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!sym_etree_buf || !sym_anc) goto MAT_OOM;
        for (k = 0; k < n; ++k) { sym_etree_buf[k] = NICS_EMPTY; sym_anc[k] = k; }
        for (k = 0; k < n; ++k)
        {
            for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
            {
                _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
                if (j < k)
                {
                    _uint_t r = j;
                    while (sym_anc[r] != r) { sym_anc[r] = sym_anc[sym_anc[r]]; r = sym_anc[r]; }
                    if (r != k) { sym_etree_buf[r] = k; sym_anc[r] = k; }
                }
            }
            if (sym_mismatch > 0)
            {
                for (_uint_t p = up_ap[k]; p < up_ap[k + 1U]; ++p)
                {
                    _uint_t j = up_ai[p];
                    if (j < k)
                    {
                        _uint_t r = j;
                        while (sym_anc[r] != r) { sym_anc[r] = sym_anc[sym_anc[r]]; r = sym_anc[r]; }
                        if (r != k) { sym_etree_buf[r] = k; sym_anc[r] = k; }
                    }
                }
            }
        }
        free(sym_anc); sym_anc = NULL;
        etree = sym_etree_buf;
    }

    l_cap = (ctx->nnz_l > n) ? (ctx->nnz_l - n + 64U) : (ctx->nnz * 4U + 64U);
    l_ai = (_uint_t *)malloc(l_cap * sizeof(_uint_t));
    if (!l_ai) goto MAT_OOM;

    memset(flag, 0, (size_t)n * sizeof(_uint_t));
    mark = 1U;
    l_ap[0] = 0;
    for (k = 0; k < n; ++k)
    {
        _uint_t l_cnt = 0;
        mark++;
        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1U; }
        for (_uint_t p = ctx->b_ap[k]; p < ctx->b_ap[k + 1U]; ++p)
        {
            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
            while (j != NICS_EMPTY && j < k && flag[j] != mark)
            {
                flag[j] = mark;
                xi[l_cnt++] = j;
                j = etree[j];
            }
        }
        if (sym_mismatch > 0)
        {
            for (_uint_t p = up_ap[k]; p < up_ap[k + 1U]; ++p)
            {
                _uint_t j = up_ai[p];
                while (j != NICS_EMPTY && j < k && flag[j] != mark)
                {
                    flag[j] = mark;
                    xi[l_cnt++] = j;
                    j = etree[j];
                }
            }
        }
        if (l_pos + l_cnt > l_cap)
        {
            size_t ncap = l_cap * 2U + l_cnt + 64U;
            _uint_t *ni = (_uint_t *)realloc(l_ai, ncap * sizeof(_uint_t));
            if (!ni) goto MAT_OOM;
            l_ai = ni; l_cap = ncap;
        }
        if (l_cnt > 0)
        {
            memcpy(l_ai + l_pos, xi, (size_t)l_cnt * sizeof(_uint_t));
            l_pos += l_cnt;
        }
        l_ap[k + 1U] = (_uint_t)l_pos;
    }
    free(sym_etree_buf); sym_etree_buf = NULL;
    free(up_ap); up_ap = NULL;
    free(up_ai); up_ai = NULL;

    u_pos = l_pos + n;
    u_ai = (_uint_t *)malloc((u_pos ? u_pos : 1U) * sizeof(_uint_t));
    l_ax = (_double_t *)calloc((l_pos ? l_pos : 1U) * esz, sizeof(_double_t));
    u_ax = (_double_t *)calloc((u_pos ? u_pos : 1U) * esz, sizeof(_double_t));
    if (!u_ai || !l_ax || !u_ax) goto MAT_OOM;

    for (k = 0; k < n; ++k) lo_deg[k] = 1U;
    for (size_t pp = 0; pp < l_pos; ++pp) lo_deg[l_ai[pp]]++;
    u_ap[0] = 0;
    for (k = 0; k < n; ++k)
    {
        u_ap[k + 1U] = u_ap[k] + lo_deg[k];
        u_ai[u_ap[k]] = k;
        lo_deg[k] = u_ap[k] + 1U;
    }
    for (k = 0; k < n; ++k)
        for (_uint_t pp = l_ap[k]; pp < l_ap[k + 1U]; ++pp)
            u_ai[lo_deg[l_ai[pp]]++] = k;
    for (k = 0; k < n; ++k) hi_deg[k] = l_ap[k];
    for (k = 0; k < n; ++k)
        for (_uint_t pp = u_ap[k] + 1U; pp < u_ap[k + 1U]; ++pp)
            l_ai[hi_deg[u_ai[pp]]++] = k;

    free(lo_deg); free(hi_deg); free(flag); free(xi);
    free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
    free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
    ctx->lu_l_ap = l_ap; ctx->lu_l_ai = l_ai; ctx->lu_l_ax = l_ax;
    ctx->lu_u_ap = u_ap; ctx->lu_u_ai = u_ai; ctx->lu_u_ax = u_ax;
    ctx->flat_l_cap = l_pos ? l_pos : 1U;
    ctx->flat_u_cap = u_pos ? u_pos : 1U;
    ctx->flat_alloc_bytes = l_cap * sizeof(_uint_t) + ctx->flat_l_cap * esz * sizeof(_double_t)
                          + ctx->flat_u_cap * (sizeof(_uint_t) + esz * sizeof(_double_t));
    ctx->mf_dirty = 1;
    return NICS_OK;

MAT_OOM:
    free(lo_deg); free(hi_deg); free(up_ap); free(up_ai);
    free(sym_etree_buf); free(sym_anc);
    free(flag); free(xi); free(l_ap); free(u_ap);
    free(l_ai); free(u_ai); free(l_ax); free(u_ax);
    return NICS_ERR_OOM;
}

int nics_symbolic_lu_static(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    _uint_t *flag, *stack, *dfs_pos, *xi, *u_list;
    _uint_t mark = 1;
    _uint_t *l_ap, *u_ap, *l_ai = NULL, *u_ai = NULL;
    size_t l_cap = 0, u_cap = 0, l_pos = 0, u_pos = 0;
    size_t nnz_b = ctx->nnz;
    size_t max_entries = (size_t)n * 2 + nnz_b * 64 + 1024;
    if (max_entries > 40000000ULL) max_entries = 40000000ULL;

    ctx->has_sym_lu = 0;
    ctx->sym_lu_exact_sym = 0;
    if (n == 0) return NICS_OK;

    flag    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    stack   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dfs_pos = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    xi      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    u_list  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    l_ap    = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    u_ap    = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));

    if (!flag || !stack || !dfs_pos || !xi || !u_list || !l_ap || !u_ap)
    {
        free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
        free(l_ap); free(u_ap);
        return NICS_ERR_OOM;
    }

    /* Fast O(nnz) structural symmetry / near-symmetry check on reordered B (in step order).
     * When B is structurally symmetric (or >=95% symmetric, e.g. torso2, scircuit) and has
     * a full diagonal, exact symmetric-envelope symbolic LU uses O(nnz(L)) etree path-climbing
     * over lower(B + B^T) and zero-sort double transpose U = L^T, unlocking AVX-512F MF! */
    if (ctx->etree)
    {
        int use_sym_env = 1, has_all_diag = 1;
        size_t lo_cnt = 0, hi_cnt = 0, sym_mismatch = 0;
        _uint_t *lo_deg = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        _uint_t *hi_deg = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        if (lo_deg && hi_deg)
        {
            for (k = 0; k < n; ++k)
            {
                _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
                int has_d = 0;
                for (p = bs; p < be; ++p)
                {
                    _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
                    if (sc == k) has_d = 1;
                    else if (sc < k) { lo_deg[k]++; lo_cnt++; }
                    else             { hi_deg[sc]++; hi_cnt++; }
                }
                if (!has_d) { has_all_diag = 0; break; }
            }
            if (!has_all_diag) use_sym_env = 0;

            if (use_sym_env)
            {
                /* Build CSR of upper(B)^T (strictly lower indices) to detect/union asymmetry */
                _uint_t *up_ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
                _uint_t *up_ai = (_uint_t *)malloc((hi_cnt ? hi_cnt : 1) * sizeof(_uint_t));
                if (up_ap && up_ai)
                {
                    up_ap[0] = 0;
                    for (k = 0; k < n; ++k)
                    {
                        up_ap[k + 1] = up_ap[k] + hi_deg[k];
                        hi_deg[k] = up_ap[k];
                    }
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
                        for (p = bs; p < be; ++p)
                        {
                            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
                            if (sc > k) up_ai[hi_deg[sc]++] = k;
                        }
                    }
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p, matched = 0;
                        mark++;
                        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1; }
                        for (p = bs; p < be; ++p)
                        {
                            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
                            if (sc < k) flag[sc] = mark;
                        }
                        for (p = up_ap[k]; p < up_ap[k + 1]; ++p)
                        {
                            if (flag[up_ai[p]] == mark) matched++;
                            else sym_mismatch++;
                        }
                        sym_mismatch += (size_t)(lo_deg[k] - matched);
                    }
                    /* Accept exact symmetric (0) OR near-symmetric (<= 5% mismatch, >= 95% psym) */
                    if (sym_mismatch > 0 && (double)sym_mismatch > 0.05 * (double)(lo_cnt + hi_cnt + 1))
                        use_sym_env = 0;
                }
                else
                {
                    use_sym_env = 0;
                }

                if (use_sym_env)
                {
                    _uint_t *sym_etree_buf = NULL, *sym_anc = NULL;
                    const _uint_t *etree = ctx->etree;
                    _uint_t *u_cnt_arr = lo_deg; /* reuse buffer */
                    int is_sym = 1;

                    if (sym_mismatch > 0 || ctx->btf_active)
                    {
                        sym_etree_buf = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
                        sym_anc       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
                        if (!sym_etree_buf || !sym_anc)
                        {
                            free(sym_etree_buf); free(sym_anc);
                            free(up_ap); free(up_ai);
                            free(lo_deg); free(hi_deg);
                            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                            return NICS_ERR_OOM;
                        }
                        for (k = 0; k < n; ++k)
                        {
                            sym_etree_buf[k] = NICS_EMPTY;
                            sym_anc[k] = k;
                        }
                        for (k = 0; k < n; ++k)
                        {
                            _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
                            for (p = bs; p < be; ++p)
                            {
                                _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
                                if (j < k)
                                {
                                    _uint_t r = j;
                                    while (sym_anc[r] != r) { sym_anc[r] = sym_anc[sym_anc[r]]; r = sym_anc[r]; }
                                    if (r != k) { sym_etree_buf[r] = k; sym_anc[r] = k; }
                                }
                            }
                            if (sym_mismatch > 0)
                            {
                                for (p = up_ap[k]; p < up_ap[k + 1]; ++p)
                                {
                                    _uint_t j = up_ai[p];
                                    if (j < k)
                                    {
                                        _uint_t r = j;
                                        while (sym_anc[r] != r) { sym_anc[r] = sym_anc[sym_anc[r]]; r = sym_anc[r]; }
                                        if (r != k) { sym_etree_buf[r] = k; sym_anc[r] = k; }
                                    }
                                }
                            }
                        }
                        free(sym_anc); sym_anc = NULL;
                        etree = sym_etree_buf;
                    }

                    /* Fast path: compressed supernodal symbolic skeleton -> direct MF/RMFE/CMF plan
                     * without materializing row-by-row lu_l_ai/lu_u_ai or unused lu_l_ax/lu_u_ax! */
                    if (ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
                    {
                        NicsSymSkel skel;
                        if (sym_build_skel(ctx, etree, (sym_mismatch > 0), &skel))
                        {
                            if (ctx->mf_is_complex) nics_mf_free_complex(ctx);
                            else if (ctx->mf_is_ext) nics_mf_free_real_ext(ctx);
                            else nics_mf_free(ctx);
                            ctx->mf_is_complex = 0;
                            ctx->mf_is_ext = 0;
                            nics_td_free(ctx);
                            nics_et_free(ctx);
                            nics_cdt_free(ctx);

                            if (ctx->b_ap && ctx->b_ai && ctx->col_to_step)
                            {
                                size_t bnz = (size_t)ctx->b_ap[n];
                                free(ctx->b_step);
                                ctx->b_step = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
                                if (ctx->b_step)
                                {
                                    for (size_t bp = 0; bp < bnz; ++bp)
                                        ctx->b_step[bp] = ctx->col_to_step[ctx->b_ai[bp]];
                                }
                            }
                            if (ctx->is_complex)
                            {
                                nics_mf_build_complex_from_skel(ctx, &skel);
                                ctx->mf_is_complex = ctx->mf_valid ? 1 : 0;
                            }
                            else
                            {
                                ctx->mf_is_ext = 0;
                                nics_mf_build_from_skel(ctx, &skel);
                                if (!ctx->mf_valid)
                                    nics_mf_build_real_ext_from_skel(ctx, &skel);
                                ctx->mf_is_complex = 0;
                            }
                            if (ctx->mf_valid)
                            {
                                size_t sk_nnz_l = skel.nnz_l;
                                sym_free_skel(&skel);
                                free(sym_etree_buf); free(up_ap); free(up_ai);
                                free(lo_deg); free(hi_deg);
                                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                                free(l_ap); free(u_ap);

                                free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
                                free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
                                ctx->lu_l_ap = NULL; ctx->lu_l_ai = NULL; ctx->lu_l_ax = NULL;
                                ctx->lu_u_ap = NULL; ctx->lu_u_ai = NULL; ctx->lu_u_ax = NULL;
                                ctx->flat_l_cap = 0;
                                ctx->flat_u_cap = 0;
                                ctx->flat_alloc_bytes = 0;
                                ctx->nnz_l = sk_nnz_l;
                                ctx->nnz_u = sk_nnz_l;
                                ctx->use_flat_lu = 1;
                                ctx->has_sym_lu = 1;
                                ctx->sym_lu_exact_sym = 1;
                                nics_btf_update_f_steps(ctx);
                                ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz) +
                                                   (ctx->is_complex ? 6.0 : 1.0) * (double)n;
                                ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz);
                                ctx->stat[9]  = (double)ctx->nnz_l;
                                ctx->stat[10] = (double)ctx->nnz_u;
                                return NICS_OK;
                            }
                            sym_free_skel(&skel);
                        }
                    }

                    /* Allocate row-by-row CSR arrays lazily for full symbolic fallback */
                    if (!l_ai || !u_ai)
                    {
                        size_t est = (ctx->stat[4] > 0.0) ? (size_t)(ctx->stat[4] * 0.65) : (nnz_b * 4);
                        if (est < nnz_b + n) est = nnz_b + n;
                        if (est > max_entries) est = max_entries;
                        l_cap = est + n + 64;
                        u_cap = est + n + 64;
                        if (!l_ai) l_ai = (_uint_t *)malloc(l_cap * sizeof(_uint_t));
                        if (!u_ai) u_ai = (_uint_t *)malloc(u_cap * sizeof(_uint_t));
                        if (!l_ai || !u_ai)
                        {
                            free(sym_etree_buf); free(up_ap); free(up_ai);
                            free(lo_deg); free(hi_deg);
                            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                            return NICS_ERR_OOM;
                        }
                    }

                    memset(flag, 0, (size_t)n * sizeof(_uint_t));
                    mark = 1;
                    l_ap[0] = 0;
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
                        _uint_t l_cnt = 0;
                        mark++;
                        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1; }
                        for (p = bs; p < be; ++p)
                        {
                            _uint_t j = ctx->col_to_step[ctx->b_ai[p]];
                            while (j != NICS_EMPTY && j < k && flag[j] != mark)
                            {
                                flag[j] = mark;
                                xi[l_cnt++] = j;
                                j = etree[j];
                            }
                        }
                        if (sym_mismatch > 0)
                        {
                            for (p = up_ap[k]; p < up_ap[k + 1]; ++p)
                            {
                                _uint_t j = up_ai[p];
                                while (j != NICS_EMPTY && j < k && flag[j] != mark)
                                {
                                    flag[j] = mark;
                                    xi[l_cnt++] = j;
                                    j = etree[j];
                                }
                            }
                        }
                        if (l_pos + l_cnt > l_cap)
                        {
                            size_t ncap = l_cap * 2 + l_cnt + 64;
                            _uint_t *ni;
                            if (ncap > max_entries + n) { is_sym = 0; break; }
                            ni = (_uint_t *)realloc(l_ai, ncap * sizeof(_uint_t));
                            if (!ni)
                            {
                                free(sym_etree_buf);
                                free(up_ap); free(up_ai);
                                free(lo_deg); free(hi_deg);
                                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                                return NICS_ERR_OOM;
                            }
                            l_ai = ni; l_cap = ncap;
                        }
                        if (l_cnt > 0)
                        {
                            memcpy(l_ai + l_pos, xi, (size_t)l_cnt * sizeof(_uint_t));
                            l_pos += l_cnt;
                        }
                        l_ap[k + 1] = (_uint_t)l_pos;
                    }
                    free(sym_etree_buf);
                    free(up_ap);
                    free(up_ai);
                    up_ap = NULL; up_ai = NULL;
                    if (is_sym)
                    {
                        /* Zero-sort double transpose:
                         *   1) U = L^T -> automatically strictly sorted ascending (since k runs 0..n-1)!
                         *   2) L = U^T -> automatically strictly sorted ascending (since j runs 0..n-1)! */
                        _uint_t *l_cnt_arr = hi_deg;
                        u_pos = l_pos + n;
                        if (u_pos > u_cap)
                        {
                            _uint_t *ni = (_uint_t *)realloc(u_ai, (u_pos + 16) * sizeof(_uint_t));
                            if (!ni)
                        {
                            free(lo_deg); free(hi_deg);
                            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                            return NICS_ERR_OOM;
                        }
                        u_ai = ni; u_cap = u_pos + 16;
                    }
                    for (k = 0; k < n; ++k) u_cnt_arr[k] = 1;
                    for (size_t pp = 0; pp < l_pos; ++pp) u_cnt_arr[l_ai[pp]]++;
                    u_ap[0] = 0;
                    for (k = 0; k < n; ++k)
                    {
                        u_ap[k + 1] = u_ap[k] + u_cnt_arr[k];
                        u_ai[u_ap[k]] = k;
                        u_cnt_arr[k] = u_ap[k] + 1;
                    }
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t ls = l_ap[k], le = l_ap[k + 1], pp;
                        for (pp = ls; pp < le; ++pp)
                            u_ai[u_cnt_arr[l_ai[pp]]++] = k;
                    }
                    /* Now transpose off-diagonal U back into sorted L in O(nnz(L)) with zero sorting! */
                    for (k = 0; k < n; ++k) l_cnt_arr[k] = l_ap[k];
                    for (k = 0; k < n; ++k)
                    {
                        _uint_t us = u_ap[k] + 1, ue = u_ap[k + 1], pp;
                        for (pp = us; pp < ue; ++pp)
                            l_ai[l_cnt_arr[u_ai[pp]]++] = k;
                    }
                    free(lo_deg);
                    free(hi_deg);
                    ctx->sym_lu_exact_sym = 1;
                    goto SYM_LU_COMMIT;
                }
                }
                free(up_ap);
                free(up_ai);
            }
        }
        free(lo_deg);
        free(hi_deg);
        l_pos = 0;
        u_pos = 0;
        memset(flag, 0, (size_t)n * sizeof(_uint_t));
        mark = 1;
    }

    /* Allocate row-by-row CSR arrays lazily if general Gilbert-Peierls path is reached */
    if (!l_ai || !u_ai)
    {
        size_t est = (ctx->stat[4] > 0.0) ? (size_t)(ctx->stat[4] * 0.65) : (nnz_b * 4);
        if (est < nnz_b + n) est = nnz_b + n;
        if (est > max_entries) est = max_entries;
        l_cap = est + n + 64;
        u_cap = est + n + 64;
        if (!l_ai) l_ai = (_uint_t *)malloc(l_cap * sizeof(_uint_t));
        if (!u_ai) u_ai = (_uint_t *)malloc(u_cap * sizeof(_uint_t));
        if (!l_ai || !u_ai)
        {
            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
            return NICS_ERR_OOM;
        }
    }

    /* General asymmetric exact static-pivot symbolic LU via Gilbert-Peierls DFS + Eisenstat-Liu pruning */
    l_ap[0] = 0;
    u_ap[0] = 0;
    {
        _uint_t *u_prune_end = (_uint_t *)malloc((size_t)(n ? n : 1) * sizeof(_uint_t));
        _uint_t *u_cur       = (_uint_t *)malloc((size_t)(n ? n : 1) * sizeof(_uint_t));
        if (!u_prune_end || !u_cur)
        {
            free(u_prune_end); free(u_cur);
            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
            return NICS_ERR_OOM;
        }

    for (k = 0; k < n; ++k)
    {
        _uint_t bs = ctx->b_ap[k], be = ctx->b_ap[k + 1], p;
        _uint_t top = n, u_cnt = 0, l_cnt;
        int has_diag = 0;

        mark++;
        if (mark >= (_uint_t)0x70000000U) { memset(flag, 0, (size_t)n * sizeof(_uint_t)); mark = 1; }

        /* Mark & DFS using step indices directly (col_to_step[b_ai[p]]) */
        for (p = bs; p < be; ++p)
        {
            _uint_t sc = ctx->col_to_step[ctx->b_ai[p]];
            if (sc == k) { has_diag = 1; flag[sc] = mark; continue; }
            if (flag[sc] == mark) continue;
            flag[sc] = mark;

            if (sc < k)
            {
                _int_t head = 0;
                stack[0] = sc;
                dfs_pos[0] = u_ap[sc] + 1; /* skip diagonal slot */
                while (head >= 0)
                {
                    _uint_t j = stack[head];
                    _uint_t pp = dfs_pos[head];
                    _uint_t pe = u_prune_end[j];
                    int pushed = 0;
                    while (pp < pe)
                    {
                        _uint_t nb = u_ai[pp++];
                        if (nb == k) { has_diag = 1; flag[nb] = mark; continue; }
                        if (flag[nb] != mark)
                        {
                            flag[nb] = mark;
                            if (nb < k)
                            {
                                dfs_pos[head] = pp;
                                head++;
                                stack[head] = nb;
                                dfs_pos[head] = u_ap[nb] + 1;
                                pushed = 1;
                                break;
                            }
                            else
                            {
                                u_list[u_cnt++] = nb;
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
                u_list[u_cnt++] = sc;
            }
        }

        if (!has_diag)
        {
            /* Should never happen after matching, safe bailout */
            free(u_prune_end);
            free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
            free(l_ap); free(u_ap); free(l_ai); free(u_ai);
            return NICS_OK;
        }

        l_cnt = n - top;
        if (l_pos + l_cnt > l_cap)
        {
            size_t ncap = l_cap * 2 + l_cnt + 64;
            _uint_t *ni;
            if (ncap > max_entries + n)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return NICS_OK;
            }
            ni = (_uint_t *)realloc(l_ai, ncap * sizeof(_uint_t));
            if (!ni)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return NICS_ERR_OOM;
            }
            l_ai = ni; l_cap = ncap;
        }
        if (u_pos + 1 + u_cnt > u_cap)
        {
            size_t ncap = u_cap * 2 + u_cnt + 64;
            _uint_t *ni;
            if (ncap > max_entries + n)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return NICS_OK;
            }
            ni = (_uint_t *)realloc(u_ai, ncap * sizeof(_uint_t));
            if (!ni)
            {
                free(u_prune_end);
                free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);
                free(l_ap); free(u_ap); free(l_ai); free(u_ai);
                return NICS_ERR_OOM;
            }
            u_ai = ni; u_cap = ncap;
        }

        /* Write sorted L[k] and U[k] (slot 0 = diagonal k, rest sorted ascending!) */
        if (l_cnt > 0)
        {
            memcpy(l_ai + l_pos, xi + top, (size_t)l_cnt * sizeof(_uint_t));
            sort_uint_asc(l_ai + l_pos, l_cnt);
            l_pos += l_cnt;
        }
        l_ap[k + 1] = (_uint_t)l_pos;

        u_ai[u_pos++] = k;
        if (u_cnt > 0)
        {
            memcpy(u_ai + u_pos, u_list, (size_t)u_cnt * sizeof(_uint_t));
            sort_uint_asc(u_ai + u_pos, u_cnt);
            u_pos += u_cnt;
        }
        u_ap[k + 1] = (_uint_t)u_pos;
        u_prune_end[k] = (_uint_t)u_pos;
        u_cur[k] = u_ap[k] + 1U;

        /* Eisenstat-Liu symmetric pruning via O(1) amortized monotonic pointer u_cur[pr_row] */
        for (_uint_t q = top; q < n; ++q)
        {
            _uint_t pr_row = xi[q];
            _uint_t pe = u_prune_end[pr_row];
            _uint_t ptr = u_cur[pr_row];
            while (ptr < pe && u_ai[ptr] < k) ptr++;
            u_cur[pr_row] = ptr;
            if (ptr < pe && u_ai[ptr] == k)
                u_prune_end[pr_row] = ptr + 1U;
        }
    }
    free(u_prune_end);
    free(u_cur);
    }

SYM_LU_COMMIT:
    free(flag); free(stack); free(dfs_pos); free(xi); free(u_list);

    /* Commit flat symbolic LU into context */
    {
        size_t esz = ctx->is_complex ? 2 : 1;
        free(ctx->lu_l_ap); free(ctx->lu_l_ai); free(ctx->lu_l_ax);
        free(ctx->lu_u_ap); free(ctx->lu_u_ai); free(ctx->lu_u_ax);
        ctx->lu_l_ap = l_ap;
        ctx->lu_l_ai = l_ai;
        ctx->lu_l_ax = (_double_t *)malloc(((l_pos ? l_pos : 1) * esz) * sizeof(_double_t));
        ctx->lu_u_ap = u_ap;
        ctx->lu_u_ai = u_ai;
        ctx->lu_u_ax = (_double_t *)malloc(((u_pos ? u_pos : 1) * esz) * sizeof(_double_t));
        if (!ctx->lu_l_ax || !ctx->lu_u_ax)
        {
            return NICS_ERR_OOM;
        }

        ctx->flat_l_cap = (l_pos ? l_pos : 1);
        ctx->flat_u_cap = (u_pos ? u_pos : 1);
        ctx->flat_alloc_bytes = l_cap * sizeof(_uint_t) + ctx->flat_l_cap * esz * sizeof(_double_t)
                              + u_cap * sizeof(_uint_t) + ctx->flat_u_cap * esz * sizeof(_double_t);
    }
    ctx->nnz_l = l_pos + n;
    ctx->nnz_u = u_pos;
    ctx->use_flat_lu = 1;
    ctx->has_sym_lu = 1;

    nics_try_build_mf(ctx);
    if (!ctx->mf_valid)
    {
        nics_build_supernodes(ctx);
        nics_build_refactor_deps(ctx);
        nics_td_build(ctx);
        if (!ctx->tail_dense_valid)
            nics_et_build(ctx);
    }
    else if (ctx->mf_is_ext && nics_mf_real_ext_is_flat(ctx))
    {
        nics_et_build(ctx);
    }
    nics_btf_update_f_steps(ctx);

    ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz) +
                       (ctx->is_complex ? 6.0 : 1.0) * (double)n;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    return NICS_OK;
}

void nics_btf_update_f_steps(NicsLUContext *ctx)
{
    size_t p;
    if (!ctx || !ctx->btf_active || !ctx->btf_has_f || !ctx->btf_f_step || !ctx->btf_f_ai)
        return;
    for (p = 0; p < ctx->btf_f_nnz; ++p)
        ctx->btf_f_step[p] = ctx->col_to_step[ctx->btf_f_ai[p]];
}

void nics_btf_update_f_values(NicsLUContext *ctx, const _double_t *ax)
{
    _uint_t k, n;
    if (!ctx || !ctx->btf_active || !ctx->btf_has_f || !ctx->btf_f_ax || !ax)
        return;
    n = ctx->n;
    if (ctx->is_complex)
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t fp = ctx->btf_f_ap[k], fe = ctx->btf_f_ap[k + 1];
            double rs;
            if (fp >= fe) continue;
            rs = (ctx->row_scale ? ctx->row_scale[ctx->row_perm[k]] : 1.0) *
                 (ctx->dyn_rscale ? ctx->dyn_rscale[k] : 1.0);
            for (; fp < fe; ++fp)
            {
                _uint_t orig_c = ctx->btf_f_ai[fp];
                size_t mp = ctx->btf_f_map[fp];
                double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
                double s = rs * cs;
                ctx->btf_f_ax[2 * fp]     = s * ax[2 * mp];
                ctx->btf_f_ax[2 * fp + 1] = s * ax[2 * mp + 1];
            }
        }
    }
    else
    {
        for (k = 0; k < n; ++k)
        {
            _uint_t fp = ctx->btf_f_ap[k], fe = ctx->btf_f_ap[k + 1];
            double rs;
            if (fp >= fe) continue;
            rs = (ctx->row_scale ? ctx->row_scale[ctx->row_perm[k]] : 1.0) *
                 (ctx->dyn_rscale ? ctx->dyn_rscale[k] : 1.0);
            for (; fp < fe; ++fp)
            {
                _uint_t orig_c = ctx->btf_f_ai[fp];
                double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
                ctx->btf_f_ax[fp] = rs * ax[ctx->btf_f_map[fp]] * cs;
            }
        }
    }
}

