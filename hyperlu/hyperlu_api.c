/*
 * nicslu_api.c
 *
 * Top-level NICSLU 202110 compatible public C API:
 *   NicsLU_Initialize, NicsLU_Free, NicsLU_Analyze,
 *   NicsLU_Factorize, NicsLU_ReFactorize, NicsLU_FactorizeMatrix.
 */

#include "hyperlu_internal.h"

static void *temp_order_worker(void *arg)
{
    NicsLUContext *ctx = (NicsLUContext *)arg;
    for (;;)
    {
        int idx = __atomic_fetch_add(&ctx->par_order_next, 1, __ATOMIC_RELAXED);
        if (idx >= ctx->par_order_count) break;
        nics_run_ordering_candidate(ctx, &ctx->par_order_cands[idx]);
    }
    return NULL;
}

static void run_order_cands_parallel_temp(NicsLUContext *ctx, int count)
{
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int nt, i;
    pthread_t th[6];
    int created = 0;

    if (ncpu < 1) ncpu = 1;
    nt = (int)ncpu;
    if (nt > count) nt = count;
    if (nt > 6) nt = 6;
    if (nt <= 1)
    {
        for (i = 0; i < count; ++i)
            nics_run_ordering_candidate(ctx, &ctx->par_order_cands[i]);
        return;
    }

    for (i = 0; i < nt - 1; ++i)
    {
        if (pthread_create(&th[i], NULL, temp_order_worker, ctx) == 0)
            created++;
    }
    temp_order_worker(ctx);
    for (i = 0; i < created; ++i)
        pthread_join(th[i], NULL);
}

typedef struct BtfOrdCache
{
    _uint_t  bs;
    size_t   snz;
    uint64_t hash;
    _uint_t *sap;
    _uint_t *sai;
    _uint_t *perm;
    double   fl;
    double   nn;
    int      method;
} BtfOrdCache;

static uint64_t btf_sym_hash(_uint_t bs, size_t snz, const _uint_t *sap, const _uint_t *sai)
{
    uint64_t h = 14695981039346656037ULL;
    _uint_t i;
    size_t p;
    for (i = 0; i <= bs; ++i) { h ^= (uint64_t)sap[i]; h *= 1099511628211ULL; }
    for (p = 0; p < snz; ++p) { h ^= (uint64_t)sai[p]; h *= 1099511628211ULL; }
    return h;
}

static void set_default_cfg(_double_t cfg[NICSLU_CFG_LEN])
{
    memset(cfg, 0, NICSLU_CFG_LEN * sizeof(_double_t));
    cfg[0]  = 0.0;     /* timer disabled */
    cfg[1]  = 0.001;   /* partial pivoting threshold */
    cfg[2]  = 0.0;     /* blocked wait */
    cfg[3]  = 2.0;     /* ORDERING_BEST_PARALLEL */
    cfg[4]  = 10.0;    /* dense row threshold factor */
    cfg[5]  = 0.0;     /* static scaling disabled */
    cfg[6]  = 4.0;     /* memory pre-alloc factor */
    cfg[7]  = 1.5;     /* memory growth factor */
    cfg[8]  = 80.0;    /* supernode cols */
    cfg[9]  = 4.0;     /* supernode init rows */
    cfg[10] = 8.0;     /* pipeline param */
    cfg[11] = 0.95;    /* load balance param */
    cfg[12] = 0.0;     /* dynamic scaling disabled */
    cfg[13] = 1.0;     /* auto serial/parallel control */
    cfg[14] = 3.0;     /* max refinement iterations */
    cfg[15] = 1e-10;   /* refinement residual threshold */
    cfg[16] = 1e12;    /* condition threshold */
    cfg[17] = 5.0;     /* refactor vs factor threshold */
    cfg[18] = 0.0;     /* pivot perturbation threshold */
    cfg[19] = 2.0;     /* GC threshold */
    cfg[20] = 0.0;     /* GC interval */
    cfg[21] = 0.0;     /* sparse b solving */
    cfg[22] = 0.0;     /* >=0: select ordering by flops, <0: by nnz */
    cfg[23] = 1.0;     /* new static pivoting */
}

int NicsLU_Initialize(
    INicsLU *inst,
    _double_t **cfg,
    const _double_t **stat,
    const char **last_err)
{
    NicsLUContext *ctx;
    if (!inst) return NICS_ERR_ARGUMENT;
    *inst = NULL;

    {
        void *mem = NULL;
        if (posix_memalign(&mem, 64, sizeof(NicsLUContext)) != 0 || !mem) return NICS_ERR_OOM;
        ctx = (NicsLUContext *)mem;
        memset(ctx, 0, sizeof(NicsLUContext));
    }

    ctx->vptr = nics_get_cpp_vtable();
    set_default_cfg(ctx->cfg);
    ctx->stat[29] = 20991231.0; /* no expiration */
    ctx->stat[30] = NICSLU_CLEAN_BUILD_TIME;
    ctx->stat[31] = NICSLU_CLEAN_VERSION;
    ctx->perm_parity = 1;
    nics_arena_init(&ctx->serial_ws.arena, 256 * 1024);

    *inst = (INicsLU)ctx;
    if (cfg) *cfg = ctx->cfg;
    if (stat) *stat = ctx->stat;
    if (last_err) *last_err = ctx->last_err;
    return NICS_OK;
}

static void free_analysis_data(NicsLUContext *ctx)
{
    free(ctx->a_ai);        ctx->a_ai = NULL;
    free(ctx->a_ap);        ctx->a_ap = NULL;
    free(ctx->a_ax);        ctx->a_ax = NULL;
    free(ctx->csc_to_csr);  ctx->csc_to_csr = NULL;
    free(ctx->ax_work);     ctx->ax_work = NULL;

    free(ctx->row_perm);      ctx->row_perm = NULL;
    free(ctx->col_perm);      ctx->col_perm = NULL;
    free(ctx->row_inv);       ctx->row_inv = NULL;
    free(ctx->col_inv);       ctx->col_inv = NULL;
    free(ctx->row_perm_init); ctx->row_perm_init = NULL;
    free(ctx->col_perm_init); ctx->col_perm_init = NULL;
    free(ctx->row_scale);     ctx->row_scale = NULL;
    free(ctx->col_scale);     ctx->col_scale = NULL;
    free(ctx->dyn_rscale);    ctx->dyn_rscale = NULL;

    free(ctx->piv_col);     ctx->piv_col = NULL;
    free(ctx->col_to_step); ctx->col_to_step = NULL;
    free(ctx->b_ai);        ctx->b_ai = NULL;
    free(ctx->b_ap);        ctx->b_ap = NULL;
    free(ctx->b_map);       ctx->b_map = NULL;
    free(ctx->b_step);      ctx->b_step = NULL;

    free(ctx->etree);       ctx->etree = NULL;
    free(ctx->row_level);   ctx->row_level = NULL;
    free(ctx->level_ptr);   ctx->level_ptr = NULL;
    free(ctx->level_rows);  ctx->level_rows = NULL;
    free(ctx->dep_head);    ctx->dep_head = NULL;
    free(ctx->dep_list);    ctx->dep_list = NULL;
    free(ctx->in_deg_init); ctx->in_deg_init = NULL;

    free(ctx->rows);        ctx->rows = NULL;
    free(ctx->diag_inv);    ctx->diag_inv = NULL;
    free(ctx->sym_prune);   ctx->sym_prune = NULL;
    free(ctx->par_row_done); ctx->par_row_done = NULL;

    nics_free_supernodes(ctx);
    nics_inc_free(ctx);
    nics_reuse_solve_free(ctx);
    free(ctx->lu_l_ap);     ctx->lu_l_ap = NULL;
    free(ctx->lu_l_ai);     ctx->lu_l_ai = NULL;
    free(ctx->lu_l_ax);     ctx->lu_l_ax = NULL;
    free(ctx->lu_u_ap);     ctx->lu_u_ap = NULL;
    free(ctx->lu_u_ai);     ctx->lu_u_ai = NULL;
    free(ctx->lu_u_ax);     ctx->lu_u_ax = NULL;
    ctx->flat_l_cap = 0;
    ctx->flat_u_cap = 0;
    ctx->flat_alloc_bytes = 0;

    free(ctx->solve_y);     ctx->solve_y = NULL;
    free(ctx->solve_z);     ctx->solve_z = NULL;
    free(ctx->refine_r);    ctx->refine_r = NULL;
    free(ctx->refine_dx);   ctx->refine_dx = NULL;

    free(ctx->btf_ptr);     ctx->btf_ptr = NULL;
    free(ctx->btf_blk_of);  ctx->btf_blk_of = NULL;
    free(ctx->btf_f_ap);    ctx->btf_f_ap = NULL;
    free(ctx->btf_f_ai);    ctx->btf_f_ai = NULL;
    free(ctx->btf_f_step);  ctx->btf_f_step = NULL;
    free(ctx->btf_f_map);   ctx->btf_f_map = NULL;
    free(ctx->btf_f_ax);    ctx->btf_f_ax = NULL;
    ctx->btf_active = 0;
    ctx->btf_has_f = 0;
    ctx->btf_nblocks = 0;
    ctx->btf_f_nnz = 0;

    ctx->misc_mem_bytes = 0;
    ctx->analyzed = 0;
    ctx->factorized = 0;
    ctx->use_flat_lu = 0;
    ctx->has_sym_deps = 0;
    ctx->sym_lu_exact_sym = 0;
}

int NicsLU_Free(INicsLU inst)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;

    NicsLU_DestroyThreads(inst);
    nics_reset_factors(ctx);
    free_analysis_data(ctx);
    nics_ws_destroy(&ctx->serial_ws);
    free(ctx);
    return NICS_OK;
}

static int apply_input_ax(NicsLUContext *ctx, const _double_t *ax_in, const _double_t **out_csr_ax)
{
    if (!ctx->is_column_major)
    {
        *out_csr_ax = ax_in;
        return NICS_OK;
    }
    if (!ctx->ax_work) return NICS_ERR_OOM;
    {
        size_t i, nnz = ctx->nnz;
        if (ctx->is_complex)
        {
            for (i = 0; i < nnz; ++i)
            {
                _uint_t src = ctx->csc_to_csr[i];
                ctx->ax_work[2 * i]     = ax_in[2 * src];
                ctx->ax_work[2 * i + 1] = ax_in[2 * src + 1];
            }
        }
        else
        {
            for (i = 0; i < nnz; ++i)
                ctx->ax_work[i] = ax_in[ctx->csc_to_csr[i]];
        }
        *out_csr_ax = ctx->ax_work;
    }
    return NICS_OK;
}

int NicsLU_Analyze(
    INicsLU inst,
    _uint_t n,
    const _double_t ax[],
    const _uint_t ai[],
    const _uint_t ap[],
    _matrix_type_t mtype,
    _uint_t row_perm[],
    _uint_t col_perm[],
    _double_t row_scale[],
    _double_t col_scale[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    int ret, is_cplx, is_col, ord_mode, chosen_ord = ORDERING_NATURAL;
    size_t nnz = 0, i;
    double t0 = 0.0;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    _uint_t *row_match = NULL, *col_match = NULL;
    _uint_t *ord_perm = NULL;
    _uint_t sing_row = 0;
    _uint_t dense_thresh = 0;
    _uint_t best_etree_h = 0;
    double best_flops = 0.0, best_nnz = 0.0;
    const _double_t *csr_ax = NULL;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ai || !ap) return NICS_ERR_ARGUMENT;
    if (mtype < MATRIX_ROW_REAL || mtype > MATRIX_COLUMN_COMPLEX) return NICS_ERR_ARGUMENT;

    is_cplx = (mtype == MATRIX_ROW_COMPLEX || mtype == MATRIX_COLUMN_COMPLEX);
    is_col  = (mtype == MATRIX_COLUMN_REAL || mtype == MATRIX_COLUMN_COMPLEX);

    ret = nics_check_matrix(n, ax, ai, ap, is_cplx, &nnz, ctx->last_err, sizeof(ctx->last_err));
    if (ret != NICS_OK) return ret;

    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();

    /* Reset previous analysis */
    nics_reset_factors(ctx);
    free_analysis_data(ctx);

    ctx->n = n;
    ctx->nnz = nnz;
    ctx->is_complex = is_cplx;
    ctx->is_column_major = is_col;
    ctx->stat[14] = 0.0;
    ctx->stat[15] = 0.0;

    if (n == 0)
    {
        ctx->analyzed = 1;
        return NICS_OK;
    }

    /* Copy matrix pattern as CSR (convert CSC -> CSR with index map if column-major) */
    if (is_col)
    {
        ret = nics_build_csc_to_csr_map(n, ap, ai, &ctx->a_ap, &ctx->a_ai, &ctx->csc_to_csr);
        if (ret != NICS_OK) return ret;
        ctx->ax_work = (_double_t *)malloc((nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(_double_t));
        if (!ctx->ax_work) return NICS_ERR_OOM;
        if (ax) apply_input_ax(ctx, ax, &csr_ax);
        ctx->misc_mem_bytes += ((size_t)n + 1 + 2 * (nnz ? nnz : 1)) * sizeof(_uint_t) +
                               (nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(_double_t);
    }
    else
    {
        ctx->a_ap = (_uint_t *)nics_malloc(ctx, ((size_t)n + 1) * sizeof(_uint_t));
        ctx->a_ai = (_uint_t *)nics_malloc(ctx, (nnz ? nnz : 1) * sizeof(_uint_t));
        if (!ctx->a_ap || !ctx->a_ai) return NICS_ERR_OOM;
        memcpy(ctx->a_ap, ap, ((size_t)n + 1) * sizeof(_uint_t));
        if (nnz > 0) memcpy(ctx->a_ai, ai, nnz * sizeof(_uint_t));
        csr_ax = ax;
    }

    /* Allocate permutation, scaling, and row factor metadata */
    ctx->row_perm      = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_perm      = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_inv       = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_inv       = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_perm_init = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_perm_init = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->row_scale     = (_double_t *)nics_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->col_scale     = (_double_t *)nics_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->dyn_rscale    = (_double_t *)nics_malloc(ctx, (size_t)n * sizeof(_double_t));
    ctx->piv_col       = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->col_to_step   = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->rows          = (NicsRowFactor *)nics_calloc(ctx, (size_t)n, sizeof(NicsRowFactor));
    ctx->diag_inv      = (_double_t *)nics_calloc(ctx, (size_t)n * (is_cplx ? 2 : 1), sizeof(_double_t));
    ctx->sym_prune     = (_uint_t *)nics_malloc(ctx, (size_t)n * sizeof(_uint_t));
    ctx->par_row_done  = (_uint_t *)nics_calloc(ctx, (size_t)n, sizeof(_uint_t));
    row_match          = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    col_match          = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    ord_perm           = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));

    if (!ctx->row_perm || !ctx->col_perm || !ctx->row_inv || !ctx->col_inv ||
        !ctx->row_perm_init || !ctx->col_perm_init || !ctx->row_scale || !ctx->col_scale ||
        !ctx->dyn_rscale || !ctx->piv_col || !ctx->col_to_step || !ctx->rows ||
        !ctx->diag_inv || !ctx->sym_prune || !ctx->par_row_done || !row_match || !col_match || !ord_perm)
    {
        free(row_match); free(col_match); free(ord_perm);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        ctx->row_scale[i] = 1.0;
        ctx->col_scale[i] = 1.0;
        ctx->dyn_rscale[i] = 1.0;
    }

    ord_mode = (int)ctx->cfg[3];

    if (ord_mode == ORDERING_USER && row_perm && col_perm)
    {
        /* Validate user permutation */
        _uint_t *seen_r = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        _uint_t *seen_c = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
        if (!seen_r || !seen_c)
        { free(seen_r); free(seen_c); free(row_match); free(col_match); free(ord_perm); return NICS_ERR_OOM; }
        for (i = 0; i < n; ++i)
        {
            if (row_perm[i] >= n || col_perm[i] >= n || seen_r[row_perm[i]] || seen_c[col_perm[i]])
            { free(seen_r); free(seen_c); free(row_match); free(col_match); free(ord_perm); return NICS_ERR_ARGUMENT; }
            seen_r[row_perm[i]] = 1;
            seen_c[col_perm[i]] = 1;
            ctx->row_perm[i] = row_perm[i];
            ctx->col_perm[i] = col_perm[i];
        }
        free(seen_r); free(seen_c);
        chosen_ord = ORDERING_USER;
    }
    else
    {
        int used_mc64 = 0;
        /* Step 1: Maximum-product weighted matching (MC64) or unweighted transversal */
        if (ctx->cfg[23] != 0.0 && csr_ax)
        {
            ret = nics_mc64_matching(n, ctx->a_ap, ctx->a_ai, csr_ax, is_cplx,
                                     row_match, col_match, ctx->row_scale, ctx->col_scale,
                                     &sing_row, &used_mc64);
        }
        else
        {
            ret = nics_max_matching(n, ctx->a_ap, ctx->a_ai, row_match, col_match, &sing_row);
        }
        if (ret != NICS_OK)
        {
            ctx->stat[18] = (double)sing_row;
            nics_set_err(ctx, "matrix is structurally singular");
            free(row_match); free(col_match); free(ord_perm);
            return ret;
        }

        /* Step 2: Static equilibration scaling (MC64 dual scaling OR cfg[5] != 0 Ruiz) */
        ctx->has_static_scale = (used_mc64 || ctx->cfg[5] != 0.0) && csr_ax ? 1 : 0;
        if (ctx->has_static_scale)
        {
            if (used_mc64)
            {
                for (i = 0; i < n; ++i)
                {
                    if (nics_is_bad_double(ctx->row_scale[i]) || ctx->row_scale[i] <= 0.0) ctx->row_scale[i] = 1.0;
                    if (nics_is_bad_double(ctx->col_scale[i]) || ctx->col_scale[i] <= 0.0) ctx->col_scale[i] = 1.0;
                }
            }
            else
            {
                nics_static_scaling(n, ctx->a_ap, ctx->a_ai, csr_ax, is_cplx,
                                    row_match, col_match, ctx->row_scale, ctx->col_scale,
                                    (int)ctx->cfg[23]);
            }
        }

        /* Step 2.5: True Iterative Tarjan BTF block-triangular decomposition!
         * When nblocks > 1 (e.g. MNA circuits with voltage sources/inductors/subcircuits),
         * singletons are solved with ZERO fill, cross-block entries go into separate F,
         * and each nontrivial SCC block is ordered and factorized independently! */
        _uint_t btf_nblocks_raw = 1;
        if (ord_mode != ORDERING_NATURAL)
        {
            _uint_t *btf_perm = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
            _uint_t *btf_ptr  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
            _uint_t nblocks = 0;
            if (btf_perm && btf_ptr &&
                nics_btf_scc(n, ctx->a_ap, ctx->a_ai, col_match, btf_perm, btf_ptr, &nblocks) == NICS_OK &&
                nblocks > 1)
            {
                _uint_t bi_chk, max_bs = 0;
                btf_nblocks_raw = nblocks;
                for (bi_chk = 0; bi_chk < nblocks; ++bi_chk)
                {
                    _uint_t bsz = btf_ptr[bi_chk + 1] - btf_ptr[bi_chk];
                    if (bsz > max_bs) max_bs = bsz;
                }
                /* Skip BTF if a single dominant SCC contains >= 85% of rows (avoids disabling MF
                 * on irreducible meshes with a few decoupled boundary/Dirichlet rows). */
                if (n >= 2000 && (double)max_bs >= 0.85 * (double)n)
                    nblocks = 1;
            }
            if (btf_perm && btf_ptr && nblocks > 1)
            {
                _uint_t bi, *blk_of = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
                _uint_t *g2l = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
                _uint_t *saved_ptr = (_uint_t *)malloc(((size_t)nblocks + 1) * sizeof(_uint_t));
                if (blk_of && g2l && saved_ptr)
                {
                    double tot_fl = 0.0, tot_nn = 0.0;
                    BtfOrdCache bcache[8];
                    int nbcache = 0;
                    memset(bcache, 0, sizeof(bcache));
                    memcpy(saved_ptr, btf_ptr, ((size_t)nblocks + 1) * sizeof(_uint_t));
                    for (bi = 0; bi < n; ++bi) g2l[bi] = NICS_EMPTY;
                    for (bi = 0; bi < nblocks; ++bi)
                    {
                        _uint_t q;
                        for (q = btf_ptr[bi]; q < btf_ptr[bi + 1]; ++q)
                            blk_of[btf_perm[q]] = bi;
                    }

                    for (bi = 0; bi < nblocks; ++bi)
                    {
                        _uint_t s0 = btf_ptr[bi], s1 = btf_ptr[bi + 1], bs = s1 - s0;
                        if (bs <= 2)
                        {
                            _uint_t q;
                            for (q = 0; q < bs; ++q) ord_perm[s0 + q] = btf_perm[s0 + q];
                            tot_nn += (double)(bs * bs);
                        }
                        else
                        {
                            _uint_t q, *sub_ap, *sub_ai, *sub_sap = NULL, *sub_sai = NULL, *sub_perm;
                            size_t snz = 0, sp = 0;
                            for (q = 0; q < bs; ++q) g2l[btf_perm[s0 + q]] = q;
                            for (q = 0; q < bs; ++q)
                            {
                                _uint_t u = btf_perm[s0 + q], r = col_match[u];
                                size_t p;
                                for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
                                    if (g2l[ctx->a_ai[p]] != NICS_EMPTY) snz++;
                            }
                            sub_ap   = (_uint_t *)malloc(((size_t)bs + 1) * sizeof(_uint_t));
                            sub_ai   = (_uint_t *)malloc((snz ? snz : 1) * sizeof(_uint_t));
                            sub_perm = (_uint_t *)malloc((size_t)bs * sizeof(_uint_t));
                            if (sub_ap && sub_ai && sub_perm)
                            {
                                sub_ap[0] = 0;
                                for (q = 0; q < bs; ++q)
                                {
                                    _uint_t u = btf_perm[s0 + q], r = col_match[u];
                                    size_t p;
                                    for (p = ctx->a_ap[r]; p < ctx->a_ap[r + 1]; ++p)
                                    {
                                        _uint_t lv = g2l[ctx->a_ai[p]];
                                        if (lv != NICS_EMPTY) sub_ai[sp++] = lv;
                                    }
                                    sub_ap[q + 1] = (_uint_t)sp;
                                }
                                if (nics_build_sym_pattern(bs, sub_ap, sub_ai, NULL, NULL, &sub_sap, &sub_sai) == NICS_OK)
                                {
                                    _uint_t dth = (ctx->cfg[4] > 0.0) ? (_uint_t)(ctx->cfg[4] * sqrt((double)bs)) : bs;
                                    double blk_fl = 0.0, blk_nn = 0.0;
                                    int blk_method = chosen_ord;
                                    int cache_hit = 0, cacheable = 0;
                                    size_t s_snz = (size_t)sub_sap[bs];
                                    uint64_t bhash = 0;
                                    if (dth < 16) dth = 16;
                                    if (bs >= 64U && s_snz <= 2000000ULL)
                                    {
                                        int ci;
                                        cacheable = 1;
                                        bhash = btf_sym_hash(bs, s_snz, sub_sap, sub_sai);
                                        for (ci = 0; ci < nbcache; ++ci)
                                        {
                                            if (bcache[ci].bs == bs && bcache[ci].snz == s_snz && bcache[ci].hash == bhash &&
                                                memcmp(bcache[ci].sap, sub_sap, ((size_t)bs + 1U) * sizeof(_uint_t)) == 0 &&
                                                (s_snz == 0 || memcmp(bcache[ci].sai, sub_sai, s_snz * sizeof(_uint_t)) == 0))
                                            {
                                                memcpy(sub_perm, bcache[ci].perm, (size_t)bs * sizeof(_uint_t));
                                                blk_fl = bcache[ci].fl;
                                                blk_nn = bcache[ci].nn;
                                                blk_method = bcache[ci].method;
                                                if (bs > 8) chosen_ord = blk_method;
                                                cache_hit = 1;
                                                break;
                                            }
                                        }
                                    }
                                    if (!cache_hit && ord_mode >= ORDERING_AMD && ord_mode <= ORDERING_AMDF)
                                    {
                                        _uint_t eh = 0;
                                        nics_compute_ordering_and_cost(ord_mode, bs, sub_sap, sub_sai, dth, sub_perm,
                                                                       &eh, &blk_fl, &blk_nn);
                                        blk_method = ord_mode;
                                        chosen_ord = ord_mode;
                                    }
                                    else if (!cache_hit)
                                    {
                                        static const int bm[6] = { ORDERING_AMDF, ORDERING_AMO2, ORDERING_AMO3,
                                                                   ORDERING_AMO1, ORDERING_AMM, ORDERING_AMD };
                                        NicsOrderCand bcands[6];
                                        int m_i, b_c = -1, n_bc = 6;
                                        double bfl = 1e300;
                                        int use_nnz = (ctx->cfg[22] < 0.0);
                                        memset(bcands, 0, sizeof(bcands));
                                        for (m_i = 0; m_i < 6; ++m_i) bcands[m_i].method = bm[m_i];
                                        if (ord_mode == ORDERING_BEST_PARALLEL)
                                        {
                                            if (sub_sap[bs] < 60000U)
                                            {
                                                _uint_t *bp0 = (_uint_t *)malloc((size_t)bs * sizeof(_uint_t));
                                                double fl_eff;
                                                bcands[0].perm = bp0;
                                                bcands[0].status = NICS_ERR_OOM;
                                                if (bp0 && nics_compute_ordering_and_cost(ORDERING_AMDF, bs, sub_sap, sub_sai, dth, bp0,
                                                                                          &bcands[0].etree_height, &bcands[0].pred_flops,
                                                                                          &bcands[0].pred_nnz) == NICS_OK)
                                                {
                                                    bcands[0].status = NICS_OK;
                                                }
                                                fl_eff = bcands[0].pred_flops * (ctx->is_complex ? 4.0 : 1.0);
                                                if (bcands[0].status == NICS_OK && fl_eff < 3.5e7)
                                                {
                                                    n_bc = 1;
                                                }
                                                else
                                                {
                                                    _uint_t saved_n = ctx->n;
                                                    _uint_t saved_sym_n = ctx->par_sym_n;
                                                    _uint_t saved_orig_n = ctx->par_orig_n;
                                                    const _uint_t *saved_vwgt = ctx->par_sym_vwgt;
                                                    _uint_t *saved_rpi = ctx->row_perm_init;
                                                    double seed_fl = (bcands[0].status == NICS_OK) ? bcands[0].pred_flops : 1e300;
                                                    uint64_t seed_bits;
                                                    memcpy(&seed_bits, &seed_fl, sizeof(double));
                                                    n_bc = 4;
                                                    if (ctx->is_complex)
                                                    {
                                                        bcands[1].method = ORDERING_AMO1;
                                                        bcands[2].method = ORDERING_AMO3;
                                                        bcands[3].method = ORDERING_AMD;
                                                    }
                                                    else
                                                    {
                                                        bcands[1].method = ORDERING_AMO2;
                                                        bcands[2].method = ORDERING_AMO3;
                                                        bcands[3].method = ORDERING_AMO1;
                                                    }
                                                    ctx->n = bs;
                                                    ctx->row_perm_init = NULL;
                                                    ctx->par_sym_ap = sub_sap;
                                                    ctx->par_sym_ai = sub_sai;
                                                    ctx->par_sym_n = bs;
                                                    ctx->par_orig_n = bs;
                                                    ctx->par_sym_vwgt = NULL;
                                                    ctx->par_dense_thresh = dth;
                                                    ctx->par_order_cands = &bcands[1];
                                                    ctx->par_order_count = 3;
                                                    ctx->par_order_next = 0;
                                                    ctx->par_order_abort_nd = 0;
                                                    ctx->par_order_amd_done = 0;
                                                    ctx->par_order_amd_total = 0;
                                                    ctx->par_order_allow_lb_prune = (!use_nnz && bcands[0].status == NICS_OK) ? 1 : 0;
                                                    ctx->par_order_best_fl_bits = seed_bits;
                                                    if (bs >= 256 && ctx->threads_created && ctx->pool_size > 1)
                                                    {
                                                        ctx->active_threads = (ctx->pool_size < 3) ? ctx->pool_size : 3;
                                                        nics_parallel_dispatch(ctx, NICS_JOB_ORDERING);
                                                    }
                                                    else if (bs >= 256)
                                                    {
                                                        run_order_cands_parallel_temp(ctx, 3);
                                                    }
                                                    else
                                                    {
                                                        for (m_i = 1; m_i < n_bc; ++m_i)
                                                            nics_run_ordering_candidate(ctx, &bcands[m_i]);
                                                    }
                                                    ctx->n = saved_n;
                                                    ctx->par_sym_n = saved_sym_n;
                                                    ctx->par_orig_n = saved_orig_n;
                                                    ctx->par_sym_vwgt = saved_vwgt;
                                                    ctx->row_perm_init = saved_rpi;
                                                }
                                            }
                                            else
                                            {
                                                _uint_t saved_n = ctx->n;
                                                _uint_t saved_sym_n = ctx->par_sym_n;
                                                _uint_t saved_orig_n = ctx->par_orig_n;
                                                const _uint_t *saved_vwgt = ctx->par_sym_vwgt;
                                                _uint_t *saved_rpi = ctx->row_perm_init;
                                                double inf_fl = 1e300;
                                                uint64_t inf_bits;
                                                memcpy(&inf_bits, &inf_fl, sizeof(double));
                                                n_bc = 4;
                                                bcands[0].method = ORDERING_AMDF;
                                                if (ctx->is_complex)
                                                {
                                                    bcands[1].method = ORDERING_AMO1;
                                                    bcands[2].method = ORDERING_AMO3;
                                                    bcands[3].method = ORDERING_AMD;
                                                }
                                                else
                                                {
                                                    bcands[1].method = ORDERING_AMO2;
                                                    bcands[2].method = ORDERING_AMO3;
                                                    bcands[3].method = ORDERING_AMO1;
                                                }
                                                ctx->n = bs;
                                                ctx->row_perm_init = NULL;
                                                ctx->par_sym_ap = sub_sap;
                                                ctx->par_sym_ai = sub_sai;
                                                ctx->par_sym_n = bs;
                                                ctx->par_orig_n = bs;
                                                ctx->par_sym_vwgt = NULL;
                                                ctx->par_dense_thresh = dth;
                                                ctx->par_order_cands = bcands;
                                                ctx->par_order_count = 4;
                                                ctx->par_order_next = 0;
                                                ctx->par_order_abort_nd = 0;
                                                ctx->par_order_amd_done = 0;
                                                ctx->par_order_amd_total = 0;
                                                ctx->par_order_allow_lb_prune = !use_nnz;
                                                ctx->par_order_best_fl_bits = inf_bits;
                                                if (bs >= 256 && ctx->threads_created && ctx->pool_size > 1)
                                                {
                                                    ctx->active_threads = (ctx->pool_size < 4) ? ctx->pool_size : 4;
                                                    nics_parallel_dispatch(ctx, NICS_JOB_ORDERING);
                                                }
                                                else if (bs >= 256)
                                                {
                                                    run_order_cands_parallel_temp(ctx, 4);
                                                }
                                                else
                                                {
                                                    for (m_i = 0; m_i < n_bc; ++m_i)
                                                        nics_run_ordering_candidate(ctx, &bcands[m_i]);
                                                }
                                                ctx->n = saved_n;
                                                ctx->par_sym_n = saved_sym_n;
                                                ctx->par_orig_n = saved_orig_n;
                                                ctx->par_sym_vwgt = saved_vwgt;
                                                ctx->row_perm_init = saved_rpi;
                                            }
                                        }
                                        else
                                        {
                                            for (m_i = 0; m_i < 6; ++m_i)
                                            {
                                                _uint_t *bp = (_uint_t *)malloc((size_t)bs * sizeof(_uint_t));
                                                _uint_t eh = 0;
                                                bcands[m_i].perm = bp;
                                                bcands[m_i].status = NICS_ERR_OOM;
                                                if (bp && nics_compute_ordering_and_cost(bm[m_i], bs, sub_sap, sub_sai, dth, bp, &eh,
                                                                                         &bcands[m_i].pred_flops, &bcands[m_i].pred_nnz) == NICS_OK)
                                                {
                                                    bcands[m_i].status = NICS_OK;
                                                }
                                            }
                                        }
                                        for (m_i = 0; m_i < n_bc; ++m_i)
                                        {
                                            if (bcands[m_i].status != NICS_OK || !bcands[m_i].perm) continue;
                                            double metric = use_nnz ? bcands[m_i].pred_nnz : bcands[m_i].pred_flops;
                                            if (b_c < 0 || metric < bfl)
                                            {
                                                bfl = metric;
                                                b_c = m_i;
                                                blk_fl = bcands[m_i].pred_flops;
                                                blk_nn = bcands[m_i].pred_nnz;
                                                memcpy(sub_perm, bcands[m_i].perm, (size_t)bs * sizeof(_uint_t));
                                            }
                                        }
                                        if (b_c >= 0)
                                        {
                                            blk_method = bcands[b_c].method;
                                            if (bs > 8) chosen_ord = blk_method;
                                        }
                                        for (m_i = 0; m_i < n_bc; ++m_i) free(bcands[m_i].perm);
                                    }
                                    if (!cache_hit && cacheable && nbcache < 8)
                                    {
                                        _uint_t *csap = (_uint_t *)malloc(((size_t)bs + 1U) * sizeof(_uint_t));
                                        _uint_t *csai = (_uint_t *)malloc((s_snz ? s_snz : 1U) * sizeof(_uint_t));
                                        _uint_t *cperm = (_uint_t *)malloc((size_t)bs * sizeof(_uint_t));
                                        if (csap && csai && cperm)
                                        {
                                            memcpy(csap, sub_sap, ((size_t)bs + 1U) * sizeof(_uint_t));
                                            if (s_snz > 0) memcpy(csai, sub_sai, s_snz * sizeof(_uint_t));
                                            memcpy(cperm, sub_perm, (size_t)bs * sizeof(_uint_t));
                                            bcache[nbcache].bs = bs;
                                            bcache[nbcache].snz = s_snz;
                                            bcache[nbcache].hash = bhash;
                                            bcache[nbcache].sap = csap;
                                            bcache[nbcache].sai = csai;
                                            bcache[nbcache].perm = cperm;
                                            bcache[nbcache].fl = blk_fl;
                                            bcache[nbcache].nn = blk_nn;
                                            bcache[nbcache].method = blk_method;
                                            nbcache++;
                                        }
                                        else
                                        {
                                            free(csap); free(csai); free(cperm);
                                        }
                                    }
                                    tot_fl += blk_fl;
                                    tot_nn += blk_nn;
                                    for (q = 0; q < bs; ++q) ord_perm[s0 + q] = btf_perm[s0 + sub_perm[q]];
                                    free(sub_sap); free(sub_sai);
                                }
                                else
                                {
                                    for (q = 0; q < bs; ++q) ord_perm[s0 + q] = btf_perm[s0 + q];
                                }
                            }
                            else
                            {
                                for (q = 0; q < bs; ++q) ord_perm[s0 + q] = btf_perm[s0 + q];
                            }
                            free(sub_ap); free(sub_ai); free(sub_perm);
                            for (q = 0; q < bs; ++q) g2l[btf_perm[s0 + q]] = NICS_EMPTY;
                        }
                    }
                    for (int ci = 0; ci < nbcache; ++ci)
                    {
                        free(bcache[ci].sap);
                        free(bcache[ci].sai);
                        free(bcache[ci].perm);
                    }
                    free(g2l);
                    free(btf_perm);
                    free(btf_ptr);
                    ctx->btf_active = 1;
                    ctx->btf_nblocks = nblocks;
                    ctx->btf_ptr = saved_ptr;
                    ctx->btf_blk_of = blk_of;
                    best_flops = tot_fl;
                    best_nnz = tot_nn;
                    for (i = 0; i < n; ++i)
                    {
                        _uint_t c = ord_perm[i];
                        ctx->col_perm[i] = c;
                        ctx->row_perm[i] = col_match[c];
                    }
                    goto BTF_ORDER_DONE;
                }
                free(blk_of);
                free(g2l);
                free(saved_ptr);
            }
            free(btf_perm);
            free(btf_ptr);
        }

        /* Step 3: Build symmetrized pattern G(P_match A + (P_match A)^T)
         * where row_match_inv[c] = r (places matched pair (r, c) on diagonal c!) */
        ret = nics_build_sym_pattern(n, ctx->a_ap, ctx->a_ai, col_match, NULL, &sym_ap, &sym_ai);
        if (ret != NICS_OK)
        {
            free(row_match); free(col_match); free(ord_perm);
            return ret;
        }

        /* Dense row threshold: cfg[4] * sqrt(n) */
        if (ctx->cfg[4] > 0.0)
            dense_thresh = (_uint_t)(ctx->cfg[4] * sqrt((double)n));
        else
            dense_thresh = n;
        if (dense_thresh < 16) dense_thresh = 16;

        /* Step 4: Ordering selection */
        if (ord_mode == ORDERING_NATURAL)
        {
            for (i = 0; i < n; ++i) ord_perm[i] = (_uint_t)i;
            chosen_ord = ORDERING_NATURAL;
            nics_estimate_ordering_cost(n, sym_ap, sym_ai, ord_perm,
                                        &best_etree_h, &best_flops, &best_nnz);
        }
        else if (ord_mode >= ORDERING_AMD && ord_mode <= ORDERING_AMDF)
        {
            ret = nics_compute_ordering_and_cost(ord_mode, n, sym_ap, sym_ai, dense_thresh, ord_perm,
                                                 &best_etree_h, &best_flops, &best_nnz);
            if (ret != NICS_OK)
            {
                free(sym_ap); free(sym_ai); free(row_match); free(col_match); free(ord_perm);
                return ret;
            }
            chosen_ord = ord_mode;
        }
        else
        {
            /* ORDERING_BEST_PARALLEL (2) or ORDERING_BEST_SEQUENTIAL (3):
             * Evaluate built-in AMD variants (+ FM ND+CCAMD for large bounded-degree meshes) */
            static const int cand_methods[7] = {
                NICS_ORD_ND, ORDERING_AMDF, ORDERING_AMD, ORDERING_AMM,
                ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMO1
            };
            static const int cand_large_nd[4] = {
                NICS_ORD_ND, ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMDF
            };
            static const int cand_large_amd[3] = {
                ORDERING_AMO2, ORDERING_AMO3, ORDERING_AMDF
            };
            NicsOrderCand cands[7];
            int use_nd = 0;
            if (ord_mode == ORDERING_BEST_PARALLEL && n >= 15000 &&
                !(used_mc64 && btf_nblocks_raw > 100U))
            {
                _uint_t max_d = 0, vi;
                double avg_d = (double)sym_ap[n] / (double)n;
                for (vi = 0; vi < n; ++vi)
                {
                    _uint_t dv = sym_ap[vi + 1] - sym_ap[vi];
                    if (dv > max_d) max_d = dv;
                }
                if (max_d <= 256U && avg_d <= 96.0)
                    use_nd = 1;
            }
            int n_cands, c, best_c = -1;
            int use_nnz = (ctx->cfg[22] < 0.0);
            NicsCompGraph cg;
            const _uint_t *ord_sap, *ord_sai, *ord_vwgt;
            _uint_t ord_n;
            double inf_fl = 1e300;
            uint64_t inf_bits;
            memcpy(&inf_bits, &inf_fl, sizeof(double));
            memset(cands, 0, sizeof(cands));
            memset(&cg, 0, sizeof(cg));
            nics_compress_sym_graph(n, sym_ap, sym_ai, &cg);
            ord_sap  = cg.active ? cg.ap   : sym_ap;
            ord_sai  = cg.active ? cg.ai   : sym_ai;
            ord_n    = cg.active ? cg.n_comp : n;
            ord_vwgt = cg.active ? cg.vwgt : NULL;

            ctx->par_sym_ap = (_uint_t *)ord_sap;
            ctx->par_sym_ai = (_uint_t *)ord_sai;
            ctx->par_sym_n = ord_n;
            ctx->par_orig_n = n;
            ctx->par_sym_vwgt = ord_vwgt;
            ctx->par_mat_ap = ctx->a_ap;
            ctx->par_mat_ai = ctx->a_ai;
            ctx->par_dense_thresh = dense_thresh;
            /* Temporarily store col_match in row_perm_init for worker cost estimation */
            memcpy(ctx->row_perm_init, col_match, (size_t)n * sizeof(_uint_t));
            ctx->par_order_abort_nd = 0;
            ctx->par_order_amd_done = 0;
            ctx->par_order_amd_total = 0;
            ctx->par_order_allow_lb_prune = 0;
            ctx->par_order_best_fl_bits = inf_bits;

            if (ord_mode == ORDERING_BEST_PARALLEL && !use_nd && n < 20000)
            {
                if (sym_ap[n] < 60000U)
                {
                    double fl_eff;
                    cands[0].method = ORDERING_AMDF;
                    nics_run_ordering_candidate(ctx, &cands[0]);
                    fl_eff = cands[0].pred_flops * (ctx->is_complex ? 4.0 : 1.0);
                    if (cands[0].status == NICS_OK && fl_eff < 3.5e7)
                    {
                        n_cands = 1;
                    }
                    else
                    {
                        n_cands = 4;
                        if (ctx->is_complex)
                        {
                            cands[1].method = ORDERING_AMO1;
                            cands[2].method = ORDERING_AMO3;
                            cands[3].method = ORDERING_AMD;
                        }
                        else
                        {
                            cands[1].method = ORDERING_AMO2;
                            cands[2].method = ORDERING_AMO3;
                            cands[3].method = ORDERING_AMO1;
                        }
                        if (cands[0].status == NICS_OK)
                        {
                            uint64_t sb;
                            memcpy(&sb, &cands[0].pred_flops, sizeof(double));
                            ctx->par_order_best_fl_bits = sb;
                            ctx->par_order_allow_lb_prune = !use_nnz;
                        }
                        ctx->par_order_cands = &cands[1];
                        ctx->par_order_count = 3;
                        ctx->par_order_next = 0;
                        if (ctx->threads_created && ctx->pool_size > 1 && n >= 256)
                        {
                            ctx->active_threads = (ctx->pool_size < 3) ? ctx->pool_size : 3;
                            nics_parallel_dispatch(ctx, NICS_JOB_ORDERING);
                        }
                        else if (n >= 256)
                        {
                            run_order_cands_parallel_temp(ctx, 3);
                        }
                        else
                        {
                            for (c = 1; c < n_cands; ++c)
                                nics_run_ordering_candidate(ctx, &cands[c]);
                        }
                    }
                }
                else
                {
                    n_cands = 4;
                    cands[0].method = ORDERING_AMDF;
                    if (ctx->is_complex)
                    {
                        cands[1].method = ORDERING_AMO1;
                        cands[2].method = ORDERING_AMO3;
                        cands[3].method = ORDERING_AMD;
                    }
                    else
                    {
                        cands[1].method = ORDERING_AMO2;
                        cands[2].method = ORDERING_AMO3;
                        cands[3].method = ORDERING_AMO1;
                    }
                    ctx->par_order_best_fl_bits = inf_bits;
                    ctx->par_order_allow_lb_prune = !use_nnz;
                    ctx->par_order_cands = cands;
                    ctx->par_order_count = 4;
                    ctx->par_order_next = 0;
                    if (ctx->threads_created && ctx->pool_size > 1 && n >= 256)
                    {
                        ctx->active_threads = (ctx->pool_size < 4) ? ctx->pool_size : 4;
                        nics_parallel_dispatch(ctx, NICS_JOB_ORDERING);
                    }
                    else if (n >= 256)
                    {
                        run_order_cands_parallel_temp(ctx, 4);
                    }
                    else
                    {
                        for (c = 0; c < n_cands; ++c)
                            nics_run_ordering_candidate(ctx, &cands[c]);
                    }
                }
            }
            else
            {
                if (ord_mode == ORDERING_BEST_PARALLEL && n >= 15000 && use_nd)
                {
                    n_cands = 4;
                    for (c = 0; c < n_cands; ++c) cands[c].method = cand_large_nd[c];
                    ctx->par_order_amd_total = 3;
                    ctx->par_order_allow_lb_prune = !use_nnz;
                }
                else if (ord_mode == ORDERING_BEST_PARALLEL && n >= 20000)
                {
                    n_cands = 3;
                    for (c = 0; c < n_cands; ++c) cands[c].method = cand_large_amd[c];
                    ctx->par_order_allow_lb_prune = !use_nnz;
                }
                else
                {
                    int off_c = use_nd ? 0 : 1;
                    n_cands = 7 - off_c;
                    for (c = 0; c < n_cands; ++c) cands[c].method = cand_methods[off_c + c];
                }

                ctx->par_order_cands = cands;
                ctx->par_order_count = n_cands;
                ctx->par_order_next = 0;

                if (ord_mode == ORDERING_BEST_PARALLEL && ctx->threads_created && ctx->pool_size > 1 && n >= 256)
                {
                    ctx->active_threads = (ctx->pool_size < n_cands) ? ctx->pool_size : n_cands;
                    nics_parallel_dispatch(ctx, NICS_JOB_ORDERING);
                }
                else if (ord_mode == ORDERING_BEST_PARALLEL && n >= 256)
                {
                    run_order_cands_parallel_temp(ctx, n_cands);
                }
                else
                {
                    for (c = 0; c < n_cands; ++c)
                        nics_run_ordering_candidate(ctx, &cands[c]);
                }
            }

            for (c = 0; c < n_cands; ++c)
            {
                if (cands[c].status != NICS_OK || !cands[c].perm) continue;
                if (best_c < 0)
                {
                    best_c = c;
                }
                else
                {
                    double cr = (double)cands[c].etree_height / (double)n;
                    double br = (double)cands[best_c].etree_height / (double)n;
                    double cur_m = use_nnz ? cands[c].pred_nnz
                                           : ((cands[c].pred_flops >= 1.0e8 && cr > 0.22)
                                              ? cands[c].pred_flops * (1.0 + 0.7 * (cr - 0.22))
                                              : cands[c].pred_flops);
                    double bst_m = use_nnz ? cands[best_c].pred_nnz
                                           : ((cands[best_c].pred_flops >= 1.0e8 && br > 0.22)
                                              ? cands[best_c].pred_flops * (1.0 + 0.7 * (br - 0.22))
                                              : cands[best_c].pred_flops);
                    if (cur_m < bst_m) best_c = c;
                }
            }

            if (best_c >= 0)
            {
                if (cg.active)
                    nics_expand_comp_perm(&cg, cands[best_c].perm, ord_perm);
                else
                    memcpy(ord_perm, cands[best_c].perm, (size_t)n * sizeof(_uint_t));
                chosen_ord = cands[best_c].method;
                best_etree_h = cands[best_c].etree_height;
                best_flops = cands[best_c].pred_flops;
                best_nnz = cands[best_c].pred_nnz;
            }
            else
            {
                for (i = 0; i < n; ++i) ord_perm[i] = (_uint_t)i;
                chosen_ord = ORDERING_NATURAL;
            }

            for (c = 0; c < n_cands; ++c) free(cands[c].perm);
            nics_free_comp_graph(&cg);
            ctx->par_sym_n = 0;
            ctx->par_orig_n = 0;
            ctx->par_sym_vwgt = NULL;
        }

        /* Combine matching + symmetric ordering:
         * step k gets original column c = ord_perm[k] and matched original row r = col_match[c]. */
        for (i = 0; i < n; ++i)
        {
            _uint_t c = ord_perm[i];
            ctx->col_perm[i] = c;
            ctx->row_perm[i] = col_match[c];
        }
BTF_ORDER_DONE:
        ;
    }

    /* Finalize inverse maps and backup initial permutations */
    for (i = 0; i < n; ++i)
    {
        ctx->row_inv[ctx->row_perm[i]] = (_uint_t)i;
        ctx->col_inv[ctx->col_perm[i]] = (_uint_t)i;
        ctx->row_perm_init[i] = ctx->row_perm[i];
        ctx->col_perm_init[i] = ctx->col_perm[i];
        ctx->piv_col[i] = ctx->col_perm[i];
        ctx->col_to_step[ctx->col_perm[i]] = (_uint_t)i;
    }

    ret = nics_build_reordered_b(ctx);
    if (ret == NICS_OK) ret = nics_build_etree_and_levels(ctx, sym_ap, sym_ai);
    nics_compute_parity(ctx);

    /* Copy out optional permutation & scaling outputs */
    if (ord_mode != ORDERING_USER)
    {
        if (row_perm) memcpy(row_perm, ctx->row_perm, (size_t)n * sizeof(_uint_t));
        if (col_perm) memcpy(col_perm, ctx->col_perm, (size_t)n * sizeof(_uint_t));
    }
    if (row_scale) memcpy(row_scale, ctx->row_scale, (size_t)n * sizeof(_double_t));
    if (col_scale) memcpy(col_scale, ctx->col_scale, (size_t)n * sizeof(_double_t));

    ctx->stat[3] = best_flops;
    ctx->stat[4] = best_nnz;
    if (best_etree_h > 0) ctx->stat[5] = (double)best_etree_h;
    ctx->stat[16] = (double)chosen_ord;
    ctx->stat[17] = 0.0;

    free(sym_ap);
    free(sym_ai);
    free(row_match);
    free(col_match);
    free(ord_perm);

    if (ret != NICS_OK) return ret;

    ctx->analyzed = 1;
    ctx->factorized = 0;
    ctx->first_factor_nnz = 0;
    ctx->need_full_factor_flag = 1;
    ctx->has_sym_lu = 0;
    ctx->static_piv_failed = 0;

    /* Pre-build exact static symbolic LU + dense supernodes for real & complex matrices
     * so even the first NicsLU_Factorize call runs on the AVX-512F/AVX2 supernodal MF kernel! */
    if (n > 0 && ord_mode != ORDERING_NATURAL && best_nnz <= 120000000.0)
    {
        if (nics_symbolic_lu_static(ctx) != NICS_OK)
            ctx->has_sym_lu = 0;
    }

    if (ctx->cfg[0] != 0.0) ctx->stat[0] = nics_now_sec() - t0;
    return NICS_OK;
}

static int run_parallel_factor(NicsLUContext *ctx, const _double_t *csr_ax, int threads)
{
    _uint_t n = ctx->n, k;
    int t, ret;
    double tot_fl = 0.0;
    size_t tot_l = 0, tot_u = 0, tot_pert = 0;

    nics_reset_factors(ctx);
    ctx->par_done_gen++;
    if (ctx->par_done_gen == 0 || ctx->par_done_gen >= (_uint_t)0x70000000U)
    {
        memset(ctx->par_row_done, 0, (size_t)n * sizeof(_uint_t));
        ctx->par_done_gen = 1;
    }

    /* Pre-assign fixed static pivot order from initial matching + ordering */
    for (k = 0; k < n; ++k)
    {
        _uint_t c = ctx->col_perm_init[k];
        ctx->piv_col[k] = c;
        ctx->col_to_step[c] = k;
    }

    ctx->par_ax = csr_ax;
    ctx->par_pivot_tol = ctx->cfg[1];
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);
    ctx->par_mode = 1;
    ctx->active_threads = threads;

    ret = nics_parallel_dispatch(ctx, ctx->is_complex ? NICS_JOB_FACTOR_COMPLEX : NICS_JOB_FACTOR_REAL);
    ctx->par_mode = 0;
    if (ret != NICS_OK)
    {
        ctx->stat[18] = (double)ctx->par_singular_row;
        return ret;
    }

    ret = nics_flatten_factors(ctx);
    if (ret != NICS_OK) return ret;
    ret = nics_build_refactor_deps(ctx);
    if (ret != NICS_OK) return ret;

    ctx->factor_mem_bytes = 0;
    for (t = 0; t < threads; ++t)
    {
        tot_fl   += ctx->workers[t].flops;
        tot_l    += ctx->workers[t].nnz_l;
        tot_u    += ctx->workers[t].nnz_u;
        tot_pert += ctx->workers[t].perturbed_pivots;
        ctx->factor_mem_bytes += ctx->workers[t].arena.total_bytes;
    }

    ctx->total_factor_flops = tot_fl;
    ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz) +
                       (ctx->is_complex ? 6.0 : 1.0) * (double)n;
    ctx->stat[8]  = (double)(ctx->nnz_l + ctx->nnz_u - n + ctx->btf_f_nnz);
    ctx->stat[9]  = (double)ctx->nnz_l;
    ctx->stat[10] = (double)ctx->nnz_u;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = (double)tot_pert;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 1.0; /* parallel static-pivoted DAG factorization */
    return NICS_OK;
}

static int run_parallel_refactor(NicsLUContext *ctx, const _double_t *csr_ax, int threads)
{
    _uint_t n = ctx->n;
    int t, ret;
    double tot_fl = 0.0;
    size_t tot_pert = 0;

    ctx->par_done_gen++;
    if (ctx->par_done_gen == 0 || ctx->par_done_gen >= (_uint_t)0x70000000U)
    {
        memset(ctx->par_row_done, 0, (size_t)n * sizeof(_uint_t));
        ctx->par_done_gen = 1;
    }
    ctx->par_ax = csr_ax;
    ctx->par_perturb_eps = (ctx->cfg[18] > 0.0) ? ctx->cfg[18] : 0.0;
    ctx->par_do_dyn_scale = (ctx->cfg[12] > 0.0) ? 1 : (ctx->cfg[12] < 0.0 ? -1 : 0);
    ctx->par_mode = 1;
    ctx->active_threads = threads;

    ret = nics_parallel_dispatch(ctx, ctx->is_complex ? NICS_JOB_REFACTOR_COMPLEX : NICS_JOB_REFACTOR_REAL);
    ctx->par_mode = 0;
    if (ret != NICS_OK)
    {
        ctx->stat[18] = (double)ctx->par_singular_row;
        return ret;
    }

    for (t = 0; t < threads; ++t)
    {
        tot_fl   += ctx->workers[t].flops;
        tot_pert += ctx->workers[t].perturbed_pivots;
    }
    ctx->total_factor_flops = tot_fl;
    ctx->det_valid = 0;
    ctx->mf_dirty = 0;
    ctx->sn_dirty = (ctx->sn_count > 0) ? 1 : 0;
    ctx->stat[13] = (double)tot_pert;
    ctx->stat[15] += 1.0;
    return NICS_OK;
}

static int decide_threads(NicsLUContext *ctx, int req_threads, int is_refac)
{
    int use_t;
    if (!ctx->threads_created || ctx->pool_size <= 1) return 1;
    if (req_threads == 1) return 1;
    if (req_threads <= 0 || req_threads > ctx->pool_size) use_t = ctx->pool_size;
    else use_t = req_threads;

    /* Automatic serial/parallel control (cfg[13] != 0):
     * avoid thread wakeup/barrier overhead on very small matrices.
     * Note: stat[3] stores structural (real) flop count; complex costs ~4x more! */
    if (ctx->cfg[13] != 0.0)
    {
        size_t nnz_est = is_refac ? (ctx->nnz_l + ctx->nnz_u) : ctx->nnz;
        double fl_est = ctx->stat[3] * (ctx->is_complex ? 4.0 : 1.0);
        double min_fl = 1.0e6;
        if (ctx->mf_valid && ctx->mf_is_ext && (ctx->nnz_l + ctx->nnz_u) < 400000ULL)
            min_fl = 1.0e7;
        if (ctx->n > 0 && ctx->stat[3] > 0.0 && (ctx->stat[3] / (double)ctx->n) < 300.0 && ctx->n < 20000)
            min_fl = 6.0e6;
        if (is_refac && ctx->n < 600) return 1;
        if (ctx->et_csr_valid &&
            ((ctx->n >= 10000U && (ctx->nnz_l + ctx->nnz_u) >= 100000ULL) ||
             (ctx->n >= 2000U && (ctx->nnz_l + ctx->nnz_u) >= 35000ULL && ctx->stat[3] >= 5.0e5)))
            return use_t;
        if (fl_est > 0.0 && fl_est < min_fl) return 1;
        if (fl_est <= 0.0 && nnz_est < 60000) return 1;
        if (ctx->num_levels > ctx->n / 2 && ctx->n < 2000) return 1;
    }
    return use_t;
}

int NicsLU_Factorize(INicsLU inst, const _double_t ax[], int threads)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    const _double_t *csr_ax = NULL;
    double t0 = 0.0;
    int ret, use_t;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (ctx->n == 0) { ctx->factorized = 1; return NICS_OK; }

    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();
    apply_input_ax(ctx, ax, &csr_ax);

    use_t = decide_threads(ctx, threads, 0);
    int allow_static = (!ctx->static_piv_failed && ctx->cfg[23] != 0.0);

    /* Ultra-fast Path 0: Multifrontal supernodal SGEMM (FP32+IR) / DGEMM / ZGEMM! */
    if (allow_static && ctx->has_sym_lu && ctx->mf_valid &&
        (ctx->is_complex || ctx->mf_is_ext || !ctx->has_static_scale) &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        double saved_stat15 = ctx->stat[15];
        int mf32_ok = 0;

        /* Wave 8A: Mixed-precision FP32 AVX-512F MF + FP64 IR/GMRES(6)-IR */
        if (!ctx->is_complex && !ctx->mf_is_ext && !ctx->has_static_scale &&
            !ctx->btf_active && !ctx->mf32_disabled &&
            ctx->stat[3] >= 2.0e9 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 250.0)
        {
            ctx->par_check_piv_stab = 1;
            if (use_t > 1)
                ret = nics_mf32_factor_parallel(ctx, csr_ax, use_t);
            else
            {
                ctx->active_threads = 1;
                ret = nics_mf32_factor_serial(ctx, csr_ax);
            }
            ctx->par_check_piv_stab = 0;
            if (ret == NICS_OK)
            {
                ctx->mf32_active = 1;
                if (!ctx->mf32_verified)
                {
                    if (nics_mf32_verify_probe(ctx, csr_ax) == NICS_OK)
                    {
                        ctx->mf32_verified = 1;
                        mf32_ok = 1;
                    }
                    else
                    {
                        ctx->mf32_active = 0;
                        ctx->mf32_disabled = 1;
                    }
                }
                else
                {
                    mf32_ok = 1;
                }
            }
            else
            {
                ctx->mf32_active = 0;
                ctx->mf32_disabled = 1;
            }
            if (mf32_ok)
            {
                ctx->mf_dirty = 1;
                ctx->sn_dirty = 0;
                ctx->stat[15] = saved_stat15;
                ctx->stat[14] += 1.0;
                ctx->stat[17] = 3.0;
                goto FACTOR_DONE;
            }
        }
        else if (ctx->is_complex && ctx->mf_is_complex && !ctx->mf32_disabled &&
                 (!ctx->btf_active || !ctx->btf_has_f) &&
                 ctx->stat[3] >= 3.0e8 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 180.0)
        {
            ctx->par_check_piv_stab = 1;
            if (use_t > 1)
                ret = nics_cmf32_factor_parallel(ctx, csr_ax, use_t);
            else
            {
                ctx->active_threads = 1;
                ret = nics_cmf32_factor_serial(ctx, csr_ax);
            }
            ctx->par_check_piv_stab = 0;
            if (ret == NICS_OK)
            {
                ctx->mf32_active = 1;
                if (!ctx->mf32_verified)
                {
                    int saved_fac = ctx->factorized;
                    ctx->factorized = 1;
                    if (nics_cmf32_verify_probe(ctx, csr_ax) == NICS_OK)
                    {
                        ctx->mf32_verified = 1;
                        mf32_ok = 1;
                    }
                    else
                    {
                        ctx->factorized = saved_fac;
                        ctx->mf32_active = 0;
                        ctx->mf32_disabled = 1;
                    }
                }
                else
                {
                    mf32_ok = 1;
                }
            }
            else
            {
                ctx->mf32_active = 0;
                ctx->mf32_disabled = 1;
            }
            if (mf32_ok)
            {
                ctx->mf_dirty = 1;
                ctx->sn_dirty = 0;
                ctx->stat[15] = saved_stat15;
                ctx->stat[14] += 1.0;
                ctx->stat[17] = 3.0;
                goto FACTOR_DONE;
            }
        }

        ctx->mf32_active = 0;
        ctx->par_check_piv_stab = 1;
        if (use_t > 1)
            ret = ctx->is_complex
                  ? nics_mf_factor_complex_parallel(ctx, csr_ax, use_t)
                  : (ctx->mf_is_ext ? nics_mf_factor_real_ext_parallel(ctx, csr_ax, use_t)
                                    : nics_mf_factor_parallel(ctx, csr_ax, use_t));
        else
        {
            ctx->active_threads = 1;
            ret = ctx->is_complex
                  ? nics_mf_factor_complex_serial(ctx, csr_ax)
                  : (ctx->mf_is_ext ? nics_mf_factor_real_ext_serial(ctx, csr_ax)
                                    : nics_mf_factor_serial(ctx, csr_ax));
        }
        ctx->par_check_piv_stab = 0;
        if (ret == NICS_OK)
        {
            ctx->mf_dirty = (ctx->mf_is_ext && nics_mf_real_ext_is_flat(ctx)) ? 0 : 1;
            ctx->sn_dirty = 0;
            ctx->stat[15] = saved_stat15;
            ctx->stat[14] += 1.0;
            ctx->stat[17] = 3.0; /* multifrontal supernodal DGEMM / ZGEMM */
            goto FACTOR_DONE;
        }
        /* Stability guard tripped -> disable MF and fall back to supernodal CSR / partial pivoting */
        ctx->mf_valid = 0;
        ctx->mf_dirty = 0;
        if (!ctx->lu_l_ap || !ctx->lu_u_ap)
        {
            ctx->has_sym_lu = 0;
            ctx->use_flat_lu = 0;
            ctx->static_piv_failed = 1;
            allow_static = 0;
        }
    }

    /* Ultra-fast Path 0.5: Two-Phase Sparse-Prefix + Dense Trailing Schur Complement LU */
    if (allow_static && ctx->has_sym_lu && ctx->tail_dense_valid &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        double saved_stat15 = ctx->stat[15];
        ret = nics_td_factor(ctx, csr_ax, use_t);
        if (ret == NICS_OK)
        {
            ctx->mf_dirty = 0;
            ctx->stat[15] = saved_stat15;
            goto FACTOR_DONE;
        }
        ctx->tail_dense_valid = 0;
        ctx->tail_dense_dirty = 0;
    }

    /* Ultra-fast Path 0.75: Zero-Barrier ETree-Forest Parallel CSR LU */
    if (use_t > 1 && allow_static && ctx->has_sym_lu && ctx->et_csr_valid &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        double saved_stat15 = ctx->stat[15];
        ret = nics_et_factor(ctx, csr_ax, use_t, 1);
        if (ret == NICS_OK)
        {
            ctx->stat[15] = saved_stat15;
            ctx->stat[14] += 1.0;
            goto FACTOR_DONE;
        }
        ctx->et_csr_valid = 0;
    }

    /* Fast Path: real or complex matrix with pre-built static symbolic LU + AVX2+FMA supernodes!
     * Verifies pivot stability (|piv| >= 1e-12 * max) at every step; falls back
     * seamlessly to full Gilbert-Peierls partial pivoting if any pivot is small. */
    if (allow_static && ctx->has_sym_lu && ctx->use_flat_lu)
    {
        double saved_stat15 = ctx->stat[15];
        if (!ctx->sns && ctx->sn_count == 0) nics_build_supernodes(ctx);
        ctx->par_check_piv_stab = 1;
        if (use_t > 1)
        {
            if (!ctx->has_sym_deps) nics_build_refactor_deps(ctx);
            ret = run_parallel_refactor(ctx, csr_ax, use_t);
        }
        else
        {
            ctx->active_threads = 1;
            ctx->mf_dirty = 0;
            ret = ctx->is_complex
                  ? nics_refactorize_complex_serial(ctx, csr_ax)
                  : nics_refactorize_real_serial(ctx, csr_ax);
        }
        ctx->par_check_piv_stab = 0;
        if (ret == NICS_OK)
        {
            ctx->stat[15] = saved_stat15;
            ctx->stat[14] += 1.0;
            ctx->stat[17] = (ctx->sn_count > 0) ? 2.0 : 1.0; /* supernodal / static-pivoted */
            goto FACTOR_DONE;
        }
        /* Stability guard tripped -> fall back to dynamic partial pivoting! */
        ctx->has_sym_lu = 0;
        ctx->static_piv_failed = 1;
        allow_static = 0;
    }

    if (!allow_static)
    {
        ctx->has_sym_lu = 0;
        ctx->static_piv_failed = 1;
    }

    if (use_t > 1 && (allow_static || ctx->is_complex))
    {
        if (ctx->is_complex && !allow_static)
        {
            ret = nics_factorize_complex_parallel_dyn(ctx, csr_ax, use_t);
        }
        else
        {
            ctx->par_check_piv_stab = 1;
            ret = run_parallel_factor(ctx, csr_ax, use_t);
            ctx->par_check_piv_stab = 0;
            if (ret == NICS_ERR_NUM_SINGULAR)
            {
                /* Seamless fallback to parallel dynamic (complex) or serial partial pivoting (real) */
                ctx->static_piv_failed = 1;
                ret = ctx->is_complex
                      ? nics_factorize_complex_parallel_dyn(ctx, csr_ax, use_t)
                      : nics_factorize_real_serial(ctx, csr_ax);
            }
        }
    }
    else
    {
        ctx->active_threads = 1;
        ret = ctx->is_complex
              ? nics_factorize_complex_serial(ctx, csr_ax)
              : nics_factorize_real_serial(ctx, csr_ax);
    }

FACTOR_DONE:
    if (ret == NICS_OK)
    {
        if (ctx->btf_active && ctx->btf_has_f)
        {
            nics_btf_update_f_values(ctx, csr_ax);
            ctx->stat[8] = (double)(ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz);
            ctx->solve_flops = (ctx->is_complex ? 8.0 : 2.0) * (double)(ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz) +
                               (ctx->is_complex ? 6.0 : 1.0) * (double)ctx->n;
        }
        ctx->factorized = 1;
        ctx->need_full_factor_flag = 0;
        ctx->last_factor_nnz = ctx->nnz_l + ctx->nnz_u - ctx->n + ctx->btf_f_nnz;
        if (ctx->first_factor_nnz == 0) ctx->first_factor_nnz = ctx->last_factor_nnz;
        if (ctx->cfg[0] != 0.0)
        {
            double dt = nics_now_sec() - t0;
            ctx->stat[1] = dt;
            if (ctx->first_factor_time == 0.0) ctx->first_factor_time = dt;
            nics_inc_commit_base(ctx, csr_ax, dt,
                                 (ctx->mf_valid && !ctx->mf_is_complex && !ctx->mf_is_ext && use_t > 1) ? 1 : 0);
            if (ctx->reuse_state) nics_reuse_solve_on_factor(ctx, dt);
        }
        else
        {
            nics_inc_commit_base(ctx, csr_ax, 0.0,
                                 (ctx->mf_valid && !ctx->mf_is_complex && !ctx->mf_is_ext && use_t > 1) ? 1 : 0);
        }
    }
    return ret;
}

int NicsLU_ReFactorize(INicsLU inst, const _double_t ax[], int threads)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    const _double_t *csr_ax = NULL;
    double t0 = 0.0;
    int ret, use_t, inc_handled = 0;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;
    if (!ctx->factorized || !ctx->use_flat_lu) return NICS_ERR_NOT_FACTORIZED;
    if (ctx->n == 0) return NICS_OK;

    if (ctx->cfg[0] != 0.0) t0 = nics_now_sec();
    apply_input_ax(ctx, ax, &csr_ax);

    use_t = decide_threads(ctx, threads, 1);

    ret = nics_inc_try_refactor(ctx, csr_ax, use_t, &inc_handled);
    if (inc_handled)
    {
        if (ret == NICS_OK && ctx->cfg[0] != 0.0)
            ctx->stat[1] = nics_now_sec() - t0;
        return ret;
    }

    if (ctx->mf_valid &&
        (ctx->is_complex || ctx->mf_is_ext || !ctx->has_static_scale) &&
        ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        if (ctx->mf32_verified && !ctx->mf32_disabled &&
            !ctx->is_complex && !ctx->mf_is_ext && !ctx->has_static_scale &&
            !ctx->btf_active &&
            ctx->stat[3] >= 2.0e9 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 250.0)
        {
            if (use_t > 1)
                ret = nics_mf32_factor_parallel(ctx, csr_ax, use_t);
            else
            {
                ctx->active_threads = 1;
                ret = nics_mf32_factor_serial(ctx, csr_ax);
            }
            if (ret == NICS_OK)
            {
                double dt = 0.0;
                ctx->mf32_active = 1;
                ctx->mf_dirty = 1;
                ctx->sn_dirty = 0;
                if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
                nics_inc_commit_base(ctx, csr_ax, dt, (use_t > 1) ? 1 : 0);
                return NICS_OK;
            }
            ctx->mf32_active = 0;
            ctx->mf32_disabled = 1;
        }
        else if (ctx->mf32_verified && !ctx->mf32_disabled &&
                 ctx->is_complex && ctx->mf_is_complex &&
                 (!ctx->btf_active || !ctx->btf_has_f) &&
                 ctx->stat[3] >= 3.0e8 && ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 180.0)
        {
            if (use_t > 1)
                ret = nics_cmf32_factor_parallel(ctx, csr_ax, use_t);
            else
            {
                ctx->active_threads = 1;
                ret = nics_cmf32_factor_serial(ctx, csr_ax);
            }
            if (ret == NICS_OK)
            {
                double dt = 0.0;
                ctx->mf32_active = 1;
                ctx->mf_dirty = 1;
                ctx->sn_dirty = 0;
                if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
                nics_inc_commit_base(ctx, csr_ax, dt, 0);
                return NICS_OK;
            }
            ctx->mf32_active = 0;
            ctx->mf32_disabled = 1;
        }

        ctx->mf32_active = 0;
        if (use_t > 1)
            ret = ctx->is_complex
                  ? nics_mf_factor_complex_parallel(ctx, csr_ax, use_t)
                  : (ctx->mf_is_ext ? nics_mf_factor_real_ext_parallel(ctx, csr_ax, use_t)
                                    : nics_mf_factor_parallel(ctx, csr_ax, use_t));
        else
        {
            ctx->active_threads = 1;
            ret = ctx->is_complex
                  ? nics_mf_factor_complex_serial(ctx, csr_ax)
                  : (ctx->mf_is_ext ? nics_mf_factor_real_ext_serial(ctx, csr_ax)
                                    : nics_mf_factor_serial(ctx, csr_ax));
        }
        if (ret == NICS_OK)
        {
            double dt = 0.0;
            if (ctx->btf_active && ctx->btf_has_f) nics_btf_update_f_values(ctx, csr_ax);
            ctx->mf_dirty = (ctx->mf_is_ext && nics_mf_real_ext_is_flat(ctx)) ? 0 : 1;
            ctx->sn_dirty = 0;
            if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
            nics_inc_commit_base(ctx, csr_ax, dt, (!ctx->mf_is_complex && !ctx->mf_is_ext && use_t > 1) ? 1 : 0);
            return NICS_OK;
        }
        ctx->mf_dirty = 0;
        return ret;
    }

    if (ctx->tail_dense_valid && ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        ret = nics_td_factor(ctx, csr_ax, use_t);
        if (ret == NICS_OK)
        {
            double dt = 0.0;
            if (ctx->btf_active && ctx->btf_has_f) nics_btf_update_f_values(ctx, csr_ax);
            ctx->mf_dirty = 0;
            if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
            nics_inc_commit_base(ctx, csr_ax, dt, 0);
            return NICS_OK;
        }
        ctx->tail_dense_dirty = 0;
        return ret;
    }

    if (use_t > 1 && ctx->et_csr_valid && ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        ret = nics_et_factor(ctx, csr_ax, use_t, 0);
        if (ret == NICS_OK)
        {
            double dt = 0.0;
            if (ctx->btf_active && ctx->btf_has_f) nics_btf_update_f_values(ctx, csr_ax);
            if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
            nics_inc_commit_base(ctx, csr_ax, dt, 0);
            return NICS_OK;
        }
        return ret;
    }

    if (use_t == 1 && !ctx->mf_valid && !ctx->tail_dense_valid &&
        ctx->use_flat_lu && ctx->cfg[12] == 0.0 && ctx->cfg[18] <= 0.0)
    {
        if (ctx->cdt_csr_state == 0)
            nics_cdt_build(ctx);
        if (ctx->cdt_csr_state == 1)
        {
            ctx->active_threads = 1;
            ret = nics_cdt_factor_serial(ctx, csr_ax);
            if (ret == NICS_OK)
            {
                double dt = 0.0;
                if (ctx->btf_active && ctx->btf_has_f) nics_btf_update_f_values(ctx, csr_ax);
                if (ctx->cfg[0] != 0.0) { dt = nics_now_sec() - t0; ctx->stat[1] = dt; }
                nics_inc_commit_base(ctx, csr_ax, dt, 0);
                return NICS_OK;
            }
            return ret;
        }
    }

    if (!ctx->sns && ctx->sn_count == 0) nics_build_supernodes(ctx);
    if (use_t > 1)
    {
        if (!ctx->has_sym_deps) nics_build_refactor_deps(ctx);
        ret = run_parallel_refactor(ctx, csr_ax, use_t);
    }
    else
    {
        ctx->active_threads = 1;
        ctx->mf_dirty = 0;
        ret = ctx->is_complex
              ? nics_refactorize_complex_serial(ctx, csr_ax)
              : nics_refactorize_real_serial(ctx, csr_ax);
    }

    if (ret == NICS_OK)
    {
        double dt = 0.0;
        if (ctx->btf_active && ctx->btf_has_f)
            nics_btf_update_f_values(ctx, csr_ax);
        if (ctx->cfg[0] != 0.0)
        {
            dt = nics_now_sec() - t0;
            ctx->stat[1] = dt;
        }
        nics_inc_commit_base(ctx, csr_ax, dt, 0);
    }
    return ret;
}

int NicsLU_FactorizeMatrix(INicsLU inst, const _double_t ax[], int threads)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    int ret;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ax) return NICS_ERR_ARGUMENT;
    if (!ctx->analyzed) return NICS_ERR_NOT_ANALYZED;

    /* If not yet factorized, or cfg[17] == 0 (always full factor), call Factorize */
    if (!ctx->factorized || !ctx->use_flat_lu || ctx->need_full_factor_flag || ctx->cfg[17] <= 0.0)
    {
        return NicsLU_Factorize(inst, ax, threads);
    }

    /* Try fast ReFactorize first; fall back to full Factorize if pivot fails/singular! */
    ret = NicsLU_ReFactorize(inst, ax, threads);
    if (ret == NICS_ERR_NUM_SINGULAR || ret == NICS_ERR_ABNORMAL_VAL)
    {
        return NicsLU_Factorize(inst, ax, threads);
    }
    return ret;
}
