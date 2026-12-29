/*
 * nicslu_order.c
 *
 * Matrix validation, Duff maximum-cardinality/weight transversal matching,
 * static equilibration scaling, symmetrized graph construction,
 * quotient-graph AMD / AMM / AMO1 / AMO2 / AMO3 / AMDF ordering engine,
 * and Gilbert-Ng-Peyton symbolic flop/nnz estimator.
 */

#include "hyperlu_internal.h"

/* ============================================================================
 * 1. Input Validation
 * ============================================================================ */

int nics_check_matrix(
    _uint_t n,
    const _double_t *ax,
    const _uint_t *ai,
    const _uint_t *ap,
    int is_complex,
    size_t *out_nnz,
    char *errbuf,
    size_t errlen)
{
    _uint_t i;
    size_t p, nnz;
    _uint_t *seen;

    if (!ai || !ap)
    {
        if (errbuf) snprintf(errbuf, errlen, "NULL ai or ap array");
        return NICS_ERR_ARGUMENT;
    }
    if (n == 0)
    {
        if (out_nnz) *out_nnz = 0;
        return NICS_OK;
    }
    if (ap[0] != 0)
    {
        if (errbuf) snprintf(errbuf, errlen, "ap[0] must be 0");
        return NICS_ERR_INPUT_DATA;
    }

    for (i = 0; i < n; ++i)
    {
        if (ap[i + 1] < ap[i])
        {
            if (errbuf) snprintf(errbuf, errlen, "ap is not non-decreasing at row %llu", (unsigned long long)i);
            return NICS_ERR_INPUT_DATA;
        }
    }
    nnz = (size_t)ap[n];
    if (nnz > NICS_INT_MAX_SAFE)
    {
        if (errbuf) snprintf(errbuf, errlen, "index overflow for current integer width");
        return NICS_ERR_INT32_OVERFLOW;
    }

    /* Check indices, duplicates, and optional abnormal numerical values */
    seen = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!seen) return NICS_ERR_OOM;

    for (i = 0; i < n; ++i)
    {
        _uint_t mark = i + 1;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t c = ai[p];
            if (c >= n)
            {
                free(seen);
                if (errbuf) snprintf(errbuf, errlen, "column index out of range at row %llu", (unsigned long long)i);
                return NICS_ERR_INPUT_DATA;
            }
            if (seen[c] == mark)
            {
                free(seen);
                if (errbuf) snprintf(errbuf, errlen, "duplicated entry at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                return NICS_ERR_DUPLICATE;
            }
            seen[c] = mark;
            if (ax)
            {
                if (is_complex)
                {
                    if (nics_is_bad_double(ax[2 * p]) || nics_is_bad_double(ax[2 * p + 1]))
                    {
                        free(seen);
                        if (errbuf) snprintf(errbuf, errlen, "NaN/Inf value at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                        return NICS_ERR_ABNORMAL_VAL;
                    }
                }
                else
                {
                    if (nics_is_bad_double(ax[p]))
                    {
                        free(seen);
                        if (errbuf) snprintf(errbuf, errlen, "NaN/Inf value at (%llu, %llu)", (unsigned long long)i, (unsigned long long)c);
                        return NICS_ERR_ABNORMAL_VAL;
                    }
                }
            }
        }
    }
    free(seen);

    if (out_nnz) *out_nnz = nnz;
    return NICS_OK;
}

/* ============================================================================
 * 2. Maximum Transversal Matching (Duff's DFS augmenting path algorithm)
 *    Guarantees a zero-free diagonal if structurally nonsingular.
 * ============================================================================ */

int nics_max_matching(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    _uint_t *row_match, /* out: row_match[r] = c */
    _uint_t *col_match, /* out: col_match[c] = r */
    _uint_t *sing_row)
{
    _uint_t i, matched = 0;
    _uint_t *visited, *stack_r, *stack_p, *lookahead;
    size_t p;

    if (n == 0) return NICS_OK;

    visited   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    stack_r   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    stack_p   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    lookahead = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!visited || !stack_r || !stack_p || !lookahead)
    {
        free(visited); free(stack_r); free(stack_p); free(lookahead);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        row_match[i] = NICS_EMPTY;
        col_match[i] = NICS_EMPTY;
        lookahead[i] = ap[i];
    }

    /* Cheap pass 1: greedily match diagonal entries first (preserves symmetry & sparsity) */
    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (ai[p] == i)
            {
                row_match[i] = i;
                col_match[i] = i;
                matched++;
                break;
            }
        }
    }

    /* Cheap pass 2: greedily match remaining unmatched rows to free columns */
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != NICS_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t c = ai[p];
            if (col_match[c] == NICS_EMPTY)
            {
                row_match[i] = c;
                col_match[c] = i;
                matched++;
                break;
            }
        }
    }

    /* Exact pass 3: O(E sqrt(V)) Hopcroft-Karp (multi-source BFS layering + disjoint DFS) */
    if (matched < n)
    {
        _uint_t *dist = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *queue = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *dfs_p = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!dist || !queue || !dfs_p)
        {
            free(dist); free(queue); free(dfs_p);
            free(visited); free(stack_r); free(stack_p); free(lookahead);
            return NICS_ERR_OOM;
        }
        while (matched < n)
        {
            /* BFS from all currently unmatched rows */
            _uint_t qh = 0, qt = 0, found_layer = NICS_EMPTY;
            for (i = 0; i < n; ++i)
            {
                if (row_match[i] == NICS_EMPTY)
                {
                    dist[i] = 0;
                    queue[qt++] = i;
                }
                else
                {
                    dist[i] = NICS_EMPTY;
                }
            }
            while (qh < qt)
            {
                _uint_t r = queue[qh++];
                _uint_t dr = dist[r];
                _uint_t pp, pend = ap[r + 1];
                if (dr >= found_layer) continue;
                for (pp = ap[r]; pp < pend; ++pp)
                {
                    _uint_t c = ai[pp];
                    _uint_t mr = col_match[c];
                    if (mr == NICS_EMPTY)
                    {
                        found_layer = dr + 1;
                    }
                    else if (dist[mr] == NICS_EMPTY)
                    {
                        dist[mr] = dr + 1;
                        queue[qt++] = mr;
                    }
                }
            }
            if (found_layer == NICS_EMPTY)
            {
                /* Structurally singular: report first unmatched row */
                for (i = 0; i < n; ++i)
                {
                    if (row_match[i] == NICS_EMPTY) { if (sing_row) *sing_row = i; break; }
                }
                free(dist); free(queue); free(dfs_p);
                free(visited); free(stack_r); free(stack_p); free(lookahead);
                return NICS_ERR_STRUCT_SINGULAR;
            }
            /* Vertex-disjoint iterative DFS along shortest augmenting paths */
            for (i = 0; i < n; ++i) dfs_p[i] = ap[i];
            for (i = 0; i < n; ++i)
            {
                _int_t top = 0;
                int found = 0;
                _uint_t aug_c = NICS_EMPTY;
                if (row_match[i] != NICS_EMPTY) continue;
                stack_r[0] = i;
                while (top >= 0)
                {
                    _uint_t r = stack_r[top];
                    _uint_t dr = dist[r];
                    _uint_t pend = ap[r + 1];
                    _uint_t pp = dfs_p[r];
                    int pushed = 0;
                    while (pp < pend)
                    {
                        _uint_t c = ai[pp++];
                        _uint_t mr = col_match[c];
                        if (mr == NICS_EMPTY)
                        {
                            dfs_p[r] = pp;
                            aug_c = c;
                            found = 1;
                            break;
                        }
                        if (dist[mr] == dr + 1)
                        {
                            dfs_p[r] = pp;
                            stack_r[++top] = mr;
                            pushed = 1;
                            break;
                        }
                    }
                    if (found) break;
                    if (!pushed)
                    {
                        dfs_p[r] = pend;
                        dist[r] = NICS_EMPTY; /* dead node in this phase */
                        top--;
                    }
                }
                if (found)
                {
                    _uint_t cur_c = aug_c;
                    while (top >= 0)
                    {
                        _uint_t r = stack_r[top--];
                        _uint_t prev_c = row_match[r];
                        row_match[r] = cur_c;
                        col_match[cur_c] = r;
                        dist[r] = NICS_EMPTY;
                        cur_c = prev_c;
                    }
                    matched++;
                }
            }
        }
        free(dist);
        free(queue);
        free(dfs_p);
    }

    free(visited);
    free(stack_r);
    free(stack_p);
    free(lookahead);
    return NICS_OK;
}

/* ============================================================================
 * 3. Static Scaling (Ruiz Equilibration + Weighted Diagonal Preference)
 *    Produces positive row_scale[r], col_scale[c] such that B = D_r * A * D_c
 *    is well equilibrated (max |entry| in each row and col ≈ 1).
 * ============================================================================ */

int nics_static_scaling(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _double_t *ax,
    int is_complex,
    _uint_t *row_perm,
    _uint_t *col_perm,
    _double_t *row_scale,
    _double_t *col_scale,
    int use_matching)
{
    _uint_t i;
    int iter;
    size_t p;
    double *rmax, *cmax;
    (void)row_perm;
    (void)col_perm;
    (void)use_matching;

    if (!row_scale || !col_scale) return NICS_OK;
    for (i = 0; i < n; ++i)
    {
        row_scale[i] = 1.0;
        col_scale[i] = 1.0;
    }
    if (n == 0 || !ax) return NICS_OK;

    rmax = (double *)malloc((size_t)n * sizeof(double));
    cmax = (double *)malloc((size_t)n * sizeof(double));
    if (!rmax || !cmax)
    {
        free(rmax); free(cmax);
        return NICS_ERR_OOM;
    }

    /* Ruiz symmetric/unsymmetric infinity-norm equilibration (8 iterations) */
    for (iter = 0; iter < 8; ++iter)
    {
        double max_dev = 0.0;
        for (i = 0; i < n; ++i) { rmax[i] = 0.0; cmax[i] = 0.0; }

        for (i = 0; i < n; ++i)
        {
            double rs = row_scale[i];
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t c = ai[p];
                double val = is_complex ? nics_cabs(ax[2 * p], ax[2 * p + 1]) : fabs(ax[p]);
                double sv = val * rs * col_scale[c];
                if (sv > rmax[i]) rmax[i] = sv;
                if (sv > cmax[c]) cmax[c] = sv;
            }
        }

        for (i = 0; i < n; ++i)
        {
            if (rmax[i] > 1e-300)
            {
                double d = fabs(1.0 - rmax[i]);
                if (d > max_dev) max_dev = d;
                row_scale[i] /= sqrt(rmax[i]);
            }
            if (cmax[i] > 1e-300)
            {
                double d = fabs(1.0 - cmax[i]);
                if (d > max_dev) max_dev = d;
                col_scale[i] /= sqrt(cmax[i]);
            }
        }
        if (max_dev < 1e-3) break;
    }

    /* Guard against extreme scaling */
    for (i = 0; i < n; ++i)
    {
        if (nics_is_bad_double(row_scale[i]) || row_scale[i] <= 0.0) row_scale[i] = 1.0;
        if (nics_is_bad_double(col_scale[i]) || col_scale[i] <= 0.0) col_scale[i] = 1.0;
    }

    free(rmax);
    free(cmax);
    return NICS_OK;
}

/* ============================================================================
 * 4. Build Loopless Symmetrized Pattern G(P A Q + (P A Q)^T)
 *    If row_perm/col_perm are given: vertex k represents matched pair (row_perm[k], col_perm[k]).
 * ============================================================================ */

int nics_build_sym_pattern(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _uint_t *row_perm,
    const _uint_t *col_perm,
    _uint_t **out_ap,
    _uint_t **out_ai)
{
    _uint_t i, *col_inv = NULL, *cnt, *sap, *sai, *tag;
    size_t p, total_nz = 0;

    if (n == 0)
    {
        sap = (_uint_t *)calloc(1, sizeof(_uint_t));
        sai = (_uint_t *)calloc(1, sizeof(_uint_t));
        if (!sap || !sai) { free(sap); free(sai); return NICS_ERR_OOM; }
        *out_ap = sap;
        *out_ai = sai;
        return NICS_OK;
    }

    if (col_perm)
    {
        col_inv = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!col_inv) return NICS_ERR_OOM;
        for (i = 0; i < n; ++i) col_inv[col_perm[i]] = i;
    }

    cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    tag = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!cnt || !tag) { free(col_inv); free(cnt); free(tag); return NICS_ERR_OOM; }

    /* Upper bound on degree per vertex */
    for (i = 0; i < n; ++i)
    {
        _uint_t r = row_perm ? row_perm[i] : i;
        for (p = ap[r]; p < ap[r + 1]; ++p)
        {
            _uint_t c = col_inv ? col_inv[ai[p]] : ai[p];
            if (c != i)
            {
                cnt[i]++;
                cnt[c]++;
            }
        }
    }

    sap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    if (!sap) { free(col_inv); free(cnt); free(tag); return NICS_ERR_OOM; }
    sap[0] = 0;
    for (i = 0; i < n; ++i)
    {
        total_nz += cnt[i];
        sap[i + 1] = (_uint_t)total_nz;
        cnt[i] = sap[i];
    }

    sai = (_uint_t *)malloc((total_nz ? total_nz : 1) * sizeof(_uint_t));
    if (!sai) { free(col_inv); free(cnt); free(tag); free(sap); return NICS_ERR_OOM; }

    /* Fill both directions */
    for (i = 0; i < n; ++i)
    {
        _uint_t r = row_perm ? row_perm[i] : i;
        for (p = ap[r]; p < ap[r + 1]; ++p)
        {
            _uint_t c = col_inv ? col_inv[ai[p]] : ai[p];
            if (c != i)
            {
                sai[cnt[i]++] = c;
                sai[cnt[c]++] = i;
            }
        }
    }

    /* Deduplicate in place */
    {
        size_t wpos = 0, old_start = 0;
        for (i = 0; i < n; ++i)
        {
            _uint_t mark = i + 1;
            size_t old_end = sap[i + 1];
            sap[i] = (_uint_t)wpos;
            for (p = old_start; p < old_end; ++p)
            {
                _uint_t nb = sai[p];
                if (tag[nb] != mark)
                {
                    tag[nb] = mark;
                    sai[wpos++] = nb;
                }
            }
            old_start = old_end;
        }
        sap[n] = (_uint_t)wpos;
    }

    free(col_inv);
    free(cnt);
    free(tag);
    *out_ap = sap;
    *out_ai = sai;
    return NICS_OK;
}

/* ============================================================================
 * 5. Quotient-Graph AMD / AMM / AMO1 / AMO2 / AMO3 / AMDF Ordering Engine
 *
 *    This implements the classic Amestoy-Davis-Duff quotient graph algorithm
 *    with:
 *      - Element absorption & aggressive absorption
 *      - Mass elimination (degree <= 1 / degree == min_deg supervariables)
 *      - Supervariable detection with hash buckets
 *      - Dense row/column deferral (placed at the end)
 *      - Fill-in / deficiency scoring modes for circuit simulation graphs:
 *          ORDERING_AMD  (4): external degree (AMD)
 *          ORDERING_AMM  (5): mean/harmonic element degree (cliques collapsed fast)
 *          ORDERING_AMO1 (6): approximate minimum fill (d^2 - largest clique)
 *          ORDERING_AMO2 (7): exact local fill for low-degree + AMD fallback
 *          ORDERING_AMO3 (8): AMF-style fill-first + relaxed dense threshold
 *          ORDERING_AMDF (9): AMD external degree + exact fill tie-breaker
 * ============================================================================ */

static size_t qg_compact(
    _uint_t n,
    _uint_t *pe,
    _uint_t *len,
    _uint_t *elen,
    _uint_t *nv,
    _uint_t *iw,
    _uint_t iw_used,
    _uint_t *pfree_out)
{
    _uint_t i, p, pend, d, psrc, pdst;
    _uint_t *saved_first = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    (void)iw_used;

    if (!saved_first)
    {
        *pfree_out = iw_used;
        return 0;
    }

    /* Mark heads of live lists by negating first word and saving original */
    for (i = 0; i < n; ++i)
    {
        /* live variable (nv[i] > 0) or live element (elen[i] == NICS_EMPTY && pe[i] != NICS_EMPTY) */
        int is_live = (len[i] > 0) && (pe[i] != NICS_EMPTY) &&
                      (nv[i] > 0 || elen[i] == NICS_EMPTY);
        if (is_live)
        {
            p = pe[i];
            saved_first[i] = iw[p];
            /* encode ~(i) */
            iw[p] = ~i;
        }
        else
        {
            saved_first[i] = NICS_EMPTY;
        }
    }

    /* Sweep iw compacting live lists */
    psrc = 0;
    pdst = 0;
    while (psrc < iw_used)
    {
        _uint_t val = iw[psrc];
        if ((val & ((_uint_t)1 << (sizeof(_uint_t) * 8 - 1))) != 0)
        {
            /* Wait: ~i has high bit set since i < n <= INT_MAX */
            _uint_t j = ~val;
            if (j < n && saved_first[j] != NICS_EMPTY)
            {
                d = len[j];
                pe[j] = pdst;
                iw[pdst++] = saved_first[j];
                psrc++;
                pend = psrc + d - 1;
                while (psrc < pend)
                {
                    iw[pdst++] = iw[psrc++];
                }
                continue;
            }
        }
        psrc++;
    }

    free(saved_first);
    *pfree_out = pdst;
    return 1;
}

/* Compute heuristic score of eliminating variable v in quotient graph.
 * Lower score = eliminate earlier! All 6 modes run in O(elen[v]) time. */
typedef struct QGState
{
    _uint_t n;
    _uint_t max_b;
    int method;
    _uint_t *pe;
    _uint_t *len;
    _uint_t *elen;
    _uint_t *nv;
    _uint_t *iw;
    _uint_t *degree;
    _uint_t *wmark;
    _uint_t mark_gen;
    _uint_t *local_buf;
    _uint_t max_local_deg;
} QGState;

static inline _uint_t qg_score_node(const QGState *st, _uint_t v, _uint_t ext_deg)
{
    /* Always return something small for degree 0 or 1 */
    if (ext_deg <= 1) return ext_deg;
    if (st->method == ORDERING_AMD) return ext_deg;

    {
        _uint_t elv = st->elen[v], pv = st->pe[v], nvv = st->nv[v], p;
        uint64_t d = ext_deg;
        uint64_t max_clq = 0, clq_sum = 0;
        uint64_t tot, mc2, f_sum, f_max, sc;

        for (p = pv; p < pv + elv; ++p)
        {
            _uint_t e = st->iw[p];
            if (st->pe[e] != NICS_EMPTY)
            {
                uint64_t sz = (st->degree[e] > nvv) ? (uint64_t)(st->degree[e] - nvv) : 0;
                if (sz > max_clq) max_clq = sz;
                if (sz > 1) clq_sum += sz * (sz - 1);
            }
        }
        if (max_clq > d) max_clq = d;
        tot = d * (d - 1);
        mc2 = max_clq * (max_clq > 1 ? max_clq - 1 : 0);
        f_sum = (tot > clq_sum) ? (tot - clq_sum) / 2 : 0;
        f_max = (tot > mc2) ? (tot - mc2) / 2 : 0;

        if (st->method == ORDERING_AMM)
        {
            /* Rothberg-Eisenstat supervariable-normalized AMF (max clique, no overlap) */
            sc = f_max / nvv + 2;
        }
        else if (st->method == ORDERING_AMO1)
        {
            /* Tight clamped AMF-sum (per clique) */
            sc = f_sum + 2;
        }
        else if (st->method == ORDERING_AMO2)
        {
            /* Sqrt-supervariable-normalized AMF-sum (strong on 3D grids & subcircuit meshes) */
            double snv = (nvv > 1) ? sqrt((double)nvv) : 1.0;
            sc = (uint64_t)((double)f_sum / snv) + 2;
        }
        else if (st->method == ORDERING_AMO3)
        {
            /* Supervariable-normalized AMF-sum: average fill per eliminated vertex */
            sc = f_sum / nvv + 2;
        }
        else /* ORDERING_AMDF: AMD external degree + AMF deficiency term */
        {
            sc = d + f_sum / (d + 1);
            if (sc < 2) sc = 2;
        }
        return (sc > st->max_b) ? st->max_b : (_uint_t)sc;
    }
}

/* Bucket queue helpers for fast O(1) min-score selection */
static inline void bq_remove(
    _uint_t v, _uint_t *head, _uint_t *next, _uint_t *last, _uint_t *deg)
{
    _uint_t d = deg[v];
    _uint_t pr = last[v];
    _uint_t nx = next[v];
    if (pr == NICS_EMPTY)
        head[d] = nx;
    else
        next[pr] = nx;
    if (nx != NICS_EMPTY)
        last[nx] = pr;
    last[v] = NICS_EMPTY;
    next[v] = NICS_EMPTY;
}

static inline void bq_insert(
    _uint_t v, _uint_t d, _uint_t max_b, _uint_t *head, _uint_t *next, _uint_t *last,
    _uint_t *deg, _uint_t *mindeg)
{
    if (d > max_b) d = max_b;
    deg[v] = d;
    last[v] = NICS_EMPTY;
    next[v] = head[d];
    if (head[d] != NICS_EMPTY) last[head[d]] = v;
    head[d] = v;
    if (d < *mindeg) *mindeg = d;
}

static _uint_t uf_find(_uint_t *ancestor, _uint_t x);

/*
 * Fast quotient-graph AMD / supervariable-normalized AMF ordering.
 * Produces perm[0..n-1] such that perm[k] = original vertex eliminated at step k.
 */
static _uint_t next_pow2_u(_uint_t v)
{
    _uint_t p = 16U;
    while (p < v && p < (_uint_t)0x40000000U) p <<= 1;
    return p;
}

static inline void atomic_min_double_bits(volatile uint64_t *dst, double val)
{
    uint64_t old_b = __atomic_load_n(dst, __ATOMIC_RELAXED);
    uint64_t new_b;
    memcpy(&new_b, &val, sizeof(double));
    for (;;)
    {
        double old_v;
        memcpy(&old_v, &old_b, sizeof(double));
        if (!(val < old_v)) break;
        if (__atomic_compare_exchange_n(dst, &old_b, new_b, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
    }
}

void nics_free_comp_graph(NicsCompGraph *cg)
{
    if (!cg) return;
    free(cg->ap); free(cg->ai); free(cg->vwgt);
    free(cg->g_head); free(cg->g_next);
    memset(cg, 0, sizeof(*cg));
}

void nics_expand_comp_perm(const NicsCompGraph *cg, const _uint_t *c_perm, _uint_t *perm_out)
{
    _uint_t k, pos = 0;
    for (k = 0; k < cg->n_comp; ++k)
    {
        _uint_t g = c_perm[k];
        for (_uint_t v = cg->g_head[g]; v != NICS_EMPTY; v = cg->g_next[v])
            perm_out[pos++] = v;
    }
}

int nics_compress_sym_graph(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    NicsCompGraph *cg)
{
    _uint_t i, ht_sz, ht_mask, n_comp = 0, mg = 1U;
    _uint_t *hhead = NULL, *hnext = NULL, *deg = NULL, *hval = NULL;
    _uint_t *v2g = NULL, *g_rep = NULL, *g_head = NULL, *g_next = NULL, *vwgt = NULL;
    _uint_t *mark = NULL, *cap = NULL, *cai = NULL;

    memset(cg, 0, sizeof(*cg));
    if (n < 256U) return 0;

    ht_sz = next_pow2_u(n);
    ht_mask = ht_sz - 1U;
    hhead  = (_uint_t *)malloc((size_t)ht_sz * sizeof(_uint_t));
    hnext  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    deg    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hval   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    v2g    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    g_rep  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    g_head = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    g_next = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    vwgt   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    mark   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    if (!hhead || !hnext || !deg || !hval || !v2g || !g_rep || !g_head || !g_next || !vwgt || !mark)
        goto CG_FAIL;

    for (i = 0; i < ht_sz; ++i) hhead[i] = NICS_EMPTY;

    const _uint_t max_comp = (_uint_t)(((size_t)n * 88U) / 100U);
    for (i = 0; i < n; ++i)
    {
        _uint_t ps = sym_ap[i], pe = sym_ap[i + 1U];
        _uint_t d = pe - ps;
        _uint_t hsum = (i + 1U) * 2654435761U;
        _uint_t hxor = (i + 1U) * 2246822519U;
        _uint_t p, hb, rep, chk = 0, found = NICS_EMPTY;
        deg[i] = d;
        for (p = ps; p < pe; ++p)
        {
            _uint_t x = sym_ai[p] + 1U;
            hsum += x * 2654435761U;
            hxor ^= x * 2246822519U;
        }
        hb = (hsum ^ (hxor >> 5)) & ht_mask;
        hval[i] = hsum ^ hxor;

        for (rep = hhead[hb]; rep != NICS_EMPTY && chk < 64U; rep = hnext[rep], ++chk)
        {
            if (deg[rep] != d || hval[rep] != hval[i]) continue;
            mg++;
            if (mg >= (_uint_t)0x70000000U) { memset(mark, 0, (size_t)n * sizeof(_uint_t)); mg = 1U; }
            mark[rep] = mg;
            for (p = sym_ap[rep]; p < sym_ap[rep + 1U]; ++p) mark[sym_ai[p]] = mg;
            int eq = (mark[i] == mg);
            if (eq)
            {
                for (p = ps; p < pe; ++p)
                {
                    if (mark[sym_ai[p]] != mg) { eq = 0; break; }
                }
            }
            if (eq) { found = rep; break; }
        }
        if (found != NICS_EMPTY)
        {
            _uint_t g = v2g[found];
            v2g[i] = g;
            vwgt[g]++;
            g_next[i] = g_head[g];
            g_head[g] = i;
        }
        else
        {
            _uint_t g = n_comp++;
            if (n_comp > max_comp) goto CG_FAIL;
            v2g[i] = g;
            g_rep[g] = i;
            vwgt[g] = 1U;
            g_head[g] = i;
            g_next[i] = NICS_EMPTY;
            hnext[i] = hhead[hb];
            hhead[hb] = i;
        }
    }

    free(hhead); free(hnext); free(deg); free(hval);
    hhead = hnext = deg = hval = NULL;

    cap = (_uint_t *)malloc(((size_t)n_comp + 1U) * sizeof(_uint_t));
    if (!cap) goto CG_FAIL;
    memset(mark, 0, (size_t)n_comp * sizeof(_uint_t));
    mg = 1U;
    size_t cnz = 0;
    cap[0] = 0;
    for (i = 0; i < n_comp; ++i)
    {
        _uint_t r = g_rep[i], p;
        mg++;
        if (mg >= (_uint_t)0x70000000U) { memset(mark, 0, (size_t)n_comp * sizeof(_uint_t)); mg = 1U; }
        mark[i] = mg;
        for (p = sym_ap[r]; p < sym_ap[r + 1U]; ++p)
        {
            _uint_t ng = v2g[sym_ai[p]];
            if (mark[ng] != mg) { mark[ng] = mg; cnz++; }
        }
        cap[i + 1U] = (_uint_t)cnz;
    }
    cai = (_uint_t *)malloc((cnz ? cnz : 1U) * sizeof(_uint_t));
    if (!cai) goto CG_FAIL;
    memset(mark, 0, (size_t)n_comp * sizeof(_uint_t));
    mg = 1U;
    cnz = 0;
    for (i = 0; i < n_comp; ++i)
    {
        _uint_t r = g_rep[i], p;
        mg++;
        if (mg >= (_uint_t)0x70000000U) { memset(mark, 0, (size_t)n_comp * sizeof(_uint_t)); mg = 1U; }
        mark[i] = mg;
        for (p = sym_ap[r]; p < sym_ap[r + 1U]; ++p)
        {
            _uint_t ng = v2g[sym_ai[p]];
            if (mark[ng] != mg) { mark[ng] = mg; cai[cnz++] = ng; }
        }
    }

    free(v2g); free(g_rep); free(mark);
    cg->active = 1;
    cg->orig_n = n;
    cg->n_comp = n_comp;
    cg->ap = cap;
    cg->ai = cai;
    cg->vwgt = vwgt;
    cg->g_head = g_head;
    cg->g_next = g_next;
    return 1;

CG_FAIL:
    free(hhead); free(hnext); free(deg); free(hval);
    free(v2g); free(g_rep); free(g_head); free(g_next); free(vwgt);
    free(mark); free(cap); free(cai);
    return 0;
}

static _uint_t uf_find(_uint_t *ancestor, _uint_t x);

static int estimate_ordering_cost_w(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *init_nv,
    const _uint_t *perm,
    _uint_t *out_etree_h,
    double *out_flops,
    double *out_nnz)
{
    _uint_t i, k;
    size_t p;
    _uint_t *pinv, *parent, *anc, *first, *maxfirst, *prevleaf, *height;
    _int_t  *delta;
    _uint_t *colcount, *post, *child, *sib, *stk;
    double flops = 0.0, nnz_est = 0.0;
    _uint_t max_h = 0;

    if (n == 0)
    {
        if (out_etree_h) *out_etree_h = 0;
        if (out_flops) *out_flops = 0.0;
        if (out_nnz) *out_nnz = 0.0;
        return NICS_OK;
    }

    _uint_t *slab = (_uint_t *)malloc((size_t)n * 13U * sizeof(_uint_t));
    if (!slab) return NICS_ERR_OOM;

    pinv     = slab + (size_t)n * 0U;
    parent   = slab + (size_t)n * 1U;
    anc      = slab + (size_t)n * 2U;
    first    = slab + (size_t)n * 3U;
    maxfirst = slab + (size_t)n * 4U;
    prevleaf = slab + (size_t)n * 5U;
    delta    = (_int_t *)(slab + (size_t)n * 6U);
    height   = slab + (size_t)n * 7U;
    colcount = slab + (size_t)n * 8U;
    post     = slab + (size_t)n * 9U;
    child    = slab + (size_t)n * 10U;
    sib      = slab + (size_t)n * 11U;
    stk      = slab + (size_t)n * 12U;

    memset(delta, 0, (size_t)n * sizeof(_int_t));
    memset(height, 0, (size_t)n * sizeof(_uint_t));
    memset(colcount, 0, (size_t)n * sizeof(_uint_t));

    for (k = 0; k < n; ++k)
    {
        pinv[perm[k]] = k;
        parent[k] = NICS_EMPTY;
        anc[k] = k;
        child[k] = NICS_EMPTY;
        sib[k] = NICS_EMPTY;
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t orig = perm[k];
        for (p = sym_ap[orig]; p < sym_ap[orig + 1U]; ++p)
        {
            _uint_t j = pinv[sym_ai[p]];
            if (j < k)
            {
                _uint_t root = uf_find(anc, j);
                if (root != k) { parent[root] = k; anc[root] = k; }
            }
        }
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t par = parent[k];
        if (par != NICS_EMPTY && par > k) { sib[k] = child[par]; child[par] = k; }
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t par = parent[k];
        _uint_t wk = init_nv ? init_nv[perm[k]] : 1U;
        _uint_t ch = height[k] + wk;
        if (ch > max_h) max_h = ch;
        if (par != NICS_EMPTY && par > k && ch > height[par]) height[par] = ch;
    }
    {
        _uint_t np = 0;
        for (k = 0; k < n; ++k)
        {
            if (parent[k] == NICS_EMPTY)
            {
                _int_t top = 0;
                stk[0] = k;
                while (top >= 0)
                {
                    _uint_t u = stk[top];
                    _uint_t c = child[u];
                    if (c == NICS_EMPTY) { top--; post[np++] = u; }
                    else { child[u] = sib[c]; stk[++top] = c; }
                }
            }
        }
        for (i = 0; i < n; ++i)
        {
            first[i] = NICS_EMPTY;
            maxfirst[i] = 0;
            prevleaf[i] = NICS_EMPTY;
            anc[i] = i;
            delta[i] = 0;
        }
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            _uint_t wu = init_nv ? init_nv[perm[u]] : 1U;
            delta[u] = (first[u] == NICS_EMPTY) ? (_int_t)wu : 0;
            for (; u != NICS_EMPTY && first[u] == NICS_EMPTY; u = parent[u])
                first[u] = i;
        }
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            _uint_t orig = perm[u];
            _uint_t par = parent[u];
            _uint_t wu = init_nv ? init_nv[orig] : 1U;
            if (par != NICS_EMPTY) delta[par] -= (_int_t)wu;
            for (p = sym_ap[orig]; p < sym_ap[orig + 1U]; ++p)
            {
                _uint_t j = pinv[sym_ai[p]];
                if (j > u)
                {
                    _uint_t wj = init_nv ? init_nv[perm[j]] : 1U;
                    if (prevleaf[j] == NICS_EMPTY || first[u] > maxfirst[j])
                    {
                        delta[u] += (_int_t)wj;
                        if (prevleaf[j] != NICS_EMPTY)
                        {
                            _uint_t q = uf_find(anc, prevleaf[j]);
                            delta[q] -= (_int_t)wj;
                        }
                        maxfirst[j] = first[u];
                        prevleaf[j] = u;
                    }
                }
            }
            if (par != NICS_EMPTY) anc[u] = par;
        }
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            _int_t c = delta[u];
            _uint_t par = parent[u];
            _uint_t wu = init_nv ? init_nv[perm[u]] : 1U;
            if (c < (_int_t)wu) c = (_int_t)wu;
            colcount[u] = (_uint_t)c;
            if (par != NICS_EMPTY) delta[par] += delta[u];
        }
    }

    for (k = 0; k < n; ++k)
    {
        double w = (double)(init_nv ? init_nv[perm[k]] : 1U);
        double W = (double)(colcount[k] < (init_nv ? init_nv[perm[k]] : 1U) ? (init_nv ? init_nv[perm[k]] : 1U) : colcount[k]);
        double t = (W > w) ? (W - w) : 0.0;
        nnz_est += 2.0 * w * t + w * (w - 1.0);
        flops += 2.0 * (w * t * t + w * (w - 1.0) * t + (w - 1.0) * w * (2.0 * w - 1.0) / 6.0);
    }

    free(slab);
    if (out_etree_h) *out_etree_h = max_h;
    if (out_flops) *out_flops = flops;
    if (out_nnz) *out_nnz = nnz_est;
    return NICS_OK;
}

int nics_compute_ordering_and_cost_w(
    int method,
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *init_nv,
    _uint_t orig_n,
    _uint_t dense_thresh,
    _uint_t *perm,
    _uint_t *out_etree_h,
    double *out_flops,
    double *out_nnz,
    const volatile uint64_t *best_fl_bits,
    const volatile int *abort_nd)
{
    _uint_t i, k, emit_cnt = 0, nel_orig = 0, ndense_cnt = 0, ndense_orig = 0;
    _uint_t max_b, iw_cap, pfree, mindeg = 0, ht_sz, ht_mask, step_iter = 0;
    _uint_t *pe, *len, *elen, *nv, *iw, *deg, *head, *next, *last;
    _uint_t *w, *parent, *in_queue, *dense_list;
    _uint_t *cand_list, *e_tmp, *v_tmp;
    _uint_t *hhead, *hnext;
    _uint_t *sv_tail, *sv_next, *prev_ext;
    _uint_t *ht_touched;
    _uint_t wflg = 2;
    double fl_lb = 0.0;
    int need_cost = (out_etree_h || out_flops || out_nnz);
    int cost_done = 0;
    QGState qgs;
    _uint_t *local_buf = NULL, *wmark = NULL;
    size_t nnz_sym;

    if (orig_n == 0) orig_n = n;
    if (method == NICS_ORD_ND)
    {
        double fac = (orig_n > 0 && dense_thresh > 0) ? ((double)dense_thresh / sqrt((double)orig_n)) : 10.0;
        int rc;
        if (fac < 1.0) fac = 10.0;
        rc = nics_nd_camd_order_w(n, sym_ap, sym_ai, init_nv, orig_n, fac, perm, abort_nd);
        if (rc == NICS_OK && need_cost)
            rc = estimate_ordering_cost_w(n, sym_ap, sym_ai, init_nv, perm, out_etree_h, out_flops, out_nnz);
        return rc;
    }

    if (n == 0)
    {
        if (out_etree_h) *out_etree_h = 0;
        if (out_flops) *out_flops = 0.0;
        if (out_nnz) *out_nnz = 0.0;
        return NICS_OK;
    }
    if (method == ORDERING_NATURAL || n <= 2)
    {
        for (i = 0; i < n; ++i) perm[i] = i;
        if (need_cost)
            return estimate_ordering_cost_w(n, sym_ap, sym_ai, init_nv, perm, out_etree_h, out_flops, out_nnz);
        return NICS_OK;
    }
    nnz_sym = sym_ap[n];
    max_b = (method == ORDERING_AMD) ? orig_n : (orig_n * 4U);
    if (max_b > 500000U) max_b = 500000U;
    if (max_b < orig_n) max_b = orig_n;

    ht_sz = next_pow2_u(n);
    ht_mask = ht_sz - 1U;

    iw_cap = (_uint_t)(nnz_sym + nnz_sym / 2 + (_size_t)n * 4 + 64);
    if ((size_t)iw_cap < nnz_sym + (size_t)n * 2 + 64)
        iw_cap = (_uint_t)(nnz_sym + (size_t)n * 2 + 64);

    pe         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    len        = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elen       = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    nv         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    iw         = (_uint_t *)malloc((size_t)iw_cap * sizeof(_uint_t));
    deg        = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    head       = (_uint_t *)malloc(((size_t)max_b + 1) * sizeof(_uint_t));
    next       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    last       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    w          = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    parent     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    in_queue   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    dense_list = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    cand_list  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    e_tmp      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    v_tmp      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hhead      = (_uint_t *)malloc((size_t)ht_sz * sizeof(_uint_t));
    hnext      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sv_tail    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sv_next    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    prev_ext   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    ht_touched = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    local_buf  = (_uint_t *)malloc(64 * sizeof(_uint_t));
    wmark      = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));

    if (!pe || !len || !elen || !nv || !iw || !deg || !head || !next || !last ||
        !w || !parent || !in_queue || !dense_list || !cand_list || !e_tmp || !v_tmp ||
        !hhead || !hnext || !sv_tail || !sv_next || !prev_ext || !ht_touched ||
        !local_buf || !wmark)
    {
        free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
        free(next); free(last); free(w); free(parent); free(in_queue); free(dense_list);
        free(cand_list); free(e_tmp); free(v_tmp); free(hhead); free(hnext);
        free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
        free(local_buf); free(wmark);
        return NICS_ERR_OOM;
    }

    for (i = 0; i <= max_b; ++i) head[i] = NICS_EMPTY;
    for (i = 0; i < ht_sz; ++i) hhead[i] = NICS_EMPTY;
    for (i = 0; i < n; ++i) { sv_tail[i] = i; sv_next[i] = NICS_EMPTY; }

    if (dense_thresh == 0)
    {
        dense_thresh = (_uint_t)(10.0 * sqrt((double)orig_n));
        if (dense_thresh < 16) dense_thresh = orig_n;
    }
    if (method == ORDERING_AMO3) dense_thresh = (dense_thresh < orig_n / 2U) ? (dense_thresh * 3U / 2U) : orig_n;

    pfree = 0;
    for (i = 0; i < n; ++i)
    {
        _uint_t ss = sym_ap[i], ee = sym_ap[i + 1];
        _uint_t d = ee - ss;
        pe[i] = pfree;
        len[i] = d;
        elen[i] = 0;
        nv[i] = init_nv ? init_nv[i] : 1U;
        parent[i] = NICS_EMPTY;
        next[i] = NICS_EMPTY;
        last[i] = NICS_EMPTY;
        if (d > 0)
        {
            memcpy(iw + pfree, sym_ai + ss, (size_t)d * sizeof(_uint_t));
            pfree += d;
        }
    }

    qgs.n = n;
    qgs.max_b = max_b;
    qgs.method = method;
    qgs.pe = pe;
    qgs.len = len;
    qgs.elen = elen;
    qgs.nv = nv;
    qgs.iw = iw;
    qgs.degree = deg;
    qgs.wmark = wmark;
    qgs.mark_gen = 1;
    qgs.local_buf = local_buf;
    qgs.max_local_deg = 16;

    mindeg = max_b;
    for (i = 0; i < n; ++i)
    {
        _uint_t d_w;
        if (init_nv)
        {
            _uint_t p, pend = pe[i] + len[i];
            d_w = 0;
            for (p = pe[i]; p < pend; ++p) d_w += nv[iw[p]];
        }
        else
        {
            d_w = len[i];
        }
        prev_ext[i] = d_w;
        if (d_w == 0)
        {
            perm[emit_cnt++] = i;
            nel_orig += nv[i];
            nv[i] = 0;
            pe[i] = NICS_EMPTY;
        }
        else if (d_w > dense_thresh && orig_n > 64U)
        {
            dense_list[ndense_cnt++] = i;
            ndense_orig += nv[i];
            nv[i] = 0;
            pe[i] = NICS_EMPTY;
            len[i] = 0;
        }
        else
        {
            _uint_t sc = qg_score_node(&qgs, i, d_w);
            bq_insert(i, sc, max_b, head, next, last, deg, &mindeg);
            in_queue[i] = 1;
        }
    }

    if (ndense_cnt > 0)
    {
        for (i = 0; i < n; ++i)
        {
            if (nv[i] == 0) continue;
            _uint_t p, pend = pe[i] + len[i], dst = pe[i], dw = 0;
            for (p = pe[i]; p < pend; ++p)
            {
                _uint_t u = iw[p];
                if (nv[u] > 0) { iw[dst++] = u; dw += nv[u]; }
            }
            len[i] = dst - pe[i];
            prev_ext[i] = dw;
        }
    }

    while (nel_orig < orig_n - ndense_orig)
    {
        _uint_t me, me_nv, ncand = 0, p, pend, q, qend;
        _uint_t new_el_start;
        _uint_t ext_sum;

        if (best_fl_bits && ((step_iter++ & 255U) == 0U))
        {
            uint64_t bb = __atomic_load_n(best_fl_bits, __ATOMIC_RELAXED);
            double bfl;
            memcpy(&bfl, &bb, sizeof(double));
            if (bfl < 1e299 && fl_lb > bfl * 1.15)
            {
                free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
                free(next); free(last); free(w); free(parent); free(in_queue); free(dense_list);
                free(cand_list); free(e_tmp); free(v_tmp); free(hhead); free(hnext);
                free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
                free(local_buf); free(wmark);
                return NICS_ERR_CANCELLED;
            }
        }

        while (mindeg <= max_b && head[mindeg] == NICS_EMPTY) mindeg++;
        if (mindeg > max_b) break;
        me = head[mindeg];
        bq_remove(me, head, next, last, deg);
        in_queue[me] = 0;

        me_nv = nv[me];
        if (me_nv == 0) continue;

        {
            _uint_t sv;
            _uint_t emit_pos = emit_cnt;
            for (sv = me; sv != NICS_EMPTY; sv = sv_next[sv])
                perm[emit_pos++] = sv;
            emit_cnt = emit_pos;
        }
        parent[me] = NICS_EMPTY;
        nv[me] = 0;

        wflg += 3;
        if (wflg >= (_uint_t)0x70000000U)
        {
            memset(w, 0, (size_t)n * sizeof(_uint_t));
            wflg = 4;
        }
        w[me] = wflg;

        ext_sum = 0;
        for (p = pe[me], pend = pe[me] + elen[me]; p < pend; ++p)
        {
            _uint_t e = iw[p];
            if (pe[e] == NICS_EMPTY) continue;
            for (q = pe[e], qend = pe[e] + len[e]; q < qend; ++q)
            {
                _uint_t u = iw[q];
                if (nv[u] > 0 && w[u] < wflg)
                {
                    w[u] = wflg;
                    cand_list[ncand++] = u;
                    ext_sum += nv[u];
                }
            }
            pe[e] = NICS_EMPTY;
            len[e] = 0;
            parent[e] = me;
        }
        for (p = pe[me] + elen[me], pend = pe[me] + len[me]; p < pend; ++p)
        {
            _uint_t u = iw[p];
            if (nv[u] > 0 && w[u] < wflg)
            {
                w[u] = wflg;
                cand_list[ncand++] = u;
                ext_sum += nv[u];
            }
        }

        nel_orig += me_nv;
        fl_lb += 2.0 * (double)me_nv * (double)ext_sum * (double)ext_sum;
        if (ncand == 0)
        {
            pe[me] = NICS_EMPTY;
            len[me] = 0;
            elen[me] = NICS_EMPTY;
            continue;
        }

        if (pfree + ncand + 1 > iw_cap)
        {
            _uint_t new_pfree = 0;
            qg_compact(n, pe, len, elen, nv, iw, pfree, &new_pfree);
            pfree = new_pfree;
            if (pfree + ncand + 1 > iw_cap || pfree > (iw_cap * 3U) / 4U)
            {
                size_t new_cap = (size_t)iw_cap * 2 + (size_t)ncand + 64;
                _uint_t *niw = (_uint_t *)realloc(iw, new_cap * sizeof(_uint_t));
                if (!niw)
                {
                    free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
                    free(next); free(last); free(w); free(parent); free(in_queue); free(dense_list);
                    free(cand_list); free(e_tmp); free(v_tmp); free(hhead); free(hnext);
                    free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
                    free(local_buf); free(wmark);
                    return NICS_ERR_OOM;
                }
                iw = niw;
                qgs.iw = iw;
                iw_cap = (_uint_t)new_cap;
            }
        }

        new_el_start = pfree;
        memcpy(iw + new_el_start, cand_list, (size_t)ncand * sizeof(_uint_t));
        pfree += ncand;
        pe[me] = new_el_start;
        len[me] = ncand;
        deg[me] = ext_sum;
        elen[me] = NICS_EMPTY;

        {
            _uint_t ci, n_ht = 0;
            _uint_t w_el = wflg + 1;
            _uint_t me_hx = (me + 1U) * 2654435761U;
            _uint_t me_hr = (me + 1U) * 2246822519U;
            if (w_el >= (_uint_t)0x70000000U)
            {
                memset(w, 0, (size_t)n * sizeof(_uint_t));
                wflg = 4; w_el = 5;
                for (ci = 0; ci < ncand; ++ci) w[cand_list[ci]] = wflg;
            }
            for (ci = 0; ci < ncand; ++ci)
            {
                _uint_t u = cand_list[ci];
                _uint_t pu = pe[u], elu = elen[u];
                for (p = pu, pend = pu + elu; p < pend; ++p)
                {
                    _uint_t e = iw[p];
                    if (pe[e] == NICS_EMPTY) continue;
                    if (w[e] != w_el)
                    {
                        w[e] = w_el;
                        prev_ext[e] = deg[e];
                    }
                    if (prev_ext[e] > nv[u]) prev_ext[e] -= nv[u];
                    else prev_ext[e] = 0;
                }
            }

            for (ci = 0; ci < ncand; ++ci)
            {
                _uint_t u = cand_list[ci];
                _uint_t pu = pe[u], lu = len[u], elu = elen[u];
                _uint_t el_dst, v_dst, el_base = pu;
                _uint_t new_elu = 0, new_vlen = 0, new_vw = 0;
                _uint_t ext_u = 0, ext_rec;
                _uint_t d_el_sum = 0;
                _uint_t nvu = nv[u];
                _uint_t d_me_u = (ext_sum > nvu) ? (ext_sum - nvu) : 0;
                _uint_t hsum = me_hx, hxor = me_hr;

                for (p = pu + elu, pend = pu + lu; p < pend; ++p)
                {
                    _uint_t x = iw[p];
                    _uint_t nvx = nv[x];
                    if (nvx > 0 && w[x] != wflg)
                    {
                        _uint_t hx = x + 1U;
                        v_tmp[new_vlen++] = x;
                        new_vw += nvx;
                        hsum += hx * 2654435761U;
                        hxor ^= hx * 2246822519U;
                    }
                }
                for (p = pu, pend = pu + elu; p < pend; ++p)
                {
                    _uint_t e = iw[p];
                    if (pe[e] == NICS_EMPTY) continue;
                    if (prev_ext[e] == 0)
                    {
                        pe[e] = NICS_EMPTY;
                        len[e] = 0;
                        parent[e] = me;
                    }
                    else
                    {
                        _uint_t hx = e + 1U;
                        e_tmp[new_elu++] = e;
                        d_el_sum += prev_ext[e];
                        hsum += hx * 2654435761U;
                        hxor ^= hx * 2246822519U;
                    }
                }

                if (new_elu + 1 + new_vlen > lu)
                {
                    _uint_t need = new_elu + 1 + new_vlen;
                    if (pfree + need > iw_cap)
                    {
                        _uint_t new_pfree = 0;
                        qg_compact(n, pe, len, elen, nv, iw, pfree, &new_pfree);
                        pfree = new_pfree;
                        if (pfree + need > iw_cap || pfree > (iw_cap * 3U) / 4U)
                        {
                            size_t new_cap = (size_t)iw_cap * 2 + (size_t)need + 64;
                            _uint_t *niw = (_uint_t *)realloc(iw, new_cap * sizeof(_uint_t));
                            if (!niw)
                            {
                                free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
                                free(next); free(last); free(w); free(parent); free(in_queue); free(dense_list);
                                free(cand_list); free(e_tmp); free(v_tmp); free(hhead); free(hnext);
                                free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
                                free(local_buf); free(wmark);
                                return NICS_ERR_OOM;
                            }
                            iw = niw;
                            qgs.iw = iw;
                            iw_cap = (_uint_t)new_cap;
                        }
                    }
                    pe[u] = pfree;
                    el_base = pfree;
                    pfree += need;
                }

                el_dst = el_base;
                if (new_elu > 0)
                {
                    memcpy(iw + el_dst, e_tmp, (size_t)new_elu * sizeof(_uint_t));
                    el_dst += new_elu;
                }
                iw[el_dst++] = me;
                elen[u] = el_dst - el_base;
                v_dst = el_dst;
                if (new_vlen > 0)
                {
                    memcpy(iw + v_dst, v_tmp, (size_t)new_vlen * sizeof(_uint_t));
                    v_dst += new_vlen;
                }
                len[u] = v_dst - el_base;

                ext_u = d_me_u + new_vw + d_el_sum;
                ext_rec = prev_ext[u] + d_me_u;
                if (ext_rec < ext_u) ext_u = ext_rec;
                if (orig_n >= nel_orig + ndense_orig + nvu)
                {
                    _uint_t rem = orig_n - nel_orig - ndense_orig - nvu;
                    if (ext_u > rem) ext_u = rem;
                }
                prev_ext[u] = ext_u;

                if (in_queue[u])
                    bq_remove(u, head, next, last, deg);
                if (ext_u == 0)
                {
                    _uint_t sv;
                    for (sv = u; sv != NICS_EMPTY; sv = sv_next[sv])
                        perm[emit_cnt++] = sv;
                    nel_orig += nvu;
                    parent[u] = me;
                    nv[u] = 0;
                    pe[u] = NICS_EMPTY;
                    len[u] = 0;
                    in_queue[u] = 0;
                }
                else
                {
                    _uint_t hb = (hsum ^ (hxor >> 5)) & ht_mask;
                    if (hhead[hb] == NICS_EMPTY) ht_touched[n_ht++] = hb;
                    hnext[u] = hhead[hb];
                    hhead[hb] = u;
                    in_queue[u] = 0;
                }
            }

            for (ci = 0; ci < n_ht; ++ci)
            {
                _uint_t hb = ht_touched[ci];
                _uint_t vi = hhead[hb];
                hhead[hb] = NICS_EMPTY;
                while (vi != NICS_EMPTY)
                {
                    _uint_t next_vi = hnext[vi];
                    if (nv[vi] > 0)
                    {
                        _uint_t lvi = len[vi], elvi = elen[vi], pvi = pe[vi];
                        _uint_t vj = next_vi;
                        _uint_t m_sv = 0;
                        int marked = 0, nchk = 0;

                        while (vj != NICS_EMPTY && nchk < 24)
                        {
                            _uint_t next_vj = hnext[vj];
                            if (nv[vj] > 0 && len[vj] == lvi && elen[vj] == elvi)
                            {
                                _uint_t pvj = pe[vj], pp;
                                int same = 1;
                                nchk++;
                                if (!marked)
                                {
                                    m_sv = ++qgs.mark_gen;
                                    if (m_sv > (_uint_t)0x70000000U)
                                    {
                                        memset(wmark, 0, (size_t)n * sizeof(_uint_t));
                                        m_sv = qgs.mark_gen = 2;
                                    }
                                    for (pp = pvi; pp < pvi + lvi; ++pp) wmark[iw[pp]] = m_sv;
                                    marked = 1;
                                }
                                for (pp = pvj; pp < pvj + lvi; ++pp)
                                {
                                    if (wmark[iw[pp]] != m_sv) { same = 0; break; }
                                }
                                if (same)
                                {
                                    _uint_t nvj = nv[vj];
                                    nv[vi] += nvj;
                                    nv[vj] = 0;
                                    pe[vj] = NICS_EMPTY;
                                    len[vj] = 0;
                                    parent[vj] = vi;
                                    sv_next[sv_tail[vi]] = vj;
                                    sv_tail[vi] = sv_tail[vj];
                                    if (prev_ext[vi] > nvj) prev_ext[vi] -= nvj;
                                    else prev_ext[vi] = 0;
                                }
                            }
                            vj = next_vj;
                        }

                        if (prev_ext[vi] == 0)
                        {
                            _uint_t sv;
                            for (sv = vi; sv != NICS_EMPTY; sv = sv_next[sv])
                                perm[emit_cnt++] = sv;
                            nel_orig += nv[vi];
                            parent[vi] = me;
                            nv[vi] = 0;
                            pe[vi] = NICS_EMPTY;
                            len[vi] = 0;
                        }
                        else
                        {
                            _uint_t sc = qg_score_node(&qgs, vi, prev_ext[vi]);
                            bq_insert(vi, sc, max_b, head, next, last, deg, &mindeg);
                            in_queue[vi] = 1;
                        }
                    }
                    vi = next_vi;
                }
            }
        }
    }

    if (nel_orig < orig_n - ndense_orig)
    {
        for (i = 0; i < n; ++i)
        {
            if (nv[i] > 0)
            {
                _uint_t sv;
                for (sv = i; sv != NICS_EMPTY; sv = sv_next[sv])
                    perm[emit_cnt++] = sv;
                nel_orig += nv[i];
                nv[i] = 0;
            }
        }
    }
    for (k = 0; k < ndense_cnt; ++k)
    {
        perm[emit_cnt++] = dense_list[k];
    }

    if (emit_cnt == n && (n >= 200U || orig_n >= 400U))
    {
        _uint_t top = 0, p_idx = 0;
        for (k = 0; k < n; ++k)
        {
            pe[perm[k]] = k;
            w[k] = NICS_EMPTY;
            len[k] = NICS_EMPTY;
            head[k] = NICS_EMPTY;
            in_queue[k] = 0;
        }
        for (k = 0; k < n; ++k)
        {
            _uint_t orig_r = perm[k];
            _uint_t ps = sym_ap[orig_r], pe_end = sym_ap[orig_r + 1];
            _uint_t p;
            for (p = ps; p < pe_end; ++p)
            {
                _uint_t kc = pe[sym_ai[p]];
                if (kc < k)
                {
                    _uint_t r = kc;
                    while (w[r] != NICS_EMPTY && w[r] != k)
                    {
                        _uint_t nxt = w[r];
                        w[r] = k;
                        r = nxt;
                    }
                    if (w[r] == NICS_EMPTY) { len[r] = k; w[r] = k; }
                }
            }
        }
        for (k = n; k > 0; --k)
        {
            _uint_t c = k - 1, par = len[c];
            if (par != NICS_EMPTY) { next[c] = head[par]; head[par] = c; }
        }
        for (k = 0; k < n; ++k)
        {
            if (len[k] != NICS_EMPTY) continue;
            elen[top++] = k;
            while (top > 0)
            {
                _uint_t u = elen[top - 1];
                if (!in_queue[u])
                {
                    _uint_t ch = head[u], cnt = 0, l, r;
                    in_queue[u] = 1;
                    while (ch != NICS_EMPTY) { elen[top + cnt] = ch; cnt++; ch = next[ch]; }
                    for (l = 0, r = cnt; l + 1 < r; ++l, --r)
                    {
                        _uint_t t = elen[top + l];
                        elen[top + l] = elen[top + r - 1];
                        elen[top + r - 1] = t;
                    }
                    top += cnt;
                }
                else { top--; last[p_idx++] = u; }
            }
        }
        if (p_idx == n)
        {
            for (k = 0; k < n; ++k)
            {
                _uint_t old_k = last[k];
                deg[k] = perm[old_k];
                w[old_k] = k;
            }
            memcpy(perm, deg, (size_t)n * sizeof(_uint_t));

            if (need_cost)
            {
                _uint_t *par_new  = nv;
                _uint_t *pinv_new = pe;
                _uint_t *anc_arr  = elen;
                _uint_t *first_a  = next;
                _uint_t *maxf_a   = prev_ext;
                _uint_t *prevl_a  = in_queue;
                _int_t  *delta_a  = (_int_t *)cand_list;
                _uint_t *ht_a     = e_tmp;
                _uint_t *wk_a     = sv_tail;
                _uint_t max_h = 0;
                double flops = 0.0, nnz_est = 0.0;

                for (k = 0; k < n; ++k)
                {
                    _uint_t old_k = last[k];
                    _uint_t old_p = len[old_k];
                    par_new[k] = (old_p == NICS_EMPTY) ? NICS_EMPTY : w[old_p];
                    pinv_new[perm[k]] = k;
                    wk_a[k] = init_nv ? init_nv[perm[k]] : 1U;
                    anc_arr[k] = k;
                    first_a[k] = NICS_EMPTY;
                    maxf_a[k] = 0;
                    prevl_a[k] = NICS_EMPTY;
                    delta_a[k] = 0;
                    ht_a[k] = 0;
                }
                for (k = 0; k < n; ++k)
                {
                    _uint_t par = par_new[k];
                    _uint_t u = k;
                    _uint_t ch = ht_a[k] + wk_a[k];
                    if (ch > max_h) max_h = ch;
                    if (par != NICS_EMPTY && par > k && ch > ht_a[par]) ht_a[par] = ch;
                    delta_a[k] = (first_a[k] == NICS_EMPTY) ? (_int_t)wk_a[k] : 0;
                    for (; u != NICS_EMPTY && first_a[u] == NICS_EMPTY; u = par_new[u])
                        first_a[u] = k;
                }
                for (k = 0; k < n; ++k)
                {
                    _uint_t orig = perm[k];
                    _uint_t par = par_new[k];
                    size_t p, pe_end = sym_ap[orig + 1];
                    if (par != NICS_EMPTY) delta_a[par] -= (_int_t)wk_a[k];
                    for (p = sym_ap[orig]; p < pe_end; ++p)
                    {
                        _uint_t j = pinv_new[sym_ai[p]];
                        if (j > k)
                        {
                            if (prevl_a[j] == NICS_EMPTY || first_a[k] > maxf_a[j])
                            {
                                _int_t wj = (_int_t)wk_a[j];
                                delta_a[k] += wj;
                                if (prevl_a[j] != NICS_EMPTY)
                                {
                                    _uint_t q = uf_find(anc_arr, prevl_a[j]);
                                    delta_a[q] -= wj;
                                }
                                maxf_a[j] = first_a[k];
                                prevl_a[j] = k;
                            }
                        }
                    }
                    if (par != NICS_EMPTY) anc_arr[k] = par;
                }
                for (k = 0; k < n; ++k)
                {
                    _int_t c = delta_a[k];
                    _uint_t par = par_new[k];
                    _uint_t wk = wk_a[k];
                    if (c < (_int_t)wk) c = (_int_t)wk;
                    if (par != NICS_EMPTY) delta_a[par] += delta_a[k];
                    {
                        double wd = (double)wk;
                        double Wd = (double)c;
                        double t = (Wd > wd) ? (Wd - wd) : 0.0;
                        nnz_est += 2.0 * wd * t + wd * (wd - 1.0);
                        flops += 2.0 * (wd * t * t + wd * (wd - 1.0) * t + (wd - 1.0) * wd * (2.0 * wd - 1.0) / 6.0);
                    }
                }
                if (out_etree_h) *out_etree_h = max_h;
                if (out_flops) *out_flops = flops;
                if (out_nnz) *out_nnz = nnz_est;
                cost_done = 1;
            }
        }
    }

    free(pe); free(len); free(elen); free(nv); free(iw); free(deg); free(head);
    free(next); free(last); free(w); free(parent); free(in_queue); free(dense_list);
    free(cand_list); free(e_tmp); free(v_tmp); free(hhead); free(hnext);
    free(sv_tail); free(sv_next); free(prev_ext); free(ht_touched);
    free(local_buf); free(wmark);

    if (need_cost && !cost_done)
        return estimate_ordering_cost_w(n, sym_ap, sym_ai, init_nv, perm, out_etree_h, out_flops, out_nnz);
    return NICS_OK;
}

int nics_compute_ordering_and_cost(
    int method,
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    _uint_t dense_thresh,
    _uint_t *perm,
    _uint_t *out_etree_h,
    double *out_flops,
    double *out_nnz)
{
    return nics_compute_ordering_and_cost_w(method, n, sym_ap, sym_ai, NULL, n, dense_thresh,
                                             perm, out_etree_h, out_flops, out_nnz, NULL, NULL);
}

int nics_compute_ordering(
    int method,
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    _uint_t dense_thresh,
    _uint_t *perm)
{
    return nics_compute_ordering_and_cost(method, n, sym_ap, sym_ai, dense_thresh, perm,
                                            NULL, NULL, NULL);
}

/* ============================================================================
 * 6. Fast Symbolic Ordering Cost Estimator (Gilbert-Ng-Peyton etree + col counts)
 *    Estimates etree height, NNZ(L+U-I), and factorization FLOPs in near-linear time.
 * ============================================================================ */

static _uint_t uf_find(_uint_t *ancestor, _uint_t x)
{
    _uint_t r = x;
    while (ancestor[r] != r) r = ancestor[r];
    while (ancestor[x] != r)
    {
        _uint_t nxt = ancestor[x];
        ancestor[x] = r;
        x = nxt;
    }
    return r;
}

int nics_estimate_ordering_cost(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *perm,
    _uint_t *out_etree_h,
    double *out_flops,
    double *out_nnz)
{
    _uint_t i, k;
    size_t p;
    _uint_t *pinv, *parent, *anc, *first, *maxfirst, *prevleaf, *height;
    _int_t  *delta;
    _uint_t *colcount, *post, *child, *sib, *stk;
    double flops = 0.0, nnz_est = 0.0;
    _uint_t max_h = 0;

    if (n == 0)
    {
        if (out_etree_h) *out_etree_h = 0;
        if (out_flops) *out_flops = 0.0;
        if (out_nnz) *out_nnz = 0.0;
        return NICS_OK;
    }

    _uint_t *slab = (_uint_t *)malloc((size_t)n * 13U * sizeof(_uint_t));
    if (!slab) return NICS_ERR_OOM;

    pinv     = slab + (size_t)n * 0U;
    parent   = slab + (size_t)n * 1U;
    anc      = slab + (size_t)n * 2U;
    first    = slab + (size_t)n * 3U;
    maxfirst = slab + (size_t)n * 4U;
    prevleaf = slab + (size_t)n * 5U;
    delta    = (_int_t *)(slab + (size_t)n * 6U);
    height   = slab + (size_t)n * 7U;
    colcount = slab + (size_t)n * 8U;
    post     = slab + (size_t)n * 9U;
    child    = slab + (size_t)n * 10U;
    sib      = slab + (size_t)n * 11U;
    stk      = slab + (size_t)n * 12U;

    memset(delta, 0, (size_t)n * sizeof(_int_t));
    memset(height, 0, (size_t)n * sizeof(_uint_t));
    memset(colcount, 0, (size_t)n * sizeof(_uint_t));

    for (k = 0; k < n; ++k)
    {
        pinv[perm[k]] = k;
        parent[k] = NICS_EMPTY;
        anc[k] = k;
        child[k] = NICS_EMPTY;
        sib[k] = NICS_EMPTY;
    }

    /* Exact single-pass etree on the symmetrized graph P * (A + A^T) * P^T */
    for (k = 0; k < n; ++k)
    {
        _uint_t orig = perm[k];
        for (p = sym_ap[orig]; p < sym_ap[orig + 1]; ++p)
        {
            _uint_t j = pinv[sym_ai[p]];
            if (j < k)
            {
                _uint_t root = uf_find(anc, j);
                if (root != k)
                {
                    parent[root] = k;
                    anc[root] = k;
                }
            }
        }
    }

    /* Build children lists & compute exact etree height */
    for (k = 0; k < n; ++k)
    {
        _uint_t par = parent[k];
        if (par != NICS_EMPTY && par > k)
        {
            sib[k] = child[par];
            child[par] = k;
        }
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t par = parent[k];
        if (height[k] + 1 > max_h) max_h = height[k] + 1;
        if (par != NICS_EMPTY && par > k && height[k] + 1 > height[par])
            height[par] = height[k] + 1;
    }

    /* Postorder traversal of etree */
    {
        _uint_t np = 0;
        for (k = 0; k < n; ++k)
        {
            if (parent[k] == NICS_EMPTY)
            {
                _int_t top = 0;
                stk[0] = k;
                while (top >= 0)
                {
                    _uint_t u = stk[top];
                    _uint_t c = child[u];
                    if (c == NICS_EMPTY)
                    {
                        top--;
                        post[np++] = u;
                    }
                    else
                    {
                        child[u] = sib[c];
                        stk[++top] = c;
                    }
                }
            }
        }

        /* Exact Gilbert-Ng-Peyton column count (symmetric factor L of A+A^T) */
        for (i = 0; i < n; ++i)
        {
            first[i] = NICS_EMPTY;
            maxfirst[i] = 0;
            prevleaf[i] = NICS_EMPTY;
            anc[i] = i;
            delta[i] = 0;
        }
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            delta[u] = (first[u] == NICS_EMPTY) ? 1 : 0;
            for (; u != NICS_EMPTY && first[u] == NICS_EMPTY; u = parent[u])
                first[u] = i;
        }

        /* For each row i in postorder, visit all j < i in sym graph (exact skeleton edges!) */
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            _uint_t orig = perm[u];
            _uint_t par = parent[u];
            if (par != NICS_EMPTY) delta[par]--;

            for (p = sym_ap[orig]; p < sym_ap[orig + 1]; ++p)
            {
                _uint_t j = pinv[sym_ai[p]];
                if (j > u)
                {
                    /* j is in column u of lower triangle of A+A^T */
                    if (prevleaf[j] == NICS_EMPTY || first[u] > maxfirst[j])
                    {
                        delta[u]++;
                        if (prevleaf[j] != NICS_EMPTY)
                        {
                            _uint_t q = uf_find(anc, prevleaf[j]);
                            delta[q]--;
                        }
                        maxfirst[j] = first[u];
                        prevleaf[j] = u;
                    }
                }
            }
            if (par != NICS_EMPTY) anc[u] = par;
        }

        for (k = 0; k < n; ++k) colcount[k] = 0;
        /* Accumulate postorder bottom-up */
        for (i = 0; i < np; ++i)
        {
            _uint_t u = post[i];
            _int_t c = delta[u];
            _uint_t par = parent[u];
            if (c < 1) c = 1;
            colcount[u] = (_uint_t)c;
            if (par != NICS_EMPTY) delta[par] += delta[u];
        }
    }

    for (k = 0; k < n; ++k)
    {
        double c = (double)(colcount[k] < 1 ? 1 : colcount[k]);
        if (c > 1.0)
        {
            double off = c - 1.0;
            nnz_est += 2.0 * off;
            flops += 2.0 * off * off;
        }
    }

    free(slab);

    if (out_etree_h) *out_etree_h = max_h;
    if (out_flops) *out_flops = flops;
    if (out_nnz) *out_nnz = nnz_est;
    return NICS_OK;
}

int nics_run_ordering_candidate(NicsLUContext *ctx, NicsOrderCand *cand)
{
    int ret;
    _uint_t sn = ctx->par_sym_n ? ctx->par_sym_n : ctx->n;
    _uint_t on = ctx->par_orig_n ? ctx->par_orig_n : ctx->n;
    const volatile uint64_t *best_ptr = (ctx->par_order_allow_lb_prune && cand->method != NICS_ORD_ND)
                                        ? &ctx->par_order_best_fl_bits : NULL;
    cand->perm = (_uint_t *)malloc((size_t)sn * sizeof(_uint_t));
    if (!cand->perm) { cand->status = NICS_ERR_OOM; return NICS_ERR_OOM; }

    ret = nics_compute_ordering_and_cost_w(cand->method, sn, ctx->par_sym_ap, ctx->par_sym_ai,
                                           ctx->par_sym_vwgt, on, ctx->par_dense_thresh, cand->perm,
                                           &cand->etree_height, &cand->pred_flops, &cand->pred_nnz,
                                           best_ptr, &ctx->par_order_abort_nd);
    cand->status = ret;
    if (cand->method != NICS_ORD_ND)
    {
        if (ret == NICS_OK)
            atomic_min_double_bits(&ctx->par_order_best_fl_bits, cand->pred_flops);
        if ((ret == NICS_OK || ret == NICS_ERR_CANCELLED) && ctx->par_order_amd_total > 0)
        {
            int done = __atomic_add_fetch(&ctx->par_order_amd_done, 1, __ATOMIC_ACQ_REL);
            if (done == ctx->par_order_amd_total)
            {
                uint64_t bb = __atomic_load_n(&ctx->par_order_best_fl_bits, __ATOMIC_RELAXED);
                double bfl;
                memcpy(&bfl, &bb, sizeof(double));
                double fl_eff = bfl * (ctx->is_complex ? 4.0 : 1.0);
                if (fl_eff < 3.5e9)
                    __atomic_store_n(&ctx->par_order_abort_nd, 1, __ATOMIC_RELEASE);
            }
        }
    }
    return ret;
}

/* ============================================================================
 * 7. Iterative Tarjan SCC (Block Triangular Form / BTF)
 *    Operates on the matched directed graph B[u, v] = A[col_match[u], v].
 *    Output perm[0..n-1] places SCCs in block-lower-triangular order (if u->v
 *    exists across blocks, v appears before u), delimited by block_ptr[0..nblocks].
 *    Zero fill-in ever occurs between distinct SCC blocks!
 * ============================================================================ */

int nics_btf_scc(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _uint_t *col_match,
    _uint_t *perm,
    _uint_t *block_ptr,
    _uint_t *out_nblocks)
{
    _uint_t i, idx_cnt = 1, nblk = 0, out_pos = 0, ttop = 0;
    _uint_t *dfn, *low, *tstack, *on_stk, *dfs_v, *dfs_p;

    if (n == 0)
    {
        if (block_ptr) block_ptr[0] = 0;
        if (out_nblocks) *out_nblocks = 0;
        return NICS_OK;
    }

    dfn    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    low    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    tstack = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    on_stk = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    dfs_v  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dfs_p  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!dfn || !low || !tstack || !on_stk || !dfs_v || !dfs_p)
    {
        free(dfn); free(low); free(tstack); free(on_stk); free(dfs_v); free(dfs_p);
        return NICS_ERR_OOM;
    }

    block_ptr[0] = 0;
    for (i = 0; i < n; ++i)
    {
        _int_t dtop;
        if (dfn[i] != 0) continue;

        dtop = 0;
        dfn[i] = low[i] = idx_cnt++;
        tstack[ttop++] = i;
        on_stk[i] = 1;
        dfs_v[0] = i;
        dfs_p[0] = ap[col_match[i]];

        while (dtop >= 0)
        {
            _uint_t u = dfs_v[dtop];
            _uint_t r = col_match[u];
            _uint_t p = dfs_p[dtop];
            _uint_t pe = ap[r + 1];
            int pushed = 0;

            while (p < pe)
            {
                _uint_t v = ai[p++];
                if (dfn[v] == 0)
                {
                    dfs_p[dtop] = p;
                    dfn[v] = low[v] = idx_cnt++;
                    tstack[ttop++] = v;
                    on_stk[v] = 1;
                    dtop++;
                    dfs_v[dtop] = v;
                    dfs_p[dtop] = ap[col_match[v]];
                    pushed = 1;
                    break;
                }
                else if (on_stk[v] && dfn[v] < low[u])
                {
                    low[u] = dfn[v];
                }
            }

            if (!pushed)
            {
                if (low[u] == dfn[u])
                {
                    for (;;)
                    {
                        _uint_t w = tstack[--ttop];
                        on_stk[w] = 0;
                        perm[out_pos++] = w;
                        if (w == u) break;
                    }
                    nblk++;
                    block_ptr[nblk] = out_pos;
                }
                dtop--;
                if (dtop >= 0)
                {
                    _uint_t par = dfs_v[dtop];
                    if (low[u] < low[par]) low[par] = low[u];
                }
            }
        }
    }

    free(dfn); free(low); free(tstack); free(on_stk); free(dfs_v); free(dfs_p);
    if (out_nblocks) *out_nblocks = nblk;
    return NICS_OK;
}

/* ============================================================================
 * 8. Duff-Koster MC64 Maximum-Product Weighted Bipartite Matching & Scaling
 *    Minimizes sum(-log(|a_ij| / rmax_i)) via shortest augmenting paths
 *    (sparse Dijkstra with indexed binary min-heap + LP dual scaling).
 *    Preserves natural diagonal when all diagonals are already well-scaled.
 * ============================================================================ */

static inline void mc64_heap_sift_up(
    _uint_t pos, _uint_t *heap, _int_t *hpos, const double *d)
{
    _uint_t node = heap[pos];
    double dv = d[node];
    while (pos > 0)
    {
        _uint_t par = (pos - 1) >> 1;
        _uint_t pnode = heap[par];
        if (d[pnode] <= dv) break;
        heap[pos] = pnode;
        hpos[pnode] = (_int_t)pos;
        pos = par;
    }
    heap[pos] = node;
    hpos[node] = (_int_t)pos;
}

static inline void mc64_heap_sift_down(
    _uint_t pos, _uint_t hsz, _uint_t *heap, _int_t *hpos, const double *d)
{
    _uint_t node = heap[pos];
    double dv = d[node];
    for (;;)
    {
        _uint_t left = (pos << 1) + 1;
        _uint_t right, best;
        if (left >= hsz) break;
        best = left;
        right = left + 1;
        if (right < hsz && d[heap[right]] < d[heap[left]]) best = right;
        if (d[heap[best]] >= dv) break;
        heap[pos] = heap[best];
        hpos[heap[pos]] = (_int_t)pos;
        pos = best;
    }
    heap[pos] = node;
    hpos[node] = (_int_t)pos;
}

int nics_mc64_matching(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _double_t *ax,
    int is_complex,
    _uint_t *row_match,
    _uint_t *col_match,
    _double_t *row_scale,
    _double_t *col_scale,
    _uint_t *out_sing_row,
    int *out_used_mc64)
{
    _uint_t i, zero_diag = 0, weak_diag = 0;
    size_t nnz, p;
    double *log_rmax, *c_val, *u, *v, *d;
    _uint_t *pr, *heap, *touched, *settled;
    _int_t *hpos;
    unsigned char *in_touched;
    const double INF_W = 1e100;

    if (out_used_mc64) *out_used_mc64 = 0;
    if (n == 0) return NICS_OK;
    if (!ax)
        return nics_max_matching(n, ap, ai, row_match, col_match, out_sing_row);

    log_rmax = (double *)malloc((size_t)n * sizeof(double));
    if (!log_rmax) return NICS_ERR_OOM;

    for (i = 0; i < n; ++i)
    {
        double rmax = 0.0, dabs = 0.0;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double av = is_complex
                        ? nics_cabs(ax[2 * p], ax[2 * p + 1])
                        : fabs(ax[p]);
            if (av > rmax) rmax = av;
            if (ai[p] == i) dabs = av;
        }
        if (rmax <= 0.0)
        {
            free(log_rmax);
            return nics_max_matching(n, ap, ai, row_match, col_match, out_sing_row);
        }
        log_rmax[i] = log(rmax);
        if (dabs <= 0.0) zero_diag++;
        else if (dabs < 1e-3 * rmax) weak_diag++;
    }

    /* Fast path: natural diagonal already covers all rows with strong pivots */
    if (zero_diag == 0 && weak_diag == 0)
    {
        for (i = 0; i < n; ++i)
        {
            row_match[i] = i;
            col_match[i] = i;
        }
        free(log_rmax);
        return NICS_OK;
    }

    nnz = (size_t)ap[n];
    c_val      = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    u          = (double *)malloc((size_t)n * sizeof(double));
    v          = (double *)malloc((size_t)n * sizeof(double));
    d          = (double *)malloc((size_t)n * sizeof(double));
    pr         = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    heap       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hpos       = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    touched    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    settled    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    in_touched = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));

    if (!c_val || !u || !v || !d || !pr || !heap || !hpos || !touched || !settled || !in_touched)
    {
        free(log_rmax); free(c_val); free(u); free(v); free(d);
        free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        v[i] = INF_W;
        d[i] = INF_W;
        pr[i] = NICS_EMPTY;
        hpos[i] = -1;
        row_match[i] = NICS_EMPTY;
        col_match[i] = NICS_EMPTY;
    }

    /* Precompute log weights and initial column duals */
    for (i = 0; i < n; ++i)
    {
        double lrm = log_rmax[i];
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double av = is_complex
                        ? nics_cabs(ax[2 * p], ax[2 * p + 1])
                        : fabs(ax[p]);
            if (av > 0.0)
            {
                double w = lrm - log(av);
                _uint_t j = ai[p];
                if (w < 0.0) w = 0.0;
                c_val[p] = w;
                if (w < v[j]) v[j] = w;
            }
            else
            {
                c_val[p] = -1.0;
            }
        }
    }

    for (i = 0; i < n; ++i)
    {
        if (v[i] >= INF_W * 0.5) goto fallback_unweighted;
    }

    /* Initial row duals u[i] = min_j (c_ij - v[j]) >= 0 */
    for (i = 0; i < n; ++i)
    {
        double umin = INF_W;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] >= 0.0)
            {
                double rc = c_val[p] - v[ai[p]];
                if (rc < umin) umin = rc;
            }
        }
        if (umin >= INF_W * 0.5) goto fallback_unweighted;
        u[i] = (umin > 0.0) ? umin : 0.0;
    }

    /* Greedy pass 0: preserve tight diagonal matches where optimal */
    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (ai[p] == i && c_val[p] >= 0.0)
            {
                if (c_val[p] - u[i] - v[i] <= 1e-12)
                {
                    row_match[i] = i;
                    col_match[i] = i;
                }
                break;
            }
        }
    }

    /* Greedy pass 1 & 2: tight edges + 2-hop augmenting */
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != NICS_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] < 0.0) continue;
            _uint_t j = ai[p];
            if (c_val[p] - u[i] - v[j] <= 1e-12)
            {
                if (col_match[j] == NICS_EMPTY)
                {
                    row_match[i] = j;
                    col_match[j] = i;
                    break;
                }
            }
        }
    }
    for (i = 0; i < n; ++i)
    {
        if (row_match[i] != NICS_EMPTY) continue;
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            if (c_val[p] < 0.0) continue;
            _uint_t j = ai[p];
            if (c_val[p] - u[i] - v[j] <= 1e-12)
            {
                _uint_t r2 = col_match[j];
                if (r2 != NICS_EMPTY)
                {
                    size_t p2;
                    for (p2 = ap[r2]; p2 < ap[r2 + 1]; ++p2)
                    {
                        if (c_val[p2] < 0.0) continue;
                        _uint_t j2 = ai[p2];
                        if (col_match[j2] == NICS_EMPTY && c_val[p2] - u[r2] - v[j2] <= 1e-12)
                        {
                            row_match[r2] = j2; col_match[j2] = r2;
                            row_match[i]  = j;  col_match[j]  = i;
                            break;
                        }
                    }
                    if (row_match[i] != NICS_EMPTY) break;
                }
            }
        }
    }

    /* Sparse Dijkstra shortest augmenting path for each remaining unmatched row */
    for (i = 0; i < n; ++i)
    {
        double lsp = INF_W;
        _uint_t best_j = NICS_EMPTY;
        _uint_t hsz = 0, n_touched = 0, n_settled = 0, t;

        if (row_match[i] != NICS_EMPTY) continue;

        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            double rc;
            _uint_t j;
            if (c_val[p] < 0.0) continue;
            j = ai[p];
            rc = c_val[p] - u[i] - v[j];
            if (rc < 0.0) rc = 0.0;
            if (rc < lsp && rc < d[j])
            {
                d[j] = rc;
                pr[j] = i;
                if (!in_touched[j]) { in_touched[j] = 1; touched[n_touched++] = j; }
                if (col_match[j] == NICS_EMPTY)
                {
                    lsp = rc;
                    best_j = j;
                }
                else
                {
                    if (hpos[j] < 0)
                    {
                        heap[hsz] = j;
                        hpos[j] = (_int_t)hsz;
                        mc64_heap_sift_up(hsz, heap, hpos, d);
                        hsz++;
                    }
                    else
                    {
                        mc64_heap_sift_up((_uint_t)hpos[j], heap, hpos, d);
                    }
                }
            }
        }

        while (hsz > 0)
        {
            _uint_t j = heap[0];
            double dj = d[j];
            _uint_t r;

            if (dj >= lsp) break;

            hsz--;
            if (hsz > 0)
            {
                heap[0] = heap[hsz];
                hpos[heap[0]] = 0;
                mc64_heap_sift_down(0, hsz, heap, hpos, d);
            }
            hpos[j] = -1;
            settled[n_settled++] = j;

            r = col_match[j];
            for (p = ap[r]; p < ap[r + 1]; ++p)
            {
                _uint_t j2;
                double rc, nd;
                if (c_val[p] < 0.0) continue;
                j2 = ai[p];
                rc = c_val[p] - u[r] - v[j2];
                if (rc < 0.0) rc = 0.0;
                nd = dj + rc;
                if (nd < lsp && nd < d[j2])
                {
                    d[j2] = nd;
                    pr[j2] = r;
                    if (!in_touched[j2]) { in_touched[j2] = 1; touched[n_touched++] = j2; }
                    if (col_match[j2] == NICS_EMPTY)
                    {
                        lsp = nd;
                        best_j = j2;
                    }
                    else
                    {
                        if (hpos[j2] < 0)
                        {
                            heap[hsz] = j2;
                            hpos[j2] = (_int_t)hsz;
                            mc64_heap_sift_up(hsz, heap, hpos, d);
                            hsz++;
                        }
                        else
                        {
                            mc64_heap_sift_up((_uint_t)hpos[j2], heap, hpos, d);
                        }
                    }
                }
            }
        }

        if (best_j == NICS_EMPTY) goto fallback_unweighted;

        /* Dual updates maintaining c_ij - u_i - v_j >= 0 */
        u[i] += lsp;
        for (t = 0; t < n_settled; ++t)
        {
            _uint_t k = settled[t];
            _uint_t r = col_match[k];
            double delta = lsp - d[k];
            u[r] += delta;
            v[k] -= delta;
        }

        /* Augment along alternating path */
        {
            _uint_t c = best_j;
            while (c != NICS_EMPTY)
            {
                _uint_t r = pr[c];
                _uint_t nc = row_match[r];
                row_match[r] = c;
                col_match[c] = r;
                c = nc;
            }
        }

        for (t = 0; t < n_touched; ++t)
        {
            _uint_t jt = touched[t];
            d[jt] = INF_W;
            hpos[jt] = -1;
            pr[jt] = NICS_EMPTY;
            in_touched[jt] = 0;
        }
    }

    /* Emit balanced LP dual scaling: |Dr * A * Dc| <= 1, matched diag == 1 */
    if (row_scale && col_scale)
    {
        double min_dr = 1e100, max_dr = -1e100;
        double min_dc = 1e100, max_dc = -1e100;
        double shift;
        for (i = 0; i < n; ++i)
        {
            double drl = u[i] - log_rmax[i];
            double dcl = v[i];
            u[i] = drl;
            if (drl < min_dr) min_dr = drl;
            if (drl > max_dr) max_dr = drl;
            if (dcl < min_dc) min_dc = dcl;
            if (dcl > max_dc) max_dc = dcl;
        }
        shift = 0.25 * ((min_dr + max_dr) - (min_dc + max_dc));
        for (i = 0; i < n; ++i)
        {
            double drl = u[i] - shift;
            double dcl = v[i] + shift;
            if (drl >  300.0) drl =  300.0;
            if (drl < -300.0) drl = -300.0;
            if (dcl >  300.0) dcl =  300.0;
            if (dcl < -300.0) dcl = -300.0;
            row_scale[i] = exp(drl);
            col_scale[i] = exp(dcl);
        }
    }

    if (out_used_mc64) *out_used_mc64 = 1;
    free(log_rmax); free(c_val); free(u); free(v); free(d);
    free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
    return NICS_OK;

fallback_unweighted:
    free(log_rmax); free(c_val); free(u); free(v); free(d);
    free(pr); free(heap); free(hpos); free(touched); free(settled); free(in_touched);
    return nics_max_matching(n, ap, ai, row_match, col_match, out_sing_row);
}

/* ============================================================================
 * 9. Davis-Gilbert-Ng-Peyton COLAMD Ordering (A^T A or A A^T via Bipartite Quotient Graph)
 *    Operates directly on row-aligned CSR B (or B^T when transpose=1) without forming B^T B.
 *    Uses dense-row/col pruning, w[] aggressive element absorption, and Knuth-hashed
 *    indistinguishable supercolumn merging.
 * ============================================================================ */

static int colamd_compact_elems(
    _uint_t n, const unsigned char *row_alive,
    _uint_t *elem_start, const _uint_t *elem_len, _uint_t *elem_cap,
    _uint_t **buf_ptr, size_t *cap_ptr, size_t *tail_ptr, size_t extra_need)
{
    size_t used = 0, new_cap;
    _uint_t r, *nb;
    for (r = 0; r < n; ++r)
    {
        if (row_alive[r]) used += elem_len[r];
    }
    new_cap = used * 2 + extra_need + (size_t)n * 2 + 64;
    nb = (_uint_t *)malloc(new_cap * sizeof(_uint_t));
    if (!nb) return NICS_ERR_OOM;
    used = 0;
    for (r = 0; r < n; ++r)
    {
        if (row_alive[r])
        {
            _uint_t l = elem_len[r];
            if (l > 0) memcpy(nb + used, (*buf_ptr) + elem_start[r], (size_t)l * sizeof(_uint_t));
            elem_start[r] = (_uint_t)used;
            elem_cap[r]   = l;
            used += l;
        }
    }
    free(*buf_ptr);
    *buf_ptr = nb;
    *cap_ptr = new_cap;
    *tail_ptr = used;
    return NICS_OK;
}

static int colamd_compact_vars(
    _uint_t n, const unsigned char *col_alive,
    _uint_t *col_start, const _uint_t *col_len, _uint_t *col_cap,
    _uint_t **buf_ptr, size_t *cap_ptr, size_t *tail_ptr, size_t extra_need)
{
    size_t used = 0, new_cap;
    _uint_t c, *nb;
    for (c = 0; c < n; ++c)
    {
        if (col_alive[c]) used += col_len[c] + 4;
    }
    new_cap = used * 2 + extra_need + (size_t)n * 2 + 64;
    nb = (_uint_t *)malloc(new_cap * sizeof(_uint_t));
    if (!nb) return NICS_ERR_OOM;
    used = 0;
    for (c = 0; c < n; ++c)
    {
        if (col_alive[c])
        {
            _uint_t l = col_len[c];
            if (l > 0) memcpy(nb + used, (*buf_ptr) + col_start[c], (size_t)l * sizeof(_uint_t));
            col_start[c] = (_uint_t)used;
            col_cap[c]   = l + 4;
            used += l + 4;
        }
    }
    free(*buf_ptr);
    *buf_ptr = nb;
    *cap_ptr = new_cap;
    *tail_ptr = used;
    return NICS_OK;
}

int nics_colamd_order(
    _uint_t n,
    const _uint_t *bp,
    const _uint_t *bi,
    int transpose,
    double dense_thresh,
    _uint_t *perm_out)
{
    _uint_t i, r, c, mindeg = 0, out_k = 0;
    _uint_t dense_row_th, dense_col_th;
    size_t nnz, e_cap, e_tail = 0, v_cap, v_tail = 0;
    const _uint_t *m_ap = bp, *m_ai = bi;
    _uint_t *tr_ap = NULL, *tr_ai = NULL;

    _uint_t *elem_start = NULL, *elem_len = NULL, *elem_cap = NULL, *row_score = NULL, *elem_buf = NULL;
    _uint_t *col_start = NULL, *col_len = NULL, *col_cap = NULL, *col_deg = NULL, *var_buf = NULL;
    _uint_t *head = NULL, *bnext = NULL, *bprev = NULL;
    _uint_t *child_head = NULL, *child_tail = NULL, *child_next = NULL;
    _uint_t *u_list = NULL, *w_tag = NULL, *col_hash = NULL, *hash_head = NULL, *hash_next = NULL;
    _uint_t *roots = NULL, n_roots = 0, *dense_cols = NULL, n_dense = 0, *cmp_tag = NULL;
    _int_t *nv = NULL, *w = NULL;
    unsigned char *row_alive = NULL, *col_alive = NULL;
    _uint_t tag_u = 1, tag_w = 1, tag_cmp = 1, hash_mod;

    if (n == 0) return NICS_OK;
    for (i = 0; i < n; ++i) perm_out[i] = i;
    if (n <= 2) return NICS_OK;

    nnz = (size_t)bp[n];
    if (transpose)
    {
        tr_ap = (_uint_t *)calloc((size_t)n + 1, sizeof(_uint_t));
        tr_ai = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
        if (!tr_ap || !tr_ai) { free(tr_ap); free(tr_ai); return NICS_ERR_OOM; }
        for (size_t p = 0; p < nnz; ++p) tr_ap[bi[p] + 1]++;
        for (i = 0; i < n; ++i) tr_ap[i + 1] += tr_ap[i];
        {
            _uint_t *pos = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
            if (!pos) { free(tr_ap); free(tr_ai); return NICS_ERR_OOM; }
            memcpy(pos, tr_ap, (size_t)n * sizeof(_uint_t));
            for (r = 0; r < n; ++r)
            {
                for (_uint_t p = bp[r]; p < bp[r + 1]; ++p)
                    tr_ai[pos[bi[p]]++] = r;
            }
            free(pos);
        }
        m_ap = tr_ap; m_ai = tr_ai;
    }

    if (dense_thresh <= 0.0) dense_thresh = 10.0;
    {
        double sq = sqrt((double)n);
        _uint_t th_r = (_uint_t)(dense_thresh * sq);
        _uint_t th_c = (_uint_t)(dense_thresh * sq);
        dense_row_th = (th_r < 32U) ? 32U : th_r;
        dense_col_th = (th_c < 32U) ? 32U : th_c;
        if (dense_row_th > n) dense_row_th = n;
        if (dense_col_th > n) dense_col_th = n;
    }

    hash_mod = n;
    elem_start = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elem_len   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    elem_cap   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    row_score  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_start  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_len    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_cap    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_deg    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    head       = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    bnext      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    bprev      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_head = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_tail = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_next = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    u_list     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    w_tag      = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    col_hash   = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    hash_head  = (_uint_t *)malloc((size_t)hash_mod * sizeof(_uint_t));
    hash_next  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    roots      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dense_cols = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    cmp_tag    = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    nv         = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    w          = (_int_t *)calloc((size_t)n, sizeof(_int_t));
    row_alive  = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));
    col_alive  = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));

    e_cap = nnz * 2 + (size_t)n * 4 + 64;
    v_cap = nnz * 2 + (size_t)n * 8 + 64;
    elem_buf = (_uint_t *)malloc(e_cap * sizeof(_uint_t));
    var_buf  = (_uint_t *)malloc(v_cap * sizeof(_uint_t));

    if (!elem_start || !elem_len || !elem_cap || !row_score ||
        !col_start || !col_len || !col_cap || !col_deg ||
        !head || !bnext || !bprev || !child_head || !child_tail || !child_next ||
        !u_list || !w_tag || !col_hash || !hash_head || !hash_next ||
        !roots || !dense_cols || !cmp_tag || !nv || !w ||
        !row_alive || !col_alive || !elem_buf || !var_buf)
    {
        goto oom_fail;
    }

    for (i = 0; i <= n; ++i) head[i] = NICS_EMPTY;
    for (i = 0; i < n; ++i)
    {
        bnext[i] = bprev[i] = NICS_EMPTY;
        child_head[i] = child_tail[i] = i;
        child_next[i] = NICS_EMPTY;
        hash_head[i] = NICS_EMPTY;
        hash_next[i] = NICS_EMPTY;
        nv[i] = 1;
    }

    /* Count column lengths across non-dense rows & initialize row elements */
    for (r = 0; r < n; ++r)
    {
        _uint_t rs = m_ap[r], re = m_ap[r + 1], rlen = re - rs;
        if (rlen == 0 || rlen > dense_row_th) continue;
        row_alive[r] = 1;
        elem_start[r] = (_uint_t)e_tail;
        elem_len[r] = rlen;
        elem_cap[r] = rlen;
        row_score[r] = rlen;
        memcpy(elem_buf + e_tail, m_ai + rs, (size_t)rlen * sizeof(_uint_t));
        e_tail += rlen;
        for (_uint_t p = rs; p < re; ++p) col_len[m_ai[p]]++;
    }

    /* Identify dense columns (placed at the very end) */
    for (c = 0; c < n; ++c)
    {
        if (col_len[c] > dense_col_th && col_len[c] > (n / 8U))
        {
            dense_cols[n_dense++] = c;
            col_alive[c] = 0;
        }
        else if (col_len[c] == 0)
        {
            roots[n_roots++] = c;
            col_alive[c] = 0;
            out_k++;
        }
        else
        {
            col_alive[c] = 1;
            col_start[c] = (_uint_t)v_tail;
            col_cap[c]   = col_len[c] + 4;
            v_tail += col_cap[c];
            col_len[c] = 0;
        }
    }

    /* Populate var_buf and filter dense cols out of elem_buf if any */
    if (v_tail > v_cap)
    {
        _uint_t *nb = (_uint_t *)realloc(var_buf, (v_tail + 64) * sizeof(_uint_t));
        if (!nb) goto oom_fail;
        var_buf = nb; v_cap = v_tail + 64;
    }
    for (r = 0; r < n; ++r)
    {
        _uint_t wr = 0, es, el;
        if (!row_alive[r]) continue;
        es = elem_start[r]; el = elem_len[r];
        for (_uint_t q = 0; q < el; ++q)
        {
            _uint_t col = elem_buf[es + q];
            if (col_alive[col])
            {
                elem_buf[es + wr++] = col;
                var_buf[col_start[col] + col_len[col]++] = r;
            }
        }
        elem_len[r] = wr;
        row_score[r] = wr;
        if (wr == 0) row_alive[r] = 0;
    }

    /* Initial approximate external column degrees and bucket insertion */
    for (c = 0; c < n; ++c)
    {
        _uint_t deg = 0, cs, cl;
        if (!col_alive[c]) continue;
        cs = col_start[c]; cl = col_len[c];
        for (_uint_t q = 0; q < cl; ++q)
        {
            _uint_t row = var_buf[cs + q];
            if (row_alive[row] && row_score[row] > 1)
                deg += row_score[row] - 1;
        }
        if (deg > n - out_k - 1) deg = n - out_k - 1;
        col_deg[c] = deg;
        {
            _uint_t h = head[deg];
            bnext[c] = h; bprev[c] = NICS_EMPTY;
            if (h != NICS_EMPTY) bprev[h] = c;
            head[deg] = c;
        }
    }

    /* Main quotient-graph minimum-degree elimination loop */
    mindeg = 0;
    while (out_k + n_dense < n)
    {
        _uint_t p, np, u_len = 0, u_weight = 0, first_r = NICS_EMPTY, enew;
        _uint_t cp, cpl;

        while (mindeg <= n && head[mindeg] == NICS_EMPTY) mindeg++;
        if (mindeg > n) break;

        p = head[mindeg];
        {
            _uint_t nx = bnext[p];
            head[mindeg] = nx;
            if (nx != NICS_EMPTY) bprev[nx] = NICS_EMPTY;
            bnext[p] = bprev[p] = NICS_EMPTY;
        }
        col_alive[p] = 0;
        np = (_uint_t)nv[p];
        roots[n_roots++] = p;
        out_k += np;
        if (out_k + n_dense >= n) break;

        /* Gather union of alive columns across all alive rows in col[p] */
        if (++tag_u == 0) { memset(w_tag, 0, (size_t)n * sizeof(_uint_t)); tag_u = 1; }
        cp = col_start[p]; cpl = col_len[p];
        for (_uint_t q = 0; q < cpl; ++q)
        {
            _uint_t row = var_buf[cp + q];
            _uint_t es, el;
            if (!row_alive[row]) continue;
            row_alive[row] = 0;
            if (first_r == NICS_EMPTY) first_r = row;
            es = elem_start[row]; el = elem_len[row];
            for (_uint_t s = 0; s < el; ++s)
            {
                _uint_t nb = elem_buf[es + s];
                if (!col_alive[nb]) continue;
                if (w_tag[nb] != tag_u)
                {
                    w_tag[nb] = tag_u;
                    u_list[u_len++] = nb;
                    u_weight += (_uint_t)nv[nb];
                }
            }
        }
        if (u_len == 0) continue;

        /* Create merged element enew = first_r */
        enew = first_r;
        if (u_len <= elem_cap[enew])
        {
            memcpy(elem_buf + elem_start[enew], u_list, (size_t)u_len * sizeof(_uint_t));
        }
        else
        {
            if (e_tail + u_len > e_cap)
            {
                if (colamd_compact_elems(n, row_alive, elem_start, elem_len, elem_cap,
                                         &elem_buf, &e_cap, &e_tail, (size_t)u_len) != NICS_OK)
                    goto oom_fail;
            }
            elem_start[enew] = (_uint_t)e_tail;
            elem_cap[enew]   = u_len;
            memcpy(elem_buf + e_tail, u_list, (size_t)u_len * sizeof(_uint_t));
            e_tail += u_len;
        }
        elem_len[enew]  = u_len;
        row_score[enew] = u_weight;
        row_alive[enew] = 1;

        /* Set-difference pass w[row] = row_score[row] - sum_{c in U \cap row} nv[c] */
        if (++tag_w == 0) { memset(cmp_tag, 0, (size_t)n * sizeof(_uint_t)); tag_w = 1; }
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            _uint_t cs = col_start[col], cl = col_len[col], wr = 0;
            for (_uint_t q = 0; q < cl; ++q)
            {
                _uint_t row = var_buf[cs + q];
                if (!row_alive[row]) continue;
                var_buf[cs + wr++] = row;
                if (cmp_tag[row] != tag_w)
                {
                    cmp_tag[row] = tag_w;
                    w[row] = (_int_t)row_score[row];
                }
                w[row] -= nv[col];
            }
            col_len[col] = wr;
        }

        /* Remove cols from buckets, absorb subset rows (w[r]<=0), recompute external deg & hash */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            _uint_t od = col_deg[col], cs, cl, wr = 0, d_ext, h = 0;
            /* Unlink from degree bucket */
            {
                _uint_t pv = bprev[col], nx = bnext[col];
                if (pv != NICS_EMPTY) bnext[pv] = nx;
                else if (head[od] == col) head[od] = nx;
                if (nx != NICS_EMPTY) bprev[nx] = pv;
                bprev[col] = bnext[col] = NICS_EMPTY;
            }
            cs = col_start[col]; cl = col_len[col];
            d_ext = (u_weight > (_uint_t)nv[col]) ? (u_weight - (_uint_t)nv[col]) : 0;
            for (_uint_t q = 0; q < cl; ++q)
            {
                _uint_t row = var_buf[cs + q];
                if (!row_alive[row]) continue;
                if (w[row] <= 0)
                {
                    row_alive[row] = 0;
                    continue;
                }
                var_buf[cs + wr++] = row;
                d_ext += (_uint_t)w[row];
                h = h * 2654435761U + (row + 1U);
            }
            /* Append enew to var_buf[col] */
            if (wr >= col_cap[col])
            {
                _uint_t ncap = wr * 2 + 6;
                if (v_tail + ncap > v_cap)
                {
                    col_len[col] = wr;
                    if (colamd_compact_vars(n, col_alive, col_start, col_len, col_cap,
                                            &var_buf, &v_cap, &v_tail, (size_t)ncap) != NICS_OK)
                        goto oom_fail;
                    cs = col_start[col];
                }
                if (wr > 0) memcpy(var_buf + v_tail, var_buf + cs, (size_t)wr * sizeof(_uint_t));
                col_start[col] = (_uint_t)v_tail;
                col_cap[col]   = ncap;
                v_tail += ncap;
                cs = col_start[col];
            }
            var_buf[cs + wr++] = enew;
            col_len[col] = wr;
            h = h * 2654435761U + (enew + 1U);
            col_hash[col] = h % hash_mod;

            {
                _uint_t rem = (n > out_k + (_uint_t)nv[col]) ? (n - out_k - (_uint_t)nv[col]) : 0;
                if (d_ext > rem) d_ext = rem;
            }
            col_deg[col] = d_ext;

            /* Push into hash bucket for supercolumn merging */
            {
                _uint_t hb = col_hash[col];
                hash_next[col] = hash_head[hb];
                hash_head[hb] = col;
            }
        }

        /* Merge indistinguishable supercolumns colliding in hash_head */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t c1 = u_list[idx], hb, prev_h, c2;
            if (!col_alive[c1]) continue;
            hb = col_hash[c1];
            /* Compare c1 with other entries in hash_head[hb] */
            if (++tag_cmp == 0) { memset(w_tag, 0, (size_t)n * sizeof(_uint_t)); tag_cmp = 1; }
            for (_uint_t q = 0; q < col_len[c1]; ++q)
                w_tag[var_buf[col_start[c1] + q]] = tag_cmp;

            prev_h = NICS_EMPTY;
            c2 = hash_head[hb];
            while (c2 != NICS_EMPTY)
            {
                _uint_t nx = hash_next[c2];
                if (c2 != c1 && col_alive[c2] && col_len[c2] == col_len[c1])
                {
                    int same = 1;
                    _uint_t cs2 = col_start[c2], cl2 = col_len[c2];
                    for (_uint_t q = 0; q < cl2; ++q)
                    {
                        if (w_tag[var_buf[cs2 + q]] != tag_cmp) { same = 0; break; }
                    }
                    if (same)
                    {
                        /* Absorb c2 into c1 */
                        col_alive[c2] = 0;
                        nv[c1] += nv[c2];
                        if (col_deg[c1] > (_uint_t)nv[c2]) col_deg[c1] -= (_uint_t)nv[c2];
                        else col_deg[c1] = 0;
                        nv[c2] = -1;
                        child_next[child_tail[c1]] = child_head[c2];
                        child_tail[c1] = child_tail[c2];
                        if (prev_h != NICS_EMPTY) hash_next[prev_h] = nx;
                        else hash_head[hb] = nx;
                        c2 = nx;
                        continue;
                    }
                }
                prev_h = c2;
                c2 = nx;
            }
        }
        /* Clear hash buckets & re-insert surviving supercolumns into degree buckets */
        for (_uint_t idx = 0; idx < u_len; ++idx)
        {
            _uint_t col = u_list[idx];
            hash_head[col_hash[col]] = NICS_EMPTY;
            hash_next[col] = NICS_EMPTY;
            if (col_alive[col])
            {
                _uint_t d = col_deg[col];
                _uint_t h = head[d];
                bnext[col] = h; bprev[col] = NICS_EMPTY;
                if (h != NICS_EMPTY) bprev[h] = col;
                head[d] = col;
                if (d < mindeg) mindeg = d;
            }
        }
    }

    /* Emit full permutation: expanded roots followed by dense columns */
    {
        _uint_t pos = 0;
        for (i = 0; i < n_roots; ++i)
        {
            _uint_t cur = child_head[roots[i]];
            while (cur != NICS_EMPTY && pos < n)
            {
                perm_out[pos++] = cur;
                cur = child_next[cur];
            }
        }
        for (i = 0; i < n_dense && pos < n; ++i)
        {
            _uint_t cur = child_head[dense_cols[i]];
            while (cur != NICS_EMPTY && pos < n)
            {
                perm_out[pos++] = cur;
                cur = child_next[cur];
            }
        }
        /* Safety: append any remaining unvisited columns */
        if (pos < n)
        {
            memset(col_alive, 0, (size_t)n);
            for (i = 0; i < pos; ++i) col_alive[perm_out[i]] = 1;
            for (i = 0; i < n; ++i) if (!col_alive[i] && pos < n) perm_out[pos++] = i;
        }
    }

    free(tr_ap); free(tr_ai);
    free(elem_start); free(elem_len); free(elem_cap); free(row_score); free(elem_buf);
    free(col_start); free(col_len); free(col_cap); free(col_deg); free(var_buf);
    free(head); free(bnext); free(bprev);
    free(child_head); free(child_tail); free(child_next);
    free(u_list); free(w_tag); free(col_hash); free(hash_head); free(hash_next);
    free(roots); free(dense_cols); free(cmp_tag); nv = (free(nv), NULL); free(w);
    free(row_alive); free(col_alive);
    return NICS_OK;

oom_fail:
    free(tr_ap); free(tr_ai);
    free(elem_start); free(elem_len); free(elem_cap); free(row_score); free(elem_buf);
    free(col_start); free(col_len); free(col_cap); free(col_deg); free(var_buf);
    free(head); free(bnext); free(bprev);
    free(child_head); free(child_tail); free(child_next);
    free(u_list); free(w_tag); free(col_hash); free(hash_head); free(hash_next);
    free(roots); free(dense_cols); free(cmp_tag); free(nv); free(w);
    free(row_alive); free(col_alive);
    return NICS_ERR_OOM;
}
