/*
 * nicslu_nd.c
 *
 * Multilevel Nested Dissection with Heavy-Edge Matching coarsening,
 * Greedy Graph Growing + 2-Heap Fiduccia-Mattheyses vertex-separator refinement,
 * and Quotient-Graph Constrained Approximate Minimum Degree (CCAMD).
 */

#include "hyperlu_internal.h"

/* ============================================================================
 * 1. Quotient-Graph Constrained AMD (CAMD)
 *    Eliminates vertices strictly in non-decreasing cset[v] order while
 *    tracking full Schur complement degrees into higher-cset boundary vertices!
 * ============================================================================ */



int nics_camd_order_w(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *cset,
    _uint_t num_csets,
    const _uint_t *init_vwgt,
    _uint_t orig_n,
    double dense_thresh,
    _uint_t *perm_out,
    const volatile int *abort_flag)
{
    _uint_t i, cur_c, k = 0, ncmpa = 0, step_iter = 0;
    size_t nnz, iw_cap, pfree;
    _uint_t dense_th;
    _int_t *pe = NULL, *nv = NULL, *elen = NULL, *head = NULL, *next = NULL, *last = NULL;
    _int_t *len = NULL, *degree = NULL, *w = NULL, *iw = NULL;
    _uint_t *hash_head = NULL, *hash_next = NULL, *hval = NULL;
    _uint_t *c_head = NULL, *c_next = NULL, *dense_list = NULL, n_dense = 0, n_dense_orig = 0;
    _uint_t *child_head = NULL, *child_tail = NULL, *child_next = NULL, *roots = NULL, n_roots = 0;
    unsigned char *in_bucket = NULL;
    _int_t wflg = 2, max_wflg = 0x70000000;
    int rc_ret = NICS_OK;

    if (n == 0) return NICS_OK;
    if (orig_n == 0) orig_n = n;
    for (i = 0; i < n; ++i) perm_out[i] = i;
    if (n <= 2) return NICS_OK;
    if (!cset || num_csets == 0) num_csets = 1;

    nnz = (size_t)sym_ap[n];
    if (dense_thresh <= 0.0) dense_thresh = 10.0;
    {
        _uint_t dt = (_uint_t)(dense_thresh * sqrt((double)orig_n));
        dense_th = (dt < 32U) ? 32U : dt;
        if (dense_th > orig_n) dense_th = orig_n;
    }

    iw_cap = nnz + (size_t)n * 4 + 128;
    pe         = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    nv         = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    elen       = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    len        = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    degree     = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    w          = (_int_t *)calloc((size_t)n, sizeof(_int_t));
    head       = (_int_t *)malloc(((size_t)orig_n + 1) * sizeof(_int_t));
    next       = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    last       = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    iw         = (_int_t *)malloc(iw_cap * sizeof(_int_t));
    hash_head  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hash_next  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    hval       = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    c_head     = (_uint_t *)malloc((size_t)num_csets * sizeof(_uint_t));
    c_next     = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    dense_list = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_head = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_tail = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    child_next = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    roots      = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    in_bucket  = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));

    if (!pe || !nv || !elen || !len || !degree || !w || !head || !next || !last || !iw ||
        !hash_head || !hash_next || !hval || !c_head || !c_next || !dense_list ||
        !child_head || !child_tail || !child_next || !roots || !in_bucket)
    {
        rc_ret = NICS_ERR_OOM;
        goto done_camd;
    }

    for (i = 0; i <= orig_n; ++i) head[i] = -1;
    for (i = 0; i < num_csets; ++i) c_head[i] = NICS_EMPTY;
    for (i = 0; i < n; ++i)
    {
        next[i] = last[i] = -1;
        hash_head[i] = NICS_EMPTY;
        hash_next[i] = NICS_EMPTY;
        child_head[i] = child_tail[i] = i;
        child_next[i] = NICS_EMPTY;
    }

    pfree = 0;
    for (i = 0; i < n; ++i)
    {
        _uint_t d = sym_ap[i + 1] - sym_ap[i];
        _uint_t vw_i = init_vwgt ? init_vwgt[i] : 1U;
        _uint_t d_w = 0;
        _uint_t cs = cset ? cset[i] : 0;
        if (init_vwgt)
        {
            for (_uint_t p = sym_ap[i]; p < sym_ap[i + 1]; ++p)
                d_w += init_vwgt[sym_ai[p]];
        }
        else
        {
            d_w = d;
        }
        nv[i] = (_int_t)vw_i;
        elen[i] = 0;
        w[i] = 1;
        if (d_w > dense_th && d_w > (orig_n / 8U))
        {
            pe[i] = -1;
            len[i] = 0;
            degree[i] = (_int_t)orig_n;
            nv[i] = 0; /* eliminated last */
            dense_list[n_dense++] = i;
            n_dense_orig += vw_i;
        }
        else
        {
            pe[i] = (_int_t)pfree;
            len[i] = (_int_t)d;
            degree[i] = (_int_t)d_w;
            if (d > 0)
            {
                for (_uint_t p = sym_ap[i]; p < sym_ap[i + 1]; ++p)
                    iw[pfree++] = (_int_t)sym_ai[p];
            }
            c_next[i] = c_head[cs];
            c_head[cs] = i;
        }
    }

    for (cur_c = 0; cur_c < num_csets && k + n_dense_orig < orig_n; ++cur_c)
    {
        _uint_t mindeg = orig_n;
        _uint_t u = c_head[cur_c];

        if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
        {
            rc_ret = NICS_ERR_CANCELLED;
            goto done_camd;
        }

        /* Insert all alive root supervariables of constraint set cur_c into degree buckets */
        while (u != NICS_EMPTY)
        {
            if (nv[u] > 0 && elen[u] >= 0)
            {
                _uint_t d = (_uint_t)degree[u];
                _uint_t max_d = (orig_n > k + 1U) ? (orig_n - k - 1U) : 0U;
                if (d > max_d) d = max_d;
                degree[u] = (_int_t)d;
                {
                    _int_t h = head[d];
                    next[u] = h;
                    last[u] = -1;
                    if (h >= 0) last[h] = (_int_t)u;
                    head[d] = (_int_t)u;
                    in_bucket[u] = 1;
                    if (d < mindeg) mindeg = d;
                }
            }
            u = c_next[u];
        }

        while (k + n_dense_orig < orig_n)
        {
            _int_t me, ln, eln, p, p1, p2, p3, pn, nvi, le_pos;
            _uint_t pme_deg;

            if (abort_flag && ((++step_iter & 255U) == 0U) &&
                __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
            {
                rc_ret = NICS_ERR_CANCELLED;
                goto done_camd;
            }

            while (mindeg <= orig_n && head[mindeg] < 0) mindeg++;
            if (mindeg > orig_n) break; /* current constraint set cur_c exhausted! */

            me = head[mindeg];
            {
                _int_t nx = next[me];
                head[mindeg] = nx;
                if (nx >= 0) last[nx] = -1;
                next[me] = last[me] = -1;
                in_bucket[me] = 0;
            }
            nvi = nv[me];
            if (nvi <= 0) continue;

            roots[n_roots++] = (_uint_t)me;
            k += (_uint_t)nvi;
            if (k + n_dense_orig >= orig_n) break;

            ln  = len[me];
            eln = elen[me];
            pme_deg = 0;

            /* Build new element me in iw[pfree ..] containing alive reachable variables */
            if (pfree + (size_t)n + 16 > iw_cap)
            {
                /* Compact dead/absorbed entries in iw */
                size_t new_pf = 0;
                for (_uint_t v = 0; v < n; ++v)
                {
                    if (pe[v] >= 0 && (nv[v] > 0 || elen[v] == -1))
                    {
                        _int_t old_p = pe[v], l_v = len[v];
                        if (l_v > 0 && new_pf != (size_t)old_p)
                            memmove(iw + new_pf, iw + old_p, (size_t)l_v * sizeof(_int_t));
                        pe[v] = (_int_t)new_pf;
                        new_pf += (size_t)l_v;
                    }
                }
                pfree = new_pf;
                ncmpa++;
                if (pfree + (size_t)n + 16 > iw_cap)
                {
                    size_t ncap = iw_cap * 2 + (size_t)n + 64;
                    _int_t *niw = (_int_t *)realloc(iw, ncap * sizeof(_int_t));
                    if (!niw) { rc_ret = NICS_ERR_OOM; goto done_camd; }
                    iw = niw; iw_cap = ncap;
                }
            }

            {
                size_t pme1 = pfree;
                size_t pme2 = pfree;
                _int_t e_end = pe[me] + eln;
                _int_t v_end = pe[me] + ln;

                wflg++;
                if (wflg >= max_wflg)
                {
                    for (_uint_t v = 0; v < n; ++v) if (w[v] != 0) w[v] = 1;
                    wflg = 2;
                }
                w[me] = wflg; /* exclude me */

                /* Scan elements of me, then direct variables of me */
                for (p = pe[me]; p < e_end; ++p)
                {
                    _int_t e = iw[p];
                    if (pe[e] < 0) continue;
                    _int_t e1 = pe[e], e2 = e1 + len[e];
                    for (_int_t q = e1; q < e2; ++q)
                    {
                        _int_t j = iw[q];
                        if (nv[j] <= 0 || w[j] >= wflg) continue;
                        w[j] = wflg;
                        iw[pme2++] = j;
                        pme_deg += (_uint_t)nv[j];
                    }
                    elen[e] = -2; /* mark element e absorbed into me */
                    pe[e] = -1;
                }
                for (p = e_end; p < v_end; ++p)
                {
                    _int_t j = iw[p];
                    if (nv[j] <= 0 || w[j] >= wflg) continue;
                    w[j] = wflg;
                    iw[pme2++] = j;
                    pme_deg += (_uint_t)nv[j];
                }

                elen[me] = -1; /* me is now an element */
                nv[me]   = -nvi;
                pe[me]   = (_int_t)pme1;
                len[me]  = (_int_t)(pme2 - pme1);
                pfree    = pme2;
                if (len[me] == 0) { pe[me] = -1; continue; }
            }

            /* Step B: compute w[e] for external degree bound & aggressive absorption */
            _int_t w_in_me = wflg;
            wflg += (_int_t)orig_n + 2;
            if (wflg >= max_wflg)
            {
                for (_uint_t v = 0; v < n; ++v) if (w[v] != 0) w[v] = 1;
                w_in_me = 1;
                wflg = (_int_t)orig_n + 4;
                for (p = pe[me]; p < pe[me] + len[me]; ++p) w[iw[p]] = w_in_me;
            }

            le_pos = pe[me] + len[me];
            for (p = pe[me]; p < le_pos; ++p)
            {
                _int_t i_v = iw[p];
                _int_t ip1 = pe[i_v], ip2 = ip1 + elen[i_v];
                for (_int_t q = ip1; q < ip2; ++q)
                {
                    _int_t e = iw[q];
                    if (pe[e] < 0) continue;
                    if (w[e] < wflg - (_int_t)orig_n)
                        w[e] = wflg - (_int_t)orig_n + degree[e]; /* degree[e] holds element weight */
                    w[e] -= nv[i_v];
                }
            }
            degree[me] = (_int_t)pme_deg; /* store element weight of me */

            /* Step C: Update variable i_v in me: remove from bucket, compact list, recompute deg & hash */
            for (p = pe[me]; p < le_pos; ++p)
            {
                _int_t i_v = iw[p];
                _int_t n_deg, h_acc = 0;
                if (in_bucket[i_v])
                {
                    _int_t od = degree[i_v], pv = last[i_v], nx = next[i_v];
                    if (pv >= 0) next[pv] = nx;
                    else if (head[od] == i_v) head[od] = nx;
                    if (nx >= 0) last[nx] = pv;
                    next[i_v] = last[i_v] = -1;
                    in_bucket[i_v] = 0;
                }

                p1 = pe[i_v];
                p2 = p1 + elen[i_v];
                p3 = p1 + len[i_v];
                pn = p1;
                n_deg = (_int_t)pme_deg - nv[i_v];

                /* Filter alive elements */
                for (_int_t q = p1; q < p2; ++q)
                {
                    _int_t e = iw[q];
                    if (pe[e] < 0) continue;
                    _int_t ext_e = w[e] - (wflg - (_int_t)orig_n);
                    if (ext_e <= 0)
                    {
                        /* Absorbed element */
                        elen[e] = -2;
                        pe[e] = -1;
                        continue;
                    }
                    iw[pn++] = e;
                    n_deg += ext_e;
                    h_acc = (h_acc * 131U) + e + 1;
                }
                _int_t new_eln = pn - p1;

                /* Filter direct variables (skip dead or already in me) */
                _int_t d_cnt = 0;
                for (_int_t q = p2; q < p3; ++q)
                {
                    _int_t j = iw[q];
                    if (nv[j] <= 0 || w[j] == w_in_me) continue;
                    iw[pn++] = j;
                    d_cnt++;
                    n_deg += nv[j];
                    h_acc = (h_acc * 131U) + j + 1;
                }
                /* Append me as element of i_v: shift direct vars right by 1 or relocate */
                if (pn + 1 > p3)
                {
                    /* Need more room for i_v: move to pfree */
                    _int_t tot = pn - p1;
                    if (pfree + (size_t)tot + 8 > iw_cap)
                    {
                        size_t ncap = iw_cap * 2 + (size_t)tot + 64;
                        _int_t *niw = (_int_t *)realloc(iw, ncap * sizeof(_int_t));
                        if (!niw) { rc_ret = NICS_ERR_OOM; goto done_camd; }
                        iw = niw; iw_cap = ncap;
                    }
                    if (d_cnt > 0) memmove(iw + pfree + new_eln + 1, iw + p1 + new_eln, (size_t)d_cnt * sizeof(_int_t));
                    if (new_eln > 0) memcpy(iw + pfree, iw + p1, (size_t)new_eln * sizeof(_int_t));
                    iw[pfree + new_eln] = me;
                    pe[i_v]   = (_int_t)pfree;
                    elen[i_v] = new_eln + 1;
                    len[i_v]  = tot + 1;
                    pfree += (size_t)(tot + 4);
                }
                else
                {
                    if (d_cnt > 0) memmove(iw + p1 + new_eln + 1, iw + p1 + new_eln, (size_t)d_cnt * sizeof(_int_t));
                    iw[p1 + new_eln] = me;
                    elen[i_v] = new_eln + 1;
                    len[i_v]  = (pn - p1) + 1;
                }
                h_acc = (h_acc * 131U) + me + 1;
                if (n_deg < 0) n_deg = 0;
                {
                    _int_t rem = (_int_t)orig_n - (_int_t)k - nv[i_v];
                    if (rem < 0) rem = 0;
                    if (n_deg > rem) n_deg = rem;
                }
                degree[i_v] = n_deg;
                {
                    _uint_t hb = ((_uint_t)h_acc * 2654435761U) % n;
                    hval[i_v] = hb;
                    hash_next[i_v] = hash_head[hb];
                    hash_head[hb] = (_uint_t)i_v;
                }
            }

            /* Step D: Supervariable detection (ONLY merge vertices with IDENTICAL cset[v]!) */
            wflg++;
            for (p = pe[me]; p < le_pos; ++p)
            {
                _int_t i1 = iw[p];
                _uint_t hb, prev_h, c2;
                if (nv[i1] <= 0) continue;
                hb = hval[i1];
                for (_int_t q = pe[i1]; q < pe[i1] + len[i1]; ++q) w[iw[q]] = wflg;

                prev_h = NICS_EMPTY;
                c2 = hash_head[hb];
                while (c2 != NICS_EMPTY)
                {
                    _uint_t nx = hash_next[c2];
                    if ((_int_t)c2 != i1 && nv[c2] > 0 &&
                        len[c2] == len[i1] && elen[c2] == elen[i1] &&
                        (!cset || cset[c2] == cset[i1]))
                    {
                        int ok = 1;
                        for (_int_t q = pe[c2]; q < pe[c2] + len[c2]; ++q)
                        {
                            if (w[iw[q]] != wflg) { ok = 0; break; }
                        }
                        if (ok)
                        {
                            nv[i1] += nv[c2];
                            if (degree[i1] > nv[c2]) degree[i1] -= nv[c2];
                            else degree[i1] = 0;
                            nv[c2] = 0;
                            pe[c2] = -1;
                            child_next[child_tail[i1]] = child_head[c2];
                            child_tail[i1] = child_tail[c2];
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

            /* Clear hash buckets and push surviving variables of cur_c into degree buckets */
            for (p = pe[me]; p < le_pos; ++p)
            {
                _int_t i_v = iw[p];
                hash_head[hval[i_v]] = NICS_EMPTY;
                hash_next[i_v] = NICS_EMPTY;
                if (nv[i_v] > 0 && (!cset || cset[i_v] == cur_c))
                {
                    _uint_t d = (_uint_t)degree[i_v];
                    if (d > orig_n) d = orig_n;
                    _int_t h = head[d];
                    next[i_v] = h;
                    last[i_v] = -1;
                    if (h >= 0) last[h] = i_v;
                    head[d] = i_v;
                    in_bucket[i_v] = 1;
                    if (d < mindeg) mindeg = d;
                }
            }
        }
    }

    /* Emit expanded permutation (over compressed vertex IDs 0..n-1) */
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
            perm_out[pos++] = dense_list[i];
        if (pos < n)
        {
            memset(in_bucket, 0, (size_t)n);
            for (i = 0; i < pos; ++i) in_bucket[perm_out[i]] = 1;
            for (i = 0; i < n; ++i) if (!in_bucket[i] && pos < n) perm_out[pos++] = i;
        }
    }

done_camd:
    free(pe); free(nv); free(elen); free(len); free(degree); free(w);
    free(head); free(next); free(last); free(iw);
    free(hash_head); free(hash_next); free(hval);
    free(c_head); free(c_next); free(dense_list);
    free(child_head); free(child_tail); free(child_next); free(roots); free(in_bucket);
    (void)ncmpa;
    return rc_ret;
}

int nics_camd_order(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *cset,
    _uint_t num_csets,
    double dense_thresh,
    _uint_t *perm_out)
{
    return nics_camd_order_w(n, sym_ap, sym_ai, cset, num_csets, NULL, n, dense_thresh, perm_out, NULL);
}

/* ============================================================================
 * 2. Multilevel Nested Dissection + 2-Heap FM Vertex Separator Refinement
 * ============================================================================ */

typedef struct {
    _uint_t  n;
    _uint_t  total_vw;
    _uint_t *xadj;
    _uint_t *adjncy;
    _uint_t *vwgt;
    _uint_t *ewgt;
    _uint_t *cmap;
} NDGraph;

static void nd_free_graph(NDGraph *g)
{
    if (!g) return;
    free(g->xadj); free(g->adjncy); free(g->vwgt); free(g->ewgt); free(g->cmap);
    memset(g, 0, sizeof(*g));
}

/* Max-heap keyed by signed double/int gain for FM vertex separator */
typedef struct {
    _uint_t *nodes;
    _int_t  *pos;
    _int_t  *keys;
    _uint_t  sz;
} NDMaxHeap;

static inline void nd_heap_up(NDMaxHeap *h, _uint_t idx)
{
    _uint_t u = h->nodes[idx];
    _int_t ku = h->keys[u];
    while (idx > 0)
    {
        _uint_t par = (idx - 1) >> 1;
        _uint_t pu = h->nodes[par];
        if (h->keys[pu] >= ku) break;
        h->nodes[idx] = pu;
        h->pos[pu] = (_int_t)idx;
        idx = par;
    }
    h->nodes[idx] = u;
    h->pos[u] = (_int_t)idx;
}

static inline void nd_heap_down(NDMaxHeap *h, _uint_t idx)
{
    _uint_t u = h->nodes[idx];
    _int_t ku = h->keys[u];
    for (;;)
    {
        _uint_t left = (idx << 1) + 1;
        _uint_t right, best;
        if (left >= h->sz) break;
        best = left;
        right = left + 1;
        if (right < h->sz && h->keys[h->nodes[right]] > h->keys[h->nodes[left]])
            best = right;
        if (h->keys[h->nodes[best]] <= ku) break;
        h->nodes[idx] = h->nodes[best];
        h->pos[h->nodes[idx]] = (_int_t)idx;
        idx = best;
    }
    h->nodes[idx] = u;
    h->pos[u] = (_int_t)idx;
}

static inline void nd_heap_push_or_upd(NDMaxHeap *h, _uint_t u, _int_t key)
{
    _int_t old = h->keys[u];
    h->keys[u] = key;
    if (h->pos[u] < 0)
    {
        _uint_t idx = h->sz++;
        h->nodes[idx] = u;
        h->pos[u] = (_int_t)idx;
        nd_heap_up(h, idx);
    }
    else if (key > old)
    {
        nd_heap_up(h, (_uint_t)h->pos[u]);
    }
    else if (key < old)
    {
        nd_heap_down(h, (_uint_t)h->pos[u]);
    }
}

static inline void nd_heap_remove(NDMaxHeap *h, _uint_t u)
{
    _int_t ip = h->pos[u];
    if (ip < 0) return;
    _uint_t idx = (_uint_t)ip;
    h->pos[u] = -1;
    h->sz--;
    if (idx < h->sz)
    {
        _uint_t last = h->nodes[h->sz];
        h->nodes[idx] = last;
        h->pos[last] = (_int_t)idx;
        nd_heap_up(h, idx);
        nd_heap_down(h, (_uint_t)h->pos[last]);
    }
}

static inline _uint_t nd_heap_pop(NDMaxHeap *h)
{
    _uint_t top = h->nodes[0];
    nd_heap_remove(h, top);
    return top;
}

/* Heavy-Edge Matching Coarsening (low-degree-first visitation per Karypis/METIS) */
static int nd_coarsen(const NDGraph *fg, NDGraph *cg, _uint_t *order_buf, _uint_t *mark_buf)
{
    _uint_t n = fg->n, cn = 0, i;
    _uint_t *match = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _uint_t *cmap  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _uint_t *c_v0  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _uint_t *c_v1  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _uint_t *deg_cnt, *deg_pos;
    _uint_t max_d = 0;

    if (!match || !cmap || !c_v0 || !c_v1)
    {
        free(match); free(cmap); free(c_v0); free(c_v1);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        _uint_t d = fg->xadj[i + 1] - fg->xadj[i];
        if (d > max_d) max_d = d;
        match[i] = NICS_EMPTY;
    }

    /* Bucket sort vertices by increasing degree so small-deg nodes match before hubs */
    deg_cnt = (_uint_t *)calloc((size_t)max_d + 2, sizeof(_uint_t));
    deg_pos = (_uint_t *)malloc(((size_t)max_d + 2) * sizeof(_uint_t));
    if (!deg_cnt || !deg_pos)
    {
        free(match); free(cmap); free(c_v0); free(c_v1); free(deg_cnt); free(deg_pos);
        return NICS_ERR_OOM;
    }
    for (i = 0; i < n; ++i) deg_cnt[fg->xadj[i + 1] - fg->xadj[i]]++;
    deg_pos[0] = 0;
    for (i = 0; i <= max_d; ++i) deg_pos[i + 1] = deg_pos[i] + deg_cnt[i];
    for (i = 0; i < n; ++i)
    {
        _uint_t d = fg->xadj[i + 1] - fg->xadj[i];
        order_buf[deg_pos[d]++] = i;
    }
    free(deg_cnt); free(deg_pos);

    _uint_t max_vw = (fg->total_vw / 10U) + 4U;
    for (i = 0; i < n; ++i)
    {
        _uint_t u = order_buf[i];
        _uint_t best_v = NICS_EMPTY, best_ew = 0, best_vw = NICS_EMPTY;
        if (match[u] != NICS_EMPTY) continue;
        if (fg->vwgt[u] <= max_vw)
        {
            for (_uint_t p = fg->xadj[u]; p < fg->xadj[u + 1]; ++p)
            {
                _uint_t v = fg->adjncy[p];
                if (match[v] == NICS_EMPTY && v != u)
                {
                    _uint_t ew = fg->ewgt[p];
                    _uint_t vw = fg->vwgt[v];
                    if (ew > best_ew || (ew == best_ew && vw < best_vw))
                    {
                        best_ew = ew; best_v = v; best_vw = vw;
                    }
                }
            }
        }
        if (best_v != NICS_EMPTY)
        {
            match[u] = best_v; match[best_v] = u;
            cmap[u] = cmap[best_v] = cn;
            c_v0[cn] = u; c_v1[cn] = best_v;
            cn++;
        }
        else
        {
            match[u] = u;
            cmap[u] = cn;
            c_v0[cn] = u; c_v1[cn] = NICS_EMPTY;
            cn++;
        }
    }

    /* Contract edges into coarse graph cg */
    memset(cg, 0, sizeof(*cg));
    cg->n = cn;
    cg->total_vw = fg->total_vw;
    cg->cmap = cmap;
    cg->vwgt = (_uint_t *)malloc((size_t)cn * sizeof(_uint_t));
    cg->xadj = (_uint_t *)malloc(((size_t)cn + 1) * sizeof(_uint_t));
    if (!cg->vwgt || !cg->xadj)
    {
        free(match); free(c_v0); free(c_v1);
        nd_free_graph(cg);
        return NICS_ERR_OOM;
    }

    size_t max_ce = fg->xadj[n];
    _uint_t *cadj = (_uint_t *)malloc((max_ce ? max_ce : 1) * sizeof(_uint_t));
    _uint_t *cew  = (_uint_t *)malloc((max_ce ? max_ce : 1) * sizeof(_uint_t));
    if (!cadj || !cew)
    {
        free(match); free(c_v0); free(c_v1); free(cadj); free(cew);
        nd_free_graph(cg);
        return NICS_ERR_OOM;
    }

    memset(mark_buf, 0xFF, (size_t)cn * sizeof(_uint_t));
    size_t cpos = 0;
    cg->xadj[0] = 0;
    for (_uint_t cu = 0; cu < cn; ++cu)
    {
        _uint_t u0 = c_v0[cu], u1 = c_v1[cu];
        size_t start = cpos;
        cg->vwgt[cu] = fg->vwgt[u0] + (u1 != NICS_EMPTY ? fg->vwgt[u1] : 0);

        for (int pass = 0; pass < 2; ++pass)
        {
            _uint_t u = (pass == 0) ? u0 : u1;
            if (u == NICS_EMPTY) break;
            for (_uint_t p = fg->xadj[u]; p < fg->xadj[u + 1]; ++p)
            {
                _uint_t cv = cmap[fg->adjncy[p]];
                _uint_t ew = fg->ewgt[p];
                if (cv == cu) continue;
                if (mark_buf[cv] < start || mark_buf[cv] == NICS_EMPTY)
                {
                    mark_buf[cv] = (_uint_t)cpos;
                    cadj[cpos] = cv;
                    cew[cpos]  = ew;
                    cpos++;
                }
                else
                {
                    cew[mark_buf[cv]] += ew;
                }
            }
        }
        cg->xadj[cu + 1] = (_uint_t)cpos;
    }

    cg->adjncy = cadj;
    cg->ewgt   = cew;
    free(match); free(c_v0); free(c_v1);
    return NICS_OK;
}

/* Two-Heap FM Vertex Separator Refinement on NDGraph with initial part[0..n-1] in {0=A, 1=B, 2=S} */
static void nd_fm_refine_separator(const NDGraph *g, unsigned char *part, const volatile int *abort_flag)
{
    _uint_t n = g->n, i;
    _uint_t vw_part[3] = {0, 0, 0};
    _uint_t *b_degA = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    _uint_t *b_degB = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    _int_t  *keysA  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    _int_t  *keysB  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    _uint_t *nodA   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _uint_t *nodB   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _int_t  *posA   = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    _int_t  *posB   = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    unsigned char *locked = (unsigned char *)calloc((size_t)n, sizeof(unsigned char));
    _uint_t hist_cap = n * 2U + 64U;
    _uint_t *hist_v = (_uint_t *)malloc((size_t)hist_cap * sizeof(_uint_t));
    unsigned char *hist_old = (unsigned char *)malloc((size_t)hist_cap * sizeof(unsigned char));
    NDMaxHeap hA, hB;

    if (!b_degA || !b_degB || !keysA || !keysB || !nodA || !nodB ||
        !posA || !posB || !locked || !hist_v || !hist_old)
    {
        free(b_degA); free(b_degB); free(keysA); free(keysB);
        free(nodA); free(nodB); free(posA); free(posB);
        free(locked); free(hist_v); free(hist_old);
        return;
    }

    hA.nodes = nodA; hA.pos = posA; hA.keys = keysA; hA.sz = 0;
    hB.nodes = nodB; hB.pos = posB; hB.keys = keysB; hB.sz = 0;

    /* Ensure separator property: no edge directly between A (0) and B (1) */
    for (i = 0; i < n; ++i)
    {
        if (part[i] == 0)
        {
            for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
            {
                if (part[g->adjncy[p]] == 1) { part[i] = 2; break; }
            }
        }
    }

    for (i = 0; i < n; ++i) vw_part[part[i]] += g->vwgt[i];

    int max_pass = (n > 16384U) ? 3 : 4;
    for (int pass = 0; pass < max_pass; ++pass)
    {
        if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)) break;
        _uint_t n_hist = 0, best_hist = 0, bad_moves = 0;
        _uint_t best_s = vw_part[2];
        _uint_t max_side = (_uint_t)(0.60 * (double)g->total_vw) + 4U;
        _uint_t bad_limit = (_uint_t)(sqrt((double)n) * 3.0) + 24U;
        int improved = 0;

        memset(locked, 0, (size_t)n);
        hA.sz = 0; hB.sz = 0;
        for (i = 0; i < n; ++i)
        {
            posA[i] = posB[i] = -1;
            keysA[i] = keysB[i] = 0;
            b_degA[i] = b_degB[i] = 0;
        }

        for (i = 0; i < n; ++i)
        {
            if (part[i] == 2)
            {
                _uint_t da = 0, db = 0;
                for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
                {
                    _uint_t v = g->adjncy[p];
                    if (part[v] == 1) da += g->vwgt[v];      /* B neighbors pushed if i->A */
                    else if (part[v] == 0) db += g->vwgt[v]; /* A neighbors pushed if i->B */
                }
                b_degA[i] = da;
                b_degB[i] = db;
                nd_heap_push_or_upd(&hA, i, (_int_t)g->vwgt[i] - (_int_t)da);
                nd_heap_push_or_upd(&hB, i, (_int_t)g->vwgt[i] - (_int_t)db);
            }
        }

        long best_bal = labs((long)vw_part[0] - (long)vw_part[1]);
        _uint_t fm_iter = 0;
        while ((hA.sz > 0 || hB.sz > 0) && bad_moves < bad_limit && n_hist < 2 * n)
        {
            if (abort_flag && ((++fm_iter & 255U) == 0U) && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)) break;
            int choose = -1; /* 0 = move S->A, 1 = move S->B */
            int canA = (hA.sz > 0 && vw_part[0] + g->vwgt[hA.nodes[0]] <= max_side);
            int canB = (hB.sz > 0 && vw_part[1] + g->vwgt[hB.nodes[0]] <= max_side);
            if (!canA && !canB) break;
            if (canA && canB)
            {
                _int_t gA = keysA[hA.nodes[0]];
                _int_t gB = keysB[hB.nodes[0]];
                if (gA > gB) choose = 0;
                else if (gB > gA) choose = 1;
                else choose = (vw_part[0] <= vw_part[1]) ? 0 : 1;
            }
            else
            {
                choose = canA ? 0 : 1;
            }

            _uint_t u = (choose == 0) ? nd_heap_pop(&hA) : nd_heap_pop(&hB);
            if (choose == 0) nd_heap_remove(&hB, u);
            else nd_heap_remove(&hA, u);
            if (locked[u] || part[u] != 2) continue;

            unsigned char to = (unsigned char)choose;
            unsigned char opp = (unsigned char)(1 - choose);
            _uint_t need_cap = n_hist + 1U + (g->xadj[u + 1] - g->xadj[u]);
            if (need_cap > hist_cap)
            {
                _uint_t ncap = hist_cap * 2U;
                if (ncap < need_cap) ncap = need_cap + 64U;
                _uint_t *nv = (_uint_t *)realloc(hist_v, (size_t)ncap * sizeof(_uint_t));
                unsigned char *no = (unsigned char *)realloc(hist_old, (size_t)ncap * sizeof(unsigned char));
                if (!nv || !no)
                {
                    if (nv) hist_v = nv;
                    if (no) hist_old = no;
                    break;
                }
                hist_v = nv; hist_old = no; hist_cap = ncap;
            }
            locked[u] = 1;
            hist_v[n_hist] = u;
            hist_old[n_hist] = 2;
            n_hist++;

            part[u] = to;
            vw_part[2] -= g->vwgt[u];
            vw_part[to] += g->vwgt[u];

            for (_uint_t p = g->xadj[u]; p < g->xadj[u + 1]; ++p)
            {
                _uint_t v = g->adjncy[p];
                if (part[v] == opp)
                {
                    hist_v[n_hist] = v;
                    hist_old[n_hist] = opp;
                    n_hist++;
                    part[v] = 2;
                    vw_part[opp] -= g->vwgt[v];
                    vw_part[2] += g->vwgt[v];

                    _uint_t da = 0, db = 0;
                    for (_uint_t p2 = g->xadj[v]; p2 < g->xadj[v + 1]; ++p2)
                    {
                        _uint_t wv = g->adjncy[p2];
                        if (part[wv] == 1) da += g->vwgt[wv];
                        else if (part[wv] == 0) db += g->vwgt[wv];
                        else if (part[wv] == 2 && !locked[wv])
                        {
                            if (opp == 1)
                            {
                                if (b_degA[wv] >= g->vwgt[v]) b_degA[wv] -= g->vwgt[v];
                                nd_heap_push_or_upd(&hA, wv, (_int_t)g->vwgt[wv] - (_int_t)b_degA[wv]);
                            }
                            else
                            {
                                if (b_degB[wv] >= g->vwgt[v]) b_degB[wv] -= g->vwgt[v];
                                nd_heap_push_or_upd(&hB, wv, (_int_t)g->vwgt[wv] - (_int_t)b_degB[wv]);
                            }
                        }
                    }
                    b_degA[v] = da;
                    b_degB[v] = db;
                    if (!locked[v])
                    {
                        nd_heap_push_or_upd(&hA, v, (_int_t)g->vwgt[v] - (_int_t)da);
                        nd_heap_push_or_upd(&hB, v, (_int_t)g->vwgt[v] - (_int_t)db);
                    }
                }
                else if (part[v] == 2 && !locked[v])
                {
                    if (to == 1)
                    {
                        b_degA[v] += g->vwgt[u];
                        nd_heap_push_or_upd(&hA, v, (_int_t)g->vwgt[v] - (_int_t)b_degA[v]);
                    }
                    else
                    {
                        b_degB[v] += g->vwgt[u];
                        nd_heap_push_or_upd(&hB, v, (_int_t)g->vwgt[v] - (_int_t)b_degB[v]);
                    }
                }
            }

            long cur_bal = labs((long)vw_part[0] - (long)vw_part[1]);
            if (vw_part[2] < best_s || (vw_part[2] == best_s && cur_bal < best_bal))
            {
                if (vw_part[2] < best_s) improved = 1;
                best_s = vw_part[2];
                best_bal = cur_bal;
                best_hist = n_hist;
                bad_moves = 0;
            }
            else
            {
                bad_moves++;
            }
        }

        /* Rollback moves after best_hist */
        for (_uint_t t = n_hist; t > best_hist; --t)
        {
            _uint_t v = hist_v[t - 1];
            unsigned char oldp = hist_old[t - 1];
            vw_part[part[v]] -= g->vwgt[v];
            part[v] = oldp;
            vw_part[oldp] += g->vwgt[v];
        }
        if (!improved || (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))) break;
    }

    /* 1-sided zero-cost separator squeeze: absorb redundant S vertices that touch only A or only B */
    {
        int squeezed = 1;
        while (squeezed)
        {
            squeezed = 0;
            for (i = 0; i < n; ++i)
            {
                if (part[i] != 2) continue;
                int hasA = 0, hasB = 0;
                for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
                {
                    unsigned char pv = part[g->adjncy[p]];
                    if (pv == 0) hasA = 1;
                    else if (pv == 1) hasB = 1;
                    if (hasA && hasB) break;
                }
                if (!hasA && !hasB)
                {
                    unsigned char to = (vw_part[0] <= vw_part[1]) ? 0 : 1;
                    part[i] = to; vw_part[2] -= g->vwgt[i]; vw_part[to] += g->vwgt[i];
                    squeezed = 1;
                }
                else if (hasA && !hasB)
                {
                    part[i] = 0; vw_part[2] -= g->vwgt[i]; vw_part[0] += g->vwgt[i];
                    squeezed = 1;
                }
                else if (hasB && !hasA)
                {
                    part[i] = 1; vw_part[2] -= g->vwgt[i]; vw_part[1] += g->vwgt[i];
                    squeezed = 1;
                }
            }
        }
    }

    free(b_degA); free(b_degB); free(keysA); free(keysB);
    free(nodA); free(nodB); free(posA); free(posB);
    free(locked); free(hist_v); free(hist_old);
}

/* Greedy Graph Growing Partitioning (GGGP) + Edge-FM + Vertex Cover on coarsest graph */
static void nd_init_bisect(const NDGraph *g, unsigned char *best_part, int n_seeds, const volatile int *abort_flag)
{
    _uint_t n = g->n, i, seed;
    _uint_t *q = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    unsigned char *vis = (unsigned char *)malloc((size_t)n);
    unsigned char *cur = (unsigned char *)malloc((size_t)n);
    _int_t  *keys = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    _uint_t *nod  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    _int_t  *pos  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    _int_t  *ed_g = (_int_t *)malloc((size_t)n * sizeof(_int_t));
    NDMaxHeap pq;
    _uint_t best_sep = NICS_EMPTY;

    if (!q || !vis || !cur || !keys || !nod || !pos || !ed_g)
    {
        free(q); free(vis); free(cur); free(keys); free(nod); free(pos); free(ed_g);
        return;
    }
    pq.nodes = nod; pq.pos = pos; pq.keys = keys; pq.sz = 0;

    /* Try diverse starting seeds from pseudo-peripheral BFS sweeps (6 at top levels, fewer on small leaves) */
    _uint_t seeds[6] = {0, n / 5, (2 * n) / 5, (3 * n) / 5, (4 * n) / 5, n - 1};
    if (n_seeds < 1) n_seeds = 1;
    if (n_seeds > 6) n_seeds = 6;
    for (int r = 0; r < n_seeds; ++r)
    {
        if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)) break;
        _uint_t s0 = seeds[r] % n, last_v = s0;
        for (int bfs = 0; bfs < 2; ++bfs)
        {
            _uint_t qh = 0, qt = 0;
            memset(vis, 0, (size_t)n);
            vis[last_v] = 1; q[qt++] = last_v;
            while (qh < qt)
            {
                _uint_t u = q[qh++];
                last_v = u;
                for (_uint_t p = g->xadj[u]; p < g->xadj[u + 1]; ++p)
                {
                    _uint_t v = g->adjncy[p];
                    if (!vis[v]) { vis[v] = 1; q[qt++] = v; }
                }
            }
        }
        seed = last_v;

        /* GGGP: grow side A to 50% total_vw greedily maximizing edge-cut reduction */
        {
            _uint_t vwA = 0, target = g->total_vw / 2;
            pq.sz = 0;
            for (i = 0; i < n; ++i)
            {
                cur[i] = 1;
                pos[i] = -1;
                keys[i] = 0;
                _int_t ext = 0;
                for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p) ext += (_int_t)g->ewgt[p];
                ed_g[i] = -ext; /* initially all neighbors in B: gain(B->A) = -ext_deg */
            }
            nd_heap_push_or_upd(&pq, seed, ed_g[seed]);
            while (vwA < target)
            {
                if (pq.sz == 0)
                {
                    for (i = 0; i < n; ++i) if (cur[i] == 1) { nd_heap_push_or_upd(&pq, i, ed_g[i]); break; }
                    if (pq.sz == 0) break;
                }
                _uint_t u = nd_heap_pop(&pq);
                if (cur[u] != 1) continue;
                cur[u] = 0;
                vwA += g->vwgt[u];
                for (_uint_t p = g->xadj[u]; p < g->xadj[u + 1]; ++p)
                {
                    _uint_t v = g->adjncy[p];
                    if (cur[v] == 1)
                    {
                        ed_g[v] += 2 * (_int_t)g->ewgt[p];
                        nd_heap_push_or_upd(&pq, v, ed_g[v]);
                    }
                }
            }

            /* 2-way Edge-FM pass to polish edge bisection before vertex cover */
            for (int epass = 0; epass < 2; ++epass)
            {
                memset(vis, 0, (size_t)n);
                pq.sz = 0;
                for (i = 0; i < n; ++i)
                {
                    _int_t g_swap = 0;
                    for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
                    {
                        _uint_t v = g->adjncy[p];
                        g_swap += (cur[v] != cur[i]) ? (_int_t)g->ewgt[p] : -(_int_t)g->ewgt[p];
                    }
                    ed_g[i] = g_swap; pos[i] = -1;
                    nd_heap_push_or_upd(&pq, i, g_swap);
                }
                _uint_t moves = 0, max_A = (_uint_t)(0.54 * (double)g->total_vw) + 2U;
                _uint_t min_A = (_uint_t)(0.46 * (double)g->total_vw);
                while (pq.sz > 0 && moves < n)
                {
                    _uint_t u = nd_heap_pop(&pq);
                    if (vis[u] || ed_g[u] <= 0) break;
                    if (cur[u] == 0 && vwA < min_A + g->vwgt[u]) continue;
                    if (cur[u] == 1 && vwA + g->vwgt[u] > max_A) continue;
                    vis[u] = 1; moves++;
                    unsigned char old_s = cur[u], new_s = (unsigned char)(1 - old_s);
                    cur[u] = new_s;
                    if (new_s == 0) vwA += g->vwgt[u]; else vwA -= g->vwgt[u];
                    for (_uint_t p = g->xadj[u]; p < g->xadj[u + 1]; ++p)
                    {
                        _uint_t v = g->adjncy[p];
                        if (!vis[v])
                        {
                            _int_t delta = (cur[v] == old_s) ? 2 * (_int_t)g->ewgt[p] : -2 * (_int_t)g->ewgt[p];
                            ed_g[v] += delta;
                            nd_heap_push_or_upd(&pq, v, ed_g[v]);
                        }
                    }
                }
            }

            /* Try both A-cover and B-cover + 2-heap Vertex FM, keep smallest separator */
            for (int cov_side = 0; cov_side < 2; ++cov_side)
            {
                unsigned char *tmp = vis;
                memcpy(tmp, cur, (size_t)n);
                for (i = 0; i < n; ++i)
                {
                    if (tmp[i] == (unsigned char)cov_side)
                    {
                        for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
                        {
                            if (tmp[g->adjncy[p]] == (unsigned char)(1 - cov_side))
                            { tmp[i] = 2; break; }
                        }
                    }
                }
                nd_fm_refine_separator(g, tmp, abort_flag);
                _uint_t sep_w = 0, a_w = 0, b_w = 0;
                for (i = 0; i < n; ++i)
                {
                    if (tmp[i] == 2) sep_w += g->vwgt[i];
                    else if (tmp[i] == 0) a_w += g->vwgt[i];
                    else b_w += g->vwgt[i];
                }
                if (a_w > 0 && b_w > 0 && sep_w < best_sep)
                {
                    best_sep = sep_w;
                    memcpy(best_part, tmp, (size_t)n);
                }
            }
        }
    }
    if (best_sep == NICS_EMPTY) memcpy(best_part, cur, (size_t)n);

    free(q); free(vis); free(cur); free(keys); free(nod); free(pos); free(ed_g);
}

static int nd_multilevel_bisect(const NDGraph *g, unsigned char *part_out, const volatile int *abort_flag)
{
    NDGraph levels[16];
    int nlev = 1, l;
    _uint_t *order_buf = (_uint_t *)malloc((size_t)g->n * sizeof(_uint_t));
    _uint_t *mark_buf  = (_uint_t *)malloc((size_t)g->n * sizeof(_uint_t));
    unsigned char *cpart = NULL;

    if (!order_buf || !mark_buf) { free(order_buf); free(mark_buf); return NICS_ERR_OOM; }
    levels[0] = *g;
    levels[0].cmap = NULL;

    while (nlev < 16 && levels[nlev - 1].n > 140)
    {
        if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
        {
            free(order_buf); free(mark_buf);
            for (l = 1; l < nlev; ++l) nd_free_graph(&levels[l]);
            return NICS_ERR_CANCELLED;
        }
        if (nd_coarsen(&levels[nlev - 1], &levels[nlev], order_buf, mark_buf) != NICS_OK)
            break;
        if (levels[nlev].n >= (_uint_t)(0.88 * (double)levels[nlev - 1].n))
        {
            nd_free_graph(&levels[nlev]);
            break;
        }
        nlev++;
    }
    free(order_buf); free(mark_buf);

    cpart = (unsigned char *)malloc((size_t)levels[nlev - 1].n);
    if (!cpart)
    {
        for (l = 1; l < nlev; ++l) nd_free_graph(&levels[l]);
        return NICS_ERR_OOM;
    }

    if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
    {
        free(cpart);
        for (l = 1; l < nlev; ++l) nd_free_graph(&levels[l]);
        return NICS_ERR_CANCELLED;
    }
    {
        int n_seeds = (g->total_vw >= 12000U) ? 6 : ((g->total_vw >= 4000U) ? 3 : 2);
        nd_init_bisect(&levels[nlev - 1], cpart, n_seeds, abort_flag);
    }

    for (l = nlev - 1; l >= 1; --l)
    {
        if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
        {
            free(cpart);
            for (int k = 1; k <= l; ++k) nd_free_graph(&levels[k]);
            return NICS_ERR_CANCELLED;
        }
        _uint_t fn = levels[l - 1].n;
        unsigned char *fpart = (unsigned char *)malloc((size_t)fn);
        const _uint_t *cmap = levels[l].cmap;
        if (!fpart) { free(cpart); for (int k = 1; k < nlev; ++k) nd_free_graph(&levels[k]); return NICS_ERR_OOM; }
        for (_uint_t i = 0; i < fn; ++i) fpart[i] = cpart[cmap[i]];
        free(cpart);
        nd_fm_refine_separator(&levels[l - 1], fpart, abort_flag);
        nd_free_graph(&levels[l]);
        cpart = fpart;
    }

    memcpy(part_out, cpart, (size_t)g->n);
    free(cpart);
    return NICS_OK;
}

static void nd_build_csets_rec(
    const NDGraph *g, const _uint_t *orig_ids,
    _uint_t *cset, _uint_t *cset_counter, int depth, int max_par_depth,
    const volatile int *abort_flag);

typedef struct NDRecTask
{
    const NDGraph      *g;
    const _uint_t      *orig_ids;
    _uint_t            *cset;
    _uint_t             cset_counter;
    int                 depth;
    int                 max_par_depth;
    const volatile int *abort_flag;
} NDRecTask;

static void *nd_rec_worker(void *arg)
{
    NDRecTask *t = (NDRecTask *)arg;
    nd_build_csets_rec(t->g, t->orig_ids, t->cset, &t->cset_counter,
                       t->depth, t->max_par_depth, t->abort_flag);
    return NULL;
}

static void nd_build_csets_rec(
    const NDGraph *g, const _uint_t *orig_ids,
    _uint_t *cset, _uint_t *cset_counter, int depth, int max_par_depth,
    const volatile int *abort_flag)
{
    _uint_t n = g->n, i;
    if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
        return;
    if (n <= 48U || g->total_vw <= 240U || depth >= 14)
    {
        _uint_t cid = (*cset_counter)++;
        for (i = 0; i < n; ++i) cset[orig_ids[i]] = cid;
        return;
    }

    unsigned char *part = (unsigned char *)malloc((size_t)n);
    int brc = part ? nd_multilevel_bisect(g, part, abort_flag) : NICS_ERR_OOM;
    if (brc != NICS_OK)
    {
        free(part);
        if (brc == NICS_ERR_CANCELLED) return;
        _uint_t cid = (*cset_counter)++;
        for (i = 0; i < n; ++i) cset[orig_ids[i]] = cid;
        return;
    }

    _uint_t cnt[3] = {0, 0, 0};
    _uint_t vw[3] = {0, 0, 0};
    for (i = 0; i < n; ++i) { cnt[part[i]]++; vw[part[i]] += g->vwgt[i]; }
    if (vw[0] < 64U || vw[1] < 64U || cnt[0] < 12U || cnt[1] < 12U)
    {
        free(part);
        _uint_t cid = (*cset_counter)++;
        for (i = 0; i < n; ++i) cset[orig_ids[i]] = cid;
        return;
    }

    /* Extract both induced subgraphs A (part=0) and B (part=1), assign S (part=2) after children */
    _uint_t *loc_id = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!loc_id) { free(part); _uint_t cid = (*cset_counter)++; for (i = 0; i < n; ++i) cset[orig_ids[i]] = cid; return; }

    NDGraph sg[2];
    _uint_t *sub_orig[2] = { NULL, NULL };
    int sg_ok[2] = { 0, 0 };
    memset(sg, 0, sizeof(sg));

    for (int side = 0; side < 2; ++side)
    {
        _uint_t sn = cnt[side], k_idx = 0;
        size_t e_cnt = 0;
        sub_orig[side] = (_uint_t *)malloc((size_t)sn * sizeof(_uint_t));
        for (i = 0; i < n; ++i)
        {
            if (part[i] == (unsigned char)side)
            {
                loc_id[i] = k_idx;
                if (sub_orig[side]) sub_orig[side][k_idx] = orig_ids[i];
                k_idx++;
                e_cnt += (size_t)(g->xadj[i + 1] - g->xadj[i]);
            }
        }
        sg[side].n = sn;
        sg[side].total_vw = vw[side];
        sg[side].xadj   = (_uint_t *)malloc(((size_t)sn + 1) * sizeof(_uint_t));
        sg[side].vwgt   = (_uint_t *)malloc((size_t)sn * sizeof(_uint_t));
        sg[side].adjncy = (_uint_t *)malloc((e_cnt ? e_cnt : 1) * sizeof(_uint_t));
        sg[side].ewgt   = (_uint_t *)malloc((e_cnt ? e_cnt : 1) * sizeof(_uint_t));
        if (sub_orig[side] && sg[side].xadj && sg[side].vwgt && sg[side].adjncy && sg[side].ewgt)
        {
            size_t epos = 0;
            sg[side].xadj[0] = 0;
            k_idx = 0;
            for (i = 0; i < n; ++i)
            {
                if (part[i] == (unsigned char)side)
                {
                    sg[side].vwgt[k_idx++] = g->vwgt[i];
                    for (_uint_t p = g->xadj[i]; p < g->xadj[i + 1]; ++p)
                    {
                        _uint_t v = g->adjncy[p];
                        if (part[v] == (unsigned char)side)
                        {
                            sg[side].adjncy[epos] = loc_id[v];
                            sg[side].ewgt[epos]   = 1;
                            epos++;
                        }
                    }
                    sg[side].xadj[k_idx] = (_uint_t)epos;
                }
            }
            sg_ok[side] = 1;
        }
    }
    free(loc_id);

    int do_par = (depth < max_par_depth && sg_ok[0] && sg_ok[1] &&
                  vw[0] >= 6000U && vw[1] >= 6000U &&
                  cnt[0] >= 1000U && cnt[1] >= 1000U);
    if (do_par)
    {
        NDRecTask task1 = { &sg[1], sub_orig[1], cset, 0, depth + 1, max_par_depth, abort_flag };
        pthread_t th1;
        int spawned = (pthread_create(&th1, NULL, nd_rec_worker, &task1) == 0);
        nd_build_csets_rec(&sg[0], sub_orig[0], cset, cset_counter, depth + 1, max_par_depth, abort_flag);
        if (spawned)
        {
            pthread_join(th1, NULL);
            if (!(abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)))
            {
                _uint_t off1 = *cset_counter;
                for (i = 0; i < cnt[1]; ++i) cset[sub_orig[1][i]] += off1;
                *cset_counter = off1 + task1.cset_counter;
            }
        }
        else
        {
            nd_build_csets_rec(&sg[1], sub_orig[1], cset, cset_counter, depth + 1, max_par_depth, abort_flag);
        }
    }
    else
    {
        for (int side = 0; side < 2; ++side)
        {
            if (sg_ok[side])
            {
                nd_build_csets_rec(&sg[side], sub_orig[side], cset, cset_counter, depth + 1, max_par_depth, abort_flag);
            }
            else if (!(abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)))
            {
                _uint_t cid = (*cset_counter)++;
                for (i = 0; i < n; ++i)
                    if (part[i] == (unsigned char)side) cset[orig_ids[i]] = cid;
            }
        }
    }

    free(sub_orig[0]); nd_free_graph(&sg[0]);
    free(sub_orig[1]); nd_free_graph(&sg[1]);

    if (!(abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE)) && cnt[2] > 0)
    {
        _uint_t sid = (*cset_counter)++;
        for (i = 0; i < n; ++i) if (part[i] == 2) cset[orig_ids[i]] = sid;
    }

    free(part);
}

int nics_nd_camd_order_w(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *init_vwgt,
    _uint_t orig_n,
    double dense_thresh,
    _uint_t *perm_out,
    const volatile int *abort_flag)
{
    _uint_t i, cset_counter = 0, total_vw = 0;
    size_t nnz;
    NDGraph root;
    _uint_t *orig_ids, *cset;
    int ret;

    if (n == 0) return NICS_OK;
    if (orig_n == 0) orig_n = n;
    for (i = 0; i < n; ++i) perm_out[i] = i;
    if (n <= 256)
        return nics_camd_order_w(n, sym_ap, sym_ai, NULL, 1, init_vwgt, orig_n, dense_thresh, perm_out, abort_flag);

    nnz = (size_t)sym_ap[n];
    orig_ids = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    cset     = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    root.n = n;
    root.xadj   = (_uint_t *)sym_ap;
    root.adjncy = (_uint_t *)sym_ai;
    root.vwgt   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    root.ewgt   = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    root.cmap   = NULL;

    if (!orig_ids || !cset || !root.vwgt || !root.ewgt)
    {
        free(orig_ids); free(cset); free(root.vwgt); free(root.ewgt);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        _uint_t vw_i = init_vwgt ? init_vwgt[i] : 1U;
        orig_ids[i] = i;
        root.vwgt[i] = vw_i;
        total_vw += vw_i;
    }
    root.total_vw = total_vw;
    for (size_t p = 0; p < nnz; ++p) root.ewgt[p] = 1;

    {
        long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
        int max_par_depth = (ncpu >= 4) ? 2 : ((ncpu >= 2) ? 1 : 0);
        nd_build_csets_rec(&root, orig_ids, cset, &cset_counter, 0, max_par_depth, abort_flag);
    }

    free(orig_ids); free(root.vwgt); free(root.ewgt);
    if (abort_flag && __atomic_load_n(abort_flag, __ATOMIC_ACQUIRE))
    {
        free(cset);
        return NICS_ERR_CANCELLED;
    }
    if (cset_counter == 0) cset_counter = 1;

    ret = nics_camd_order_w(n, sym_ap, sym_ai, cset, cset_counter, init_vwgt, orig_n, dense_thresh, perm_out, abort_flag);
    free(cset);
    if (ret != NICS_OK || n <= 4) return ret;

    /* Exact elimination-tree postordering: zero fill change, maximizes supernode & MF locality */
    {
        _uint_t *invp = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *anc  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *par  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *fch  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *nsib = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *stk  = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *nperm= (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (invp && anc && par && fch && nsib && stk && nperm)
        {
            _uint_t k;
            for (k = 0; k < n; ++k)
            {
                invp[perm_out[k]] = k;
                anc[k] = k;
                par[k] = NICS_EMPTY;
                fch[k] = NICS_EMPTY;
                nsib[k] = NICS_EMPTY;
            }
            for (k = 0; k < n; ++k)
            {
                _uint_t u = perm_out[k];
                for (_uint_t p = sym_ap[u]; p < sym_ap[u + 1]; ++p)
                {
                    _uint_t j = invp[sym_ai[p]];
                    if (j < k)
                    {
                        _uint_t r = j;
                        while (anc[r] != r) { anc[r] = anc[anc[r]]; r = anc[r]; }
                        if (r != k) { par[r] = k; anc[r] = k; }
                    }
                }
            }
            for (_int_t ki = (_int_t)n - 1; ki >= 0; --ki)
            {
                _uint_t ku = (_uint_t)ki, pk = par[ku];
                if (pk != NICS_EMPTY)
                {
                    nsib[ku] = fch[pk];
                    fch[pk] = ku;
                }
            }
            _uint_t pos = 0;
            for (k = 0; k < n; ++k)
            {
                if (par[k] == NICS_EMPTY)
                {
                    _int_t top = 0;
                    stk[0] = k;
                    anc[0] = fch[k]; /* reuse anc as child cursor stack */
                    while (top >= 0)
                    {
                        _uint_t c = anc[top];
                        if (c != NICS_EMPTY)
                        {
                            anc[top] = nsib[c];
                            top++;
                            stk[top] = c;
                            anc[top] = fch[c];
                        }
                        else
                        {
                            nperm[pos++] = perm_out[stk[top]];
                            top--;
                        }
                    }
                }
            }
            if (pos == n) memcpy(perm_out, nperm, (size_t)n * sizeof(_uint_t));
        }
        free(invp); free(anc); free(par); free(fch); free(nsib); free(stk); free(nperm);
    }
    return ret;
}

int nics_nd_camd_order(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    double dense_thresh,
    _uint_t *perm_out)
{
    return nics_nd_camd_order_w(n, sym_ap, sym_ai, NULL, n, dense_thresh, perm_out, NULL);
}
