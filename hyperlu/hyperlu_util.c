/*
 * nicslu_util.c
 *
 * Memory tracking, arena allocator, thread scratch buffers, Matrix Market I/O,
 * sparse utilities (residual, transpose, symmetric expand, BMP drawing), and banner.
 */

#include "hyperlu_internal.h"
#include <ctype.h>

/* ============================================================================
 * Tracked Memory & Arena Helpers
 * ============================================================================ */

void *nics_malloc(NicsLUContext *ctx, size_t bytes)
{
    void *p;
    if (bytes == 0) bytes = 1;
    p = malloc(bytes);
    if (p && ctx) ctx->misc_mem_bytes += bytes;
    return p;
}

void *nics_calloc(NicsLUContext *ctx, size_t count, size_t elem_size)
{
    void *p;
    if (count == 0) count = 1;
    if (elem_size == 0) elem_size = 1;
    if (count > SIZE_MAX / elem_size) return NULL;
    p = calloc(count, elem_size);
    if (p && ctx) ctx->misc_mem_bytes += count * elem_size;
    return p;
}

void *nics_realloc(NicsLUContext *ctx, void *ptr, size_t old_bytes, size_t new_bytes)
{
    void *p;
    if (new_bytes == 0) new_bytes = 1;
    p = realloc(ptr, new_bytes);
    if (p && ctx)
    {
        if (ptr)
        {
            if (new_bytes >= old_bytes)
                ctx->misc_mem_bytes += (new_bytes - old_bytes);
            else if (ctx->misc_mem_bytes >= (old_bytes - new_bytes))
                ctx->misc_mem_bytes -= (old_bytes - new_bytes);
        }
        else
        {
            ctx->misc_mem_bytes += new_bytes;
        }
    }
    return p;
}

void nics_free(NicsLUContext *ctx, void *ptr, size_t bytes)
{
    if (!ptr) return;
    free(ptr);
    if (ctx)
    {
        if (ctx->misc_mem_bytes >= bytes)
            ctx->misc_mem_bytes -= bytes;
        else
            ctx->misc_mem_bytes = 0;
    }
}

void nics_arena_init(NicsArena *a, size_t default_chunk_bytes)
{
    a->head = NULL;
    a->curr = NULL;
    a->default_chunk_bytes = default_chunk_bytes < (64 * 1024) ? (64 * 1024) : default_chunk_bytes;
    a->total_bytes = 0;
}

void *nics_arena_alloc(NicsArena *a, size_t bytes, size_t align)
{
    size_t mask, aligned_used, need;
    NicsMemChunk *c;
    if (bytes == 0) bytes = 1;
    if (align == 0) align = 8;
    mask = align - 1;

    c = a->curr;
    if (c)
    {
        aligned_used = (c->used_bytes + mask) & ~mask;
        if (aligned_used + bytes <= c->cap_bytes)
        {
            void *ret = c->data + aligned_used;
            c->used_bytes = aligned_used + bytes;
            return ret;
        }
    }

    need = bytes + align;
    if (need < a->default_chunk_bytes) need = a->default_chunk_bytes;
    else if (a->default_chunk_bytes < (16 * 1024 * 1024))
        a->default_chunk_bytes *= 2;

    c = (NicsMemChunk *)malloc(sizeof(NicsMemChunk) + need);
    if (!c) return NULL;
    c->next = NULL;
    c->cap_bytes = need;
    c->used_bytes = 0;
    a->total_bytes += sizeof(NicsMemChunk) + need;

    if (a->curr)
        a->curr->next = c;
    else
        a->head = c;
    a->curr = c;

    aligned_used = 0;
    c->used_bytes = bytes;
    return c->data + aligned_used;
}

void nics_arena_reset(NicsArena *a)
{
    NicsMemChunk *c = a->head;
    if (!c) return;
    /* Keep first chunk, free the rest if too many; actually free extra to bound memory */
    while (c)
    {
        NicsMemChunk *nxt = c->next;
        free(c);
        c = nxt;
    }
    a->head = NULL;
    a->curr = NULL;
    a->total_bytes = 0;
}

void nics_arena_destroy(NicsArena *a)
{
    nics_arena_reset(a);
}

int nics_ws_ensure(NicsThreadWork *ws, _uint_t n, int is_complex)
{
    if (ws->scratch_n < (size_t)n || (is_complex && !ws->w_imag))
    {
        size_t nn = (size_t)n;
        if (nn == 0) nn = 1;
        free(ws->w_real);
        free(ws->w_imag);
        free(ws->flag);
        free(ws->stack);
        free(ws->xi);
        free(ws->dfs_pos);
        free(ws->seen_tag);

        ws->w_real   = (_double_t *)calloc(nn, sizeof(_double_t));
        ws->w_imag   = is_complex ? (_double_t *)calloc(nn, sizeof(_double_t)) : NULL;
        ws->flag     = (_uint_t *)calloc(nn, sizeof(_uint_t));
        ws->stack    = (_uint_t *)malloc(nn * sizeof(_uint_t));
        ws->xi       = (_uint_t *)malloc(nn * sizeof(_uint_t));
        ws->dfs_pos  = (_uint_t *)malloc(nn * sizeof(_uint_t));
        ws->seen_tag = (_uint_t *)calloc(nn, sizeof(_uint_t));
        ws->tag_gen  = 1;
        ws->w_dirty  = 0;

        free(ws->sn_tmp); ws->sn_tmp = NULL;
        free(ws->sn_rows_buf); ws->sn_rows_buf = NULL;
        free(ws->sn_lval_buf); ws->sn_lval_buf = NULL;
        {
            void *p = NULL;
            size_t sn_cap = (nn + 7) & ~(size_t)3;
            size_t esz = is_complex ? 2 : 1;
            if (posix_memalign(&p, 32, sn_cap * esz * sizeof(_double_t)) != 0) p = NULL;
            ws->sn_tmp = (_double_t *)p;
            ws->sn_tmp_cap = sn_cap;
            ws->sn_rows_buf = (_uint_t *)malloc(sn_cap * sizeof(_uint_t));
            ws->sn_lval_buf = (_double_t *)malloc(sn_cap * esz * sizeof(_double_t));
            ws->sn_buf_cap = sn_cap;
        }

        if (!ws->w_real || (is_complex && !ws->w_imag) || !ws->flag ||
            !ws->stack || !ws->xi || !ws->dfs_pos || !ws->seen_tag ||
            !ws->sn_tmp || !ws->sn_rows_buf || !ws->sn_lval_buf)
        {
            nics_ws_destroy(ws);
            return NICS_ERR_OOM;
        }
        ws->scratch_n = nn;
    }
    return NICS_OK;
}

void nics_ws_destroy(NicsThreadWork *ws)
{
    free(ws->w_real);      ws->w_real = NULL;
    free(ws->w_imag);      ws->w_imag = NULL;
    free(ws->sn_tmp);      ws->sn_tmp = NULL; ws->sn_tmp_cap = 0;
    free(ws->sn_rows_buf); ws->sn_rows_buf = NULL;
    free(ws->sn_lval_buf); ws->sn_lval_buf = NULL; ws->sn_buf_cap = 0;
    free(ws->flag);        ws->flag = NULL;
    free(ws->stack);       ws->stack = NULL;
    free(ws->xi);          ws->xi = NULL;
    free(ws->dfs_pos);     ws->dfs_pos = NULL;
    free(ws->seen_tag);    ws->seen_tag = NULL;
    ws->scratch_n = 0;
    nics_arena_destroy(&ws->arena);
}

/* ============================================================================
 * PrintNicsLULicense
 * ============================================================================ */

int PrintNicsLULicense(void (*fptr)(const char []))
{
    static const char *const lines[] = {
        " *** HyperLU: Hybrid Multifrontal-Supernodal Sparse LU Solver (Open-Source Pure C).\n",
        " *** Drop-in NICSLU 202110 C/C++ ABI compatible — no license key required.\n",
        " *** Engine: MC64 + Tarjan BTF + ND/FM/ETree-Postorder + AVX-512F ZMM MF & CSR.\n",
        NULL
    };
    int i;
    for (i = 0; lines[i] != NULL; ++i)
    {
        if (fptr) fptr(lines[i]);
        else fputs(lines[i], stdout);
    }
    return NICS_OK;
}

/* ============================================================================
 * SparseResidual
 * ============================================================================ */

int SparseResidual(
    _uint_t n,
    const _double_t ax[],
    const _uint_t ai[],
    const _uint_t ap[],
    const _double_t b[],
    const _double_t x[],
    _double_t res[4],
    _matrix_type_t mtype)
{
    _uint_t i;
    size_t p;
    double l1 = 0.0, l2 = 0.0, linf = 0.0;

    if (!ax || !ai || !ap || !b || !x || !res) return NICS_ERR_ARGUMENT;
    if (n == 0)
    {
        res[0] = res[1] = res[2] = res[3] = 0.0;
        return NICS_OK;
    }

    if (mtype == MATRIX_ROW_REAL)
    {
        for (i = 0; i < n; ++i)
        {
            long double sum = 0.0L;
            double r, ar;
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t c = ai[p];
                if (c >= n) return NICS_ERR_INPUT_DATA;
                sum += (long double)ax[p] * (long double)x[c];
            }
            r = (double)(sum - (long double)b[i]);
            ar = fabs(r);
            l1 += ar;
            l2 += r * r;
            if (ar > linf) linf = ar;
        }
    }
    else if (mtype == MATRIX_COLUMN_REAL)
    {
        long double *acc = (long double *)calloc(n, sizeof(long double));
        if (!acc) return NICS_ERR_OOM;
        for (i = 0; i < n; ++i)
        {
            long double xi = (long double)x[i];
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t r = ai[p];
                if (r >= n) { free(acc); return NICS_ERR_INPUT_DATA; }
                acc[r] += (long double)ax[p] * xi;
            }
        }
        for (i = 0; i < n; ++i)
        {
            double rv = (double)(acc[i] - (long double)b[i]);
            double ar = fabs(rv);
            l1 += ar;
            l2 += rv * rv;
            if (ar > linf) linf = ar;
        }
        free(acc);
    }
    else if (mtype == MATRIX_ROW_COMPLEX)
    {
        for (i = 0; i < n; ++i)
        {
            long double sr = 0.0L, si = 0.0L;
            double rr, ri, ar;
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t c = ai[p];
                long double ar_v, ai_v, xr, xi_v;
                if (c >= n) return NICS_ERR_INPUT_DATA;
                ar_v = ax[2 * p];
                ai_v = ax[2 * p + 1];
                xr = x[2 * c];
                xi_v = x[2 * c + 1];
                sr += ar_v * xr - ai_v * xi_v;
                si += ar_v * xi_v + ai_v * xr;
            }
            rr = (double)(sr - (long double)b[2 * i]);
            ri = (double)(si - (long double)b[2 * i + 1]);
            ar = hypot(rr, ri);
            l1 += ar;
            l2 += rr * rr + ri * ri;
            if (ar > linf) linf = ar;
        }
    }
    else if (mtype == MATRIX_COLUMN_COMPLEX)
    {
        long double *accr = (long double *)calloc(n, sizeof(long double));
        long double *acci = (long double *)calloc(n, sizeof(long double));
        if (!accr || !acci) { free(accr); free(acci); return NICS_ERR_OOM; }
        for (i = 0; i < n; ++i)
        {
            long double xr = x[2 * i];
            long double xi_v = x[2 * i + 1];
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t r = ai[p];
                long double ar_v, ai_v;
                if (r >= n) { free(accr); free(acci); return NICS_ERR_INPUT_DATA; }
                ar_v = ax[2 * p];
                ai_v = ax[2 * p + 1];
                accr[r] += ar_v * xr - ai_v * xi_v;
                acci[r] += ar_v * xi_v + ai_v * xr;
            }
        }
        for (i = 0; i < n; ++i)
        {
            double rr = (double)(accr[i] - (long double)b[2 * i]);
            double ri = (double)(acci[i] - (long double)b[2 * i + 1]);
            double ar = hypot(rr, ri);
            l1 += ar;
            l2 += rr * rr + ri * ri;
            if (ar > linf) linf = ar;
        }
        free(accr);
        free(acci);
    }
    else
    {
        return NICS_ERR_ARGUMENT;
    }

    res[1] = l1;
    res[2] = sqrt(l2);
    res[0] = res[2] / sqrt((double)n);
    res[3] = linf;
    return NICS_OK;
}

/* ============================================================================
 * SparseTranspose
 * ============================================================================ */

int SparseTranspose(
    _uint_t n,
    _double_t ax[],
    _uint_t ai[],
    _uint_t ap[],
    _transpose_t op)
{
    size_t nnz, p;
    _uint_t i;
    int is_cplx = (op == TRANSPOSE_COMPLEX || op == TRANSPOSE_COMPLEX_CONJ);
    int is_conj = (op == TRANSPOSE_COMPLEX_CONJ);
    _uint_t *cnt, *tap, *tai;
    _double_t *tax;

    if (!ax || !ai || !ap) return NICS_ERR_ARGUMENT;
    if (op != TRANSPOSE_REAL && !is_cplx) return NICS_ERR_ARGUMENT;
    if (n == 0) return NICS_OK;
    nnz = ap[n];

    cnt = (_uint_t *)calloc((size_t)n + 1, sizeof(_uint_t));
    tap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    tai = (_uint_t *)malloc((nnz ? nnz : 1) * sizeof(_uint_t));
    tax = (_double_t *)malloc((nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(_double_t));
    if (!cnt || !tap || !tai || !tax)
    {
        free(cnt); free(tap); free(tai); free(tax);
        return NICS_ERR_OOM;
    }

    for (p = 0; p < nnz; ++p)
    {
        if (ai[p] >= n)
        {
            free(cnt); free(tap); free(tai); free(tax);
            return NICS_ERR_INPUT_DATA;
        }
        cnt[ai[p]]++;
    }
    tap[0] = 0;
    for (i = 0; i < n; ++i)
    {
        tap[i + 1] = tap[i] + cnt[i];
        cnt[i] = tap[i];
    }

    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t c = ai[p];
            _uint_t dst = cnt[c]++;
            tai[dst] = i;
            if (is_cplx)
            {
                tax[2 * dst]     = ax[2 * p];
                tax[2 * dst + 1] = is_conj ? -ax[2 * p + 1] : ax[2 * p + 1];
            }
            else
            {
                tax[dst] = ax[p];
            }
        }
    }

    memcpy(ap, tap, ((size_t)n + 1) * sizeof(_uint_t));
    if (nnz > 0)
    {
        memcpy(ai, tai, nnz * sizeof(_uint_t));
        memcpy(ax, tax, nnz * (is_cplx ? 2 : 1) * sizeof(_double_t));
    }

    free(cnt); free(tap); free(tai); free(tax);
    return NICS_OK;
}

/* ============================================================================
 * SparseHalfToSymmetricFull
 * ============================================================================ */

int SparseHalfToSymmetricFull(
    _uint_t n,
    const _double_t ax[],
    const _uint_t ai[],
    const _uint_t ap[],
    _double_t aax[],
    _uint_t aai[],
    _uint_t aap[],
    _transpose_t op)
{
    _uint_t i;
    size_t p;
    int is_cplx = (op == TRANSPOSE_COMPLEX || op == TRANSPOSE_COMPLEX_CONJ);
    int is_conj = (op == TRANSPOSE_COMPLEX_CONJ);
    _uint_t *cnt;

    if (!ax || !ai || !ap || !aax || !aai || !aap) return NICS_ERR_ARGUMENT;
    if (op != TRANSPOSE_REAL && !is_cplx) return NICS_ERR_ARGUMENT;
    if (n == 0) { aap[0] = 0; return NICS_OK; }

    cnt = (_uint_t *)calloc((size_t)n + 1, sizeof(_uint_t));
    if (!cnt) return NICS_ERR_OOM;

    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t j = ai[p];
            if (j >= n) { free(cnt); return NICS_ERR_INPUT_DATA; }
            cnt[i]++;
            if (j != i) cnt[j]++;
        }
    }

    aap[0] = 0;
    for (i = 0; i < n; ++i)
    {
        aap[i + 1] = aap[i] + cnt[i];
        cnt[i] = aap[i];
    }

    for (i = 0; i < n; ++i)
    {
        for (p = ap[i]; p < ap[i + 1]; ++p)
        {
            _uint_t j = ai[p];
            _uint_t d1 = cnt[i]++;
            aai[d1] = j;
            if (is_cplx)
            {
                aax[2 * d1]     = ax[2 * p];
                aax[2 * d1 + 1] = ax[2 * p + 1];
            }
            else
            {
                aax[d1] = ax[p];
            }
            if (j != i)
            {
                _uint_t d2 = cnt[j]++;
                aai[d2] = i;
                if (is_cplx)
                {
                    aax[2 * d2]     = ax[2 * p];
                    aax[2 * d2 + 1] = is_conj ? -ax[2 * p + 1] : ax[2 * p + 1];
                }
                else
                {
                    aax[d2] = ax[p];
                }
            }
        }
    }

    free(cnt);
    return NICS_OK;
}

/* ============================================================================
 * Matrix Market I/O
 * ============================================================================ */

static void mm_tolower(char *s)
{
    for (; *s; ++s) *s = (char)tolower((unsigned char)*s);
}

static int mm_parse_header(
    FILE *fp,
    int *is_array,
    int *is_complex,
    int *is_pattern,
    int *sym_flag, /* 0: general, 1: symmetric, 2: skew-symmetric, -1: hermitian */
    _uint_t *out_row,
    _uint_t *out_col,
    size_t *out_nz)
{
    char line[1024];
    char banner[64], mtx[64], fmt[64], field[64], sym[64];

    if (!fgets(line, sizeof(line), fp)) return NICS_ERR_INPUT_DATA;
    if (sscanf(line, "%63s %63s %63s %63s %63s", banner, mtx, fmt, field, sym) != 5)
        return NICS_ERR_INPUT_DATA;
    if (strcmp(banner, "%%MatrixMarket") != 0) return NICS_ERR_INPUT_DATA;

    mm_tolower(mtx); mm_tolower(fmt); mm_tolower(field); mm_tolower(sym);
    if (strcmp(mtx, "matrix") != 0) return NICS_ERR_NOT_SUPPORTED;

    if (strcmp(fmt, "array") == 0) *is_array = 1;
    else if (strcmp(fmt, "coordinate") == 0) *is_array = 0;
    else return NICS_ERR_NOT_SUPPORTED;

    *is_complex = 0; *is_pattern = 0;
    if (strcmp(field, "complex") == 0) *is_complex = 1;
    else if (strcmp(field, "pattern") == 0) *is_pattern = 1;
    else if (strcmp(field, "real") != 0 && strcmp(field, "integer") != 0)
        return NICS_ERR_NOT_SUPPORTED;

    if (strcmp(sym, "general") == 0) *sym_flag = 0;
    else if (strcmp(sym, "symmetric") == 0) *sym_flag = 1;
    else if (strcmp(sym, "skew-symmetric") == 0) *sym_flag = 2;
    else if (strcmp(sym, "hermitian") == 0) *sym_flag = -1;
    else return NICS_ERR_NOT_SUPPORTED;

    /* Skip comments and empty lines */
    while (fgets(line, sizeof(line), fp))
    {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '%' || *p == '\0') continue;
        break;
    }

    if (*is_array)
    {
        unsigned long long r = 0, c = 0;
        if (sscanf(line, "%llu %llu", &r, &c) != 2) return NICS_ERR_INPUT_DATA;
        *out_row = (_uint_t)r;
        *out_col = (_uint_t)c;
        *out_nz = (size_t)r * (size_t)c;
    }
    else
    {
        unsigned long long r = 0, c = 0, nz = 0;
        if (sscanf(line, "%llu %llu %llu", &r, &c, &nz) != 3) return NICS_ERR_INPUT_DATA;
        *out_row = (_uint_t)r;
        *out_col = (_uint_t)c;
        *out_nz = (size_t)nz;
    }
    return NICS_OK;
}

typedef struct MMTriplet
{
    _uint_t r;
    _uint_t c;
    double vr;
    double vi;
} MMTriplet;

static int mm_cmp_col(const void *a, const void *b)
{
    const MMTriplet *x = (const MMTriplet *)a;
    const MMTriplet *y = (const MMTriplet *)b;
    if (x->c != y->c) return (x->c < y->c) ? -1 : 1;
    if (x->r != y->r) return (x->r < y->r) ? -1 : 1;
    return 0;
}

int ReadMatrixMarketFile(
    const char file[],
    _uint_t *row,
    _uint_t *col,
    _uint_t *nnz,
    _double_t ax[],
    _uint_t ai[],
    _uint_t ap[],
    _bool_t *is_dense,
    _bool_t *is_complex,
    int *is_symmetric)
{
    FILE *fp;
    int is_arr = 0, is_cplx = 0, is_pat = 0, sym_flag = 0, ret;
    _uint_t nr = 0, nc = 0;
    size_t nz = 0;

    if (!file || !row || !col || !nnz) return NICS_ERR_ARGUMENT;
    fp = fopen(file, "r");
    if (!fp) return NICS_ERR_FILE_OPEN;

    ret = mm_parse_header(fp, &is_arr, &is_cplx, &is_pat, &sym_flag, &nr, &nc, &nz);
    if (ret != NICS_OK) { fclose(fp); return ret; }

    *row = nr;
    *col = nc;
    *nnz = (_uint_t)nz;
    if (is_dense) *is_dense = (_bool_t)is_arr;
    if (is_complex) *is_complex = (_bool_t)is_cplx;
    if (is_symmetric) *is_symmetric = sym_flag;

    /* First pass: metadata query */
    if (!ax && !ai && !ap)
    {
        fclose(fp);
        return NICS_OK;
    }

    if (is_arr)
    {
        size_t i;
        if (!ax) { fclose(fp); return NICS_ERR_ARGUMENT; }
        for (i = 0; i < nz; ++i)
        {
            if (is_cplx)
            {
                double vr = 0.0, vi = 0.0;
                if (fscanf(fp, "%lf %lf", &vr, &vi) != 2) { fclose(fp); return NICS_ERR_INPUT_DATA; }
                ax[2 * i] = vr;
                ax[2 * i + 1] = vi;
            }
            else
            {
                double vr = 0.0;
                if (fscanf(fp, "%lf", &vr) != 1) { fclose(fp); return NICS_ERR_INPUT_DATA; }
                ax[i] = vr;
            }
        }
        fclose(fp);
        return NICS_OK;
    }
    else
    {
        size_t i;
        _uint_t *cnt;
        MMTriplet *tri;
        if (!ax || !ai || !ap) { fclose(fp); return NICS_ERR_ARGUMENT; }

        tri = (MMTriplet *)malloc((nz ? nz : 1) * sizeof(MMTriplet));
        cnt = (_uint_t *)calloc((size_t)nc + 1, sizeof(_uint_t));
        if (!tri || !cnt) { free(tri); free(cnt); fclose(fp); return NICS_ERR_OOM; }

        for (i = 0; i < nz; ++i)
        {
            unsigned long long rr = 0, cc = 0;
            double vr = 1.0, vi = 0.0;
            if (is_pat)
            {
                if (fscanf(fp, "%llu %llu", &rr, &cc) != 2)
                { free(tri); free(cnt); fclose(fp); return NICS_ERR_INPUT_DATA; }
            }
            else if (is_cplx)
            {
                if (fscanf(fp, "%llu %llu %lf %lf", &rr, &cc, &vr, &vi) != 4)
                { free(tri); free(cnt); fclose(fp); return NICS_ERR_INPUT_DATA; }
            }
            else
            {
                if (fscanf(fp, "%llu %llu %lf", &rr, &cc, &vr) != 3)
                { free(tri); free(cnt); fclose(fp); return NICS_ERR_INPUT_DATA; }
            }
            if (rr == 0 || rr > nr || cc == 0 || cc > nc)
            { free(tri); free(cnt); fclose(fp); return NICS_ERR_INPUT_DATA; }
            tri[i].r = (_uint_t)(rr - 1);
            tri[i].c = (_uint_t)(cc - 1);
            tri[i].vr = vr;
            tri[i].vi = vi;
        }
        fclose(fp);

        /* Sort by (col, row) matching column-major CSC contract in nicslu.h */
        if (nz > 1) qsort(tri, nz, sizeof(MMTriplet), mm_cmp_col);

        for (i = 0; i < nz; ++i) cnt[tri[i].c]++;
        ap[0] = 0;
        for (i = 0; i < nc; ++i) ap[i + 1] = ap[i] + cnt[i];
        for (i = 0; i < nz; ++i)
        {
            ai[i] = tri[i].r;
            if (is_cplx)
            {
                ax[2 * i] = tri[i].vr;
                ax[2 * i + 1] = tri[i].vi;
            }
            else
            {
                ax[i] = tri[i].vr;
            }
        }
        free(tri);
        free(cnt);
        return NICS_OK;
    }
}

int WriteMatrixMarketFile(
    const char file[],
    _uint_t row,
    _uint_t col,
    _uint_t nnz,
    const _double_t ax[],
    const _uint_t ai[],
    const _uint_t ap[],
    _bool_t is_dense,
    _bool_t is_complex,
    int is_symmetric)
{
    FILE *fp;
    const char *sym_str = "general";
    if (!file || !ax) return NICS_ERR_ARGUMENT;
    if (!is_dense && (!ai || !ap)) return NICS_ERR_ARGUMENT;

    if (is_symmetric > 0) sym_str = "symmetric";
    else if (is_symmetric < 0) sym_str = "hermitian";

    fp = fopen(file, "w");
    if (!fp) return NICS_ERR_FILE_OPEN;

    fprintf(fp, "%%%%MatrixMarket matrix %s %s %s\n",
            is_dense ? "array" : "coordinate",
            is_complex ? "complex" : "real",
            sym_str);

    if (is_dense)
    {
        size_t i, total = (size_t)row * (size_t)col;
        fprintf(fp, "%llu %llu\n", (unsigned long long)row, (unsigned long long)col);
        for (i = 0; i < total; ++i)
        {
            if (is_complex)
                fprintf(fp, "%.16e %.16e\n", ax[2 * i], ax[2 * i + 1]);
            else
                fprintf(fp, "%.16e\n", ax[i]);
        }
    }
    else
    {
        _uint_t c;
        size_t p;
        fprintf(fp, "%llu %llu %llu\n",
                (unsigned long long)row, (unsigned long long)col, (unsigned long long)nnz);
        for (c = 0; c < col; ++c)
        {
            for (p = ap[c]; p < ap[c + 1]; ++p)
            {
                if (is_complex)
                    fprintf(fp, "%llu %llu %.16e %.16e\n",
                            (unsigned long long)ai[p] + 1ULL,
                            (unsigned long long)c + 1ULL,
                            ax[2 * p], ax[2 * p + 1]);
                else
                    fprintf(fp, "%llu %llu %.16e\n",
                            (unsigned long long)ai[p] + 1ULL,
                            (unsigned long long)c + 1ULL,
                            ax[p]);
            }
        }
    }

    fclose(fp);
    return NICS_OK;
}

/* ============================================================================
 * BMP Drawing (SparseDraw)
 * ============================================================================ */

static void write_le16(unsigned char *p, uint16_t v)
{
    p[0] = (unsigned char)(v & 0xFF);
    p[1] = (unsigned char)((v >> 8) & 0xFF);
}

static void write_le32(unsigned char *p, uint32_t v)
{
    p[0] = (unsigned char)(v & 0xFF);
    p[1] = (unsigned char)((v >> 8) & 0xFF);
    p[2] = (unsigned char)((v >> 16) & 0xFF);
    p[3] = (unsigned char)((v >> 24) & 0xFF);
}

int SparseDraw(
    _uint_t n,
    const _uint_t ai[],
    const _uint_t ap[],
    const char file[],
    int size)
{
    FILE *fp;
    int w, h, row_stride, y;
    unsigned char hdr[54];
    unsigned char *img;
    _uint_t i;
    size_t p, img_bytes;

    if (!ai || !ap || !file || file[0] == '\0') return NICS_ERR_ARGUMENT;
    if (size < 16) size = 16;
    if (size > 4096) size = 4096;
    w = h = size;
    row_stride = (w * 3 + 3) & ~3;
    img_bytes = (size_t)row_stride * (size_t)h;

    img = (unsigned char *)malloc(img_bytes);
    if (!img) return NICS_ERR_OOM;
    memset(img, 0xFF, img_bytes); /* white background */

    if (n > 0)
    {
        double scale = (double)(size - 1) / (double)(n > 1 ? (n - 1) : 1);
        for (i = 0; i < n; ++i)
        {
            int py = h - 1 - (int)((double)i * scale + 0.5);
            if (py < 0) py = 0;
            if (py >= h) py = h - 1;
            for (p = ap[i]; p < ap[i + 1]; ++p)
            {
                _uint_t c = ai[p];
                int px = (int)((double)c * scale + 0.5);
                unsigned char *pix;
                if (c >= n) continue;
                if (px < 0) px = 0;
                if (px >= w) px = w - 1;
                pix = img + (size_t)py * (size_t)row_stride + (size_t)px * 3;
                /* Dark blue dots (BGR) */
                pix[0] = 0xB0;
                pix[1] = 0x30;
                pix[2] = 0x10;
            }
        }
    }

    fp = fopen(file, "wb");
    if (!fp) { free(img); return NICS_ERR_FILE_OPEN; }

    memset(hdr, 0, sizeof(hdr));
    hdr[0] = 'B'; hdr[1] = 'M';
    write_le32(hdr + 2, (uint32_t)(54 + img_bytes));
    write_le32(hdr + 10, 54);
    write_le32(hdr + 14, 40);
    write_le32(hdr + 18, (uint32_t)w);
    write_le32(hdr + 22, (uint32_t)h);
    write_le16(hdr + 26, 1);
    write_le16(hdr + 28, 24);
    write_le32(hdr + 34, (uint32_t)img_bytes);

    fwrite(hdr, 1, sizeof(hdr), fp);
    for (y = 0; y < h; ++y)
        fwrite(img + (size_t)y * (size_t)row_stride, 1, (size_t)row_stride, fp);

    fclose(fp);
    free(img);
    return NICS_OK;
}
