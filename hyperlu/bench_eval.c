/*
 * bench_eval.c
 *
 * Comprehensive correctness & performance evaluation harness for the
 * clean-room C NICSLU implementation, benchmarked head-to-head against
 * SuiteSparse KLU and UMFPACK on circuit-simulation matrices.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <assert.h>

#include "nicslu.h"
#include <suitesparse/klu.h>
#include <suitesparse/umfpack.h>

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *const ORD_NAMES[] = {
    "NAT", "USR", "BP", "BS", "AMD", "AMM", "AMO1", "AMO2", "AMO3", "AMDF"
};

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

typedef struct CSRMat
{
    _uint_t n;
    size_t nnz;
    _uint_t *ap;
    _uint_t *ai;
    _double_t *ax;
    int is_complex;
    char name[64];
} CSRMat;

static void free_csr(CSRMat *m)
{
    free(m->ap); free(m->ai); free(m->ax);
    memset(m, 0, sizeof(*m));
}

/* Convert CSR to CSC (for KLU / UMFPACK) */
static void csr_to_csc(const CSRMat *m, int **out_ap, int **out_ai, double **out_ax)
{
    int n = (int)m->n;
    size_t nnz = m->nnz, p;
    int *cnt = (int *)calloc((size_t)n, sizeof(int));
    int *ap  = (int *)malloc(((size_t)n + 1) * sizeof(int));
    int *ai  = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    double *ax = (double *)malloc((nnz ? nnz : 1) * sizeof(double));
    int r;

    for (p = 0; p < nnz; ++p) cnt[m->ai[p]]++;
    ap[0] = 0;
    for (r = 0; r < n; ++r) { ap[r + 1] = ap[r] + cnt[r]; cnt[r] = ap[r]; }
    for (r = 0; r < n; ++r)
    {
        for (p = m->ap[r]; p < m->ap[r + 1]; ++p)
        {
            int dst = cnt[m->ai[p]]++;
            ai[dst] = r;
            ax[dst] = m->ax[p];
        }
    }
    free(cnt);
    *out_ap = ap;
    *out_ai = ai;
    *out_ax = ax;
}

/* Simple deterministic PRNG */
static uint64_t rng_state = 0x123456789ABCDEF0ULL;
static double rng_u01(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)(rng_state >> 11) * (1.0 / 9007199254740992.0);
}

/* Build 2D MNA resistor grid (slightly asymmetric with transconductance gm) */
static CSRMat gen_2d_circuit(int nx, int ny, int with_dense_rails, int is_complex)
{
    CSRMat m;
    _uint_t n = (_uint_t)(nx * ny);
    size_t cap = (size_t)n * 6 + (with_dense_rails ? (size_t)n * 4 : 0);
    size_t pos = 0;
    int x, y;
    size_t esz = is_complex ? 2 : 1;

    memset(&m, 0, sizeof(m));
    m.n = n;
    m.is_complex = is_complex;
    snprintf(m.name, sizeof(m.name), "%s_%dx%d%s",
             is_complex ? "ac_grid" : "rc_grid", nx, ny,
             with_dense_rails ? "_rail" : "");
    m.ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    m.ai = (_uint_t *)malloc(cap * sizeof(_uint_t));
    m.ax = (_double_t *)malloc(cap * esz * sizeof(_double_t));

    for (y = 0; y < ny; ++y)
    {
        for (x = 0; x < nx; ++x)
        {
            _uint_t id = (_uint_t)(y * nx + x);
            double diag = 1.0 + 0.5 * rng_u01(); /* leakage to ground */
            double d_im = is_complex ? (0.3 + 0.2 * rng_u01()) : 0.0;
            int nbrs[4];
            int nn = 0, k;
            m.ap[id] = (_uint_t)pos;
            if (x > 0)      nbrs[nn++] = id - 1;
            if (x + 1 < nx) nbrs[nn++] = id + 1;
            if (y > 0)      nbrs[nn++] = id - nx;
            if (y + 1 < ny) nbrs[nn++] = id + nx;

            for (k = 0; k < nn; ++k)
            {
                double g = 0.5 + rng_u01();
                double asym = (nbrs[k] > (int)id) ? 0.15 * rng_u01() : -0.05 * rng_u01();
                m.ai[pos] = (_uint_t)nbrs[k];
                if (is_complex)
                {
                    m.ax[2 * pos]     = -(g + asym);
                    m.ax[2 * pos + 1] = -0.1 * g;
                    d_im += 0.1 * g;
                }
                else
                {
                    m.ax[pos] = -(g + asym);
                }
                diag += g;
                pos++;
            }
            /* Optional global power-rail coupling on row 0 / last row (dense rows!) */
            if (with_dense_rails && id == 0)
            {
                int j;
                for (j = 1; j < (int)n; j += (n > 200 ? (int)n / 100 : 2))
                {
                    if (j == 1 || j == nx) continue;
                    m.ai[pos] = (_uint_t)j;
                    m.ax[pos] = -0.001;
                    diag += 0.001;
                    pos++;
                }
            }
            m.ai[pos] = id;
            if (is_complex)
            {
                m.ax[2 * pos]     = diag;
                m.ax[2 * pos + 1] = d_im;
            }
            else
            {
                m.ax[pos] = diag;
            }
            pos++;
        }
    }
    m.ap[n] = (_uint_t)pos;
    m.nnz = pos;
    return m;
}

/* Build 3D MNA resistor mesh */
static CSRMat gen_3d_circuit(int nx, int ny, int nz)
{
    CSRMat m;
    _uint_t n = (_uint_t)(nx * ny * nz);
    size_t cap = (size_t)n * 8;
    size_t pos = 0;
    int x, y, z;

    memset(&m, 0, sizeof(m));
    m.n = n;
    snprintf(m.name, sizeof(m.name), "rc_3d_%dx%dx%d", nx, ny, nz);
    m.ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    m.ai = (_uint_t *)malloc(cap * sizeof(_uint_t));
    m.ax = (_double_t *)malloc(cap * sizeof(_double_t));

    for (z = 0; z < nz; ++z)
    for (y = 0; y < ny; ++y)
    for (x = 0; x < nx; ++x)
    {
        _uint_t id = (_uint_t)((z * ny + y) * nx + x);
        double diag = 0.5 + 0.5 * rng_u01();
        int dx[6] = {-1, 1, 0, 0, 0, 0};
        int dy[6] = {0, 0, -1, 1, 0, 0};
        int dz[6] = {0, 0, 0, 0, -1, 1};
        int k;
        m.ap[id] = (_uint_t)pos;
        for (k = 0; k < 6; ++k)
        {
            int xx = x + dx[k], yy = y + dy[k], zz = z + dz[k];
            if (xx >= 0 && xx < nx && yy >= 0 && yy < ny && zz >= 0 && zz < nz)
            {
                double g = 0.5 + rng_u01();
                m.ai[pos] = (_uint_t)((zz * ny + yy) * nx + xx);
                m.ax[pos] = -g;
                diag += g;
                pos++;
            }
        }
        m.ai[pos] = id;
        m.ax[pos] = diag;
        pos++;
    }
    m.ap[n] = (_uint_t)pos;
    m.nnz = pos;
    return m;
}

/* Build MNA circuit with explicit voltage sources (zero diagonal entries -> requires matching/pivoting!) */
static CSRMat gen_mna_vsources(int n_nodes)
{
    int n_vs = n_nodes / 8;
    _uint_t n = (_uint_t)(n_nodes + n_vs);
    size_t cap = (size_t)n * 6;
    size_t pos = 0;
    int i;
    CSRMat m;
    memset(&m, 0, sizeof(m));
    m.n = n;
    snprintf(m.name, sizeof(m.name), "mna_vsrc_%d", n);
    m.ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    m.ai = (_uint_t *)malloc(cap * sizeof(_uint_t));
    m.ax = (_double_t *)malloc(cap * sizeof(_double_t));

    for (i = 0; i < n_nodes; ++i)
    {
        double diag = 0.2 + rng_u01();
        m.ap[i] = (_uint_t)pos;
        if (i > 0)           { m.ai[pos] = (_uint_t)(i - 1); m.ax[pos] = -0.5; diag += 0.5; pos++; }
        if (i + 1 < n_nodes) { m.ai[pos] = (_uint_t)(i + 1); m.ax[pos] = -0.5; diag += 0.5; pos++; }
        if (i >= 16)         { m.ai[pos] = (_uint_t)(i - 16); m.ax[pos] = -0.25; diag += 0.25; pos++; }
        if (i + 16 < n_nodes){ m.ai[pos] = (_uint_t)(i + 16); m.ax[pos] = -0.25; diag += 0.25; pos++; }
        m.ai[pos] = (_uint_t)i; m.ax[pos] = diag; pos++;
        /* Stamp voltage source current unknown if this node hosts one */
        if (i % 8 == 0 && i / 8 < n_vs)
        {
            m.ai[pos] = (_uint_t)(n_nodes + i / 8);
            m.ax[pos] = 1.0;
            pos++;
        }
    }
    for (i = 0; i < n_vs; ++i)
    {
        /* KVL equation: V(node) = const -> ZERO diagonal at (n_nodes+i, n_nodes+i)! */
        m.ap[n_nodes + i] = (_uint_t)pos;
        m.ai[pos] = (_uint_t)(i * 8);
        m.ax[pos] = 1.0;
        pos++;
    }
    m.ap[n] = (_uint_t)pos;
    m.nnz = pos;
    return m;
}

/* Verify L*U == D_r * P * A * Q * D_c explicitly via GetFactors */
static void verify_lu_identity(const CSRMat *m, int use_static_scale, int use_dyn_scale)
{
    INicsLU s = NULL;
    _double_t *cfg;
    const _double_t *stat;
    _uint_t n = m->n;
    size_t lnz, unz, i, p;
    _double_t *lx, *ux, *rs, *cs;
    _uint_t *li, *ui, *rp, *cp;
    _size_t *lp, *up;
    _double_t *x_test, *b_test, *y_test, *lu_x;
    _matrix_type_t mt = m->is_complex ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL;
    int ret;
    double max_err = 0.0, ref_norm = 0.0;

    ret = NicsLU_Initialize(&s, &cfg, &stat, NULL);
    CHECK(ret == 0, "init in verify_lu_identity");
    cfg[5] = use_static_scale ? 1.0 : 0.0;
    cfg[12] = use_dyn_scale ? 1.0 : 0.0;
    ret = NicsLU_Analyze(s, n, m->ax, m->ai, m->ap, mt, NULL, NULL, NULL, NULL);
    CHECK(ret == 0, "analyze in verify_lu_identity");
    ret = NicsLU_Factorize(s, m->ax, 1);
    CHECK(ret == 0, "factorize in verify_lu_identity");

    lnz = (size_t)stat[9];
    unz = (size_t)stat[10];
    size_t esz = m->is_complex ? 2 : 1;
    lx = (_double_t *)malloc(lnz * esz * sizeof(_double_t));
    li = (_uint_t *)malloc(lnz * sizeof(_uint_t));
    lp = (_size_t *)malloc((n + 1) * sizeof(_size_t));
    ux = (_double_t *)malloc(unz * esz * sizeof(_double_t));
    ui = (_uint_t *)malloc(unz * sizeof(_uint_t));
    up = (_size_t *)malloc((n + 1) * sizeof(_size_t));
    rp = (_uint_t *)malloc(n * sizeof(_uint_t));
    cp = (_uint_t *)malloc(n * sizeof(_uint_t));
    rs = (_double_t *)malloc(n * sizeof(_double_t));
    cs = (_double_t *)malloc(n * sizeof(_double_t));

    ret = NicsLU_GetFactors(s, lx, li, lp, ux, ui, up, 1, rp, cp, rs, cs);
    CHECK(ret == 0, "GetFactors succeeded");

    /* Check L * (U * z) == D_r * P * A * Q * D_c * z for random z */
    x_test = (_double_t *)malloc(n * esz * sizeof(_double_t));
    b_test = (_double_t *)malloc(n * esz * sizeof(_double_t));
    y_test = (_double_t *)malloc(n * esz * sizeof(_double_t));
    lu_x   = (_double_t *)malloc(n * esz * sizeof(_double_t));
    for (i = 0; i < n; ++i)
    {
        if (m->is_complex) { x_test[2*i] = rng_u01() - 0.5; x_test[2*i+1] = rng_u01() - 0.5; }
        else x_test[i] = rng_u01() - 0.5;
    }

    if (!m->is_complex)
    {
        /* y_test = U * x_test, then lu_x = L * y_test */
        for (i = 0; i < n; ++i)
        {
            double sum = 0.0;
            for (p = up[i]; p < up[i + 1]; ++p) sum += ux[p] * x_test[ui[p]];
            y_test[i] = sum;
        }
        for (i = 0; i < n; ++i)
        {
            double sum = 0.0;
            for (p = lp[i]; p < lp[i + 1]; ++p) sum += lx[p] * y_test[li[p]];
            lu_x[i] = sum;
        }
        /* b_test[cp[k]] = cs[cp[k]] * x_test[k] */
        for (i = 0; i < n; ++i) b_test[cp[i]] = cs[cp[i]] * x_test[i];
        /* Compare lu_x[k] vs rs[rp[k]] * (A * b_test)[rp[k]] */
        for (i = 0; i < n; ++i)
        {
            _uint_t r = rp[i];
            double sum = 0.0;
            for (p = m->ap[r]; p < m->ap[r + 1]; ++p) sum += m->ax[p] * b_test[m->ai[p]];
            sum *= rs[r];
            double err = fabs(lu_x[i] - sum);
            if (err > max_err) max_err = err;
            if (fabs(sum) > ref_norm) ref_norm = fabs(sum);
        }
    }
    else
    {
        for (i = 0; i < n; ++i)
        {
            double sr = 0.0, si = 0.0;
            for (p = up[i]; p < up[i + 1]; ++p)
            {
                _uint_t c = ui[p];
                sr += ux[2*p]*x_test[2*c] - ux[2*p+1]*x_test[2*c+1];
                si += ux[2*p]*x_test[2*c+1] + ux[2*p+1]*x_test[2*c];
            }
            y_test[2*i] = sr; y_test[2*i+1] = si;
        }
        for (i = 0; i < n; ++i)
        {
            double sr = 0.0, si = 0.0;
            for (p = lp[i]; p < lp[i + 1]; ++p)
            {
                _uint_t c = li[p];
                sr += lx[2*p]*y_test[2*c] - lx[2*p+1]*y_test[2*c+1];
                si += lx[2*p]*y_test[2*c+1] + lx[2*p+1]*y_test[2*c];
            }
            lu_x[2*i] = sr; lu_x[2*i+1] = si;
        }
        for (i = 0; i < n; ++i)
        {
            _uint_t c = cp[i];
            b_test[2*c]   = cs[c] * x_test[2*i];
            b_test[2*c+1] = cs[c] * x_test[2*i+1];
        }
        for (i = 0; i < n; ++i)
        {
            _uint_t r = rp[i];
            double sr = 0.0, si = 0.0;
            for (p = m->ap[r]; p < m->ap[r + 1]; ++p)
            {
                _uint_t c = m->ai[p];
                sr += m->ax[2*p]*b_test[2*c] - m->ax[2*p+1]*b_test[2*c+1];
                si += m->ax[2*p]*b_test[2*c+1] + m->ax[2*p+1]*b_test[2*c];
            }
            sr *= rs[r]; si *= rs[r];
            double err = hypot(lu_x[2*i] - sr, lu_x[2*i+1] - si);
            double rn = hypot(sr, si);
            if (err > max_err) max_err = err;
            if (rn > ref_norm) ref_norm = rn;
        }
    }

    double rel = max_err / (ref_norm > 0 ? ref_norm : 1.0);
    if (rel >= 1e-11)
        fprintf(stderr, "  LU identity mismatch on %s (s=%d d=%d): rel=%e\n", m->name, use_static_scale, use_dyn_scale, rel);
    CHECK(rel < 1e-11, "L*U == D_r*P*A*Q*D_c identity");

    free(lx); free(li); free(lp); free(ux); free(ui); free(up);
    free(rp); free(cp); free(rs); free(cs);
    free(x_test); free(b_test); free(y_test); free(lu_x);
    NicsLU_Free(s);
}

static void run_unit_tests(void)
{
    printf("\n=== 1. Unit & Edge-Case Tests ===\n");

    /* Error code checks */
    {
        INicsLU s = NULL;
        _double_t *cfg;
        const _double_t *stat;
        const char *err;
        double b[2] = {1, 2}, x[2];
        _uint_t ai_bad[2] = {0, 5}, ap_ok[3] = {0, 1, 2};
        _uint_t ai_dup[2] = {0, 0}, ap_dup[3] = {0, 2, 2};
        double ax2[2] = {1, 2};
        double ax_nan[2] = {1, NAN};
        _uint_t ai_sing[2] = {0, 0}, ap_sing[3] = {0, 1, 2}; /* col 1 empty */
        double ax_nsing[2] = {1, 0};
        _uint_t ai_ok[2] = {0, 1};

        CHECK(NicsLU_Free(NULL) == -1, "Free(NULL) == -1");
        CHECK(NicsLU_Initialize(&s, &cfg, &stat, &err) == 0, "Initialize OK");
        CHECK(stat[31] == 202110.0, "stat[31] == 202110");
        CHECK(NicsLU_Factorize(s, ax2, 1) == -10, "Factorize before Analyze == -10");
        CHECK(NicsLU_Solve(s, b, x) == -10, "Solve before Analyze == -10");
        CHECK(NicsLU_Analyze(s, 2, ax2, ai_bad, ap_ok, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == -6, "Out-of-range index == -6");
        CHECK(NicsLU_Analyze(s, 2, ax2, ai_dup, ap_dup, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == -7, "Duplicate entry == -7");
        CHECK(NicsLU_Analyze(s, 2, ax_nan, ai_ok, ap_ok, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == -12, "NaN value == -12");
        CHECK(NicsLU_Analyze(s, 2, ax2, ai_sing, ap_sing, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == -4, "Struct singular == -4");
        CHECK(NicsLU_Analyze(s, 2, ax_nsing, ai_ok, ap_ok, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == 0, "Analyze num singular OK");
        CHECK(NicsLU_Factorize(s, ax_nsing, 1) == -5, "Num singular == -5");

        /* Pivot perturbation recovery (cfg[18] > 0) */
        cfg[18] = 1e-6;
        CHECK(NicsLU_Factorize(s, ax_nsing, 1) == 0, "Perturbed singular recovers");
        CHECK(stat[13] >= 1.0, "stat[13] counted perturbed pivot");
        cfg[18] = 0.0;

        /* Empty (n=0) & 1x1 */
        {
            _uint_t ap0[1] = {0}, ai0[1] = {0};
            double ax0[1] = {0};
            CHECK(NicsLU_Analyze(s, 0, ax0, ai0, ap0, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == 0, "n=0 analyze");
            CHECK(NicsLU_Factorize(s, ax0, 1) == 0, "n=0 factor");
            _uint_t ap1[2] = {0, 1}, ai1[1] = {0};
            double ax1[1] = {7.5}, b1[1] = {15.0}, x1[1] = {0}, dc, de;
            CHECK(NicsLU_Analyze(s, 1, ax1, ai1, ap1, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == 0, "n=1 analyze");
            CHECK(NicsLU_Factorize(s, ax1, 1) == 0, "n=1 factor");
            CHECK(NicsLU_Solve(s, b1, x1) == 0 && fabs(x1[0] - 2.0) < 1e-14, "n=1 solve");
            CHECK(NicsLU_Determinant(s, &dc, &de) == 0 && fabs(dc * pow(10.0, de) - 7.5) < 1e-13, "n=1 det");
        }

        /* Thread schedule & destroy/recreate */
        CHECK(NicsLU_CreateThreads(s, 2) == 0, "CreateThreads(2)");
        CHECK(NicsLU_CreateThreads(s, 2) == 3, "Duplicate CreateThreads == +3");
        {
            int p_all[2] = {0, 1};
            int p_one[3] = {0, 1, 0};
            int p_u[1] = {0};
            CHECK(NicsLU_SetThreadSchedule(s, THREAD_BINDING_ALL, p_all) == 0, "BINDING_ALL");
            CHECK(NicsLU_SetThreadSchedule(s, THREAD_BINDING_ONE, p_one) == 0, "BINDING_ONE");
            CHECK(NicsLU_SetThreadSchedule(s, THREAD_UNBINDING_ONE, p_u) == 0, "UNBINDING_ONE");
            CHECK(NicsLU_SetThreadSchedule(s, THREAD_UNBINDING_ALL, NULL) == 0, "UNBINDING_ALL");
        }
        CHECK(NicsLU_DestroyThreads(s) == 0, "DestroyThreads");
        NicsLU_Free(s);
    }

    /* CSC (column-major) real & complex equivalence + utilities */
    {
        _uint_t ap_r[4] = {0, 2, 4, 6};
        _uint_t ai_r[6] = {0, 2, 0, 1, 1, 2};
        double ax_r[6] = {2.0, 1.0, 3.0, 4.0, -1.0, 5.0};
        /* Exact det = 2*(4*5 - (-1)*0) + 1*(3*(-1) - 4*0) = 40 - 3 = 37 */
        double b_r[3] = {5.0, 11.0, 13.0}; /* x = [1, 2, 3] */
        double x_r[3] = {0}, res[4], dc, de, cond;
        double ax_c[6], ai_c_tmp[6]; (void)ai_c_tmp;
        _uint_t ap_c[4], ai_c[6];
        INicsLU s = NULL;
        memcpy(ap_c, ap_r, sizeof(ap_r));
        memcpy(ai_c, ai_r, sizeof(ai_r));
        memcpy(ax_c, ax_r, sizeof(ax_r));
        CHECK(SparseTranspose(3, ax_c, ai_c, ap_c, TRANSPOSE_REAL) == 0, "SparseTranspose real");

        CHECK(NicsLU_Initialize(&s, NULL, NULL, NULL) == 0, "init csc");
        CHECK(NicsLU_Analyze(s, 3, ax_c, ai_c, ap_c, MATRIX_COLUMN_REAL, NULL, NULL, NULL, NULL) == 0, "analyze csc");
        CHECK(NicsLU_Factorize(s, ax_c, 1) == 0, "factor csc");
        CHECK(NicsLU_Solve(s, b_r, x_r) == 0, "solve csc");
        CHECK(SparseResidual(3, ax_c, ai_c, ap_c, b_r, x_r, res, MATRIX_COLUMN_REAL) == 0 && res[0] < 1e-14, "CSC residual < 1e-14");
        CHECK(NicsLU_Determinant(s, &dc, &de) == 0 && fabs(dc * pow(10.0, de) - 37.0) < 1e-12, "exact det == 37");
        CHECK(NicsLU_ConditionNumber(s, ax_c, &cond) == 0 && cond >= 1.0, "condest >= 1");
        CHECK(NicsLU_SolveAndRefine(s, ax_c, b_r, x_r) == 0, "SolveAndRefine");
        {
            double perf[4], fc, sc, fl[2], sfl;
            CHECK(NicsLU_Performance(s, 10, 4, perf) == 0, "Performance");
            CHECK(NicsLU_MemoryTraffic(s, &fc, &sc) == 0 && fc > 0 && sc > 0, "MemoryTraffic");
            CHECK(NicsLU_Flops(s, 2, fl, &sfl) == 0 && fl[0] > 0 && sfl > 0, "Flops");
        }
        NicsLU_Free(s);

        /* SparseHalfToSymmetricFull */
        _uint_t ap_h[4] = {0, 1, 3, 5};
        _uint_t ai_h[5] = {0, 0, 1, 1, 2};
        double ax_h[5] = {2.0, 3.0, 4.0, -1.0, 5.0};
        _uint_t aap[4], aai[10];
        double aax[10];
        CHECK(SparseHalfToSymmetricFull(3, ax_h, ai_h, ap_h, aax, aai, aap, TRANSPOSE_REAL) == 0 && aap[3] == 7, "HalfToSymmetricFull");

        /* Write/Read MatrixMarket round-trip */
        _uint_t rr, cc, nz;
        _uint_t *rap, *rai; double *rax;
        CHECK(WriteMatrixMarketFile("/tmp/nicslu_rt.mtx", 3, 3, 6, ax_c, ai_c, ap_c, 0, 0, 0) == 0, "WriteMM");
        CHECK(ReadMatrixMarketFile("/tmp/nicslu_rt.mtx", &rr, &cc, &nz, NULL, NULL, NULL, NULL, NULL, NULL) == 0 && rr==3 && cc==3 && nz==6, "ReadMM pass1");
        rap = (_uint_t *)malloc(4 * sizeof(_uint_t));
        rai = (_uint_t *)malloc(6 * sizeof(_uint_t));
        rax = (double *)malloc(6 * sizeof(double));
        CHECK(ReadMatrixMarketFile("/tmp/nicslu_rt.mtx", &rr, &cc, &nz, rax, rai, rap, NULL, NULL, NULL) == 0, "ReadMM pass2");
        free(rap); free(rai); free(rax);
        remove("/tmp/nicslu_rt.mtx");
        CHECK(ReadMatrixMarketFile("/tmp/does_not_exist_999.mtx", &rr, &cc, &nz, NULL, NULL, NULL, NULL, NULL, NULL) == -14, "Missing file == -14");
    }

    /* LU Identity tests on real & complex, plus true BTF Solve/Refactor/Refine/Cond/Det on MNA (zero diagonal!) */
    {
        CSRMat m1 = gen_2d_circuit(12, 12, 0, 0);
        CSRMat m2 = gen_2d_circuit(12, 12, 0, 1);
        CSRMat m3 = gen_mna_vsources(160);
        verify_lu_identity(&m1, 0, 0);
        verify_lu_identity(&m1, 1, 0);
        verify_lu_identity(&m1, 0, 1);
        verify_lu_identity(&m1, 1, 1);
        verify_lu_identity(&m2, 0, 0);
        verify_lu_identity(&m2, 1, 1);
        for (int sc = 0; sc <= 1; ++sc)
        {
            INicsLU s = NULL; double *cfg; const double *stat;
            double *b = (double *)malloc(m3.n * sizeof(double));
            double *x = (double *)malloc(m3.n * sizeof(double));
            double res[4], cond = 0, d1 = 0, d2 = 0;
            for (_uint_t i = 0; i < m3.n; ++i) b[i] = 1.0 + 0.1 * (double)(i % 9);
            CHECK(NicsLU_Initialize(&s, &cfg, &stat, NULL) == 0, "BTF MNA init");
            cfg[5] = sc ? 1.0 : 0.0;
            CHECK(NicsLU_Analyze(s, m3.n, m3.ax, m3.ai, m3.ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == 0, "BTF MNA analyze");
            CHECK(NicsLU_Factorize(s, m3.ax, 1) == 0, "BTF MNA factorize");
            CHECK(NicsLU_Solve(s, b, x) == 0, "BTF MNA solve");
            SparseResidual(m3.n, m3.ax, m3.ai, m3.ap, b, x, res, MATRIX_ROW_REAL);
            CHECK(res[0] < 1e-13, "BTF MNA solve RMSE < 1e-13");
            CHECK(NicsLU_ReFactorize(s, m3.ax, 1) == 0, "BTF MNA refactorize");
            CHECK(NicsLU_Solve(s, b, x) == 0, "BTF MNA refactor solve");
            SparseResidual(m3.n, m3.ax, m3.ai, m3.ap, b, x, res, MATRIX_ROW_REAL);
            CHECK(res[0] < 1e-13, "BTF MNA refactor RMSE < 1e-13");
            CHECK(NicsLU_Refine(s, m3.ax, b, x) == 0, "BTF MNA refine");
            CHECK(NicsLU_ConditionNumber(s, m3.ax, &cond) == 0 && cond > 0.0, "BTF MNA condest > 0");
            CHECK(NicsLU_Determinant(s, &d1, &d2) == 0 && fabs(d1) > 0.0, "BTF MNA det != 0");
            NicsLU_Free(s);
            free(b); free(x);
        }
        free_csr(&m1); free_csr(&m2); free_csr(&m3);
    }

    printf("Unit tests: %d passed, %d failed\n", g_pass, g_fail);
}

/* Ordering ablation on a given matrix */
static void test_ordering_ablation(const CSRMat *m)
{
    int methods[] = {0, 4, 5, 6, 7, 8, 9, 2};
    int k;
    printf("\n--- Ordering Ablation: %s (n=%u, nnz=%zu) ---\n", m->name, m->n, m->nnz);
    printf("%-6s %10s %12s %14s %10s %12s\n", "Method", "Ana(ms)", "NNZ(L+U-I)", "Flops", "Fac(ms)", "RMSE");
    for (k = 0; k < 8; ++k)
    {
        INicsLU s = NULL;
        _double_t *cfg;
        const _double_t *stat;
        _double_t *b = (_double_t *)malloc(m->n * sizeof(_double_t));
        _double_t *x = (_double_t *)malloc(m->n * sizeof(_double_t));
        double res[4];
        _uint_t i;
        for (i = 0; i < m->n; ++i) b[i] = 1.0 + 0.1 * (double)(i % 7);

        NicsLU_Initialize(&s, &cfg, &stat, NULL);
        cfg[0] = 1.0;
        cfg[3] = (double)methods[k];
        NicsLU_Analyze(s, m->n, m->ax, m->ai, m->ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL);
        NicsLU_Factorize(s, m->ax, 1);
        NicsLU_Solve(s, b, x);
        SparseResidual(m->n, m->ax, m->ai, m->ap, b, x, res, MATRIX_ROW_REAL);
        double fl = 0, sfl = 0;
        NicsLU_Flops(s, 1, &fl, &sfl);
        printf("%-6s %10.2f %12.0f %14.3e %10.3f %12.3e%s%s\n",
               ORD_NAMES[methods[k]], stat[0] * 1e3, stat[8], fl, stat[1] * 1e3, res[0],
               methods[k] == 2 ? " (picked=" : "",
               methods[k] == 2 ? ORD_NAMES[(int)stat[16]] : "");
        CHECK(res[0] < 1e-10, "ordering residual < 1e-10");
        NicsLU_Free(s);
        free(b); free(x);
    }
}

/* Head-to-head benchmark vs SuiteSparse KLU & UMFPACK */
static void benchmark_vs_baselines(const CSRMat *m)
{
    INicsLU s = NULL;
    _double_t *cfg;
    const _double_t *stat;
    _double_t *b = (_double_t *)malloc(m->n * sizeof(_double_t));
    _double_t *x = (_double_t *)malloc(m->n * sizeof(_double_t));
    double res[4], fl1 = 0, sfl = 0;
    double n_ana, n_fac1, n_ref1, n_sol1, n_fac4, n_ref4;
    double n_nnz, n_rmse;
    int ord_id;
    _uint_t i;
    int *cap, *cai; double *cax;
    double k_ana, k_fac, k_ref, k_sol, k_nnz, k_rmse;
    double u_ana, u_fac, u_sol, u_nnz, u_rmse;
    int r;

    for (i = 0; i < m->n; ++i) b[i] = 1.0 + 0.1 * (double)(i % 13);

    /* ---- Our Clean-Room C NICSLU ---- */
    NicsLU_Initialize(&s, &cfg, &stat, NULL);
    cfg[0] = 1.0;
    cfg[3] = 2.0; /* ORDERING_BEST_PARALLEL */
    cfg[13] = 0.0; /* allow explicit 4T test */
    NicsLU_CreateThreads(s, 4);
    CHECK(NicsLU_Analyze(s, m->n, m->ax, m->ai, m->ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL) == 0, "bench analyze");
    n_ana = stat[0] * 1e3;
    ord_id = (int)stat[16];

    /* 1-thread factor, refactor, solve */
    CHECK(NicsLU_Factorize(s, m->ax, 1) == 0, "bench factor 1T");
    n_fac1 = stat[1] * 1e3;
    n_nnz = stat[8];
    NicsLU_Flops(s, 1, &fl1, &sfl);
    CHECK(NicsLU_ReFactorize(s, m->ax, 1) == 0, "bench refactor 1T");
    n_ref1 = stat[1] * 1e3;
    /* Average 5 solves */
    {
        double t0 = now_sec();
        for (r = 0; r < 5; ++r) NicsLU_Solve(s, b, x);
        n_sol1 = (now_sec() - t0) * 1e3 / 5.0;
    }
    SparseResidual(m->n, m->ax, m->ai, m->ap, b, x, res, MATRIX_ROW_REAL);
    n_rmse = res[0];
    CHECK(n_rmse < 1e-10, "bench 1T RMSE < 1e-10");

    /* 4-thread factor & refactor */
    CHECK(NicsLU_Factorize(s, m->ax, 4) == 0, "bench factor 4T");
    n_fac4 = stat[1] * 1e3;
    CHECK(NicsLU_ReFactorize(s, m->ax, 4) == 0, "bench refactor 4T");
    n_ref4 = stat[1] * 1e3;
    NicsLU_Solve(s, b, x);
    SparseResidual(m->n, m->ax, m->ai, m->ap, b, x, res, MATRIX_ROW_REAL);
    CHECK(res[0] < 1e-10, "bench 4T RMSE < 1e-10");
    NicsLU_Free(s);

    /* ---- Convert to CSC for KLU & UMFPACK ---- */
    csr_to_csc(m, &cap, &cai, &cax);

    /* ---- SuiteSparse KLU ---- */
    {
        klu_common kc;
        klu_symbolic *ksym;
        klu_numeric *knum;
        double *xk = (double *)malloc(m->n * sizeof(double));
        double t0;
        klu_defaults(&kc);
        t0 = now_sec();
        ksym = klu_analyze((int)m->n, cap, cai, &kc);
        k_ana = (now_sec() - t0) * 1e3;
        t0 = now_sec();
        knum = klu_factor(cap, cai, cax, ksym, &kc);
        k_fac = (now_sec() - t0) * 1e3;
        t0 = now_sec();
        klu_refactor(cap, cai, cax, ksym, knum, &kc);
        k_ref = (now_sec() - t0) * 1e3;
        k_nnz = (double)(knum->lnz + knum->unz - (int)m->n);
        t0 = now_sec();
        for (r = 0; r < 5; ++r) { memcpy(xk, b, m->n * sizeof(double)); klu_solve(ksym, knum, (int)m->n, 1, xk, &kc); }
        k_sol = (now_sec() - t0) * 1e3 / 5.0;
        SparseResidual(m->n, m->ax, m->ai, m->ap, b, xk, res, MATRIX_ROW_REAL);
        k_rmse = res[0];
        klu_free_numeric(&knum, &kc);
        klu_free_symbolic(&ksym, &kc);
        free(xk);
    }

    /* ---- SuiteSparse UMFPACK ---- */
    {
        void *usym = NULL, *unum = NULL;
        double uinfo[UMFPACK_INFO];
        double *xu = (double *)malloc(m->n * sizeof(double));
        double t0;
        t0 = now_sec();
        umfpack_di_symbolic((int)m->n, (int)m->n, cap, cai, cax, &usym, NULL, uinfo);
        u_ana = (now_sec() - t0) * 1e3;
        t0 = now_sec();
        umfpack_di_numeric(cap, cai, cax, usym, &unum, NULL, uinfo);
        u_fac = (now_sec() - t0) * 1e3;
        u_nnz = uinfo[UMFPACK_LNZ] + uinfo[UMFPACK_UNZ] - (double)m->n;
        t0 = now_sec();
        for (r = 0; r < 5; ++r) umfpack_di_solve(UMFPACK_A, cap, cai, cax, xu, b, unum, NULL, uinfo);
        u_sol = (now_sec() - t0) * 1e3 / 5.0;
        SparseResidual(m->n, m->ax, m->ai, m->ap, b, xu, res, MATRIX_ROW_REAL);
        u_rmse = res[0];
        umfpack_di_free_numeric(&unum);
        umfpack_di_free_symbolic(&usym);
        free(xu);
    }

    printf("\n[%s] n=%u nnz=%zu (best_ord=%s, flops=%.3e)\n", m->name, m->n, m->nnz, ORD_NAMES[ord_id], fl1);
    printf("  %-14s %9s %9s %9s %9s %11s %10s\n", "Solver", "Ana(ms)", "Fac(ms)", "Ref(ms)", "Sol(ms)", "NNZ(L+U-I)", "RMSE");
    printf("  %-14s %9.2f %9.2f %9.2f %9.4f %11.0f %10.2e\n", "NICSLU-C (1T)", n_ana, n_fac1, n_ref1, n_sol1, n_nnz, n_rmse);
    printf("  %-14s %9.2f %9.2f %9.2f %9.4f %11.0f %10s\n", "NICSLU-C (4T)", n_ana, n_fac4, n_ref4, n_sol1, n_nnz, "(ok)");
    printf("  %-14s %9.2f %9.2f %9.2f %9.4f %11.0f %10.2e\n", "KLU (1T)",      k_ana, k_fac,  k_ref,  k_sol,  k_nnz, k_rmse);
    printf("  %-14s %9.2f %9.2f %9s %9.4f %11.0f %10.2e\n", "UMFPACK (1T)",  u_ana, u_fac,  "-",    u_sol,  u_nnz, u_rmse);
    printf("  --> 4T/1T factor speedup: %.2fx | refactor speedup: %.2fx | vs KLU fac: %.2fx | vs UMFPACK fac: %.2fx\n",
           n_fac1 / (n_fac4 > 1e-6 ? n_fac4 : 1e-6),
           n_fac1 / (n_ref1 > 1e-6 ? n_ref1 : 1e-6),
           k_fac  / (n_fac4 > 1e-6 ? n_fac4 : 1e-6),
           u_fac  / (n_fac4 > 1e-6 ? n_fac4 : 1e-6));

    free(cap); free(cai); free(cax);
    free(b); free(x);
}

int main(void)
{
    printf("===================================================================\n");
    printf("  NICSLU Clean-Room C Solver: Verification & Benchmark Evaluation\n");
    printf("===================================================================\n");

    run_unit_tests();

    /* Load add20.mtx */
    {
        _uint_t r, c, nz;
        CSRMat add20;
        const char *p1 = "add20.mtx";
        const char *p2 = "../../nicslu202110/demo/add20.mtx";
        const char *path = NULL;
        memset(&add20, 0, sizeof(add20));
        strcpy(add20.name, "add20");
        if (ReadMatrixMarketFile(p1, &r, &c, &nz, NULL, NULL, NULL, NULL, NULL, NULL) == 0) path = p1;
        else if (ReadMatrixMarketFile(p2, &r, &c, &nz, NULL, NULL, NULL, NULL, NULL, NULL) == 0) path = p2;
        if (path)
        {
            add20.n = r;
            add20.nnz = nz;
            add20.ap = (_uint_t *)malloc((r + 1) * sizeof(_uint_t));
            add20.ai = (_uint_t *)malloc(nz * sizeof(_uint_t));
            add20.ax = (_double_t *)malloc(nz * sizeof(_double_t));
            ReadMatrixMarketFile(path, &r, &c, &nz, add20.ax, add20.ai, add20.ap, NULL, NULL, NULL);
            verify_lu_identity(&add20, 0, 0);
            verify_lu_identity(&add20, 1, 0);
            test_ordering_ablation(&add20);
            benchmark_vs_baselines(&add20);
            free_csr(&add20);
        }
        else
        {
            fprintf(stderr, "WARNING: add20.mtx not found!\n");
        }
    }

    printf("\n=== 2. Ordering Ablation on Synthetic Circuit Matrices ===\n");
    {
        CSRMat g = gen_2d_circuit(60, 60, 0, 0);
        CSRMat mv = gen_mna_vsources(4000);
        test_ordering_ablation(&g);
        test_ordering_ablation(&mv);
        free_csr(&g);
        free_csr(&mv);
    }

    printf("\n=== 3. Head-to-Head Benchmark vs SuiteSparse KLU & UMFPACK ===\n");
    {
        CSRMat mats[6];
        mats[0] = gen_2d_circuit(60, 60, 0, 0);     /* 3,600 */
        mats[1] = gen_2d_circuit(120, 120, 0, 0);   /* 14,400 */
        mats[2] = gen_2d_circuit(200, 200, 0, 0);   /* 40,000 */
        mats[3] = gen_2d_circuit(80, 80, 1, 0);     /* 6,400 with dense power rail */
        mats[4] = gen_3d_circuit(16, 16, 16);       /* 4,096 3D mesh */
        mats[5] = gen_mna_vsources(4000);           /* 4,500 MNA with zero diagonals */
        int i;
        for (i = 0; i < 6; ++i)
        {
            benchmark_vs_baselines(&mats[i]);
            free_csr(&mats[i]);
        }
    }

    printf("\n===================================================================\n");
    printf("  TOTAL CHECKS: %d passed, %d failed\n", g_pass, g_fail);
    printf("===================================================================\n");
    return g_fail == 0 ? 0 : 1;
}
