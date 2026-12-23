#ifndef SS_MM_LOADER_H
#define SS_MM_LOADER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <math.h>

typedef struct SSMat {
    char name[64];
    char cat[32];
    char diff[16];
    int n;
    size_t nnz;
    int is_cplx;
    int *ap;
    int *ai;
    double *ax;
} SSMat;

typedef struct MMTrip {
    int r, c;
    double vr, vi;
} MMTrip;

static int mmtrip_cmp(const void *a, const void *b) {
    const MMTrip *x = (const MMTrip *)a, *y = (const MMTrip *)b;
    if (x->r != y->r) return (x->r < y->r) ? -1 : 1;
    if (x->c != y->c) return (x->c < y->c) ? -1 : 1;
    return 0;
}

static void ss_free_mat(SSMat *m) {
    free(m->ap); free(m->ai); free(m->ax);
    memset(m, 0, sizeof(*m));
}

static int ss_load_mtx(const char *path, const char *name, const char *cat, const char *diff, SSMat *m) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    char line[1024];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return -1; }
    /* Parse banner: %%MatrixMarket matrix coordinate/array real/complex/integer/pattern general/symmetric/skew-symmetric/hermitian */
    int is_cplx = 0, is_pat = 0, is_arr = 0;
    int sym_mode = 0; /* 0=general, 1=sym, 2=skew, 3=herm */
    for (char *p = line; *p; ++p) if (*p >= 'A' && *p <= 'Z') *p += 32;
    if (strstr(line, "complex")) is_cplx = 1;
    if (strstr(line, "pattern")) is_pat = 1;
    if (strstr(line, "array")) is_arr = 1;
    if (strstr(line, "skew-symmetric")) sym_mode = 2;
    else if (strstr(line, "hermitian")) sym_mode = 3;
    else if (strstr(line, "symmetric")) sym_mode = 1;
    if (is_arr) { fprintf(stderr, "Array format unsupported: %s\n", path); fclose(fp); return -2; }

    while (fgets(line, sizeof(line), fp)) {
        if (line[0] != '%') break;
    }
    int rows = 0, cols = 0;
    size_t nz = 0;
    if (sscanf(line, "%d %d %zu", &rows, &cols, &nz) != 3 || rows != cols || rows <= 0) {
        fprintf(stderr, "Bad MM header in %s: %s\n", path, line);
        fclose(fp);
        return -3;
    }
    size_t cap = nz * (sym_mode ? 2 : 1) + 1;
    MMTrip *tr = (MMTrip *)malloc(cap * sizeof(MMTrip));
    if (!tr) { fclose(fp); return -4; }
    size_t k = 0;
    for (size_t i = 0; i < nz; ++i) {
        int r = 0, c = 0;
        double vr = 1.0, vi = 0.0;
        if (is_cplx) {
            if (fscanf(fp, "%d %d %lf %lf", &r, &c, &vr, &vi) != 4) break;
        } else if (is_pat) {
            if (fscanf(fp, "%d %d", &r, &c) != 2) break;
            vr = 1.0;
        } else {
            if (fscanf(fp, "%d %d %lf", &r, &c, &vr) != 3) break;
        }
        r--; c--;
        if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
        tr[k].r = r; tr[k].c = c; tr[k].vr = vr; tr[k].vi = vi; k++;
        if (sym_mode && r != c) {
            tr[k].r = c; tr[k].c = r;
            if (sym_mode == 1) { tr[k].vr = vr; tr[k].vi = vi; }
            else if (sym_mode == 2) { tr[k].vr = -vr; tr[k].vi = -vi; }
            else { tr[k].vr = vr; tr[k].vi = -vi; }
            k++;
        }
    }
    fclose(fp);
    /* Sort by (r, c) and merge duplicates */
    qsort(tr, k, sizeof(MMTrip), mmtrip_cmp);
    size_t u = 0;
    for (size_t i = 0; i < k; ++i) {
        if (u > 0 && tr[u - 1].r == tr[i].r && tr[u - 1].c == tr[i].c) {
            tr[u - 1].vr += tr[i].vr;
            tr[u - 1].vi += tr[i].vi;
        } else {
            tr[u++] = tr[i];
        }
    }
    /* Drop explicit zeros? Keep structure unless duplicate canceled to exact 0 only if matrix expects it; keep nonzero */
    size_t nnz = 0;
    for (size_t i = 0; i < u; ++i) {
        if (tr[i].vr != 0.0 || tr[i].vi != 0.0) tr[nnz++] = tr[i];
    }

    memset(m, 0, sizeof(*m));
    strncpy(m->name, name, sizeof(m->name) - 1);
    strncpy(m->cat, cat, sizeof(m->cat) - 1);
    strncpy(m->diff, diff, sizeof(m->diff) - 1);
    m->n = rows; m->nnz = nnz; m->is_cplx = is_cplx;
    m->ap = (int *)calloc((size_t)rows + 1, sizeof(int));
    m->ai = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    m->ax = (double *)malloc((nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(double));
    for (size_t i = 0; i < nnz; ++i) m->ap[tr[i].r + 1]++;
    for (int r = 0; r < rows; ++r) m->ap[r + 1] += m->ap[r];
    for (size_t i = 0; i < nnz; ++i) {
        m->ai[i] = tr[i].c;
        if (is_cplx) { m->ax[2 * i] = tr[i].vr; m->ax[2 * i + 1] = tr[i].vi; }
        else m->ax[i] = tr[i].vr;
    }
    free(tr);
    return 0;
}

static double ss_calc_rel_res(const SSMat *m, const double *b, const double *x) {
    double r2 = 0.0, b2 = 0.0;
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = -b[r];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += m->ax[p] * x[m->ai[p]];
            r2 += s * s;
            b2 += b[r] * b[r];
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = -b[2 * r], si = -b[2 * r + 1];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = m->ax[2 * p], ai = m->ax[2 * p + 1];
                double xr = x[2 * c], xi = x[2 * c + 1];
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }
            r2 += sr * sr + si * si;
            b2 += b[2 * r] * b[2 * r] + b[2 * r + 1] * b[2 * r + 1];
        }
    }
    return (b2 > 0.0) ? sqrt(r2 / b2) : sqrt(r2);
}

static double ss_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ss_make_rhs(const SSMat *m, double *b) {
    /* Deterministic RHS b = A * x_true where x_true[j] = 1 + 0.1*(j%11) - 0.05*(j%7) */
    size_t esz = m->is_cplx ? 2 : 1;
    double *xt = (double *)malloc((size_t)m->n * esz * sizeof(double));
    for (int j = 0; j < m->n; ++j) {
        if (m->is_cplx) {
            xt[2 * j] = 1.0 + 0.1 * (j % 11);
            xt[2 * j + 1] = -0.5 + 0.1 * (j % 7);
        } else {
            xt[j] = 1.0 + 0.1 * (j % 11) - 0.05 * (j % 7);
        }
    }
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += m->ax[p] * xt[m->ai[p]];
            b[r] = s;
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = 0.0, si = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = m->ax[2 * p], ai = m->ax[2 * p + 1];
                sr += ar * xt[2 * c] - ai * xt[2 * c + 1];
                si += ar * xt[2 * c + 1] + ai * xt[2 * c];
            }
            b[2 * r] = sr; b[2 * r + 1] = si;
        }
    }
    free(xt);
}

#endif
