#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <suitesparse/klu.h>
#include <suitesparse/umfpack.h>
#include "mm_loader.h"

/* Build CSC (cp, ci, cx) from CSR (ap, ai, ax) for KLU & UMFPACK */
static void csr_to_csc(const SSMat *m, int **out_cp, int **out_ci, double **out_cx) {
    int n = m->n;
    size_t nnz = m->nnz;
    int *cp = (int *)calloc((size_t)n + 1, sizeof(int));
    int *ci = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    double *cx = (double *)malloc((nnz ? nnz : 1) * (m->is_cplx ? 2 : 1) * sizeof(double));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    for (int r = 0; r < n; ++r)
        for (int p = m->ap[r]; p < m->ap[r + 1]; ++p)
            cp[m->ai[p] + 1]++;
    for (int c = 0; c < n; ++c) { cp[c + 1] += cp[c]; cur[c] = cp[c]; }
    for (int r = 0; r < n; ++r) {
        for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
            int c = m->ai[p];
            int dst = cur[c]++;
            ci[dst] = r;
            if (m->is_cplx) {
                cx[2 * dst]     = m->ax[2 * p];
                cx[2 * dst + 1] = m->ax[2 * p + 1];
            } else {
                cx[dst] = m->ax[p];
            }
        }
    }
    free(cur);
    *out_cp = cp; *out_ci = ci; *out_cx = cx;
}

static void run_klu(const SSMat *m, const int *cp, const int *ci, const double *cx) {
    int n = m->n;
    size_t esz = m->is_cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)n * esz * sizeof(double));
    double *x = (double *)malloc((size_t)n * esz * sizeof(double));
    ss_make_rhs(m, b);

    klu_common Common;
    klu_defaults(&Common);
    double t0 = ss_now_sec();
    klu_symbolic *Sym = klu_analyze(n, (int *)cp, (int *)ci, &Common);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (!Sym) {
        printf("CSV,KLU,%s,%s,%s,%d,%d,%zu,AMD,%.3f,-1,-1,-1,-1,-1,0,0,1e9,0,ERR\n",
               m->name, m->cat, m->diff, m->is_cplx, n, m->nnz, ana_ms);
        free(b); free(x); return;
    }

    int reps = (m->nnz > 1000000) ? 2 : (m->nnz > 100000 ? 3 : 5);
    int sreps = (m->nnz > 500000) ? 5 : 20;
    double f1_ms = 1e9, r1_ms = 1e9, sol_ms = 1e9;
    klu_numeric *Num = NULL;
    int err = 0;

    for (int r = 0; r < reps; ++r) {
        if (Num) {
            if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
            else klu_free_numeric(&Num, &Common);
        }
        t0 = ss_now_sec();
        Num = m->is_cplx ? klu_z_factor((int *)cp, (int *)ci, (double *)cx, Sym, &Common)
                         : klu_factor((int *)cp, (int *)ci, (double *)cx, Sym, &Common);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (!Num) { err = 1; f1_ms = -1; break; }
        if (dt < f1_ms) f1_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < reps; ++r) {
            t0 = ss_now_sec();
            int ok = m->is_cplx ? klu_z_refactor((int *)cp, (int *)ci, (double *)cx, Sym, Num, &Common)
                                : klu_refactor((int *)cp, (int *)ci, (double *)cx, Sym, Num, &Common);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (!ok) { r1_ms = -1; break; }
            if (dt < r1_ms) r1_ms = dt;
        }
        for (int r = 0; r < 3; ++r) {
            t0 = ss_now_sec();
            for (int k = 0; k < sreps; ++k) {
                memcpy(x, b, (size_t)n * esz * sizeof(double));
                if (m->is_cplx) klu_z_solve(Sym, Num, n, 1, x, &Common);
                else klu_solve(Sym, Num, n, 1, x, &Common);
            }
            double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
            if (dt < sol_ms) sol_ms = dt;
        }
    }
    double nnz_lu = Num ? (double)(Num->lnz + Num->unz + Num->nzoff - n) : 0.0;
    double relres = err ? 1e9 : ss_calc_rel_res(m, b, x);
    printf("CSV,KLU,%s,%s,%s,%d,%d,%zu,AMD,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.0f,0,%.3e,0,%s\n",
           m->name, m->cat, m->diff, m->is_cplx, n, m->nnz, ana_ms, f1_ms, r1_ms, f1_ms, r1_ms,
           sol_ms, nnz_lu, relres, err ? "FAIL" : "OK");
    fflush(stdout);

    if (Num) {
        if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
        else klu_free_numeric(&Num, &Common);
    }
    klu_free_symbolic(&Sym, &Common);
    free(b); free(x);
}

static void run_umfpack(const SSMat *m, const int *cp, const int *ci, const double *cx) {
    int n = m->n;
    size_t esz = m->is_cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)n * esz * sizeof(double));
    double *x = (double *)malloc((size_t)n * esz * sizeof(double));
    double *cx_re = NULL, *cx_im = NULL, *b_re = NULL, *b_im = NULL, *x_re = NULL, *x_im = NULL;
    ss_make_rhs(m, b);
    if (m->is_cplx) {
        cx_re = (double *)malloc(m->nnz * sizeof(double));
        cx_im = (double *)malloc(m->nnz * sizeof(double));
        b_re = (double *)malloc((size_t)n * sizeof(double));
        b_im = (double *)malloc((size_t)n * sizeof(double));
        x_re = (double *)malloc((size_t)n * sizeof(double));
        x_im = (double *)malloc((size_t)n * sizeof(double));
        for (size_t i = 0; i < m->nnz; ++i) { cx_re[i] = cx[2 * i]; cx_im[i] = cx[2 * i + 1]; }
        for (int i = 0; i < n; ++i) { b_re[i] = b[2 * i]; b_im[i] = b[2 * i + 1]; }
    }

    double Control[UMFPACK_CONTROL], Info[UMFPACK_INFO];
    umfpack_di_defaults(Control);
    void *Symbolic = NULL, *Numeric = NULL;
    double t0 = ss_now_sec();
    int st = m->is_cplx ? umfpack_zi_symbolic(n, n, cp, ci, cx_re, cx_im, &Symbolic, Control, Info)
                        : umfpack_di_symbolic(n, n, cp, ci, cx, &Symbolic, Control, Info);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (st != UMFPACK_OK) {
        printf("CSV,UMFPACK,%s,%s,%s,%d,%d,%zu,UMF,%.3f,-1,-1,-1,-1,-1,0,0,1e9,0,ERR\n",
               m->name, m->cat, m->diff, m->is_cplx, n, m->nnz, ana_ms);
        goto cleanup;
    }

    int reps = (m->nnz > 1000000) ? 2 : (m->nnz > 100000 ? 3 : 5);
    int sreps = (m->nnz > 500000) ? 5 : 20;
    double f1_ms = 1e9, sol_ms = 1e9;
    int err = 0;
    for (int r = 0; r < reps; ++r) {
        if (Numeric) {
            if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
            else umfpack_di_free_numeric(&Numeric);
        }
        t0 = ss_now_sec();
        st = m->is_cplx ? umfpack_zi_numeric(cp, ci, cx_re, cx_im, Symbolic, &Numeric, Control, Info)
                        : umfpack_di_numeric(cp, ci, cx, Symbolic, &Numeric, Control, Info);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (st != UMFPACK_OK) { err = 1; f1_ms = -1; break; }
        if (dt < f1_ms) f1_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < 3; ++r) {
            t0 = ss_now_sec();
            for (int k = 0; k < sreps; ++k) {
                if (m->is_cplx) umfpack_zi_solve(UMFPACK_A, cp, ci, cx_re, cx_im, x_re, x_im, b_re, b_im, Numeric, Control, Info);
                else umfpack_di_solve(UMFPACK_A, cp, ci, cx, x, b, Numeric, Control, Info);
            }
            double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
            if (dt < sol_ms) sol_ms = dt;
        }
        if (m->is_cplx) {
            for (int i = 0; i < n; ++i) { x[2 * i] = x_re[i]; x[2 * i + 1] = x_im[i]; }
        }
    }
    double nnz_lu = Info[UMFPACK_LNZ] + Info[UMFPACK_UNZ] - n;
    double relres = err ? 1e9 : ss_calc_rel_res(m, b, x);
    printf("CSV,UMFPACK,%s,%s,%s,%d,%d,%zu,UMF,%.3f,%.3f,-1,%.3f,-1,%.4f,%.0f,0,%.3e,0,%s\n",
           m->name, m->cat, m->diff, m->is_cplx, n, m->nnz, ana_ms, f1_ms, f1_ms,
           sol_ms, nnz_lu, relres, err ? "FAIL" : "OK");
    fflush(stdout);

cleanup:
    if (Numeric) {
        if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
        else umfpack_di_free_numeric(&Numeric);
    }
    if (Symbolic) {
        if (m->is_cplx) umfpack_zi_free_symbolic(&Symbolic);
        else umfpack_di_free_symbolic(&Symbolic);
    }
    free(b); free(x); free(cx_re); free(cx_im); free(b_re); free(b_im); free(x_re); free(x_im);
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <KLU|UMFPACK> <list_file>\n", argv[0]); return 1; }
    const char *solver = argv[1];
    FILE *fp = fopen(argv[2], "r");
    if (!fp) { fprintf(stderr, "Cannot open list %s\n", argv[2]); return 1; }
    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            int *cp = NULL, *ci = NULL; double *cx = NULL;
            csr_to_csc(&m, &cp, &ci, &cx);
            if (strcmp(solver, "KLU") == 0) run_klu(&m, cp, ci, cx);
            else run_umfpack(&m, cp, ci, cx);
            free(cp); free(ci); free(cx);
            ss_free_mat(&m);
        }
    }
    fclose(fp);
    return 0;
}
