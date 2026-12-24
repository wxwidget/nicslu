/*
 * Live benchmark runner for CKTSO (dynamic loading via dlopen).
 *
 * Usage:
 *   ./bench_cktso <TAG> <list_file> [path/to/libcktso.so]
 *
 * If libcktso.so path is omitted, checks $CKTSO_LIB environment variable,
 * then falls back to "libcktso.so" on the dynamic linker search path.
 * Outputs the exact same CSV schema as bench_hyperlu and bench_suitesparse.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <dlfcn.h>
#include "mm_loader.h"

typedef void *ICktsoSolver;
typedef int (*cktso_create_t)(ICktsoSolver *, int **, const long long **);
typedef int (*cktso_analyze_t)(ICktsoSolver, int, const int *, const int *, const double *, int);
typedef int (*cktso_factor_t)(ICktsoSolver, const double *, int);
typedef int (*cktso_refactor_t)(ICktsoSolver, const double *);
typedef int (*cktso_solve_t)(ICktsoSolver, const double *, double *, int, int);
typedef int (*cktso_destroy_t)(ICktsoSolver);

static cktso_create_t   c_create;
static cktso_analyze_t  c_analyze;
static cktso_factor_t   c_factor;
static cktso_refactor_t c_refactor;
static cktso_solve_t    c_solve;
static cktso_destroy_t  c_destroy;

static int load_cktso(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) {
        fprintf(stderr, "[bench_cktso] dlopen(%s) failed: %s\n", path, dlerror());
        return -1;
    }
    c_create   = (cktso_create_t)dlsym(h, "CKTSO_CreateSolver");
    c_analyze  = (cktso_analyze_t)dlsym(h, "CKTSO_Analyze");
    c_factor   = (cktso_factor_t)dlsym(h, "CKTSO_Factorize");
    c_refactor = (cktso_refactor_t)dlsym(h, "CKTSO_Refactorize");
    c_solve    = (cktso_solve_t)dlsym(h, "CKTSO_Solve");
    c_destroy  = (cktso_destroy_t)dlsym(h, "CKTSO_DestroySolver");
    if (!c_create || !c_analyze || !c_factor || !c_refactor || !c_solve || !c_destroy) {
        fprintf(stderr, "[bench_cktso] Missing required CKTSO_* symbols in %s\n", path);
        return -2;
    }
    return 0;
}

static void run_one(const SSMat *m, const char *tag) {
    size_t esz = m->is_cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)m->n * esz * sizeof(double));
    double *x = (double *)malloc((size_t)m->n * esz * sizeof(double));
    ss_make_rhs(m, b);
    memset(x, 0, (size_t)m->n * esz * sizeof(double));

    ICktsoSolver s = NULL;
    int *iparm = NULL;
    const long long *oparm = NULL;
    int ret = c_create(&s, &iparm, &oparm);
    if (ret != 0) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,ERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,init_%d\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ret);
        goto done;
    }
    iparm[0] = 1; /* 1-based / row-major CSR timing enabled */

    double t0 = ss_now_sec();
    ret = c_analyze(s, m->n, m->ap, m->ai, m->ax, m->is_cplx ? 1 : 0);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (ret != 0) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,ERR,%.3f,-1,-1,-1,-1,-1,0,0,1e9,0,ana_%d\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ana_ms, ret);
        goto destroy;
    }

    int reps = (m->nnz > 1000000) ? 2 : 5;
    int sreps = (m->nnz > 500000) ? 5 : 20;
    double f1_ms = 1e9, r1_ms = 1e9, f4_ms = 1e9, r4_ms = 1e9, sol_ms = 1e9;
    int err = 0;

    for (int r = 0; r < reps; ++r) {
        t0 = ss_now_sec();
        ret = c_factor(s, m->ax, 1);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) { err = ret; f1_ms = -1; break; }
        if (dt < f1_ms) f1_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < reps; ++r) {
            t0 = ss_now_sec();
            ret = c_refactor(s, m->ax);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) { r1_ms = -1; break; }
            if (dt < r1_ms) r1_ms = dt;
        }
    }
    for (int r = 0; r < reps; ++r) {
        t0 = ss_now_sec();
        ret = c_factor(s, m->ax, 4);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) { err = ret; f4_ms = -1; break; }
        if (dt < f4_ms) f4_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < reps; ++r) {
            t0 = ss_now_sec();
            ret = c_refactor(s, m->ax);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) { r4_ms = -1; break; }
            if (dt < r4_ms) r4_ms = dt;
        }
    }

    double nnz_lu = oparm ? (double)oparm[0] : 0.0;
    double relres = 1e9;
    if (!err) {
        for (int r = 0; r < 3; ++r) {
            t0 = ss_now_sec();
            for (int k = 0; k < sreps; ++k) c_solve(s, b, x, 0, 1);
            double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
            if (dt < sol_ms) sol_ms = dt;
        }
        relres = ss_calc_rel_res(m, b, x);
    }

    printf("CSV,%s,%s,%s,%s,%d,%d,%zu,CKTSO,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.0f,0,%.3e,0,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
           ana_ms, f1_ms, r1_ms, f4_ms, r4_ms, sol_ms, nnz_lu, relres,
           err ? "FAIL" : "OK");
    fflush(stdout);

destroy:
    c_destroy(s);
done:
    free(b); free(x);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <TAG> <list_file> [libcktso.so]\n", argv[0]);
        return 1;
    }
    const char *tag = argv[1];
    const char *libpath = (argc >= 4) ? argv[3] : getenv("CKTSO_LIB");
    if (!libpath || !*libpath) libpath = "libcktso.so";

    if (load_cktso(libpath) != 0) {
        fprintf(stderr, "Hint: pass path to libcktso.so as arg 3 or set CKTSO_LIB=/path/to/libcktso.so\n");
        return 2;
    }

    FILE *fp = fopen(argv[2], "r");
    if (!fp) { fprintf(stderr, "Cannot open list %s\n", argv[2]); return 1; }
    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            run_one(&m, tag);
            ss_free_mat(&m);
        } else {
            printf("CSV,%s,%s,%s,%s,%d,0,0,LOADERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,LOADERR\n",
                   tag, name, cat, diff, is_c);
        }
    }
    fclose(fp);
    return 0;
}
