/*
 * Live benchmark runner for NICSLU 202110 (dynamic loading via dlopen).
 *
 * Usage:
 *   ./bench_nicslu <TAG> <list_file> [path/to/libnicslu.so]
 *
 * If libnicslu.so path is omitted, checks $NICSLU_LIB environment variable,
 * then falls back to "../../nicslu202110/lib/linux_gcc/libnicslu.so".
 * Outputs the exact same CSV schema as bench_hyperlu and bench_suitesparse.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <dlfcn.h>
#include "nicslu.h"
#include "mm_loader.h"

typedef int  (*fn_init_t)(INicsLU *, double **, const double **, const char *);
typedef int  (*fn_analyze_t)(INicsLU, _uint_t, const double *, const _uint_t *, const _uint_t *, int, const _uint_t *, const _uint_t *, const double *, const double *);
typedef int  (*fn_threads_t)(INicsLU, unsigned int);
typedef int  (*fn_factor_t)(INicsLU, const double *, unsigned int);
typedef int  (*fn_refactor_t)(INicsLU, const double *, unsigned int);
typedef int  (*fn_solve_t)(INicsLU, const double *, double *);
typedef void (*fn_free_t)(INicsLU);

static fn_init_t     p_init;
static fn_analyze_t  p_analyze;
static fn_threads_t  p_threads;
static fn_factor_t   p_factor;
static fn_refactor_t p_refactor;
static fn_solve_t    p_solve;
static fn_free_t     p_free;

static const char *const ORD_NAMES[] = {
    "NAT", "USR", "BP", "BS", "AMD", "AMM", "AMO1", "AMO2", "AMO3", "AMDF", "ND"
};

static int load_nicslu(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) {
        fprintf(stderr, "[bench_nicslu] dlopen(%s) failed: %s\n", path, dlerror());
        return -1;
    }
    p_init     = (fn_init_t)dlsym(h, "NicsLU_Initialize");
    p_analyze  = (fn_analyze_t)dlsym(h, "NicsLU_Analyze");
    p_threads  = (fn_threads_t)dlsym(h, "NicsLU_CreateThreads");
    p_factor   = (fn_factor_t)dlsym(h, "NicsLU_Factorize");
    p_refactor = (fn_refactor_t)dlsym(h, "NicsLU_ReFactorize");
    p_solve    = (fn_solve_t)dlsym(h, "NicsLU_Solve");
    p_free     = (fn_free_t)dlsym(h, "NicsLU_Free");
    if (!p_init || !p_analyze || !p_threads || !p_factor || !p_refactor || !p_solve || !p_free) {
        fprintf(stderr, "[bench_nicslu] Missing required NicsLU_* symbols in %s\n", path);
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

    _uint_t *ap = (_uint_t *)malloc(((size_t)m->n + 1) * sizeof(_uint_t));
    _uint_t *ai = (_uint_t *)malloc(m->nnz * sizeof(_uint_t));
    for (int i = 0; i <= m->n; ++i) ap[i] = (_uint_t)m->ap[i];
    for (size_t i = 0; i < m->nnz; ++i) ai[i] = (_uint_t)m->ai[i];

    INicsLU s = NULL;
    double *cfg = NULL;
    const double *stat = NULL;
    int ret = p_init(&s, &cfg, &stat, NULL);
    if (ret != 0) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,ERR,-1,-1,-1,-1,-1,-1,0,0,1e9,0,init_%d\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ret);
        goto done;
    }
    cfg[0] = 1.0;
    cfg[3] = 2.0;  /* ORDERING_BEST_PARALLEL */
    cfg[13] = 1.0; /* auto serial/parallel */

    double t0 = ss_now_sec();
    ret = p_analyze(s, (_uint_t)m->n, m->ax, ai, ap,
                    m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                    NULL, NULL, NULL, NULL);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (ret != 0) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,ERR,%.3f,-1,-1,-1,-1,-1,0,0,1e9,0,ana_%d\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ana_ms, ret);
        goto destroy;
    }
    int ord_id = (int)stat[16];
    const char *ord = (ord_id >= 0 && ord_id <= 10) ? ORD_NAMES[ord_id] : "UNK";
    double flops = stat[3];
    int sn = (int)stat[12];
    int reps = (m->nnz > 1000000 || flops > 1e10) ? 2 : (flops > 1e8 ? 3 : 5);
    int sreps = (m->nnz > 500000) ? 5 : 20;

    ret = p_threads(s, 4);
    if (ret != 0) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,%s,%.3f,-1,-1,-1,-1,-1,0,%d,1e9,%.0f,thr_%d\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ord, ana_ms, sn, flops, ret);
        goto destroy;
    }

    double f1_ms = 1e9, r1_ms = 1e9, f4_ms = 1e9, r4_ms = 1e9, sol_ms = 1e9;
    int err = 0;
    for (int r = 0; r < reps; ++r) {
        t0 = ss_now_sec();
        ret = p_factor(s, m->ax, 1);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) { err = ret; f1_ms = -1; break; }
        if (dt < f1_ms) f1_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < reps; ++r) {
            t0 = ss_now_sec();
            ret = p_refactor(s, m->ax, 1);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) { r1_ms = -1; break; }
            if (dt < r1_ms) r1_ms = dt;
        }
    }
    for (int r = 0; r < reps; ++r) {
        t0 = ss_now_sec();
        ret = p_factor(s, m->ax, 4);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) { err = ret; f4_ms = -1; break; }
        if (dt < f4_ms) f4_ms = dt;
    }
    if (!err) {
        for (int r = 0; r < reps; ++r) {
            t0 = ss_now_sec();
            ret = p_refactor(s, m->ax, 4);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) { r4_ms = -1; break; }
            if (dt < r4_ms) r4_ms = dt;
        }
    }
    double nnz_lu = stat[8];
    double relres = 1e9;
    if (!err) {
        int rpt = (flops > 1e10) ? 1 : 3;
        for (int r = 0; r < rpt; ++r) {
            t0 = ss_now_sec();
            for (int k = 0; k < sreps; ++k) p_solve(s, b, x);
            double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
            if (dt < sol_ms) sol_ms = dt;
        }
        relres = ss_calc_rel_res(m, b, x);
    }
    printf("CSV,%s,%s,%s,%s,%d,%d,%zu,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.0f,%d,%.3e,%.0f,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ord,
           ana_ms, f1_ms, r1_ms, f4_ms, r4_ms, sol_ms, nnz_lu, sn, relres, flops,
           err ? "FAIL" : "OK");
    fflush(stdout);

destroy:
    p_free(s);
done:
    free(ap); free(ai); free(b); free(x);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <TAG> <list_file> [libnicslu.so]\n", argv[0]);
        return 1;
    }
    const char *tag = argv[1];
    const char *libpath = (argc >= 4) ? argv[3] : getenv("NICSLU_LIB");
    if (!libpath || !*libpath) libpath = "../../nicslu202110/lib/linux_gcc/libnicslu.so";

    if (load_nicslu(libpath) != 0) {
        fprintf(stderr, "Hint: pass path to libnicslu.so as arg 3 or set NICSLU_LIB=/path/to/libnicslu.so\n");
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
