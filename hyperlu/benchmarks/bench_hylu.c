/*
 * Live benchmark runner for HYLU (X. Chen, arXiv:2509.07690; dynamic loading via dlopen).
 *
 * Usage:
 *   ./bench_hylu <TAG> <list_file> [path/to/libhylu.so] [path/to/libhylu_c.so]
 *
 * Library paths default to $HYLU_LIB / $HYLU_C_LIB, then "libhylu.so" / "libhylu_c.so".
 * HYLU binaries are fetched by download_baselines.sh (not redistributed here).
 *
 * Timing mapping onto the common CSV schema (same as bench_cktso):
 *   ANA   : HYLU_Analyze(repeat=false) on the 4-thread instance
 *   F1/F4 : min HYLU_Factorize on a repeat=false instance (1 / 4 threads)
 *   R1/R4 : min HYLU_Factorize on a repeat=true instance (HYLU's re-factorization mode;
 *           HYLU has no separate refactorize entry point)
 *   SOL   : HYLU_Solve on the 4-thread repeat=true instance (includes HYLU's automatic
 *           iterative refinement when it decides to run it; default parameters)
 * HYLU threads are fixed at instance creation, so 4 instances are created per matrix.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <time.h>
#include <dlfcn.h>
#include "mm_loader.h"

typedef int (*hy_create_t)(void **, long long **, int);
typedef int (*hy_destroy_t)(void *);
typedef int (*hy_analyze_t)(void *, bool, int, const int *, const int *, const double *, char);
typedef int (*hy_factor_t)(void *, const double *);
typedef int (*hy_solve_r_t)(void *, bool, const double *, double *);
typedef int (*hy_solve_c_t)(void *, char, const double *, double *);

typedef struct {
    hy_create_t create; hy_destroy_t destroy; hy_analyze_t analyze; hy_factor_t factor;
    hy_solve_r_t solve_r; hy_solve_c_t solve_c; int ok;
} HyApi;

static HyApi api_r, api_c;

static int load_api(HyApi *a, const char *path, int cplx) {
    memset(a, 0, sizeof(*a));
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "[bench_hylu] dlopen(%s) failed: %s\n", path, dlerror()); return -1; }
    const char *pre = cplx ? "HYLU_C_" : "HYLU_";
    char nm[64];
#define SYM(field, type, name) do { snprintf(nm, sizeof nm, "%s%s", pre, name); \
        a->field = (type)dlsym(h, nm); if (!a->field) { fprintf(stderr, "[bench_hylu] missing %s\n", nm); return -2; } } while (0)
    SYM(create, hy_create_t, "CreateSolver");
    SYM(destroy, hy_destroy_t, "DestroySolver");
    SYM(analyze, hy_analyze_t, "Analyze");
    SYM(factor, hy_factor_t, "Factorize");
    if (cplx) SYM(solve_c, hy_solve_c_t, "Solve"); else SYM(solve_r, hy_solve_r_t, "Solve");
#undef SYM
    a->ok = 1;
    return 0;
}

static int do_solve(const HyApi *a, void *s, int cplx, const double *b, double *x) {
    return cplx ? a->solve_c(s, 0, b, x) : a->solve_r(s, false, b, x);
}

/* Creates instance, analyzes; returns 0 on success. */
static int setup(const HyApi *a, const SSMat *m, int threads, bool repeat, void **s,
                 long long **parm, double *ana_ms) {
    *s = NULL; *parm = NULL;
    int ret = a->create(s, parm, threads);
    if (ret != 0) return 1000 + (-ret);
    double t0 = ss_now_sec();
    ret = a->analyze(*s, repeat, m->n, m->ap, m->ai, m->ax, 0);
    if (ana_ms) *ana_ms = (ss_now_sec() - t0) * 1e3;
    return ret;
}

static double time_factor(const HyApi *a, void *s, const SSMat *m, int reps, int *err) {
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        double t0 = ss_now_sec();
        int ret = a->factor(s, m->ax);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) { *err = ret; return -1; }
        if (dt < best) best = dt;
    }
    return best;
}

static void run_one(const SSMat *m, const char *tag) {
    const int cplx = m->is_cplx;
    const HyApi *a = cplx ? &api_c : &api_r;
    if (!a->ok) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,HYLU,-1,-1,-1,-1,-1,-1,0,0,1e9,0,FAIL\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz);
        fflush(stdout);
        return;
    }
    size_t esz = cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)m->n * esz * sizeof(double));
    double *x = (double *)calloc((size_t)m->n * esz, sizeof(double));
    ss_make_rhs(m, b);

    int reps = (m->nnz > 1000000) ? 2 : 5;
    int sreps = (m->nnz > 500000) ? 5 : 20;
    double ana_ms = -1, f1 = -1, r1 = -1, f4 = -1, r4 = -1, sol = 1e9, nnz_lu = 0, flops = 0;
    double relres = 1e9;
    long long sn = 0;
    int err = 0;
    void *s; long long *parm;

    /* 1 thread, one-time mode */
    int ret = setup(a, m, 1, false, &s, &parm, NULL);
    if (ret == 0) f1 = time_factor(a, s, m, reps, &err); else err = ret;
    if (s) a->destroy(s);
    /* 1 thread, repeat mode */
    if (!err) {
        ret = setup(a, m, 1, true, &s, &parm, NULL);
        if (ret == 0) r1 = time_factor(a, s, m, reps, &err); else err = ret;
        if (s) a->destroy(s);
    }
    /* 4 threads, one-time mode (ANA measured here) */
    if (!err) {
        ret = setup(a, m, 4, false, &s, &parm, &ana_ms);
        if (ret == 0) f4 = time_factor(a, s, m, reps, &err); else err = ret;
        if (s) a->destroy(s);
    }
    /* 4 threads, repeat mode: R4 + solve */
    if (!err) {
        ret = setup(a, m, 4, true, &s, &parm, NULL);
        if (ret == 0) r4 = time_factor(a, s, m, reps, &err); else err = ret;
        if (!err) {
            nnz_lu = (double)parm[17] + (double)parm[18];
            flops = (double)parm[19];
            sn = parm[9];
            for (int r = 0; r < 3; ++r) {
                double t0 = ss_now_sec();
                for (int k = 0; k < sreps; ++k) do_solve(a, s, cplx, b, x);
                double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
                if (dt < sol) sol = dt;
            }
            relres = ss_calc_rel_res(m, b, x);
        }
        if (s) a->destroy(s);
    }
    if (err) sol = -1;
    if (!err && !(relres < 1e-6)) err = -100; /* treat inaccurate solves as failures */

    printf("CSV,%s,%s,%s,%s,%d,%d,%zu,HYLU,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.0f,%lld,%.3e,%.0f,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
           ana_ms, f1, r1, f4, r4, sol, nnz_lu, sn, relres, flops, err ? "FAIL" : "OK");
    if (err) fprintf(stderr, "[bench_hylu] %s: error %d\n", m->name, err);
    fflush(stdout);
    free(b); free(x);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <TAG> <list_file> [libhylu.so] [libhylu_c.so]\n", argv[0]);
        return 1;
    }
    const char *tag = argv[1];
    const char *lr = (argc >= 4) ? argv[3] : getenv("HYLU_LIB");
    const char *lc = (argc >= 5) ? argv[4] : getenv("HYLU_C_LIB");
    if (!lr || !*lr) lr = "libhylu.so";
    if (!lc || !*lc) lc = "libhylu_c.so";
    if (load_api(&api_r, lr, 0) != 0) {
        fprintf(stderr, "Hint: run download_baselines.sh and set HYLU_LIB=/path/to/libhylu.so\n");
        return 2;
    }
    if (load_api(&api_c, lc, 1) != 0)
        fprintf(stderr, "[bench_hylu] complex library unavailable; complex matrices will FAIL\n");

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
