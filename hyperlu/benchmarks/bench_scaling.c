/*
 * Strong-scaling benchmark runner for HyperLU.
 *
 * Measures Factorize, ReFactorize, and Solve wall-clock time (minimum over
 * repeated runs) across explicit thread counts (default: 1,2,3,4) with
 * automatic serial/parallel dispatch disabled (cfg[13] = 0.0).
 *
 * Usage:
 *   ./bench_scaling <list_file> [threads_csv]
 * Example:
 *   ./bench_scaling data/dev.list 1,2,3,4
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "nicslu.h"
#include "mm_loader.h"

static const char *const ORD_NAMES[] = {
    "NAT", "USR", "BP", "BS", "AMD", "AMM", "AMO1", "AMO2", "AMO3", "AMDF", "ND"
};

static int parse_threads(const char *spec, int *out, int max_out) {
    int cnt = 0;
    const char *p = spec;
    while (*p && cnt < max_out) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 256) out[cnt++] = (int)v;
        p = end;
        if (*p == ',') p++;
    }
    return cnt;
}

static void run_one(const SSMat *m, const int *tlist, int nt) {
    size_t esz = m->is_cplx ? 2 : 1;
    double *b = (double *)malloc((size_t)m->n * esz * sizeof(double));
    double *x = (double *)malloc((size_t)m->n * esz * sizeof(double));
    ss_make_rhs(m, b);
    memset(x, 0, (size_t)m->n * esz * sizeof(double));

    _uint_t *ap = (_uint_t *)malloc(((size_t)m->n + 1) * sizeof(_uint_t));
    _uint_t *ai = (_uint_t *)malloc(m->nnz * sizeof(_uint_t));
    for (int i = 0; i <= m->n; ++i) ap[i] = (_uint_t)m->ap[i];
    for (size_t i = 0; i < m->nnz; ++i) ai[i] = (_uint_t)m->ai[i];

    int max_t = 1;
    for (int i = 0; i < nt; ++i) if (tlist[i] > max_t) max_t = tlist[i];

    INicsLU s = NULL;
    double *cfg = NULL;
    const double *stat = NULL;
    int ret = NicsLU_Initialize(&s, &cfg, &stat, NULL);
    if (ret != 0) goto done;

    cfg[0]  = 1.0;
    cfg[3]  = 2.0; /* ORDERING_BEST_PARALLEL */
    cfg[13] = 0.0; /* Disable auto serial/parallel override to measure true scaling */

    ret = NicsLU_Analyze(s, (_uint_t)m->n, m->ax, ai, ap,
                         m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                         NULL, NULL, NULL, NULL);
    if (ret != 0) {
        fprintf(stderr, "[bench_scaling] Analyze failed on %s: %d\n", m->name, ret);
        goto destroy;
    }

    int ord_id = (int)stat[16];
    const char *ord = (ord_id >= 0 && ord_id <= 10) ? ORD_NAMES[ord_id] : "UNK";
    double flops = stat[3];
    int reps  = (m->nnz > 1000000 || flops > 1e10) ? 2 : (flops > 1e8 ? 3 : 5);
    int sreps = (m->nnz > 500000) ? 5 : 20;

    ret = NicsLU_CreateThreads(s, max_t);
    if (ret != 0) {
        fprintf(stderr, "[bench_scaling] CreateThreads(%d) failed on %s: %d\n", max_t, m->name, ret);
        goto destroy;
    }

    /* Warm up once at T=1 so any one-time fallback/plan setup is outside timed loops */
    NicsLU_Factorize(s, m->ax, 1);

    for (int ti = 0; ti < nt; ++ti) {
        int T = tlist[ti];
        double f_ms = 1e9, r_ms = 1e9, sol_ms = 1e9;
        int err = 0;

        for (int r = 0; r < reps; ++r) {
            double t0 = ss_now_sec();
            ret = NicsLU_Factorize(s, m->ax, T);
            double dt = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) { err = ret; f_ms = -1; break; }
            if (dt < f_ms) f_ms = dt;
        }
        if (!err) {
            for (int r = 0; r < reps; ++r) {
                double t0 = ss_now_sec();
                ret = NicsLU_ReFactorize(s, m->ax, T);
                double dt = (ss_now_sec() - t0) * 1e3;
                if (ret != 0) { r_ms = -1; break; }
                if (dt < r_ms) r_ms = dt;
            }
        }
        double relres = 1e9;
        if (!err) {
            int rpt = (flops > 1e10) ? 1 : 3;
            for (int r = 0; r < rpt; ++r) {
                double t0 = ss_now_sec();
                for (int k = 0; k < sreps; ++k) NicsLU_Solve(s, b, x);
                double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
                if (dt < sol_ms) sol_ms = dt;
            }
            relres = ss_calc_rel_res(m, b, x);
        }

        printf("SCALE,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%.3f,%.3f,%.4f,%.0f,%.0f,%.3e,%s\n",
               m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz, ord,
               (int)stat[17], T, f_ms, r_ms, sol_ms, stat[8], flops, relres,
               err ? "FAIL" : "OK");
        fflush(stdout);
    }

destroy:
    NicsLU_Free(s);
done:
    free(ap); free(ai); free(b); free(x);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <list_file> [threads_csv=1,2,3,4]\n", argv[0]);
        return 1;
    }
    int tlist[16];
    const char *tspec = (argc >= 3) ? argv[2] : "1,2,3,4";
    int nt = parse_threads(tspec, tlist, 16);
    if (nt <= 0) { fprintf(stderr, "Invalid threads spec: %s\n", tspec); return 1; }

    FILE *fp = fopen(argv[1], "r");
    if (!fp) { fprintf(stderr, "Cannot open list %s\n", argv[1]); return 1; }

    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            run_one(&m, tlist, nt);
            ss_free_mat(&m);
        } else {
            fprintf(stderr, "[bench_scaling] Failed to load %s\n", path);
        }
    }
    fclose(fp);
    return 0;
}
