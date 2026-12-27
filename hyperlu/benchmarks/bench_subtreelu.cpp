/*
 * Live benchmark runner for SubtreeLU (J. Cheng, Y. Zhang, W. Yu, ICCAD 2025).
 *
 * Usage:
 *   ./bench_subtreelu <TAG> <list_file>
 *
 * Links against libsubtree_lu.so fetched by download_baselines.sh (not redistributed here).
 * SubtreeLU is real-valued only: complex matrices are reported as FAIL.
 *
 * Timing mapping onto the common CSV schema:
 *   ANA   : analyze() on the 4-thread instance
 *   F1/F4 : min factorize() on a 1-/4-thread instance
 *   R1/R4 : min refactorize() on the same instance
 *   SOL   : solve() on the 4-thread instance
 * Default parameters (pivot tolerance 1e-3 as in the official demo).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <ctime>
#include <time.h>
#include "mm_loader.h"
#include "subtree_lu.h"

using namespace subtree_lu;
typedef SubtreeLU<int, double> Solver;

struct Res { double ana = -1, f = -1, r = -1; int err = 0; };

static Res run_threads(const SSMat *m, int nt, int reps, Solver &s) {
    Res res;
    std::vector<int> rp(m->n), cp(m->n);
    rp[0] = -1; cp[0] = -1;
    s.parm[I_PIVTOL] = 1000; /* 1e-3, official demo default */
    double t0 = ss_now_sec();
    int ret = s.analyze(m->n, m->ap, m->ai, m->ax, nt, rp.data(), cp.data());
    res.ana = (ss_now_sec() - t0) * 1e3;
    if (ret != E_OK) { res.err = 1000 - ret; return res; }
    double bf = 1e9, br = 1e9;
    for (int k = 0; k < reps; ++k) {
        t0 = ss_now_sec();
        ret = s.factorize(m->ax);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != E_OK) { res.err = 2000 - ret; return res; }
        if (dt < bf) bf = dt;
    }
    for (int k = 0; k < reps; ++k) {
        t0 = ss_now_sec();
        ret = s.refactorize(m->ax);
        double dt = (ss_now_sec() - t0) * 1e3;
        if (ret != E_OK) { res.err = 3000 - ret; return res; }
        if (dt < br) br = dt;
    }
    res.f = bf; res.r = br;
    return res;
}

static void run_one(const SSMat *m, const char *tag) {
    if (m->is_cplx) {
        printf("CSV,%s,%s,%s,%s,%d,%d,%zu,SUBTREELU,-1,-1,-1,-1,-1,-1,0,0,1e9,0,FAIL\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz);
        fflush(stdout);
        return;
    }
    int reps = (m->nnz > 1000000) ? 2 : 5;
    int sreps = (m->nnz > 500000) ? 5 : 20;
    std::vector<double> b(m->n), x(m->n, 0.0);
    ss_make_rhs(m, b.data());

    double sol = 1e9, relres = 1e9, nnz_lu = 0, flops = 0;
    long long sn = 0;
    Res r1, r4;
    {
        Solver s1;
        r1 = run_threads(m, 1, reps, s1);
    }
    int err = r1.err;
    if (!err) {
        Solver s4;
        r4 = run_threads(m, 4, reps, s4);
        err = r4.err;
        if (!err) {
            nnz_lu = (double)s4.parm[O_LNNZ] + (double)s4.parm[O_UNNZ];
            flops = (double)s4.parm[O_FACTORIZE_FLOPS];
            sn = s4.parm[O_NSUPERNODES];
            for (int rr = 0; rr < 3; ++rr) {
                double t0 = ss_now_sec();
                for (int k = 0; k < sreps; ++k) s4.solve(b.data(), x.data());
                double dt = (ss_now_sec() - t0) * 1e3 / (double)sreps;
                if (dt < sol) sol = dt;
            }
            relres = ss_calc_rel_res(m, b.data(), x.data());
        }
    }
    if (err) sol = -1;
    if (!err && !(relres < 1e-6)) err = -100; /* inaccurate solve counted as failure */
    printf("CSV,%s,%s,%s,%s,%d,%d,%zu,SUBTREELU,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.0f,%lld,%.3e,%.0f,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
           r4.ana, r1.f, r1.r, r4.f, r4.r, sol, nnz_lu, sn, relres, flops, err ? "FAIL" : "OK");
    if (err) fprintf(stderr, "[bench_subtreelu] %s: error %d\n", m->name, err);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <TAG> <list_file>\n", argv[0]);
        return 1;
    }
    const char *tag = argv[1];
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
