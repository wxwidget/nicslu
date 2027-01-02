#define _POSIX_C_SOURCE 200809L
/*
 * Optional dlopen-based repeated-reuse benchmark runner for NICSLU 202110,
 * CKTSO, and HYLU using the exact same deterministic perturbation model and
 * 27-column REUSE CSV schema as bench_reuse.c.
 *
 * Usage:
 *   ./bench_reuse_dlopen <NICSLU|CKTSO|HYLU> <TAG> <list_file> <libpath> [libpath_c]
 *       [--threads 4] [--steps 20]
 *       [--scenarios pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0]
 *       [--delta 0.02] [--budget 2500] [--no-auto]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <dlfcn.h>
#include "nicslu.h"
#include "mm_loader.h"

#define DEFAULT_SCENARIOS "pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0"
#define MAX_SCENARIOS 32
#define MAX_THREADS 16

static const char *const ORD_NAMES[] = {
    "NAT", "USR", "BP", "BS", "AMD", "AMM", "AMO1", "AMO2", "AMO3", "AMDF", "ND"
};

/* --- NICSLU 202110 symbols --- */
typedef int  (*ni_init_t)(INicsLU *, double **, const double **, const char *);
typedef int  (*ni_analyze_t)(INicsLU, _uint_t, const double *, const _uint_t *, const _uint_t *, int,
                             const _uint_t *, const _uint_t *, const double *, const double *);
typedef int  (*ni_threads_t)(INicsLU, unsigned int);
typedef int  (*ni_factor_t)(INicsLU, const double *, unsigned int);
typedef int  (*ni_refactor_t)(INicsLU, const double *, unsigned int);
typedef int  (*ni_solve_t)(INicsLU, const double *, double *);
typedef void (*ni_free_t)(INicsLU);

static struct {
    ni_init_t init; ni_analyze_t analyze; ni_threads_t threads;
    ni_factor_t factor; ni_refactor_t refactor; ni_solve_t solve; ni_free_t free_s;
} ni_api;

/* --- CKTSO symbols --- */
typedef void *ICktsoSolver;
typedef int (*ck_create_t)(ICktsoSolver *, int **, const long long **);
typedef int (*ck_analyze_t)(ICktsoSolver, bool, int, const int *, const int *, const double *, int);
typedef int (*ck_factor_t)(ICktsoSolver, const double *, bool);
typedef int (*ck_refactor_t)(ICktsoSolver, const double *);
typedef int (*ck_solve_t)(ICktsoSolver, const double *, double *, bool, bool);
typedef int (*ck_destroy_t)(ICktsoSolver);

static struct {
    ck_create_t create; ck_analyze_t analyze; ck_factor_t factor;
    ck_refactor_t refactor; ck_solve_t solve; ck_destroy_t destroy;
} ck_api;

/* --- HYLU symbols --- */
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

static HyApi hy_r, hy_c;

static void emit_err_row(const char *tag, const SSMat *m, const char *ord, int path_id,
                         int threads, const SSReuseScenario *sc, double ana_ms,
                         double f0_ms, const char *status) {
    double frac = (sc->mode == SS_PERTURB_NNZ)
                  ? ((m->nnz > 0) ? (double)((sc->count < m->nnz) ? sc->count : m->nnz) / (double)m->nnz : 0.0)
                  : sc->frac;
    printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%s,%s,%.6g,%.6g,0,0,0,%.3f,%.3f,-1,-1,-1,-1,0,1e9,%s\n",
           tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
           ord, path_id, threads, sc->label, ss_perturb_mode_name(sc->mode),
           frac, sc->delta, ana_ms, f0_ms, status);
    fflush(stdout);
}

static int load_nicslu(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) { fprintf(stderr, "[bench_reuse_dlopen] dlopen(%s): %s\n", path, dlerror()); return -1; }
    ni_api.init     = (ni_init_t)dlsym(h, "NicsLU_Initialize");
    ni_api.analyze  = (ni_analyze_t)dlsym(h, "NicsLU_Analyze");
    ni_api.threads  = (ni_threads_t)dlsym(h, "NicsLU_CreateThreads");
    ni_api.factor   = (ni_factor_t)dlsym(h, "NicsLU_Factorize");
    ni_api.refactor = (ni_refactor_t)dlsym(h, "NicsLU_ReFactorize");
    ni_api.solve    = (ni_solve_t)dlsym(h, "NicsLU_Solve");
    ni_api.free_s   = (ni_free_t)dlsym(h, "NicsLU_Free");
    if (!ni_api.init || !ni_api.analyze || !ni_api.threads ||
        !ni_api.factor || !ni_api.refactor || !ni_api.solve || !ni_api.free_s) {
        fprintf(stderr, "[bench_reuse_dlopen] Missing NicsLU_* symbols in %s\n", path);
        return -2;
    }
    return 0;
}

static int load_cktso(const char *path) {
    void *h = dlopen(path, RTLD_NOW);
    if (!h) { fprintf(stderr, "[bench_reuse_dlopen] dlopen(%s): %s\n", path, dlerror()); return -1; }
    ck_api.create   = (ck_create_t)dlsym(h, "CKTSO_CreateSolver");
    ck_api.analyze  = (ck_analyze_t)dlsym(h, "CKTSO_Analyze");
    ck_api.factor   = (ck_factor_t)dlsym(h, "CKTSO_Factorize");
    ck_api.refactor = (ck_refactor_t)dlsym(h, "CKTSO_Refactorize");
    ck_api.solve    = (ck_solve_t)dlsym(h, "CKTSO_Solve");
    ck_api.destroy  = (ck_destroy_t)dlsym(h, "CKTSO_DestroySolver");
    if (!ck_api.create || !ck_api.analyze || !ck_api.factor ||
        !ck_api.refactor || !ck_api.solve || !ck_api.destroy) {
        fprintf(stderr, "[bench_reuse_dlopen] Missing CKTSO_* symbols in %s\n", path);
        return -2;
    }
    return 0;
}

static int load_hylu_api(HyApi *a, const char *path, int cplx) {
    memset(a, 0, sizeof(*a));
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "[bench_reuse_dlopen] dlopen(%s): %s\n", path, dlerror()); return -1; }
    const char *pre = cplx ? "HYLU_C_" : "HYLU_";
    char nm[64];
#define LOAD_SYM(field, type, name) do { \
    snprintf(nm, sizeof(nm), "%s%s", pre, name); \
    a->field = (type)dlsym(h, nm); \
    if (!a->field) { fprintf(stderr, "[bench_reuse_dlopen] Missing %s\n", nm); return -2; } \
} while (0)
    LOAD_SYM(create, hy_create_t, "CreateSolver");
    LOAD_SYM(destroy, hy_destroy_t, "DestroySolver");
    LOAD_SYM(analyze, hy_analyze_t, "Analyze");
    LOAD_SYM(factor, hy_factor_t, "Factorize");
    if (cplx) LOAD_SYM(solve_c, hy_solve_c_t, "Solve");
    else LOAD_SYM(solve_r, hy_solve_r_t, "Solve");
#undef LOAD_SYM
    a->ok = 1;
    return 0;
}

static int hy_solve(const HyApi *a, void *s, int cplx, const double *b, double *x) {
    return cplx ? a->solve_c(s, 0, b, x) : a->solve_r(s, false, b, x);
}

static void emit_result_row(const char *tag, const SSMat *m, const char *ord, int path_id,
                            int threads, const SSReuseScenario *sc, int steps_done,
                            double chg_row_sum, double chg_nnz_sum, double ana_ms, double f0_ms,
                            const double *rf_times, double rf_sum, double sol_sum,
                            int fallbacks, double max_relres, int failed) {
    double frac_out = (sc->mode == SS_PERTURB_NNZ)
                      ? ((m->nnz > 0) ? (double)((sc->count < m->nnz) ? sc->count : m->nnz) / (double)m->nnz : 0.0)
                      : sc->frac;
    if (failed || steps_done == 0) {
        printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,-1,-1,-1,-1,%d,%.3e,FAIL\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
               ord, path_id, threads, sc->label, ss_perturb_mode_name(sc->mode),
               frac_out, sc->delta, steps_done,
               steps_done ? chg_row_sum / (double)steps_done : 0.0,
               steps_done ? chg_nnz_sum / (double)steps_done : 0.0,
               ana_ms, f0_ms, fallbacks, max_relres);
    } else {
        double rf_avg = rf_sum / (double)steps_done;
        double rf_p50 = ss_median_double(rf_times, steps_done);
        double sol_avg = sol_sum / (double)steps_done;
        double total_ms = ana_ms + f0_ms + rf_sum + sol_sum;
        const char *status = (max_relres < 1e-8) ? "OK" : "ACC_FAIL";
        printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%d,%.3e,%s\n",
               tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
               ord, path_id, threads, sc->label, ss_perturb_mode_name(sc->mode),
               frac_out, sc->delta, steps_done,
               chg_row_sum / (double)steps_done,
               chg_nnz_sum / (double)steps_done,
               ana_ms, f0_ms, rf_avg, rf_p50, sol_avg, total_ms,
               fallbacks, max_relres, status);
    }
    fflush(stdout);
}

static void run_nicslu(const SSMat *m, const char *tag, const int *tlist, int nt,
                       int steps_req, const SSReuseScenario *scens, int nsc,
                       double budget_ms, int no_auto) {
    size_t esz = m->is_cplx ? 2 : 1;
    size_t n_val = (m->nnz ? m->nnz : 1) * esz;
    size_t n_rhs = ((size_t)m->n ? (size_t)m->n : 1) * esz;
    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)steps_req * sizeof(double));
    _uint_t *ap = (_uint_t *)malloc(((size_t)m->n + 1) * sizeof(_uint_t));
    _uint_t *ai = (_uint_t *)malloc((m->nnz ? m->nnz : 1) * sizeof(_uint_t));
    SSReuseScratch scr;
    memset(&scr, 0, sizeof(scr));

    if (!ax_cur || !b || !x || !rf_times || !ap || !ai || ss_reuse_scratch_init(&scr, m->n) != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "ERR", -1, tlist[ti], &scens[si], -1.0, -1.0, "OOM");
        goto cleanup_buf;
    }
    for (int i = 0; i <= m->n; ++i) ap[i] = (_uint_t)m->ap[i];
    for (size_t i = 0; i < m->nnz; ++i) ai[i] = (_uint_t)m->ai[i];

    int max_t = 1;
    for (int i = 0; i < nt; ++i) if (tlist[i] > max_t) max_t = tlist[i];

    INicsLU s = NULL;
    double *cfg = NULL;
    const double *stat = NULL;
    if (ni_api.init(&s, &cfg, &stat, NULL) != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "ERR", -1, tlist[ti], &scens[si], -1.0, -1.0, "INIT_ERR");
        goto cleanup_buf;
    }
    cfg[0] = 1.0;
    cfg[3] = 2.0;
    cfg[13] = no_auto ? 0.0 : 1.0;

    double t0 = ss_now_sec();
    int ret = ni_api.analyze(s, (_uint_t)m->n, m->ax, ai, ap,
                             m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                             NULL, NULL, NULL, NULL);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (ret != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "ERR", -1, tlist[ti], &scens[si], ana_ms, -1.0, "ANA_ERR");
        goto destroy;
    }
    int ord_id = (int)stat[16];
    const char *ord = (ord_id >= 0 && ord_id <= 10) ? ORD_NAMES[ord_id] : "UNK";
    if (ni_api.threads(s, (unsigned int)max_t) != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, ord, (int)stat[17], tlist[ti], &scens[si], ana_ms, -1.0, "THR_ERR");
        goto destroy;
    }

    for (int ti = 0; ti < nt; ++ti) {
        unsigned int T = (unsigned int)tlist[ti];
        for (int si = 0; si < nsc; ++si) {
            const SSReuseScenario *sc = &scens[si];
            memcpy(ax_cur, m->ax, n_val * sizeof(double));
            ss_make_rhs_ax(m, ax_cur, 0, b);

            t0 = ss_now_sec();
            ret = ni_api.factor(s, ax_cur, T);
            double f0_ms = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) {
                emit_err_row(tag, m, ord, (int)stat[17], (int)T, sc, ana_ms, -1.0, "FAIL");
                continue;
            }
            if (ni_api.solve(s, b, x) != 0) {
                emit_err_row(tag, m, ord, (int)stat[17], (int)T, sc, ana_ms, f0_ms, "FAIL");
                continue;
            }
            double max_relres = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(max_relres)) max_relres = 1e9;

            double rf_sum = 0.0, sol_sum = 0.0, chg_row_sum = 0.0, chg_nnz_sum = 0.0;
            int fallbacks = 0, steps_done = 0, failed = 0;
            int min_steps = (f0_ms >= 2000.0) ? 2 : ((f0_ms >= 500.0) ? 3 : 5);
            if (min_steps > steps_req) min_steps = steps_req;

            for (int step = 1; step <= steps_req; ++step) {
                size_t chg_rows = 0, chg_nnz = 0;
                ss_reuse_step_ax(m, m->ax, sc, si, step, &scr, ax_cur, &chg_rows, &chg_nnz);
                ss_make_rhs_ax(m, ax_cur, step, b);

                int did_fb = 0;
                double ts = ss_now_sec();
                ret = ni_api.refactor(s, ax_cur, T);
                double dt_rf = (ss_now_sec() - ts) * 1e3;
                if (ret != 0) {
                    ts = ss_now_sec();
                    ret = ni_api.factor(s, ax_cur, T);
                    dt_rf += (ss_now_sec() - ts) * 1e3;
                    did_fb = 1;
                    fallbacks++;
                    if (ret != 0) { failed = 1; break; }
                }
                ts = ss_now_sec();
                ret = ni_api.solve(s, b, x);
                double dt_sol = (ss_now_sec() - ts) * 1e3;
                if (ret != 0) { failed = 1; break; }

                double res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                if (!isfinite(res)) res = 1e9;
                if (!(res < 1e-8) && !did_fb) {
                    ts = ss_now_sec();
                    ret = ni_api.factor(s, ax_cur, T);
                    dt_rf += (ss_now_sec() - ts) * 1e3;
                    fallbacks++;
                    if (ret != 0) { failed = 1; break; }

                    ts = ss_now_sec();
                    ret = ni_api.solve(s, b, x);
                    dt_sol += (ss_now_sec() - ts) * 1e3;
                    if (ret != 0) { failed = 1; break; }

                    res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                    if (!isfinite(res)) res = 1e9;
                }
                if (res > max_relres) max_relres = res;
                rf_times[steps_done] = dt_rf;
                rf_sum += dt_rf;
                sol_sum += dt_sol;
                chg_row_sum += (m->n > 0) ? (100.0 * (double)chg_rows / (double)m->n) : 0.0;
                chg_nnz_sum += (m->nnz > 0) ? (100.0 * (double)chg_nnz / (double)m->nnz) : 0.0;
                steps_done++;
                if (budget_ms > 0.0 && steps_done >= min_steps && (rf_sum + sol_sum) >= budget_ms)
                    break;
            }
            emit_result_row(tag, m, ord, (int)stat[17], (int)T, sc, steps_done,
                            chg_row_sum, chg_nnz_sum, ana_ms, f0_ms, rf_times,
                            rf_sum, sol_sum, fallbacks, max_relres, failed);
        }
    }

destroy:
    ni_api.free_s(s);
cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(ap); free(ai); free(rf_times); free(x); free(b); free(ax_cur);
}

static void run_cktso(const SSMat *m, const char *tag, const int *tlist, int nt,
                      int steps_req, const SSReuseScenario *scens, int nsc, double budget_ms) {
    size_t esz = m->is_cplx ? 2 : 1;
    size_t n_val = (m->nnz ? m->nnz : 1) * esz;
    size_t n_rhs = ((size_t)m->n ? (size_t)m->n : 1) * esz;
    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)steps_req * sizeof(double));
    SSReuseScratch scr;
    memset(&scr, 0, sizeof(scr));

    if (!ax_cur || !b || !x || !rf_times || ss_reuse_scratch_init(&scr, m->n) != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "CKTSO", 0, tlist[ti], &scens[si], -1.0, -1.0, "OOM");
        goto cleanup_buf;
    }

    for (int ti = 0; ti < nt; ++ti) {
        int T = tlist[ti];
        ICktsoSolver s = NULL;
        int *iparm = NULL;
        const long long *oparm = NULL;
        if (ck_api.create(&s, &iparm, &oparm) != 0) {
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "CKTSO", 0, T, &scens[si], -1.0, -1.0, "INIT_ERR");
            continue;
        }
        iparm[0] = 1;

        double t0 = ss_now_sec();
        int ret = ck_api.analyze(s, m->is_cplx != 0, m->n, m->ap, m->ai, m->ax, T);
        double ana_ms = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) {
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "CKTSO", 0, T, &scens[si], ana_ms, -1.0, "ANA_ERR");
            ck_api.destroy(s);
            continue;
        }

        for (int si = 0; si < nsc; ++si) {
            const SSReuseScenario *sc = &scens[si];
            memcpy(ax_cur, m->ax, n_val * sizeof(double));
            ss_make_rhs_ax(m, ax_cur, 0, b);

            t0 = ss_now_sec();
            ret = ck_api.factor(s, ax_cur, true);
            double f0_ms = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) {
                emit_err_row(tag, m, "CKTSO", 0, T, sc, ana_ms, -1.0, "FAIL");
                continue;
            }
            if (ck_api.solve(s, b, x, false, false) != 0) {
                emit_err_row(tag, m, "CKTSO", 0, T, sc, ana_ms, f0_ms, "FAIL");
                continue;
            }
            double max_relres = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(max_relres)) max_relres = 1e9;

            double rf_sum = 0.0, sol_sum = 0.0, chg_row_sum = 0.0, chg_nnz_sum = 0.0;
            int fallbacks = 0, steps_done = 0, failed = 0;
            int min_steps = (f0_ms >= 2000.0) ? 2 : ((f0_ms >= 500.0) ? 3 : 5);
            if (min_steps > steps_req) min_steps = steps_req;

            for (int step = 1; step <= steps_req; ++step) {
                size_t chg_rows = 0, chg_nnz = 0;
                ss_reuse_step_ax(m, m->ax, sc, si, step, &scr, ax_cur, &chg_rows, &chg_nnz);
                ss_make_rhs_ax(m, ax_cur, step, b);

                int did_fb = 0;
                double ts = ss_now_sec();
                ret = ck_api.refactor(s, ax_cur);
                double dt_rf = (ss_now_sec() - ts) * 1e3;
                if (ret != 0) {
                    ts = ss_now_sec();
                    ret = ck_api.factor(s, ax_cur, false);
                    dt_rf += (ss_now_sec() - ts) * 1e3;
                    did_fb = 1;
                    fallbacks++;
                    if (ret != 0) { failed = 1; break; }
                }
                ts = ss_now_sec();
                ret = ck_api.solve(s, b, x, false, false);
                double dt_sol = (ss_now_sec() - ts) * 1e3;
                if (ret != 0) { failed = 1; break; }

                double res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                if (!isfinite(res)) res = 1e9;
                if (!(res < 1e-8) && !did_fb) {
                    ts = ss_now_sec();
                    ret = ck_api.factor(s, ax_cur, false);
                    dt_rf += (ss_now_sec() - ts) * 1e3;
                    fallbacks++;
                    if (ret != 0) { failed = 1; break; }

                    ts = ss_now_sec();
                    ret = ck_api.solve(s, b, x, false, false);
                    dt_sol += (ss_now_sec() - ts) * 1e3;
                    if (ret != 0) { failed = 1; break; }

                    res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                    if (!isfinite(res)) res = 1e9;
                }
                if (res > max_relres) max_relres = res;
                rf_times[steps_done] = dt_rf;
                rf_sum += dt_rf;
                sol_sum += dt_sol;
                chg_row_sum += (m->n > 0) ? (100.0 * (double)chg_rows / (double)m->n) : 0.0;
                chg_nnz_sum += (m->nnz > 0) ? (100.0 * (double)chg_nnz / (double)m->nnz) : 0.0;
                steps_done++;
                if (budget_ms > 0.0 && steps_done >= min_steps && (rf_sum + sol_sum) >= budget_ms)
                    break;
            }
            emit_result_row(tag, m, "CKTSO", 0, T, sc, steps_done,
                            chg_row_sum, chg_nnz_sum, ana_ms, f0_ms, rf_times,
                            rf_sum, sol_sum, fallbacks, max_relres, failed);
        }
        ck_api.destroy(s);
    }

cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(rf_times); free(x); free(b); free(ax_cur);
}

static void run_hylu(const SSMat *m, const char *tag, const int *tlist, int nt,
                     int steps_req, const SSReuseScenario *scens, int nsc, double budget_ms) {
    int cplx = m->is_cplx;
    const HyApi *a = cplx ? &hy_c : &hy_r;
    if (!a->ok) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "HYLU", 0, tlist[ti], &scens[si], -1.0, -1.0, "UNAVAIL");
        return;
    }
    size_t esz = cplx ? 2 : 1;
    size_t n_val = (m->nnz ? m->nnz : 1) * esz;
    size_t n_rhs = ((size_t)m->n ? (size_t)m->n : 1) * esz;
    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)steps_req * sizeof(double));
    SSReuseScratch scr;
    memset(&scr, 0, sizeof(scr));

    if (!ax_cur || !b || !x || !rf_times || ss_reuse_scratch_init(&scr, m->n) != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "HYLU", 0, tlist[ti], &scens[si], -1.0, -1.0, "OOM");
        goto cleanup_buf;
    }

    for (int ti = 0; ti < nt; ++ti) {
        int T = tlist[ti];
        void *s_rep = NULL;
        long long *parm = NULL;
        if (a->create(&s_rep, &parm, T) != 0) {
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "HYLU", 0, T, &scens[si], -1.0, -1.0, "INIT_ERR");
            continue;
        }
        double t0 = ss_now_sec();
        int ret = a->analyze(s_rep, true, m->n, m->ap, m->ai, m->ax, 0);
        double ana_ms = (ss_now_sec() - t0) * 1e3;
        if (ret != 0) {
            a->destroy(s_rep);
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "HYLU", 0, T, &scens[si], ana_ms, -1.0, "ANA_ERR");
            continue;
        }

        for (int si = 0; si < nsc; ++si) {
            const SSReuseScenario *sc = &scens[si];
            memcpy(ax_cur, m->ax, n_val * sizeof(double));
            ss_make_rhs_ax(m, ax_cur, 0, b);

            t0 = ss_now_sec();
            ret = a->factor(s_rep, ax_cur);
            double f0_ms = (ss_now_sec() - t0) * 1e3;
            if (ret != 0) {
                emit_err_row(tag, m, "HYLU", 0, T, sc, ana_ms, -1.0, "FAIL");
                continue;
            }
            if (hy_solve(a, s_rep, cplx, b, x) != 0) {
                emit_err_row(tag, m, "HYLU", 0, T, sc, ana_ms, f0_ms, "FAIL");
                continue;
            }
            double max_relres = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(max_relres)) max_relres = 1e9;

            double rf_sum = 0.0, sol_sum = 0.0, chg_row_sum = 0.0, chg_nnz_sum = 0.0;
            int fallbacks = 0, steps_done = 0, failed = 0;
            int min_steps = (f0_ms >= 2000.0) ? 2 : ((f0_ms >= 500.0) ? 3 : 5);
            if (min_steps > steps_req) min_steps = steps_req;

            for (int step = 1; step <= steps_req; ++step) {
                size_t chg_rows = 0, chg_nnz = 0;
                ss_reuse_step_ax(m, m->ax, sc, si, step, &scr, ax_cur, &chg_rows, &chg_nnz);
                ss_make_rhs_ax(m, ax_cur, step, b);

                int did_fb = 0;
                double ts = ss_now_sec();
                ret = a->factor(s_rep, ax_cur);
                double dt_rf = (ss_now_sec() - ts) * 1e3;
                double dt_sol = 0.0;
                double res = 1e9;

                if (ret == 0) {
                    ts = ss_now_sec();
                    ret = hy_solve(a, s_rep, cplx, b, x);
                    dt_sol = (ss_now_sec() - ts) * 1e3;
                    if (ret == 0) {
                        res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                        if (!isfinite(res)) res = 1e9;
                    }
                }

                if (ret != 0 || !(res < 1e-8)) {
                    /* Fallback: fresh non-repeat HYLU instance */
                    void *s_fb = NULL;
                    long long *fb_parm = NULL;
                    ts = ss_now_sec();
                    int fret = a->create(&s_fb, &fb_parm, T);
                    if (fret == 0) fret = a->analyze(s_fb, false, m->n, m->ap, m->ai, ax_cur, 0);
                    if (fret == 0) fret = a->factor(s_fb, ax_cur);
                    dt_rf += (ss_now_sec() - ts) * 1e3;
                    did_fb = 1;
                    fallbacks++;
                    if (fret != 0) {
                        if (s_fb) a->destroy(s_fb);
                        failed = 1;
                        break;
                    }
                    ts = ss_now_sec();
                    fret = hy_solve(a, s_fb, cplx, b, x);
                    dt_sol += (ss_now_sec() - ts) * 1e3;
                    a->destroy(s_fb);
                    if (fret != 0) { failed = 1; break; }
                    res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                    if (!isfinite(res)) res = 1e9;
                }
                (void)did_fb;
                if (res > max_relres) max_relres = res;
                rf_times[steps_done] = dt_rf;
                rf_sum += dt_rf;
                sol_sum += dt_sol;
                chg_row_sum += (m->n > 0) ? (100.0 * (double)chg_rows / (double)m->n) : 0.0;
                chg_nnz_sum += (m->nnz > 0) ? (100.0 * (double)chg_nnz / (double)m->nnz) : 0.0;
                steps_done++;
                if (budget_ms > 0.0 && steps_done >= min_steps && (rf_sum + sol_sum) >= budget_ms)
                    break;
            }
            emit_result_row(tag, m, "HYLU", 0, T, sc, steps_done,
                            chg_row_sum, chg_nnz_sum, ana_ms, f0_ms, rf_times,
                            rf_sum, sol_sum, fallbacks, max_relres, failed);
        }
        a->destroy(s_rep);
    }

cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(rf_times); free(x); free(b); free(ax_cur);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr,
                "Usage: %s <NICSLU|CKTSO|HYLU> <TAG> <list_file> <libpath> [libpath_c] "
                "[--threads 4] [--steps 20] [--scenarios %s] [--delta 0.02] [--budget 2500] [--no-auto]\n",
                argv[0], DEFAULT_SCENARIOS);
        return 1;
    }

    const char *kind = argv[1];
    const char *tag = argv[2];
    const char *list_path = argv[3];
    const char *libpath = argv[4];
    const char *libpath_c = NULL;
    int argi = 5;
    if (argi < argc && argv[argi][0] != '-') {
        libpath_c = argv[argi++];
    }

    const char *threads_spec = "4";
    const char *scen_spec = DEFAULT_SCENARIOS;
    int steps = 20;
    double delta = 0.02;
    double budget_ms = 2500.0;
    int no_auto = 0;

    for (; argi < argc; ++argi) {
        if (strcmp(argv[argi], "--threads") == 0 && argi + 1 < argc) {
            threads_spec = argv[++argi];
        } else if (strcmp(argv[argi], "--steps") == 0 && argi + 1 < argc) {
            steps = atoi(argv[++argi]);
        } else if (strcmp(argv[argi], "--scenarios") == 0 && argi + 1 < argc) {
            scen_spec = argv[++argi];
        } else if (strcmp(argv[argi], "--delta") == 0 && argi + 1 < argc) {
            delta = strtod(argv[++argi], NULL);
        } else if (strcmp(argv[argi], "--budget") == 0 && argi + 1 < argc) {
            budget_ms = strtod(argv[++argi], NULL);
        } else if (strcmp(argv[argi], "--no-auto") == 0) {
            no_auto = 1;
        } else {
            fprintf(stderr, "[bench_reuse_dlopen] Unknown argument: %s\n", argv[argi]);
            return 1;
        }
    }

    if (steps < 1) steps = 1;
    if (delta < 0.0 || !isfinite(delta)) {
        fprintf(stderr, "[bench_reuse_dlopen] Invalid delta: %g\n", delta);
        return 1;
    }

    int tlist[MAX_THREADS];
    int nt = ss_parse_threads(threads_spec, tlist, MAX_THREADS);
    if (nt <= 0) {
        fprintf(stderr, "[bench_reuse_dlopen] Invalid threads spec: %s\n", threads_spec);
        return 1;
    }
    SSReuseScenario scens[MAX_SCENARIOS];
    int nsc = ss_parse_scenarios(scen_spec, delta, scens, MAX_SCENARIOS);
    if (nsc <= 0) {
        fprintf(stderr, "[bench_reuse_dlopen] Invalid scenarios spec: %s\n", scen_spec);
        return 1;
    }

    int is_ni = (strcmp(kind, "NICSLU") == 0);
    int is_ck = (strcmp(kind, "CKTSO") == 0);
    int is_hy = (strcmp(kind, "HYLU") == 0);
    if (!is_ni && !is_ck && !is_hy) {
        fprintf(stderr, "[bench_reuse_dlopen] Unknown kind: %s\n", kind);
        return 1;
    }

    if (is_ni && load_nicslu(libpath) != 0) return 2;
    if (is_ck && load_cktso(libpath) != 0) return 2;
    if (is_hy) {
        if (load_hylu_api(&hy_r, libpath, 0) != 0) return 2;
        if (libpath_c && *libpath_c && load_hylu_api(&hy_c, libpath_c, 1) != 0)
            fprintf(stderr, "[bench_reuse_dlopen] complex HYLU unavailable; complex matrices will fail\n");
    }

    FILE *fp = fopen(list_path, "r");
    if (!fp) {
        fprintf(stderr, "[bench_reuse_dlopen] Cannot open list %s\n", list_path);
        return 1;
    }

    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            if (is_ni) run_nicslu(&m, tag, tlist, nt, steps, scens, nsc, budget_ms, no_auto);
            else if (is_ck) run_cktso(&m, tag, tlist, nt, steps, scens, nsc, budget_ms);
            else run_hylu(&m, tag, tlist, nt, steps, scens, nsc, budget_ms);
            ss_free_mat(&m);
        } else {
            for (int ti = 0; ti < nt; ++ti) {
                for (int si = 0; si < nsc; ++si) {
                    printf("REUSE,%s,%s,%s,%s,%d,0,0,LOADERR,-1,%d,%s,%s,%.6g,%.6g,0,0,0,-1,-1,-1,-1,-1,-1,0,1e9,LOADERR\n",
                           tag, name, cat, diff, is_c, tlist[ti], scens[si].label,
                           ss_perturb_mode_name(scens[si].mode), scens[si].frac, scens[si].delta);
                }
            }
            fflush(stdout);
        }
    }
    fclose(fp);
    return 0;
}
