#define _POSIX_C_SOURCE 200809L
/*
 * Repeated-reuse & coefficient-perturbation benchmark runner for HyperLU.
 *
 * Usage:
 *   ./bench_reuse <TAG> <list_file> [--threads 4] [--steps 20]
 *       [--scenarios pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0]
 *       [--delta 0.02] [--budget 2500] [--no-auto]
 *
 * Output CSV (27 columns):
 *   REUSE,solver,name,cat,diff,is_c,n,nnz,ord,path_id,threads,scenario,mode,
 *   frac,delta,steps,chg_row_pct,chg_nnz_pct,ana_ms,f0_ms,rf_avg_ms,rf_p50_ms,
 *   sol_avg_ms,total_ms,fallbacks,max_relres,status
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "nicslu.h"
#include "hyperlu_ext.h"
#include "mm_loader.h"

#define DEFAULT_SCENARIOS "pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0"
#define MAX_SCENARIOS 32
#define MAX_THREADS 16

static const char *const ORD_NAMES[] = {
    "NAT", "USR", "BP", "BS", "AMD", "AMM", "AMO1", "AMO2", "AMO3", "AMDF", "ND"
};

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

static void run_one(const SSMat *m, const char *tag, const int *tlist, int nt,
                    int steps_req, const SSReuseScenario *scens, int nsc,
                    double budget_ms, int no_auto, int track_solve) {
    size_t esz = m->is_cplx ? 2 : 1;
    size_t n_val = (m->nnz ? m->nnz : 1) * esz;
    size_t n_rhs = ((size_t)m->n ? (size_t)m->n : 1) * esz;

    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)(steps_req > 0 ? steps_req : 1) * sizeof(double));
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
    int ret = NicsLU_Initialize(&s, &cfg, &stat, NULL);
    if (ret != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, "ERR", -1, tlist[ti], &scens[si], -1.0, -1.0, "INIT_ERR");
        goto cleanup_buf;
    }
    cfg[0] = 1.0;
    cfg[3] = 2.0; /* ORDERING_BEST_PARALLEL */
    cfg[13] = no_auto ? 0.0 : 1.0;

    double t0 = ss_now_sec();
    ret = NicsLU_Analyze(s, (_uint_t)m->n, m->ax, ai, ap,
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
    int path_id = (int)stat[17];

    ret = NicsLU_CreateThreads(s, max_t);
    if (ret != 0) {
        for (int ti = 0; ti < nt; ++ti)
            for (int si = 0; si < nsc; ++si)
                emit_err_row(tag, m, ord, path_id, tlist[ti], &scens[si], ana_ms, -1.0, "THR_ERR");
        goto destroy;
    }

    for (int ti = 0; ti < nt; ++ti) {
        int T = tlist[ti];
        for (int si = 0; si < nsc; ++si) {
            const SSReuseScenario *sc = &scens[si];
            double frac_out = (sc->mode == SS_PERTURB_NNZ)
                              ? ((m->nnz > 0) ? (double)((sc->count < m->nnz) ? sc->count : m->nnz) / (double)m->nnz : 0.0)
                              : sc->frac;

            memcpy(ax_cur, m->ax, n_val * sizeof(double));
            ss_make_rhs_ax(m, ax_cur, 0, b);
            memset(x, 0, n_rhs * sizeof(double));
            if (track_solve) NicsLU_ReuseSolveReset(s);

            t0 = ss_now_sec();
            ret = NicsLU_Factorize(s, ax_cur, T);
            double f0_ms = (ss_now_sec() - t0) * 1e3;
            path_id = (int)stat[17];
            if (ret != 0) {
                emit_err_row(tag, m, ord, path_id, T, sc, ana_ms, -1.0, "FAIL");
                continue;
            }
            ret = NicsLU_Solve(s, b, x);
            if (ret != 0) {
                emit_err_row(tag, m, ord, path_id, T, sc, ana_ms, f0_ms, "FAIL");
                continue;
            }
            double res0 = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(res0)) res0 = 1e9;
            double max_relres = res0;

            double rf_sum = 0.0, sol_sum = 0.0;
            double chg_row_sum = 0.0, chg_nnz_sum = 0.0;
            int fallbacks = 0;
            int steps_done = 0;
            int failed = 0;
            int min_steps = (f0_ms >= 2000.0) ? 2 : ((f0_ms >= 500.0) ? 3 : 5);
            if (min_steps > steps_req) min_steps = steps_req;

            for (int step = 1; step <= steps_req; ++step) {
                size_t chg_rows = 0, chg_nnz = 0;
                ss_reuse_step_ax(m, m->ax, sc, si, step, &scr, ax_cur, &chg_rows, &chg_nnz);
                ss_make_rhs_ax(m, ax_cur, step, b);

                double dt_rf = 0.0, dt_sol = 0.0, res = 1e9;
                if (track_solve) {
                    unsigned long long h0 = 0, fb0 = 0, it0 = 0, h1 = 0, fb1 = 0, it1 = 0;
                    NicsLU_ReuseSolveStats(s, &h0, &fb0, &it0);
                    double ts = ss_now_sec();
                    ret = NicsLU_ReuseSolve(s, ax_cur, b, x, T, 1e-9);
                    double dt_step = (ss_now_sec() - ts) * 1e3;
                    if (ret != 0) { failed = 1; break; }
                    NicsLU_ReuseSolveStats(s, &h1, &fb1, &it1);
                    int did_fb = (fb1 > fb0);
                    dt_rf = did_fb ? (stat[1] * 1e3) : 0.0;
                    if (dt_rf > dt_step) dt_rf = dt_step;
                    dt_sol = dt_step - dt_rf;
                    fallbacks += (int)(fb1 - fb0);
                    res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                    if (!isfinite(res)) res = 1e9;
                } else {
                    int did_fb = 0;
                    double ts = ss_now_sec();
                    ret = NicsLU_ReFactorize(s, ax_cur, T);
                    dt_rf = (ss_now_sec() - ts) * 1e3;
                    if (ret != 0) {
                        ts = ss_now_sec();
                        ret = NicsLU_Factorize(s, ax_cur, T);
                        dt_rf += (ss_now_sec() - ts) * 1e3;
                        did_fb = 1;
                        fallbacks++;
                        if (ret != 0) { failed = 1; break; }
                    }

                    ts = ss_now_sec();
                    ret = NicsLU_Solve(s, b, x);
                    dt_sol = (ss_now_sec() - ts) * 1e3;
                    if (ret != 0) { failed = 1; break; }

                    res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                    if (!isfinite(res)) res = 1e9;
                    if (!(res < 1e-8) && !did_fb) {
                        /* Force dynamic partial pivoting (cfg[1]=0.001) on accuracy fallback */
                        cfg[23] = 0.0;
                        ts = ss_now_sec();
                        ret = NicsLU_Factorize(s, ax_cur, T);
                        dt_rf += (ss_now_sec() - ts) * 1e3;
                        cfg[23] = 1.0;
                        fallbacks++;
                        if (ret != 0) { failed = 1; break; }

                        ts = ss_now_sec();
                        ret = NicsLU_Solve(s, b, x);
                        dt_sol += (ss_now_sec() - ts) * 1e3;
                        if (ret != 0) { failed = 1; break; }

                        res = ss_calc_rel_res_ax(m, ax_cur, b, x);
                        if (!isfinite(res)) res = 1e9;
                    }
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

            path_id = (int)stat[17];
            if (failed || steps_done == 0) {
                printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,-1,-1,-1,-1,%d,%.3e,FAIL\n",
                       tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
                       ord, path_id, T, sc->label, ss_perturb_mode_name(sc->mode),
                       frac_out, sc->delta, steps_done,
                       steps_done ? chg_row_sum / steps_done : 0.0,
                       steps_done ? chg_nnz_sum / steps_done : 0.0,
                       ana_ms, f0_ms, fallbacks, max_relres);
            } else {
                double rf_avg = rf_sum / (double)steps_done;
                double rf_p50 = ss_median_double(rf_times, steps_done);
                double sol_avg = sol_sum / (double)steps_done;
                double total_ms = ana_ms + f0_ms + rf_sum + sol_sum;
                const char *status = (max_relres < 1e-8) ? "OK" : "ACC_FAIL";
                printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,%d,%d,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%d,%.3e,%s\n",
                       tag, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
                       ord, path_id, T, sc->label, ss_perturb_mode_name(sc->mode),
                       frac_out, sc->delta, steps_done,
                       chg_row_sum / (double)steps_done,
                       chg_nnz_sum / (double)steps_done,
                       ana_ms, f0_ms, rf_avg, rf_p50, sol_avg, total_ms,
                       fallbacks, max_relres, status);
            }
            fflush(stdout);

            /* Isolate scenarios: refresh handle if fallback latched static_piv_failed */
            if (fallbacks > 0 && (si + 1 < nsc || ti + 1 < nt)) {
                NicsLU_Free(s);
                s = NULL;
                if (NicsLU_Initialize(&s, &cfg, &stat, NULL) != 0) goto cleanup_buf;
                cfg[0] = 1.0;
                cfg[3] = 2.0;
                cfg[13] = no_auto ? 0.0 : 1.0;
                if (NicsLU_Analyze(s, (_uint_t)m->n, m->ax, ai, ap,
                                   m->is_cplx ? MATRIX_ROW_COMPLEX : MATRIX_ROW_REAL,
                                   NULL, NULL, NULL, NULL) != 0) goto destroy;
                if (NicsLU_CreateThreads(s, max_t) != 0) goto destroy;
            }
        }
    }

destroy:
    if (s) NicsLU_Free(s);
cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(ap);
    free(ai);
    free(rf_times);
    free(x);
    free(b);
    free(ax_cur);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <TAG> <list_file> [--threads 4] [--steps 20] "
                "[--scenarios %s] [--delta 0.02] [--budget 2500] [--no-auto] [--track factor|solve]\n",
                argv[0], DEFAULT_SCENARIOS);
        return 1;
    }

    const char *tag = argv[1];
    const char *list_path = argv[2];
    const char *threads_spec = "4";
    const char *scen_spec = DEFAULT_SCENARIOS;
    int steps = 20;
    double delta = 0.02;
    double budget_ms = 2500.0;
    int no_auto = 0;
    int track_solve = 0;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads_spec = argv[++i];
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--scenarios") == 0 && i + 1 < argc) {
            scen_spec = argv[++i];
        } else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) {
            delta = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc) {
            budget_ms = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--no-auto") == 0) {
            no_auto = 1;
        } else if (strcmp(argv[i], "--track") == 0 && i + 1 < argc) {
            const char *tr = argv[++i];
            if (strcmp(tr, "solve") == 0) track_solve = 1;
            else if (strcmp(tr, "factor") == 0) track_solve = 0;
            else {
                fprintf(stderr, "[bench_reuse] Invalid --track value: %s\n", tr);
                return 1;
            }
        } else {
            fprintf(stderr, "[bench_reuse] Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (steps < 1) steps = 1;
    if (delta < 0.0 || !isfinite(delta)) {
        fprintf(stderr, "[bench_reuse] Invalid delta: %g\n", delta);
        return 1;
    }

    int tlist[MAX_THREADS];
    int nt = ss_parse_threads(threads_spec, tlist, MAX_THREADS);
    if (nt <= 0) {
        fprintf(stderr, "[bench_reuse] Invalid threads spec: %s\n", threads_spec);
        return 1;
    }

    SSReuseScenario scens[MAX_SCENARIOS];
    int nsc = ss_parse_scenarios(scen_spec, delta, scens, MAX_SCENARIOS);
    if (nsc <= 0) {
        fprintf(stderr, "[bench_reuse] Invalid scenarios spec: %s\n", scen_spec);
        return 1;
    }

    FILE *fp = fopen(list_path, "r");
    if (!fp) {
        fprintf(stderr, "[bench_reuse] Cannot open list %s\n", list_path);
        return 1;
    }

    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            run_one(&m, tag, tlist, nt, steps, scens, nsc, budget_ms, no_auto, track_solve);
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
