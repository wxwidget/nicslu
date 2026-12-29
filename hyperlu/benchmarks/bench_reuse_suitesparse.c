#define _POSIX_C_SOURCE 200809L
/*
 * Repeated-reuse & coefficient-perturbation benchmark runner for SuiteSparse
 * KLU and UMFPACK using the exact same deterministic perturbation model and
 * 27-column REUSE CSV schema as bench_reuse.c.
 *
 * Usage:
 *   ./bench_reuse_suitesparse <KLU|UMFPACK> <list_file> [--steps 20]
 *       [--scenarios pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0]
 *       [--delta 0.02] [--budget 2500]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <suitesparse/klu.h>
#include <suitesparse/umfpack.h>
#include "mm_loader.h"

#define DEFAULT_SCENARIOS "pt1@0.20,nnz32@0.20,loc:0.01,loc:0.05,rand:0.05,full:1.0"
#define MAX_SCENARIOS 32

static void emit_err_row(const char *solver, const SSMat *m, const char *ord,
                         const SSReuseScenario *sc, double ana_ms, double f0_ms,
                         const char *status) {
    double frac = (sc->mode == SS_PERTURB_NNZ)
                  ? ((m->nnz > 0) ? (double)((sc->count < m->nnz) ? sc->count : m->nnz) / (double)m->nnz : 0.0)
                  : sc->frac;
    printf("REUSE,%s,%s,%s,%s,%d,%d,%zu,%s,0,1,%s,%s,%.6g,%.6g,0,0,0,%.3f,%.3f,-1,-1,-1,-1,0,1e9,%s\n",
           solver, m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
           ord, sc->label, ss_perturb_mode_name(sc->mode),
           frac, sc->delta, ana_ms, f0_ms, status);
    fflush(stdout);
}

static void run_klu_reuse(const SSMat *m, const int *cp, const int *ci, const int *csr2csc,
                          int steps_req, const SSReuseScenario *scens, int nsc, double budget_ms) {
    size_t esz = m->is_cplx ? 2 : 1;
    size_t n_val = (m->nnz ? m->nnz : 1) * esz;
    size_t n_rhs = ((size_t)m->n ? (size_t)m->n : 1) * esz;

    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *cx_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)(steps_req > 0 ? steps_req : 1) * sizeof(double));
    SSReuseScratch scr;
    memset(&scr, 0, sizeof(scr));

    if (!ax_cur || !cx_cur || !b || !x || !rf_times || ss_reuse_scratch_init(&scr, m->n) != 0) {
        for (int si = 0; si < nsc; ++si)
            emit_err_row("KLU", m, "AMD", &scens[si], -1.0, -1.0, "OOM");
        goto cleanup_buf;
    }

    klu_common Common;
    klu_defaults(&Common);
    double t0 = ss_now_sec();
    klu_symbolic *Sym = klu_analyze(m->n, (int *)cp, (int *)ci, &Common);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (!Sym || Common.status != KLU_OK) {
        if (Sym) klu_free_symbolic(&Sym, &Common);
        for (int si = 0; si < nsc; ++si)
            emit_err_row("KLU", m, "AMD", &scens[si], ana_ms, -1.0, "ANA_ERR");
        goto cleanup_buf;
    }

    for (int si = 0; si < nsc; ++si) {
        const SSReuseScenario *sc = &scens[si];
        double frac_out = (sc->mode == SS_PERTURB_NNZ)
                          ? ((m->nnz > 0) ? (double)((sc->count < m->nnz) ? sc->count : m->nnz) / (double)m->nnz : 0.0)
                          : sc->frac;

        memcpy(ax_cur, m->ax, n_val * sizeof(double));
        ss_apply_csr_to_csc(m, ax_cur, csr2csc, cx_cur);
        ss_make_rhs_ax(m, ax_cur, 0, b);

        Common.status = KLU_OK;
        t0 = ss_now_sec();
        klu_numeric *Num = m->is_cplx
                           ? klu_z_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common)
                           : klu_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common);
        double f0_ms = (ss_now_sec() - t0) * 1e3;
        if (!Num || Common.status != KLU_OK) {
            if (Num) {
                if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
                else klu_free_numeric(&Num, &Common);
            }
            emit_err_row("KLU", m, "AMD", sc, ana_ms, -1.0, "FAIL");
            continue;
        }

        memcpy(x, b, n_rhs * sizeof(double));
        int ok = m->is_cplx
                 ? klu_z_solve(Sym, Num, m->n, 1, x, &Common)
                 : klu_solve(Sym, Num, m->n, 1, x, &Common);
        if (!ok || Common.status != KLU_OK) {
            if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
            else klu_free_numeric(&Num, &Common);
            emit_err_row("KLU", m, "AMD", sc, ana_ms, f0_ms, "FAIL");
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
            ss_apply_csr_to_csc(m, ax_cur, csr2csc, cx_cur);
            ss_make_rhs_ax(m, ax_cur, step, b);

            int did_fb = 0;
            Common.status = KLU_OK;
            double ts = ss_now_sec();
            ok = m->is_cplx
                 ? klu_z_refactor((int *)cp, (int *)ci, cx_cur, Sym, Num, &Common)
                 : klu_refactor((int *)cp, (int *)ci, cx_cur, Sym, Num, &Common);
            double dt_rf = (ss_now_sec() - ts) * 1e3;

            /* KLU may return 1 even when Common.status == KLU_SINGULAR */
            if (!ok || Common.status != KLU_OK) {
                ts = ss_now_sec();
                if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
                else klu_free_numeric(&Num, &Common);
                Common.status = KLU_OK;
                Num = m->is_cplx
                      ? klu_z_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common)
                      : klu_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common);
                dt_rf += (ss_now_sec() - ts) * 1e3;
                did_fb = 1;
                fallbacks++;
                if (!Num || Common.status != KLU_OK) { failed = 1; break; }
            }

            ts = ss_now_sec();
            memcpy(x, b, n_rhs * sizeof(double));
            ok = m->is_cplx
                 ? klu_z_solve(Sym, Num, m->n, 1, x, &Common)
                 : klu_solve(Sym, Num, m->n, 1, x, &Common);
            double dt_sol = (ss_now_sec() - ts) * 1e3;
            if (!ok || Common.status != KLU_OK) { failed = 1; break; }

            double res = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(res)) res = 1e9;
            if (!(res < 1e-8) && !did_fb) {
                ts = ss_now_sec();
                if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
                else klu_free_numeric(&Num, &Common);
                Common.status = KLU_OK;
                Num = m->is_cplx
                      ? klu_z_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common)
                      : klu_factor((int *)cp, (int *)ci, cx_cur, Sym, &Common);
                dt_rf += (ss_now_sec() - ts) * 1e3;
                fallbacks++;
                if (!Num || Common.status != KLU_OK) { failed = 1; break; }

                ts = ss_now_sec();
                memcpy(x, b, n_rhs * sizeof(double));
                ok = m->is_cplx
                     ? klu_z_solve(Sym, Num, m->n, 1, x, &Common)
                     : klu_solve(Sym, Num, m->n, 1, x, &Common);
                dt_sol += (ss_now_sec() - ts) * 1e3;
                if (!ok || Common.status != KLU_OK) { failed = 1; break; }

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

        if (Num) {
            if (m->is_cplx) klu_z_free_numeric(&Num, &Common);
            else klu_free_numeric(&Num, &Common);
        }

        if (failed || steps_done == 0) {
            printf("REUSE,KLU,%s,%s,%s,%d,%d,%zu,AMD,0,1,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,-1,-1,-1,-1,%d,%.3e,FAIL\n",
                   m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
                   sc->label, ss_perturb_mode_name(sc->mode),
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
            printf("REUSE,KLU,%s,%s,%s,%d,%d,%zu,AMD,0,1,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,%d,%.3e,%s\n",
                   m->name, m->cat, m->diff, m->is_cplx, m->n, m->nnz,
                   sc->label, ss_perturb_mode_name(sc->mode),
                   frac_out, sc->delta, steps_done,
                   chg_row_sum / (double)steps_done,
                   chg_nnz_sum / (double)steps_done,
                   ana_ms, f0_ms, rf_avg, rf_p50, sol_avg, total_ms,
                   fallbacks, max_relres, status);
        }
        fflush(stdout);
    }

    klu_free_symbolic(&Sym, &Common);
cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(rf_times);
    free(x);
    free(b);
    free(cx_cur);
    free(ax_cur);
}

static void run_umfpack_reuse(const SSMat *m, const int *cp, const int *ci, const int *csr2csc,
                              int steps_req, const SSReuseScenario *scens, int nsc, double budget_ms) {
    int n = m->n;
    size_t nnz = m->nnz;
    size_t esz = m->is_cplx ? 2 : 1;
    size_t n_val = (nnz ? nnz : 1) * esz;
    size_t n_rhs = ((size_t)n ? (size_t)n : 1) * esz;

    double *ax_cur = (double *)malloc(n_val * sizeof(double));
    double *cx_cur = (double *)malloc(n_val * sizeof(double));
    double *b = (double *)malloc(n_rhs * sizeof(double));
    double *x = (double *)malloc(n_rhs * sizeof(double));
    double *rf_times = (double *)malloc((size_t)(steps_req > 0 ? steps_req : 1) * sizeof(double));
    double *cx_re = NULL, *cx_im = NULL, *b_re = NULL, *b_im = NULL, *x_re = NULL, *x_im = NULL;
    SSReuseScratch scr;
    memset(&scr, 0, sizeof(scr));

    if (!ax_cur || !cx_cur || !b || !x || !rf_times || ss_reuse_scratch_init(&scr, n) != 0) {
        for (int si = 0; si < nsc; ++si)
            emit_err_row("UMFPACK", m, "UMF", &scens[si], -1.0, -1.0, "OOM");
        goto cleanup_buf;
    }

    if (m->is_cplx) {
        size_t nnz_cap = nnz ? nnz : 1;
        size_t n_cap = (size_t)n ? (size_t)n : 1;
        cx_re = (double *)malloc(nnz_cap * sizeof(double));
        cx_im = (double *)malloc(nnz_cap * sizeof(double));
        b_re = (double *)malloc(n_cap * sizeof(double));
        b_im = (double *)malloc(n_cap * sizeof(double));
        x_re = (double *)malloc(n_cap * sizeof(double));
        x_im = (double *)malloc(n_cap * sizeof(double));
        if (!cx_re || !cx_im || !b_re || !b_im || !x_re || !x_im) {
            for (int si = 0; si < nsc; ++si)
                emit_err_row("UMFPACK", m, "UMF", &scens[si], -1.0, -1.0, "OOM");
            goto cleanup_buf;
        }
    }

    double Control[UMFPACK_CONTROL], Info[UMFPACK_INFO];
    if (m->is_cplx) umfpack_zi_defaults(Control);
    else umfpack_di_defaults(Control);

    memcpy(ax_cur, m->ax, n_val * sizeof(double));
    ss_apply_csr_to_csc(m, ax_cur, csr2csc, cx_cur);
    if (m->is_cplx) {
        for (size_t i = 0; i < nnz; ++i) {
            cx_re[i] = cx_cur[2 * i];
            cx_im[i] = cx_cur[2 * i + 1];
        }
    }

    void *Symbolic = NULL;
    double t0 = ss_now_sec();
    int st = m->is_cplx
             ? umfpack_zi_symbolic(n, n, cp, ci, cx_re, cx_im, &Symbolic, Control, Info)
             : umfpack_di_symbolic(n, n, cp, ci, cx_cur, &Symbolic, Control, Info);
    double ana_ms = (ss_now_sec() - t0) * 1e3;
    if (st != UMFPACK_OK || !Symbolic) {
        if (Symbolic) {
            if (m->is_cplx) umfpack_zi_free_symbolic(&Symbolic);
            else umfpack_di_free_symbolic(&Symbolic);
        }
        for (int si = 0; si < nsc; ++si)
            emit_err_row("UMFPACK", m, "UMF", &scens[si], ana_ms, -1.0, "ANA_ERR");
        goto cleanup_buf;
    }

    for (int si = 0; si < nsc; ++si) {
        const SSReuseScenario *sc = &scens[si];
        double frac_out = (sc->mode == SS_PERTURB_NNZ)
                          ? ((nnz > 0) ? (double)((sc->count < nnz) ? sc->count : nnz) / (double)nnz : 0.0)
                          : sc->frac;

        memcpy(ax_cur, m->ax, n_val * sizeof(double));
        ss_apply_csr_to_csc(m, ax_cur, csr2csc, cx_cur);
        ss_make_rhs_ax(m, ax_cur, 0, b);
        if (m->is_cplx) {
            for (size_t i = 0; i < nnz; ++i) {
                cx_re[i] = cx_cur[2 * i];
                cx_im[i] = cx_cur[2 * i + 1];
            }
            for (int i = 0; i < n; ++i) {
                b_re[i] = b[2 * i];
                b_im[i] = b[2 * i + 1];
            }
        }

        void *Numeric = NULL;
        t0 = ss_now_sec();
        st = m->is_cplx
             ? umfpack_zi_numeric(cp, ci, cx_re, cx_im, Symbolic, &Numeric, Control, Info)
             : umfpack_di_numeric(cp, ci, cx_cur, Symbolic, &Numeric, Control, Info);
        double f0_ms = (ss_now_sec() - t0) * 1e3;
        if (st != UMFPACK_OK || !Numeric) {
            if (Numeric) {
                if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
                else umfpack_di_free_numeric(&Numeric);
            }
            emit_err_row("UMFPACK", m, "UMF", sc, ana_ms, -1.0, "FAIL");
            continue;
        }

        if (m->is_cplx) {
            st = umfpack_zi_solve(UMFPACK_A, cp, ci, cx_re, cx_im, x_re, x_im, b_re, b_im, Numeric, Control, Info);
            for (int i = 0; i < n; ++i) {
                x[2 * i] = x_re[i];
                x[2 * i + 1] = x_im[i];
            }
        } else {
            st = umfpack_di_solve(UMFPACK_A, cp, ci, cx_cur, x, b, Numeric, Control, Info);
        }
        if (st != UMFPACK_OK) {
            if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
            else umfpack_di_free_numeric(&Numeric);
            emit_err_row("UMFPACK", m, "UMF", sc, ana_ms, f0_ms, "FAIL");
            continue;
        }
        double res0 = ss_calc_rel_res_ax(m, ax_cur, b, x);
        if (!isfinite(res0)) res0 = 1e9;
        double max_relres = res0;

        double rf_sum = 0.0, sol_sum = 0.0;
        double chg_row_sum = 0.0, chg_nnz_sum = 0.0;
        int steps_done = 0;
        int failed = 0;
        int min_steps = (f0_ms >= 2000.0) ? 2 : ((f0_ms >= 500.0) ? 3 : 5);
        if (min_steps > steps_req) min_steps = steps_req;

        for (int step = 1; step <= steps_req; ++step) {
            size_t chg_rows = 0, chg_nnz = 0;
            ss_reuse_step_ax(m, m->ax, sc, si, step, &scr, ax_cur, &chg_rows, &chg_nnz);
            ss_apply_csr_to_csc(m, ax_cur, csr2csc, cx_cur);
            ss_make_rhs_ax(m, ax_cur, step, b);
            if (m->is_cplx) {
                for (size_t i = 0; i < nnz; ++i) {
                    cx_re[i] = cx_cur[2 * i];
                    cx_im[i] = cx_cur[2 * i + 1];
                }
                for (int i = 0; i < n; ++i) {
                    b_re[i] = b[2 * i];
                    b_im[i] = b[2 * i + 1];
                }
            }

            if (Numeric) {
                if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
                else umfpack_di_free_numeric(&Numeric);
                Numeric = NULL;
            }

            /* UMFPACK lacks a refactor API; full numeric factorization runs every step */
            double ts = ss_now_sec();
            st = m->is_cplx
                 ? umfpack_zi_numeric(cp, ci, cx_re, cx_im, Symbolic, &Numeric, Control, Info)
                 : umfpack_di_numeric(cp, ci, cx_cur, Symbolic, &Numeric, Control, Info);
            double dt_rf = (ss_now_sec() - ts) * 1e3;
            if (st != UMFPACK_OK || !Numeric) { failed = 1; break; }

            ts = ss_now_sec();
            if (m->is_cplx) {
                st = umfpack_zi_solve(UMFPACK_A, cp, ci, cx_re, cx_im, x_re, x_im, b_re, b_im, Numeric, Control, Info);
            } else {
                st = umfpack_di_solve(UMFPACK_A, cp, ci, cx_cur, x, b, Numeric, Control, Info);
            }
            double dt_sol = (ss_now_sec() - ts) * 1e3;
            if (st != UMFPACK_OK) { failed = 1; break; }
            if (m->is_cplx) {
                for (int i = 0; i < n; ++i) {
                    x[2 * i] = x_re[i];
                    x[2 * i + 1] = x_im[i];
                }
            }

            double res = ss_calc_rel_res_ax(m, ax_cur, b, x);
            if (!isfinite(res)) res = 1e9;
            if (res > max_relres) max_relres = res;
            rf_times[steps_done] = dt_rf;
            rf_sum += dt_rf;
            sol_sum += dt_sol;
            chg_row_sum += (n > 0) ? (100.0 * (double)chg_rows / (double)n) : 0.0;
            chg_nnz_sum += (nnz > 0) ? (100.0 * (double)chg_nnz / (double)nnz) : 0.0;
            steps_done++;

            if (budget_ms > 0.0 && steps_done >= min_steps && (rf_sum + sol_sum) >= budget_ms)
                break;
        }

        if (Numeric) {
            if (m->is_cplx) umfpack_zi_free_numeric(&Numeric);
            else umfpack_di_free_numeric(&Numeric);
        }

        if (failed || steps_done == 0) {
            printf("REUSE,UMFPACK,%s,%s,%s,%d,%d,%zu,UMF,0,1,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,-1,-1,-1,-1,0,%.3e,FAIL\n",
                   m->name, m->cat, m->diff, m->is_cplx, n, nnz,
                   sc->label, ss_perturb_mode_name(sc->mode),
                   frac_out, sc->delta, steps_done,
                   steps_done ? chg_row_sum / steps_done : 0.0,
                   steps_done ? chg_nnz_sum / steps_done : 0.0,
                   ana_ms, f0_ms, max_relres);
        } else {
            double rf_avg = rf_sum / (double)steps_done;
            double rf_p50 = ss_median_double(rf_times, steps_done);
            double sol_avg = sol_sum / (double)steps_done;
            double total_ms = ana_ms + f0_ms + rf_sum + sol_sum;
            const char *status = (max_relres < 1e-8) ? "OK" : "ACC_FAIL";
            printf("REUSE,UMFPACK,%s,%s,%s,%d,%d,%zu,UMF,0,1,%s,%s,%.6g,%.6g,%d,%.4f,%.4f,%.3f,%.3f,%.4f,%.4f,%.4f,%.3f,0,%.3e,%s\n",
                   m->name, m->cat, m->diff, m->is_cplx, n, nnz,
                   sc->label, ss_perturb_mode_name(sc->mode),
                   frac_out, sc->delta, steps_done,
                   chg_row_sum / (double)steps_done,
                   chg_nnz_sum / (double)steps_done,
                   ana_ms, f0_ms, rf_avg, rf_p50, sol_avg, total_ms,
                   max_relres, status);
        }
        fflush(stdout);
    }

    if (m->is_cplx) umfpack_zi_free_symbolic(&Symbolic);
    else umfpack_di_free_symbolic(&Symbolic);
cleanup_buf:
    ss_reuse_scratch_free(&scr);
    free(cx_re); free(cx_im); free(b_re); free(b_im); free(x_re); free(x_im);
    free(rf_times);
    free(x);
    free(b);
    free(cx_cur);
    free(ax_cur);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <KLU|UMFPACK> <list_file> [--steps 20] "
                "[--scenarios %s] [--delta 0.02] [--budget 2500]\n",
                argv[0], DEFAULT_SCENARIOS);
        return 1;
    }

    const char *solver = argv[1];
    const char *list_path = argv[2];
    int is_klu = (strcmp(solver, "KLU") == 0);
    int is_umf = (strcmp(solver, "UMFPACK") == 0);
    if (!is_klu && !is_umf) {
        fprintf(stderr, "[bench_reuse_suitesparse] Solver must be KLU or UMFPACK (got %s)\n", solver);
        return 1;
    }

    const char *scen_spec = DEFAULT_SCENARIOS;
    int steps = 20;
    double delta = 0.02;
    double budget_ms = 2500.0;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--scenarios") == 0 && i + 1 < argc) {
            scen_spec = argv[++i];
        } else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) {
            delta = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc) {
            budget_ms = strtod(argv[++i], NULL);
        } else {
            fprintf(stderr, "[bench_reuse_suitesparse] Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (steps < 1) steps = 1;
    if (delta < 0.0 || !isfinite(delta)) {
        fprintf(stderr, "[bench_reuse_suitesparse] Invalid delta: %g\n", delta);
        return 1;
    }

    SSReuseScenario scens[MAX_SCENARIOS];
    int nsc = ss_parse_scenarios(scen_spec, delta, scens, MAX_SCENARIOS);
    if (nsc <= 0) {
        fprintf(stderr, "[bench_reuse_suitesparse] Invalid scenarios spec: %s\n", scen_spec);
        return 1;
    }

    FILE *fp = fopen(list_path, "r");
    if (!fp) {
        fprintf(stderr, "[bench_reuse_suitesparse] Cannot open list %s\n", list_path);
        return 1;
    }

    char name[64], cat[32], diff[16], path[512];
    int is_c = 0;
    while (fscanf(fp, "%63s %31s %15s %d %511s", name, cat, diff, &is_c, path) == 5) {
        SSMat m;
        if (ss_load_mtx(path, name, cat, diff, &m) == 0) {
            int *cp = NULL, *ci = NULL, *csr2csc = NULL;
            if (ss_build_csr_to_csc(&m, &cp, &ci, &csr2csc) == 0) {
                if (is_klu) run_klu_reuse(&m, cp, ci, csr2csc, steps, scens, nsc, budget_ms);
                else run_umfpack_reuse(&m, cp, ci, csr2csc, steps, scens, nsc, budget_ms);
            } else {
                for (int si = 0; si < nsc; ++si)
                    emit_err_row(solver, &m, is_klu ? "AMD" : "UMF", &scens[si], -1.0, -1.0, "OOM");
            }
            free(cp); free(ci); free(csr2csc);
            ss_free_mat(&m);
        } else {
            for (int si = 0; si < nsc; ++si) {
                printf("REUSE,%s,%s,%s,%s,%d,0,0,LOADERR,0,1,%s,%s,%.6g,%.6g,0,0,0,-1,-1,-1,-1,-1,-1,0,1e9,LOADERR\n",
                       solver, name, cat, diff, is_c, scens[si].label,
                       ss_perturb_mode_name(scens[si].mode), scens[si].frac, scens[si].delta);
            }
            fflush(stdout);
        }
    }
    fclose(fp);
    return 0;
}
