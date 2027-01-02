/*
 * hyperlu_ext.h
 *
 * Opt-in HyperLU extension APIs kept separate from nicslu.h to preserve
 * 100% drop-in ABI compatibility with NICSLU 202110.
 */

#ifndef __HYPERLU_EXT_H__
#define __HYPERLU_EXT_H__

#include "nicslu.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Track B solve-only reuse API:
 * Uses a safeguarded historical solution predictor + existing LU factor
 * inside right-preconditioned IR/GMRES(m), with cost-adaptive early abort
 * and transparent fallback to NicsLU_ReFactorize/NicsLU_Factorize + NicsLU_Solve.
 *
 * Guarantees ||b - A_new * x||_2 <= tol * ||b||_2 on hit (default tol = 1e-10
 * when tol <= 0). On return, stat[1] holds refactor time (0 on hit) and
 * stat[2] holds solve/Krylov time (seconds).
 */
int NicsLU_ReuseSolve(
    INicsLU inst,
    const _double_t ax[],
    _double_t b[],
    _double_t x[],
    int threads,
    double tol);

/* Query cumulative Track B ReuseSolve statistics on handle inst. */
int NicsLU_ReuseSolveStats(
    INicsLU inst,
    unsigned long long *out_hits,
    unsigned long long *out_fallbacks,
    unsigned long long *out_iters);

/* Enable/reset Track B solution history and statistics on handle inst. */
void NicsLU_ReuseSolveReset(INicsLU inst);

#ifdef __cplusplus
}
#endif

#endif /* __HYPERLU_EXT_H__ */
