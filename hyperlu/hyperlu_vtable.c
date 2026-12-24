/*
 * nicslu_vtable.c
 *
 * Pure-C Itanium C++ ABI vtable matching `struct _INicsLU` in nicslu.h
 * so native C++ callers like demo2.cpp work directly against libnicslu.so
 * without needing any C++ code inside the solver library.
 */

#include "hyperlu_internal.h"

/* Slot order MUST match `struct _INicsLU` in nicslu.h verbatim! */
static int vt_Free(INicsLU self)
{ return NicsLU_Free(self); }

static int vt_Analyze(INicsLU self, _uint_t n, const _double_t ax[], const _uint_t ai[],
                      const _uint_t ap[], _matrix_type_t mtype, _uint_t rp[], _uint_t cp[],
                      _double_t rs[], _double_t cs[])
{ return NicsLU_Analyze(self, n, ax, ai, ap, mtype, rp, cp, rs, cs); }

static int vt_CreateThreads(INicsLU self, int threads)
{ return NicsLU_CreateThreads(self, threads); }

static int vt_SetThreadSchedule(INicsLU self, _thread_sched_t op, const int param[])
{ return NicsLU_SetThreadSchedule(self, op, param); }

static int vt_DestroyThreads(INicsLU self)
{ return NicsLU_DestroyThreads(self); }

static int vt_Factorize(INicsLU self, const _double_t ax[], int threads)
{ return NicsLU_Factorize(self, ax, threads); }

static int vt_ReFactorize(INicsLU self, const _double_t ax[], int threads)
{ return NicsLU_ReFactorize(self, ax, threads); }

static int vt_Solve(INicsLU self, _double_t b[], _double_t x[])
{ return NicsLU_Solve(self, b, x); }

static int vt_Refine(INicsLU self, const _double_t ax[], const _double_t b[], _double_t x[])
{ return NicsLU_Refine(self, ax, b, x); }

static int vt_Flops(INicsLU self, int threads, _double_t fflops[], _double_t *sflops)
{ return NicsLU_Flops(self, threads, fflops, sflops); }

static int vt_MemoryTraffic(INicsLU self, _double_t *fcomm, _double_t *scomm)
{ return NicsLU_MemoryTraffic(self, fcomm, scomm); }

static int vt_GetFactors(INicsLU self, _double_t lx[], _uint_t li[], _size_t lp[],
                         _double_t ux[], _uint_t ui[], _size_t up[], _bool_t sort,
                         _uint_t rp[], _uint_t cp[], _double_t rs[], _double_t cs[])
{ return NicsLU_GetFactors(self, lx, li, lp, ux, ui, up, sort, rp, cp, rs, cs); }

static int vt_ConditionNumber(INicsLU self, const _double_t ax[], _double_t *cond)
{ return NicsLU_ConditionNumber(self, ax, cond); }

static int vt_MemoryUsage(INicsLU self, _size_t *memuse)
{ return NicsLU_MemoryUsage(self, memuse); }

static int vt_Performance(INicsLU self, int tsync, int threads, _double_t perf[4])
{ return NicsLU_Performance(self, tsync, threads, perf); }

static int vt_Determinant(INicsLU self, _double_t *det_coef, _double_t *det_expn)
{ return NicsLU_Determinant(self, det_coef, det_expn); }

static int vt_DrawFactors(INicsLU self, const char file[], int size)
{ return NicsLU_DrawFactors(self, file, size); }

static int vt_FactorizeMatrix(INicsLU self, const _double_t ax[], int threads)
{ return NicsLU_FactorizeMatrix(self, ax, threads); }

static int vt_SolveAndRefine(INicsLU self, const _double_t ax[], const _double_t b[], _double_t x[])
{ return NicsLU_SolveAndRefine(self, ax, b, x); }

/* Complete Itanium C++ ABI vtable (offset-to-top, typeinfo, then virtual slots) */
typedef struct NicsCppVtableBlock
{
    void *offset_to_top;
    void *typeinfo;
    void *slots[19];
} NicsCppVtableBlock;

static const NicsCppVtableBlock g_vtable_block = {
    NULL,
    NULL,
    {
        (void *)vt_Free,
        (void *)vt_Analyze,
        (void *)vt_CreateThreads,
        (void *)vt_SetThreadSchedule,
        (void *)vt_DestroyThreads,
        (void *)vt_Factorize,
        (void *)vt_ReFactorize,
        (void *)vt_Solve,
        (void *)vt_Refine,
        (void *)vt_Flops,
        (void *)vt_MemoryTraffic,
        (void *)vt_GetFactors,
        (void *)vt_ConditionNumber,
        (void *)vt_MemoryUsage,
        (void *)vt_Performance,
        (void *)vt_Determinant,
        (void *)vt_DrawFactors,
        (void *)vt_FactorizeMatrix,
        (void *)vt_SolveAndRefine
    }
};

const void *nics_get_cpp_vtable(void)
{
    /* vptr points to slots[0], directly after offset_to_top and typeinfo */
    return (const void *)&g_vtable_block.slots[0];
}
