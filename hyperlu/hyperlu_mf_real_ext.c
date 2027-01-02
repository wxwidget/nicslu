/*
 * nicslu_mf_real_ext.c
 *
 * Extended Real Multifrontal Supernodal LU engine with:
 *   - Runtime-dispatched AVX-512F ZMM (8x16 DGEMM + DTRSM + DGETF2 panel + extend-add)
 *   - AVX2+FMA and portable scalar fallbacks (clean under -DNO_FMA / nofma target)
 *   - Exact symmetric chordal completion U_sym = sym_reach(L^T U U) for asymmetric matrices
 *   - Full support for BTF SCC blocks (btf_active / btf_f_ap) and MC64 / static scaling
 *   - Relaxed supernode amalgamation + top-down subtree partitioning + LPT load balance
 *   - 2-barrier parallel hybrid subtree + spine triangular solve & lazy flat CSR sync
 */

#include "hyperlu_internal.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#define NICS_RMFE_CAN_AVX512 1
static int rmfe_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

__attribute__((target("avx512f,fma")))
static inline void rmfe_dgemm_8x16_zmm(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    const double * __restrict a0 = A,           * __restrict a1 = a0 + lda;
    const double * __restrict a2 = a1 + lda,      * __restrict a3 = a2 + lda;
    const double * __restrict a4 = a3 + lda,      * __restrict a5 = a4 + lda;
    const double * __restrict a6 = a5 + lda,      * __restrict a7 = a6 + lda;
    double * __restrict c0 = C,                   * __restrict c1 = c0 + ldc;
    double * __restrict c2 = c1 + ldc,            * __restrict c3 = c2 + ldc;
    double * __restrict c4 = c3 + ldc,            * __restrict c5 = c4 + ldc;
    double * __restrict c6 = c5 + ldc,            * __restrict c7 = c6 + ldc;

    __m512d r00 = _mm512_loadu_pd(c0), r01 = _mm512_loadu_pd(c0 + 8);
    __m512d r10 = _mm512_loadu_pd(c1), r11 = _mm512_loadu_pd(c1 + 8);
    __m512d r20 = _mm512_loadu_pd(c2), r21 = _mm512_loadu_pd(c2 + 8);
    __m512d r30 = _mm512_loadu_pd(c3), r31 = _mm512_loadu_pd(c3 + 8);
    __m512d r40 = _mm512_loadu_pd(c4), r41 = _mm512_loadu_pd(c4 + 8);
    __m512d r50 = _mm512_loadu_pd(c5), r51 = _mm512_loadu_pd(c5 + 8);
    __m512d r60 = _mm512_loadu_pd(c6), r61 = _mm512_loadu_pd(c6 + 8);
    __m512d r70 = _mm512_loadu_pd(c7), r71 = _mm512_loadu_pd(c7 + 8);

    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double * __restrict bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk);
        __m512d b1 = _mm512_loadu_pd(bk + 8);
        __m512d av;

        av = _mm512_set1_pd(a0[k]); r00 = _mm512_fnmadd_pd(av, b0, r00); r01 = _mm512_fnmadd_pd(av, b1, r01);
        av = _mm512_set1_pd(a1[k]); r10 = _mm512_fnmadd_pd(av, b0, r10); r11 = _mm512_fnmadd_pd(av, b1, r11);
        av = _mm512_set1_pd(a2[k]); r20 = _mm512_fnmadd_pd(av, b0, r20); r21 = _mm512_fnmadd_pd(av, b1, r21);
        av = _mm512_set1_pd(a3[k]); r30 = _mm512_fnmadd_pd(av, b0, r30); r31 = _mm512_fnmadd_pd(av, b1, r31);
        av = _mm512_set1_pd(a4[k]); r40 = _mm512_fnmadd_pd(av, b0, r40); r41 = _mm512_fnmadd_pd(av, b1, r41);
        av = _mm512_set1_pd(a5[k]); r50 = _mm512_fnmadd_pd(av, b0, r50); r51 = _mm512_fnmadd_pd(av, b1, r51);
        av = _mm512_set1_pd(a6[k]); r60 = _mm512_fnmadd_pd(av, b0, r60); r61 = _mm512_fnmadd_pd(av, b1, r61);
        av = _mm512_set1_pd(a7[k]); r70 = _mm512_fnmadd_pd(av, b0, r70); r71 = _mm512_fnmadd_pd(av, b1, r71);
    }

    _mm512_storeu_pd(c0, r00); _mm512_storeu_pd(c0 + 8, r01);
    _mm512_storeu_pd(c1, r10); _mm512_storeu_pd(c1 + 8, r11);
    _mm512_storeu_pd(c2, r20); _mm512_storeu_pd(c2 + 8, r21);
    _mm512_storeu_pd(c3, r30); _mm512_storeu_pd(c3 + 8, r31);
    _mm512_storeu_pd(c4, r40); _mm512_storeu_pd(c4 + 8, r41);
    _mm512_storeu_pd(c5, r50); _mm512_storeu_pd(c5 + 8, r51);
    _mm512_storeu_pd(c6, r60); _mm512_storeu_pd(c6 + 8, r61);
    _mm512_storeu_pd(c7, r70); _mm512_storeu_pd(c7 + 8, r71);
}

__attribute__((target("avx512f,fma")))
static inline void rmfe_dgemm_4x16_zmm(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t klen)
{
    const double * __restrict a0 = A, * __restrict a1 = a0 + lda;
    const double * __restrict a2 = a1 + lda, * __restrict a3 = a2 + lda;
    double * __restrict c0 = C, * __restrict c1 = c0 + ldc;
    double * __restrict c2 = c1 + ldc, * __restrict c3 = c2 + ldc;
    __m512d r00 = _mm512_loadu_pd(c0), r01 = _mm512_loadu_pd(c0 + 8);
    __m512d r10 = _mm512_loadu_pd(c1), r11 = _mm512_loadu_pd(c1 + 8);
    __m512d r20 = _mm512_loadu_pd(c2), r21 = _mm512_loadu_pd(c2 + 8);
    __m512d r30 = _mm512_loadu_pd(c3), r31 = _mm512_loadu_pd(c3 + 8);
    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double * __restrict bk = B + (size_t)k * ldb;
        __m512d b0 = _mm512_loadu_pd(bk), b1 = _mm512_loadu_pd(bk + 8);
        __m512d av;
        av = _mm512_set1_pd(a0[k]); r00 = _mm512_fnmadd_pd(av, b0, r00); r01 = _mm512_fnmadd_pd(av, b1, r01);
        av = _mm512_set1_pd(a1[k]); r10 = _mm512_fnmadd_pd(av, b0, r10); r11 = _mm512_fnmadd_pd(av, b1, r11);
        av = _mm512_set1_pd(a2[k]); r20 = _mm512_fnmadd_pd(av, b0, r20); r21 = _mm512_fnmadd_pd(av, b1, r21);
        av = _mm512_set1_pd(a3[k]); r30 = _mm512_fnmadd_pd(av, b0, r30); r31 = _mm512_fnmadd_pd(av, b1, r31);
    }
    _mm512_storeu_pd(c0, r00); _mm512_storeu_pd(c0 + 8, r01);
    _mm512_storeu_pd(c1, r10); _mm512_storeu_pd(c1 + 8, r11);
    _mm512_storeu_pd(c2, r20); _mm512_storeu_pd(c2 + 8, r21);
    _mm512_storeu_pd(c3, r30); _mm512_storeu_pd(c3 + 8, r31);
}

__attribute__((target("avx512f,fma")))
static void rmfe_dgemm_sub_avx512(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    const _uint_t NC = 96U;
    _uint_t jb;
    for (jb = j0; jb < j1; jb += NC)
    {
        _uint_t je = jb + NC;
        if (je > j1) je = j1;
        _uint_t i = i0;
        for (; i + 7 < i1; i += 8)
        {
            _uint_t j = jb;
            for (; j + 15 < je; j += 16)
                rmfe_dgemm_8x16_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
            for (; j + 7 < je; j += 8)
            {
                double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                double *c4 = c3 + ldc, *c5 = c4 + ldc, *c6 = c5 + ldc, *c7 = c6 + ldc;
                __m512d r0 = _mm512_loadu_pd(c0), r1 = _mm512_loadu_pd(c1);
                __m512d r2 = _mm512_loadu_pd(c2), r3 = _mm512_loadu_pd(c3);
                __m512d r4 = _mm512_loadu_pd(c4), r5 = _mm512_loadu_pd(c5);
                __m512d r6 = _mm512_loadu_pd(c6), r7 = _mm512_loadu_pd(c7);
                const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                const double *a4 = a3 + lda, *a5 = a4 + lda, *a6 = a5 + lda, *a7 = a6 + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512d bv = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                    r0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), bv, r0);
                    r1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), bv, r1);
                    r2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), bv, r2);
                    r3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), bv, r3);
                    r4 = _mm512_fnmadd_pd(_mm512_set1_pd(a4[k]), bv, r4);
                    r5 = _mm512_fnmadd_pd(_mm512_set1_pd(a5[k]), bv, r5);
                    r6 = _mm512_fnmadd_pd(_mm512_set1_pd(a6[k]), bv, r6);
                    r7 = _mm512_fnmadd_pd(_mm512_set1_pd(a7[k]), bv, r7);
                }
                _mm512_storeu_pd(c0, r0); _mm512_storeu_pd(c1, r1);
                _mm512_storeu_pd(c2, r2); _mm512_storeu_pd(c3, r3);
                _mm512_storeu_pd(c4, r4); _mm512_storeu_pd(c5, r5);
                _mm512_storeu_pd(c6, r6); _mm512_storeu_pd(c7, r7);
            }
            for (; j < je; ++j)
            {
                double r0 = C[(size_t)i*ldc+j], r1 = C[(size_t)(i+1)*ldc+j], r2 = C[(size_t)(i+2)*ldc+j], r3 = C[(size_t)(i+3)*ldc+j];
                double r4 = C[(size_t)(i+4)*ldc+j], r5 = C[(size_t)(i+5)*ldc+j], r6 = C[(size_t)(i+6)*ldc+j], r7 = C[(size_t)(i+7)*ldc+j];
                for (_uint_t k = 0; k < klen; ++k)
                {
                    double bv = B[(size_t)k * ldb + j];
                    r0 -= A[(size_t)i*lda+k]*bv;     r1 -= A[(size_t)(i+1)*lda+k]*bv;
                    r2 -= A[(size_t)(i+2)*lda+k]*bv; r3 -= A[(size_t)(i+3)*lda+k]*bv;
                    r4 -= A[(size_t)(i+4)*lda+k]*bv; r5 -= A[(size_t)(i+5)*lda+k]*bv;
                    r6 -= A[(size_t)(i+6)*lda+k]*bv; r7 -= A[(size_t)(i+7)*lda+k]*bv;
                }
                C[(size_t)i*ldc+j]=r0; C[(size_t)(i+1)*ldc+j]=r1; C[(size_t)(i+2)*ldc+j]=r2; C[(size_t)(i+3)*ldc+j]=r3;
                C[(size_t)(i+4)*ldc+j]=r4; C[(size_t)(i+5)*ldc+j]=r5; C[(size_t)(i+6)*ldc+j]=r6; C[(size_t)(i+7)*ldc+j]=r7;
            }
        }
        for (; i + 3 < i1; i += 4)
        {
            _uint_t j = jb;
            for (; j + 15 < je; j += 16)
                rmfe_dgemm_4x16_zmm(C + (size_t)i * ldc + j, ldc, A + (size_t)i * lda, lda, B + j, ldb, klen);
            for (; j + 7 < je; j += 8)
            {
                double *c0 = C + (size_t)i * ldc + j, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
                __m512d r0 = _mm512_loadu_pd(c0), r1 = _mm512_loadu_pd(c1), r2 = _mm512_loadu_pd(c2), r3 = _mm512_loadu_pd(c3);
                const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512d bv = _mm512_loadu_pd(B + (size_t)k * ldb + j);
                    r0 = _mm512_fnmadd_pd(_mm512_set1_pd(a0[k]), bv, r0);
                    r1 = _mm512_fnmadd_pd(_mm512_set1_pd(a1[k]), bv, r1);
                    r2 = _mm512_fnmadd_pd(_mm512_set1_pd(a2[k]), bv, r2);
                    r3 = _mm512_fnmadd_pd(_mm512_set1_pd(a3[k]), bv, r3);
                }
                _mm512_storeu_pd(c0, r0); _mm512_storeu_pd(c1, r1);
                _mm512_storeu_pd(c2, r2); _mm512_storeu_pd(c3, r3);
            }
            for (; j < je; ++j)
            {
                double r0 = C[(size_t)i*ldc+j], r1 = C[(size_t)(i+1)*ldc+j], r2 = C[(size_t)(i+2)*ldc+j], r3 = C[(size_t)(i+3)*ldc+j];
                for (_uint_t k = 0; k < klen; ++k)
                {
                    double bv = B[(size_t)k * ldb + j];
                    r0 -= A[(size_t)i*lda+k]*bv; r1 -= A[(size_t)(i+1)*lda+k]*bv;
                    r2 -= A[(size_t)(i+2)*lda+k]*bv; r3 -= A[(size_t)(i+3)*lda+k]*bv;
                }
                C[(size_t)i*ldc+j]=r0; C[(size_t)(i+1)*ldc+j]=r1; C[(size_t)(i+2)*ldc+j]=r2; C[(size_t)(i+3)*ldc+j]=r3;
            }
        }
        for (; i < i1; ++i)
        {
            double *cr = C + (size_t)i * ldc;
            const double *ap = A + (size_t)i * lda;
            _uint_t j = jb;
            for (; j + 7 < je; j += 8)
            {
                __m512d rv = _mm512_loadu_pd(cr + j);
                for (_uint_t k = 0; k < klen; ++k)
                    rv = _mm512_fnmadd_pd(_mm512_set1_pd(ap[k]), _mm512_loadu_pd(B + (size_t)k * ldb + j), rv);
                _mm512_storeu_pd(cr + j, rv);
            }
            for (; j < je; ++j)
            {
                double rv = cr[j];
                for (_uint_t k = 0; k < klen; ++k) rv -= ap[k] * B[(size_t)k * ldb + j];
                cr[j] = rv;
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void rmfe_dtrsm_u_avx512(
    double * __restrict F, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    _uint_t i, p;
    for (i = 1; i < kb; ++i)
    {
        double * __restrict ur = F + (size_t)(k0 + i) * ld;
        for (p = 0; p < i; ++p)
        {
            double lv = ur[k0 + p];
            if (lv != 0.0)
            {
                const double * __restrict pr = F + (size_t)(k0 + p) * ld;
                __m512d lvv = _mm512_set1_pd(lv);
                _uint_t j = c0;
                for (; j + 7 < c1; j += 8)
                    _mm512_storeu_pd(ur + j, _mm512_fnmadd_pd(lvv, _mm512_loadu_pd(pr + j), _mm512_loadu_pd(ur + j)));
                for (; j < c1; ++j)
                    ur[j] -= lv * pr[j];
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void rmfe_extend_add_avx512(
    double * __restrict F, size_t f_ld,
    const double * __restrict CB, size_t c_ld,
    const _uint_t * __restrict rel, _uint_t mc,
    _uint_t r0, _uint_t r1)
{
    _uint_t i, j;
    for (i = r0; i < r1; ++i)
    {
        double * __restrict fr = F + (size_t)rel[i] * f_ld;
        const double * __restrict cr = CB + (size_t)i * c_ld;
        j = 0;
        for (; j + 7 < mc; j += 8)
        {
            if (rel[j + 7] == rel[j] + 7U)
            {
                _uint_t cj = rel[j];
                _mm512_storeu_pd(fr + cj, _mm512_add_pd(_mm512_loadu_pd(fr + cj), _mm512_loadu_pd(cr + j)));
                continue;
            }
            fr[rel[j]]     += cr[j];     fr[rel[j + 1]] += cr[j + 1];
            fr[rel[j + 2]] += cr[j + 2]; fr[rel[j + 3]] += cr[j + 3];
            fr[rel[j + 4]] += cr[j + 4]; fr[rel[j + 5]] += cr[j + 5];
            fr[rel[j + 6]] += cr[j + 6]; fr[rel[j + 7]] += cr[j + 7];
        }
        for (; j < mc; ++j) fr[rel[j]] += cr[j];
    }
}
#endif

static void rmfe_dgemm_sub(
    double * __restrict C, size_t ldc,
    const double * __restrict A, size_t lda,
    const double * __restrict B, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i, k;
    if (i0 >= i1 || j0 >= j1 || klen == 0) return;

#ifdef NICS_RMFE_CAN_AVX512
    if (rmfe_use_avx512f())
    {
        rmfe_dgemm_sub_avx512(C, ldc, A, lda, B, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif

#if defined(__AVX2__) && defined(__FMA__)
    for (i = i0; i + 3 < i1; i += 4)
    {
        _uint_t jv = j0;
        double *c0 = C + (size_t)i * ldc, *c1 = c0 + ldc, *c2 = c1 + ldc, *c3 = c2 + ldc;
        const double *a0 = A + (size_t)i * lda, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
        for (; jv + 3 < j1; jv += 4)
        {
            __m256d r0 = _mm256_loadu_pd(c0 + jv), r1 = _mm256_loadu_pd(c1 + jv);
            __m256d r2 = _mm256_loadu_pd(c2 + jv), r3 = _mm256_loadu_pd(c3 + jv);
            for (k = 0; k < klen; ++k)
            {
                __m256d bv = _mm256_loadu_pd(B + (size_t)k * ldb + jv);
                r0 = _mm256_fnmadd_pd(_mm256_set1_pd(a0[k]), bv, r0);
                r1 = _mm256_fnmadd_pd(_mm256_set1_pd(a1[k]), bv, r1);
                r2 = _mm256_fnmadd_pd(_mm256_set1_pd(a2[k]), bv, r2);
                r3 = _mm256_fnmadd_pd(_mm256_set1_pd(a3[k]), bv, r3);
            }
            _mm256_storeu_pd(c0 + jv, r0); _mm256_storeu_pd(c1 + jv, r1);
            _mm256_storeu_pd(c2 + jv, r2); _mm256_storeu_pd(c3 + jv, r3);
        }
        for (; jv < j1; ++jv)
        {
            double r0 = c0[jv], r1 = c1[jv], r2 = c2[jv], r3 = c3[jv];
            for (k = 0; k < klen; ++k)
            {
                double bv = B[(size_t)k * ldb + jv];
                r0 -= a0[k]*bv; r1 -= a1[k]*bv; r2 -= a2[k]*bv; r3 -= a3[k]*bv;
            }
            c0[jv]=r0; c1[jv]=r1; c2[jv]=r2; c3[jv]=r3;
        }
    }
    for (; i < i1; ++i)
    {
        double *cr = C + (size_t)i * ldc;
        const double *ap = A + (size_t)i * lda;
        _uint_t jv = j0;
        for (; jv + 3 < j1; jv += 4)
        {
            __m256d rv = _mm256_loadu_pd(cr + jv);
            for (k = 0; k < klen; ++k)
                rv = _mm256_fnmadd_pd(_mm256_set1_pd(ap[k]), _mm256_loadu_pd(B + (size_t)k * ldb + jv), rv);
            _mm256_storeu_pd(cr + jv, rv);
        }
        for (; jv < j1; ++jv)
        {
            double rv = cr[jv];
            for (k = 0; k < klen; ++k) rv -= ap[k] * B[(size_t)k * ldb + jv];
            cr[jv] = rv;
        }
    }
#else
    for (i = i0; i < i1; ++i)
    {
        double *cr = C + (size_t)i * ldc;
        const double *ap = A + (size_t)i * lda;
        for (k = 0; k < klen; ++k)
        {
            double av = ap[k];
            if (av != 0.0)
            {
                const double *br = B + (size_t)k * ldb;
                _uint_t j;
                for (j = j0; j < j1; ++j) cr[j] -= av * br[j];
            }
        }
    }
#endif
}

static void rmfe_dtrsm_u(
    double * __restrict F, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    _uint_t i, p, j;
    if (kb <= 1 || c0 >= c1) return;
#ifdef NICS_RMFE_CAN_AVX512
    if (rmfe_use_avx512f()) { rmfe_dtrsm_u_avx512(F, ld, k0, kb, c0, c1); return; }
#endif
    for (i = 1; i < kb; ++i)
    {
        double * __restrict ur = F + (size_t)(k0 + i) * ld;
        for (p = 0; p < i; ++p)
        {
            double lv = ur[k0 + p];
            if (lv != 0.0)
            {
                const double * __restrict pr = F + (size_t)(k0 + p) * ld;
#if defined(__AVX2__) && defined(__FMA__)
                __m256d lvv = _mm256_set1_pd(lv);
                j = c0;
                for (; j + 3 < c1; j += 4)
                    _mm256_storeu_pd(ur + j, _mm256_fnmadd_pd(lvv, _mm256_loadu_pd(pr + j), _mm256_loadu_pd(ur + j)));
                for (; j < c1; ++j) ur[j] -= lv * pr[j];
#else
                for (j = c0; j < c1; ++j) ur[j] -= lv * pr[j];
#endif
            }
        }
    }
}

static void rmfe_extend_add_rows(
    double * __restrict F, size_t f_ld,
    const double * __restrict CB, size_t c_ld,
    const _uint_t * __restrict rel, _uint_t mc,
    _uint_t r0, _uint_t r1)
{
    _uint_t i, j;
    if (r0 >= r1) return;
#ifdef NICS_RMFE_CAN_AVX512
    if (rmfe_use_avx512f() && mc >= 8U) { rmfe_extend_add_avx512(F, f_ld, CB, c_ld, rel, mc, r0, r1); return; }
#endif
    for (i = r0; i < r1; ++i)
    {
        double * __restrict fr = F + (size_t)rel[i] * f_ld;
        const double * __restrict cr = CB + (size_t)i * c_ld;
        for (j = 0; j < mc; ++j) fr[rel[j]] += cr[j];
    }
}

static void rmfe_extend_add(
    double * __restrict F, size_t f_ld,
    const double * __restrict CB, size_t c_ld,
    const _uint_t * __restrict rel, _uint_t mc)
{
    rmfe_extend_add_rows(F, f_ld, CB, c_ld, rel, mc, 0, mc);
}

/* ============================================================================
 * Plan Structures
 * ============================================================================ */

typedef struct {
    _uint_t  s0;
    _uint_t  bs;
    _uint_t  m;
    _uint_t  f_ld;        /* align8(bs + m) */
    _uint_t  u_ld;        /* align8(bs + m) */
    _uint_t  l_ld;        /* align8(bs) */
    _uint_t  cb_ld;       /* align8(m) */
    _uint_t  parent;
    _uint_t  ch_off;
    _uint_t  n_child;
    _uint_t  rel_off;
    _uint_t  sc_off;
    _uint_t  sc_cnt;
    _uint_t *cols;
    double  *u_data;      /* bs * u_ld: [D11 | U12] */
    double  *l_data;      /* (bs + m) * l_ld: [L11 ; L21] */
    double  *spine_cb;    /* m * cb_ld */
    _uint_t  in_spine;
    _uint_t  l_ext_off;
    _uint_t  l_ext_cnt;
    double   subtree_flops;
} NicsRMFESN;

typedef struct {
    _uint_t     n;
    _uint_t     nsn;
    NicsRMFESN *sns;
    _uint_t    *r2s;
    _uint_t    *children;
    _uint_t    *rel_pos;
    _uint_t    *b_r;
    _uint_t    *b_c;
    size_t     *b_mp;
    double     *b_scale;

    /* Subtree & Spine Parallel Scheduling */
    _uint_t    *subtrees;
    _uint_t     n_subtrees;
    _uint_t    *spine_list;
    _uint_t     n_spine;
    double      total_flops;

    /* Subtree postorder supernode lists + spine row map for 2-barrier parallel solve */
    _uint_t    *sub_sns;
    _uint_t    *sub_sn_off;
    _int_t     *spine_map;    /* length n: -1 if in subtree, else 0..n_spine_rows-1 */
    _uint_t    *spine_rows;   /* length n_spine_rows */
    _uint_t     n_spine_rows;
    double    **sp_upd;       /* per-worker [n_spine_rows] accumulators */
    double     *solve_y;
    double     *solve_tmp;

    /* Shared Spine Factorization Scratch */
    double     *spine_M;
    size_t      spine_M_cap;
    int         par_check_stab;
    _uint_t     par_sing_row;
    volatile int par_err;
    volatile int par_err_slot[2];
    _Alignas(64) _uint_t par_sub_next;
    _Alignas(64) _uint_t par_tile_next;
    _Alignas(64) int     par_bar_cnt;
    _Alignas(64) int     par_bar_gen;
    _Alignas(64) int     par_bar_waiters;

    /* Per-thread LIFO CB stacks & frontal buffers */
    double    **cb_stacks;
    size_t     *cb_caps;
    double    **front_bufs;
    size_t     *front_caps;
    int         n_workers;
    size_t      max_sub_cb;
    size_t      max_front_d;
    _uint_t     max_m;

    /* BTF block front ranges */
    _uint_t    *blk_f_start;
    _uint_t    *blk_f_end;
    _uint_t     n_blks;

    /* Contiguous packed factor & column index pools */
    double     *u_pool;
    double     *l_pool;
    _uint_t    *col_pool;

    /* Direct-to-flat-CSR extraction mode (avoids bloated symmetric pools on chordal-expanded matrices) */
    int         extract_to_flat;
    uint16_t   *u_loc_col;
    _uint_t    *l_ext_dst;
    uint16_t   *l_ext_r;
    uint16_t   *l_ext_c;
} NicsRMFEPlan;

void nics_mf_free_real_ext(NicsLUContext *ctx)
{
    NicsRMFEPlan *p;
    int i;
    if (!ctx || !ctx->mf_plan) return;
    p = (NicsRMFEPlan *)ctx->mf_plan;
    if (p->sns)
    {
        for (_uint_t s = 0; s < p->nsn; ++s)
            free(p->sns[s].spine_cb);
        free(p->sns);
    }
    free(p->u_pool);
    free(p->l_pool);
    free(p->col_pool);
    free(p->u_loc_col);
    free(p->l_ext_dst);
    free(p->l_ext_r);
    free(p->l_ext_c);
    free(p->r2s);
    free(p->children);
    free(p->rel_pos);
    free(p->b_r);
    free(p->b_c);
    free(p->b_mp);
    free(p->b_scale);
    free(p->subtrees);
    free(p->spine_list);
    free(p->sub_sns);
    free(p->sub_sn_off);
    free(p->spine_map);
    free(p->spine_rows);
    if (p->sp_upd)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->sp_upd[i]);
        free(p->sp_upd);
    }
    free(p->solve_y);
    free(p->solve_tmp);
    free(p->spine_M);
    if (p->cb_stacks)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->cb_stacks[i]);
        free(p->cb_stacks);
    }
    free(p->cb_caps);
    if (p->front_bufs)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->front_bufs[i]);
        free(p->front_bufs);
    }
    free(p->front_caps);
    free(p->blk_f_start);
    free(p->blk_f_end);
    free(p);
    ctx->mf_plan = NULL;
    ctx->mf_valid = 0;
    ctx->mf_dirty = 0;
    ctx->mf_is_ext = 0;
}

static void rmfe_tag_sub(NicsRMFEPlan *p, _uint_t s, _uint_t *vis, _uint_t mark)
{
    _uint_t ci;
    vis[s] = mark;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
        rmfe_tag_sub(p, p->children[p->sns[s].ch_off + ci], vis, mark);
}

static void rmfe_collect_postorder(const NicsRMFEPlan *p, _uint_t s, _uint_t *dst, _uint_t *cnt)
{
    _uint_t ci;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
        rmfe_collect_postorder(p, p->children[p->sns[s].ch_off + ci], dst, cnt);
    dst[(*cnt)++] = s;
}

static void rmfe_cb_req(const NicsRMFEPlan *p, _uint_t s, size_t cur_stk, size_t *max_stk)
{
    _uint_t ci;
    size_t add = 0;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
    {
        _uint_t c = p->children[p->sns[s].ch_off + ci];
        rmfe_cb_req(p, c, cur_stk + add, max_stk);
        if (p->sns[c].m > 0 && !p->sns[c].spine_cb)
            add += (size_t)p->sns[c].m * (size_t)p->sns[c].cb_ld;
    }
    if (p->sns[s].m > 0 && p->sns[s].parent != NICS_EMPTY && !p->sns[s].spine_cb)
    {
        size_t self_end = cur_stk + (size_t)p->sns[s].m * (size_t)p->sns[s].cb_ld;
        if (self_end > *max_stk) *max_stk = self_end;
    }
    if (cur_stk + add > *max_stk) *max_stk = cur_stk + add;
}

/* Compute exact symmetric chordal upper CSR (u_ap, u_ai sorted > row) of B + B^T */
static int rmfe_build_sym_u(
    const NicsLUContext *ctx,
    _uint_t **out_ap, _uint_t **out_ai, size_t *out_off, double *out_flops)
{
    _uint_t n = ctx->n, k, r;
    _uint_t *lt_cnt = NULL, *up_ap = NULL, *up_ai = NULL;
    _uint_t *lo_cnt = NULL, *lo_ap = NULL, *lo_ai = NULL;
    _uint_t *par = NULL, *mark = NULL, *ucnt = NULL, *sym_ap = NULL, *sym_ai = NULL;
    size_t tot_u = 0;
    double fl = 0.0;

    lt_cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    up_ap  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    if (!lt_cnt || !up_ap) { free(lt_cnt); free(up_ap); return NICS_ERR_OOM; }

    for (r = 0; r < n; ++r)
    {
        for (_uint_t p = ctx->b_ap[r]; p < ctx->b_ap[r + 1]; ++p)
        {
            _uint_t c = ctx->b_step[p];
            if (c < r) lt_cnt[c]++;
            else if (c > r) lt_cnt[r]++;
        }
    }
    up_ap[0] = 0;
    for (k = 0; k < n; ++k) { up_ap[k + 1] = up_ap[k] + lt_cnt[k]; lt_cnt[k] = up_ap[k]; }
    up_ai = (_uint_t *)malloc((up_ap[n] ? up_ap[n] : 1) * sizeof(_uint_t));
    lo_cnt = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    lo_ap  = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    if (!up_ai || !lo_cnt || !lo_ap)
    { free(lt_cnt); free(up_ap); free(up_ai); free(lo_cnt); free(lo_ap); return NICS_ERR_OOM; }

    for (r = 0; r < n; ++r)
    {
        for (_uint_t p = ctx->b_ap[r]; p < ctx->b_ap[r + 1]; ++p)
        {
            _uint_t c = ctx->b_step[p];
            if (c < r) { up_ai[lt_cnt[c]++] = r; lo_cnt[r]++; }
            else if (c > r) { up_ai[lt_cnt[r]++] = c; lo_cnt[c]++; }
        }
    }
    free(lt_cnt);

    lo_ap[0] = 0;
    for (k = 0; k < n; ++k) { lo_ap[k + 1] = lo_ap[k] + lo_cnt[k]; lo_cnt[k] = lo_ap[k]; }
    lo_ai = (_uint_t *)malloc((lo_ap[n] ? lo_ap[n] : 1) * sizeof(_uint_t));
    par   = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    mark  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    ucnt  = (_uint_t *)calloc((size_t)n, sizeof(_uint_t));
    sym_ap = (_uint_t *)malloc(((size_t)n + 1) * sizeof(_uint_t));
    if (!lo_ai || !par || !mark || !ucnt || !sym_ap)
    {
        free(up_ap); free(up_ai); free(lo_cnt); free(lo_ap);
        free(lo_ai); free(par); free(mark); free(ucnt); free(sym_ap);
        return NICS_ERR_OOM;
    }

    for (r = 0; r < n; ++r)
        for (_uint_t p = up_ap[r]; p < up_ap[r + 1]; ++p)
            lo_ai[lo_cnt[up_ai[p]]++] = r;
    free(up_ap); free(up_ai); free(lo_cnt);

    /* Pass 1: count ucnt[x] via Gilbert-Ng-Peyton row reach + check fill budget */
    for (k = 0; k < n; ++k) par[k] = NICS_EMPTY;
    for (k = 0; k < n; ++k)
    {
        mark[k] = k + 1;
        for (_uint_t p = lo_ap[k]; p < lo_ap[k + 1]; ++p)
        {
            _uint_t x = lo_ai[p];
            while (x != NICS_EMPTY && mark[x] != k + 1)
            {
                mark[x] = k + 1;
                ucnt[x]++;
                tot_u++;
                if (par[x] == NICS_EMPTY) { par[x] = k; break; }
                x = par[x];
            }
        }
    }

    /* Check asymmetric fill overhead before allocating full sym_ai */
    {
        size_t l_off = (ctx->nnz_l > n) ? (ctx->nnz_l - n) : 0;
        size_t u_off = (ctx->nnz_u > n) ? (ctx->nnz_u - n) : 0;
        size_t max_off = (l_off > u_off) ? l_off : u_off;
        if (max_off > 0 && tot_u > max_off + (max_off * 58ULL) / 100ULL)
        {
            free(lo_ap); free(lo_ai); free(par); free(mark); free(ucnt); free(sym_ap);
            return -1; /* excessive asymmetric fill expansion -> stay with asymmetric CSR */
        }
    }

    sym_ap[0] = 0;
    for (k = 0; k < n; ++k)
    {
        double c = (double)ucnt[k];
        fl += 2.0 * c * c;
        sym_ap[k + 1] = sym_ap[k] + (ucnt[k] + 1U); /* include diagonal k first */
    }
    sym_ai = (_uint_t *)malloc((sym_ap[n] ? sym_ap[n] : 1) * sizeof(_uint_t));
    if (!sym_ai)
    {
        free(lo_ap); free(lo_ai); free(par); free(mark); free(ucnt); free(sym_ap);
        return NICS_ERR_OOM;
    }

    /* Pass 2: populate strictly ascending row tails (diagonal at sym_ap[k]) */
    for (k = 0; k < n; ++k)
    {
        ucnt[k] = sym_ap[k] + 1U;
        sym_ai[sym_ap[k]] = k;
        par[k] = NICS_EMPTY;
        mark[k] = 0;
    }
    for (k = 0; k < n; ++k)
    {
        mark[k] = k + 1;
        for (_uint_t p = lo_ap[k]; p < lo_ap[k + 1]; ++p)
        {
            _uint_t x = lo_ai[p];
            while (x != NICS_EMPTY && mark[x] != k + 1)
            {
                mark[x] = k + 1;
                sym_ai[ucnt[x]++] = k; /* k increases monotonically -> already sorted! */
                if (par[x] == NICS_EMPTY) { par[x] = k; break; }
                x = par[x];
            }
        }
    }

    free(lo_ap); free(lo_ai); free(par); free(mark); free(ucnt);
    *out_ap = sym_ap;
    *out_ai = sym_ai;
    *out_off = tot_u;
    *out_flops = fl;
    return NICS_OK;
}

static int rmfe_build_finish(
    NicsLUContext *ctx, NicsRMFEPlan *p,
    _uint_t *r2s, NicsRMFESN *sns, _uint_t *col_pool, _uint_t s_cnt,
    int own_sym, _uint_t *sym_ap, _uint_t *sym_ai, size_t sym_off,
    size_t bnz)
{
    _uint_t n = ctx->n, k, s;
    _uint_t *lc_cnt = NULL, *lc_ap = NULL, *lc_ai = NULL, *cur = NULL;
    _uint_t *ch_cnt = NULL, *pos_map = NULL, *sc_cnt = NULL, *sc_off = NULL;
    _uint_t *b_r = NULL, *b_c = NULL;
    size_t *b_mp = NULL;
    double *b_scale = NULL;
    _uint_t *en_head = NULL;

    p->nsn = s_cnt;
    p->sns = (NicsRMFESN *)malloc((size_t)s_cnt * sizeof(NicsRMFESN));
    if (!p->sns) goto FAIL;
    memcpy(p->sns, sns, (size_t)s_cnt * sizeof(NicsRMFESN));
    free(sns);
    sns = p->sns;
    p->r2s = r2s;
    p->col_pool = col_pool;
    for (s = 0; s < p->nsn; ++s)
        sns[s].cols = sns[s].m ? (p->col_pool + sns[s].ch_off) : NULL;

    if (own_sym && ctx->lu_u_ap && ctx->lu_l_ap)
    {
        size_t l_off = (ctx->nnz_l > n) ? (ctx->nnz_l - n) : 0;
        size_t u_off = (ctx->nnz_u > n) ? (ctx->nnz_u - n) : 0;
        size_t max_off = (l_off > u_off) ? l_off : u_off;
        int want_flat = 0;
        if (max_off > 0 && sym_off > max_off + max_off / 4U &&
            ((uint64_t)ctx->lu_u_ap[n] >> 32) == 0ULL &&
            ((uint64_t)ctx->lu_l_ap[n] >> 32) == 0ULL)
        {
            want_flat = 1;
            for (s = 0; s < p->nsn; ++s)
            {
                if ((size_t)sns[s].bs + (size_t)sns[s].m > 65535U)
                {
                    want_flat = 0;
                    break;
                }
            }
        }
        p->extract_to_flat = want_flat;
    }

    if (p->extract_to_flat)
    {
        size_t tot_u_csr = (size_t)ctx->lu_u_ap[n];
        size_t tot_l_ext = (size_t)ctx->lu_l_ap[n];
        uint16_t *u_loc_col = (uint16_t *)malloc((tot_u_csr ? tot_u_csr : 1) * sizeof(uint16_t));
        _uint_t  *l_ext_dst = (_uint_t *)malloc((tot_l_ext ? tot_l_ext : 1) * sizeof(_uint_t));
        uint16_t *l_ext_r   = (uint16_t *)malloc((tot_l_ext ? tot_l_ext : 1) * sizeof(uint16_t));
        uint16_t *l_ext_c   = (uint16_t *)malloc((tot_l_ext ? tot_l_ext : 1) * sizeof(uint16_t));
        _uint_t  *tmp_row   = (_uint_t *)malloc((tot_l_ext ? tot_l_ext : 1) * sizeof(_uint_t));
        _uint_t  *l_cur     = (_uint_t *)malloc((size_t)(p->nsn ? p->nsn : 1) * sizeof(_uint_t));
        _uint_t  *pm        = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        p->u_loc_col = u_loc_col;
        p->l_ext_dst = l_ext_dst;
        p->l_ext_r   = l_ext_r;
        p->l_ext_c   = l_ext_c;
        if (!u_loc_col || !l_ext_dst || !l_ext_r || !l_ext_c || !tmp_row || !l_cur || !pm)
        {
            free(tmp_row); free(l_cur); free(pm);
            goto FAIL;
        }
        for (_uint_t row = 0; row < n; ++row)
        {
            for (_uint_t q = ctx->lu_l_ap[row]; q < ctx->lu_l_ap[row + 1]; ++q)
                sns[r2s[ctx->lu_l_ai[q]]].l_ext_cnt++;
        }
        size_t loff = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            sns[s].l_ext_off = (_uint_t)loff;
            l_cur[s] = (_uint_t)loff;
            loff += sns[s].l_ext_cnt;
            sns[s].u_data = NULL;
            sns[s].l_data = NULL;
        }
        for (_uint_t row = 0; row < n; ++row)
        {
            for (_uint_t q = ctx->lu_l_ap[row]; q < ctx->lu_l_ap[row + 1]; ++q)
            {
                _uint_t lc = ctx->lu_l_ai[q];
                _uint_t sid = r2s[lc];
                _uint_t idx = l_cur[sid]++;
                l_ext_dst[idx] = q;
                l_ext_c[idx] = (uint16_t)(lc - sns[sid].s0);
                tmp_row[idx] = row;
            }
        }
        for (_uint_t i = 0; i < n; ++i) pm[i] = NICS_EMPTY;
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsRMFESN *sn = &sns[s];
            _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0;
            for (_uint_t q = 0; q < bs; ++q) pm[s0 + q] = q;
            for (_uint_t q = 0; q < m; ++q)  pm[sn->cols[q]] = bs + q;
            for (_uint_t r = 0; r < bs; ++r)
            {
                _uint_t row = s0 + r;
                for (_uint_t q = ctx->lu_u_ap[row]; q < ctx->lu_u_ap[row + 1]; ++q)
                {
                    _uint_t pos = pm[ctx->lu_u_ai[q]];
                    if (pos == NICS_EMPTY) { free(tmp_row); free(l_cur); free(pm); goto FAIL; }
                    u_loc_col[q] = (uint16_t)pos;
                }
            }
            for (_uint_t e = sn->l_ext_off; e < sn->l_ext_off + sn->l_ext_cnt; ++e)
            {
                _uint_t pos = pm[tmp_row[e]];
                if (pos == NICS_EMPTY) { free(tmp_row); free(l_cur); free(pm); goto FAIL; }
                l_ext_r[e] = (uint16_t)pos;
            }
            for (_uint_t q = 0; q < bs; ++q) pm[s0 + q] = NICS_EMPTY;
            for (_uint_t q = 0; q < m; ++q)  pm[sn->cols[q]] = NICS_EMPTY;
        }
        free(tmp_row);
        free(l_cur);
        free(pm);
    }
    else
    {
        size_t tot_u = 0, tot_l = 0;
        void *pu = NULL, *pl = NULL;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsRMFESN *sn = &sns[s];
            tot_u += (size_t)sn->bs * (size_t)sn->u_ld;
            tot_l += (size_t)(sn->bs + sn->m) * (size_t)sn->l_ld;
        }
        if ((tot_u + tot_l) * sizeof(double) > (size_t)1500U * 1024U * 1024U) goto FAIL;
        if (posix_memalign(&pu, 64, (tot_u ? tot_u : 8U) * sizeof(double)) != 0) goto FAIL;
        if (posix_memalign(&pl, 64, (tot_l ? tot_l : 8U) * sizeof(double)) != 0) { free(pu); goto FAIL; }
        p->u_pool = (double *)pu;
        p->l_pool = (double *)pl;
        size_t u_off = 0, l_off = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsRMFESN *sn = &sns[s];
            sn->u_data = p->u_pool + u_off;
            sn->l_data = p->l_pool + l_off;
            u_off += (size_t)sn->bs * (size_t)sn->u_ld;
            l_off += (size_t)(sn->bs + sn->m) * (size_t)sn->l_ld;
        }
    }

    ch_cnt = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
    if (!ch_cnt) goto FAIL;
    for (s = 0; s < p->nsn; ++s)
    {
        if (sns[s].m > 0)
        {
            _uint_t par = r2s[sns[s].cols[0]];
            sns[s].parent = par;
            ch_cnt[par]++;
        }
    }
    {
        size_t tot_ch = 0;
        for (s = 0; s < p->nsn; ++s) { sns[s].ch_off = (_uint_t)tot_ch; tot_ch += ch_cnt[s]; ch_cnt[s] = sns[s].ch_off; }
        p->children = (_uint_t *)malloc((tot_ch ? tot_ch : 1) * sizeof(_uint_t));
        if (!p->children) goto FAIL;
        for (s = 0; s < p->nsn; ++s)
            if (sns[s].parent != NICS_EMPTY) p->children[ch_cnt[sns[s].parent]++] = s;
        for (s = 0; s < p->nsn; ++s)
            if (sns[s].parent != NICS_EMPTY) sns[sns[s].parent].n_child++;
    }

    {
        size_t tot_rel = 0;
        pos_map = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!pos_map) goto FAIL;
        for (s = 0; s < p->nsn; ++s)
        {
            sns[s].rel_off = (_uint_t)tot_rel;
            tot_rel += sns[s].m;
        }
        p->rel_pos = (_uint_t *)malloc((tot_rel ? tot_rel : 1) * sizeof(_uint_t));
        if (!p->rel_pos) goto FAIL;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsRMFESN *sn = &sns[s];
            if (sn->n_child == 0) continue;
            for (_uint_t q = 0; q < sn->bs; ++q) pos_map[sn->s0 + q] = q;
            for (_uint_t q = 0; q < sn->m; ++q)  pos_map[sn->cols[q]] = sn->bs + q;
            for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            {
                _uint_t c = p->children[sn->ch_off + ci];
                NicsRMFESN *ch = &sns[c];
                for (_uint_t q = 0; q < ch->m; ++q)
                    p->rel_pos[ch->rel_off + q] = pos_map[ch->cols[q]];
            }
        }
    }

    sc_cnt = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
    sc_off = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
    b_r    = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
    b_c    = (_uint_t *)malloc((bnz ? bnz : 1) * sizeof(_uint_t));
    b_mp   = (size_t *)malloc((bnz ? bnz : 1) * sizeof(size_t));
    if (ctx->has_static_scale)
        b_scale = (double *)malloc((bnz ? bnz : 1) * sizeof(double));
    if (!sc_cnt || !sc_off || !b_r || !b_c || !b_mp || (ctx->has_static_scale && !b_scale)) goto FAIL;

    for (k = 0; k < n; ++k)
    {
        _uint_t fk = r2s[k];
        for (_uint_t q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t sc = ctx->b_step[q];
            _uint_t fc = r2s[sc];
            _uint_t tf = (sc >= sns[fk].s0) ? fk : fc;
            sc_cnt[tf]++;
        }
    }
    {
        size_t tot_sc = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            sns[s].sc_off = (_uint_t)tot_sc;
            sns[s].sc_cnt = sc_cnt[s];
            sc_off[s] = (_uint_t)tot_sc;
            tot_sc += sc_cnt[s];
        }
    }
    for (k = 0; k < n; ++k)
    {
        _uint_t fk = r2s[k];
        double rs = (ctx->has_static_scale && ctx->row_scale) ? ctx->row_scale[ctx->row_perm[k]] : 1.0;
        for (_uint_t q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t sc = ctx->b_step[q];
            _uint_t fc = r2s[sc];
            _uint_t tf = (sc >= sns[fk].s0) ? fk : fc;
            const NicsRMFESN *sn = &sns[tf];
            _uint_t lr = 0, lc = 0;
            if (tf == fk)
            {
                lr = k - sn->s0;
                if (sc < sn->s0 + sn->bs) lc = sc - sn->s0;
                else
                {
                    _uint_t lo = 0, hi = sn->m;
                    while (lo < hi) { _uint_t mid = lo + ((hi - lo) >> 1); if (sn->cols[mid] < sc) lo = mid + 1; else hi = mid; }
                    if (lo >= sn->m || sn->cols[lo] != sc) goto FAIL;
                    lc = sn->bs + lo;
                }
            }
            else
            {
                _uint_t lo = 0, hi = sn->m;
                while (lo < hi) { _uint_t mid = lo + ((hi - lo) >> 1); if (sn->cols[mid] < k) lo = mid + 1; else hi = mid; }
                if (lo >= sn->m || sn->cols[lo] != k) goto FAIL;
                lr = sn->bs + lo;
                lc = sc - sn->s0;
            }
            _uint_t pos = sc_off[tf]++;
            b_r[pos]  = lr;
            b_c[pos]  = lc;
            b_mp[pos] = ctx->b_map[q];
            if (b_scale)
            {
                double cs = ctx->col_scale ? ctx->col_scale[ctx->b_ai[q]] : 1.0;
                b_scale[pos] = rs * cs;
            }
        }
    }
    p->b_r = b_r; p->b_c = b_c; p->b_mp = b_mp; p->b_scale = b_scale;

    {
        double tot_fl = 0.0;
        for (s = 0; s < p->nsn; ++s)
        {
            double bs = (double)sns[s].bs, m = (double)sns[s].m;
            double self_fl = 2.0 * (bs * bs * bs / 3.0 + bs * bs * m + bs * m * m);
            double sub_fl = self_fl;
            for (_uint_t ci = 0; ci < sns[s].n_child; ++ci)
                sub_fl += sns[p->children[sns[s].ch_off + ci]].subtree_flops;
            sns[s].subtree_flops = sub_fl;
            if (sns[s].parent == NICS_EMPTY) tot_fl += sub_fl;
        }
        p->total_flops = tot_fl;

        p->subtrees   = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        p->spine_list = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        en_head       = (_uint_t *)calloc((size_t)p->nsn, sizeof(_uint_t));
        if (!p->subtrees || !p->spine_list || !en_head) goto FAIL;

        double max_sub = tot_fl * (ctx->btf_active ? 0.22 : 0.12);
        if (max_sub < 2e5) max_sub = 2e5;
        for (s = p->nsn; s > 0; --s)
        {
            _uint_t sid = s - 1;
            if (en_head[sid]) continue;
            if (sns[sid].subtree_flops <= max_sub || sns[sid].n_child == 0)
            {
                p->subtrees[p->n_subtrees++] = sid;
                rmfe_tag_sub(p, sid, en_head, 1);
            }
        }
        for (_uint_t i = 1; i < p->n_subtrees; ++i)
        {
            _uint_t key = p->subtrees[i];
            double kf = sns[key].subtree_flops;
            _uint_t j = i;
            while (j > 0 && sns[p->subtrees[j - 1]].subtree_flops < kf)
            {
                p->subtrees[j] = p->subtrees[j - 1];
                --j;
            }
            p->subtrees[j] = key;
        }
        for (s = 0; s < p->nsn; ++s)
        {
            if (!en_head[s])
            {
                sns[s].in_spine = 1;
                p->spine_list[p->n_spine++] = s;
            }
        }

        p->sub_sns    = (_uint_t *)malloc((size_t)p->nsn * sizeof(_uint_t));
        p->sub_sn_off = (_uint_t *)malloc(((size_t)p->n_subtrees + 1) * sizeof(_uint_t));
        p->spine_map  = (_int_t *)malloc((size_t)n * sizeof(_int_t));
        p->spine_rows = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        if (!p->sub_sns || !p->sub_sn_off || !p->spine_map || !p->spine_rows) goto FAIL;

        for (k = 0; k < n; ++k) p->spine_map[k] = -1;
        {
            _uint_t cnt = 0;
            for (_uint_t i = 0; i < p->n_subtrees; ++i)
            {
                p->sub_sn_off[i] = cnt;
                rmfe_collect_postorder(p, p->subtrees[i], p->sub_sns, &cnt);
            }
            p->sub_sn_off[p->n_subtrees] = cnt;

            _uint_t sr = 0;
            for (_uint_t i = 0; i < p->n_spine; ++i)
            {
                const NicsRMFESN *sn = &sns[p->spine_list[i]];
                for (_uint_t r = 0; r < sn->bs; ++r)
                {
                    p->spine_map[sn->s0 + r] = (_int_t)sr;
                    p->spine_rows[sr++] = sn->s0 + r;
                }
            }
            p->n_spine_rows = sr;
        }

        for (s = 0; s < p->n_subtrees; ++s)
        {
            NicsRMFESN *sn = &sns[p->subtrees[s]];
            if (sn->m > 0 && sn->parent != NICS_EMPTY)
            {
                void *pc = NULL;
                size_t csz = (size_t)sn->m * (size_t)sn->cb_ld * sizeof(double);
                if (posix_memalign(&pc, 64, csz) != 0) goto FAIL;
                sn->spine_cb = (double *)pc;
            }
        }
        for (s = 0; s < p->n_spine; ++s)
        {
            NicsRMFESN *sn = &sns[p->spine_list[s]];
            if (sn->m > 0 && sn->parent != NICS_EMPTY)
            {
                void *pc = NULL;
                size_t csz = (size_t)sn->m * (size_t)sn->cb_ld * sizeof(double);
                if (posix_memalign(&pc, 64, csz) != 0) goto FAIL;
                sn->spine_cb = (double *)pc;
            }
        }
    }

    {
        size_t max_cb = 0, max_fd = 0;
        for (s = 0; s < p->n_subtrees; ++s)
            rmfe_cb_req(p, p->subtrees[s], 0, &max_cb);
        for (s = 0; s < p->nsn; ++s)
        {
            size_t dim = (size_t)sns[s].bs + sns[s].m;
            size_t plane = dim * (size_t)sns[s].f_ld;
            if (plane > max_fd) max_fd = plane;
        }
        p->max_sub_cb  = max_cb + 64;
        p->max_front_d = max_fd + 64;
        if (p->n_spine > 0)
        {
            void *pm = NULL;
            if (posix_memalign(&pm, 64, p->max_front_d * sizeof(double)) != 0) goto FAIL;
            p->spine_M = (double *)pm;
            p->spine_M_cap = p->max_front_d;
        }
    }

    p->solve_y   = (double *)malloc((size_t)n * sizeof(double));
    p->solve_tmp = (double *)malloc((p->max_m ? p->max_m : 1) * sizeof(double));
    if (!p->solve_y || !p->solve_tmp) goto FAIL;

    ctx->mf_plan = p;
    ctx->mf_valid = 1;
    ctx->mf_is_ext = 1;

    if (own_sym) { free(sym_ap); free(sym_ai); }
    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off); free(en_head);
    return NICS_OK;

FAIL:
    if (own_sym) { free(sym_ap); free(sym_ai); }
    free(lc_cnt); free(lc_ap); free(lc_ai); free(cur);
    if (!p || p->r2s != r2s) free(r2s);
    if (!p || p->sns != sns) free(sns);
    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off);
    if (!p || p->b_r != b_r) free(b_r);
    if (!p || p->b_c != b_c) free(b_c);
    if (!p || p->b_mp != b_mp) free(b_mp);
    if (!p || p->b_scale != b_scale) free(b_scale);
    if (!p || p->col_pool != col_pool) free(col_pool);
    free(en_head);
    if (p) { ctx->mf_plan = p; nics_mf_free_real_ext(ctx); }
    return -1;
}

int nics_mf_build_real_ext_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel)
{
    _uint_t n, s, s0;
    _uint_t *r2s = NULL, *col_pool = NULL, *tail_buf = NULL, *tmp_u = NULL, *b_tmp = NULL;
    size_t col_used = 0, col_cap = 0, sym_off, bnz;
    NicsRMFESN *sns = NULL;
    NicsRMFEPlan *p = NULL;
    double sym_fl;

    if (!ctx || !skel || ctx->mf_valid || ctx->is_complex || ctx->n < 400)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;
    n = ctx->n;
    sym_off = (skel->nnz_l > n) ? (skel->nnz_l - n) : 0;
    sym_fl = skel->tot_flops;
    if (sym_off == 0 || (sym_fl / (2.0 * (double)sym_off + (double)n)) < 25.0 ||
        sym_fl < 1.4e6 || (sym_fl < 2.0e6 && (sym_fl / (2.0 * (double)sym_off + (double)n)) < 40.0))
        return NICS_OK;

    bnz = (size_t)ctx->b_ap[n];
    p = (NicsRMFEPlan *)calloc(1, sizeof(NicsRMFEPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (NicsRMFESN *)malloc((size_t)n * sizeof(NicsRMFESN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;
    p->n_workers = 256;
    p->cb_stacks  = (double **)calloc(256, sizeof(double *));
    p->cb_caps    = (size_t *)calloc(256, sizeof(size_t));
    p->front_bufs = (double **)calloc(256, sizeof(double *));
    p->front_caps = (size_t *)calloc(256, sizeof(size_t));
    p->sp_upd     = (double **)calloc(256, sizeof(double *));
    if (!p->cb_stacks || !p->cb_caps || !p->front_bufs || !p->front_caps || !p->sp_upd) goto FAIL;

    _uint_t cur_blk = 0, blk_end = (ctx->btf_active && ctx->btf_ptr) ? ctx->btf_ptr[1] : n;
    if (ctx->btf_active && ctx->btf_ptr && ctx->btf_nblocks > 0)
    {
        p->n_blks = ctx->btf_nblocks;
        p->blk_f_start = (_uint_t *)malloc((size_t)p->n_blks * sizeof(_uint_t));
        p->blk_f_end   = (_uint_t *)malloc((size_t)p->n_blks * sizeof(_uint_t));
        if (!p->blk_f_start || !p->blk_f_end) goto FAIL;
        p->blk_f_start[0] = 0;
    }

    tail_buf = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    tmp_u    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    b_tmp    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    col_cap  = (sym_off > 0 ? sym_off + sym_off / 2U : 1024U) + 1024U;
    col_pool = (_uint_t *)malloc(col_cap * sizeof(_uint_t));
    if (!tail_buf || !tmp_u || !b_tmp || !col_pool) goto FAIL;

    s = 0; s0 = 0;
    while (s0 < n)
    {
        while (ctx->btf_active && ctx->btf_ptr && s0 >= blk_end && cur_blk + 1 < ctx->btf_nblocks)
        {
            if (p->blk_f_end) p->blk_f_end[cur_blk] = s;
            cur_blk++;
            if (p->blk_f_start) p->blk_f_start[cur_blk] = s;
            blk_end = ctx->btf_ptr[cur_blk + 1];
        }
        _uint_t cur_es = skel->r2s[s0];
        _uint_t es_end = skel->s0[cur_es] + skel->bs[cur_es];
        _uint_t es_m   = skel->m[cur_es];
        _uint_t rem0   = es_end - s0 - 1U;
        _uint_t m_cur  = rem0 + es_m;
        for (_uint_t q = 0; q < rem0; ++q) tail_buf[q] = s0 + 1U + q;
        if (es_m > 0) memcpy(tail_buf + rem0, skel->cols_pool + skel->cols_off[cur_es], (size_t)es_m * sizeof(_uint_t));

        _uint_t s1 = s0 + 1U;
        while (s1 < blk_end)
        {
            if ((s1 - s0) < 128U && skel->r2s[s1] == cur_es)
            {
                _uint_t stop = es_end;
                if (stop > blk_end) stop = blk_end;
                if (stop > s0 + 128U) stop = s0 + 128U;
                _uint_t adv = stop - s1;
                if (m_cur > adv) memmove(tail_buf, tail_buf + adv, (size_t)(m_cur - adv) * sizeof(_uint_t));
                m_cur = (m_cur > adv) ? (m_cur - adv) : 0;
                s1 = stop;
                continue;
            }
            _uint_t es_n = skel->r2s[s1];
            _uint_t en_end = skel->s0[es_n] + skel->bs[es_n];
            _uint_t en_m   = skel->m[es_n];
            _uint_t rem_n  = en_end - s1 - 1U;
            _uint_t b_l    = rem_n + en_m;
            for (_uint_t q = 0; q < rem_n; ++q) b_tmp[q] = s1 + 1U + q;
            if (en_m > 0) memcpy(b_tmp + rem_n, skel->cols_pool + skel->cols_off[es_n], (size_t)en_m * sizeof(_uint_t));

            int exact = ((s1 - s0) < 128U) &&
                        (m_cur == b_l + 1U) && (b_l >= 1U) && (tail_buf[0] == s1) &&
                        (memcmp(tail_buf + 1, b_tmp, (size_t)b_l * sizeof(_uint_t)) == 0);
            if (exact)
            {
                if (b_l > 0) memmove(tail_buf, tail_buf + 1, (size_t)b_l * sizeof(_uint_t));
                m_cur = b_l;
                cur_es = es_n;
                es_end = en_end;
                s1++;
                continue;
            }
            if ((s1 - s0) < 48U && (m_cur == 0 || (m_cur >= 1 && tail_buf[0] == s1)))
            {
                _uint_t ia = (m_cur > 0 && tail_buf[0] == s1) ? 1U : 0U;
                _uint_t ib = 0, uc = 0;
                while (ia < m_cur && ib < b_l)
                {
                    _uint_t va = tail_buf[ia], vb = b_tmp[ib];
                    if (va < vb) { tmp_u[uc++] = va; ia++; }
                    else if (vb < va) { tmp_u[uc++] = vb; ib++; }
                    else { tmp_u[uc++] = va; ia++; ib++; }
                }
                while (ia < m_cur) tmp_u[uc++] = tail_buf[ia++];
                while (ib < b_l)   tmp_u[uc++] = b_tmp[ib++];
                {
                    _uint_t extra_prev = (uc + 1U > m_cur) ? (uc + 1U - m_cur) : 0U;
                    _uint_t extra_next = (uc > b_l) ? (uc - b_l) : 0U;
                    _uint_t bs_cur = s1 - s0;
                    _uint_t max_ep = (m_cur >> 3) + 12U;
                    size_t max_zeros = (size_t)bs_cur * ((size_t)(m_cur >> 3) + 6U) + 192U;
                    if (max_ep > 48U) max_ep = 48U;
                    if (extra_next == 0 && extra_prev <= max_ep &&
                        (size_t)bs_cur * extra_prev <= max_zeros &&
                        (bs_cur + 1U + uc) <= 2048U)
                    {
                        if (uc > 0) memcpy(tail_buf, tmp_u, (size_t)uc * sizeof(_uint_t));
                        m_cur = uc;
                        cur_es = es_n;
                        es_end = en_end;
                        s1++;
                        continue;
                    }
                }
            }
            break;
        }
        {
            _uint_t bs = s1 - s0;
            _uint_t m  = m_cur;
            NicsRMFESN *sn = &sns[s];
            memset(sn, 0, sizeof(*sn));
            sn->s0 = s0; sn->bs = bs; sn->m = m;
            _uint_t fld = (bs + m + 7U) & ~7U;
            if (fld >= 512U && (fld & 511U) == 0U) fld += 8U;
            sn->f_ld  = fld;
            sn->u_ld  = bs + m;
            sn->l_ld  = bs;
            sn->cb_ld = (m + 7U) & ~7U;
            sn->parent = NICS_EMPTY;
            if (m > p->max_m) p->max_m = m;
            if (m > 0)
            {
                if (col_used + m > col_cap)
                {
                    size_t ncap = col_cap * 2U;
                    if (ncap < col_used + m) ncap = col_used + m + 1024U;
                    _uint_t *nc = (_uint_t *)realloc(col_pool, ncap * sizeof(_uint_t));
                    if (!nc) goto FAIL;
                    col_pool = nc;
                    col_cap = ncap;
                }
                memcpy(col_pool + col_used, tail_buf, (size_t)m * sizeof(_uint_t));
                sn->ch_off = (_uint_t)col_used;
                col_used += m;
            }
            for (_uint_t r = s0; r < s1; ++r) r2s[r] = s;
            s++;
        }
        s0 = s1;
    }
    free(tail_buf); free(tmp_u); free(b_tmp);
    tail_buf = tmp_u = b_tmp = NULL;
    if (ctx->btf_active && ctx->btf_ptr && p->blk_f_end && cur_blk < p->n_blks)
        p->blk_f_end[cur_blk] = s;

    (void)rmfe_build_finish(ctx, p, r2s, sns, col_pool, s, 0, NULL, NULL, sym_off, bnz);
    return NICS_OK;

FAIL:
    free(tail_buf); free(tmp_u); free(b_tmp);
    free(r2s); free(sns); free(col_pool);
    if (p) { ctx->mf_plan = p; nics_mf_free_real_ext(ctx); }
    return NICS_OK;
}

int nics_mf_build_real_ext(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, s, s0;
    _uint_t *r2s = NULL;
    _uint_t *col_pool = NULL;
    size_t col_used = 0, col_cap = 0;
    NicsRMFESN *sns = NULL;
    NicsRMFEPlan *p = NULL;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    int own_sym = 0;
    const _uint_t *u_ap = NULL, *u_ai = NULL;
    size_t sym_off = 0, bnz;
    double sym_fl = ctx->stat[3];

    if (ctx->mf_valid || ctx->is_complex || !ctx->use_flat_lu || n < 400)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;

    if (ctx->nnz_l == ctx->nnz_u)
    {
        u_ap = ctx->lu_u_ap;
        u_ai = ctx->lu_u_ai;
        sym_off = (ctx->nnz_u > n) ? (ctx->nnz_u - n) : 0;
    }
    else
    {
        int rc = rmfe_build_sym_u(ctx, &sym_ap, &sym_ai, &sym_off, &sym_fl);
        if (rc != NICS_OK) return NICS_OK;
        u_ap = sym_ap;
        u_ai = sym_ai;
        own_sym = 1;
    }

    if (sym_off == 0 || (sym_fl / (2.0 * (double)sym_off + (double)n)) < 25.0 ||
        sym_fl < 1.4e6 || (sym_fl < 2.0e6 && (sym_fl / (2.0 * (double)sym_off + (double)n)) < 40.0))
    {
        if (own_sym) { free(sym_ap); free(sym_ai); }
        return NICS_OK;
    }

    bnz = (size_t)ctx->b_ap[n];
    p = (NicsRMFEPlan *)calloc(1, sizeof(NicsRMFEPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (NicsRMFESN *)malloc((size_t)n * sizeof(NicsRMFESN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;
    p->n_workers = 256;
    p->cb_stacks  = (double **)calloc(256, sizeof(double *));
    p->cb_caps    = (size_t *)calloc(256, sizeof(size_t));
    p->front_bufs = (double **)calloc(256, sizeof(double *));
    p->front_caps = (size_t *)calloc(256, sizeof(size_t));
    p->sp_upd     = (double **)calloc(256, sizeof(double *));
    if (!p->cb_stacks || !p->cb_caps || !p->front_bufs || !p->front_caps || !p->sp_upd) goto FAIL;

    _uint_t cur_blk = 0, blk_end = (ctx->btf_active && ctx->btf_ptr) ? ctx->btf_ptr[1] : n;
    if (ctx->btf_active && ctx->btf_ptr && ctx->btf_nblocks > 0)
    {
        p->n_blks = ctx->btf_nblocks;
        p->blk_f_start = (_uint_t *)malloc((size_t)p->n_blks * sizeof(_uint_t));
        p->blk_f_end   = (_uint_t *)malloc((size_t)p->n_blks * sizeof(_uint_t));
        if (!p->blk_f_start || !p->blk_f_end) goto FAIL;
        p->blk_f_start[0] = 0;
    }

    {
        _uint_t *tail_buf = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        _uint_t *tmp_u    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
        col_cap = (sym_off > 0 ? sym_off + sym_off / 2U : 1024U) + 1024U;
        col_pool = (_uint_t *)malloc(col_cap * sizeof(_uint_t));
        if (!tail_buf || !tmp_u || !col_pool) { free(tail_buf); free(tmp_u); goto FAIL; }

        s = 0; s0 = 0;
        while (s0 < n)
        {
            while (ctx->btf_active && ctx->btf_ptr && s0 >= blk_end && cur_blk + 1 < ctx->btf_nblocks)
            {
                if (p->blk_f_end) p->blk_f_end[cur_blk] = s;
                cur_blk++;
                if (p->blk_f_start) p->blk_f_start[cur_blk] = s;
                blk_end = ctx->btf_ptr[cur_blk + 1];
            }
            _uint_t ls0 = u_ap[s0] + 1, le0 = u_ap[s0 + 1];
            _uint_t m_cur = (le0 > ls0) ? (le0 - ls0) : 0;
            if (m_cur > 0) memcpy(tail_buf, u_ai + ls0, (size_t)m_cur * sizeof(_uint_t));

            _uint_t s1 = s0 + 1;
            while (s1 < blk_end)
            {
                _uint_t b_s = u_ap[s1] + 1, b_e = u_ap[s1 + 1];
                _uint_t b_l = (b_e > b_s) ? (b_e - b_s) : 0;
                const _uint_t *b_cols = u_ai + b_s;
                int exact = ((s1 - s0) < 128U) &&
                            (m_cur == b_l + 1) && (b_l >= 1) && (tail_buf[0] == s1) &&
                            (memcmp(tail_buf + 1, b_cols, (size_t)b_l * sizeof(_uint_t)) == 0);
                if (exact)
                {
                    if (b_l > 0) memmove(tail_buf, tail_buf + 1, (size_t)b_l * sizeof(_uint_t));
                    m_cur = b_l;
                    s1++;
                    continue;
                }
                if ((s1 - s0) < 48U && (m_cur == 0 || (m_cur >= 1 && tail_buf[0] == s1)))
                {
                    _uint_t ia = (m_cur > 0 && tail_buf[0] == s1) ? 1U : 0U;
                    _uint_t ib = 0, uc = 0;
                    while (ia < m_cur && ib < b_l)
                    {
                        _uint_t va = tail_buf[ia], vb = b_cols[ib];
                        if (va < vb) { tmp_u[uc++] = va; ia++; }
                        else if (vb < va) { tmp_u[uc++] = vb; ib++; }
                        else { tmp_u[uc++] = va; ia++; ib++; }
                    }
                    while (ia < m_cur) tmp_u[uc++] = tail_buf[ia++];
                    while (ib < b_l)   tmp_u[uc++] = b_cols[ib++];
                    {
                        _uint_t extra_prev = (uc + 1U > m_cur) ? (uc + 1U - m_cur) : 0U;
                        _uint_t extra_next = (uc > b_l) ? (uc - b_l) : 0U;
                        _uint_t bs_cur = s1 - s0;
                        _uint_t max_ep = (m_cur >> 3) + 12U;
                        size_t max_zeros = (size_t)bs_cur * ((size_t)(m_cur >> 3) + 6U) + 192U;
                        if (max_ep > 48U) max_ep = 48U;
                        if (extra_next == 0 && extra_prev <= max_ep &&
                            (size_t)bs_cur * extra_prev <= max_zeros &&
                            (bs_cur + 1U + uc) <= 2048U)
                        {
                            if (uc > 0) memcpy(tail_buf, tmp_u, (size_t)uc * sizeof(_uint_t));
                            m_cur = uc;
                            s1++;
                            continue;
                        }
                    }
                }
                break;
            }
            {
                _uint_t bs = s1 - s0;
                _uint_t m  = m_cur;
                NicsRMFESN *sn = &sns[s];
                memset(sn, 0, sizeof(*sn));
                sn->s0 = s0; sn->bs = bs; sn->m = m;
                _uint_t fld = (bs + m + 7U) & ~7U;
                if (fld >= 512U && (fld & 511U) == 0U) fld += 8U;
                sn->f_ld  = fld;
                sn->u_ld  = bs + m;
                sn->l_ld  = bs;
                sn->cb_ld = (m + 7U) & ~7U;
                sn->parent = NICS_EMPTY;
                if (m > p->max_m) p->max_m = m;
                if (m > 0)
                {
                    if (col_used + m > col_cap)
                    {
                        size_t ncap = col_cap * 2U;
                        if (ncap < col_used + m) ncap = col_used + m + 1024U;
                        _uint_t *nc = (_uint_t *)realloc(col_pool, ncap * sizeof(_uint_t));
                        if (!nc) { free(tail_buf); free(tmp_u); goto FAIL; }
                        col_pool = nc;
                        col_cap = ncap;
                    }
                    memcpy(col_pool + col_used, tail_buf, (size_t)m * sizeof(_uint_t));
                    sn->ch_off = (_uint_t)col_used;
                    col_used += m;
                }
                for (_uint_t r = s0; r < s1; ++r) r2s[r] = s;
                s++;
            }
            s0 = s1;
        }
        free(tail_buf);
        free(tmp_u);
    }
    if (ctx->btf_active && ctx->btf_ptr && p->blk_f_end && cur_blk < p->n_blks)
        p->blk_f_end[cur_blk] = s;

    (void)rmfe_build_finish(ctx, p, r2s, sns, col_pool, s, own_sym, sym_ap, sym_ai, sym_off, bnz);
    return NICS_OK;

FAIL:
    if (own_sym) { free(sym_ap); free(sym_ai); }
    free(r2s); free(sns); free(col_pool);
    if (p) { ctx->mf_plan = p; nics_mf_free_real_ext(ctx); }
    return NICS_OK;
}

/* ============================================================================
 * Factorization Core (Panel + DTRSM + DGEMM + Extract + Subtree/Spine Drivers)
 * ============================================================================ */

static int rmfe_ensure_worker(NicsRMFEPlan *p, int tid, size_t need_cb, size_t need_f)
{
    if (need_cb > p->cb_caps[tid])
    {
        void *np = NULL;
        free(p->cb_stacks[tid]);
        if (posix_memalign(&np, 64, need_cb * sizeof(double)) != 0)
        { p->cb_stacks[tid] = NULL; p->cb_caps[tid] = 0; return NICS_ERR_OOM; }
        p->cb_stacks[tid] = (double *)np;
        p->cb_caps[tid] = need_cb;
    }
    if (need_f > p->front_caps[tid])
    {
        void *np = NULL;
        free(p->front_bufs[tid]);
        if (posix_memalign(&np, 64, need_f * sizeof(double)) != 0)
        { p->front_bufs[tid] = NULL; p->front_caps[tid] = 0; return NICS_ERR_OOM; }
        p->front_bufs[tid] = (double *)np;
        p->front_caps[tid] = need_f;
    }
    return NICS_OK;
}

static void rmfe_scatter_and_assemble(
    const NicsRMFEPlan *p, const NicsRMFESN *sn,
    double *F, const double *ax, double *const *child_cbs)
{
    _uint_t bs = sn->bs, m = sn->m, dim = bs + m, ld = sn->f_ld;
    size_t plane = (size_t)dim * (size_t)ld;
    _uint_t ci, sc_e = sn->sc_off + sn->sc_cnt;

    memset(F, 0, plane * sizeof(double));
    if (p->b_scale)
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
            F[(size_t)p->b_r[q] * ld + p->b_c[q]] = p->b_scale[q] * ax[p->b_mp[q]];
    }
    else
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
            F[(size_t)p->b_r[q] * ld + p->b_c[q]] = ax[p->b_mp[q]];
    }
    for (ci = 0; ci < sn->n_child; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        const NicsRMFESN *ch = &p->sns[c];
        if (ch->m == 0) continue;
        rmfe_extend_add(F, ld, child_cbs[ci], ch->cb_ld, p->rel_pos + ch->rel_off, ch->m);
    }
}

#ifdef NICS_RMFE_CAN_AVX512
__attribute__((target("avx512f,fma")))
static int rmfe_factor_panel_cols_avx512(
    NicsLUContext *ctx, const NicsRMFESN *sn,
    double *F, _uint_t k0, _uint_t k1,
    int check_stab, _uint_t *sing_row)
{
    _uint_t dim = sn->bs + sn->m, ld = sn->f_ld;
    double *diag_inv = ctx->diag_inv;
    _uint_t k, r;

    for (k = k0; k < k1; ++k)
    {
        const double * __restrict fk = F + (size_t)k * ld;
        double piv = fk[k];
        if (nics_is_bad_double(piv))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_ABNORMAL_VAL; }
        if (piv == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        double inv = 1.0 / piv;
        diag_inv[sn->s0 + k] = inv;

        _uint_t c0 = k + 1;
        _uint_t rem = (k1 > c0) ? (k1 - c0) : 0U;
        if (rem == 0U)
        {
            for (r = c0; r < dim; ++r)
            {
                double *mr = F + (size_t)r * ld;
                double lv = mr[k] * inv;
                if (check_stab && fabs(lv) > 1e7)
                { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lv;
            }
        }
        else if (rem <= 8U)
        {
            __mmask8 mk = (__mmask8)((1U << rem) - 1U);
            __m512d u0 = _mm512_maskz_loadu_pd(mk, fk + c0);
            for (r = c0; r < dim; ++r)
            {
                double * __restrict mr = F + (size_t)r * ld;
                double lv = mr[k] * inv;
                if (check_stab && fabs(lv) > 1e7)
                { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lv;
                if (lv != 0.0)
                {
                    __m512d lvv = _mm512_set1_pd(lv);
                    __m512d t0 = _mm512_maskz_loadu_pd(mk, mr + c0);
                    t0 = _mm512_fnmadd_pd(lvv, u0, t0);
                    _mm512_mask_storeu_pd(mr + c0, mk, t0);
                }
            }
        }
        else if (rem <= 16U)
        {
            __mmask8 mk1 = (__mmask8)((1U << (rem - 8U)) - 1U);
            __m512d u0 = _mm512_loadu_pd(fk + c0);
            __m512d u1 = _mm512_maskz_loadu_pd(mk1, fk + c0 + 8);
            for (r = c0; r < dim; ++r)
            {
                double * __restrict mr = F + (size_t)r * ld;
                double lv = mr[k] * inv;
                if (check_stab && fabs(lv) > 1e7)
                { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lv;
                if (lv != 0.0)
                {
                    __m512d lvv = _mm512_set1_pd(lv);
                    _mm512_storeu_pd(mr + c0, _mm512_fnmadd_pd(lvv, u0, _mm512_loadu_pd(mr + c0)));
                    _mm512_mask_storeu_pd(mr + c0 + 8, mk1,
                                          _mm512_fnmadd_pd(lvv, u1, _mm512_maskz_loadu_pd(mk1, mr + c0 + 8)));
                }
            }
        }
        else
        {
            _uint_t tail_rem = rem - 16U;
            __mmask8 mk2 = (tail_rem >= 8U) ? (__mmask8)0xFFU : (__mmask8)((1U << tail_rem) - 1U);
            __mmask8 mk3 = (tail_rem > 8U)  ? (__mmask8)((1U << (tail_rem - 8U)) - 1U) : (__mmask8)0U;
            __m512d u0 = _mm512_loadu_pd(fk + c0), u1 = _mm512_loadu_pd(fk + c0 + 8);
            __m512d u2 = _mm512_maskz_loadu_pd(mk2, fk + c0 + 16);
            __m512d u3 = mk3 ? _mm512_maskz_loadu_pd(mk3, fk + c0 + 24) : _mm512_setzero_pd();
            for (r = c0; r < dim; ++r)
            {
                double * __restrict mr = F + (size_t)r * ld;
                double lv = mr[k] * inv;
                if (check_stab && fabs(lv) > 1e7)
                { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lv;
                if (lv != 0.0)
                {
                    __m512d lvv = _mm512_set1_pd(lv);
                    _mm512_storeu_pd(mr + c0,     _mm512_fnmadd_pd(lvv, u0, _mm512_loadu_pd(mr + c0)));
                    _mm512_storeu_pd(mr + c0 + 8, _mm512_fnmadd_pd(lvv, u1, _mm512_loadu_pd(mr + c0 + 8)));
                    _mm512_mask_storeu_pd(mr + c0 + 16, mk2,
                                          _mm512_fnmadd_pd(lvv, u2, _mm512_maskz_loadu_pd(mk2, mr + c0 + 16)));
                    if (mk3)
                        _mm512_mask_storeu_pd(mr + c0 + 24, mk3,
                                              _mm512_fnmadd_pd(lvv, u3, _mm512_maskz_loadu_pd(mk3, mr + c0 + 24)));
                }
            }
        }
    }
    return NICS_OK;
}
#endif

static int rmfe_factor_panel_cols(
    NicsLUContext *ctx, const NicsRMFESN *sn,
    double *F, _uint_t k0, _uint_t k1,
    int check_stab, _uint_t *sing_row)
{
    _uint_t dim = sn->bs + sn->m, ld = sn->f_ld;
    double *diag_inv = ctx->diag_inv;
    _uint_t k, r, c;

#ifdef NICS_RMFE_CAN_AVX512
    if (rmfe_use_avx512f() && (k1 - k0) <= 32U)
        return rmfe_factor_panel_cols_avx512(ctx, sn, F, k0, k1, check_stab, sing_row);
#endif

    for (k = k0; k < k1; ++k)
    {
        const double *fk = F + (size_t)k * ld;
        double piv = fk[k];
        if (nics_is_bad_double(piv))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_ABNORMAL_VAL; }
        if (piv == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        double inv = 1.0 / piv;
        diag_inv[sn->s0 + k] = inv;

        for (r = k + 1; r < dim; ++r)
        {
            double *mr = F + (size_t)r * ld;
            double lv = mr[k] * inv;
            if (check_stab && fabs(lv) > 1e7)
            { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
            mr[k] = lv;
            if (lv != 0.0)
            {
                for (c = k + 1; c < k1; ++c) mr[c] -= lv * fk[c];
            }
        }
    }
    return NICS_OK;
}

static int rmfe_check_u_row_stab(
    NicsLUContext *ctx, const NicsRMFESN *sn,
    const double *F, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
    _uint_t dim = sn->bs + sn->m, ld = sn->f_ld;
    for (_uint_t k = k0; k < k1; ++k)
    {
        const double *fk = F + (size_t)k * ld;
        double pabs = fabs(fk[k]), rmax = pabs;
        for (_uint_t c = k + 1; c < dim; ++c)
        {
            double av = fabs(fk[c]);
            if (av > rmax) rmax = av;
        }
        if (pabs < 1e-12 * rmax)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
    }
    return NICS_OK;
}

static void rmfe_extract_factors_and_cb(
    NicsLUContext *ctx, const NicsRMFEPlan *p, const NicsRMFESN *sn,
    const double *F, double *cb_out)
{
    _uint_t bs = sn->bs, m = sn->m, dim = bs + m, ld = sn->f_ld, r;
    if (p->extract_to_flat)
    {
        const _uint_t * __restrict u_ap = ctx->lu_u_ap;
        const uint16_t * __restrict u_loc = p->u_loc_col;
        double * __restrict u_ax = ctx->lu_u_ax;
        double * __restrict l_ax = ctx->lu_l_ax;
        const _uint_t * __restrict l_dst = p->l_ext_dst;
        const uint16_t * __restrict l_r = p->l_ext_r;
        const uint16_t * __restrict l_c = p->l_ext_c;
        _uint_t e, ee = sn->l_ext_off + sn->l_ext_cnt;
        for (r = 0; r < bs; ++r)
        {
            _uint_t row = sn->s0 + r;
            const double * __restrict fr = F + (size_t)r * ld;
            _uint_t q = u_ap[row], qe = u_ap[row + 1];
            for (; q < qe; ++q) u_ax[q] = fr[u_loc[q]];
        }
        for (e = sn->l_ext_off; e < ee; ++e)
            l_ax[l_dst[e]] = F[(size_t)l_r[e] * ld + l_c[e]];
    }
    else
    {
        for (r = 0; r < bs; ++r)
            memcpy(sn->u_data + (size_t)r * sn->u_ld, F + (size_t)r * ld, (size_t)dim * sizeof(double));
        for (r = 0; r < dim; ++r)
            memcpy(sn->l_data + (size_t)r * sn->l_ld, F + (size_t)r * ld, (size_t)bs * sizeof(double));
    }
    if (m > 0 && cb_out)
    {
        for (r = 0; r < m; ++r)
            memcpy(cb_out + (size_t)r * sn->cb_ld, F + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
    }
}

static int rmfe_factor_front_serial(
    NicsLUContext *ctx, const NicsRMFEPlan *p, const NicsRMFESN *sn,
    double *F, const double *ax, double *const *child_cbs, double *cb_out,
    int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, dim = bs + m, ld = sn->f_ld, k0;
    const _uint_t PB = 32U;

    rmfe_scatter_and_assemble(p, sn, F, ax, child_cbs);
    for (k0 = 0; k0 < bs; k0 += PB)
    {
        _uint_t k1 = k0 + PB;
        int ret;
        if (k1 > bs) k1 = bs;
        ret = rmfe_factor_panel_cols(ctx, sn, F, k0, k1, check_stab, sing_row);
        if (ret != NICS_OK) return ret;
        rmfe_dtrsm_u(F, ld, k0, k1 - k0, k1, dim);
        if (check_stab)
        {
            ret = rmfe_check_u_row_stab(ctx, sn, F, k0, k1, sing_row);
            if (ret != NICS_OK) return ret;
        }
        rmfe_dgemm_sub(F + (size_t)k1 * ld + k1, ld,
                       F + (size_t)k1 * ld + k0, ld,
                       F + (size_t)k0 * ld + k1, ld,
                       0, dim - k1, 0, dim - k1, k1 - k0);
    }
    rmfe_extract_factors_and_cb(ctx, p, sn, F, cb_out);
    return NICS_OK;
}

static int rmfe_run_subtree(
    NicsLUContext *ctx, NicsRMFEPlan *p, _uint_t s, int tid,
    const double *ax, size_t cb_top,
    int check_stab, _uint_t *sing_row)
{
    const NicsRMFESN *sn = &p->sns[s];
    double *child_cbs_local[128];
    double **child_cbs = child_cbs_local;
    size_t child_offs_local[128];
    size_t *child_offs = child_offs_local;
    _uint_t nc = sn->n_child, ci;
    size_t cur_top = cb_top;

    if (nc > 128)
    {
        child_cbs = (double **)malloc((size_t)nc * sizeof(double *));
        child_offs = (size_t *)malloc((size_t)nc * sizeof(size_t));
        if (!child_cbs || !child_offs) { free(child_cbs); free(child_offs); return NICS_ERR_OOM; }
    }
    for (ci = 0; ci < nc; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        int ret = rmfe_run_subtree(ctx, p, c, tid, ax, cur_top, check_stab, sing_row);
        if (ret != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return ret;
        }
        child_offs[ci] = cur_top;
        if (p->sns[c].m > 0 && !p->sns[c].spine_cb)
            cur_top += (size_t)p->sns[c].m * (size_t)p->sns[c].cb_ld;
    }
    {
        size_t f_need = (size_t)(sn->bs + sn->m) * (size_t)sn->f_ld;
        size_t cb_sz  = (sn->m > 0 && sn->parent != NICS_EMPTY && !sn->spine_cb)
                      ? ((size_t)sn->m * (size_t)sn->cb_ld) : 0;
        double *cb_dst = NULL;
        int ret;
        if (rmfe_ensure_worker(p, tid, cb_top + cb_sz + 16, f_need) != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return NICS_ERR_OOM;
        }
        for (ci = 0; ci < nc; ++ci)
        {
            _uint_t c = p->children[sn->ch_off + ci];
            const NicsRMFESN *ch = &p->sns[c];
            if (ch->m == 0) child_cbs[ci] = NULL;
            else if (ch->spine_cb) child_cbs[ci] = ch->spine_cb;
            else child_cbs[ci] = p->cb_stacks[tid] + child_offs[ci];
        }
        if (sn->m > 0 && sn->parent != NICS_EMPTY)
            cb_dst = sn->spine_cb ? sn->spine_cb : (p->cb_stacks[tid] + cb_top);

        ret = rmfe_factor_front_serial(ctx, p, sn, p->front_bufs[tid], ax, child_cbs, cb_dst, check_stab, sing_row);
        if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
        return ret;
    }
}

static void rmfe_barrier(NicsRMFEPlan *p, int nth)
{
    nics_fast_barrier_wait(&p->par_bar_cnt, &p->par_bar_gen, &p->par_bar_waiters, nth);
}

void nics_mf_worker_real_ext_entry(NicsLUContext *ctx, int tid)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    const double *ax = ctx->par_ax;
    int nth = ctx->active_threads;
    int check_stab = p->par_check_stab;

    if (rmfe_ensure_worker(p, tid, p->max_sub_cb, p->max_front_d) != NICS_OK)
    {
        int expected = NICS_OK;
        __atomic_compare_exchange_n(&p->par_err, &expected, NICS_ERR_OOM, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
    }

    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        _uint_t sr = 0;
        int ret;
        if (idx >= p->n_subtrees) break;
        if (__atomic_load_n(&p->par_err, __ATOMIC_RELAXED) != NICS_OK) break;
        ret = rmfe_run_subtree(ctx, p, p->subtrees[idx], tid, ax, 0, check_stab, &sr);
        if (ret != NICS_OK)
        {
            int expected = NICS_OK;
            if (__atomic_compare_exchange_n(&p->par_err, &expected, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                p->par_sing_row = sr;
            break;
        }
    }

    rmfe_barrier(p, nth);
    if (__atomic_load_n(&p->par_err, __ATOMIC_ACQUIRE) != NICS_OK || p->n_spine == 0)
        return;

    int ep = 0;
    for (_uint_t sp = 0; sp < p->n_spine; ++sp)
    {
        _uint_t s = p->spine_list[sp];
        const NicsRMFESN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, dim = bs + m, ld = sn->f_ld, k0;
        double *F = p->spine_M;
        const _uint_t PB = 32U;

        if (dim < 96 || nth <= 1)
        {
            if (tid == 0)
            {
                double *cc_local[128];
                double **cc = (sn->n_child <= 128) ? cc_local : (double **)malloc((size_t)sn->n_child * sizeof(double *));
                if (!cc) __atomic_store_n(&p->par_err_slot[ep], NICS_ERR_OOM, __ATOMIC_RELEASE);
                else
                {
                    _uint_t sr = 0;
                    for (_uint_t ci = 0; ci < sn->n_child; ++ci)
                        cc[ci] = p->sns[p->children[sn->ch_off + ci]].spine_cb;
                    rmfe_scatter_and_assemble(p, sn, F, ax, cc);
                    if (cc != cc_local) free(cc);
                    for (k0 = 0; k0 < bs; k0 += PB)
                    {
                        _uint_t k1 = (k0 + PB > bs) ? bs : (k0 + PB);
                        int ret = rmfe_factor_panel_cols(ctx, sn, F, k0, k1, check_stab, &sr);
                        if (ret != NICS_OK) { p->par_sing_row = sr; __atomic_store_n(&p->par_err_slot[ep], ret, __ATOMIC_RELEASE); break; }
                        rmfe_dtrsm_u(F, ld, k0, k1 - k0, k1, dim);
                        if (check_stab)
                        {
                            ret = rmfe_check_u_row_stab(ctx, sn, F, k0, k1, &sr);
                            if (ret != NICS_OK) { p->par_sing_row = sr; __atomic_store_n(&p->par_err_slot[ep], ret, __ATOMIC_RELEASE); break; }
                        }
                        rmfe_dgemm_sub(F + (size_t)k1 * ld + k1, ld,
                                       F + (size_t)k1 * ld + k0, ld,
                                       F + (size_t)k0 * ld + k1, ld,
                                       0, dim - k1, 0, dim - k1, k1 - k0);
                    }
                    if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_RELAXED) == NICS_OK)
                        rmfe_extract_factors_and_cb(ctx, p, sn, F, sn->spine_cb);
                }
            }
            rmfe_barrier(p, nth);
            if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;
            continue;
        }

        /* 1. Parallel zeroing of F */
        {
            _uint_t z0 = ((_uint_t)tid * dim) / (_uint_t)nth;
            _uint_t z1 = ((_uint_t)(tid + 1) * dim) / (_uint_t)nth;
            if (z0 < z1)
                memset(F + (size_t)z0 * ld, 0, (size_t)(z1 - z0) * (size_t)ld * sizeof(double));
        }
        rmfe_barrier(p, nth);

        /* 2. tid==0 scatters A entries and small children (m < 96) */
        if (tid == 0)
        {
            _uint_t sc_e = sn->sc_off + sn->sc_cnt;
            if (p->b_scale)
            {
                for (_uint_t q = sn->sc_off; q < sc_e; ++q)
                    F[(size_t)p->b_r[q] * ld + p->b_c[q]] = ax[p->b_mp[q]] * p->b_scale[q];
            }
            else
            {
                for (_uint_t q = sn->sc_off; q < sc_e; ++q)
                    F[(size_t)p->b_r[q] * ld + p->b_c[q]] = ax[p->b_mp[q]];
            }
            for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            {
                const NicsRMFESN *ch = &p->sns[p->children[sn->ch_off + ci]];
                if (ch->m > 0 && ch->m < 96U)
                    rmfe_extend_add_rows(F, ld, ch->spine_cb, ch->cb_ld, p->rel_pos + ch->rel_off, ch->m, 0, ch->m);
            }
        }
        rmfe_barrier(p, nth);

        /* 3. Parallel extend-add for large children (m >= 96) */
        for (_uint_t ci = 0; ci < sn->n_child; ++ci)
        {
            const NicsRMFESN *ch = &p->sns[p->children[sn->ch_off + ci]];
            if (ch->m >= 96U)
            {
                _uint_t r0 = ((_uint_t)tid * ch->m) / (_uint_t)nth;
                _uint_t r1 = ((_uint_t)(tid + 1) * ch->m) / (_uint_t)nth;
                if (r0 < r1)
                    rmfe_extend_add_rows(F, ld, ch->spine_cb, ch->cb_ld, p->rel_pos + ch->rel_off, ch->m, r0, r1);
                rmfe_barrier(p, nth);
            }
        }

        /* 4. Blocked panel LU: D11 on tid==0 -> fused parallel L21+U12 -> parallel DGEMM (+ fused last-panel spine_cb) */
        for (k0 = 0; k0 < bs; k0 += PB)
        {
            _uint_t k1 = (k0 + PB > bs) ? bs : (k0 + PB);
            _uint_t kb = k1 - k0;

            if (tid == 0)
            {
                double *diag_inv = ctx->diag_inv;
                int ret = NICS_OK;
                _uint_t sr = 0;
                for (_uint_t k = k0; k < k1; ++k)
                {
                    const double * __restrict fk = F + (size_t)k * ld;
                    double piv = fk[k];
                    if (nics_is_bad_double(piv))
                    { sr = ctx->row_perm[sn->s0 + k]; ret = NICS_ERR_ABNORMAL_VAL; break; }
                    if (piv == 0.0)
                    { sr = ctx->row_perm[sn->s0 + k]; ret = NICS_ERR_NUM_SINGULAR; break; }
                    double inv = 1.0 / piv;
                    diag_inv[sn->s0 + k] = inv;
                    if (check_stab)
                    {
                        double thr = fabs(piv) * 1e12;
                        for (_uint_t c = k + 1; c < k1; ++c)
                        {
                            if (fabs(fk[c]) > thr)
                            { sr = ctx->row_perm[sn->s0 + k]; ret = NICS_ERR_NUM_SINGULAR; break; }
                        }
                        if (ret != NICS_OK) break;
                    }
                    for (_uint_t r = k + 1; r < k1; ++r)
                    {
                        double * __restrict mr = F + (size_t)r * ld;
                        double lv = mr[k] * inv;
                        if (check_stab && fabs(lv) > 1e7)
                        { sr = ctx->row_perm[sn->s0 + k]; ret = NICS_ERR_NUM_SINGULAR; break; }
                        mr[k] = lv;
                        if (lv != 0.0)
                        {
                            for (_uint_t c = k + 1; c < k1; ++c) mr[c] -= lv * fk[c];
                        }
                    }
                    if (ret != NICS_OK) break;
                }
                if (ret != NICS_OK)
                {
                    p->par_sing_row = sr;
                    __atomic_store_n(&p->par_err_slot[ep], ret, __ATOMIC_RELEASE);
                }
            }
            rmfe_barrier(p, nth);
            if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            if (k1 < dim)
            {
                _uint_t ncol = dim - k1;
                const double *diag_inv = ctx->diag_inv;
                /* Fused parallel L21 solve (disjoint rows in [k1..dim)) */
                {
                    _uint_t r0 = k1 + ((_uint_t)tid * ncol) / (_uint_t)nth;
                    _uint_t r1 = k1 + ((_uint_t)(tid + 1) * ncol) / (_uint_t)nth;
                    for (_uint_t r = r0; r < r1; ++r)
                    {
                        double * __restrict mr = F + (size_t)r * ld;
                        for (_uint_t k = k0; k < k1; ++k)
                        {
                            double lv = mr[k] * diag_inv[sn->s0 + k];
                            if (check_stab && fabs(lv) > 1e7)
                            {
                                int exp = NICS_OK;
                                if (__atomic_compare_exchange_n(&p->par_err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0,
                                                                __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                    p->par_sing_row = ctx->row_perm[sn->s0 + k];
                                break;
                            }
                            mr[k] = lv;
                            if (lv != 0.0)
                            {
                                const double * __restrict fk = F + (size_t)k * ld;
                                for (_uint_t c = k + 1; c < k1; ++c) mr[c] -= lv * fk[c];
                            }
                        }
                    }
                }
                /* Fused parallel U12 solve (disjoint 16-col blocks in [k1..dim)) */
                {
                    _uint_t nblk16 = (ncol + 15U) / 16U;
                    _uint_t c0 = k1 + (((_uint_t)tid * nblk16) / (_uint_t)nth) * 16U;
                    _uint_t c1 = k1 + (((_uint_t)(tid + 1) * nblk16) / (_uint_t)nth) * 16U;
                    if (c0 > dim) c0 = dim;
                    if (c1 > dim) c1 = dim;
                    if (c0 < c1)
                    {
                        rmfe_dtrsm_u(F, ld, k0, kb, c0, c1);
                        if (check_stab)
                        {
                            for (_uint_t k = k0; k < k1; ++k)
                            {
                                const double *fk = F + (size_t)k * ld;
                                double thr = fabs(fk[k]) * 1e12;
                                for (_uint_t c = c0; c < c1; ++c)
                                {
                                    if (fabs(fk[c]) > thr)
                                    {
                                        int exp = NICS_OK;
                                        if (__atomic_compare_exchange_n(&p->par_err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0,
                                                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                            p->par_sing_row = ctx->row_perm[sn->s0 + k];
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            rmfe_barrier(p, nth);
            if (__atomic_load_n(&p->par_err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            if (k1 < dim)
            {
                _uint_t nrow = dim - k1;
                _uint_t nblk8 = (nrow + 7U) / 8U;
                _uint_t r0 = (((_uint_t)tid * nblk8) / (_uint_t)nth) * 8U;
                _uint_t r1 = (((_uint_t)(tid + 1) * nblk8) / (_uint_t)nth) * 8U;
                if (r0 > nrow) r0 = nrow;
                if (r1 > nrow) r1 = nrow;
                if (r0 < r1)
                {
                    rmfe_dgemm_sub(F + (size_t)k1 * ld + k1, ld,
                                   F + (size_t)k1 * ld + k0, ld,
                                   F + (size_t)k0 * ld + k1, ld,
                                   r0, r1, 0, nrow, kb);
                    if (k1 == bs && m > 0 && sn->spine_cb)
                    {
                        for (_uint_t r = r0; r < r1; ++r)
                            memcpy(sn->spine_cb + (size_t)r * sn->cb_ld, F + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
                    }
                }
            }
            if (k1 < bs)
                rmfe_barrier(p, nth);
        }

        /* 5. Parallel extraction of u_data & l_data (or direct-to-flat CSR); spine_cb already copied in last panel */
        {
            if (p->extract_to_flat)
            {
                const _uint_t * __restrict u_ap = ctx->lu_u_ap;
                const uint16_t * __restrict u_loc = p->u_loc_col;
                double * __restrict u_ax = ctx->lu_u_ax;
                double * __restrict l_ax = ctx->lu_l_ax;
                const _uint_t * __restrict l_dst = p->l_ext_dst;
                const uint16_t * __restrict l_r = p->l_ext_r;
                const uint16_t * __restrict l_c = p->l_ext_c;
                _uint_t u0 = ((_uint_t)tid * bs) / (_uint_t)nth;
                _uint_t u1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)nth;
                for (_uint_t r = u0; r < u1; ++r)
                {
                    _uint_t row = sn->s0 + r;
                    const double * __restrict fr = F + (size_t)r * ld;
                    _uint_t q = u_ap[row], qe = u_ap[row + 1];
                    for (; q < qe; ++q) u_ax[q] = fr[u_loc[q]];
                }
                _uint_t e0 = sn->l_ext_off + (_uint_t)(((size_t)tid * sn->l_ext_cnt) / (size_t)nth);
                _uint_t e1 = sn->l_ext_off + (_uint_t)(((size_t)(tid + 1) * sn->l_ext_cnt) / (size_t)nth);
                for (_uint_t e = e0; e < e1; ++e)
                    l_ax[l_dst[e]] = F[(size_t)l_r[e] * ld + l_c[e]];
            }
            else
            {
                _uint_t u0 = ((_uint_t)tid * bs) / (_uint_t)nth;
                _uint_t u1 = ((_uint_t)(tid + 1) * bs) / (_uint_t)nth;
                for (_uint_t r = u0; r < u1; ++r)
                    memcpy(sn->u_data + (size_t)r * sn->u_ld, F + (size_t)r * ld, (size_t)dim * sizeof(double));
                _uint_t l0 = ((_uint_t)tid * dim) / (_uint_t)nth;
                _uint_t l1 = ((_uint_t)(tid + 1) * dim) / (_uint_t)nth;
                for (_uint_t r = l0; r < l1; ++r)
                    memcpy(sn->l_data + (size_t)r * sn->l_ld, F + (size_t)r * ld, (size_t)bs * sizeof(double));
            }
        }
        rmfe_barrier(p, nth);
    }
}

int nics_mf_factor_real_ext_serial(NicsLUContext *ctx, const _double_t *ax)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    _uint_t s, sing_row = 0;
    int check_stab = ctx->par_check_piv_stab;
    int ret = NICS_OK;

    if (!p) return NICS_ERR_NOT_ANALYZED;
    if (rmfe_ensure_worker(p, 0, p->max_sub_cb, p->max_front_d) != NICS_OK)
        return NICS_ERR_OOM;
    for (s = 0; s < p->n_subtrees; ++s)
    {
        ret = rmfe_run_subtree(ctx, p, p->subtrees[s], 0, ax, 0, check_stab, &sing_row);
        if (ret != NICS_OK) { ctx->stat[18] = (double)sing_row; return ret; }
    }
    for (s = 0; s < p->n_spine; ++s)
    {
        _uint_t sid = p->spine_list[s];
        const NicsRMFESN *sn = &p->sns[sid];
        double *cc_local[128];
        double **cc = (sn->n_child <= 128) ? cc_local : (double **)malloc((size_t)sn->n_child * sizeof(double *));
        if (!cc) return NICS_ERR_OOM;
        for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            cc[ci] = p->sns[p->children[sn->ch_off + ci]].spine_cb;
        if (rmfe_ensure_worker(p, 0, 16, (size_t)(sn->bs + sn->m) * (size_t)sn->f_ld) != NICS_OK)
        {
            if (cc != cc_local) free(cc);
            return NICS_ERR_OOM;
        }
        ret = rmfe_factor_front_serial(ctx, p, sn, p->front_bufs[0], ax, cc, sn->spine_cb, check_stab, &sing_row);
        if (cc != cc_local) free(cc);
        if (ret != NICS_OK) { ctx->stat[18] = (double)sing_row; return ret; }
    }

    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0;
    return NICS_OK;
}

int nics_mf_factor_real_ext_parallel(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    int ret;
    if (!p) return NICS_ERR_NOT_ANALYZED;
    if (threads <= 1 || !ctx->threads_created || ctx->pool_size <= 1)
    {
        ctx->active_threads = 1;
        return nics_mf_factor_real_ext_serial(ctx, ax);
    }
    ctx->active_threads = (threads < ctx->pool_size) ? threads : ctx->pool_size;
    ctx->par_ax = ax;
    p->par_check_stab = ctx->par_check_piv_stab;
    p->par_sub_next = 0;
    p->par_bar_cnt = 0;
    p->par_bar_gen = 0;
    p->par_bar_waiters = 0;
    p->par_err = NICS_OK;
    p->par_err_slot[0] = NICS_OK;
    p->par_err_slot[1] = NICS_OK;
    p->par_sing_row = 0;

    ret = nics_parallel_dispatch(ctx, NICS_JOB_MF_REAL_EXT);
    if (ret != NICS_OK) return ret;
    if (p->par_err == NICS_OK)
    {
        if (p->par_err_slot[0] != NICS_OK) p->par_err = p->par_err_slot[0];
        else if (p->par_err_slot[1] != NICS_OK) p->par_err = p->par_err_slot[1];
    }
    if (p->par_err != NICS_OK)
    {
        ctx->stat[18] = (double)p->par_sing_row;
        return p->par_err;
    }

    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0;
    return NICS_OK;
}

/* ============================================================================
 * 2-Barrier Parallel Hybrid Solve + Lazy Flat Sync
 * ============================================================================ */

static void rmfe_solve_front_fwd(
    const NicsRMFESN *sn, double * __restrict y,
    const _int_t * __restrict sp_map, double * __restrict sp_acc)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, r, c, i;
    const double *L = sn->l_data;

    if (bs == 1U)
    {
        double ys = y[s0];
        if (m > 0U && ys != 0.0)
        {
            const _uint_t * __restrict cols = sn->cols;
            const double * __restrict l1 = L + 1U;
            if (!sp_acc)
            {
                for (i = 0; i < m; ++i)
                    y[cols[i]] -= l1[i] * ys;
            }
            else
            {
                for (i = 0; i < m; ++i)
                {
                    _uint_t row = cols[i];
                    double val = l1[i] * ys;
                    if (sp_map[row] >= 0) sp_acc[sp_map[row]] += val;
                    else y[row] -= val;
                }
            }
        }
        return;
    }

    for (r = 1; r < bs; ++r)
    {
        const double *lr = L + (size_t)r * sn->l_ld;
        double sum = 0.0;
        c = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if (r >= 8U)
        {
            __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
            for (; c + 7U < r; c += 8U)
            {
                a0 = _mm256_fmadd_pd(_mm256_loadu_pd(lr + c),      _mm256_loadu_pd(y + s0 + c),      a0);
                a1 = _mm256_fmadd_pd(_mm256_loadu_pd(lr + c + 4U), _mm256_loadu_pd(y + s0 + c + 4U), a1);
            }
            double t[4]; _mm256_storeu_pd(t, _mm256_add_pd(a0, a1));
            sum = (t[0] + t[1]) + (t[2] + t[3]);
        }
#endif
        for (; c < r; ++c) sum += lr[c] * y[s0 + c];
        y[s0 + r] -= sum;
    }

    if (m > 0)
    {
        const _uint_t * __restrict cols = sn->cols;
        const _uint_t l_ld = sn->l_ld;
        const double * __restrict ys_ptr = y + s0;
        i = 0;
        if (!sp_acc)
        {
            if (bs >= 4U && m >= 4U)
            {
                for (; i + 3U < m; i += 4U)
                {
                    const double *l0 = L + (size_t)(bs + i) * l_ld;
                    const double *l1 = l0 + l_ld;
                    const double *l2 = l1 + l_ld;
                    const double *l3 = l2 + l_ld;
                    double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                    c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    {
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                        for (; c + 3U < bs; c += 4U)
                        {
                            __m256d yv = _mm256_loadu_pd(ys_ptr + c);
                            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(l0 + c), yv, a0);
                            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(l1 + c), yv, a1);
                            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(l2 + c), yv, a2);
                            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(l3 + c), yv, a3);
                        }
                        double t[4];
                        _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
                    }
#endif
                    for (; c < bs; ++c)
                    {
                        double yv = ys_ptr[c];
                        s0v += l0[c] * yv; s1v += l1[c] * yv;
                        s2v += l2[c] * yv; s3v += l3[c] * yv;
                    }
                    y[cols[i]]      -= s0v;
                    y[cols[i + 1U]] -= s1v;
                    y[cols[i + 2U]] -= s2v;
                    y[cols[i + 3U]] -= s3v;
                }
            }
            for (; i < m; ++i)
            {
                const double *lr = L + (size_t)(bs + i) * l_ld;
                double sum = 0.0;
                c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                if (bs >= 4U)
                {
                    __m256d acc = _mm256_setzero_pd();
                    for (; c + 3U < bs; c += 4U)
                        acc = _mm256_fmadd_pd(_mm256_loadu_pd(lr + c), _mm256_loadu_pd(ys_ptr + c), acc);
                    double t[4]; _mm256_storeu_pd(t, acc);
                    sum = (t[0] + t[1]) + (t[2] + t[3]);
                }
#endif
                for (; c < bs; ++c) sum += lr[c] * ys_ptr[c];
                y[cols[i]] -= sum;
            }
        }
        else
        {
            if (bs >= 4U && m >= 4U)
            {
                for (; i + 3U < m; i += 4U)
                {
                    const double *l0 = L + (size_t)(bs + i) * l_ld;
                    const double *l1 = l0 + l_ld;
                    const double *l2 = l1 + l_ld;
                    const double *l3 = l2 + l_ld;
                    double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
                    c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    {
                        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                        for (; c + 3U < bs; c += 4U)
                        {
                            __m256d yv = _mm256_loadu_pd(ys_ptr + c);
                            a0 = _mm256_fmadd_pd(_mm256_loadu_pd(l0 + c), yv, a0);
                            a1 = _mm256_fmadd_pd(_mm256_loadu_pd(l1 + c), yv, a1);
                            a2 = _mm256_fmadd_pd(_mm256_loadu_pd(l2 + c), yv, a2);
                            a3 = _mm256_fmadd_pd(_mm256_loadu_pd(l3 + c), yv, a3);
                        }
                        double t[4];
                        _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
                    }
#endif
                    for (; c < bs; ++c)
                    {
                        double yv = ys_ptr[c];
                        s0v += l0[c] * yv; s1v += l1[c] * yv;
                        s2v += l2[c] * yv; s3v += l3[c] * yv;
                    }
                    _uint_t r0 = cols[i], r1 = cols[i + 1U], r2 = cols[i + 2U], r3 = cols[i + 3U];
                    if (sp_map[r0] >= 0) sp_acc[sp_map[r0]] += s0v; else y[r0] -= s0v;
                    if (sp_map[r1] >= 0) sp_acc[sp_map[r1]] += s1v; else y[r1] -= s1v;
                    if (sp_map[r2] >= 0) sp_acc[sp_map[r2]] += s2v; else y[r2] -= s2v;
                    if (sp_map[r3] >= 0) sp_acc[sp_map[r3]] += s3v; else y[r3] -= s3v;
                }
            }
            for (; i < m; ++i)
            {
                const double *lr = L + (size_t)(bs + i) * l_ld;
                double sum = 0.0;
                c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                if (bs >= 4U)
                {
                    __m256d acc = _mm256_setzero_pd();
                    for (; c + 3U < bs; c += 4U)
                        acc = _mm256_fmadd_pd(_mm256_loadu_pd(lr + c), _mm256_loadu_pd(ys_ptr + c), acc);
                    double t[4]; _mm256_storeu_pd(t, acc);
                    sum = (t[0] + t[1]) + (t[2] + t[3]);
                }
#endif
                for (; c < bs; ++c) sum += lr[c] * ys_ptr[c];
                _uint_t row = cols[i];
                if (sp_map[row] >= 0) sp_acc[sp_map[row]] += sum;
                else y[row] -= sum;
            }
        }
    }
}

static void rmfe_solve_front_bwd(
    const NicsRMFESN *sn, const double * __restrict diag_inv,
    double * __restrict y, double * __restrict tmp)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, ru, c, i;
    const double *U = sn->u_data;

    if (bs == 1U)
    {
        double sum = 0.0;
        if (m > 0U)
        {
            const _uint_t * __restrict cols = sn->cols;
            const double *u12 = U + 1U;
            for (i = 0; i < m; ++i) sum += u12[i] * y[cols[i]];
        }
        y[s0] = (y[s0] - sum) * diag_inv[s0];
        return;
    }

    if (m > 0)
    {
        const _uint_t * __restrict cols = sn->cols;
        for (i = 0; i < m; ++i) tmp[i] = y[cols[i]];
    }

    if (m >= 4U && bs >= 4U)
    {
        ru = bs;
        while (ru >= 4U)
        {
            _uint_t ru0 = ru - 1U, ru1 = ru - 2U, ru2 = ru - 3U, ru3 = ru - 4U;
            const double *u0 = U + (size_t)ru0 * sn->u_ld;
            const double *u1 = U + (size_t)ru1 * sn->u_ld;
            const double *u2 = U + (size_t)ru2 * sn->u_ld;
            const double *u3 = U + (size_t)ru3 * sn->u_ld;
            const double *u12_0 = u0 + bs, *u12_1 = u1 + bs;
            const double *u12_2 = u2 + bs, *u12_3 = u3 + bs;
            double s0v = 0.0, s1v = 0.0, s2v = 0.0, s3v = 0.0;
            i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            {
                __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
                __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
                for (; i + 3U < m; i += 4U)
                {
                    __m256d yv = _mm256_loadu_pd(tmp + i);
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(u12_0 + i), yv, a0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(u12_1 + i), yv, a1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(u12_2 + i), yv, a2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(u12_3 + i), yv, a3);
                }
                {
                    double t[4];
                    _mm256_storeu_pd(t, a0); s0v = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a1); s1v = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a2); s2v = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a3); s3v = (t[0] + t[1]) + (t[2] + t[3]);
                }
            }
#endif
            for (; i < m; ++i)
            {
                double yv = tmp[i];
                s0v += u12_0[i] * yv; s1v += u12_1[i] * yv;
                s2v += u12_2[i] * yv; s3v += u12_3[i] * yv;
            }
            for (c = ru0 + 1U; c < bs; ++c) s0v += u0[c] * y[s0 + c];
            y[s0 + ru0] = (y[s0 + ru0] - s0v) * diag_inv[s0 + ru0];
            for (c = ru1 + 1U; c < bs; ++c) s1v += u1[c] * y[s0 + c];
            y[s0 + ru1] = (y[s0 + ru1] - s1v) * diag_inv[s0 + ru1];
            for (c = ru2 + 1U; c < bs; ++c) s2v += u2[c] * y[s0 + c];
            y[s0 + ru2] = (y[s0 + ru2] - s2v) * diag_inv[s0 + ru2];
            for (c = ru3 + 1U; c < bs; ++c) s3v += u3[c] * y[s0 + c];
            y[s0 + ru3] = (y[s0 + ru3] - s3v) * diag_inv[s0 + ru3];
            ru -= 4U;
        }
    }
    else
    {
        ru = bs;
    }

    for (; ru > 0; )
    {
        --ru;
        const double *ur = U + (size_t)ru * sn->u_ld;
        double sum = 0.0;
        if (m > 0)
        {
            const double *u12 = ur + bs;
            i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            if (m >= 4)
            {
                __m256d acc = _mm256_setzero_pd();
                for (; i + 3 < m; i += 4)
                    acc = _mm256_fmadd_pd(_mm256_loadu_pd(u12 + i), _mm256_loadu_pd(tmp + i), acc);
                double t[4]; _mm256_storeu_pd(t, acc);
                sum = (t[0] + t[1]) + (t[2] + t[3]);
            }
#endif
            for (; i < m; ++i) sum += u12[i] * tmp[i];
        }
        for (c = ru + 1; c < bs; ++c) sum += ur[c] * y[s0 + c];
        y[s0 + ru] = (y[s0 + ru] - sum) * diag_inv[s0 + ru];
    }
}

void nics_mf_solve_real_ext_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    double *y = p->solve_y;
    int nth = ctx->active_threads;
    _uint_t nsp = p->n_spine_rows;
    double *sp_acc = p->sp_upd[tid];
    double tmp_local[512];
    double *tmp = (p->max_m <= 512U) ? tmp_local : (double *)malloc((size_t)p->max_m * sizeof(double));

    if (!sp_acc && nsp > 0)
    {
        sp_acc = (double *)calloc((size_t)nsp, sizeof(double));
        p->sp_upd[tid] = sp_acc;
    }
    else if (sp_acc && nsp > 0)
    {
        memset(sp_acc, 0, (size_t)nsp * sizeof(double));
    }

    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1];
        for (_uint_t q = ss; q < se; ++q)
            rmfe_solve_front_fwd(&p->sns[p->sub_sns[q]], y, p->spine_map, sp_acc);
    }

    rmfe_barrier(p, nth);

    if (tid == 0)
    {
        for (int t = 0; t < nth; ++t)
        {
            const double *sa = p->sp_upd[t];
            if (!sa) continue;
            for (_uint_t j = 0; j < nsp; ++j)
                y[p->spine_rows[j]] -= sa[j];
        }
        for (_uint_t s = 0; s < p->n_spine; ++s)
            rmfe_solve_front_fwd(&p->sns[p->spine_list[s]], y, NULL, NULL);
        for (_uint_t s = p->n_spine; s > 0; --s)
            rmfe_solve_front_bwd(&p->sns[p->spine_list[s - 1]], ctx->diag_inv, y, tmp);
        __atomic_store_n(&p->par_sub_next, 0, __ATOMIC_RELEASE);
    }

    rmfe_barrier(p, nth);

    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1];
        for (_uint_t q = se; q > ss; --q)
            rmfe_solve_front_bwd(&p->sns[p->sub_sns[q - 1]], ctx->diag_inv, y, tmp);
    }

    if (tmp != tmp_local) free(tmp);
}

int nics_mf_solve_real_ext(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    _uint_t n = ctx->n, k, s;
    double *y;
    (void)trans;

    if (!p || !ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    if (p->extract_to_flat) return nics_solve_real(ctx, b, x);
    y = p->solve_y;

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_r = ctx->row_perm[k];
        double rs = ctx->row_scale ? ctx->row_scale[orig_r] : 1.0;
        y[k] = rs * b[orig_r];
    }

    if (ctx->btf_active && ctx->btf_has_f && p->n_blks > 0)
    {
        for (_uint_t blk = 0; blk < p->n_blks; ++blk)
        {
            _uint_t ks = ctx->btf_ptr[blk], ke = ctx->btf_ptr[blk + 1];
            _uint_t fs = p->blk_f_start[blk], fe = p->blk_f_end[blk];
            for (k = ks; k < ke; ++k)
            {
                double sum = 0.0;
                for (_uint_t fp = ctx->btf_f_ap[k]; fp < ctx->btf_f_ap[k + 1]; ++fp)
                    sum += ctx->btf_f_ax[fp] * y[ctx->btf_f_step[fp]];
                y[k] -= sum;
            }
            for (s = fs; s < fe; ++s)
                rmfe_solve_front_fwd(&p->sns[s], y, NULL, NULL);
            for (s = fe; s > fs; --s)
                rmfe_solve_front_bwd(&p->sns[s - 1], ctx->diag_inv, y, p->solve_tmp);
        }
    }
    else if (ctx->threads_created && ctx->pool_size > 1 &&
             p->n_subtrees >= 2 && (ctx->nnz_l + ctx->nnz_u) >= 2000000ULL &&
             (ctx->active_threads > 1 || ctx->cfg[13] == 0.0))
    {
        int use_t = (ctx->active_threads > 1) ? ctx->active_threads : ctx->pool_size;
        if (use_t > ctx->pool_size) use_t = ctx->pool_size;
        ctx->active_threads = use_t;
        p->par_sub_next = 0;
        p->par_bar_cnt = 0;
        p->par_bar_gen = 0;
        p->par_bar_waiters = 0;
        nics_parallel_dispatch(ctx, NICS_JOB_MF_SOLVE_REAL_EXT);
    }
    else
    {
        for (s = 0; s < p->nsn; ++s)
            rmfe_solve_front_fwd(&p->sns[s], y, NULL, NULL);
        for (s = p->nsn; s > 0; --s)
            rmfe_solve_front_bwd(&p->sns[s - 1], ctx->diag_inv, y, p->solve_tmp);
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_c = ctx->col_perm[k];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        x[orig_c] = cs * y[k];
    }
    return NICS_OK;
}

void nics_mf_sync_real_ext_to_flat(NicsLUContext *ctx)
{
    NicsRMFEPlan *p = (NicsRMFEPlan *)ctx->mf_plan;
    _uint_t s;
    if (!p || !ctx->use_flat_lu) return;
    if (p->extract_to_flat) { ctx->mf_dirty = 0; return; }
    if (!ctx->mf_dirty && ctx->lu_l_ap && ctx->lu_u_ap && ctx->lu_l_ai && ctx->lu_u_ai && ctx->lu_l_ax && ctx->lu_u_ax)
        return;

    if (!ctx->lu_l_ap || !ctx->lu_u_ap || !ctx->lu_l_ai || !ctx->lu_u_ai || !ctx->lu_l_ax || !ctx->lu_u_ax)
    {
        if (nics_materialize_sym_flat_pattern(ctx) != NICS_OK) return;
    }

    for (s = 0; s < p->nsn; ++s)
    {
        const NicsRMFESN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, r;
        const double *U = sn->u_data, *L = sn->l_data;

        for (r = 0; r < bs; ++r)
        {
            _uint_t row = s0 + r;
            _uint_t us = ctx->lu_u_ap[row], ue = ctx->lu_u_ap[row + 1];
            const double *ur = U + (size_t)r * sn->u_ld;
            _uint_t q = us, j = 0;
            while (q < ue && ctx->lu_u_ai[q] < s0 + bs)
            {
                ctx->lu_u_ax[q] = ur[ctx->lu_u_ai[q] - s0];
                q++;
            }
            while (q < ue && j < m)
            {
                _uint_t uc = ctx->lu_u_ai[q], sc = sn->cols[j];
                if (uc == sc) { ctx->lu_u_ax[q] = ur[bs + j]; q++; j++; }
                else if (sc < uc) j++;
                else q++;
            }
        }
        for (r = 0; r < bs; ++r)
        {
            _uint_t row = s0 + r;
            _uint_t ls = ctx->lu_l_ap[row], le = ctx->lu_l_ap[row + 1];
            const double *lr = L + (size_t)r * sn->l_ld;
            for (_uint_t q = ls; q < le; ++q)
            {
                _uint_t lc = ctx->lu_l_ai[q];
                if (lc >= s0 && lc < row) ctx->lu_l_ax[q] = lr[lc - s0];
            }
        }
    }

    for (s = 0; s < p->nsn; ++s)
    {
        const NicsRMFESN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, i;
        const double *L = sn->l_data;
        for (i = 0; i < m; ++i)
        {
            _uint_t row = sn->cols[i];
            _uint_t ls = ctx->lu_l_ap[row], le = ctx->lu_l_ap[row + 1];
            const double *lr = L + (size_t)(bs + i) * sn->l_ld;
            _uint_t lo = ls, hi = le;
            while (lo < hi)
            {
                _uint_t mid = lo + ((hi - lo) >> 1);
                if (ctx->lu_l_ai[mid] < s0) lo = mid + 1;
                else hi = mid;
            }
            for (_uint_t q = lo; q < le; ++q)
            {
                _uint_t lc = ctx->lu_l_ai[q];
                if (lc >= s0 + bs) break;
                ctx->lu_l_ax[q] = lr[lc - s0];
            }
        }
    }
    ctx->mf_dirty = 0;
}

int nics_mf_real_ext_is_flat(const NicsLUContext *ctx)
{
    if (!ctx || !ctx->mf_plan) return 0;
    return ((const NicsRMFEPlan *)ctx->mf_plan)->extract_to_flat ? 1 : 0;
}
