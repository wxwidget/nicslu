/*
 * nicslu_mf_complex.c
 *
 * High-performance Split-Complex Multifrontal Supernodal LU engine with:
 *   - Runtime-dispatched AVX-512F ZMM (4x16 split-complex ZGEMM + ZTRSM + extend-add)
 *   - AVX2+FMA and portable scalar fallbacks (clean under -DNO_FMA / nofma target)
 *   - Full support for MC64 / static scaling and BTF SCC blocks
 *   - Bottom-up lock-free subtree parallelism + DGETRF parallel spine panels
 *   - Hybrid parallel complex triangular solve + lazy flat CSR sync for GetFactors/Refine
 */

#include "hyperlu_internal.h"
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && (defined(__GNUC__) || defined(__clang__))
#define NICS_CMF_CAN_AVX512 1
static int cmf_use_avx512f(void)
{
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
}

__attribute__((target("avx512f,fma")))
static inline void cmf_zgemm_4x16_zmm(
    double * __restrict Cr, double * __restrict Ci, size_t ldc,
    const double * __restrict Ar, const double * __restrict Ai, size_t lda,
    const double * __restrict Br, const double * __restrict Bi, size_t ldb,
    _uint_t klen)
{
    const double * __restrict a0r = Ar, * __restrict a0i = Ai;
    const double * __restrict a1r = Ar + lda, * __restrict a1i = Ai + lda;
    const double * __restrict a2r = a1r + lda, * __restrict a2i = a1i + lda;
    const double * __restrict a3r = a2r + lda, * __restrict a3i = a2i + lda;
    double * __restrict c0r = Cr, * __restrict c0i = Ci;
    double * __restrict c1r = c0r + ldc, * __restrict c1i = c0i + ldc;
    double * __restrict c2r = c1r + ldc, * __restrict c2i = c1i + ldc;
    double * __restrict c3r = c2r + ldc, * __restrict c3i = c2i + ldc;

    __m512d r00 = _mm512_loadu_pd(c0r), r01 = _mm512_loadu_pd(c0r + 8);
    __m512d i00 = _mm512_loadu_pd(c0i), i01 = _mm512_loadu_pd(c0i + 8);
    __m512d r10 = _mm512_loadu_pd(c1r), r11 = _mm512_loadu_pd(c1r + 8);
    __m512d i10 = _mm512_loadu_pd(c1i), i11 = _mm512_loadu_pd(c1i + 8);
    __m512d r20 = _mm512_loadu_pd(c2r), r21 = _mm512_loadu_pd(c2r + 8);
    __m512d i20 = _mm512_loadu_pd(c2i), i21 = _mm512_loadu_pd(c2i + 8);
    __m512d r30 = _mm512_loadu_pd(c3r), r31 = _mm512_loadu_pd(c3r + 8);
    __m512d i30 = _mm512_loadu_pd(c3i), i31 = _mm512_loadu_pd(c3i + 8);

    _uint_t k;
    for (k = 0; k < klen; ++k)
    {
        const double * __restrict bkr = Br + (size_t)k * ldb;
        const double * __restrict bki = Bi + (size_t)k * ldb;
        __m512d br0 = _mm512_loadu_pd(bkr), br1 = _mm512_loadu_pd(bkr + 8);
        __m512d bi0 = _mm512_loadu_pd(bki), bi1 = _mm512_loadu_pd(bki + 8);
        __m512d ar, ai;

        ar = _mm512_set1_pd(a0r[k]); ai = _mm512_set1_pd(a0i[k]);
        r00 = _mm512_fnmadd_pd(ar, br0, r00); r00 = _mm512_fmadd_pd (ai, bi0, r00);
        i00 = _mm512_fnmadd_pd(ar, bi0, i00); i00 = _mm512_fnmadd_pd(ai, br0, i00);
        r01 = _mm512_fnmadd_pd(ar, br1, r01); r01 = _mm512_fmadd_pd (ai, bi1, r01);
        i01 = _mm512_fnmadd_pd(ar, bi1, i01); i01 = _mm512_fnmadd_pd(ai, br1, i01);

        ar = _mm512_set1_pd(a1r[k]); ai = _mm512_set1_pd(a1i[k]);
        r10 = _mm512_fnmadd_pd(ar, br0, r10); r10 = _mm512_fmadd_pd (ai, bi0, r10);
        i10 = _mm512_fnmadd_pd(ar, bi0, i10); i10 = _mm512_fnmadd_pd(ai, br0, i10);
        r11 = _mm512_fnmadd_pd(ar, br1, r11); r11 = _mm512_fmadd_pd (ai, bi1, r11);
        i11 = _mm512_fnmadd_pd(ar, bi1, i11); i11 = _mm512_fnmadd_pd(ai, br1, i11);

        ar = _mm512_set1_pd(a2r[k]); ai = _mm512_set1_pd(a2i[k]);
        r20 = _mm512_fnmadd_pd(ar, br0, r20); r20 = _mm512_fmadd_pd (ai, bi0, r20);
        i20 = _mm512_fnmadd_pd(ar, bi0, i20); i20 = _mm512_fnmadd_pd(ai, br0, i20);
        r21 = _mm512_fnmadd_pd(ar, br1, r21); r21 = _mm512_fmadd_pd (ai, bi1, r21);
        i21 = _mm512_fnmadd_pd(ar, bi1, i21); i21 = _mm512_fnmadd_pd(ai, br1, i21);

        ar = _mm512_set1_pd(a3r[k]); ai = _mm512_set1_pd(a3i[k]);
        r30 = _mm512_fnmadd_pd(ar, br0, r30); r30 = _mm512_fmadd_pd (ai, bi0, r30);
        i30 = _mm512_fnmadd_pd(ar, bi0, i30); i30 = _mm512_fnmadd_pd(ai, br0, i30);
        r31 = _mm512_fnmadd_pd(ar, br1, r31); r31 = _mm512_fmadd_pd (ai, bi1, r31);
        i31 = _mm512_fnmadd_pd(ar, bi1, i31); i31 = _mm512_fnmadd_pd(ai, br1, i31);
    }

    _mm512_storeu_pd(c0r, r00); _mm512_storeu_pd(c0r + 8, r01);
    _mm512_storeu_pd(c0i, i00); _mm512_storeu_pd(c0i + 8, i01);
    _mm512_storeu_pd(c1r, r10); _mm512_storeu_pd(c1r + 8, r11);
    _mm512_storeu_pd(c1i, i10); _mm512_storeu_pd(c1i + 8, i11);
    _mm512_storeu_pd(c2r, r20); _mm512_storeu_pd(c2r + 8, r21);
    _mm512_storeu_pd(c2i, i20); _mm512_storeu_pd(c2i + 8, i21);
    _mm512_storeu_pd(c3r, r30); _mm512_storeu_pd(c3r + 8, r31);
    _mm512_storeu_pd(c3i, i30); _mm512_storeu_pd(c3i + 8, i31);
}

__attribute__((target("avx512f,fma")))
static void cmf_zgemm_sub_avx512(
    double * __restrict Cr, double * __restrict Ci, size_t ldc,
    const double * __restrict Ar, const double * __restrict Ai, size_t lda,
    const double * __restrict Br, const double * __restrict Bi, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    const _uint_t NC = 96U;
    _uint_t jb;
    for (jb = j0; jb < j1; jb += NC)
    {
        _uint_t je = jb + NC;
        if (je > j1) je = j1;
        _uint_t i = i0;
        for (; i + 3 < i1; i += 4)
        {
            _uint_t j = jb;
            for (; j + 15 < je; j += 16)
            {
                cmf_zgemm_4x16_zmm(
                    Cr + (size_t)i * ldc + j, Ci + (size_t)i * ldc + j, ldc,
                    Ar + (size_t)i * lda,     Ai + (size_t)i * lda,     lda,
                    Br + j,                   Bi + j,                   ldb, klen);
            }
            for (; j + 7 < je; j += 8)
            {
                double *c0r = Cr + (size_t)i * ldc + j, *c0i = Ci + (size_t)i * ldc + j;
                double *c1r = c0r + ldc, *c1i = c0i + ldc;
                double *c2r = c1r + ldc, *c2i = c1i + ldc;
                double *c3r = c2r + ldc, *c3i = c2i + ldc;
                __m512d r0 = _mm512_loadu_pd(c0r), i0v = _mm512_loadu_pd(c0i);
                __m512d r1 = _mm512_loadu_pd(c1r), i1v = _mm512_loadu_pd(c1i);
                __m512d r2 = _mm512_loadu_pd(c2r), i2v = _mm512_loadu_pd(c2i);
                __m512d r3 = _mm512_loadu_pd(c3r), i3v = _mm512_loadu_pd(c3i);
                const double *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
                const double *a1r = a0r + lda, *a1i = a0i + lda;
                const double *a2r = a1r + lda, *a2i = a1i + lda;
                const double *a3r = a2r + lda, *a3i = a2i + lda;
                _uint_t k;
                for (k = 0; k < klen; ++k)
                {
                    __m512d br = _mm512_loadu_pd(Br + (size_t)k * ldb + j);
                    __m512d bi = _mm512_loadu_pd(Bi + (size_t)k * ldb + j);
                    __m512d ar, ai;
                    ar = _mm512_set1_pd(a0r[k]); ai = _mm512_set1_pd(a0i[k]);
                    r0 = _mm512_fnmadd_pd(ar, br, r0); r0 = _mm512_fmadd_pd (ai, bi, r0);
                    i0v= _mm512_fnmadd_pd(ar, bi, i0v);i0v= _mm512_fnmadd_pd(ai, br, i0v);
                    ar = _mm512_set1_pd(a1r[k]); ai = _mm512_set1_pd(a1i[k]);
                    r1 = _mm512_fnmadd_pd(ar, br, r1); r1 = _mm512_fmadd_pd (ai, bi, r1);
                    i1v= _mm512_fnmadd_pd(ar, bi, i1v);i1v= _mm512_fnmadd_pd(ai, br, i1v);
                    ar = _mm512_set1_pd(a2r[k]); ai = _mm512_set1_pd(a2i[k]);
                    r2 = _mm512_fnmadd_pd(ar, br, r2); r2 = _mm512_fmadd_pd (ai, bi, r2);
                    i2v= _mm512_fnmadd_pd(ar, bi, i2v);i2v= _mm512_fnmadd_pd(ai, br, i2v);
                    ar = _mm512_set1_pd(a3r[k]); ai = _mm512_set1_pd(a3i[k]);
                    r3 = _mm512_fnmadd_pd(ar, br, r3); r3 = _mm512_fmadd_pd (ai, bi, r3);
                    i3v= _mm512_fnmadd_pd(ar, bi, i3v);i3v= _mm512_fnmadd_pd(ai, br, i3v);
                }
                _mm512_storeu_pd(c0r, r0); _mm512_storeu_pd(c0i, i0v);
                _mm512_storeu_pd(c1r, r1); _mm512_storeu_pd(c1i, i1v);
                _mm512_storeu_pd(c2r, r2); _mm512_storeu_pd(c2i, i2v);
                _mm512_storeu_pd(c3r, r3); _mm512_storeu_pd(c3i, i3v);
            }
            for (; j < je; ++j)
            {
                double r0 = Cr[(size_t)i*ldc+j], i0v = Ci[(size_t)i*ldc+j];
                double r1 = Cr[(size_t)(i+1)*ldc+j], i1v = Ci[(size_t)(i+1)*ldc+j];
                double r2 = Cr[(size_t)(i+2)*ldc+j], i2v = Ci[(size_t)(i+2)*ldc+j];
                double r3 = Cr[(size_t)(i+3)*ldc+j], i3v = Ci[(size_t)(i+3)*ldc+j];
                _uint_t k;
                for (k = 0; k < klen; ++k)
                {
                    double br = Br[(size_t)k*ldb+j], bi = Bi[(size_t)k*ldb+j];
                    double ar, ai;
                    ar = Ar[(size_t)i*lda+k]; ai = Ai[(size_t)i*lda+k];
                    r0 -= (ar*br - ai*bi); i0v -= (ar*bi + ai*br);
                    ar = Ar[(size_t)(i+1)*lda+k]; ai = Ai[(size_t)(i+1)*lda+k];
                    r1 -= (ar*br - ai*bi); i1v -= (ar*bi + ai*br);
                    ar = Ar[(size_t)(i+2)*lda+k]; ai = Ai[(size_t)(i+2)*lda+k];
                    r2 -= (ar*br - ai*bi); i2v -= (ar*bi + ai*br);
                    ar = Ar[(size_t)(i+3)*lda+k]; ai = Ai[(size_t)(i+3)*lda+k];
                    r3 -= (ar*br - ai*bi); i3v -= (ar*bi + ai*br);
                }
                Cr[(size_t)i*ldc+j]=r0; Ci[(size_t)i*ldc+j]=i0v;
                Cr[(size_t)(i+1)*ldc+j]=r1; Ci[(size_t)(i+1)*ldc+j]=i1v;
                Cr[(size_t)(i+2)*ldc+j]=r2; Ci[(size_t)(i+2)*ldc+j]=i2v;
                Cr[(size_t)(i+3)*ldc+j]=r3; Ci[(size_t)(i+3)*ldc+j]=i3v;
            }
        }
        for (; i < i1; ++i)
        {
            double *cr = Cr + (size_t)i * ldc, *ci = Ci + (size_t)i * ldc;
            const double *ar_p = Ar + (size_t)i * lda, *ai_p = Ai + (size_t)i * lda;
            _uint_t j = jb;
            for (; j + 7 < je; j += 8)
            {
                __m512d rr = _mm512_loadu_pd(cr + j), ii = _mm512_loadu_pd(ci + j);
                _uint_t k;
                for (k = 0; k < klen; ++k)
                {
                    __m512d ar = _mm512_set1_pd(ar_p[k]), ai = _mm512_set1_pd(ai_p[k]);
                    __m512d br = _mm512_loadu_pd(Br + (size_t)k*ldb + j);
                    __m512d bi = _mm512_loadu_pd(Bi + (size_t)k*ldb + j);
                    rr = _mm512_fnmadd_pd(ar, br, rr); rr = _mm512_fmadd_pd (ai, bi, rr);
                    ii = _mm512_fnmadd_pd(ar, bi, ii); ii = _mm512_fnmadd_pd(ai, br, ii);
                }
                _mm512_storeu_pd(cr + j, rr); _mm512_storeu_pd(ci + j, ii);
            }
            for (; j < je; ++j)
            {
                double rr = cr[j], ii = ci[j];
                _uint_t k;
                for (k = 0; k < klen; ++k)
                {
                    double ar = ar_p[k], ai = ai_p[k];
                    double br = Br[(size_t)k*ldb+j], bi = Bi[(size_t)k*ldb+j];
                    rr -= (ar*br - ai*bi); ii -= (ar*bi + ai*br);
                }
                cr[j] = rr; ci[j] = ii;
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void cmf_ztrsm_u_avx512(
    double * __restrict Fr, double * __restrict Fi, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    _uint_t i, p;
    for (i = 1; i < kb; ++i)
    {
        double * __restrict ur = Fr + (size_t)(k0 + i) * ld;
        double * __restrict ui = Fi + (size_t)(k0 + i) * ld;
        for (p = 0; p < i; ++p)
        {
            double lr = ur[k0 + p], li = ui[k0 + p];
            if (lr != 0.0 || li != 0.0)
            {
                const double * __restrict pr = Fr + (size_t)(k0 + p) * ld;
                const double * __restrict pi = Fi + (size_t)(k0 + p) * ld;
                __m512d lrv = _mm512_set1_pd(lr), liv = _mm512_set1_pd(li);
                _uint_t j = c0;
                for (; j + 7 < c1; j += 8)
                {
                    __m512d tr = _mm512_loadu_pd(ur + j), ti = _mm512_loadu_pd(ui + j);
                    __m512d br = _mm512_loadu_pd(pr + j), bi = _mm512_loadu_pd(pi + j);
                    tr = _mm512_fnmadd_pd(lrv, br, tr); tr = _mm512_fmadd_pd (liv, bi, tr);
                    ti = _mm512_fnmadd_pd(lrv, bi, ti); ti = _mm512_fnmadd_pd(liv, br, ti);
                    _mm512_storeu_pd(ur + j, tr); _mm512_storeu_pd(ui + j, ti);
                }
                for (; j < c1; ++j)
                {
                    double br = pr[j], bi = pi[j];
                    ur[j] -= (lr * br - li * bi);
                    ui[j] -= (lr * bi + li * br);
                }
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void cmf_extend_add_avx512(
    double * __restrict Fr, double * __restrict Fi, size_t f_ld,
    const double * __restrict CBr, const double * __restrict CBi, size_t c_ld,
    const _uint_t * __restrict rel, _uint_t mc)
{
    _uint_t i, j;
    for (i = 0; i < mc; ++i)
    {
        _uint_t ri = rel[i];
        double * __restrict fr = Fr + (size_t)ri * f_ld;
        double * __restrict fi = Fi + (size_t)ri * f_ld;
        const double * __restrict cr = CBr + (size_t)i * c_ld;
        const double * __restrict ci = CBi + (size_t)i * c_ld;
        j = 0;
        for (; j + 7 < mc; j += 8)
        {
            if (rel[j + 7] == rel[j] + 7U)
            {
                _uint_t cj = rel[j];
                _mm512_storeu_pd(fr + cj, _mm512_add_pd(_mm512_loadu_pd(fr + cj), _mm512_loadu_pd(cr + j)));
                _mm512_storeu_pd(fi + cj, _mm512_add_pd(_mm512_loadu_pd(fi + cj), _mm512_loadu_pd(ci + j)));
                continue;
            }
            fr[rel[j]]     += cr[j];     fi[rel[j]]     += ci[j];
            fr[rel[j + 1]] += cr[j + 1]; fi[rel[j + 1]] += ci[j + 1];
            fr[rel[j + 2]] += cr[j + 2]; fi[rel[j + 2]] += ci[j + 2];
            fr[rel[j + 3]] += cr[j + 3]; fi[rel[j + 3]] += ci[j + 3];
            fr[rel[j + 4]] += cr[j + 4]; fi[rel[j + 4]] += ci[j + 4];
            fr[rel[j + 5]] += cr[j + 5]; fi[rel[j + 5]] += ci[j + 5];
            fr[rel[j + 6]] += cr[j + 6]; fi[rel[j + 6]] += ci[j + 6];
            fr[rel[j + 7]] += cr[j + 7]; fi[rel[j + 7]] += ci[j + 7];
        }
        for (; j < mc; ++j)
        {
            _uint_t cj = rel[j];
            fr[cj] += cr[j];
            fi[cj] += ci[j];
        }
    }
}
#endif

static void cmf_zgemm_sub(
    double * __restrict Cr, double * __restrict Ci, size_t ldc,
    const double * __restrict Ar, const double * __restrict Ai, size_t lda,
    const double * __restrict Br, const double * __restrict Bi, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    _uint_t i, k;
    if (i0 >= i1 || j0 >= j1 || klen == 0) return;

#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f())
    {
        cmf_zgemm_sub_avx512(Cr, Ci, ldc, Ar, Ai, lda, Br, Bi, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif

#if defined(__AVX2__) && defined(__FMA__)
    for (i = i0; i + 1 < i1; i += 2)
    {
        _uint_t jv = j0;
        double *c0r = Cr + (size_t)i * ldc, *c0i = Ci + (size_t)i * ldc;
        double *c1r = c0r + ldc, *c1i = c0i + ldc;
        const double *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
        const double *a1r = a0r + lda, *a1i = a0i + lda;
        for (; jv + 3 < j1; jv += 4)
        {
            __m256d r0 = _mm256_loadu_pd(c0r + jv), i0v = _mm256_loadu_pd(c0i + jv);
            __m256d r1 = _mm256_loadu_pd(c1r + jv), i1v = _mm256_loadu_pd(c1i + jv);
            for (k = 0; k < klen; ++k)
            {
                __m256d br = _mm256_loadu_pd(Br + (size_t)k * ldb + jv);
                __m256d bi = _mm256_loadu_pd(Bi + (size_t)k * ldb + jv);
                __m256d ar, ai;
                ar = _mm256_set1_pd(a0r[k]); ai = _mm256_set1_pd(a0i[k]);
                r0 = _mm256_fnmadd_pd(ar, br, r0); r0 = _mm256_fmadd_pd (ai, bi, r0);
                i0v= _mm256_fnmadd_pd(ar, bi, i0v);i0v= _mm256_fnmadd_pd(ai, br, i0v);
                ar = _mm256_set1_pd(a1r[k]); ai = _mm256_set1_pd(a1i[k]);
                r1 = _mm256_fnmadd_pd(ar, br, r1); r1 = _mm256_fmadd_pd (ai, bi, r1);
                i1v= _mm256_fnmadd_pd(ar, bi, i1v);i1v= _mm256_fnmadd_pd(ai, br, i1v);
            }
            _mm256_storeu_pd(c0r + jv, r0); _mm256_storeu_pd(c0i + jv, i0v);
            _mm256_storeu_pd(c1r + jv, r1); _mm256_storeu_pd(c1i + jv, i1v);
        }
        for (; jv < j1; ++jv)
        {
            double rr0 = c0r[jv], ii0 = c0i[jv], rr1 = c1r[jv], ii1 = c1i[jv];
            for (k = 0; k < klen; ++k)
            {
                double br = Br[(size_t)k*ldb+jv], bi = Bi[(size_t)k*ldb+jv];
                rr0 -= (a0r[k]*br - a0i[k]*bi); ii0 -= (a0r[k]*bi + a0i[k]*br);
                rr1 -= (a1r[k]*br - a1i[k]*bi); ii1 -= (a1r[k]*bi + a1i[k]*br);
            }
            c0r[jv] = rr0; c0i[jv] = ii0; c1r[jv] = rr1; c1i[jv] = ii1;
        }
    }
    for (; i < i1; ++i)
    {
        double *cr = Cr + (size_t)i * ldc, *ci = Ci + (size_t)i * ldc;
        const double *ar_p = Ar + (size_t)i * lda, *ai_p = Ai + (size_t)i * lda;
        _uint_t jv = j0;
        for (; jv + 3 < j1; jv += 4)
        {
            __m256d rr = _mm256_loadu_pd(cr + jv), ii = _mm256_loadu_pd(ci + jv);
            for (k = 0; k < klen; ++k)
            {
                __m256d ar = _mm256_set1_pd(ar_p[k]), ai = _mm256_set1_pd(ai_p[k]);
                __m256d br = _mm256_loadu_pd(Br + (size_t)k*ldb + jv);
                __m256d bi = _mm256_loadu_pd(Bi + (size_t)k*ldb + jv);
                rr = _mm256_fnmadd_pd(ar, br, rr); rr = _mm256_fmadd_pd (ai, bi, rr);
                ii = _mm256_fnmadd_pd(ar, bi, ii); ii = _mm256_fnmadd_pd(ai, br, ii);
            }
            _mm256_storeu_pd(cr + jv, rr); _mm256_storeu_pd(ci + jv, ii);
        }
        for (; jv < j1; ++jv)
        {
            double rr = cr[jv], ii = ci[jv];
            for (k = 0; k < klen; ++k)
            {
                double br = Br[(size_t)k*ldb+jv], bi = Bi[(size_t)k*ldb+jv];
                rr -= (ar_p[k]*br - ai_p[k]*bi); ii -= (ar_p[k]*bi + ai_p[k]*br);
            }
            cr[jv] = rr; ci[jv] = ii;
        }
    }
#else
    for (i = i0; i < i1; ++i)
    {
        double *cr = Cr + (size_t)i * ldc, *ci = Ci + (size_t)i * ldc;
        const double *ar_p = Ar + (size_t)i * lda, *ai_p = Ai + (size_t)i * lda;
        for (k = 0; k < klen; ++k)
        {
            double ar = ar_p[k], ai = ai_p[k];
            if (ar != 0.0 || ai != 0.0)
            {
                const double *br = Br + (size_t)k * ldb;
                const double *bi = Bi + (size_t)k * ldb;
                _uint_t j;
                for (j = j0; j < j1; ++j)
                {
                    cr[j] -= (ar * br[j] - ai * bi[j]);
                    ci[j] -= (ar * bi[j] + ai * br[j]);
                }
            }
        }
    }
#endif
}

static void cmf_ztrsm_u(
    double * __restrict Fr, double * __restrict Fi, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    _uint_t i, p, j;
    if (kb <= 1 || c0 >= c1) return;
#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f())
    {
        cmf_ztrsm_u_avx512(Fr, Fi, ld, k0, kb, c0, c1);
        return;
    }
#endif
    for (i = 1; i < kb; ++i)
    {
        double * __restrict ur = Fr + (size_t)(k0 + i) * ld;
        double * __restrict ui = Fi + (size_t)(k0 + i) * ld;
        for (p = 0; p < i; ++p)
        {
            double lr = ur[k0 + p], li = ui[k0 + p];
            if (lr != 0.0 || li != 0.0)
            {
                const double * __restrict pr = Fr + (size_t)(k0 + p) * ld;
                const double * __restrict pi = Fi + (size_t)(k0 + p) * ld;
                for (j = c0; j < c1; ++j)
                {
                    double br = pr[j], bi = pi[j];
                    ur[j] -= (lr * br - li * bi);
                    ui[j] -= (lr * bi + li * br);
                }
            }
        }
    }
}

static void cmf_extend_add(
    double * __restrict Fr, double * __restrict Fi, size_t f_ld,
    const double * __restrict CBr, const double * __restrict CBi, size_t c_ld,
    const _uint_t * __restrict rel, _uint_t mc)
{
    _uint_t i, j;
    if (mc == 0) return;
#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f())
    {
        cmf_extend_add_avx512(Fr, Fi, f_ld, CBr, CBi, c_ld, rel, mc);
        return;
    }
#endif
    for (i = 0; i < mc; ++i)
    {
        _uint_t ri = rel[i];
        double * __restrict fr = Fr + (size_t)ri * f_ld;
        double * __restrict fi = Fi + (size_t)ri * f_ld;
        const double * __restrict cr = CBr + (size_t)i * c_ld;
        const double * __restrict ci = CBi + (size_t)i * c_ld;
        for (j = 0; j < mc; ++j)
        {
            _uint_t cj = rel[j];
            fr[cj] += cr[j];
            fi[cj] += ci[j];
        }
    }
}

/* ============================================================================
 * Plan Structures & Lifecycle (NicsCMFSN / NicsCMFPlan)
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
    _uint_t *cols;        /* length m (sorted ascending) */
    double  *u_data;      /* 2 * bs * u_ld: Ur then Ui ([D11 | U12]) */
    double  *l_data;      /* 2 * (bs + m) * l_ld: Lr then Li ([L11 ; L21]) */
    double  *spine_cb;    /* 2 * m * cb_ld (only for subtree roots / spine fronts) */
    _uint_t  in_spine;
    double   subtree_flops;

    /* Delayed-pivot mode (DP-CMF, allocated lazily only when p->dp_mode == 1) */
    _uint_t  dp_bs_elim;
    _uint_t  dp_d_out;
    _uint_t  dp_F;
    _uint_t  dp_u_ld;
    _uint_t  dp_l_ld;
    _uint_t  dp_cb_ld;
    size_t   dp_u_cap;
    size_t   dp_l_cap;
    size_t   dp_cb_cap;
    _uint_t  dp_gid_cap;
    _uint_t  dp_inv_cap;
    _uint_t *dp_row_gid;
    _uint_t *dp_col_gid;
    double  *dp_u_data;
    double  *dp_l_data;
    double  *dp_diag_inv;
    double  *dp_cb;

    /* Mixed-precision FP32 split-complex layout & pools (allocated lazily in cmf32_ensure_plan) */
    _uint_t  f32_f_ld;
    _uint_t  f32_u_ld;
    _uint_t  f32_l_ld;
    _uint_t  f32_cb_ld;
    float   *f32_u_data;
    float   *f32_l_data;
    float   *f32_spine_cb;
} NicsCMFSN;

typedef struct {
    _uint_t    n;
    _uint_t    nsn;
    NicsCMFSN *sns;
    _uint_t   *r2s;
    _uint_t   *children;
    _uint_t   *rel_pos;
    _uint_t   *b_r;
    _uint_t   *b_c;
    size_t    *b_mp;
    double    *b_scale;   /* NULL unless ctx->has_static_scale */

    /* Subtree & Spine Parallel Scheduling */
    _uint_t   *subtrees;
    _uint_t    n_subtrees;
    _uint_t   *spine_list;
    _uint_t    n_spine;
    double     total_flops;

    /* Subtree postorder lists + spine row map for 2-barrier parallel solve */
    _uint_t   *sub_sns;
    _uint_t   *sub_sn_off;
    _int_t    *spine_map;
    _uint_t   *spine_rows;
    _uint_t    n_spine_rows;
    double   **sp_updr;
    double   **sp_updi;

    /* Shared Spine Factorization Scratch */
    double    *spine_M;
    double    *spine_M2;
    size_t     spine_M_cap;
    _uint_t    n_spine_teams;
    _uint_t    spine_split;
    _uint_t    par_curr_sn;
    _uint_t    par_k0;
    _uint_t    par_kb;
    int        par_check_stab;
    _uint_t    par_sing_row;
    volatile int par_err;
    volatile int team_par_err[2][2];
    _Alignas(64) _uint_t par_sub_next;
    _Alignas(64) _uint_t par_tile_next;
    _Alignas(64) int     par_bar_cnt;
    _Alignas(64) int     par_bar_gen;
    _Alignas(64) int     par_bar_waiters;
    _Alignas(64) int     team_bar_cnt[2];
    _Alignas(64) int     team_bar_gen[2];
    _Alignas(64) int     team_bar_waiters[2];

    /* Per-thread LIFO CB stacks & frontal buffers */
    double   **cb_stacks;
    size_t    *cb_caps;
    double   **front_bufs;
    size_t    *front_caps;
    int        n_workers;
    size_t     max_sub_cb;
    size_t     max_front_d;
    _uint_t    max_m;

    /* Solve scratch & BTF block front ranges */
    double    *solve_yr;
    double    *solve_yi;
    double    *solve_tmpr;
    double    *solve_tmpi;
    _uint_t   *blk_f_start;
    _uint_t   *blk_f_end;
    _uint_t    n_blks;
    _uint_t   *piv_all;    /* length n: local in-front row pivots per supernode [s0..s0+bs) */

    /* Delayed-pivot CMF (DP-CMF) state */
    int        dp_mode;
    double    *dp_front_M;
    size_t     dp_front_cap;
    _uint_t    dp_F_cur;
    _uint_t    dp_ld_cur;
    _uint_t    dp_k0_cur;
    _uint_t    dp_k1_cur;
    _uint_t    dp_bs_lim_cur;
    int        dp_par_front;

    /* Contiguous packed factor & column index pools */
    double    *u_pool;
    double    *l_pool;
    _uint_t   *col_pool;

    /* Cached DP-CMF solve scratch */
    double    *dp_xr;
    double    *dp_xi;
    double    *dp_tr;
    double    *dp_ti;
    _uint_t    dp_t_cap;

    /* Mixed-precision FP32 split-complex pools & equilibration scales */
    int        f32_ready;
    float     *f32_u_pool;
    float     *f32_l_pool;
    float     *f32_spine_M;
    float     *f32_spine_M2;
    float    **f32_cb_stacks;
    size_t    *f32_cb_caps;
    float    **f32_front_bufs;
    size_t    *f32_front_caps;
    float     *f32_diag_inv;
    float     *f32_b_scale;
    size_t     f32_max_sub_cb;
    size_t     f32_max_front_d;
    size_t     f32_bnz;
    double    *f32_dscale_r;
    double    *f32_dscale_c;
    float     *f32_solve_yr;
    float     *f32_solve_yi;
    float     *f32_solve_tmpr;
    float     *f32_solve_tmpi;
    float    **f32_sp_updr;
    float    **f32_sp_updi;
    double    *f32_ir_r;
    double    *f32_ir_dx;
} NicsCMFPlan;

void nics_mf_free_complex(NicsLUContext *ctx)
{
    NicsCMFPlan *p;
    int i;
    if (!ctx || !ctx->mf_plan) return;
    p = (NicsCMFPlan *)ctx->mf_plan;
    if (p->sns)
    {
        for (_uint_t s = 0; s < p->nsn; ++s)
        {
            free(p->sns[s].spine_cb);
            free(p->sns[s].f32_spine_cb);
            free(p->sns[s].dp_row_gid);
            free(p->sns[s].dp_col_gid);
            free(p->sns[s].dp_u_data);
            free(p->sns[s].dp_l_data);
            free(p->sns[s].dp_diag_inv);
            free(p->sns[s].dp_cb);
        }
        free(p->sns);
    }
    free(p->u_pool);
    free(p->l_pool);
    free(p->col_pool);
    free(p->f32_u_pool);
    free(p->f32_l_pool);
    free(p->f32_spine_M);
    free(p->f32_spine_M2);
    if (p->f32_cb_stacks)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->f32_cb_stacks[i]);
        free(p->f32_cb_stacks);
    }
    free(p->f32_cb_caps);
    if (p->f32_front_bufs)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->f32_front_bufs[i]);
        free(p->f32_front_bufs);
    }
    free(p->f32_front_caps);
    free(p->f32_diag_inv);
    free(p->f32_b_scale);
    free(p->f32_dscale_r);
    free(p->f32_dscale_c);
    free(p->f32_solve_yr);
    free(p->f32_solve_yi);
    free(p->f32_solve_tmpr);
    free(p->f32_solve_tmpi);
    if (p->f32_sp_updr)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->f32_sp_updr[i]);
        free(p->f32_sp_updr);
    }
    if (p->f32_sp_updi)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->f32_sp_updi[i]);
        free(p->f32_sp_updi);
    }
    free(p->f32_ir_r);
    free(p->f32_ir_dx);
    free(p->dp_xr);
    free(p->dp_xi);
    free(p->dp_tr);
    free(p->dp_ti);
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
    if (p->sp_updr)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->sp_updr[i]);
        free(p->sp_updr);
    }
    if (p->sp_updi)
    {
        for (i = 0; i < p->n_workers; ++i) free(p->sp_updi[i]);
        free(p->sp_updi);
    }
    free(p->spine_M);
    free(p->spine_M2);
    free(p->dp_front_M);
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
    free(p->solve_yr);
    free(p->solve_yi);
    free(p->solve_tmpr);
    free(p->solve_tmpi);
    free(p->piv_all);
    free(p->blk_f_start);
    free(p->blk_f_end);
    free(p);
    ctx->mf_plan = NULL;
    ctx->mf_valid = 0;
    ctx->mf_dirty = 0;
}

static void cmf_tag_sub(NicsCMFPlan *p, _uint_t s, _uint_t *vis_arr, _uint_t mark)
{
    _uint_t ci;
    vis_arr[s] = mark;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
        cmf_tag_sub(p, p->children[p->sns[s].ch_off + ci], vis_arr, mark);
}

static void cmf_collect_postorder(const NicsCMFPlan *p, _uint_t s, _uint_t *out, _uint_t *cnt)
{
    _uint_t ci;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
        cmf_collect_postorder(p, p->children[p->sns[s].ch_off + ci], out, cnt);
    out[(*cnt)++] = s;
}

static void cmf_cb_req(const NicsCMFPlan *p, _uint_t s, size_t cur_stk, size_t *max_stk)
{
    _uint_t ci;
    size_t add = 0;
    for (ci = 0; ci < p->sns[s].n_child; ++ci)
    {
        _uint_t c = p->children[p->sns[s].ch_off + ci];
        cmf_cb_req(p, c, cur_stk + add, max_stk);
        if (p->sns[c].m > 0 && !p->sns[c].spine_cb)
            add += 2 * (size_t)p->sns[c].m * (size_t)p->sns[c].cb_ld;
    }
    if (p->sns[s].m > 0 && p->sns[s].parent != NICS_EMPTY && !p->sns[s].spine_cb)
    {
        size_t self_end = cur_stk + 2 * (size_t)p->sns[s].m * (size_t)p->sns[s].cb_ld;
        if (self_end > *max_stk) *max_stk = self_end;
    }
    if (cur_stk + add > *max_stk) *max_stk = cur_stk + add;
}

/* Compute exact symmetric chordal upper CSR (u_ap, u_ai sorted > row) of B + B^T (1.5x fill cap) */
static int cmf_build_sym_u(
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

    {
        size_t l_off = (ctx->nnz_l > n) ? (ctx->nnz_l - n) : 0;
        size_t u_off = (ctx->nnz_u > n) ? (ctx->nnz_u - n) : 0;
        size_t max_off = (l_off > u_off) ? l_off : u_off;
        if (max_off > 0 && tot_u > max_off + max_off / 2U)
        {
            free(lo_ap); free(lo_ai); free(par); free(mark); free(ucnt); free(sym_ap);
            return -1;
        }
    }

    sym_ap[0] = 0;
    for (k = 0; k < n; ++k)
    {
        double c = (double)ucnt[k];
        fl += 2.0 * c * c;
        sym_ap[k + 1] = sym_ap[k] + (ucnt[k] + 1U);
    }
    sym_ai = (_uint_t *)malloc((sym_ap[n] ? sym_ap[n] : 1) * sizeof(_uint_t));
    if (!sym_ai)
    {
        free(lo_ap); free(lo_ai); free(par); free(mark); free(ucnt); free(sym_ap);
        return NICS_ERR_OOM;
    }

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
                sym_ai[ucnt[x]++] = k;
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

static int cmf_is_b_pattern_in_u(const NicsLUContext *ctx)
{
    _uint_t n = ctx->n, k;
    if (ctx->nnz_l != ctx->nnz_u) return 0;
    for (k = 0; k < n; ++k)
    {
        for (_uint_t q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t sc = ctx->b_step[q];
            if (sc < k)
            {
                /* Check that k appears in U[sc] */
                _uint_t lo = ctx->lu_u_ap[sc] + 1, hi = ctx->lu_u_ap[sc + 1];
                while (lo < hi)
                {
                    _uint_t mid = lo + ((hi - lo) >> 1);
                    if (ctx->lu_u_ai[mid] < k) lo = mid + 1;
                    else hi = mid;
                }
                if (lo >= ctx->lu_u_ap[sc + 1] || ctx->lu_u_ai[lo] != k)
                    return 0;
            }
        }
    }
    return 1;
}

static int cmf_build_finish(
    NicsLUContext *ctx, NicsCMFPlan *p,
    _uint_t *r2s, NicsCMFSN *sns, _uint_t *col_pool, _uint_t s_cnt,
    int own_sym, _uint_t *sym_ap, _uint_t *sym_ai, size_t bnz)
{
    _uint_t n = ctx->n, k, s = s_cnt;
    _uint_t *ch_cnt = NULL, *pos_map = NULL, *sc_cnt = NULL, *sc_off = NULL;
    _uint_t *b_r = NULL, *b_c = NULL;
    size_t *b_mp = NULL;
    double *b_scale = NULL;
    _uint_t *en_head = NULL, *en_next = NULL;

    p->nsn = s;
    p->sns = (NicsCMFSN *)malloc((size_t)s * sizeof(NicsCMFSN));
    if (!p->sns) goto FAIL;
    memcpy(p->sns, sns, (size_t)s * sizeof(NicsCMFSN));
    free(sns);
    sns = p->sns;
    p->r2s = r2s;
    p->col_pool = col_pool;
    for (s = 0; s < p->nsn; ++s)
        sns[s].cols = sns[s].m ? (p->col_pool + sns[s].ch_off) : NULL;

    /* Check total factor memory and allocate contiguous 64-byte aligned split-complex U/L pools */
    {
        size_t tot_u = 0, tot_l = 0;
        void *pu = NULL, *pl = NULL;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsCMFSN *sn = &sns[s];
            tot_u += 2 * (size_t)sn->bs * (size_t)sn->u_ld;
            tot_l += 2 * (size_t)(sn->bs + sn->m) * (size_t)sn->l_ld;
        }
        if ((tot_u + tot_l) * sizeof(double) > (size_t)1500U * 1024U * 1024U) goto FAIL;
        if (posix_memalign(&pu, 64, (tot_u ? tot_u : 8U) * sizeof(double)) != 0) goto FAIL;
        if (posix_memalign(&pl, 64, (tot_l ? tot_l : 8U) * sizeof(double)) != 0) { free(pu); goto FAIL; }
        p->u_pool = (double *)pu;
        p->l_pool = (double *)pl;
        size_t u_off = 0, l_off = 0;
        for (s = 0; s < p->nsn; ++s)
        {
            NicsCMFSN *sn = &sns[s];
            sn->u_data = p->u_pool + u_off;
            sn->l_data = p->l_pool + l_off;
            u_off += 2 * (size_t)sn->bs * (size_t)sn->u_ld;
            l_off += 2 * (size_t)(sn->bs + sn->m) * (size_t)sn->l_ld;
        }
    }

    /* Build parent links via first column of cols[0] -> r2s[cols[0]] */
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
    }

    /* Precompute relative column positions rel_pos for extend-add */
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
            NicsCMFSN *sn = &sns[s];
            _uint_t ci;
            if (sn->n_child == 0 && (s + 1 < p->nsn)) {} /* n_child computed below */
            (void)ci;
        }
        for (s = 0; s < p->nsn; ++s)
        {
            if (sns[s].parent != NICS_EMPTY) sns[sns[s].parent].n_child++;
        }
        for (s = 0; s < p->nsn; ++s)
        {
            NicsCMFSN *sn = &sns[s];
            if (sn->n_child == 0) continue;
            for (_uint_t q = 0; q < sn->bs; ++q) pos_map[sn->s0 + q] = q;
            for (_uint_t q = 0; q < sn->m; ++q)  pos_map[sn->cols[q]] = sn->bs + q;
            for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            {
                _uint_t c = p->children[sn->ch_off + ci];
                NicsCMFSN *ch = &sns[c];
                for (_uint_t q = 0; q < ch->m; ++q)
                    p->rel_pos[ch->rel_off + q] = pos_map[ch->cols[q]];
            }
        }
    }

    /* Precompute exact CSR scatter indices (b_r, b_c, b_mp, b_scale) per front!
     * Row k in B has entries c:
     *   - if r2s[c] == r2s[k] (inside diagonal front f = r2s[k]): scatter to front f at (k-s0, pos(c))
     *   - if c > k and r2s[c] != r2s[k]: belongs to U12 of f = r2s[k] -> scatter to (k-s0, pos(c))
     *   - if c < k and r2s[c] != r2s[k]: belongs to L21 of fc = r2s[c] -> scatter to fc at (pos(k), c-fc.s0)! */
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
            _uint_t target_f = (sc >= sns[fk].s0) ? fk : fc;
            sc_cnt[target_f]++;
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

    /* Group scatter assignments by front using temporary local col lookups via CSC of L / row cols */
    /* Build inverse local position for each front's rows/cols on the fly via sorted bsearch on cols[] */
    for (k = 0; k < n; ++k)
    {
        _uint_t fk = r2s[k];
        double rs = (ctx->has_static_scale && ctx->row_scale) ? ctx->row_scale[ctx->row_perm[k]] : 1.0;
        for (_uint_t q = ctx->b_ap[k]; q < ctx->b_ap[k + 1]; ++q)
        {
            _uint_t sc = ctx->b_step[q];
            _uint_t fc = r2s[sc];
            _uint_t tf = (sc >= sns[fk].s0) ? fk : fc;
            const NicsCMFSN *sn = &sns[tf];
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

    /* Compute subtree flops & partition independent subtrees + spine */
    {
        double tot_fl = 0.0;
        for (s = 0; s < p->nsn; ++s)
        {
            double bs = (double)sns[s].bs, m = (double)sns[s].m;
            double self_fl = 8.0 * (bs * bs * bs / 3.0 + bs * bs * m + bs * m * m);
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

        double max_sub = tot_fl * 0.24;
        if (max_sub < 5e5) max_sub = 5e5;
        for (s = p->nsn; s > 0; --s)
        {
            _uint_t sid = s - 1;
            if (en_head[sid]) continue;
            if (sns[sid].subtree_flops <= max_sub || (sns[sid].n_child == 0 && (sns[sid].bs + sns[sid].m) < 160U))
            {
                p->subtrees[p->n_subtrees++] = sid;
                cmf_tag_sub(p, sid, en_head, 1);
            }
        }
        /* LPT descending sort of subtrees by subtree_flops for balanced multi-core load */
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
            _uint_t cnt = 0, sr = 0;
            for (_uint_t i = 0; i < p->n_subtrees; ++i)
            {
                p->sub_sn_off[i] = cnt;
                cmf_collect_postorder(p, p->subtrees[i], p->sub_sns, &cnt);
            }
            p->sub_sn_off[p->n_subtrees] = cnt;
            for (_uint_t i = 0; i < p->n_spine; ++i)
            {
                const NicsCMFSN *sn = &sns[p->spine_list[i]];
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
            NicsCMFSN *sn = &sns[p->subtrees[s]];
            if (sn->m > 0 && sn->parent != NICS_EMPTY)
            {
                void *pc = NULL;
                size_t csz = 2 * (size_t)sn->m * (size_t)sn->cb_ld * sizeof(double);
                if (posix_memalign(&pc, 64, csz) != 0) goto FAIL;
                sn->spine_cb = (double *)pc;
            }
        }
        for (s = 0; s < p->n_spine; ++s)
        {
            NicsCMFSN *sn = &sns[p->spine_list[s]];
            if (sn->m > 0 && sn->parent != NICS_EMPTY)
            {
                void *pc = NULL;
                size_t csz = 2 * (size_t)sn->m * (size_t)sn->cb_ld * sizeof(double);
                if (posix_memalign(&pc, 64, csz) != 0) goto FAIL;
                sn->spine_cb = (double *)pc;
            }
        }
    }

    /* Precompute max CB stack & max front size */
    {
        size_t max_cb = 0, max_fd = 0;
        for (s = 0; s < p->n_subtrees; ++s)
            cmf_cb_req(p, p->subtrees[s], 0, &max_cb);
        for (s = 0; s < p->nsn; ++s)
        {
            size_t dim = (size_t)sns[s].bs + sns[s].m;
            size_t plane = dim * (size_t)sns[s].f_ld;
            if (2 * plane > max_fd) max_fd = 2 * plane;
        }
        p->max_sub_cb  = max_cb + 64;
        p->max_front_d = max_fd + 64;
        if (p->n_spine > 0)
        {
            void *pm = NULL;
            if (posix_memalign(&pm, 64, p->max_front_d * sizeof(double)) != 0) goto FAIL;
            p->spine_M = (double *)pm;
            p->spine_M_cap = p->max_front_d;

            /* Detect 2 balanced independent spine roots (e.g., 2 BTF blocks in conf5_0)
             * so 2 independent thread teams can factor both spines concurrently! */
            _uint_t r0 = NICS_EMPTY, r1 = NICS_EMPTY, n_roots = 0;
            for (_uint_t i = 0; i < p->n_spine; ++i)
            {
                _uint_t cur = p->spine_list[i];
                while (sns[cur].parent != NICS_EMPTY) cur = sns[cur].parent;
                if (cur != r0 && cur != r1)
                {
                    if (n_roots == 0) r0 = cur;
                    else if (n_roots == 1) r1 = cur;
                    n_roots++;
                }
            }
            if (n_roots == 2)
            {
                double fl0 = sns[r0].subtree_flops, fl1 = sns[r1].subtree_flops;
                double tot_r = fl0 + fl1;
                if (tot_r > 0.0 && fl0 >= 0.25 * tot_r && fl1 >= 0.25 * tot_r)
                {
                    _uint_t *tmp_sp = (_uint_t *)malloc((size_t)p->n_spine * sizeof(_uint_t));
                    if (tmp_sp)
                    {
                        _uint_t c0 = 0, c1 = 0;
                        for (_uint_t i = 0; i < p->n_spine; ++i)
                        {
                            _uint_t s_id = p->spine_list[i], cur = s_id;
                            while (sns[cur].parent != NICS_EMPTY) cur = sns[cur].parent;
                            if (cur == r0) tmp_sp[c0++] = s_id;
                        }
                        c1 = c0;
                        for (_uint_t i = 0; i < p->n_spine; ++i)
                        {
                            _uint_t s_id = p->spine_list[i], cur = s_id;
                            while (sns[cur].parent != NICS_EMPTY) cur = sns[cur].parent;
                            if (cur == r1) tmp_sp[c1++] = s_id;
                        }
                        if (c0 > 0 && c0 < p->n_spine)
                        {
                            void *pm2 = NULL;
                            if (posix_memalign(&pm2, 64, p->max_front_d * sizeof(double)) == 0)
                            {
                                memcpy(p->spine_list, tmp_sp, (size_t)p->n_spine * sizeof(_uint_t));
                                p->spine_M2 = (double *)pm2;
                                p->n_spine_teams = 2;
                                p->spine_split = c0;
                            }
                        }
                        free(tmp_sp);
                    }
                }
            }
        }
    }

    p->solve_yr   = (double *)malloc((size_t)n * sizeof(double));
    p->solve_yi   = (double *)malloc((size_t)n * sizeof(double));
    p->solve_tmpr = (double *)malloc((p->max_m ? p->max_m : 1) * sizeof(double));
    p->solve_tmpi = (double *)malloc((p->max_m ? p->max_m : 1) * sizeof(double));
    p->piv_all    = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    if (!p->solve_yr || !p->solve_yi || !p->solve_tmpr || !p->solve_tmpi || !p->piv_all) goto FAIL;
    for (_uint_t i = 0; i < n; ++i) p->piv_all[i] = i;

    ctx->mf_plan = p;
    ctx->mf_valid = 1;

    if (own_sym) { free(sym_ap); free(sym_ai); }
    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off); free(en_head);
    return NICS_OK;

FAIL:
    if (own_sym) { free(sym_ap); free(sym_ai); }
    if (!p || p->r2s != r2s) free(r2s);
    if (!p || p->sns != sns) free(sns);
    free(ch_cnt); free(pos_map); free(sc_cnt); free(sc_off);
    if (!p || p->b_r != b_r) free(b_r);
    if (!p || p->b_c != b_c) free(b_c);
    if (!p || p->b_mp != b_mp) free(b_mp);
    if (!p || p->b_scale != b_scale) free(b_scale);
    if (!p || p->col_pool != col_pool) free(col_pool);
    free(en_head); free(en_next);
    if (p) { ctx->mf_plan = p; nics_mf_free_complex(ctx); }
    return -1;
}

int nics_mf_build_complex_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel)
{
    _uint_t n, s, s0;
    _uint_t *r2s = NULL, *col_pool = NULL, *tail_buf = NULL, *tmp_u = NULL, *b_tmp = NULL;
    size_t col_used = 0, col_cap = 0, sym_off, bnz;
    NicsCMFSN *sns = NULL;
    NicsCMFPlan *p = NULL;
    double sym_fl;

    nics_mf_free_complex(ctx);
    if (!ctx || !skel || !ctx->is_complex || ctx->n < 1000)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;
    n = ctx->n;
    sym_off = (skel->nnz_l > n) ? (skel->nnz_l - n) : 0;
    sym_fl = skel->tot_flops;
    if (sym_off == 0 || sym_fl < 1.5e6 || (sym_fl / (double)(sym_off + n)) < 35.0)
        return NICS_OK;

    bnz = (size_t)ctx->b_ap[n];
    p = (NicsCMFPlan *)calloc(1, sizeof(NicsCMFPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (NicsCMFSN *)malloc((size_t)n * sizeof(NicsCMFSN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;
    p->n_workers = 256;
    p->cb_stacks  = (double **)calloc(256, sizeof(double *));
    p->cb_caps    = (size_t *)calloc(256, sizeof(size_t));
    p->front_bufs = (double **)calloc(256, sizeof(double *));
    p->front_caps = (size_t *)calloc(256, sizeof(size_t));
    p->sp_updr    = (double **)calloc(256, sizeof(double *));
    p->sp_updi    = (double **)calloc(256, sizeof(double *));
    if (!p->cb_stacks || !p->cb_caps || !p->front_bufs || !p->front_caps || !p->sp_updr || !p->sp_updi) goto FAIL;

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
            if (skel->r2s[s1] == cur_es)
            {
                _uint_t stop = (es_end < blk_end) ? es_end : blk_end;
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

            int exact = (m_cur == b_l + 1U) && (b_l >= 1U) && (tail_buf[0] == s1) &&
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
            NicsCMFSN *sn = &sns[s];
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

    (void)cmf_build_finish(ctx, p, r2s, sns, col_pool, s, 0, NULL, NULL, bnz);
    return NICS_OK;

FAIL:
    free(tail_buf); free(tmp_u); free(b_tmp);
    free(r2s); free(sns); free(col_pool);
    if (p) { ctx->mf_plan = p; nics_mf_free_complex(ctx); }
    return NICS_OK;
}

int nics_mf_build_complex(NicsLUContext *ctx)
{
    _uint_t n = ctx->n, s, s0;
    _uint_t *r2s = NULL;
    _uint_t *col_pool = NULL;
    size_t col_used = 0, col_cap = 0;
    NicsCMFSN *sns = NULL;
    NicsCMFPlan *p = NULL;
    _uint_t *sym_ap = NULL, *sym_ai = NULL;
    const _uint_t *u_ap = NULL, *u_ai = NULL;
    size_t sym_off = 0, bnz;
    double sym_fl = ctx->stat[3];
    int own_sym = 0;

    nics_mf_free_complex(ctx);

    if (!ctx->is_complex || !ctx->use_flat_lu || n < 1000)
        return NICS_OK;
    if (ctx->cfg[12] != 0.0 || ctx->cfg[18] > 0.0)
        return NICS_OK;
    if (!ctx->b_step || !ctx->b_map || !ctx->b_ap)
        return NICS_OK;

    if (cmf_is_b_pattern_in_u(ctx))
    {
        u_ap = ctx->lu_u_ap;
        u_ai = ctx->lu_u_ai;
        sym_off = (ctx->nnz_u > n) ? (ctx->nnz_u - n) : 0;
    }
    else
    {
        if (cmf_build_sym_u(ctx, &sym_ap, &sym_ai, &sym_off, &sym_fl) != NICS_OK)
            return NICS_OK;
        u_ap = sym_ap;
        u_ai = sym_ai;
        own_sym = 1;
    }
    if (sym_off == 0 || sym_fl < 1.5e6 || (sym_fl / (double)(sym_off + n)) < 35.0)
    {
        if (own_sym) { free(sym_ap); free(sym_ai); }
        return NICS_OK;
    }

    bnz = (size_t)ctx->b_ap[n];

    p = (NicsCMFPlan *)calloc(1, sizeof(NicsCMFPlan));
    r2s = (_uint_t *)malloc((size_t)n * sizeof(_uint_t));
    sns = (NicsCMFSN *)malloc((size_t)n * sizeof(NicsCMFSN));
    if (!p || !r2s || !sns) goto FAIL;
    p->n = n;
    p->n_workers = 256;
    p->cb_stacks  = (double **)calloc(256, sizeof(double *));
    p->cb_caps    = (size_t *)calloc(256, sizeof(size_t));
    p->front_bufs = (double **)calloc(256, sizeof(double *));
    p->front_caps = (size_t *)calloc(256, sizeof(size_t));
    p->sp_updr    = (double **)calloc(256, sizeof(double *));
    p->sp_updi    = (double **)calloc(256, sizeof(double *));
    if (!p->cb_stacks || !p->cb_caps || !p->front_bufs || !p->front_caps || !p->sp_updr || !p->sp_updi) goto FAIL;

    /* Partition steps 0..n-1 into relaxed supernodes respecting BTF blocks and etree containment */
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
                int exact = (m_cur == b_l + 1) && (b_l >= 1) && (tail_buf[0] == s1) &&
                            (memcmp(tail_buf + 1, b_cols, (size_t)b_l * sizeof(_uint_t)) == 0);
                if (exact)
                {
                    if (b_l > 0) memmove(tail_buf, tail_buf + 1, (size_t)b_l * sizeof(_uint_t));
                    m_cur = b_l;
                    s1++;
                    continue;
                }
                /* Relaxed amalgamation: merge [s0..s1) with its immediate parent s1 (or disjoint root m_cur==0) */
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
                NicsCMFSN *sn = &sns[s];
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

    (void)cmf_build_finish(ctx, p, r2s, sns, col_pool, s, own_sym, sym_ap, sym_ai, bnz);
    return NICS_OK;

FAIL:
    if (own_sym) { free(sym_ap); free(sym_ai); }
    free(r2s); free(sns); free(col_pool);
    if (p) { ctx->mf_plan = p; nics_mf_free_complex(ctx); }
    return NICS_OK;
}

/* ============================================================================
 * Factorization Core (Panel + ZTRSM + ZGEMM + Extract + Subtree/Spine Drivers)
 * ============================================================================ */

static int cmf_ensure_worker(NicsCMFPlan *p, int tid, size_t need_cb, size_t need_f)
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

static void cmf_scatter_and_assemble(
    const NicsCMFPlan *p, const NicsCMFSN *sn,
    double *Fr, double *Fi, const double *ax,
    double *const *child_cbs)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f_ld;
    size_t plane = (size_t)F * (size_t)ld;
    _uint_t ci, sc_e = sn->sc_off + sn->sc_cnt;

    memset(Fr, 0, plane * sizeof(double));
    memset(Fi, 0, plane * sizeof(double));

    if (p->b_scale)
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            size_t pos = (size_t)p->b_r[q] * ld + p->b_c[q];
            size_t mp = p->b_mp[q];
            double s = p->b_scale[q];
            Fr[pos] = s * ax[2 * mp];
            Fi[pos] = s * ax[2 * mp + 1];
        }
    }
    else
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            size_t pos = (size_t)p->b_r[q] * ld + p->b_c[q];
            size_t mp = p->b_mp[q];
            Fr[pos] = ax[2 * mp];
            Fi[pos] = ax[2 * mp + 1];
        }
    }

    for (ci = 0; ci < sn->n_child; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        const NicsCMFSN *ch = &p->sns[c];
        if (ch->m == 0) continue;
        const double *CBr = child_cbs[ci];
        const double *CBi = CBr + (size_t)ch->m * (size_t)ch->cb_ld;
        cmf_extend_add(Fr, Fi, ld, CBr, CBi, ch->cb_ld, p->rel_pos + ch->rel_off, ch->m);
    }
}

static void cmf_zlaswp_cols(
    double *Fr, double *Fi, size_t ld,
    const _uint_t *piv_loc, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    _uint_t len;
    if (!piv_loc || c0 >= c1) return;
    len = c1 - c0;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t pr = piv_loc[k];
        if (pr == k) continue;
        double *rkr = Fr + (size_t)k * ld + c0, *rki = Fi + (size_t)k * ld + c0;
        double *rpr = Fr + (size_t)pr * ld + c0, *rpi = Fi + (size_t)pr * ld + c0;
        for (_uint_t j = 0; j < len; ++j)
        {
            double tr = rkr[j]; rkr[j] = rpr[j]; rpr[j] = tr;
            double ti = rki[j]; rki[j] = rpi[j]; rpi[j] = ti;
        }
    }
}

#ifdef NICS_CMF_CAN_AVX512
__attribute__((target("avx512f,fma")))
static int cmf_factor_panel_cols_avx512(
    NicsLUContext *ctx, const NicsCMFSN *sn,
    double *Fr, double *Fi, _uint_t k0, _uint_t k1,
    _uint_t *piv_loc, int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, F = bs + sn->m, ld = sn->f_ld;
    double *diag_inv = ctx->diag_inv;
    _uint_t k, r;

    for (k = k0; k < k1; ++k)
    {
        /* In-front partial pivoting among fully summed rows [k .. bs) */
        _uint_t piv_r = k;
        double pabs2 = Fr[(size_t)k * ld + k] * Fr[(size_t)k * ld + k]
                     + Fi[(size_t)k * ld + k] * Fi[(size_t)k * ld + k];
        if (piv_loc && k + 1 < bs)
        {
            for (r = k + 1; r < bs; ++r)
            {
                double vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
                double a2 = vr * vr + vi * vi;
                if (a2 > pabs2) { pabs2 = a2; piv_r = r; }
            }
            piv_loc[k] = piv_r;
            if (piv_r != k)
            {
                double *rkr = Fr + (size_t)k * ld, *rki = Fi + (size_t)k * ld;
                double *rpr = Fr + (size_t)piv_r * ld, *rpi = Fi + (size_t)piv_r * ld;
                for (_uint_t c = k0; c < k1; ++c)
                {
                    double tr = rkr[c]; rkr[c] = rpr[c]; rpr[c] = tr;
                    double ti = rki[c]; rki[c] = rpi[c]; rpi[c] = ti;
                }
            }
        }
        else if (piv_loc) piv_loc[k] = k;

        const double * __restrict frk = Fr + (size_t)k * ld;
        const double * __restrict fik = Fi + (size_t)k * ld;
        double pr = frk[k], pi = fik[k];
        pabs2 = pr * pr + pi * pi;
        if (nics_is_bad_double(pr) || nics_is_bad_double(pi))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_ABNORMAL_VAL; }
        if (pabs2 == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }

        double inv_r = pr / pabs2, inv_i = -pi / pabs2;
        diag_inv[2 * (sn->s0 + k)]     = inv_r;
        diag_inv[2 * (sn->s0 + k) + 1] = inv_i;

        _uint_t c0 = k + 1;
        _uint_t rem = (k1 > c0) ? (k1 - c0) : 0U;
        if (rem == 0U)
        {
            for (r = c0; r < F; ++r)
            {
                double *mr = Fr + (size_t)r * ld, *mi = Fi + (size_t)r * ld;
                double vr = mr[k], vi = mi[k];
                double lr = vr * inv_r - vi * inv_i;
                double li = vr * inv_i + vi * inv_r;
                if (check_stab && r >= bs && (lr * lr + li * li) > 1e8)
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
            }
        }
        else if (rem <= 8U)
        {
            __mmask8 mk = (__mmask8)((1U << rem) - 1U);
            __m512d ur0 = _mm512_maskz_loadu_pd(mk, frk + c0);
            __m512d ui0 = _mm512_maskz_loadu_pd(mk, fik + c0);
            for (r = c0; r < F; ++r)
            {
                double * __restrict mr = Fr + (size_t)r * ld;
                double * __restrict mi = Fi + (size_t)r * ld;
                double vr = mr[k], vi = mi[k];
                double lr = vr * inv_r - vi * inv_i;
                double li = vr * inv_i + vi * inv_r;
                if (check_stab && r >= bs && (lr * lr + li * li) > 1e8)
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
                if (lr != 0.0 || li != 0.0)
                {
                    __m512d lrv = _mm512_set1_pd(lr), liv = _mm512_set1_pd(li);
                    __m512d tr0 = _mm512_maskz_loadu_pd(mk, mr + c0);
                    __m512d ti0 = _mm512_maskz_loadu_pd(mk, mi + c0);
                    tr0 = _mm512_fnmadd_pd(lrv, ur0, tr0); tr0 = _mm512_fmadd_pd (liv, ui0, tr0);
                    ti0 = _mm512_fnmadd_pd(lrv, ui0, ti0); ti0 = _mm512_fnmadd_pd(liv, ur0, ti0);
                    _mm512_mask_storeu_pd(mr + c0, mk, tr0);
                    _mm512_mask_storeu_pd(mi + c0, mk, ti0);
                }
            }
        }
        else if (rem <= 16U)
        {
            __mmask8 mk1 = (__mmask8)((1U << (rem - 8U)) - 1U);
            __m512d ur0 = _mm512_loadu_pd(frk + c0), ui0 = _mm512_loadu_pd(fik + c0);
            __m512d ur1 = _mm512_maskz_loadu_pd(mk1, frk + c0 + 8), ui1 = _mm512_maskz_loadu_pd(mk1, fik + c0 + 8);
            for (r = c0; r < F; ++r)
            {
                double * __restrict mr = Fr + (size_t)r * ld;
                double * __restrict mi = Fi + (size_t)r * ld;
                double vr = mr[k], vi = mi[k];
                double lr = vr * inv_r - vi * inv_i;
                double li = vr * inv_i + vi * inv_r;
                if (check_stab && r >= bs && (lr * lr + li * li) > 1e8)
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
                if (lr != 0.0 || li != 0.0)
                {
                    __m512d lrv = _mm512_set1_pd(lr), liv = _mm512_set1_pd(li);
                    __m512d tr0 = _mm512_loadu_pd(mr + c0), ti0 = _mm512_loadu_pd(mi + c0);
                    __m512d tr1 = _mm512_maskz_loadu_pd(mk1, mr + c0 + 8), ti1 = _mm512_maskz_loadu_pd(mk1, mi + c0 + 8);
                    tr0 = _mm512_fnmadd_pd(lrv, ur0, tr0); tr0 = _mm512_fmadd_pd (liv, ui0, tr0);
                    ti0 = _mm512_fnmadd_pd(lrv, ui0, ti0); ti0 = _mm512_fnmadd_pd(liv, ur0, ti0);
                    tr1 = _mm512_fnmadd_pd(lrv, ur1, tr1); tr1 = _mm512_fmadd_pd (liv, ui1, tr1);
                    ti1 = _mm512_fnmadd_pd(lrv, ui1, ti1); ti1 = _mm512_fnmadd_pd(liv, ur1, ti1);
                    _mm512_storeu_pd(mr + c0, tr0); _mm512_storeu_pd(mi + c0, ti0);
                    _mm512_mask_storeu_pd(mr + c0 + 8, mk1, tr1); _mm512_mask_storeu_pd(mi + c0 + 8, mk1, ti1);
                }
            }
        }
        else
        {
            _uint_t tail_rem = rem - 16U;
            __mmask8 mk2 = (tail_rem >= 8U) ? (__mmask8)0xFFU : (__mmask8)((1U << tail_rem) - 1U);
            __mmask8 mk3 = (tail_rem > 8U)  ? (__mmask8)((1U << (tail_rem - 8U)) - 1U) : (__mmask8)0U;
            __m512d ur0 = _mm512_loadu_pd(frk + c0), ui0 = _mm512_loadu_pd(fik + c0);
            __m512d ur1 = _mm512_loadu_pd(frk + c0 + 8), ui1 = _mm512_loadu_pd(fik + c0 + 8);
            __m512d ur2 = _mm512_maskz_loadu_pd(mk2, frk + c0 + 16), ui2 = _mm512_maskz_loadu_pd(mk2, fik + c0 + 16);
            __m512d ur3 = mk3 ? _mm512_maskz_loadu_pd(mk3, frk + c0 + 24) : _mm512_setzero_pd();
            __m512d ui3 = mk3 ? _mm512_maskz_loadu_pd(mk3, fik + c0 + 24) : _mm512_setzero_pd();
            for (r = c0; r < F; ++r)
            {
                double * __restrict mr = Fr + (size_t)r * ld;
                double * __restrict mi = Fi + (size_t)r * ld;
                double vr = mr[k], vi = mi[k];
                double lr = vr * inv_r - vi * inv_i;
                double li = vr * inv_i + vi * inv_r;
                if (check_stab && r >= bs && (lr * lr + li * li) > 1e8)
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
                if (lr != 0.0 || li != 0.0)
                {
                    __m512d lrv = _mm512_set1_pd(lr), liv = _mm512_set1_pd(li);
                    __m512d tr0 = _mm512_loadu_pd(mr + c0),      ti0 = _mm512_loadu_pd(mi + c0);
                    __m512d tr1 = _mm512_loadu_pd(mr + c0 + 8),  ti1 = _mm512_loadu_pd(mi + c0 + 8);
                    __m512d tr2 = _mm512_maskz_loadu_pd(mk2, mr + c0 + 16), ti2 = _mm512_maskz_loadu_pd(mk2, mi + c0 + 16);
                    tr0 = _mm512_fnmadd_pd(lrv, ur0, tr0); tr0 = _mm512_fmadd_pd (liv, ui0, tr0);
                    ti0 = _mm512_fnmadd_pd(lrv, ui0, ti0); ti0 = _mm512_fnmadd_pd(liv, ur0, ti0);
                    tr1 = _mm512_fnmadd_pd(lrv, ur1, tr1); tr1 = _mm512_fmadd_pd (liv, ui1, tr1);
                    ti1 = _mm512_fnmadd_pd(lrv, ui1, ti1); ti1 = _mm512_fnmadd_pd(liv, ur1, ti1);
                    tr2 = _mm512_fnmadd_pd(lrv, ur2, tr2); tr2 = _mm512_fmadd_pd (liv, ui2, tr2);
                    ti2 = _mm512_fnmadd_pd(lrv, ui2, ti2); ti2 = _mm512_fnmadd_pd(liv, ur2, ti2);
                    _mm512_storeu_pd(mr + c0, tr0);     _mm512_storeu_pd(mi + c0, ti0);
                    _mm512_storeu_pd(mr + c0 + 8, tr1); _mm512_storeu_pd(mi + c0 + 8, ti1);
                    _mm512_mask_storeu_pd(mr + c0 + 16, mk2, tr2); _mm512_mask_storeu_pd(mi + c0 + 16, mk2, ti2);
                    if (mk3)
                    {
                        __m512d tr3 = _mm512_maskz_loadu_pd(mk3, mr + c0 + 24);
                        __m512d ti3 = _mm512_maskz_loadu_pd(mk3, mi + c0 + 24);
                        tr3 = _mm512_fnmadd_pd(lrv, ur3, tr3); tr3 = _mm512_fmadd_pd (liv, ui3, tr3);
                        ti3 = _mm512_fnmadd_pd(lrv, ui3, ti3); ti3 = _mm512_fnmadd_pd(liv, ur3, ti3);
                        _mm512_mask_storeu_pd(mr + c0 + 24, mk3, tr3);
                        _mm512_mask_storeu_pd(mi + c0 + 24, mk3, ti3);
                    }
                }
            }
        }
    }
    return NICS_OK;
}
#endif

static int cmf_factor_panel_cols(
    NicsLUContext *ctx, const NicsCMFSN *sn,
    double *Fr, double *Fi, _uint_t k0, _uint_t k1,
    _uint_t *piv_loc, int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, F = bs + sn->m, ld = sn->f_ld;
    double *diag_inv = ctx->diag_inv;
    _uint_t k, r, c;

#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f() && (k1 - k0) <= 32U)
        return cmf_factor_panel_cols_avx512(ctx, sn, Fr, Fi, k0, k1, piv_loc, check_stab, sing_row);
#endif

    /* Right-looking panel LU with in-front partial pivoting inside [k .. bs) */
    for (k = k0; k < k1; ++k)
    {
        _uint_t piv_r = k;
        double pabs2 = Fr[(size_t)k * ld + k] * Fr[(size_t)k * ld + k]
                     + Fi[(size_t)k * ld + k] * Fi[(size_t)k * ld + k];
        if (piv_loc && k + 1 < bs)
        {
            for (r = k + 1; r < bs; ++r)
            {
                double vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
                double a2 = vr * vr + vi * vi;
                if (a2 > pabs2) { pabs2 = a2; piv_r = r; }
            }
            piv_loc[k] = piv_r;
            if (piv_r != k)
            {
                double *rkr = Fr + (size_t)k * ld, *rki = Fi + (size_t)k * ld;
                double *rpr = Fr + (size_t)piv_r * ld, *rpi = Fi + (size_t)piv_r * ld;
                for (c = k0; c < k1; ++c)
                {
                    double tr = rkr[c]; rkr[c] = rpr[c]; rpr[c] = tr;
                    double ti = rki[c]; rki[c] = rpi[c]; rpi[c] = ti;
                }
            }
        }
        else if (piv_loc) piv_loc[k] = k;

        double *frk = Fr + (size_t)k * ld;
        double *fik = Fi + (size_t)k * ld;
        double pr = frk[k], pi = fik[k];
        pabs2 = pr * pr + pi * pi;
        if (nics_is_bad_double(pr) || nics_is_bad_double(pi))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_ABNORMAL_VAL; }
        if (pabs2 == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }

        double inv_r = pr / pabs2, inv_i = -pi / pabs2;
        diag_inv[2 * (sn->s0 + k)]     = inv_r;
        diag_inv[2 * (sn->s0 + k) + 1] = inv_i;

        for (r = k + 1; r < F; ++r)
        {
            double *mr = Fr + (size_t)r * ld, *mi = Fi + (size_t)r * ld;
            double vr = mr[k], vi = mi[k];
            double lr = vr * inv_r - vi * inv_i;
            double li = vr * inv_i + vi * inv_r;
            if (check_stab && r >= bs && (lr * lr + li * li) > 1e8)
            { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
            mr[k] = lr;
            mi[k] = li;
            if (lr != 0.0 || li != 0.0)
            {
                for (c = k + 1; c < k1; ++c)
                {
                    double ur = frk[c], ui = fik[c];
                    mr[c] -= (lr * ur - li * ui);
                    mi[c] -= (lr * ui + li * ur);
                }
            }
        }
    }
    return NICS_OK;
}

static int cmf_check_u_row_stab(
    NicsLUContext *ctx, const NicsCMFSN *sn,
    const double *Fr, const double *Fi, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
    _uint_t F = sn->bs + sn->m, ld = sn->f_ld;
    for (_uint_t k = k0; k < k1; ++k)
    {
        const double *frk = Fr + (size_t)k * ld, *fik = Fi + (size_t)k * ld;
        double pr = frk[k], pi = fik[k];
        double pabs2 = pr * pr + pi * pi;
        double rmax2 = pabs2;
        int need_hypot = (!isfinite(pabs2) || pabs2 == 0.0 || pabs2 < 1e-280 || pabs2 > 1e280);
        if (!need_hypot)
        {
            for (_uint_t c = k + 1; c < F; ++c)
            {
                double vr = frk[c], vi = fik[c];
                double av2 = vr * vr + vi * vi;
                if (!isfinite(av2) || (av2 == 0.0 && (vr != 0.0 || vi != 0.0)))
                {
                    need_hypot = 1;
                    break;
                }
                if (av2 > rmax2) rmax2 = av2;
            }
        }
        if (need_hypot)
        {
            double pabs = nics_cabs(pr, pi), rmax = pabs;
            for (_uint_t c = k + 1; c < F; ++c)
            {
                double av = nics_cabs(frk[c], fik[c]);
                if (av > rmax) rmax = av;
            }
            if (pabs < 1e-12 * rmax)
            { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        }
        else if (pabs2 < 1e-24 * rmax2)
        {
            *sing_row = ctx->row_perm[sn->s0 + k];
            return NICS_ERR_NUM_SINGULAR;
        }
    }
    return NICS_OK;
}

static void cmf_extract_factors_and_cb(
    const NicsCMFSN *sn, const double *Fr, const double *Fi, double *cb_out)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f_ld;
    size_t u_plane = (size_t)bs * (size_t)sn->u_ld;
    size_t l_plane = (size_t)F  * (size_t)sn->l_ld;
    double *Ur = sn->u_data, *Ui = sn->u_data + u_plane;
    double *Lr = sn->l_data, *Li = sn->l_data + l_plane;
    _uint_t r;

    for (r = 0; r < bs; ++r)
    {
        memcpy(Ur + (size_t)r * sn->u_ld, Fr + (size_t)r * ld, (size_t)F * sizeof(double));
        memcpy(Ui + (size_t)r * sn->u_ld, Fi + (size_t)r * ld, (size_t)F * sizeof(double));
    }
    for (r = 0; r < F; ++r)
    {
        memcpy(Lr + (size_t)r * sn->l_ld, Fr + (size_t)r * ld, (size_t)bs * sizeof(double));
        memcpy(Li + (size_t)r * sn->l_ld, Fi + (size_t)r * ld, (size_t)bs * sizeof(double));
    }
    if (m > 0 && cb_out)
    {
        size_t c_plane = (size_t)m * (size_t)sn->cb_ld;
        double *Cr = cb_out, *Ci = cb_out + c_plane;
        for (r = 0; r < m; ++r)
        {
            memcpy(Cr + (size_t)r * sn->cb_ld, Fr + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
            memcpy(Ci + (size_t)r * sn->cb_ld, Fi + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(double));
        }
    }
}

static int cmf_factor_front_serial(
    NicsLUContext *ctx, const NicsCMFPlan *p, const NicsCMFSN *sn,
    double *M, const double *ax, double *const *child_cbs, double *cb_out,
    int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f_ld, k0;
    size_t plane = (size_t)F * (size_t)ld;
    double *Fr = M, *Fi = M + plane;
    const _uint_t PB = 32U;

    cmf_scatter_and_assemble(p, sn, Fr, Fi, ax, child_cbs);

    _uint_t *piv_loc = p->piv_all ? (p->piv_all + sn->s0) : NULL;
    for (k0 = 0; k0 < bs; k0 += PB)
    {
        _uint_t k1 = k0 + PB;
        int ret;
        if (k1 > bs) k1 = bs;
        ret = cmf_factor_panel_cols(ctx, sn, Fr, Fi, k0, k1, piv_loc, check_stab, sing_row);
        if (ret != NICS_OK) return ret;
        if (piv_loc)
        {
            cmf_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, 0, k0);
            cmf_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, k1, F);
        }
        cmf_ztrsm_u(Fr, Fi, ld, k0, k1 - k0, k1, F);
        if (check_stab)
        {
            ret = cmf_check_u_row_stab(ctx, sn, Fr, Fi, k0, k1, sing_row);
            if (ret != NICS_OK) return ret;
        }
        cmf_zgemm_sub(Fr + (size_t)k1 * ld + k1, Fi + (size_t)k1 * ld + k1, ld,
                      Fr + (size_t)k1 * ld + k0, Fi + (size_t)k1 * ld + k0, ld,
                      Fr + (size_t)k0 * ld + k1, Fi + (size_t)k0 * ld + k1, ld,
                      0, F - k1, 0, F - k1, k1 - k0);
    }

    cmf_extract_factors_and_cb(sn, Fr, Fi, cb_out);
    return NICS_OK;
}

static int cmf_run_subtree(
    NicsLUContext *ctx, NicsCMFPlan *p, _uint_t s, int tid,
    const double *ax, size_t cb_top,
    int check_stab, _uint_t *sing_row)
{
    const NicsCMFSN *sn = &p->sns[s];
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
        int ret = cmf_run_subtree(ctx, p, c, tid, ax, cur_top, check_stab, sing_row);
        if (ret != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return ret;
        }
        child_offs[ci] = cur_top;
        if (p->sns[c].m > 0 && !p->sns[c].spine_cb)
            cur_top += 2 * (size_t)p->sns[c].m * (size_t)p->sns[c].cb_ld;
    }

    {
        size_t f_need = 2 * (size_t)(sn->bs + sn->m) * (size_t)sn->f_ld;
        size_t cb_sz  = (sn->m > 0 && sn->parent != NICS_EMPTY && !sn->spine_cb)
                      ? (2 * (size_t)sn->m * (size_t)sn->cb_ld) : 0;
        double *cb_dst = NULL;
        int ret;
        if (cmf_ensure_worker(p, tid, cb_top + cb_sz + 16, f_need) != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return NICS_ERR_OOM;
        }
        for (ci = 0; ci < nc; ++ci)
        {
            _uint_t c = p->children[sn->ch_off + ci];
            const NicsCMFSN *ch = &p->sns[c];
            if (ch->m == 0) child_cbs[ci] = NULL;
            else if (ch->spine_cb) child_cbs[ci] = ch->spine_cb;
            else child_cbs[ci] = p->cb_stacks[tid] + child_offs[ci];
        }
        if (sn->m > 0 && sn->parent != NICS_EMPTY)
            cb_dst = sn->spine_cb ? sn->spine_cb : (p->cb_stacks[tid] + cb_top);

        ret = cmf_factor_front_serial(ctx, p, sn, p->front_bufs[tid], ax, child_cbs, cb_dst, check_stab, sing_row);
        if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
        return ret;
    }
}

static void cmf_barrier(NicsCMFPlan *p, int nth)
{
    nics_fast_barrier_wait(&p->par_bar_cnt, &p->par_bar_gen, &p->par_bar_waiters, nth);
}

static inline int cmf_is_par_front(const NicsCMFSN *sn, int nth)
{
    if (nth <= 1) return 0;
    _uint_t F = sn->bs + sn->m;
    if (F < 160U) return 0;
    double bs = (double)sn->bs, m = (double)sn->m;
    double fl = 8.0 * bs * (bs * bs / 3.0 + bs * m + m * m);
    return (fl >= 4.0e6);
}

static void cmf_run_spine_range(
    NicsLUContext *ctx, NicsCMFPlan *p,
    _uint_t sp_begin, _uint_t sp_end,
    double *buf_M, int tid, int nth,
    volatile int *bar_cnt, volatile int *bar_gen, volatile int *bar_waiters,
    volatile int *err_slot,
    const double *ax, int check_stab)
{
    int ep = 0;
    for (_uint_t sp = sp_begin; sp < sp_end; ++sp)
    {
        _uint_t s = p->spine_list[sp];
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f_ld, k0;
        size_t plane = (size_t)F * (size_t)ld;
        double *Fr = buf_M, *Fi = buf_M + plane;
        const _uint_t PB = 32U;

        if (!cmf_is_par_front(sn, nth))
        {
            _uint_t sp_burst_end = sp + 1U;
            while (sp_burst_end < sp_end &&
                   !cmf_is_par_front(&p->sns[p->spine_list[sp_burst_end]], nth))
                sp_burst_end++;
            if (tid == 0)
            {
                for (_uint_t bsp = sp; bsp < sp_burst_end; ++bsp)
                {
                    if (__atomic_load_n(&err_slot[ep], __ATOMIC_RELAXED) != NICS_OK) break;
                    _uint_t bsid = p->spine_list[bsp];
                    const NicsCMFSN *bsn = &p->sns[bsid];
                    _uint_t b_bs = bsn->bs, b_m = bsn->m, b_F = b_bs + b_m, b_ld = bsn->f_ld, b_k0;
                    size_t b_plane = (size_t)b_F * (size_t)b_ld;
                    double *bFr = buf_M, *bFi = buf_M + b_plane;
                    _uint_t *b_piv = p->piv_all ? (p->piv_all + bsn->s0) : NULL;
                    double *cc_local[128];
                    double **cc = (bsn->n_child <= 128) ? cc_local : (double **)malloc((size_t)bsn->n_child * sizeof(double *));
                    if (!cc) { __atomic_store_n(&err_slot[ep], NICS_ERR_OOM, __ATOMIC_RELEASE); break; }
                    for (_uint_t ci = 0; ci < bsn->n_child; ++ci)
                        cc[ci] = p->sns[p->children[bsn->ch_off + ci]].spine_cb;
                    cmf_scatter_and_assemble(p, bsn, bFr, bFi, ax, cc);
                    if (cc != cc_local) free(cc);
                    _uint_t sr = 0;
                    for (b_k0 = 0; b_k0 < b_bs; b_k0 += PB)
                    {
                        _uint_t b_k1 = (b_k0 + PB > b_bs) ? b_bs : (b_k0 + PB);
                        int ret = cmf_factor_panel_cols(ctx, bsn, bFr, bFi, b_k0, b_k1, b_piv, check_stab, &sr);
                        if (ret != NICS_OK)
                        {
                            int exp = NICS_OK;
                            if (__atomic_compare_exchange_n(&err_slot[ep], &exp, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                p->par_sing_row = sr;
                            break;
                        }
                        if (b_piv)
                        {
                            cmf_zlaswp_cols(bFr, bFi, b_ld, b_piv, b_k0, b_k1, 0, b_k0);
                            cmf_zlaswp_cols(bFr, bFi, b_ld, b_piv, b_k0, b_k1, b_k1, b_F);
                        }
                        cmf_ztrsm_u(bFr, bFi, b_ld, b_k0, b_k1 - b_k0, b_k1, b_F);
                        if (check_stab)
                        {
                            ret = cmf_check_u_row_stab(ctx, bsn, bFr, bFi, b_k0, b_k1, &sr);
                            if (ret != NICS_OK)
                            {
                                int exp = NICS_OK;
                                if (__atomic_compare_exchange_n(&err_slot[ep], &exp, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                    p->par_sing_row = sr;
                                break;
                            }
                        }
                        cmf_zgemm_sub(bFr + (size_t)b_k1 * b_ld + b_k1, bFi + (size_t)b_k1 * b_ld + b_k1, b_ld,
                                      bFr + (size_t)b_k1 * b_ld + b_k0, bFi + (size_t)b_k1 * b_ld + b_k0, b_ld,
                                      bFr + (size_t)b_k0 * b_ld + b_k1, bFi + (size_t)b_k0 * b_ld + b_k1, b_ld,
                                      0, b_F - b_k1, 0, b_F - b_k1, b_k1 - b_k0);
                    }
                    if (__atomic_load_n(&err_slot[ep], __ATOMIC_RELAXED) == NICS_OK)
                        cmf_extract_factors_and_cb(bsn, bFr, bFi, bsn->spine_cb);
                }
            }
            if (nth > 1) nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;
            sp = sp_burst_end - 1U;
            continue;
        }

        if (tid == 0)
        {
            double *cc_local[128];
            double **cc = (sn->n_child <= 128) ? cc_local : (double **)malloc((size_t)sn->n_child * sizeof(double *));
            if (!cc) __atomic_store_n(&err_slot[ep], NICS_ERR_OOM, __ATOMIC_RELEASE);
            else
            {
                for (_uint_t ci = 0; ci < sn->n_child; ++ci)
                    cc[ci] = p->sns[p->children[sn->ch_off + ci]].spine_cb;
                cmf_scatter_and_assemble(p, sn, Fr, Fi, ax, cc);
                if (cc != cc_local) free(cc);
            }
        }
        if (nth > 1) nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;

        _uint_t *piv_loc = p->piv_all ? (p->piv_all + sn->s0) : NULL;

        for (k0 = 0; k0 < bs; k0 += PB)
        {
            _uint_t k1 = (k0 + PB > bs) ? bs : (k0 + PB);
            _uint_t kb = k1 - k0;

            if (tid == 0)
            {
                _uint_t sr = 0;
                int ret = cmf_factor_panel_cols(ctx, sn, Fr, Fi, k0, k1, piv_loc, check_stab, &sr);
                if (ret != NICS_OK)
                {
                    int exp = NICS_OK;
                    if (__atomic_compare_exchange_n(&err_slot[ep], &exp, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                        p->par_sing_row = sr;
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            /* Static parallel fused right-ZLASWP + ZTRSM + per-tile U stability check across [k1 .. F) */
            if (k1 < F)
            {
                _uint_t ncol = F - k1;
                _uint_t c0 = k1 + (((_uint_t)tid * ncol) / (_uint_t)nth);
                _uint_t c1 = k1 + (((_uint_t)(tid + 1) * ncol) / (_uint_t)nth);
                if (c0 < c1)
                {
                    if (piv_loc) cmf_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, c0, c1);
                    cmf_ztrsm_u(Fr, Fi, ld, k0, kb, c0, c1);
                    if (check_stab)
                    {
                        for (_uint_t kk = k0; kk < k1; ++kk)
                        {
                            const double *frk = Fr + (size_t)kk * ld, *fik = Fi + (size_t)kk * ld;
                            double pr = frk[kk], pi = fik[kk];
                            double pabs2 = pr * pr + pi * pi;
                            int need_hypot = (!isfinite(pabs2) || pabs2 == 0.0 || pabs2 < 1e-280 || pabs2 > 1e250);
                            if (!need_hypot)
                            {
                                double thr2 = pabs2 * 1e24;
                                for (_uint_t cc = c0; cc < c1; ++cc)
                                {
                                    double vr = frk[cc], vi = fik[cc];
                                    double av2 = vr * vr + vi * vi;
                                    if (!isfinite(av2)) { need_hypot = 1; break; }
                                    if (av2 > thr2)
                                    {
                                        int exp = NICS_OK;
                                        if (__atomic_compare_exchange_n(&err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                            p->par_sing_row = ctx->row_perm[sn->s0 + kk];
                                        break;
                                    }
                                }
                            }
                            if (need_hypot)
                            {
                                double pabs = nics_cabs(pr, pi);
                                double thr = pabs * 1e12;
                                for (_uint_t cc = c0; cc < c1; ++cc)
                                {
                                    if (nics_cabs(frk[cc], fik[cc]) > thr)
                                    {
                                        int exp = NICS_OK;
                                        if (__atomic_compare_exchange_n(&err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                            p->par_sing_row = ctx->row_perm[sn->s0 + kk];
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            /* Static parallel ZGEMM across trailing rows [k1 .. F) in multiples of 4 */
            if (k1 < F)
            {
                _uint_t nrow = F - k1;
                _uint_t nblk = (nrow + 3U) >> 2;
                _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)nth) << 2;
                _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)nth) << 2;
                if (r0 > nrow) r0 = nrow;
                if (r1 > nrow) r1 = nrow;
                if (r0 < r1)
                {
                    cmf_zgemm_sub(Fr + (size_t)k1 * ld + k1, Fi + (size_t)k1 * ld + k1, ld,
                                  Fr + (size_t)k1 * ld + k0, Fi + (size_t)k1 * ld + k0, ld,
                                  Fr + (size_t)k0 * ld + k1, Fi + (size_t)k0 * ld + k1, ld,
                                  r0, r1, 0, F - k1, kb);
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        }

        /* Single parallel deferred left-ZLASWP pass across panel blocks [c0 .. c1) */
        if (piv_loc && bs > PB)
        {
            _uint_t npan = (bs + PB - 1U) / PB;
            for (_uint_t pi = (_uint_t)tid; pi + 1 < npan; pi += (_uint_t)nth)
            {
                _uint_t c0 = pi * PB, c1 = c0 + PB;
                cmf_zlaswp_cols(Fr, Fi, ld, piv_loc, c1, bs, c0, c1);
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        }

        if (tid == 0)
            cmf_extract_factors_and_cb(sn, Fr, Fi, sn->spine_cb);
        nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
    }
}

/* ============================================================================
 * Delayed-Pivot Complex Multifrontal (DP-CMF)
 *
 * Triggered lazily ONLY when standard CMF trips the |L_21| > 1e4 guard on
 * indefinite complex matrices (e.g. qc2534). Delays unstable columns/rows
 * to parent(s) where they become fully summed and pivot cleanly against the
 * large off-diagonal entries, achieving relres ~ 1e-14 with full AVX-512F
 * ZGEMM and multi-core parallelism.
 * ============================================================================ */

static int cmf_dp_ensure_front(NicsCMFPlan *p, size_t need_d)
{
    if (need_d <= p->dp_front_cap) return NICS_OK;
    size_t cap = need_d + (need_d >> 2) + 256;
    void *mem = NULL;
    if (posix_memalign(&mem, 64, cap * sizeof(double)) != 0) return NICS_ERR_OOM;
    free(p->dp_front_M);
    p->dp_front_M = (double *)mem;
    p->dp_front_cap = cap;
    return NICS_OK;
}

static int cmf_dp_ensure_sn_bufs(NicsCMFSN *sn, _uint_t F, _uint_t bs_elim, _uint_t u_ld, _uint_t l_ld)
{
    if (F > sn->dp_gid_cap)
    {
        _uint_t *rg = (_uint_t *)malloc((size_t)F * sizeof(_uint_t));
        _uint_t *cg = (_uint_t *)malloc((size_t)F * sizeof(_uint_t));
        if (!rg || !cg) { free(rg); free(cg); return NICS_ERR_OOM; }
        free(sn->dp_row_gid); free(sn->dp_col_gid);
        sn->dp_row_gid = rg; sn->dp_col_gid = cg;
        sn->dp_gid_cap = F;
    }
    if (bs_elim > sn->dp_inv_cap)
    {
        double *iv = (double *)malloc(2 * (size_t)bs_elim * sizeof(double));
        if (!iv) return NICS_ERR_OOM;
        free(sn->dp_diag_inv);
        sn->dp_diag_inv = iv;
        sn->dp_inv_cap = bs_elim;
    }
    size_t un = 2 * (size_t)bs_elim * (size_t)u_ld;
    if (un > sn->dp_u_cap)
    {
        void *pu = NULL;
        if (posix_memalign(&pu, 64, (un ? un : 8) * sizeof(double)) != 0) return NICS_ERR_OOM;
        free(sn->dp_u_data);
        sn->dp_u_data = (double *)pu;
        sn->dp_u_cap = un ? un : 8;
    }
    size_t ln = 2 * (size_t)F * (size_t)l_ld;
    if (ln > sn->dp_l_cap)
    {
        void *pl = NULL;
        if (posix_memalign(&pl, 64, (ln ? ln : 8) * sizeof(double)) != 0) return NICS_ERR_OOM;
        free(sn->dp_l_data);
        sn->dp_l_data = (double *)pl;
        sn->dp_l_cap = ln ? ln : 8;
    }
    return NICS_OK;
}

static inline void cmf_dp_swap_rows(double *Fr, double *Fi, _uint_t ld, _uint_t F, _uint_t r1, _uint_t r2)
{
    if (r1 == r2) return;
    double *a_r = Fr + (size_t)r1 * ld, *a_i = Fi + (size_t)r1 * ld;
    double *b_r = Fr + (size_t)r2 * ld, *b_i = Fi + (size_t)r2 * ld;
    for (_uint_t c = 0; c < F; ++c)
    {
        double tr = a_r[c]; a_r[c] = b_r[c]; b_r[c] = tr;
        double ti = a_i[c]; a_i[c] = b_i[c]; b_i[c] = ti;
    }
}

static inline void cmf_dp_swap_cols(double *Fr, double *Fi, _uint_t ld, _uint_t F, _uint_t c1, _uint_t c2)
{
    if (c1 == c2) return;
    for (_uint_t r = 0; r < F; ++r)
    {
        size_t o = (size_t)r * ld;
        double tr = Fr[o + c1]; Fr[o + c1] = Fr[o + c2]; Fr[o + c2] = tr;
        double ti = Fi[o + c1]; Fi[o + c1] = Fi[o + c2]; Fi[o + c2] = ti;
    }
}

/* Assemble front s with delayed children into (Fr, Fi) and populate row_gid/col_gid */
static int cmf_dp_assemble_front(
    NicsCMFPlan *p, _uint_t s, const double *ax,
    _uint_t *out_bs_eff, _uint_t *out_F, _uint_t *out_ld)
{
    NicsCMFSN *sn = &p->sns[s];
    _uint_t d_in = 0;
    for (_uint_t ci = 0; ci < sn->n_child; ++ci)
        d_in += p->sns[p->children[sn->ch_off + ci]].dp_d_out;
    _uint_t bs_eff = sn->bs + d_in;
    _uint_t m = sn->m;
    _uint_t F = bs_eff + m;
    _uint_t ld = (F + 7U) & ~7U;
    size_t plane = (size_t)F * (size_t)ld;

    if (cmf_dp_ensure_front(p, 2 * plane) != NICS_OK) return NICS_ERR_OOM;
    if (F > sn->dp_gid_cap)
    {
        _uint_t *rg = (_uint_t *)malloc((size_t)F * sizeof(_uint_t));
        _uint_t *cg = (_uint_t *)malloc((size_t)F * sizeof(_uint_t));
        if (!rg || !cg) { free(rg); free(cg); return NICS_ERR_OOM; }
        free(sn->dp_row_gid); free(sn->dp_col_gid);
        sn->dp_row_gid = rg; sn->dp_col_gid = cg;
        sn->dp_gid_cap = F;
    }

    double *Fr = p->dp_front_M, *Fi = p->dp_front_M + plane;
    memset(Fr, 0, 2 * plane * sizeof(double));

    for (_uint_t i = 0; i < sn->bs; ++i)
    {
        sn->dp_row_gid[i] = sn->s0 + i;
        sn->dp_col_gid[i] = sn->s0 + i;
    }
    _uint_t d_off = sn->bs;
    for (_uint_t ci = 0; ci < sn->n_child; ++ci)
    {
        const NicsCMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        for (_uint_t j = 0; j < ch->dp_d_out; ++j)
        {
            sn->dp_row_gid[d_off] = ch->dp_row_gid[ch->dp_bs_elim + j];
            sn->dp_col_gid[d_off] = ch->dp_col_gid[ch->dp_bs_elim + j];
            d_off++;
        }
    }
    for (_uint_t j = 0; j < m; ++j)
    {
        sn->dp_row_gid[bs_eff + j] = sn->cols[j];
        sn->dp_col_gid[bs_eff + j] = sn->cols[j];
    }

    /* Scatter original B entries (shifting trailing indices >= sn->bs by +d_in) */
    _uint_t sc_e = sn->sc_off + sn->sc_cnt;
    if (p->b_scale)
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            _uint_t lr = p->b_r[q], lc = p->b_c[q];
            if (lr >= sn->bs) lr += d_in;
            if (lc >= sn->bs) lc += d_in;
            size_t pos = (size_t)lr * ld + lc;
            size_t mp = p->b_mp[q];
            double sc = p->b_scale[q];
            Fr[pos] = sc * ax[2 * mp];
            Fi[pos] = sc * ax[2 * mp + 1];
        }
    }
    else
    {
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            _uint_t lr = p->b_r[q], lc = p->b_c[q];
            if (lr >= sn->bs) lr += d_in;
            if (lc >= sn->bs) lc += d_in;
            size_t pos = (size_t)lr * ld + lc;
            size_t mp = p->b_mp[q];
            Fr[pos] = ax[2 * mp];
            Fi[pos] = ax[2 * mp + 1];
        }
    }

    /* Extend-add children CBs and immediately release them */
    d_off = sn->bs;
    _uint_t cmap_loc[512];
    for (_uint_t ci = 0; ci < sn->n_child; ++ci)
    {
        NicsCMFSN *ch = &p->sns[p->children[sn->ch_off + ci]];
        _uint_t dc = ch->dp_d_out, cb_dim = dc + ch->m;
        if (cb_dim > 0 && ch->dp_cb)
        {
            _uint_t *cmap = (cb_dim <= 512U) ? cmap_loc : (_uint_t *)malloc((size_t)cb_dim * sizeof(_uint_t));
            if (!cmap) return NICS_ERR_OOM;
            for (_uint_t j = 0; j < dc; ++j) cmap[j] = d_off + j;
            for (_uint_t j = 0; j < ch->m; ++j)
            {
                _uint_t r = p->rel_pos[ch->rel_off + j];
                cmap[dc + j] = (r >= sn->bs) ? (r + d_in) : r;
            }
            const double *CBr = ch->dp_cb;
            const double *CBi = ch->dp_cb + (size_t)cb_dim * (size_t)ch->dp_cb_ld;
            cmf_extend_add(Fr, Fi, ld, CBr, CBi, ch->dp_cb_ld, cmap, cb_dim);
            if (cmap != cmap_loc) free(cmap);
        }
        d_off += dc;
    }

    *out_bs_eff = bs_eff;
    *out_F = F;
    *out_ld = ld;
    return NICS_OK;
}

/* Factor panel [k0 .. *io_k1) with threshold partial pivoting & pivot delaying.
 * *out_c_upd returns the column index up to which [k0 .. *io_k1) has already been updated. */
static int cmf_dp_factor_panel(
    double *Fr, double *Fi, _uint_t ld, _uint_t F,
    _uint_t k0, _uint_t *io_k1, _uint_t *io_bs_lim, _uint_t *out_c_upd,
    int can_delay, _uint_t *row_gid, _uint_t *col_gid)
{
    _uint_t k1 = *io_k1;
    _uint_t bs_lim = *io_bs_lim;
    _uint_t c_upd = k1;
    _uint_t k = k0;

    while (k < k1)
    {
        /* Find largest pivot in fully-summed rows [k .. bs_lim) */
        _uint_t piv_r = k;
        double pabs2 = Fr[(size_t)k * ld + k] * Fr[(size_t)k * ld + k]
                     + Fi[(size_t)k * ld + k] * Fi[(size_t)k * ld + k];
        for (_uint_t r = k + 1; r < bs_lim; ++r)
        {
            double vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
            double a2 = vr * vr + vi * vi;
            if (a2 > pabs2) { pabs2 = a2; piv_r = r; }
        }

        int need_delay = (pabs2 == 0.0);
        if (!need_delay && can_delay)
        {
            /* Threshold partial pivoting: require |L_21| <= 1e3 (|L_21|^2 <= 1e6) */
            double max21 = 0.0;
            for (_uint_t r = bs_lim; r < F; ++r)
            {
                double vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
                double a2 = vr * vr + vi * vi;
                if (a2 > max21) max21 = a2;
            }
            if (max21 > 1e6 * pabs2) need_delay = 1;
        }

        if (need_delay)
        {
            if (!can_delay) return NICS_ERR_NUM_SINGULAR;
            if (k > k0)
            {
                /* Close current panel before k; cols [k..c_upd) are already updated,
                 * so trailing ZTRSM+ZGEMM will only update cols [c_upd..F)! */
                k1 = k;
                break;
            }
            /* k == k0: all cols [k0..F) are in identical update state -> exact symmetric swap to bs_lim-1 */
            _uint_t last = bs_lim - 1U;
            if (k != last)
            {
                cmf_dp_swap_rows(Fr, Fi, ld, F, k, last);
                cmf_dp_swap_cols(Fr, Fi, ld, F, k, last);
                _uint_t tr = row_gid[k]; row_gid[k] = row_gid[last]; row_gid[last] = tr;
                _uint_t tc = col_gid[k]; col_gid[k] = col_gid[last]; col_gid[last] = tc;
            }
            bs_lim--;
            if (k1 > bs_lim) k1 = bs_lim;
            c_upd = k1;
            continue;
        }

        if (k == k0) c_upd = k1;

        if (piv_r != k)
        {
            cmf_dp_swap_rows(Fr, Fi, ld, F, k, piv_r);
            _uint_t tr = row_gid[k]; row_gid[k] = row_gid[piv_r]; row_gid[piv_r] = tr;
        }

        double *frk = Fr + (size_t)k * ld, *fik = Fi + (size_t)k * ld;
        double pr = frk[k], pi = fik[k];
        pabs2 = pr * pr + pi * pi;
        if (nics_is_bad_double(pr) || nics_is_bad_double(pi)) return NICS_ERR_ABNORMAL_VAL;
        if (pabs2 == 0.0) return NICS_ERR_NUM_SINGULAR;

        double inv_r = pr / pabs2, inv_i = -pi / pabs2;
        _uint_t c0 = k + 1U;
        for (_uint_t r = c0; r < F; ++r)
        {
            double * __restrict mr = Fr + (size_t)r * ld;
            double * __restrict mi = Fi + (size_t)r * ld;
            double vr = mr[k], vi = mi[k];
            double lr = vr * inv_r - vi * inv_i;
            double li = vr * inv_i + vi * inv_r;
            mr[k] = lr; mi[k] = li;
            if (lr != 0.0 || li != 0.0)
            {
                for (_uint_t c = c0; c < k1; ++c)
                {
                    double ur = frk[c], ui = fik[c];
                    mr[c] -= lr * ur - li * ui;
                    mi[c] -= lr * ui + li * ur;
                }
            }
        }
        k++;
    }

    *io_k1 = k1;
    *io_bs_lim = bs_lim;
    *out_c_upd = c_upd;
    return NICS_OK;
}

static int cmf_dp_extract_front(
    NicsCMFSN *sn, const double *Fr, const double *Fi,
    _uint_t bs_eff, _uint_t bs_elim, _uint_t F, _uint_t ld)
{
    _uint_t d_out = bs_eff - bs_elim;
    _uint_t cb_dim = d_out + sn->m;
    _uint_t u_ld = (F + 7U) & ~7U;
    _uint_t l_ld = (bs_elim + 7U) & ~7U;
    _uint_t cb_ld = (cb_dim + 7U) & ~7U;

    if (cmf_dp_ensure_sn_bufs(sn, F, bs_elim, u_ld, l_ld) != NICS_OK)
        return NICS_ERR_OOM;

    sn->dp_bs_elim = bs_elim;
    sn->dp_d_out = d_out;
    sn->dp_F = F;
    sn->dp_u_ld = u_ld;
    sn->dp_l_ld = l_ld;
    sn->dp_cb_ld = cb_ld;

    if (bs_elim > 0)
    {
        double *Ur = sn->dp_u_data, *Ui = sn->dp_u_data + (size_t)bs_elim * u_ld;
        double *Lr = sn->dp_l_data, *Li = sn->dp_l_data + (size_t)F * l_ld;
        for (_uint_t r = 0; r < bs_elim; ++r)
        {
            const double *fr = Fr + (size_t)r * ld, *fi = Fi + (size_t)r * ld;
            memcpy(Ur + (size_t)r * u_ld, fr, (size_t)F * sizeof(double));
            memcpy(Ui + (size_t)r * u_ld, fi, (size_t)F * sizeof(double));
            double pr = fr[r], pi = fi[r], a2 = pr * pr + pi * pi;
            sn->dp_diag_inv[2 * r]     =  pr / a2;
            sn->dp_diag_inv[2 * r + 1] = -pi / a2;
        }
        for (_uint_t r = 0; r < F; ++r)
        {
            memcpy(Lr + (size_t)r * l_ld, Fr + (size_t)r * ld, (size_t)bs_elim * sizeof(double));
            memcpy(Li + (size_t)r * l_ld, Fi + (size_t)r * ld, (size_t)bs_elim * sizeof(double));
        }
    }

    if (cb_dim > 0 && sn->parent != NICS_EMPTY)
    {
        size_t need_cb = 2 * (size_t)cb_dim * (size_t)cb_ld;
        if (need_cb > sn->dp_cb_cap)
        {
            void *pc = NULL;
            if (posix_memalign(&pc, 64, need_cb * sizeof(double)) != 0) return NICS_ERR_OOM;
            free(sn->dp_cb);
            sn->dp_cb = (double *)pc;
            sn->dp_cb_cap = need_cb;
        }
        double *CBr = sn->dp_cb, *CBi = sn->dp_cb + (size_t)cb_dim * cb_ld;
        for (_uint_t r = 0; r < cb_dim; ++r)
        {
            memcpy(CBr + (size_t)r * cb_ld, Fr + (size_t)(bs_elim + r) * ld + bs_elim, (size_t)cb_dim * sizeof(double));
            memcpy(CBi + (size_t)r * cb_ld, Fi + (size_t)(bs_elim + r) * ld + bs_elim, (size_t)cb_dim * sizeof(double));
        }
    }
    return NICS_OK;
}

static void cmf_dp_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    const double *ax = ctx->par_ax;
    int nth = ctx->active_threads;
    volatile int *err_slot = p->team_par_err[0];
    int ep = 0;
    if (tid >= nth) return;

    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        NicsCMFSN *sn = &p->sns[s];
        _uint_t bs_eff = 0, F = 0, ld = 0;

        if (tid == 0)
        {
            int ret = cmf_dp_assemble_front(p, s, ax, &bs_eff, &F, &ld);
            if (ret != NICS_OK)
                __atomic_store_n(&err_slot[ep], ret, __ATOMIC_RELEASE);
            else
            {
                p->dp_F_cur = F;
                p->dp_ld_cur = ld;
                p->dp_bs_lim_cur = bs_eff;
                {
                    double bsd = (double)bs_eff, md = (double)sn->m;
                    double dp_fl = 8.0 * bsd * (bsd * bsd / 3.0 + bsd * md + md * md);
                    p->dp_par_front = (nth > 1 && F >= 160U && dp_fl >= 4.0e6) ? 1 : 0;
                }
            }
        }
        cmf_barrier(p, nth);
        if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;

        F = p->dp_F_cur;
        ld = p->dp_ld_cur;
        size_t plane = (size_t)F * (size_t)ld;
        double *Fr = p->dp_front_M, *Fi = p->dp_front_M + plane;

        if (!p->dp_par_front)
        {
            if (tid == 0)
            {
                _uint_t bs_lim = p->dp_bs_lim_cur;
                _uint_t bs_eff_loc = bs_lim;
                _uint_t PB = (F <= 256U && bs_lim <= 64U) ? bs_lim : 32U;
                if (PB == 0) PB = 1;
                _uint_t k0 = 0;
                while (k0 < bs_lim)
                {
                    _uint_t k1 = (k0 + PB > bs_lim) ? bs_lim : (k0 + PB);
                    _uint_t c_upd = k1;
                    int ret = cmf_dp_factor_panel(Fr, Fi, ld, F, k0, &k1, &bs_lim, &c_upd,
                                                  sn->m > 0, sn->dp_row_gid, sn->dp_col_gid);
                    if (ret != NICS_OK) { __atomic_store_n(&err_slot[ep], ret, __ATOMIC_RELEASE); break; }
                    if (k1 > k0 && c_upd < F)
                    {
                        cmf_ztrsm_u(Fr, Fi, ld, k0, k1 - k0, c_upd, F);
                        cmf_zgemm_sub(Fr + (size_t)k1 * ld + c_upd, Fi + (size_t)k1 * ld + c_upd, ld,
                                      Fr + (size_t)k1 * ld + k0,    Fi + (size_t)k1 * ld + k0,    ld,
                                      Fr + (size_t)k0 * ld + c_upd, Fi + (size_t)k0 * ld + c_upd, ld,
                                      0, F - k1, 0, F - c_upd, k1 - k0);
                    }
                    k0 = k1;
                }
                if (__atomic_load_n(&err_slot[ep], __ATOMIC_RELAXED) == NICS_OK)
                {
                    int ret = cmf_dp_extract_front(sn, Fr, Fi, bs_eff_loc, bs_lim, F, ld);
                    if (ret != NICS_OK) __atomic_store_n(&err_slot[ep], ret, __ATOMIC_RELEASE);
                }
            }
            cmf_barrier(p, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;
            continue;
        }

        /* Parallel DP-CMF front: 2 barriers per panel (panel+ZTRSM on tid 0 -> parallel AVX-512F ZGEMM) */
        _uint_t bs_eff_loc = p->dp_bs_lim_cur;
        _uint_t PB = (F <= 256U && bs_eff_loc <= 64U) ? bs_eff_loc : 32U;
        if (PB == 0) PB = 1;
        _uint_t k0 = 0;
        for (;;)
        {
            if (tid == 0)
            {
                _uint_t bs_lim = p->dp_bs_lim_cur;
                if (k0 >= bs_lim)
                {
                    p->dp_k1_cur = k0;
                    p->dp_k0_cur = k0; /* stores c_upd */
                }
                else
                {
                    _uint_t k1 = (k0 + PB > bs_lim) ? bs_lim : (k0 + PB);
                    _uint_t c_upd = k1;
                    int ret = cmf_dp_factor_panel(Fr, Fi, ld, F, k0, &k1, &bs_lim, &c_upd,
                                                  sn->m > 0, sn->dp_row_gid, sn->dp_col_gid);
                    if (ret == NICS_OK && k1 > k0 && c_upd < F)
                        cmf_ztrsm_u(Fr, Fi, ld, k0, k1 - k0, c_upd, F);
                    p->dp_k1_cur = k1;
                    p->dp_k0_cur = c_upd;
                    p->dp_bs_lim_cur = bs_lim;
                    if (ret != NICS_OK) __atomic_store_n(&err_slot[ep], ret, __ATOMIC_RELEASE);
                }
            }
            cmf_barrier(p, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            _uint_t k1 = p->dp_k1_cur;
            _uint_t c_upd = p->dp_k0_cur;
            _uint_t bs_lim = p->dp_bs_lim_cur;
            if (k0 >= bs_lim && k1 == k0) break;

            if (k1 > k0 && c_upd < F)
            {
                _uint_t kb = k1 - k0;
                _uint_t nrow = F - k1;
                _uint_t nblk = (nrow + 3U) >> 2;
                _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)nth) << 2;
                _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)nth) << 2;
                if (r0 > nrow) r0 = nrow;
                if (r1 > nrow) r1 = nrow;
                if (r0 < r1)
                {
                    cmf_zgemm_sub(Fr + (size_t)k1 * ld + c_upd, Fi + (size_t)k1 * ld + c_upd, ld,
                                  Fr + (size_t)k1 * ld + k0,    Fi + (size_t)k1 * ld + k0,    ld,
                                  Fr + (size_t)k0 * ld + c_upd, Fi + (size_t)k0 * ld + c_upd, ld,
                                  r0, r1, 0, F - c_upd, kb);
                }
            }
            k0 = k1;
            cmf_barrier(p, nth);
        }

        if (tid == 0)
        {
            int ret = cmf_dp_extract_front(sn, Fr, Fi, bs_eff_loc, p->dp_bs_lim_cur, F, ld);
            if (ret != NICS_OK) __atomic_store_n(&err_slot[ep], ret, __ATOMIC_RELEASE);
        }
        /* Always synchronize before checking par_err or overwriting dp_*_cur in front s+1 */
        cmf_barrier(p, nth);
        if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;
    }
}

static int cmf_dp_factor_serial(NicsLUContext *ctx, NicsCMFPlan *p, const _double_t *ax)
{
    for (_uint_t s = 0; s < p->nsn; ++s)
    {
        NicsCMFSN *sn = &p->sns[s];
        _uint_t bs_eff = 0, F = 0, ld = 0;
        int ret = cmf_dp_assemble_front(p, s, ax, &bs_eff, &F, &ld);
        if (ret != NICS_OK) return ret;
        size_t plane = (size_t)F * (size_t)ld;
        double *Fr = p->dp_front_M, *Fi = p->dp_front_M + plane;
        _uint_t bs_lim = bs_eff;
        _uint_t PB = (F <= 256U && bs_eff <= 64U) ? bs_eff : 32U;
        if (PB == 0) PB = 1;
        _uint_t k0 = 0;
        while (k0 < bs_lim)
        {
            _uint_t k1 = (k0 + PB > bs_lim) ? bs_lim : (k0 + PB);
            _uint_t c_upd = k1;
            ret = cmf_dp_factor_panel(Fr, Fi, ld, F, k0, &k1, &bs_lim, &c_upd,
                                      sn->m > 0, sn->dp_row_gid, sn->dp_col_gid);
            if (ret != NICS_OK) return ret;
            if (k1 > k0 && c_upd < F)
            {
                cmf_ztrsm_u(Fr, Fi, ld, k0, k1 - k0, c_upd, F);
                cmf_zgemm_sub(Fr + (size_t)k1 * ld + c_upd, Fi + (size_t)k1 * ld + c_upd, ld,
                              Fr + (size_t)k1 * ld + k0,    Fi + (size_t)k1 * ld + k0,    ld,
                              Fr + (size_t)k0 * ld + c_upd, Fi + (size_t)k0 * ld + c_upd, ld,
                              0, F - k1, 0, F - c_upd, k1 - k0);
            }
            k0 = k1;
        }
        ret = cmf_dp_extract_front(sn, Fr, Fi, bs_eff, bs_lim, F, ld);
        if (ret != NICS_OK) return ret;
    }
    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0;
    return NICS_OK;
}

void nics_mf_worker_complex_entry(NicsLUContext *ctx, int tid)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    const double *ax = ctx->par_ax;
    int nth = ctx->active_threads;
    int check_stab = p->par_check_stab;

    if (p->dp_mode)
    {
        cmf_dp_worker_entry(ctx, tid);
        return;
    }

    if (cmf_ensure_worker(p, tid, p->max_sub_cb, p->max_front_d) != NICS_OK)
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
        ret = cmf_run_subtree(ctx, p, p->subtrees[idx], tid, ax, 0, check_stab, &sr);
        if (ret != NICS_OK)
        {
            int expected = NICS_OK;
            if (__atomic_compare_exchange_n(&p->par_err, &expected, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                p->par_sing_row = sr;
            break;
        }
    }

    cmf_barrier(p, nth);
    if (__atomic_load_n(&p->par_err, __ATOMIC_ACQUIRE) != NICS_OK || p->n_spine == 0)
        return;

    /* 2-team concurrent independent spine factorization (e.g. 2 balanced BTF blocks) */
    if (p->n_spine_teams == 2 && p->spine_M2 != NULL && nth >= 2)
    {
        int half = nth / 2;
        if (tid < half)
            cmf_run_spine_range(ctx, p, 0, p->spine_split, p->spine_M, tid, half,
                                &p->team_bar_cnt[0], &p->team_bar_gen[0], &p->team_bar_waiters[0],
                                p->team_par_err[0],
                                ax, check_stab);
        else
            cmf_run_spine_range(ctx, p, p->spine_split, p->n_spine, p->spine_M2, tid - half, nth - half,
                                &p->team_bar_cnt[1], &p->team_bar_gen[1], &p->team_bar_waiters[1],
                                p->team_par_err[1],
                                ax, check_stab);
    }
    else
    {
        cmf_run_spine_range(ctx, p, 0, p->n_spine, p->spine_M, tid, nth,
                            &p->par_bar_cnt, &p->par_bar_gen, &p->par_bar_waiters,
                            p->team_par_err[0],
                            ax, check_stab);
    }
}

int nics_mf_factor_complex_serial(NicsLUContext *ctx, const _double_t *ax)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    _uint_t s, sing_row = 0;
    int check_stab = ctx->par_check_piv_stab;
    int ret = NICS_OK;

    if (!p) return NICS_ERR_NOT_ANALYZED;
    if (p->dp_mode)
        return cmf_dp_factor_serial(ctx, p, ax);

    if (cmf_ensure_worker(p, 0, p->max_sub_cb, p->max_front_d) != NICS_OK)
        return NICS_ERR_OOM;
    for (s = 0; s < p->n_subtrees; ++s)
    {
        ret = cmf_run_subtree(ctx, p, p->subtrees[s], 0, ax, 0, check_stab, &sing_row);
        if (ret != NICS_OK) goto TRY_DP;
    }
    for (s = 0; s < p->n_spine; ++s)
    {
        _uint_t sid = p->spine_list[s];
        const NicsCMFSN *sn = &p->sns[sid];
        double *cc_local[128];
        double **cc = (sn->n_child <= 128) ? cc_local : (double **)malloc((size_t)sn->n_child * sizeof(double *));
        if (!cc) return NICS_ERR_OOM;
        for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            cc[ci] = p->sns[p->children[sn->ch_off + ci]].spine_cb;
        if (cmf_ensure_worker(p, 0, 16, 2 * (size_t)(sn->bs + sn->m) * (size_t)sn->f_ld) != NICS_OK)
        {
            if (cc != cc_local) free(cc);
            return NICS_ERR_OOM;
        }
        ret = cmf_factor_front_serial(ctx, p, sn, p->front_bufs[0], ax, cc, sn->spine_cb, check_stab, &sing_row);
        if (cc != cc_local) free(cc);
        if (ret != NICS_OK) goto TRY_DP;
    }

    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0; /* MF complex path */
    return NICS_OK;

TRY_DP:
    if (ret == NICS_ERR_NUM_SINGULAR && check_stab && (!ctx->btf_active || !ctx->btf_has_f))
    {
        p->dp_mode = 1;
        ret = cmf_dp_factor_serial(ctx, p, ax);
        if (ret == NICS_OK) return NICS_OK;
        p->dp_mode = 0;
    }
    ctx->stat[18] = (double)sing_row;
    return ret;
}

int nics_mf_factor_complex_parallel(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    int ret;
    if (!p) return NICS_ERR_NOT_ANALYZED;
    if (threads <= 1 || !ctx->threads_created || ctx->pool_size <= 1)
    {
        ctx->active_threads = 1;
        return nics_mf_factor_complex_serial(ctx, ax);
    }
    ctx->active_threads = (threads < ctx->pool_size) ? threads : ctx->pool_size;
    if (p->dp_mode && p->max_m < 300U)
    {
        ctx->active_threads = 1;
        return nics_mf_factor_complex_serial(ctx, ax);
    }
    ctx->par_ax = ax;
    p->par_check_stab = ctx->par_check_piv_stab;
    p->par_sub_next = 0;
    p->par_bar_cnt = 0;
    p->par_bar_gen = 0;
    p->par_bar_waiters = 0;
    p->team_bar_cnt[0] = 0; p->team_bar_cnt[1] = 0;
    p->team_bar_gen[0] = 0; p->team_bar_gen[1] = 0;
    p->team_bar_waiters[0] = 0; p->team_bar_waiters[1] = 0;
    p->par_err = NICS_OK;
    p->team_par_err[0][0] = NICS_OK; p->team_par_err[0][1] = NICS_OK;
    p->team_par_err[1][0] = NICS_OK; p->team_par_err[1][1] = NICS_OK;
    p->par_sing_row = 0;

    ret = nics_parallel_dispatch(ctx, NICS_JOB_MF_CPLX);
    if (ret != NICS_OK) return ret;
    if (p->par_err == NICS_OK)
    {
        for (int t = 0; t < 2 && p->par_err == NICS_OK; ++t)
            for (int e = 0; e < 2 && p->par_err == NICS_OK; ++e)
                if (p->team_par_err[t][e] != NICS_OK) p->par_err = p->team_par_err[t][e];
    }
    if (p->par_err != NICS_OK)
    {
        if (!p->dp_mode && p->par_err == NICS_ERR_NUM_SINGULAR &&
            ctx->par_check_piv_stab && (!ctx->btf_active || !ctx->btf_has_f))
        {
            p->dp_mode = 1;
            if (p->max_m < 300U)
            {
                ctx->active_threads = 1;
                ret = cmf_dp_factor_serial(ctx, p, ax);
                if (ret == NICS_OK) return NICS_OK;
                p->dp_mode = 0;
            }
            else
            {
                p->par_bar_cnt = 0;
                p->par_bar_gen = 0;
                p->par_bar_waiters = 0;
                p->par_err = NICS_OK;
                p->team_par_err[0][0] = NICS_OK; p->team_par_err[0][1] = NICS_OK;
                p->team_par_err[1][0] = NICS_OK; p->team_par_err[1][1] = NICS_OK;
                ret = nics_parallel_dispatch(ctx, NICS_JOB_MF_CPLX);
                if (ret == NICS_OK && p->par_err == NICS_OK)
                {
                    if (p->team_par_err[0][0] != NICS_OK) p->par_err = p->team_par_err[0][0];
                    else if (p->team_par_err[0][1] != NICS_OK) p->par_err = p->team_par_err[0][1];
                }
                if (ret == NICS_OK && p->par_err == NICS_OK)
                {
                    ctx->total_factor_flops = p->total_flops;
                    ctx->stat[11] = 0.0;
                    ctx->stat[13] = 0.0;
                    ctx->stat[14] += 1.0;
                    ctx->stat[17] = 3.0;
                    return NICS_OK;
                }
                p->dp_mode = 0;
            }
        }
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
 * Complex MF Triangular Solve & Lazy Flat CSR Sync
 * ============================================================================ */

#ifdef NICS_CMF_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline void cmf_zdot_avx512(
    const double * __restrict ar, const double * __restrict ai,
    const double * __restrict xr, const double * __restrict xi,
    _uint_t len, double *out_r, double *out_i)
{
    __m512d sr0 = _mm512_setzero_pd(), si0 = _mm512_setzero_pd();
    _uint_t c = 0;
    for (; c + 7 < len; c += 8)
    {
        __m512d arv = _mm512_loadu_pd(ar + c), aiv = _mm512_loadu_pd(ai + c);
        __m512d xrv = _mm512_loadu_pd(xr + c), xiv = _mm512_loadu_pd(xi + c);
        sr0 = _mm512_fmadd_pd (arv, xrv, sr0); sr0 = _mm512_fnmadd_pd(aiv, xiv, sr0);
        si0 = _mm512_fmadd_pd (arv, xiv, si0); si0 = _mm512_fmadd_pd (aiv, xrv, si0);
    }
    if (c < len)
    {
        __mmask8 mk = (__mmask8)((1U << (len - c)) - 1U);
        __m512d arv = _mm512_maskz_loadu_pd(mk, ar + c);
        __m512d aiv = _mm512_maskz_loadu_pd(mk, ai + c);
        __m512d xrv = _mm512_maskz_loadu_pd(mk, xr + c);
        __m512d xiv = _mm512_maskz_loadu_pd(mk, xi + c);
        sr0 = _mm512_fmadd_pd (arv, xrv, sr0); sr0 = _mm512_fnmadd_pd(aiv, xiv, sr0);
        si0 = _mm512_fmadd_pd (arv, xiv, si0); si0 = _mm512_fmadd_pd (aiv, xrv, si0);
    }
    *out_r = _mm512_reduce_add_pd(sr0);
    *out_i = _mm512_reduce_add_pd(si0);
}
#endif

static void cmf_solve_front_fwd(
    const NicsCMFSN *sn, const _uint_t *piv_loc,
    double * __restrict yr, double * __restrict yi,
    const _int_t *sp_map, double * __restrict sp_ar, double * __restrict sp_ai)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, r, c, i;
    size_t l_plane = (size_t)(bs + m) * (size_t)sn->l_ld;
    const double *Lr = sn->l_data, *Li = sn->l_data + l_plane;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#endif

    if (bs == 1U)
    {
        if (m > 0)
        {
            const _uint_t * __restrict cols = sn->cols;
            const double * __restrict lrr = Lr + 1U;
            const double * __restrict lri = Li + 1U;
            double xr = yr[s0], xi = yi[s0];
            if (!sp_ar)
            {
                for (i = 0; i < m; ++i)
                {
                    _uint_t row = cols[i];
                    double lr = lrr[i], li = lri[i];
                    yr[row] -= (lr * xr - li * xi);
                    yi[row] -= (lr * xi + li * xr);
                }
            }
            else
            {
                for (i = 0; i < m; ++i)
                {
                    _uint_t row = cols[i];
                    double lr = lrr[i], li = lri[i];
                    double sr = lr * xr - li * xi;
                    double si = lr * xi + li * xr;
                    _int_t idx = sp_map[row];
                    if (idx >= 0) { sp_ar[idx] += sr; sp_ai[idx] += si; }
                    else { yr[row] -= sr; yi[row] -= si; }
                }
            }
        }
        return;
    }

    if (piv_loc)
    {
        for (r = 0; r < bs; ++r)
        {
            _uint_t pr = piv_loc[r];
            if (pr != r)
            {
                double tr = yr[s0 + r]; yr[s0 + r] = yr[s0 + pr]; yr[s0 + pr] = tr;
                double ti = yi[s0 + r]; yi[s0 + r] = yi[s0 + pr]; yi[s0 + pr] = ti;
            }
        }
    }

    for (r = 1; r < bs; ++r)
    {
        const double *lrr = Lr + (size_t)r * sn->l_ld, *lri = Li + (size_t)r * sn->l_ld;
        double sr = 0.0, si = 0.0;
        c = 0;
#if defined(__AVX2__) && defined(__FMA__)
        if (r >= 4U)
        {
            __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
            for (; c + 3 < r; c += 4)
            {
                __m256d lrv = _mm256_loadu_pd(lrr + c), liv = _mm256_loadu_pd(lri + c);
                __m256d xrv = _mm256_loadu_pd(yr + s0 + c), xiv = _mm256_loadu_pd(yi + s0 + c);
                ar = _mm256_fmadd_pd (lrv, xrv, ar); ar = _mm256_fnmadd_pd(liv, xiv, ar);
                ai = _mm256_fmadd_pd (lrv, xiv, ai); ai = _mm256_fmadd_pd (liv, xrv, ai);
            }
            double tr[4], ti[4];
            _mm256_storeu_pd(tr, ar); _mm256_storeu_pd(ti, ai);
            sr = (tr[0] + tr[1]) + (tr[2] + tr[3]);
            si = (ti[0] + ti[1]) + (ti[2] + ti[3]);
        }
#endif
        for (; c < r; ++c)
        {
            double lr = lrr[c], li = lri[c], xr = yr[s0 + c], xi = yi[s0 + c];
            sr += lr * xr - li * xi;
            si += lr * xi + li * xr;
        }
        yr[s0 + r] -= sr;
        yi[s0 + r] -= si;
    }

    if (m > 0)
    {
        const _uint_t * __restrict cols = sn->cols;
        const _uint_t l_ld = sn->l_ld;
        const double * __restrict xrp = yr + s0;
        const double * __restrict xip = yi + s0;
        i = 0;
#ifdef NICS_CMF_CAN_AVX512
        if (use512 && bs >= 64U)
        {
            for (; i < m; ++i)
            {
                const double *lrr = Lr + (size_t)(bs + i) * l_ld;
                const double *lri = Li + (size_t)(bs + i) * l_ld;
                double sr = 0.0, si = 0.0;
                cmf_zdot_avx512(lrr, lri, xrp, xip, bs, &sr, &si);
                _uint_t row = cols[i];
                if (sp_ar && sp_map[row] >= 0)
                {
                    _int_t idx = sp_map[row];
                    sp_ar[idx] += sr; sp_ai[idx] += si;
                }
                else { yr[row] -= sr; yi[row] -= si; }
            }
            return;
        }
#endif
        if (bs >= 4U && m >= 4U)
        {
            for (; i + 3U < m; i += 4U)
            {
                const double *lr0 = Lr + (size_t)(bs + i) * l_ld, *li0 = Li + (size_t)(bs + i) * l_ld;
                const double *lr1 = lr0 + l_ld, *li1 = li0 + l_ld;
                const double *lr2 = lr1 + l_ld, *li2 = li1 + l_ld;
                const double *lr3 = lr2 + l_ld, *li3 = li2 + l_ld;
                double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
                double s2r = 0.0, s2i = 0.0, s3r = 0.0, s3i = 0.0;
                c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                {
                    __m256d a0r = _mm256_setzero_pd(), a0i = _mm256_setzero_pd();
                    __m256d a1r = _mm256_setzero_pd(), a1i = _mm256_setzero_pd();
                    __m256d a2r = _mm256_setzero_pd(), a2i = _mm256_setzero_pd();
                    __m256d a3r = _mm256_setzero_pd(), a3i = _mm256_setzero_pd();
                    for (; c + 3U < bs; c += 4U)
                    {
                        __m256d xrv = _mm256_loadu_pd(xrp + c), xiv = _mm256_loadu_pd(xip + c);
                        __m256d lrv, liv;
                        lrv = _mm256_loadu_pd(lr0 + c); liv = _mm256_loadu_pd(li0 + c);
                        a0r = _mm256_fmadd_pd(lrv, xrv, a0r); a0r = _mm256_fnmadd_pd(liv, xiv, a0r);
                        a0i = _mm256_fmadd_pd(lrv, xiv, a0i); a0i = _mm256_fmadd_pd (liv, xrv, a0i);
                        lrv = _mm256_loadu_pd(lr1 + c); liv = _mm256_loadu_pd(li1 + c);
                        a1r = _mm256_fmadd_pd(lrv, xrv, a1r); a1r = _mm256_fnmadd_pd(liv, xiv, a1r);
                        a1i = _mm256_fmadd_pd(lrv, xiv, a1i); a1i = _mm256_fmadd_pd (liv, xrv, a1i);
                        lrv = _mm256_loadu_pd(lr2 + c); liv = _mm256_loadu_pd(li2 + c);
                        a2r = _mm256_fmadd_pd(lrv, xrv, a2r); a2r = _mm256_fnmadd_pd(liv, xiv, a2r);
                        a2i = _mm256_fmadd_pd(lrv, xiv, a2i); a2i = _mm256_fmadd_pd (liv, xrv, a2i);
                        lrv = _mm256_loadu_pd(lr3 + c); liv = _mm256_loadu_pd(li3 + c);
                        a3r = _mm256_fmadd_pd(lrv, xrv, a3r); a3r = _mm256_fnmadd_pd(liv, xiv, a3r);
                        a3i = _mm256_fmadd_pd(lrv, xiv, a3i); a3i = _mm256_fmadd_pd (liv, xrv, a3i);
                    }
                    double t[4];
                    _mm256_storeu_pd(t, a0r); s0r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a0i); s0i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a1r); s1r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a1i); s1i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a2r); s2r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a2i); s2i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a3r); s3r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a3i); s3i = (t[0] + t[1]) + (t[2] + t[3]);
                }
#endif
                for (; c < bs; ++c)
                {
                    double xr = xrp[c], xi = xip[c];
                    s0r += lr0[c] * xr - li0[c] * xi; s0i += lr0[c] * xi + li0[c] * xr;
                    s1r += lr1[c] * xr - li1[c] * xi; s1i += lr1[c] * xi + li1[c] * xr;
                    s2r += lr2[c] * xr - li2[c] * xi; s2i += lr2[c] * xi + li2[c] * xr;
                    s3r += lr3[c] * xr - li3[c] * xi; s3i += lr3[c] * xi + li3[c] * xr;
                }
                if (!sp_ar)
                {
                    _uint_t r0 = cols[i], r1 = cols[i + 1U], r2 = cols[i + 2U], r3 = cols[i + 3U];
                    yr[r0] -= s0r; yi[r0] -= s0i;
                    yr[r1] -= s1r; yi[r1] -= s1i;
                    yr[r2] -= s2r; yi[r2] -= s2i;
                    yr[r3] -= s3r; yi[r3] -= s3i;
                }
                else
                {
                    _uint_t r0 = cols[i], r1 = cols[i + 1U], r2 = cols[i + 2U], r3 = cols[i + 3U];
                    _int_t m0 = sp_map[r0], m1 = sp_map[r1], m2 = sp_map[r2], m3 = sp_map[r3];
                    if (m0 >= 0) { sp_ar[m0] += s0r; sp_ai[m0] += s0i; } else { yr[r0] -= s0r; yi[r0] -= s0i; }
                    if (m1 >= 0) { sp_ar[m1] += s1r; sp_ai[m1] += s1i; } else { yr[r1] -= s1r; yi[r1] -= s1i; }
                    if (m2 >= 0) { sp_ar[m2] += s2r; sp_ai[m2] += s2i; } else { yr[r2] -= s2r; yi[r2] -= s2i; }
                    if (m3 >= 0) { sp_ar[m3] += s3r; sp_ai[m3] += s3i; } else { yr[r3] -= s3r; yi[r3] -= s3i; }
                }
            }
        }
        for (; i < m; ++i)
        {
            const double *lrr = Lr + (size_t)(bs + i) * l_ld;
            const double *lri = Li + (size_t)(bs + i) * l_ld;
            double sr = 0.0, si = 0.0;
            c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            if (bs >= 4U)
            {
                __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                for (; c + 3 < bs; c += 4)
                {
                    __m256d lrv = _mm256_loadu_pd(lrr + c), liv = _mm256_loadu_pd(lri + c);
                    __m256d xrv = _mm256_loadu_pd(xrp + c), xiv = _mm256_loadu_pd(xip + c);
                    ar = _mm256_fmadd_pd (lrv, xrv, ar); ar = _mm256_fnmadd_pd(liv, xiv, ar);
                    ai = _mm256_fmadd_pd (lrv, xiv, ai); ai = _mm256_fmadd_pd (liv, xrv, ai);
                }
                double tr[4], ti[4];
                _mm256_storeu_pd(tr, ar); _mm256_storeu_pd(ti, ai);
                sr = (tr[0] + tr[1]) + (tr[2] + tr[3]);
                si = (ti[0] + ti[1]) + (ti[2] + ti[3]);
            }
#endif
            for (; c < bs; ++c)
            {
                double lr = lrr[c], li = lri[c], xr = xrp[c], xi = xip[c];
                sr += lr * xr - li * xi;
                si += lr * xi + li * xr;
            }
            _uint_t row = cols[i];
            if (sp_ar && sp_map[row] >= 0)
            {
                _int_t idx = sp_map[row];
                sp_ar[idx] += sr;
                sp_ai[idx] += si;
            }
            else
            {
                yr[row] -= sr;
                yi[row] -= si;
            }
        }
    }
}

static void cmf_solve_front_bwd(
    const NicsCMFSN *sn, const double * __restrict diag_inv,
    double * __restrict yr, double * __restrict yi,
    double * __restrict tmpr, double * __restrict tmpi)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, i, c;
    size_t u_plane = (size_t)bs * (size_t)sn->u_ld;
    const double *Ur = sn->u_data, *Ui = sn->u_data + u_plane;
    _uint_t ru;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#endif

    if (bs == 1U)
    {
        double sr = 0.0, si = 0.0;
        if (m > 0)
        {
            const _uint_t * __restrict cols = sn->cols;
            const double * __restrict u12r = Ur + 1U;
            const double * __restrict u12i = Ui + 1U;
            for (i = 0; i < m; ++i)
            {
                _uint_t col = cols[i];
                double ur = u12r[i], ui = u12i[i], xr = yr[col], xi = yi[col];
                sr += ur * xr - ui * xi;
                si += ur * xi + ui * xr;
            }
        }
        double vr = yr[s0] - sr, vi = yi[s0] - si;
        double dr = diag_inv[2 * s0], di = diag_inv[2 * s0 + 1];
        yr[s0] = vr * dr - vi * di;
        yi[s0] = vr * di + vi * dr;
        return;
    }

    if (m > 0)
    {
        const _uint_t * __restrict cols = sn->cols;
        for (i = 0; i < m; ++i) { tmpr[i] = yr[cols[i]]; tmpi[i] = yi[cols[i]]; }
    }

    if (m >= 4U && bs >= 4U
#ifdef NICS_CMF_CAN_AVX512
        && !(use512 && m >= 64U)
#endif
       )
    {
        const _uint_t u_ld = sn->u_ld;
        ru = bs;
        while (ru >= 4U)
        {
            _uint_t ru0 = ru - 1U, ru1 = ru - 2U, ru2 = ru - 3U, ru3 = ru - 4U;
            const double *ur0 = Ur + (size_t)ru0 * u_ld, *ui0 = Ui + (size_t)ru0 * u_ld;
            const double *ur1 = Ur + (size_t)ru1 * u_ld, *ui1 = Ui + (size_t)ru1 * u_ld;
            const double *ur2 = Ur + (size_t)ru2 * u_ld, *ui2 = Ui + (size_t)ru2 * u_ld;
            const double *ur3 = Ur + (size_t)ru3 * u_ld, *ui3 = Ui + (size_t)ru3 * u_ld;
            const double *u0r = ur0 + bs, *u0i = ui0 + bs;
            const double *u1r = ur1 + bs, *u1i = ui1 + bs;
            const double *u2r = ur2 + bs, *u2i = ui2 + bs;
            const double *u3r = ur3 + bs, *u3i = ui3 + bs;
            double s0r = 0.0, s0i = 0.0, s1r = 0.0, s1i = 0.0;
            double s2r = 0.0, s2i = 0.0, s3r = 0.0, s3i = 0.0;
            i = 0;
#if defined(__AVX2__) && defined(__FMA__)
            {
                __m256d a0r = _mm256_setzero_pd(), a0i = _mm256_setzero_pd();
                __m256d a1r = _mm256_setzero_pd(), a1i = _mm256_setzero_pd();
                __m256d a2r = _mm256_setzero_pd(), a2i = _mm256_setzero_pd();
                __m256d a3r = _mm256_setzero_pd(), a3i = _mm256_setzero_pd();
                for (; i + 3U < m; i += 4U)
                {
                    __m256d xrv = _mm256_loadu_pd(tmpr + i), xiv = _mm256_loadu_pd(tmpi + i);
                    __m256d urv, uiv;
                    urv = _mm256_loadu_pd(u0r + i); uiv = _mm256_loadu_pd(u0i + i);
                    a0r = _mm256_fmadd_pd(urv, xrv, a0r); a0r = _mm256_fnmadd_pd(uiv, xiv, a0r);
                    a0i = _mm256_fmadd_pd(urv, xiv, a0i); a0i = _mm256_fmadd_pd (uiv, xrv, a0i);
                    urv = _mm256_loadu_pd(u1r + i); uiv = _mm256_loadu_pd(u1i + i);
                    a1r = _mm256_fmadd_pd(urv, xrv, a1r); a1r = _mm256_fnmadd_pd(uiv, xiv, a1r);
                    a1i = _mm256_fmadd_pd(urv, xiv, a1i); a1i = _mm256_fmadd_pd (uiv, xrv, a1i);
                    urv = _mm256_loadu_pd(u2r + i); uiv = _mm256_loadu_pd(u2i + i);
                    a2r = _mm256_fmadd_pd(urv, xrv, a2r); a2r = _mm256_fnmadd_pd(uiv, xiv, a2r);
                    a2i = _mm256_fmadd_pd(urv, xiv, a2i); a2i = _mm256_fmadd_pd (uiv, xrv, a2i);
                    urv = _mm256_loadu_pd(u3r + i); uiv = _mm256_loadu_pd(u3i + i);
                    a3r = _mm256_fmadd_pd(urv, xrv, a3r); a3r = _mm256_fnmadd_pd(uiv, xiv, a3r);
                    a3i = _mm256_fmadd_pd(urv, xiv, a3i); a3i = _mm256_fmadd_pd (uiv, xrv, a3i);
                }
                double t[4];
                _mm256_storeu_pd(t, a0r); s0r = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a0i); s0i = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a1r); s1r = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a1i); s1i = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a2r); s2r = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a2i); s2i = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a3r); s3r = (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, a3i); s3i = (t[0] + t[1]) + (t[2] + t[3]);
            }
#endif
            for (; i < m; ++i)
            {
                double xr = tmpr[i], xi = tmpi[i];
                s0r += u0r[i] * xr - u0i[i] * xi; s0i += u0r[i] * xi + u0i[i] * xr;
                s1r += u1r[i] * xr - u1i[i] * xi; s1i += u1r[i] * xi + u1i[i] * xr;
                s2r += u2r[i] * xr - u2i[i] * xi; s2i += u2r[i] * xi + u2i[i] * xr;
                s3r += u3r[i] * xr - u3i[i] * xi; s3i += u3r[i] * xi + u3i[i] * xr;
            }
            {
                for (c = ru0 + 1U; c < bs; ++c) { double ur = ur0[c], ui = ui0[c], xr = yr[s0 + c], xi = yi[s0 + c]; s0r += ur * xr - ui * xi; s0i += ur * xi + ui * xr; }
                double vr = yr[s0 + ru0] - s0r, vi = yi[s0 + ru0] - s0i;
                double dr = diag_inv[2 * (s0 + ru0)], di = diag_inv[2 * (s0 + ru0) + 1];
                yr[s0 + ru0] = vr * dr - vi * di; yi[s0 + ru0] = vr * di + vi * dr;
            }
            {
                for (c = ru1 + 1U; c < bs; ++c) { double ur = ur1[c], ui = ui1[c], xr = yr[s0 + c], xi = yi[s0 + c]; s1r += ur * xr - ui * xi; s1i += ur * xi + ui * xr; }
                double vr = yr[s0 + ru1] - s1r, vi = yi[s0 + ru1] - s1i;
                double dr = diag_inv[2 * (s0 + ru1)], di = diag_inv[2 * (s0 + ru1) + 1];
                yr[s0 + ru1] = vr * dr - vi * di; yi[s0 + ru1] = vr * di + vi * dr;
            }
            {
                for (c = ru2 + 1U; c < bs; ++c) { double ur = ur2[c], ui = ui2[c], xr = yr[s0 + c], xi = yi[s0 + c]; s2r += ur * xr - ui * xi; s2i += ur * xi + ui * xr; }
                double vr = yr[s0 + ru2] - s2r, vi = yi[s0 + ru2] - s2i;
                double dr = diag_inv[2 * (s0 + ru2)], di = diag_inv[2 * (s0 + ru2) + 1];
                yr[s0 + ru2] = vr * dr - vi * di; yi[s0 + ru2] = vr * di + vi * dr;
            }
            {
                for (c = ru3 + 1U; c < bs; ++c) { double ur = ur3[c], ui = ui3[c], xr = yr[s0 + c], xi = yi[s0 + c]; s3r += ur * xr - ui * xi; s3i += ur * xi + ui * xr; }
                double vr = yr[s0 + ru3] - s3r, vi = yi[s0 + ru3] - s3i;
                double dr = diag_inv[2 * (s0 + ru3)], di = diag_inv[2 * (s0 + ru3) + 1];
                yr[s0 + ru3] = vr * dr - vi * di; yi[s0 + ru3] = vr * di + vi * dr;
            }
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
        const double *urr = Ur + (size_t)ru * sn->u_ld, *uri = Ui + (size_t)ru * sn->u_ld;
        double sr = 0.0, si = 0.0;
        if (m > 0)
        {
            const double *u12r = urr + bs, *u12i = uri + bs;
            i = 0;
#ifdef NICS_CMF_CAN_AVX512
            if (use512 && m >= 64U)
            {
                cmf_zdot_avx512(u12r, u12i, tmpr, tmpi, m, &sr, &si);
                i = m;
            }
            else
#endif
            {
#if defined(__AVX2__) && defined(__FMA__)
                if (m >= 4U)
                {
                    __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                    for (; i + 3 < m; i += 4)
                    {
                        __m256d urv = _mm256_loadu_pd(u12r + i), uiv = _mm256_loadu_pd(u12i + i);
                        __m256d xrv = _mm256_loadu_pd(tmpr + i), xiv = _mm256_loadu_pd(tmpi + i);
                        ar = _mm256_fmadd_pd (urv, xrv, ar); ar = _mm256_fnmadd_pd(uiv, xiv, ar);
                        ai = _mm256_fmadd_pd (urv, xiv, ai); ai = _mm256_fmadd_pd (uiv, xrv, ai);
                    }
                    double tr[4], ti[4];
                    _mm256_storeu_pd(tr, ar); _mm256_storeu_pd(ti, ai);
                    sr = (tr[0] + tr[1]) + (tr[2] + tr[3]);
                    si = (ti[0] + ti[1]) + (ti[2] + ti[3]);
                }
#endif
                for (; i < m; ++i)
                {
                    double ur = u12r[i], ui = u12i[i], xr = tmpr[i], xi = tmpi[i];
                    sr += ur * xr - ui * xi;
                    si += ur * xi + ui * xr;
                }
            }
        }
        for (c = ru + 1; c < bs; ++c)
        {
            double ur = urr[c], ui = uri[c], xr = yr[s0 + c], xi = yi[s0 + c];
            sr += ur * xr - ui * xi;
            si += ur * xi + ui * xr;
        }
        double vr = yr[s0 + ru] - sr, vi = yi[s0 + ru] - si;
        double dr = diag_inv[2 * (s0 + ru)], di = diag_inv[2 * (s0 + ru) + 1];
        yr[s0 + ru] = vr * dr - vi * di;
        yi[s0 + ru] = vr * di + vi * dr;
    }
}

void nics_mf_solve_complex_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    double *yr = p->solve_yr, *yi = p->solve_yi;
    int nth = ctx->active_threads;
    _uint_t nsp = p->n_spine_rows;
    double *sp_ar = p->sp_updr[tid], *sp_ai = p->sp_updi[tid];
    double tmpr_loc[512], tmpi_loc[512];
    double *tmpr = (p->max_m <= 512U) ? tmpr_loc : (double *)malloc((size_t)p->max_m * sizeof(double));
    double *tmpi = (p->max_m <= 512U) ? tmpi_loc : (double *)malloc((size_t)p->max_m * sizeof(double));

    if (nsp > 0)
    {
        if (!sp_ar) { sp_ar = (double *)calloc((size_t)nsp, sizeof(double)); p->sp_updr[tid] = sp_ar; }
        else memset(sp_ar, 0, (size_t)nsp * sizeof(double));
        if (!sp_ai) { sp_ai = (double *)calloc((size_t)nsp, sizeof(double)); p->sp_updi[tid] = sp_ai; }
        else memset(sp_ai, 0, (size_t)nsp * sizeof(double));
    }

    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1];
        for (_uint_t q = ss; q < se; ++q)
        {
            const NicsCMFSN *sn = &p->sns[p->sub_sns[q]];
            cmf_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, p->spine_map, sp_ar, sp_ai);
        }
    }

    cmf_barrier(p, nth);

    if (tid == 0)
    {
        for (int t = 0; t < nth; ++t)
        {
            const double *sar = p->sp_updr[t], *sai = p->sp_updi[t];
            if (!sar || !sai) continue;
            for (_uint_t j = 0; j < nsp; ++j)
            {
                _uint_t row = p->spine_rows[j];
                yr[row] -= sar[j];
                yi[row] -= sai[j];
            }
        }
        for (_uint_t s = 0; s < p->n_spine; ++s)
        {
            const NicsCMFSN *sn = &p->sns[p->spine_list[s]];
            cmf_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, NULL, NULL, NULL);
        }
        for (_uint_t s = p->n_spine; s > 0; --s)
            cmf_solve_front_bwd(&p->sns[p->spine_list[s - 1]], ctx->diag_inv, yr, yi, tmpr, tmpi);
        __atomic_store_n(&p->par_sub_next, 0, __ATOMIC_RELEASE);
    }

    cmf_barrier(p, nth);

    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1];
        for (_uint_t q = se; q > ss; --q)
            cmf_solve_front_bwd(&p->sns[p->sub_sns[q - 1]], ctx->diag_inv, yr, yi, tmpr, tmpi);
    }

    if (tmpr != tmpr_loc) free(tmpr);
    if (tmpi != tmpi_loc) free(tmpi);
}

static int cmf_dp_solve(NicsLUContext *ctx, NicsCMFPlan *p, const _double_t *b, _double_t *x)
{
    _uint_t n = ctx->n, k, s;
    double *yr = p->solve_yr, *yi = p->solve_yi;
    double *xr, *xi;
    double loc_r[512], loc_i[512];
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#endif

    if (!p->dp_xr || !p->dp_xi)
    {
        if (!p->dp_xr) p->dp_xr = (double *)malloc((size_t)n * sizeof(double));
        if (!p->dp_xi) p->dp_xi = (double *)malloc((size_t)n * sizeof(double));
        if (!p->dp_xr || !p->dp_xi) return NICS_ERR_OOM;
    }
    xr = p->dp_xr;
    xi = p->dp_xi;

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_r = ctx->row_perm[k];
        double rs = ctx->row_scale ? ctx->row_scale[orig_r] : 1.0;
        yr[k] = rs * b[2 * orig_r];
        yi[k] = rs * b[2 * orig_r + 1];
    }

    /* Forward solve: ascending front order s = 0 .. nsn-1 */
    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->dp_bs_elim, F = sn->dp_F, l_ld = sn->dp_l_ld;
        if (bs == 0) continue;
        const double *Lr = sn->dp_l_data;
        const double *Li = sn->dp_l_data + (size_t)F * l_ld;
        const _uint_t *rg = sn->dp_row_gid;

        if (bs == 1U)
        {
            double xr0 = yr[rg[0]], xi0 = yi[rg[0]];
            for (_uint_t r = 1; r < F; ++r)
            {
                double lr = Lr[(size_t)r * l_ld];
                double li = Li[(size_t)r * l_ld];
                _uint_t row = rg[r];
                yr[row] -= lr * xr0 - li * xi0;
                yi[row] -= lr * xi0 + li * xr0;
            }
            continue;
        }

        double *lr_v = (bs <= 512U) ? loc_r : (double *)malloc((size_t)bs * sizeof(double));
        double *li_v = (bs <= 512U) ? loc_i : (double *)malloc((size_t)bs * sizeof(double));
        if (!lr_v || !li_v) { if (lr_v != loc_r) free(lr_v); if (li_v != loc_i) free(li_v); return NICS_ERR_OOM; }

        for (_uint_t i = 0; i < bs; ++i) { lr_v[i] = yr[rg[i]]; li_v[i] = yi[rg[i]]; }
        for (_uint_t r = 1; r < bs; ++r)
        {
            const double *lrr = Lr + (size_t)r * l_ld, *lri = Li + (size_t)r * l_ld;
            double sr = 0.0, si = 0.0;
            _uint_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
            if (r >= 4U)
            {
                __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                for (; c + 3U < r; c += 4U)
                {
                    __m256d lrv = _mm256_loadu_pd(lrr + c), liv = _mm256_loadu_pd(lri + c);
                    __m256d xrv = _mm256_loadu_pd(lr_v + c), xiv = _mm256_loadu_pd(li_v + c);
                    ar = _mm256_fmadd_pd(lrv, xrv, ar);  ar = _mm256_fnmadd_pd(liv, xiv, ar);
                    ai = _mm256_fmadd_pd(lrv, xiv, ai);  ai = _mm256_fmadd_pd(liv, xrv, ai);
                }
                double tr[4], ti[4];
                _mm256_storeu_pd(tr, ar); _mm256_storeu_pd(ti, ai);
                sr = (tr[0] + tr[1]) + (tr[2] + tr[3]);
                si = (ti[0] + ti[1]) + (ti[2] + ti[3]);
            }
#endif
            for (; c < r; ++c)
            {
                sr += lrr[c] * lr_v[c] - lri[c] * li_v[c];
                si += lrr[c] * li_v[c] + lri[c] * lr_v[c];
            }
            lr_v[r] -= sr; li_v[r] -= si;
        }
        for (_uint_t i = 0; i < bs; ++i) { yr[rg[i]] = lr_v[i]; yi[rg[i]] = li_v[i]; }

        _uint_t r = bs;
#ifdef NICS_CMF_CAN_AVX512
        if (use512 && bs >= 64U)
        {
            for (; r < F; ++r)
            {
                const double *lrr = Lr + (size_t)r * l_ld, *lri = Li + (size_t)r * l_ld;
                double sr = 0.0, si = 0.0;
                cmf_zdot_avx512(lrr, lri, lr_v, li_v, bs, &sr, &si);
                yr[rg[r]] -= sr;
                yi[rg[r]] -= si;
            }
        }
        else
#endif
        {
#if defined(__AVX2__) && defined(__FMA__)
            if (bs >= 4U)
            {
                for (; r + 3U < F; r += 4U)
                {
                    const double *lr0 = Lr + (size_t)r * l_ld, *li0 = Li + (size_t)r * l_ld;
                    const double *lr1 = lr0 + l_ld, *li1 = li0 + l_ld;
                    const double *lr2 = lr1 + l_ld, *li2 = li1 + l_ld;
                    const double *lr3 = lr2 + l_ld, *li3 = li2 + l_ld;
                    __m256d a0r = _mm256_setzero_pd(), a0i = _mm256_setzero_pd();
                    __m256d a1r = _mm256_setzero_pd(), a1i = _mm256_setzero_pd();
                    __m256d a2r = _mm256_setzero_pd(), a2i = _mm256_setzero_pd();
                    __m256d a3r = _mm256_setzero_pd(), a3i = _mm256_setzero_pd();
                    _uint_t c = 0;
                    for (; c + 3U < bs; c += 4U)
                    {
                        __m256d xrv = _mm256_loadu_pd(lr_v + c), xiv = _mm256_loadu_pd(li_v + c);
                        __m256d lrv, liv;
                        lrv = _mm256_loadu_pd(lr0 + c); liv = _mm256_loadu_pd(li0 + c);
                        a0r = _mm256_fmadd_pd(lrv, xrv, a0r); a0r = _mm256_fnmadd_pd(liv, xiv, a0r);
                        a0i = _mm256_fmadd_pd(lrv, xiv, a0i); a0i = _mm256_fmadd_pd(liv, xrv, a0i);
                        lrv = _mm256_loadu_pd(lr1 + c); liv = _mm256_loadu_pd(li1 + c);
                        a1r = _mm256_fmadd_pd(lrv, xrv, a1r); a1r = _mm256_fnmadd_pd(liv, xiv, a1r);
                        a1i = _mm256_fmadd_pd(lrv, xiv, a1i); a1i = _mm256_fmadd_pd(liv, xrv, a1i);
                        lrv = _mm256_loadu_pd(lr2 + c); liv = _mm256_loadu_pd(li2 + c);
                        a2r = _mm256_fmadd_pd(lrv, xrv, a2r); a2r = _mm256_fnmadd_pd(liv, xiv, a2r);
                        a2i = _mm256_fmadd_pd(lrv, xiv, a2i); a2i = _mm256_fmadd_pd(liv, xrv, a2i);
                        lrv = _mm256_loadu_pd(lr3 + c); liv = _mm256_loadu_pd(li3 + c);
                        a3r = _mm256_fmadd_pd(lrv, xrv, a3r); a3r = _mm256_fnmadd_pd(liv, xiv, a3r);
                        a3i = _mm256_fmadd_pd(lrv, xiv, a3i); a3i = _mm256_fmadd_pd(liv, xrv, a3i);
                    }
                    double t[4];
                    double s0r, s0i, s1r, s1i, s2r, s2i, s3r, s3i;
                    _mm256_storeu_pd(t, a0r); s0r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a0i); s0i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a1r); s1r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a1i); s1i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a2r); s2r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a2i); s2i = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a3r); s3r = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, a3i); s3i = (t[0] + t[1]) + (t[2] + t[3]);
                    for (; c < bs; ++c)
                    {
                        double xv = lr_v[c], yv = li_v[c];
                        s0r += lr0[c] * xv - li0[c] * yv; s0i += lr0[c] * yv + li0[c] * xv;
                        s1r += lr1[c] * xv - li1[c] * yv; s1i += lr1[c] * yv + li1[c] * xv;
                        s2r += lr2[c] * xv - li2[c] * yv; s2i += lr2[c] * yv + li2[c] * xv;
                        s3r += lr3[c] * xv - li3[c] * yv; s3i += lr3[c] * yv + li3[c] * xv;
                    }
                    _uint_t w0 = rg[r], w1 = rg[r + 1], w2 = rg[r + 2], w3 = rg[r + 3];
                    yr[w0] -= s0r; yi[w0] -= s0i;
                    yr[w1] -= s1r; yi[w1] -= s1i;
                    yr[w2] -= s2r; yi[w2] -= s2i;
                    yr[w3] -= s3r; yi[w3] -= s3i;
                }
            }
#endif
            for (; r < F; ++r)
            {
                const double *lrr = Lr + (size_t)r * l_ld, *lri = Li + (size_t)r * l_ld;
                double sr = 0.0, si = 0.0;
                _uint_t c = 0;
#if defined(__AVX2__) && defined(__FMA__)
                if (bs >= 4U)
                {
                    __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                    for (; c + 3U < bs; c += 4U)
                    {
                        __m256d lrv = _mm256_loadu_pd(lrr + c), liv = _mm256_loadu_pd(lri + c);
                        __m256d xrv = _mm256_loadu_pd(lr_v + c), xiv = _mm256_loadu_pd(li_v + c);
                        ar = _mm256_fmadd_pd(lrv, xrv, ar); ar = _mm256_fnmadd_pd(liv, xiv, ar);
                        ai = _mm256_fmadd_pd(lrv, xiv, ai); ai = _mm256_fmadd_pd(liv, xrv, ai);
                    }
                    double t[4];
                    _mm256_storeu_pd(t, ar); sr = (t[0] + t[1]) + (t[2] + t[3]);
                    _mm256_storeu_pd(t, ai); si = (t[0] + t[1]) + (t[2] + t[3]);
                }
#endif
                for (; c < bs; ++c)
                {
                    sr += lrr[c] * lr_v[c] - lri[c] * li_v[c];
                    si += lrr[c] * li_v[c] + lri[c] * lr_v[c];
                }
                yr[rg[r]] -= sr;
                yi[rg[r]] -= si;
            }
        }
        if (lr_v != loc_r) free(lr_v);
        if (li_v != loc_i) free(li_v);
    }

    /* Backward solve: descending front order s = nsn-1 .. 0 */
    for (s = p->nsn; s > 0; --s)
    {
        const NicsCMFSN *sn = &p->sns[s - 1];
        _uint_t bs = sn->dp_bs_elim, F = sn->dp_F, cb = F - bs, u_ld = sn->dp_u_ld;
        if (bs == 0) continue;
        const double *Ur = sn->dp_u_data;
        const double *Ui = sn->dp_u_data + (size_t)bs * u_ld;
        const _uint_t *rg = sn->dp_row_gid;
        const _uint_t *cg = sn->dp_col_gid;
        const double *dinv = sn->dp_diag_inv;

        if (bs == 1U)
        {
            double sr = yr[rg[0]], si = yi[rg[0]];
            for (_uint_t j = 0; j < cb; ++j)
            {
                _uint_t col = cg[1U + j];
                double ur = Ur[1U + j], ui = Ui[1U + j];
                double xrv = xr[col], xiv = xi[col];
                sr -= ur * xrv - ui * xiv;
                si -= ur * xiv + ui * xrv;
            }
            double ir = dinv[0], ii = dinv[1];
            xr[cg[0]] = sr * ir - si * ii;
            xi[cg[0]] = sr * ii + si * ir;
            continue;
        }

        if (cb > p->dp_t_cap)
        {
            double *ntr = (double *)malloc((size_t)cb * sizeof(double));
            double *nti = (double *)malloc((size_t)cb * sizeof(double));
            if (!ntr || !nti) { free(ntr); free(nti); return NICS_ERR_OOM; }
            free(p->dp_tr); free(p->dp_ti);
            p->dp_tr = ntr; p->dp_ti = nti; p->dp_t_cap = cb;
        }
        double *tr_buf = p->dp_tr;
        double *ti_buf = p->dp_ti;
        for (_uint_t j = 0; j < cb; ++j)
        {
            tr_buf[j] = xr[cg[bs + j]];
            ti_buf[j] = xi[cg[bs + j]];
        }
        double *xlr = (bs <= 512U) ? loc_r : (double *)malloc((size_t)bs * sizeof(double));
        double *xli = (bs <= 512U) ? loc_i : (double *)malloc((size_t)bs * sizeof(double));
        if (!xlr || !xli) { if (xlr != loc_r) free(xlr); if (xli != loc_i) free(xli); return NICS_ERR_OOM; }

        for (_uint_t r = 0; r < bs; ++r) { xlr[r] = yr[rg[r]]; xli[r] = yi[rg[r]]; }

        /* Subtract U12 * x_cb into xlr/xli before U11 back-substitution */
        if (cb > 0)
        {
            _uint_t r = 0;
#ifdef NICS_CMF_CAN_AVX512
            if (use512 && cb >= 64U)
            {
                for (; r < bs; ++r)
                {
                    const double *urr = Ur + (size_t)r * u_ld + bs, *uri = Ui + (size_t)r * u_ld + bs;
                    double dr = 0.0, di = 0.0;
                    cmf_zdot_avx512(urr, uri, tr_buf, ti_buf, cb, &dr, &di);
                    xlr[r] -= dr; xli[r] -= di;
                }
            }
            else
#endif
            {
#if defined(__AVX2__) && defined(__FMA__)
                if (cb >= 4U)
                {
                    for (; r + 3U < bs; r += 4U)
                    {
                        const double *ur0 = Ur + (size_t)r * u_ld + bs, *ui0 = Ui + (size_t)r * u_ld + bs;
                        const double *ur1 = ur0 + u_ld, *ui1 = ui0 + u_ld;
                        const double *ur2 = ur1 + u_ld, *ui2 = ui1 + u_ld;
                        const double *ur3 = ur2 + u_ld, *ui3 = ui2 + u_ld;
                        __m256d a0r = _mm256_setzero_pd(), a0i = _mm256_setzero_pd();
                        __m256d a1r = _mm256_setzero_pd(), a1i = _mm256_setzero_pd();
                        __m256d a2r = _mm256_setzero_pd(), a2i = _mm256_setzero_pd();
                        __m256d a3r = _mm256_setzero_pd(), a3i = _mm256_setzero_pd();
                        _uint_t j = 0;
                        for (; j + 3U < cb; j += 4U)
                        {
                            __m256d xrv = _mm256_loadu_pd(tr_buf + j), xiv = _mm256_loadu_pd(ti_buf + j);
                            __m256d urv, uiv;
                            urv = _mm256_loadu_pd(ur0 + j); uiv = _mm256_loadu_pd(ui0 + j);
                            a0r = _mm256_fmadd_pd(urv, xrv, a0r); a0r = _mm256_fnmadd_pd(uiv, xiv, a0r);
                            a0i = _mm256_fmadd_pd(urv, xiv, a0i); a0i = _mm256_fmadd_pd(uiv, xrv, a0i);
                            urv = _mm256_loadu_pd(ur1 + j); uiv = _mm256_loadu_pd(ui1 + j);
                            a1r = _mm256_fmadd_pd(urv, xrv, a1r); a1r = _mm256_fnmadd_pd(uiv, xiv, a1r);
                            a1i = _mm256_fmadd_pd(urv, xiv, a1i); a1i = _mm256_fmadd_pd(uiv, xrv, a1i);
                            urv = _mm256_loadu_pd(ur2 + j); uiv = _mm256_loadu_pd(ui2 + j);
                            a2r = _mm256_fmadd_pd(urv, xrv, a2r); a2r = _mm256_fnmadd_pd(uiv, xiv, a2r);
                            a2i = _mm256_fmadd_pd(urv, xiv, a2i); a2i = _mm256_fmadd_pd(uiv, xrv, a2i);
                            urv = _mm256_loadu_pd(ur3 + j); uiv = _mm256_loadu_pd(ui3 + j);
                            a3r = _mm256_fmadd_pd(urv, xrv, a3r); a3r = _mm256_fnmadd_pd(uiv, xiv, a3r);
                            a3i = _mm256_fmadd_pd(urv, xiv, a3i); a3i = _mm256_fmadd_pd(uiv, xrv, a3i);
                        }
                        double t[4];
                        double d0r, d0i, d1r, d1i, d2r, d2i, d3r, d3i;
                        _mm256_storeu_pd(t, a0r); d0r = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a0i); d0i = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a1r); d1r = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a1i); d1i = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a2r); d2r = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a2i); d2i = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a3r); d3r = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, a3i); d3i = (t[0] + t[1]) + (t[2] + t[3]);
                        for (; j < cb; ++j)
                        {
                            double xv = tr_buf[j], yv = ti_buf[j];
                            d0r += ur0[j] * xv - ui0[j] * yv; d0i += ur0[j] * yv + ui0[j] * xv;
                            d1r += ur1[j] * xv - ui1[j] * yv; d1i += ur1[j] * yv + ui1[j] * xv;
                            d2r += ur2[j] * xv - ui2[j] * yv; d2i += ur2[j] * yv + ui2[j] * xv;
                            d3r += ur3[j] * xv - ui3[j] * yv; d3i += ur3[j] * yv + ui3[j] * xv;
                        }
                        xlr[r] -= d0r; xli[r] -= d0i;
                        xlr[r + 1] -= d1r; xli[r + 1] -= d1i;
                        xlr[r + 2] -= d2r; xli[r + 2] -= d2i;
                        xlr[r + 3] -= d3r; xli[r + 3] -= d3i;
                    }
                }
#endif
                for (; r < bs; ++r)
                {
                    const double *urr = Ur + (size_t)r * u_ld + bs, *uri = Ui + (size_t)r * u_ld + bs;
                    double dr = 0.0, di = 0.0;
                    _uint_t j = 0;
#if defined(__AVX2__) && defined(__FMA__)
                    if (cb >= 4U)
                    {
                        __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                        for (; j + 3U < cb; j += 4U)
                        {
                            __m256d urv = _mm256_loadu_pd(urr + j), uiv = _mm256_loadu_pd(uri + j);
                            __m256d xrv = _mm256_loadu_pd(tr_buf + j), xiv = _mm256_loadu_pd(ti_buf + j);
                            ar = _mm256_fmadd_pd(urv, xrv, ar); ar = _mm256_fnmadd_pd(uiv, xiv, ar);
                            ai = _mm256_fmadd_pd(urv, xiv, ai); ai = _mm256_fmadd_pd(uiv, xrv, ai);
                        }
                        double t[4];
                        _mm256_storeu_pd(t, ar); dr = (t[0] + t[1]) + (t[2] + t[3]);
                        _mm256_storeu_pd(t, ai); di = (t[0] + t[1]) + (t[2] + t[3]);
                    }
#endif
                    for (; j < cb; ++j)
                    {
                        dr += urr[j] * tr_buf[j] - uri[j] * ti_buf[j];
                        di += urr[j] * ti_buf[j] + uri[j] * tr_buf[j];
                    }
                    xlr[r] -= dr; xli[r] -= di;
                }
            }
        }

        /* U11 back-substitution */
        for (_uint_t r = bs; r > 0; )
        {
            --r;
            const double *urr = Ur + (size_t)r * u_ld, *uri = Ui + (size_t)r * u_ld;
            double sr = xlr[r], si = xli[r];
            _uint_t c = r + 1U;
#if defined(__AVX2__) && defined(__FMA__)
            if (bs - c >= 4U)
            {
                __m256d ar = _mm256_setzero_pd(), ai = _mm256_setzero_pd();
                for (; c + 3U < bs; c += 4U)
                {
                    __m256d urv = _mm256_loadu_pd(urr + c), uiv = _mm256_loadu_pd(uri + c);
                    __m256d xrv = _mm256_loadu_pd(xlr + c), xiv = _mm256_loadu_pd(xli + c);
                    ar = _mm256_fmadd_pd(urv, xrv, ar); ar = _mm256_fnmadd_pd(uiv, xiv, ar);
                    ai = _mm256_fmadd_pd(urv, xiv, ai); ai = _mm256_fmadd_pd(uiv, xrv, ai);
                }
                double t[4];
                _mm256_storeu_pd(t, ar); sr -= (t[0] + t[1]) + (t[2] + t[3]);
                _mm256_storeu_pd(t, ai); si -= (t[0] + t[1]) + (t[2] + t[3]);
            }
#endif
            for (; c < bs; ++c)
            {
                sr -= urr[c] * xlr[c] - uri[c] * xli[c];
                si -= urr[c] * xli[c] + uri[c] * xlr[c];
            }
            double ir = dinv[2 * r], ii = dinv[2 * r + 1];
            xlr[r] = sr * ir - si * ii;
            xli[r] = sr * ii + si * ir;
        }
        for (_uint_t i = 0; i < bs; ++i) { xr[cg[i]] = xlr[i]; xi[cg[i]] = xli[i]; }
        if (xlr != loc_r) free(xlr);
        if (xli != loc_i) free(xli);
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_c = ctx->col_perm[k];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        x[2 * orig_c]     = cs * xr[k];
        x[2 * orig_c + 1] = cs * xi[k];
    }

    return NICS_OK;
}

int nics_mf_solve_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    _uint_t n = ctx->n, k, s;
    double *yr, *yi;
    (void)trans;

    if (!p || !ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    if (p->dp_mode) return cmf_dp_solve(ctx, p, b, x);
    yr = p->solve_yr; yi = p->solve_yi;

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_r = ctx->row_perm[k];
        double rs = ctx->row_scale ? ctx->row_scale[orig_r] : 1.0;
        yr[k] = rs * b[2 * orig_r];
        yi[k] = rs * b[2 * orig_r + 1];
    }

    if (ctx->btf_active && ctx->btf_has_f && p->n_blks > 0)
    {
        _uint_t blk;
        for (blk = 0; blk < p->n_blks; ++blk)
        {
            _uint_t ks = ctx->btf_ptr[blk], ke = ctx->btf_ptr[blk + 1];
            _uint_t fs = p->blk_f_start[blk], fe = p->blk_f_end[blk];
            for (k = ks; k < ke; ++k)
            {
                double sr = 0.0, si = 0.0;
                for (_uint_t fp = ctx->btf_f_ap[k]; fp < ctx->btf_f_ap[k + 1]; ++fp)
                {
                    _uint_t sc = ctx->btf_f_step[fp];
                    double fr = ctx->btf_f_ax[2 * fp], fi = ctx->btf_f_ax[2 * fp + 1];
                    double xr = yr[sc], xi = yi[sc];
                    sr += fr * xr - fi * xi;
                    si += fr * xi + fi * xr;
                }
                yr[k] -= sr; yi[k] -= si;
            }
            for (s = fs; s < fe; ++s)
            {
                const NicsCMFSN *sn = &p->sns[s];
                cmf_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, NULL, NULL, NULL);
            }
            for (s = fe; s > fs; --s)
                cmf_solve_front_bwd(&p->sns[s - 1], ctx->diag_inv, yr, yi, p->solve_tmpr, p->solve_tmpi);
        }
    }
    else if (ctx->threads_created && ctx->pool_size > 1 &&
             p->n_subtrees >= 2 && (ctx->nnz_l + ctx->nnz_u) >= 800000ULL &&
             (ctx->active_threads > 1 || ctx->cfg[13] == 0.0))
    {
        int use_t = (ctx->active_threads > 1) ? ctx->active_threads : ctx->pool_size;
        if (use_t > ctx->pool_size) use_t = ctx->pool_size;
        ctx->active_threads = use_t;
        p->par_sub_next = 0;
        p->par_bar_cnt = 0;
        p->par_bar_gen = 0;
        p->par_bar_waiters = 0;
        nics_parallel_dispatch(ctx, NICS_JOB_MF_SOLVE_CPLX);
    }
    else
    {
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsCMFSN *sn = &p->sns[s];
            cmf_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, NULL, NULL, NULL);
        }
        for (s = p->nsn; s > 0; --s)
            cmf_solve_front_bwd(&p->sns[s - 1], ctx->diag_inv, yr, yi, p->solve_tmpr, p->solve_tmpi);
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_c = ctx->col_perm[k];
        double cs = ctx->col_scale ? ctx->col_scale[orig_c] : 1.0;
        x[2 * orig_c]     = cs * yr[k];
        x[2 * orig_c + 1] = cs * yi[k];
    }
    return NICS_OK;
}

void nics_mf_sync_complex_to_flat(NicsLUContext *ctx)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    _uint_t s;
    if (!p || !ctx->use_flat_lu) return;
    if (!ctx->mf_dirty && ctx->lu_l_ap && ctx->lu_u_ap && ctx->lu_l_ai && ctx->lu_u_ai && ctx->lu_l_ax && ctx->lu_u_ax)
        return;

    if (!ctx->lu_l_ap || !ctx->lu_u_ap || !ctx->lu_l_ai || !ctx->lu_u_ai || !ctx->lu_l_ax || !ctx->lu_u_ax)
    {
        if (nics_materialize_sym_flat_pattern(ctx) != NICS_OK) return;
    }

    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, r;
        size_t u_plane = (size_t)bs * (size_t)sn->u_ld;
        size_t l_plane = (size_t)(bs + m) * (size_t)sn->l_ld;
        const double *Ur = sn->u_data, *Ui = sn->u_data + u_plane;
        const double *Lr = sn->l_data, *Li = sn->l_data + l_plane;

        for (r = 0; r < bs; ++r)
        {
            _uint_t row = s0 + r;
            _uint_t us = ctx->lu_u_ap[row], ue = ctx->lu_u_ap[row + 1];
            const double *urr = Ur + (size_t)r * sn->u_ld;
            const double *uri = Ui + (size_t)r * sn->u_ld;
            _uint_t q = us, j = 0;
            while (q < ue && ctx->lu_u_ai[q] < s0 + bs)
            {
                _uint_t col = ctx->lu_u_ai[q] - s0;
                ctx->lu_u_ax[2 * q]     = urr[col];
                ctx->lu_u_ax[2 * q + 1] = uri[col];
                q++;
            }
            while (q < ue && j < m)
            {
                _uint_t uc = ctx->lu_u_ai[q], sc = sn->cols[j];
                if (uc == sc)
                {
                    ctx->lu_u_ax[2 * q]     = urr[bs + j];
                    ctx->lu_u_ax[2 * q + 1] = uri[bs + j];
                    q++; j++;
                }
                else if (sc < uc) j++;
                else q++;
            }
        }
        for (r = 0; r < bs; ++r)
        {
            _uint_t row = s0 + r;
            _uint_t ls = ctx->lu_l_ap[row], le = ctx->lu_l_ap[row + 1];
            const double *lrr = Lr + (size_t)r * sn->l_ld, *lri = Li + (size_t)r * sn->l_ld;
            for (_uint_t q = ls; q < le; ++q)
            {
                _uint_t lc = ctx->lu_l_ai[q];
                if (lc >= s0 && lc < row)
                {
                    ctx->lu_l_ax[2 * q]     = lrr[lc - s0];
                    ctx->lu_l_ax[2 * q + 1] = lri[lc - s0];
                }
            }
        }
    }

    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, i, c;
        size_t l_plane = (size_t)(bs + m) * (size_t)sn->l_ld;
        const double *Lr = sn->l_data, *Li = sn->l_data + l_plane;
        for (i = 0; i < m; ++i)
        {
            _uint_t row = sn->cols[i];
            _uint_t ls = ctx->lu_l_ap[row], le = ctx->lu_l_ap[row + 1];
            const double *lrr = Lr + (size_t)(bs + i) * sn->l_ld;
            const double *lri = Li + (size_t)(bs + i) * sn->l_ld;
            /* Binary search for start >= s0 in sorted lu_l_ai[ls..le) */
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
                c = lc - s0;
                ctx->lu_l_ax[2 * q]     = lrr[c];
                ctx->lu_l_ax[2 * q + 1] = lri[c];
            }
        }
    }
    ctx->mf_dirty = 0;
}

/* ============================================================================
 * Mixed-Precision FP32 Split-Complex Multifrontal LU (Wave 8C)
 *   - Scoped thread-local MXCSR FTZ | DAZ (0x8040U)
 *   - Exact 2-pass power-of-2 equilibration scaling (frexp/ldexp, [-60, 60])
 *   - Runtime-dispatched AVX-512F ZMM (6x32 split-complex CGEMM) + AVX2/scalar
 *   - FP32-stored / FP64-accumulated triangular solve
 *   - Exact FP64 complex IR + Right-Preconditioned Complex GMRES(6)-IR
 *   - Honest first-factorize probe & automatic exact FP64 fallback
 * ============================================================================ */

static inline unsigned int cmf32_enter_ftz_daz(void)
{
#if defined(__SSE__) || defined(__x86_64__)
    unsigned int old_csr = _mm_getcsr();
    _mm_setcsr(old_csr | 0x8040U); /* FTZ (bit 15) + DAZ (bit 6) */
    return old_csr;
#else
    return 0U;
#endif
}

static inline void cmf32_leave_ftz_daz(unsigned int old_csr)
{
#if defined(__SSE__) || defined(__x86_64__)
    _mm_setcsr(old_csr);
#else
    (void)old_csr;
#endif
}

static inline _uint_t cmf32_pad16(_uint_t x)
{
    _uint_t r = (x + 15U) & ~(_uint_t)15U;
    if (r >= 1024U && (r & 1023U) == 0U) r += 16U;
    return r;
}

#ifdef NICS_CMF_CAN_AVX512
__attribute__((target("avx512f,fma")))
static inline void cmf32_cgemm_6x32_zmm(
    float * __restrict Cr, float * __restrict Ci, size_t ldc,
    const float * __restrict Ar, const float * __restrict Ai, size_t lda,
    const float * __restrict Br, const float * __restrict Bi, size_t ldb,
    _uint_t klen)
{
    const float * __restrict a0r = Ar, * __restrict a0i = Ai;
    const float * __restrict a1r = a0r + lda, * __restrict a1i = a0i + lda;
    const float * __restrict a2r = a1r + lda, * __restrict a2i = a1i + lda;
    const float * __restrict a3r = a2r + lda, * __restrict a3i = a2i + lda;
    const float * __restrict a4r = a3r + lda, * __restrict a4i = a3i + lda;
    const float * __restrict a5r = a4r + lda, * __restrict a5i = a4i + lda;
    float * __restrict c0r = Cr, * __restrict c0i = Ci;
    float * __restrict c1r = c0r + ldc, * __restrict c1i = c0i + ldc;
    float * __restrict c2r = c1r + ldc, * __restrict c2i = c1i + ldc;
    float * __restrict c3r = c2r + ldc, * __restrict c3i = c2i + ldc;
    float * __restrict c4r = c3r + ldc, * __restrict c4i = c3i + ldc;
    float * __restrict c5r = c4r + ldc, * __restrict c5i = c4i + ldc;

    __m512 r00 = _mm512_loadu_ps(c0r), r01 = _mm512_loadu_ps(c0r + 16);
    __m512 i00 = _mm512_loadu_ps(c0i), i01 = _mm512_loadu_ps(c0i + 16);
    __m512 r10 = _mm512_loadu_ps(c1r), r11 = _mm512_loadu_ps(c1r + 16);
    __m512 i10 = _mm512_loadu_ps(c1i), i11 = _mm512_loadu_ps(c1i + 16);
    __m512 r20 = _mm512_loadu_ps(c2r), r21 = _mm512_loadu_ps(c2r + 16);
    __m512 i20 = _mm512_loadu_ps(c2i), i21 = _mm512_loadu_ps(c2i + 16);
    __m512 r30 = _mm512_loadu_ps(c3r), r31 = _mm512_loadu_ps(c3r + 16);
    __m512 i30 = _mm512_loadu_ps(c3i), i31 = _mm512_loadu_ps(c3i + 16);
    __m512 r40 = _mm512_loadu_ps(c4r), r41 = _mm512_loadu_ps(c4r + 16);
    __m512 i40 = _mm512_loadu_ps(c4i), i41 = _mm512_loadu_ps(c4i + 16);
    __m512 r50 = _mm512_loadu_ps(c5r), r51 = _mm512_loadu_ps(c5r + 16);
    __m512 i50 = _mm512_loadu_ps(c5i), i51 = _mm512_loadu_ps(c5i + 16);

    for (_uint_t k = 0; k < klen; ++k)
    {
        const float * __restrict bkr = Br + (size_t)k * ldb;
        const float * __restrict bki = Bi + (size_t)k * ldb;
        __m512 br0 = _mm512_loadu_ps(bkr), br1 = _mm512_loadu_ps(bkr + 16);
        __m512 bi0 = _mm512_loadu_ps(bki), bi1 = _mm512_loadu_ps(bki + 16);
        __m512 ar, ai;

        ar = _mm512_set1_ps(a0r[k]); ai = _mm512_set1_ps(a0i[k]);
        r00 = _mm512_fnmadd_ps(ar, br0, r00); r00 = _mm512_fmadd_ps (ai, bi0, r00);
        i00 = _mm512_fnmadd_ps(ar, bi0, i00); i00 = _mm512_fnmadd_ps(ai, br0, i00);
        r01 = _mm512_fnmadd_ps(ar, br1, r01); r01 = _mm512_fmadd_ps (ai, bi1, r01);
        i01 = _mm512_fnmadd_ps(ar, bi1, i01); i01 = _mm512_fnmadd_ps(ai, br1, i01);

        ar = _mm512_set1_ps(a1r[k]); ai = _mm512_set1_ps(a1i[k]);
        r10 = _mm512_fnmadd_ps(ar, br0, r10); r10 = _mm512_fmadd_ps (ai, bi0, r10);
        i10 = _mm512_fnmadd_ps(ar, bi0, i10); i10 = _mm512_fnmadd_ps(ai, br0, i10);
        r11 = _mm512_fnmadd_ps(ar, br1, r11); r11 = _mm512_fmadd_ps (ai, bi1, r11);
        i11 = _mm512_fnmadd_ps(ar, bi1, i11); i11 = _mm512_fnmadd_ps(ai, br1, i11);

        ar = _mm512_set1_ps(a2r[k]); ai = _mm512_set1_ps(a2i[k]);
        r20 = _mm512_fnmadd_ps(ar, br0, r20); r20 = _mm512_fmadd_ps (ai, bi0, r20);
        i20 = _mm512_fnmadd_ps(ar, bi0, i20); i20 = _mm512_fnmadd_ps(ai, br0, i20);
        r21 = _mm512_fnmadd_ps(ar, br1, r21); r21 = _mm512_fmadd_ps (ai, bi1, r21);
        i21 = _mm512_fnmadd_ps(ar, bi1, i21); i21 = _mm512_fnmadd_ps(ai, br1, i21);

        ar = _mm512_set1_ps(a3r[k]); ai = _mm512_set1_ps(a3i[k]);
        r30 = _mm512_fnmadd_ps(ar, br0, r30); r30 = _mm512_fmadd_ps (ai, bi0, r30);
        i30 = _mm512_fnmadd_ps(ar, bi0, i30); i30 = _mm512_fnmadd_ps(ai, br0, i30);
        r31 = _mm512_fnmadd_ps(ar, br1, r31); r31 = _mm512_fmadd_ps (ai, bi1, r31);
        i31 = _mm512_fnmadd_ps(ar, bi1, i31); i31 = _mm512_fnmadd_ps(ai, br1, i31);

        ar = _mm512_set1_ps(a4r[k]); ai = _mm512_set1_ps(a4i[k]);
        r40 = _mm512_fnmadd_ps(ar, br0, r40); r40 = _mm512_fmadd_ps (ai, bi0, r40);
        i40 = _mm512_fnmadd_ps(ar, bi0, i40); i40 = _mm512_fnmadd_ps(ai, br0, i40);
        r41 = _mm512_fnmadd_ps(ar, br1, r41); r41 = _mm512_fmadd_ps (ai, bi1, r41);
        i41 = _mm512_fnmadd_ps(ar, bi1, i41); i41 = _mm512_fnmadd_ps(ai, br1, i41);

        ar = _mm512_set1_ps(a5r[k]); ai = _mm512_set1_ps(a5i[k]);
        r50 = _mm512_fnmadd_ps(ar, br0, r50); r50 = _mm512_fmadd_ps (ai, bi0, r50);
        i50 = _mm512_fnmadd_ps(ar, bi0, i50); i50 = _mm512_fnmadd_ps(ai, br0, i50);
        r51 = _mm512_fnmadd_ps(ar, br1, r51); r51 = _mm512_fmadd_ps (ai, bi1, r51);
        i51 = _mm512_fnmadd_ps(ar, bi1, i51); i51 = _mm512_fnmadd_ps(ai, br1, i51);
    }

    _mm512_storeu_ps(c0r, r00); _mm512_storeu_ps(c0r + 16, r01);
    _mm512_storeu_ps(c0i, i00); _mm512_storeu_ps(c0i + 16, i01);
    _mm512_storeu_ps(c1r, r10); _mm512_storeu_ps(c1r + 16, r11);
    _mm512_storeu_ps(c1i, i10); _mm512_storeu_ps(c1i + 16, i11);
    _mm512_storeu_ps(c2r, r20); _mm512_storeu_ps(c2r + 16, r21);
    _mm512_storeu_ps(c2i, i20); _mm512_storeu_ps(c2i + 16, i21);
    _mm512_storeu_ps(c3r, r30); _mm512_storeu_ps(c3r + 16, r31);
    _mm512_storeu_ps(c3i, i30); _mm512_storeu_ps(c3i + 16, i31);
    _mm512_storeu_ps(c4r, r40); _mm512_storeu_ps(c4r + 16, r41);
    _mm512_storeu_ps(c4i, i40); _mm512_storeu_ps(c4i + 16, i41);
    _mm512_storeu_ps(c5r, r50); _mm512_storeu_ps(c5r + 16, r51);
    _mm512_storeu_ps(c5i, i50); _mm512_storeu_ps(c5i + 16, i51);
}

__attribute__((target("avx512f,fma")))
static inline void cmf32_cgemm_4x32_zmm(
    float * __restrict Cr, float * __restrict Ci, size_t ldc,
    const float * __restrict Ar, const float * __restrict Ai, size_t lda,
    const float * __restrict Br, const float * __restrict Bi, size_t ldb,
    _uint_t klen)
{
    const float * __restrict a0r = Ar, * __restrict a0i = Ai;
    const float * __restrict a1r = a0r + lda, * __restrict a1i = a0i + lda;
    const float * __restrict a2r = a1r + lda, * __restrict a2i = a1i + lda;
    const float * __restrict a3r = a2r + lda, * __restrict a3i = a2i + lda;
    float * __restrict c0r = Cr, * __restrict c0i = Ci;
    float * __restrict c1r = c0r + ldc, * __restrict c1i = c0i + ldc;
    float * __restrict c2r = c1r + ldc, * __restrict c2i = c1i + ldc;
    float * __restrict c3r = c2r + ldc, * __restrict c3i = c2i + ldc;

    __m512 r00 = _mm512_loadu_ps(c0r), r01 = _mm512_loadu_ps(c0r + 16);
    __m512 i00 = _mm512_loadu_ps(c0i), i01 = _mm512_loadu_ps(c0i + 16);
    __m512 r10 = _mm512_loadu_ps(c1r), r11 = _mm512_loadu_ps(c1r + 16);
    __m512 i10 = _mm512_loadu_ps(c1i), i11 = _mm512_loadu_ps(c1i + 16);
    __m512 r20 = _mm512_loadu_ps(c2r), r21 = _mm512_loadu_ps(c2r + 16);
    __m512 i20 = _mm512_loadu_ps(c2i), i21 = _mm512_loadu_ps(c2i + 16);
    __m512 r30 = _mm512_loadu_ps(c3r), r31 = _mm512_loadu_ps(c3r + 16);
    __m512 i30 = _mm512_loadu_ps(c3i), i31 = _mm512_loadu_ps(c3i + 16);

    for (_uint_t k = 0; k < klen; ++k)
    {
        const float * __restrict bkr = Br + (size_t)k * ldb;
        const float * __restrict bki = Bi + (size_t)k * ldb;
        __m512 br0 = _mm512_loadu_ps(bkr), br1 = _mm512_loadu_ps(bkr + 16);
        __m512 bi0 = _mm512_loadu_ps(bki), bi1 = _mm512_loadu_ps(bki + 16);
        __m512 ar, ai;

        ar = _mm512_set1_ps(a0r[k]); ai = _mm512_set1_ps(a0i[k]);
        r00 = _mm512_fnmadd_ps(ar, br0, r00); r00 = _mm512_fmadd_ps (ai, bi0, r00);
        i00 = _mm512_fnmadd_ps(ar, bi0, i00); i00 = _mm512_fnmadd_ps(ai, br0, i00);
        r01 = _mm512_fnmadd_ps(ar, br1, r01); r01 = _mm512_fmadd_ps (ai, bi1, r01);
        i01 = _mm512_fnmadd_ps(ar, bi1, i01); i01 = _mm512_fnmadd_ps(ai, br1, i01);

        ar = _mm512_set1_ps(a1r[k]); ai = _mm512_set1_ps(a1i[k]);
        r10 = _mm512_fnmadd_ps(ar, br0, r10); r10 = _mm512_fmadd_ps (ai, bi0, r10);
        i10 = _mm512_fnmadd_ps(ar, bi0, i10); i10 = _mm512_fnmadd_ps(ai, br0, i10);
        r11 = _mm512_fnmadd_ps(ar, br1, r11); r11 = _mm512_fmadd_ps (ai, bi1, r11);
        i11 = _mm512_fnmadd_ps(ar, bi1, i11); i11 = _mm512_fnmadd_ps(ai, br1, i11);

        ar = _mm512_set1_ps(a2r[k]); ai = _mm512_set1_ps(a2i[k]);
        r20 = _mm512_fnmadd_ps(ar, br0, r20); r20 = _mm512_fmadd_ps (ai, bi0, r20);
        i20 = _mm512_fnmadd_ps(ar, bi0, i20); i20 = _mm512_fnmadd_ps(ai, br0, i20);
        r21 = _mm512_fnmadd_ps(ar, br1, r21); r21 = _mm512_fmadd_ps (ai, bi1, r21);
        i21 = _mm512_fnmadd_ps(ar, bi1, i21); i21 = _mm512_fnmadd_ps(ai, br1, i21);

        ar = _mm512_set1_ps(a3r[k]); ai = _mm512_set1_ps(a3i[k]);
        r30 = _mm512_fnmadd_ps(ar, br0, r30); r30 = _mm512_fmadd_ps (ai, bi0, r30);
        i30 = _mm512_fnmadd_ps(ar, bi0, i30); i30 = _mm512_fnmadd_ps(ai, br0, i30);
        r31 = _mm512_fnmadd_ps(ar, br1, r31); r31 = _mm512_fmadd_ps (ai, bi1, r31);
        i31 = _mm512_fnmadd_ps(ar, bi1, i31); i31 = _mm512_fnmadd_ps(ai, br1, i31);
    }

    _mm512_storeu_ps(c0r, r00); _mm512_storeu_ps(c0r + 16, r01);
    _mm512_storeu_ps(c0i, i00); _mm512_storeu_ps(c0i + 16, i01);
    _mm512_storeu_ps(c1r, r10); _mm512_storeu_ps(c1r + 16, r11);
    _mm512_storeu_ps(c1i, i10); _mm512_storeu_ps(c1i + 16, i11);
    _mm512_storeu_ps(c2r, r20); _mm512_storeu_ps(c2r + 16, r21);
    _mm512_storeu_ps(c2i, i20); _mm512_storeu_ps(c2i + 16, i21);
    _mm512_storeu_ps(c3r, r30); _mm512_storeu_ps(c3r + 16, r31);
    _mm512_storeu_ps(c3i, i30); _mm512_storeu_ps(c3i + 16, i31);
}

__attribute__((target("avx512f,fma")))
static inline void cmf32_cgemm_1row_masked_zmm(
    float * __restrict cr, float * __restrict ci,
    const float * __restrict ar_p, const float * __restrict ai_p,
    const float * __restrict Br, const float * __restrict Bi, size_t ldb,
    _uint_t j, _uint_t rem, _uint_t klen)
{
    __mmask16 mk = (rem >= 16U) ? (__mmask16)0xFFFFU : (__mmask16)((1U << rem) - 1U);
    __m512 rr = _mm512_maskz_loadu_ps(mk, cr + j);
    __m512 ii = _mm512_maskz_loadu_ps(mk, ci + j);
    for (_uint_t k = 0; k < klen; ++k)
    {
        __m512 ar = _mm512_set1_ps(ar_p[k]), ai = _mm512_set1_ps(ai_p[k]);
        __m512 br = _mm512_maskz_loadu_ps(mk, Br + (size_t)k * ldb + j);
        __m512 bi = _mm512_maskz_loadu_ps(mk, Bi + (size_t)k * ldb + j);
        rr = _mm512_fnmadd_ps(ar, br, rr); rr = _mm512_fmadd_ps (ai, bi, rr);
        ii = _mm512_fnmadd_ps(ar, bi, ii); ii = _mm512_fnmadd_ps(ai, br, ii);
    }
    _mm512_mask_storeu_ps(cr + j, mk, rr);
    _mm512_mask_storeu_ps(ci + j, mk, ii);
}

__attribute__((target("avx512f,fma")))
static void cmf32_cgemm_sub_avx512(
    float * __restrict Cr, float * __restrict Ci, size_t ldc,
    const float * __restrict Ar, const float * __restrict Ai, size_t lda,
    const float * __restrict Br, const float * __restrict Bi, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    const _uint_t NC = 192U;
    for (_uint_t jb = j0; jb < j1; jb += NC)
    {
        _uint_t je = jb + NC;
        if (je > j1) je = j1;
        _uint_t i = i0;
        for (; i + 5U < i1; i += 6U)
        {
            _uint_t j = jb;
            for (; j + 31U < je; j += 32U)
            {
                cmf32_cgemm_6x32_zmm(
                    Cr + (size_t)i * ldc + j, Ci + (size_t)i * ldc + j, ldc,
                    Ar + (size_t)i * lda,     Ai + (size_t)i * lda,     lda,
                    Br + j,                   Bi + j,                   ldb, klen);
            }
            for (; j < je; j += 16U)
            {
                _uint_t rem = je - j;
                __mmask16 mk = (rem >= 16U) ? (__mmask16)0xFFFFU : (__mmask16)((1U << rem) - 1U);
                float *c0r = Cr + (size_t)i * ldc + j, *c0i = Ci + (size_t)i * ldc + j;
                float *c1r = c0r + ldc, *c1i = c0i + ldc;
                float *c2r = c1r + ldc, *c2i = c1i + ldc;
                float *c3r = c2r + ldc, *c3i = c2i + ldc;
                float *c4r = c3r + ldc, *c4i = c3i + ldc;
                float *c5r = c4r + ldc, *c5i = c4i + ldc;
                __m512 r0 = _mm512_maskz_loadu_ps(mk, c0r), i0v = _mm512_maskz_loadu_ps(mk, c0i);
                __m512 r1 = _mm512_maskz_loadu_ps(mk, c1r), i1v = _mm512_maskz_loadu_ps(mk, c1i);
                __m512 r2 = _mm512_maskz_loadu_ps(mk, c2r), i2v = _mm512_maskz_loadu_ps(mk, c2i);
                __m512 r3 = _mm512_maskz_loadu_ps(mk, c3r), i3v = _mm512_maskz_loadu_ps(mk, c3i);
                __m512 r4 = _mm512_maskz_loadu_ps(mk, c4r), i4v = _mm512_maskz_loadu_ps(mk, c4i);
                __m512 r5 = _mm512_maskz_loadu_ps(mk, c5r), i5v = _mm512_maskz_loadu_ps(mk, c5i);
                const float *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
                const float *a1r = a0r + lda, *a1i = a0i + lda;
                const float *a2r = a1r + lda, *a2i = a1i + lda;
                const float *a3r = a2r + lda, *a3i = a2i + lda;
                const float *a4r = a3r + lda, *a4i = a3i + lda;
                const float *a5r = a4r + lda, *a5i = a4i + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 br = _mm512_maskz_loadu_ps(mk, Br + (size_t)k * ldb + j);
                    __m512 bi = _mm512_maskz_loadu_ps(mk, Bi + (size_t)k * ldb + j);
                    __m512 ar, ai;
                    ar = _mm512_set1_ps(a0r[k]); ai = _mm512_set1_ps(a0i[k]);
                    r0 = _mm512_fnmadd_ps(ar, br, r0); r0 = _mm512_fmadd_ps (ai, bi, r0);
                    i0v= _mm512_fnmadd_ps(ar, bi, i0v);i0v= _mm512_fnmadd_ps(ai, br, i0v);
                    ar = _mm512_set1_ps(a1r[k]); ai = _mm512_set1_ps(a1i[k]);
                    r1 = _mm512_fnmadd_ps(ar, br, r1); r1 = _mm512_fmadd_ps (ai, bi, r1);
                    i1v= _mm512_fnmadd_ps(ar, bi, i1v);i1v= _mm512_fnmadd_ps(ai, br, i1v);
                    ar = _mm512_set1_ps(a2r[k]); ai = _mm512_set1_ps(a2i[k]);
                    r2 = _mm512_fnmadd_ps(ar, br, r2); r2 = _mm512_fmadd_ps (ai, bi, r2);
                    i2v= _mm512_fnmadd_ps(ar, bi, i2v);i2v= _mm512_fnmadd_ps(ai, br, i2v);
                    ar = _mm512_set1_ps(a3r[k]); ai = _mm512_set1_ps(a3i[k]);
                    r3 = _mm512_fnmadd_ps(ar, br, r3); r3 = _mm512_fmadd_ps (ai, bi, r3);
                    i3v= _mm512_fnmadd_ps(ar, bi, i3v);i3v= _mm512_fnmadd_ps(ai, br, i3v);
                    ar = _mm512_set1_ps(a4r[k]); ai = _mm512_set1_ps(a4i[k]);
                    r4 = _mm512_fnmadd_ps(ar, br, r4); r4 = _mm512_fmadd_ps (ai, bi, r4);
                    i4v= _mm512_fnmadd_ps(ar, bi, i4v);i4v= _mm512_fnmadd_ps(ai, br, i4v);
                    ar = _mm512_set1_ps(a5r[k]); ai = _mm512_set1_ps(a5i[k]);
                    r5 = _mm512_fnmadd_ps(ar, br, r5); r5 = _mm512_fmadd_ps (ai, bi, r5);
                    i5v= _mm512_fnmadd_ps(ar, bi, i5v);i5v= _mm512_fnmadd_ps(ai, br, i5v);
                }
                _mm512_mask_storeu_ps(c0r, mk, r0); _mm512_mask_storeu_ps(c0i, mk, i0v);
                _mm512_mask_storeu_ps(c1r, mk, r1); _mm512_mask_storeu_ps(c1i, mk, i1v);
                _mm512_mask_storeu_ps(c2r, mk, r2); _mm512_mask_storeu_ps(c2i, mk, i2v);
                _mm512_mask_storeu_ps(c3r, mk, r3); _mm512_mask_storeu_ps(c3i, mk, i3v);
                _mm512_mask_storeu_ps(c4r, mk, r4); _mm512_mask_storeu_ps(c4i, mk, i4v);
                _mm512_mask_storeu_ps(c5r, mk, r5); _mm512_mask_storeu_ps(c5i, mk, i5v);
            }
        }
        for (; i + 3U < i1; i += 4U)
        {
            _uint_t j = jb;
            for (; j + 31U < je; j += 32U)
            {
                cmf32_cgemm_4x32_zmm(
                    Cr + (size_t)i * ldc + j, Ci + (size_t)i * ldc + j, ldc,
                    Ar + (size_t)i * lda,     Ai + (size_t)i * lda,     lda,
                    Br + j,                   Bi + j,                   ldb, klen);
            }
            for (; j < je; j += 16U)
            {
                _uint_t rem = je - j;
                __mmask16 mk = (rem >= 16U) ? (__mmask16)0xFFFFU : (__mmask16)((1U << rem) - 1U);
                float *c0r = Cr + (size_t)i * ldc + j, *c0i = Ci + (size_t)i * ldc + j;
                float *c1r = c0r + ldc, *c1i = c0i + ldc;
                float *c2r = c1r + ldc, *c2i = c1i + ldc;
                float *c3r = c2r + ldc, *c3i = c2i + ldc;
                __m512 r0 = _mm512_maskz_loadu_ps(mk, c0r), i0v = _mm512_maskz_loadu_ps(mk, c0i);
                __m512 r1 = _mm512_maskz_loadu_ps(mk, c1r), i1v = _mm512_maskz_loadu_ps(mk, c1i);
                __m512 r2 = _mm512_maskz_loadu_ps(mk, c2r), i2v = _mm512_maskz_loadu_ps(mk, c2i);
                __m512 r3 = _mm512_maskz_loadu_ps(mk, c3r), i3v = _mm512_maskz_loadu_ps(mk, c3i);
                const float *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
                const float *a1r = a0r + lda, *a1i = a0i + lda;
                const float *a2r = a1r + lda, *a2i = a1i + lda;
                const float *a3r = a2r + lda, *a3i = a2i + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 br = _mm512_maskz_loadu_ps(mk, Br + (size_t)k * ldb + j);
                    __m512 bi = _mm512_maskz_loadu_ps(mk, Bi + (size_t)k * ldb + j);
                    __m512 ar, ai;
                    ar = _mm512_set1_ps(a0r[k]); ai = _mm512_set1_ps(a0i[k]);
                    r0 = _mm512_fnmadd_ps(ar, br, r0); r0 = _mm512_fmadd_ps (ai, bi, r0);
                    i0v= _mm512_fnmadd_ps(ar, bi, i0v);i0v= _mm512_fnmadd_ps(ai, br, i0v);
                    ar = _mm512_set1_ps(a1r[k]); ai = _mm512_set1_ps(a1i[k]);
                    r1 = _mm512_fnmadd_ps(ar, br, r1); r1 = _mm512_fmadd_ps (ai, bi, r1);
                    i1v= _mm512_fnmadd_ps(ar, bi, i1v);i1v= _mm512_fnmadd_ps(ai, br, i1v);
                    ar = _mm512_set1_ps(a2r[k]); ai = _mm512_set1_ps(a2i[k]);
                    r2 = _mm512_fnmadd_ps(ar, br, r2); r2 = _mm512_fmadd_ps (ai, bi, r2);
                    i2v= _mm512_fnmadd_ps(ar, bi, i2v);i2v= _mm512_fnmadd_ps(ai, br, i2v);
                    ar = _mm512_set1_ps(a3r[k]); ai = _mm512_set1_ps(a3i[k]);
                    r3 = _mm512_fnmadd_ps(ar, br, r3); r3 = _mm512_fmadd_ps (ai, bi, r3);
                    i3v= _mm512_fnmadd_ps(ar, bi, i3v);i3v= _mm512_fnmadd_ps(ai, br, i3v);
                }
                _mm512_mask_storeu_ps(c0r, mk, r0); _mm512_mask_storeu_ps(c0i, mk, i0v);
                _mm512_mask_storeu_ps(c1r, mk, r1); _mm512_mask_storeu_ps(c1i, mk, i1v);
                _mm512_mask_storeu_ps(c2r, mk, r2); _mm512_mask_storeu_ps(c2i, mk, i2v);
                _mm512_mask_storeu_ps(c3r, mk, r3); _mm512_mask_storeu_ps(c3i, mk, i3v);
            }
        }
        for (; i + 1U < i1; i += 2U)
        {
            _uint_t j = jb;
            for (; j + 31U < je; j += 32U)
            {
                float *c0r = Cr + (size_t)i * ldc + j, *c0i = Ci + (size_t)i * ldc + j;
                float *c1r = c0r + ldc, *c1i = c0i + ldc;
                __m512 r00 = _mm512_loadu_ps(c0r), r01 = _mm512_loadu_ps(c0r + 16);
                __m512 i00 = _mm512_loadu_ps(c0i), i01 = _mm512_loadu_ps(c0i + 16);
                __m512 r10 = _mm512_loadu_ps(c1r), r11 = _mm512_loadu_ps(c1r + 16);
                __m512 i10 = _mm512_loadu_ps(c1i), i11 = _mm512_loadu_ps(c1i + 16);
                const float *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
                const float *a1r = a0r + lda, *a1i = a0i + lda;
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 br0 = _mm512_loadu_ps(Br + (size_t)k * ldb + j);
                    __m512 br1 = _mm512_loadu_ps(Br + (size_t)k * ldb + j + 16);
                    __m512 bi0 = _mm512_loadu_ps(Bi + (size_t)k * ldb + j);
                    __m512 bi1 = _mm512_loadu_ps(Bi + (size_t)k * ldb + j + 16);
                    __m512 ar, ai;
                    ar = _mm512_set1_ps(a0r[k]); ai = _mm512_set1_ps(a0i[k]);
                    r00 = _mm512_fnmadd_ps(ar, br0, r00); r00 = _mm512_fmadd_ps (ai, bi0, r00);
                    i00 = _mm512_fnmadd_ps(ar, bi0, i00); i00 = _mm512_fnmadd_ps(ai, br0, i00);
                    r01 = _mm512_fnmadd_ps(ar, br1, r01); r01 = _mm512_fmadd_ps (ai, bi1, r01);
                    i01 = _mm512_fnmadd_ps(ar, bi1, i01); i01 = _mm512_fnmadd_ps(ai, br1, i01);
                    ar = _mm512_set1_ps(a1r[k]); ai = _mm512_set1_ps(a1i[k]);
                    r10 = _mm512_fnmadd_ps(ar, br0, r10); r10 = _mm512_fmadd_ps (ai, bi0, r10);
                    i10 = _mm512_fnmadd_ps(ar, bi0, i10); i10 = _mm512_fnmadd_ps(ai, br0, i10);
                    r11 = _mm512_fnmadd_ps(ar, br1, r11); r11 = _mm512_fmadd_ps (ai, bi1, r11);
                    i11 = _mm512_fnmadd_ps(ar, bi1, i11); i11 = _mm512_fnmadd_ps(ai, br1, i11);
                }
                _mm512_storeu_ps(c0r, r00); _mm512_storeu_ps(c0r + 16, r01);
                _mm512_storeu_ps(c0i, i00); _mm512_storeu_ps(c0i + 16, i01);
                _mm512_storeu_ps(c1r, r10); _mm512_storeu_ps(c1r + 16, r11);
                _mm512_storeu_ps(c1i, i10); _mm512_storeu_ps(c1i + 16, i11);
            }
            for (; j < je; j += 16U)
            {
                _uint_t rem = je - j;
                cmf32_cgemm_1row_masked_zmm(Cr + (size_t)i * ldc, Ci + (size_t)i * ldc,
                                            Ar + (size_t)i * lda, Ai + (size_t)i * lda,
                                            Br, Bi, ldb, j, rem, klen);
                cmf32_cgemm_1row_masked_zmm(Cr + (size_t)(i + 1U) * ldc, Ci + (size_t)(i + 1U) * ldc,
                                            Ar + (size_t)(i + 1U) * lda, Ai + (size_t)(i + 1U) * lda,
                                            Br, Bi, ldb, j, rem, klen);
            }
        }
        for (; i < i1; ++i)
        {
            float *cr = Cr + (size_t)i * ldc, *ci = Ci + (size_t)i * ldc;
            const float *ar_p = Ar + (size_t)i * lda, *ai_p = Ai + (size_t)i * lda;
            _uint_t j = jb;
            for (; j + 31U < je; j += 32U)
            {
                __m512 r0 = _mm512_loadu_ps(cr + j), r1 = _mm512_loadu_ps(cr + j + 16);
                __m512 i0v = _mm512_loadu_ps(ci + j), i1v = _mm512_loadu_ps(ci + j + 16);
                for (_uint_t k = 0; k < klen; ++k)
                {
                    __m512 ar = _mm512_set1_ps(ar_p[k]), ai = _mm512_set1_ps(ai_p[k]);
                    __m512 br0 = _mm512_loadu_ps(Br + (size_t)k * ldb + j);
                    __m512 br1 = _mm512_loadu_ps(Br + (size_t)k * ldb + j + 16);
                    __m512 bi0 = _mm512_loadu_ps(Bi + (size_t)k * ldb + j);
                    __m512 bi1 = _mm512_loadu_ps(Bi + (size_t)k * ldb + j + 16);
                    r0  = _mm512_fnmadd_ps(ar, br0, r0);  r0  = _mm512_fmadd_ps (ai, bi0, r0);
                    i0v = _mm512_fnmadd_ps(ar, bi0, i0v); i0v = _mm512_fnmadd_ps(ai, br0, i0v);
                    r1  = _mm512_fnmadd_ps(ar, br1, r1);  r1  = _mm512_fmadd_ps (ai, bi1, r1);
                    i1v = _mm512_fnmadd_ps(ar, bi1, i1v); i1v = _mm512_fnmadd_ps(ai, br1, i1v);
                }
                _mm512_storeu_ps(cr + j, r0);  _mm512_storeu_ps(cr + j + 16, r1);
                _mm512_storeu_ps(ci + j, i0v); _mm512_storeu_ps(ci + j + 16, i1v);
            }
            for (; j < je; j += 16U)
                cmf32_cgemm_1row_masked_zmm(cr, ci, ar_p, ai_p, Br, Bi, ldb, j, je - j, klen);
        }
    }
}

__attribute__((target("avx512f,fma")))
static void cmf32_ctrsm_u_avx512(
    float * __restrict Fr, float * __restrict Fi, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    for (_uint_t kk = 0; kk < kb; ++kk)
    {
        _uint_t k = k0 + kk;
        const float * __restrict urk = Fr + (size_t)k * ld;
        const float * __restrict uik = Fi + (size_t)k * ld;
        for (_uint_t r = k + 1U; r < k0 + kb; ++r)
        {
            float * __restrict mr = Fr + (size_t)r * ld;
            float * __restrict mi = Fi + (size_t)r * ld;
            float lr = mr[k], li = mi[k];
            if (lr == 0.0f && li == 0.0f) continue;
            __m512 lrv = _mm512_set1_ps(lr), liv = _mm512_set1_ps(li);
            _uint_t c = c0;
            for (; c + 15U < c1; c += 16U)
            {
                __m512 ur = _mm512_loadu_ps(urk + c), ui = _mm512_loadu_ps(uik + c);
                __m512 tr = _mm512_loadu_ps(mr + c),  ti = _mm512_loadu_ps(mi + c);
                tr = _mm512_fnmadd_ps(lrv, ur, tr); tr = _mm512_fmadd_ps (liv, ui, tr);
                ti = _mm512_fnmadd_ps(lrv, ui, ti); ti = _mm512_fnmadd_ps(liv, ur, ti);
                _mm512_storeu_ps(mr + c, tr);
                _mm512_storeu_ps(mi + c, ti);
            }
            if (c < c1)
            {
                __mmask16 mk = (__mmask16)((1U << (c1 - c)) - 1U);
                __m512 ur = _mm512_maskz_loadu_ps(mk, urk + c), ui = _mm512_maskz_loadu_ps(mk, uik + c);
                __m512 tr = _mm512_maskz_loadu_ps(mk, mr + c),  ti = _mm512_maskz_loadu_ps(mk, mi + c);
                tr = _mm512_fnmadd_ps(lrv, ur, tr); tr = _mm512_fmadd_ps (liv, ui, tr);
                ti = _mm512_fnmadd_ps(lrv, ui, ti); ti = _mm512_fnmadd_ps(liv, ur, ti);
                _mm512_mask_storeu_ps(mr + c, mk, tr);
                _mm512_mask_storeu_ps(mi + c, mk, ti);
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void cmf32_cdot_f32_avx512(
    const float * __restrict ar, const float * __restrict ai,
    const float * __restrict xr, const float * __restrict xi,
    _uint_t len, float *out_r, float *out_i)
{
    __m512 accr = _mm512_setzero_ps(), acci = _mm512_setzero_ps();
    _uint_t i = 0;
    for (; i + 15U < len; i += 16U)
    {
        __m512 arv = _mm512_loadu_ps(ar + i), aiv = _mm512_loadu_ps(ai + i);
        __m512 xrv = _mm512_loadu_ps(xr + i), xiv = _mm512_loadu_ps(xi + i);
        accr = _mm512_fmadd_ps (arv, xrv, accr);
        accr = _mm512_fnmadd_ps(aiv, xiv, accr);
        acci = _mm512_fmadd_ps (arv, xiv, acci);
        acci = _mm512_fmadd_ps (aiv, xrv, acci);
    }
    float sr = _mm512_reduce_add_ps(accr);
    float si = _mm512_reduce_add_ps(acci);
    for (; i < len; ++i)
    {
        float a_r = ar[i], a_i = ai[i], x_r = xr[i], x_i = xi[i];
        sr += a_r * x_r - a_i * x_i;
        si += a_r * x_i + a_i * x_r;
    }
    *out_r = sr;
    *out_i = si;
}

__attribute__((target("avx512f,fma")))
static void cmf32_cdot4_f32_avx512(
    const float * __restrict a0r, const float * __restrict a0i,
    const float * __restrict a1r, const float * __restrict a1i,
    const float * __restrict a2r, const float * __restrict a2i,
    const float * __restrict a3r, const float * __restrict a3i,
    const float * __restrict xr,  const float * __restrict xi,
    _uint_t len, float s[8])
{
    __m512 r0 = _mm512_setzero_ps(), i0 = _mm512_setzero_ps();
    __m512 r1 = _mm512_setzero_ps(), i1 = _mm512_setzero_ps();
    __m512 r2 = _mm512_setzero_ps(), i2 = _mm512_setzero_ps();
    __m512 r3 = _mm512_setzero_ps(), i3 = _mm512_setzero_ps();
    _uint_t c = 0;
    for (; c + 15U < len; c += 16U)
    {
        __m512 xrv = _mm512_loadu_ps(xr + c), xiv = _mm512_loadu_ps(xi + c);
        __m512 arv, aiv;
        arv = _mm512_loadu_ps(a0r + c); aiv = _mm512_loadu_ps(a0i + c);
        r0 = _mm512_fmadd_ps(arv, xrv, r0); r0 = _mm512_fnmadd_ps(aiv, xiv, r0);
        i0 = _mm512_fmadd_ps(arv, xiv, i0); i0 = _mm512_fmadd_ps (aiv, xrv, i0);
        arv = _mm512_loadu_ps(a1r + c); aiv = _mm512_loadu_ps(a1i + c);
        r1 = _mm512_fmadd_ps(arv, xrv, r1); r1 = _mm512_fnmadd_ps(aiv, xiv, r1);
        i1 = _mm512_fmadd_ps(arv, xiv, i1); i1 = _mm512_fmadd_ps (aiv, xrv, i1);
        arv = _mm512_loadu_ps(a2r + c); aiv = _mm512_loadu_ps(a2i + c);
        r2 = _mm512_fmadd_ps(arv, xrv, r2); r2 = _mm512_fnmadd_ps(aiv, xiv, r2);
        i2 = _mm512_fmadd_ps(arv, xiv, i2); i2 = _mm512_fmadd_ps (aiv, xrv, i2);
        arv = _mm512_loadu_ps(a3r + c); aiv = _mm512_loadu_ps(a3i + c);
        r3 = _mm512_fmadd_ps(arv, xrv, r3); r3 = _mm512_fnmadd_ps(aiv, xiv, r3);
        i3 = _mm512_fmadd_ps(arv, xiv, i3); i3 = _mm512_fmadd_ps (aiv, xrv, i3);
    }
    float s0r = _mm512_reduce_add_ps(r0), s0i = _mm512_reduce_add_ps(i0);
    float s1r = _mm512_reduce_add_ps(r1), s1i = _mm512_reduce_add_ps(i1);
    float s2r = _mm512_reduce_add_ps(r2), s2i = _mm512_reduce_add_ps(i2);
    float s3r = _mm512_reduce_add_ps(r3), s3i = _mm512_reduce_add_ps(i3);
    for (; c < len; ++c)
    {
        float x_r = xr[c], x_i = xi[c];
        float ar, ai;
        ar = a0r[c]; ai = a0i[c]; s0r += ar * x_r - ai * x_i; s0i += ar * x_i + ai * x_r;
        ar = a1r[c]; ai = a1i[c]; s1r += ar * x_r - ai * x_i; s1i += ar * x_i + ai * x_r;
        ar = a2r[c]; ai = a2i[c]; s2r += ar * x_r - ai * x_i; s2i += ar * x_i + ai * x_r;
        ar = a3r[c]; ai = a3i[c]; s3r += ar * x_r - ai * x_i; s3i += ar * x_i + ai * x_r;
    }
    s[0] = s0r; s[1] = s0i; s[2] = s1r; s[3] = s1i;
    s[4] = s2r; s[5] = s2i; s[6] = s3r; s[7] = s3i;
}
#endif /* NICS_CMF_CAN_AVX512 */

static inline void cmf32_cdot_f32(
    const float * __restrict ar, const float * __restrict ai,
    const float * __restrict xr, const float * __restrict xi,
    _uint_t len, float *out_r, float *out_i, int use512)
{
    float sr = 0.0f, si = 0.0f;
    _uint_t i = 0;
#ifdef NICS_CMF_CAN_AVX512
    if (use512 && len >= 16U)
    {
        cmf32_cdot_f32_avx512(ar, ai, xr, xi, len, out_r, out_i);
        return;
    }
#else
    (void)use512;
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (len >= 8U)
    {
        __m256 accr = _mm256_setzero_ps(), acci = _mm256_setzero_ps();
        for (; i + 7U < len; i += 8U)
        {
            __m256 arv = _mm256_loadu_ps(ar + i), aiv = _mm256_loadu_ps(ai + i);
            __m256 xrv = _mm256_loadu_ps(xr + i), xiv = _mm256_loadu_ps(xi + i);
            accr = _mm256_fmadd_ps (arv, xrv, accr);
            accr = _mm256_fnmadd_ps(aiv, xiv, accr);
            acci = _mm256_fmadd_ps (arv, xiv, acci);
            acci = _mm256_fmadd_ps (aiv, xrv, acci);
        }
        float tr[8], ti[8];
        _mm256_storeu_ps(tr, accr);
        _mm256_storeu_ps(ti, acci);
        sr = ((tr[0] + tr[1]) + (tr[2] + tr[3])) + ((tr[4] + tr[5]) + (tr[6] + tr[7]));
        si = ((ti[0] + ti[1]) + (ti[2] + ti[3])) + ((ti[4] + ti[5]) + (ti[6] + ti[7]));
    }
#endif
    for (; i < len; ++i)
    {
        float a_r = ar[i], a_i = ai[i], x_r = xr[i], x_i = xi[i];
        sr += a_r * x_r - a_i * x_i;
        si += a_r * x_i + a_i * x_r;
    }
    *out_r = sr;
    *out_i = si;
}

static inline void cmf32_cdot4_f32(
    const float * __restrict a0r, const float * __restrict a0i,
    const float * __restrict a1r, const float * __restrict a1i,
    const float * __restrict a2r, const float * __restrict a2i,
    const float * __restrict a3r, const float * __restrict a3i,
    const float * __restrict xr,  const float * __restrict xi,
    _uint_t len, float s[8], int use512)
{
    float s0r = 0.0f, s0i = 0.0f, s1r = 0.0f, s1i = 0.0f;
    float s2r = 0.0f, s2i = 0.0f, s3r = 0.0f, s3i = 0.0f;
    _uint_t c = 0;
#ifdef NICS_CMF_CAN_AVX512
    if (use512 && len >= 16U)
    {
        cmf32_cdot4_f32_avx512(a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i, xr, xi, len, s);
        return;
    }
#else
    (void)use512;
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (len >= 8U)
    {
        __m256 r0 = _mm256_setzero_ps(), i0 = _mm256_setzero_ps();
        __m256 r1 = _mm256_setzero_ps(), i1 = _mm256_setzero_ps();
        __m256 r2 = _mm256_setzero_ps(), i2 = _mm256_setzero_ps();
        __m256 r3 = _mm256_setzero_ps(), i3 = _mm256_setzero_ps();
        for (; c + 7U < len; c += 8U)
        {
            __m256 xrv = _mm256_loadu_ps(xr + c), xiv = _mm256_loadu_ps(xi + c);
            __m256 arv, aiv;
            arv = _mm256_loadu_ps(a0r + c); aiv = _mm256_loadu_ps(a0i + c);
            r0 = _mm256_fmadd_ps(arv, xrv, r0); r0 = _mm256_fnmadd_ps(aiv, xiv, r0);
            i0 = _mm256_fmadd_ps(arv, xiv, i0); i0 = _mm256_fmadd_ps (aiv, xrv, i0);
            arv = _mm256_loadu_ps(a1r + c); aiv = _mm256_loadu_ps(a1i + c);
            r1 = _mm256_fmadd_ps(arv, xrv, r1); r1 = _mm256_fnmadd_ps(aiv, xiv, r1);
            i1 = _mm256_fmadd_ps(arv, xiv, i1); i1 = _mm256_fmadd_ps (aiv, xrv, i1);
            arv = _mm256_loadu_ps(a2r + c); aiv = _mm256_loadu_ps(a2i + c);
            r2 = _mm256_fmadd_ps(arv, xrv, r2); r2 = _mm256_fnmadd_ps(aiv, xiv, r2);
            i2 = _mm256_fmadd_ps(arv, xiv, i2); i2 = _mm256_fmadd_ps (aiv, xrv, i2);
            arv = _mm256_loadu_ps(a3r + c); aiv = _mm256_loadu_ps(a3i + c);
            r3 = _mm256_fmadd_ps(arv, xrv, r3); r3 = _mm256_fnmadd_ps(aiv, xiv, r3);
            i3 = _mm256_fmadd_ps(arv, xiv, i3); i3 = _mm256_fmadd_ps (aiv, xrv, i3);
        }
        float t[8];
        _mm256_storeu_ps(t, r0); s0r = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, i0); s0i = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, r1); s1r = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, i1); s1i = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, r2); s2r = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, i2); s2i = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, r3); s3r = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
        _mm256_storeu_ps(t, i3); s3i = ((t[0]+t[1])+(t[2]+t[3]))+((t[4]+t[5])+(t[6]+t[7]));
    }
#endif
    for (; c < len; ++c)
    {
        float x_r = xr[c], x_i = xi[c];
        float ar, ai;
        ar = a0r[c]; ai = a0i[c]; s0r += ar * x_r - ai * x_i; s0i += ar * x_i + ai * x_r;
        ar = a1r[c]; ai = a1i[c]; s1r += ar * x_r - ai * x_i; s1i += ar * x_i + ai * x_r;
        ar = a2r[c]; ai = a2i[c]; s2r += ar * x_r - ai * x_i; s2i += ar * x_i + ai * x_r;
        ar = a3r[c]; ai = a3i[c]; s3r += ar * x_r - ai * x_i; s3i += ar * x_i + ai * x_r;
    }
    s[0] = s0r; s[1] = s0i; s[2] = s1r; s[3] = s1i;
    s[4] = s2r; s[5] = s2i; s[6] = s3r; s[7] = s3i;
}

static void cmf32_cgemm_sub(
    float * __restrict Cr, float * __restrict Ci, size_t ldc,
    const float * __restrict Ar, const float * __restrict Ai, size_t lda,
    const float * __restrict Br, const float * __restrict Bi, size_t ldb,
    _uint_t i0, _uint_t i1, _uint_t j0, _uint_t j1, _uint_t klen)
{
    if (i0 >= i1 || j0 >= j1 || klen == 0U) return;
#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f())
    {
        cmf32_cgemm_sub_avx512(Cr, Ci, ldc, Ar, Ai, lda, Br, Bi, ldb, i0, i1, j0, j1, klen);
        return;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    for (_uint_t i = i0; i + 3U < i1; i += 4U)
    {
        const float *a0r = Ar + (size_t)i * lda, *a0i = Ai + (size_t)i * lda;
        const float *a1r = a0r + lda, *a1i = a0i + lda;
        const float *a2r = a1r + lda, *a2i = a1i + lda;
        const float *a3r = a2r + lda, *a3i = a2i + lda;
        _uint_t j = j0;
        for (; j + 15U < j1; j += 16U)
        {
            float *c0r = Cr + (size_t)i * ldc + j, *c0i = Ci + (size_t)i * ldc + j;
            float *c1r = c0r + ldc, *c1i = c0i + ldc;
            float *c2r = c1r + ldc, *c2i = c1i + ldc;
            float *c3r = c2r + ldc, *c3i = c2i + ldc;
            __m256 r00 = _mm256_loadu_ps(c0r), r01 = _mm256_loadu_ps(c0r + 8);
            __m256 i00 = _mm256_loadu_ps(c0i), i01 = _mm256_loadu_ps(c0i + 8);
            __m256 r10 = _mm256_loadu_ps(c1r), r11 = _mm256_loadu_ps(c1r + 8);
            __m256 i10 = _mm256_loadu_ps(c1i), i11 = _mm256_loadu_ps(c1i + 8);
            __m256 r20 = _mm256_loadu_ps(c2r), r21 = _mm256_loadu_ps(c2r + 8);
            __m256 i20 = _mm256_loadu_ps(c2i), i21 = _mm256_loadu_ps(c2i + 8);
            __m256 r30 = _mm256_loadu_ps(c3r), r31 = _mm256_loadu_ps(c3r + 8);
            __m256 i30 = _mm256_loadu_ps(c3i), i31 = _mm256_loadu_ps(c3i + 8);
            for (_uint_t k = 0; k < klen; ++k)
            {
                __m256 br0 = _mm256_loadu_ps(Br + (size_t)k * ldb + j);
                __m256 br1 = _mm256_loadu_ps(Br + (size_t)k * ldb + j + 8);
                __m256 bi0 = _mm256_loadu_ps(Bi + (size_t)k * ldb + j);
                __m256 bi1 = _mm256_loadu_ps(Bi + (size_t)k * ldb + j + 8);
                __m256 ar, ai;
                ar = _mm256_set1_ps(a0r[k]); ai = _mm256_set1_ps(a0i[k]);
                r00 = _mm256_fnmadd_ps(ar, br0, r00); r00 = _mm256_fmadd_ps (ai, bi0, r00);
                i00 = _mm256_fnmadd_ps(ar, bi0, i00); i00 = _mm256_fnmadd_ps(ai, br0, i00);
                r01 = _mm256_fnmadd_ps(ar, br1, r01); r01 = _mm256_fmadd_ps (ai, bi1, r01);
                i01 = _mm256_fnmadd_ps(ar, bi1, i01); i01 = _mm256_fnmadd_ps(ai, br1, i01);
                ar = _mm256_set1_ps(a1r[k]); ai = _mm256_set1_ps(a1i[k]);
                r10 = _mm256_fnmadd_ps(ar, br0, r10); r10 = _mm256_fmadd_ps (ai, bi0, r10);
                i10 = _mm256_fnmadd_ps(ar, bi0, i10); i10 = _mm256_fnmadd_ps(ai, br0, i10);
                r11 = _mm256_fnmadd_ps(ar, br1, r11); r11 = _mm256_fmadd_ps (ai, bi1, r11);
                i11 = _mm256_fnmadd_ps(ar, bi1, i11); i11 = _mm256_fnmadd_ps(ai, br1, i11);
                ar = _mm256_set1_ps(a2r[k]); ai = _mm256_set1_ps(a2i[k]);
                r20 = _mm256_fnmadd_ps(ar, br0, r20); r20 = _mm256_fmadd_ps (ai, bi0, r20);
                i20 = _mm256_fnmadd_ps(ar, bi0, i20); i20 = _mm256_fnmadd_ps(ai, br0, i20);
                r21 = _mm256_fnmadd_ps(ar, br1, r21); r21 = _mm256_fmadd_ps (ai, bi1, r21);
                i21 = _mm256_fnmadd_ps(ar, bi1, i21); i21 = _mm256_fnmadd_ps(ai, br1, i21);
                ar = _mm256_set1_ps(a3r[k]); ai = _mm256_set1_ps(a3i[k]);
                r30 = _mm256_fnmadd_ps(ar, br0, r30); r30 = _mm256_fmadd_ps (ai, bi0, r30);
                i30 = _mm256_fnmadd_ps(ar, bi0, i30); i30 = _mm256_fnmadd_ps(ai, br0, i30);
                r31 = _mm256_fnmadd_ps(ar, br1, r31); r31 = _mm256_fmadd_ps (ai, bi1, r31);
                i31 = _mm256_fnmadd_ps(ar, bi1, i31); i31 = _mm256_fnmadd_ps(ai, br1, i31);
            }
            _mm256_storeu_ps(c0r, r00); _mm256_storeu_ps(c0r + 8, r01);
            _mm256_storeu_ps(c0i, i00); _mm256_storeu_ps(c0i + 8, i01);
            _mm256_storeu_ps(c1r, r10); _mm256_storeu_ps(c1r + 8, r11);
            _mm256_storeu_ps(c1i, i10); _mm256_storeu_ps(c1i + 8, i11);
            _mm256_storeu_ps(c2r, r20); _mm256_storeu_ps(c2r + 8, r21);
            _mm256_storeu_ps(c2i, i20); _mm256_storeu_ps(c2i + 8, i21);
            _mm256_storeu_ps(c3r, r30); _mm256_storeu_ps(c3r + 8, r31);
            _mm256_storeu_ps(c3i, i30); _mm256_storeu_ps(c3i + 8, i31);
        }
        for (; j < j1; ++j)
        {
            for (_uint_t r = 0; r < 4U; ++r)
            {
                float rr = Cr[(size_t)(i + r) * ldc + j], ii = Ci[(size_t)(i + r) * ldc + j];
                for (_uint_t k = 0; k < klen; ++k)
                {
                    float ar = Ar[(size_t)(i + r) * lda + k], ai = Ai[(size_t)(i + r) * lda + k];
                    float br = Br[(size_t)k * ldb + j], bi = Bi[(size_t)k * ldb + j];
                    rr -= (ar * br - ai * bi); ii -= (ar * bi + ai * br);
                }
                Cr[(size_t)(i + r) * ldc + j] = rr; Ci[(size_t)(i + r) * ldc + j] = ii;
            }
        }
    }
    for (_uint_t i = i0 + ((i1 - i0) & ~(_uint_t)3U); i < i1; ++i)
    {
        for (_uint_t j = j0; j < j1; ++j)
        {
            float rr = Cr[(size_t)i * ldc + j], ii = Ci[(size_t)i * ldc + j];
            for (_uint_t k = 0; k < klen; ++k)
            {
                float ar = Ar[(size_t)i * lda + k], ai = Ai[(size_t)i * lda + k];
                float br = Br[(size_t)k * ldb + j], bi = Bi[(size_t)k * ldb + j];
                rr -= (ar * br - ai * bi); ii -= (ar * bi + ai * br);
            }
            Cr[(size_t)i * ldc + j] = rr; Ci[(size_t)i * ldc + j] = ii;
        }
    }
#else
    for (_uint_t i = i0; i < i1; ++i)
    {
        for (_uint_t j = j0; j < j1; ++j)
        {
            float rr = Cr[(size_t)i * ldc + j], ii = Ci[(size_t)i * ldc + j];
            for (_uint_t k = 0; k < klen; ++k)
            {
                float ar = Ar[(size_t)i * lda + k], ai = Ai[(size_t)i * lda + k];
                float br = Br[(size_t)k * ldb + j], bi = Bi[(size_t)k * ldb + j];
                rr -= (ar * br - ai * bi); ii -= (ar * bi + ai * br);
            }
            Cr[(size_t)i * ldc + j] = rr; Ci[(size_t)i * ldc + j] = ii;
        }
    }
#endif
}

static void cmf32_ctrsm_u(
    float * __restrict Fr, float * __restrict Fi, size_t ld,
    _uint_t k0, _uint_t kb, _uint_t c0, _uint_t c1)
{
    if (kb == 0U || c0 >= c1) return;
#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f())
    {
        cmf32_ctrsm_u_avx512(Fr, Fi, ld, k0, kb, c0, c1);
        return;
    }
#endif
    for (_uint_t kk = 0; kk < kb; ++kk)
    {
        _uint_t k = k0 + kk;
        const float *urk = Fr + (size_t)k * ld, *uik = Fi + (size_t)k * ld;
        for (_uint_t r = k + 1U; r < k0 + kb; ++r)
        {
            float *mr = Fr + (size_t)r * ld, *mi = Fi + (size_t)r * ld;
            float lr = mr[k], li = mi[k];
            if (lr == 0.0f && li == 0.0f) continue;
            for (_uint_t c = c0; c < c1; ++c)
            {
                float ur = urk[c], ui = uik[c];
                mr[c] -= (lr * ur - li * ui);
                mi[c] -= (lr * ui + li * ur);
            }
        }
    }
}

static void cmf32_zlaswp_cols(
    float *Fr, float *Fi, size_t ld,
    const _uint_t *piv_loc, _uint_t k0, _uint_t k1, _uint_t c0, _uint_t c1)
{
    if (!piv_loc || c0 >= c1) return;
    _uint_t len = c1 - c0;
    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t pr = piv_loc[k];
        if (pr == k) continue;
        float *rkr = Fr + (size_t)k * ld + c0, *rki = Fi + (size_t)k * ld + c0;
        float *rpr = Fr + (size_t)pr * ld + c0, *rpi = Fi + (size_t)pr * ld + c0;
        for (_uint_t j = 0; j < len; ++j)
        {
            float tr = rkr[j]; rkr[j] = rpr[j]; rpr[j] = tr;
            float ti = rki[j]; rki[j] = rpi[j]; rpi[j] = ti;
        }
    }
}

static void cmf32_extend_add(
    float * __restrict Fr, float * __restrict Fi, size_t f_ld,
    const float * __restrict CBr, const float * __restrict CBi, size_t cb_ld,
    const _uint_t * __restrict rel, _uint_t m)
{
    for (_uint_t i = 0; i < m; ++i)
    {
        size_t frow = (size_t)rel[i] * f_ld;
        float * __restrict dr = Fr + frow;
        float * __restrict di = Fi + frow;
        const float * __restrict sr = CBr + (size_t)i * cb_ld;
        const float * __restrict si = CBi + (size_t)i * cb_ld;
        _uint_t j = 0;
        for (; j + 3U < m; j += 4U)
        {
            _uint_t c0 = rel[j], c1 = rel[j + 1U], c2 = rel[j + 2U], c3 = rel[j + 3U];
            dr[c0] += sr[j];      di[c0] += si[j];
            dr[c1] += sr[j + 1U]; di[c1] += si[j + 1U];
            dr[c2] += sr[j + 2U]; di[c2] += si[j + 2U];
            dr[c3] += sr[j + 3U]; di[c3] += si[j + 3U];
        }
        for (; j < m; ++j)
        {
            _uint_t c = rel[j];
            dr[c] += sr[j];
            di[c] += si[j];
        }
    }
}

static void cmf32_cb_req(const NicsCMFPlan *p, _uint_t s, size_t cur_top, size_t *max_top)
{
    const NicsCMFSN *sn = &p->sns[s];
    size_t child_top = cur_top;
    for (_uint_t ci = 0; ci < sn->n_child; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        cmf32_cb_req(p, c, child_top, max_top);
        if (p->sns[c].m > 0 && !p->sns[c].f32_spine_cb)
            child_top += 2U * (size_t)p->sns[c].m * (size_t)p->sns[c].f32_cb_ld;
    }
    if (sn->m > 0 && sn->parent != NICS_EMPTY && !sn->f32_spine_cb)
    {
        size_t need = cur_top + 2U * (size_t)sn->m * (size_t)sn->f32_cb_ld;
        if (need > *max_top) *max_top = need;
    }
    if (child_top > *max_top) *max_top = child_top;
}

static int cmf32_ensure_plan(NicsLUContext *ctx, NicsCMFPlan *p)
{
    _uint_t s, n = p->n;
    size_t tot_u = 0, tot_l = 0, max_cb = 0, max_fd = 0;
    size_t bnz = ctx->b_ap ? (size_t)ctx->b_ap[n] : 0;

    if (p->f32_ready) return NICS_OK;

    for (s = 0; s < p->nsn; ++s)
    {
        NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m;
        sn->f32_f_ld  = cmf32_pad16(bs + m);
        sn->f32_u_ld  = bs + m;
        sn->f32_l_ld  = bs;
        sn->f32_cb_ld = cmf32_pad16(m);
        tot_u += (2U * (size_t)bs * (size_t)sn->f32_u_ld + 15U) & ~(size_t)15U;
        tot_l += (2U * (size_t)(bs + m) * (size_t)sn->f32_l_ld + 15U) & ~(size_t)15U;
    }

    {
        void *pu = NULL, *pl = NULL;
        if (posix_memalign(&pu, 64, (tot_u ? tot_u : 16U) * sizeof(float)) != 0) return NICS_ERR_OOM;
        if (posix_memalign(&pl, 64, (tot_l ? tot_l : 16U) * sizeof(float)) != 0) { free(pu); return NICS_ERR_OOM; }
        p->f32_u_pool = (float *)pu;
        p->f32_l_pool = (float *)pl;
    }

    tot_u = 0; tot_l = 0;
    for (s = 0; s < p->nsn; ++s)
    {
        NicsCMFSN *sn = &p->sns[s];
        sn->f32_u_data = p->f32_u_pool + tot_u;
        sn->f32_l_data = p->f32_l_pool + tot_l;
        tot_u += (2U * (size_t)sn->bs * (size_t)sn->f32_u_ld + 15U) & ~(size_t)15U;
        tot_l += (2U * (size_t)(sn->bs + sn->m) * (size_t)sn->f32_l_ld + 15U) & ~(size_t)15U;
    }

    for (s = 0; s < p->n_subtrees; ++s)
    {
        NicsCMFSN *sn = &p->sns[p->subtrees[s]];
        if (sn->m > 0 && sn->parent != NICS_EMPTY)
        {
            void *pc = NULL;
            size_t csz = 2U * (size_t)sn->m * (size_t)sn->f32_cb_ld * sizeof(float);
            if (posix_memalign(&pc, 64, csz) != 0) return NICS_ERR_OOM;
            sn->f32_spine_cb = (float *)pc;
        }
    }
    for (s = 0; s < p->n_spine; ++s)
    {
        NicsCMFSN *sn = &p->sns[p->spine_list[s]];
        if (sn->m > 0 && sn->parent != NICS_EMPTY)
        {
            void *pc = NULL;
            size_t csz = 2U * (size_t)sn->m * (size_t)sn->f32_cb_ld * sizeof(float);
            if (posix_memalign(&pc, 64, csz) != 0) return NICS_ERR_OOM;
            sn->f32_spine_cb = (float *)pc;
        }
    }

    for (s = 0; s < p->n_subtrees; ++s)
        cmf32_cb_req(p, p->subtrees[s], 0, &max_cb);
    for (s = 0; s < p->nsn; ++s)
    {
        size_t dim = (size_t)p->sns[s].bs + (size_t)p->sns[s].m;
        size_t plane = dim * (size_t)p->sns[s].f32_f_ld;
        if (2U * plane > max_fd) max_fd = 2U * plane;
    }
    p->f32_max_sub_cb  = max_cb + 64U;
    p->f32_max_front_d = max_fd + 64U;

    if (p->n_spine > 0)
    {
        void *pm = NULL;
        if (posix_memalign(&pm, 64, p->f32_max_front_d * sizeof(float)) != 0) return NICS_ERR_OOM;
        p->f32_spine_M = (float *)pm;
        if (p->n_spine_teams == 2 && p->spine_M2 != NULL)
        {
            void *pm2 = NULL;
            if (posix_memalign(&pm2, 64, p->f32_max_front_d * sizeof(float)) == 0)
                p->f32_spine_M2 = (float *)pm2;
        }
    }

    p->f32_cb_stacks  = (float **)calloc((size_t)p->n_workers, sizeof(float *));
    p->f32_cb_caps    = (size_t *)calloc((size_t)p->n_workers, sizeof(size_t));
    p->f32_front_bufs = (float **)calloc((size_t)p->n_workers, sizeof(float *));
    p->f32_front_caps = (size_t *)calloc((size_t)p->n_workers, sizeof(size_t));
    p->f32_diag_inv   = (float *)malloc(2U * (size_t)n * sizeof(float));
    p->f32_dscale_r   = (double *)malloc((size_t)n * sizeof(double));
    p->f32_dscale_c   = (double *)malloc((size_t)n * sizeof(double));
    p->f32_b_scale    = (float *)malloc((bnz ? bnz : 1U) * sizeof(float));
    p->f32_solve_yr   = (float *)malloc((size_t)n * sizeof(float));
    p->f32_solve_yi   = (float *)malloc((size_t)n * sizeof(float));
    p->f32_solve_tmpr = (float *)malloc((size_t)(p->max_m ? p->max_m : 1U) * sizeof(float));
    p->f32_solve_tmpi = (float *)malloc((size_t)(p->max_m ? p->max_m : 1U) * sizeof(float));
    p->f32_sp_updr    = (float **)calloc((size_t)p->n_workers, sizeof(float *));
    p->f32_sp_updi    = (float **)calloc((size_t)p->n_workers, sizeof(float *));
    p->f32_ir_r       = (double *)malloc(2U * (size_t)n * sizeof(double));
    p->f32_ir_dx      = (double *)malloc(2U * (size_t)n * sizeof(double));
    p->f32_bnz        = bnz;

    if (!p->f32_cb_stacks || !p->f32_cb_caps || !p->f32_front_bufs || !p->f32_front_caps ||
        !p->f32_diag_inv || !p->f32_dscale_r || !p->f32_dscale_c || !p->f32_b_scale ||
        !p->f32_solve_yr || !p->f32_solve_yi || !p->f32_solve_tmpr || !p->f32_solve_tmpi ||
        !p->f32_sp_updr || !p->f32_sp_updi || !p->f32_ir_r || !p->f32_ir_dx)
        return NICS_ERR_OOM;

    p->f32_ready = 1;
    return NICS_OK;
}

static int cmf32_ensure_worker(NicsCMFPlan *p, int tid, size_t need_cb, size_t need_f)
{
    if (need_cb > p->f32_cb_caps[tid])
    {
        void *np = NULL;
        free(p->f32_cb_stacks[tid]);
        if (posix_memalign(&np, 64, need_cb * sizeof(float)) != 0)
        { p->f32_cb_stacks[tid] = NULL; p->f32_cb_caps[tid] = 0; return NICS_ERR_OOM; }
        p->f32_cb_stacks[tid] = (float *)np;
        p->f32_cb_caps[tid] = need_cb;
    }
    if (need_f > p->f32_front_caps[tid])
    {
        void *np = NULL;
        free(p->f32_front_bufs[tid]);
        if (posix_memalign(&np, 64, need_f * sizeof(float)) != 0)
        { p->f32_front_bufs[tid] = NULL; p->f32_front_caps[tid] = 0; return NICS_ERR_OOM; }
        p->f32_front_bufs[tid] = (float *)np;
        p->f32_front_caps[tid] = need_f;
    }
    return NICS_OK;
}

static int cmf32_compute_equil_scale(NicsCMFPlan *p, const double *ax)
{
    _uint_t n = p->n, s, k;
    double *dr = p->f32_dscale_r;
    double *dc = p->f32_dscale_c;
    double *rmax = (double *)calloc((size_t)n, sizeof(double));
    double *cmax = (double *)calloc((size_t)n, sizeof(double));
    if (!rmax || !cmax) { free(rmax); free(cmax); return NICS_ERR_OOM; }

    /* Pass 1: row maxima over (b_scale * ax) */
    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t sc_e = sn->sc_off + sn->sc_cnt;
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            _uint_t lr = p->b_r[q];
            _uint_t gr = (lr < sn->bs) ? (sn->s0 + lr) : sn->cols[lr - sn->bs];
            size_t mp = p->b_mp[q];
            double bsq = p->b_scale ? p->b_scale[q] : 1.0;
            double vr = bsq * ax[2U * mp];
            double vi = bsq * ax[2U * mp + 1U];
            if (!isfinite(vr) || !isfinite(vi)) { free(rmax); free(cmax); return NICS_ERR_ABNORMAL_VAL; }
            double av = nics_cabs(vr, vi);
            if (av > rmax[gr]) rmax[gr] = av;
        }
    }
    for (k = 0; k < n; ++k)
    {
        if (rmax[k] > 0.0)
        {
            int e = 0;
            (void)frexp(rmax[k], &e);
            int se = -e;
            if (se < -60) se = -60;
            if (se >  60) se =  60;
            dr[k] = ldexp(1.0, se);
        }
        else dr[k] = 1.0;
    }

    /* Pass 2: column maxima over (dr * b_scale * ax) */
    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t sc_e = sn->sc_off + sn->sc_cnt;
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            _uint_t lr = p->b_r[q], lc = p->b_c[q];
            _uint_t gr = (lr < sn->bs) ? (sn->s0 + lr) : sn->cols[lr - sn->bs];
            _uint_t gc = (lc < sn->bs) ? (sn->s0 + lc) : sn->cols[lc - sn->bs];
            size_t mp = p->b_mp[q];
            double bsq = (p->b_scale ? p->b_scale[q] : 1.0) * dr[gr];
            double av = nics_cabs(bsq * ax[2U * mp], bsq * ax[2U * mp + 1U]);
            if (av > cmax[gc]) cmax[gc] = av;
        }
    }
    for (k = 0; k < n; ++k)
    {
        if (cmax[k] > 0.0)
        {
            int e = 0;
            (void)frexp(cmax[k], &e);
            int se = -e;
            if (se < -60) se = -60;
            if (se >  60) se =  60;
            dc[k] = ldexp(1.0, se);
        }
        else dc[k] = 1.0;
    }

    free(rmax);
    free(cmax);

    /* Populate combined FP32 scatter scale and guard input range */
    for (s = 0; s < p->nsn; ++s)
    {
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t sc_e = sn->sc_off + sn->sc_cnt;
        for (_uint_t q = sn->sc_off; q < sc_e; ++q)
        {
            _uint_t lr = p->b_r[q], lc = p->b_c[q];
            _uint_t gr = (lr < sn->bs) ? (sn->s0 + lr) : sn->cols[lr - sn->bs];
            _uint_t gc = (lc < sn->bs) ? (sn->s0 + lc) : sn->cols[lc - sn->bs];
            double sc = (p->b_scale ? p->b_scale[q] : 1.0) * dr[gr] * dc[gc];
            float scf = (float)sc;
            size_t mp = p->b_mp[q];
            float vr = (float)(sc * ax[2U * mp]);
            float vi = (float)(sc * ax[2U * mp + 1U]);
            if (!isfinite(scf) || !isfinite(vr) || !isfinite(vi) ||
                fabsf(vr) > 1e18f || fabsf(vi) > 1e18f)
                return NICS_ERR_NUM_SINGULAR;
            p->f32_b_scale[q] = scf;
        }
    }
    return NICS_OK;
}

static void cmf32_scatter_and_assemble(
    const NicsCMFPlan *p, const NicsCMFSN *sn,
    float *Fr, float *Fi, const double *ax,
    float *const *child_cbs)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f32_f_ld;
    size_t plane = (size_t)F * (size_t)ld;
    _uint_t ci, sc_e = sn->sc_off + sn->sc_cnt;

    memset(Fr, 0, plane * sizeof(float));
    memset(Fi, 0, plane * sizeof(float));

    for (_uint_t q = sn->sc_off; q < sc_e; ++q)
    {
        size_t pos = (size_t)p->b_r[q] * ld + p->b_c[q];
        size_t mp = p->b_mp[q];
        float s = p->f32_b_scale[q];
        Fr[pos] = s * (float)ax[2U * mp];
        Fi[pos] = s * (float)ax[2U * mp + 1U];
    }

    for (ci = 0; ci < sn->n_child; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        const NicsCMFSN *ch = &p->sns[c];
        if (ch->m == 0U) continue;
        const float *CBr = child_cbs[ci];
        const float *CBi = CBr + (size_t)ch->m * (size_t)ch->f32_cb_ld;
        cmf32_extend_add(Fr, Fi, ld, CBr, CBi, ch->f32_cb_ld, p->rel_pos + ch->rel_off, ch->m);
    }
}

#ifdef NICS_CMF_CAN_AVX512
__attribute__((target("avx512f,fma")))
static int cmf32_factor_panel_cols_avx512(
    NicsLUContext *ctx, NicsCMFPlan *p, const NicsCMFSN *sn,
    float *Fr, float *Fi, _uint_t k0, _uint_t k1,
    _uint_t *piv_loc, int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, F = bs + sn->m, ld = sn->f32_f_ld;
    float *diag_inv = p->f32_diag_inv;

    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = k;
        float pabs2f = Fr[(size_t)k * ld + k] * Fr[(size_t)k * ld + k]
                     + Fi[(size_t)k * ld + k] * Fi[(size_t)k * ld + k];
        if (piv_loc && k + 1U < bs)
        {
            for (_uint_t r = k + 1U; r < bs; ++r)
            {
                float vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
                float a2 = vr * vr + vi * vi;
                if (a2 > pabs2f) { pabs2f = a2; piv_r = r; }
            }
            piv_loc[k] = piv_r;
            if (piv_r != k)
            {
                float *rkr = Fr + (size_t)k * ld, *rki = Fi + (size_t)k * ld;
                float *rpr = Fr + (size_t)piv_r * ld, *rpi = Fi + (size_t)piv_r * ld;
                for (_uint_t c = k0; c < k1; ++c)
                {
                    float tr = rkr[c]; rkr[c] = rpr[c]; rpr[c] = tr;
                    float ti = rki[c]; rki[c] = rpi[c]; rpi[c] = ti;
                }
            }
        }
        else if (piv_loc) piv_loc[k] = k;

        const float * __restrict frk = Fr + (size_t)k * ld;
        const float * __restrict fik = Fi + (size_t)k * ld;
        double pr = (double)frk[k], pi = (double)fik[k];
        double pabs2 = pr * pr + pi * pi;
        if (!isfinite(pr) || !isfinite(pi) || !isfinite(pabs2) || pabs2 == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }

        double inv_r = pr / pabs2, inv_i = -pi / pabs2;
        float inv_rf = (float)inv_r, inv_if = (float)inv_i;
        if (!isfinite(inv_rf) || !isfinite(inv_if))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        diag_inv[2U * (sn->s0 + k)]      = inv_rf;
        diag_inv[2U * (sn->s0 + k) + 1U] = inv_if;

        _uint_t c0 = k + 1U;
        _uint_t rem = (k1 > c0) ? (k1 - c0) : 0U;
        if (rem == 0U)
        {
            for (_uint_t r = c0; r < F; ++r)
            {
                float *mr = Fr + (size_t)r * ld, *mi = Fi + (size_t)r * ld;
                double vr = (double)mr[k], vi = (double)mi[k];
                float lr = (float)(vr * inv_r - vi * inv_i);
                float li = (float)(vr * inv_i + vi * inv_r);
                if (!isfinite(lr) || !isfinite(li) ||
                    (check_stab && r >= bs && (lr * lr + li * li) > 1e8f))
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
            }
        }
        else if (rem <= 16U)
        {
            __mmask16 mk = (__mmask16)((rem == 16U) ? 0xFFFFU : ((1U << rem) - 1U));
            __m512 ur0 = _mm512_maskz_loadu_ps(mk, frk + c0);
            __m512 ui0 = _mm512_maskz_loadu_ps(mk, fik + c0);
            for (_uint_t r = c0; r < F; ++r)
            {
                float * __restrict mr = Fr + (size_t)r * ld;
                float * __restrict mi = Fi + (size_t)r * ld;
                double vr = (double)mr[k], vi = (double)mi[k];
                float lr = (float)(vr * inv_r - vi * inv_i);
                float li = (float)(vr * inv_i + vi * inv_r);
                if (!isfinite(lr) || !isfinite(li) ||
                    (check_stab && r >= bs && (lr * lr + li * li) > 1e8f))
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
                if (lr != 0.0f || li != 0.0f)
                {
                    __m512 lrv = _mm512_set1_ps(lr), liv = _mm512_set1_ps(li);
                    __m512 tr0 = _mm512_maskz_loadu_ps(mk, mr + c0);
                    __m512 ti0 = _mm512_maskz_loadu_ps(mk, mi + c0);
                    tr0 = _mm512_fnmadd_ps(lrv, ur0, tr0); tr0 = _mm512_fmadd_ps (liv, ui0, tr0);
                    ti0 = _mm512_fnmadd_ps(lrv, ui0, ti0); ti0 = _mm512_fnmadd_ps(liv, ur0, ti0);
                    _mm512_mask_storeu_ps(mr + c0, mk, tr0);
                    _mm512_mask_storeu_ps(mi + c0, mk, ti0);
                }
            }
        }
        else
        {
            _uint_t r1 = rem - 16U;
            __mmask16 mk1 = (__mmask16)((r1 >= 16U) ? 0xFFFFU : ((1U << r1) - 1U));
            __m512 ur0 = _mm512_loadu_ps(frk + c0), ui0 = _mm512_loadu_ps(fik + c0);
            __m512 ur1 = _mm512_maskz_loadu_ps(mk1, frk + c0 + 16U);
            __m512 ui1 = _mm512_maskz_loadu_ps(mk1, fik + c0 + 16U);
            for (_uint_t r = c0; r < F; ++r)
            {
                float * __restrict mr = Fr + (size_t)r * ld;
                float * __restrict mi = Fi + (size_t)r * ld;
                double vr = (double)mr[k], vi = (double)mi[k];
                float lr = (float)(vr * inv_r - vi * inv_i);
                float li = (float)(vr * inv_i + vi * inv_r);
                if (!isfinite(lr) || !isfinite(li) ||
                    (check_stab && r >= bs && (lr * lr + li * li) > 1e8f))
                { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
                mr[k] = lr; mi[k] = li;
                if (lr != 0.0f || li != 0.0f)
                {
                    __m512 lrv = _mm512_set1_ps(lr), liv = _mm512_set1_ps(li);
                    __m512 tr0 = _mm512_loadu_ps(mr + c0), ti0 = _mm512_loadu_ps(mi + c0);
                    __m512 tr1 = _mm512_maskz_loadu_ps(mk1, mr + c0 + 16U);
                    __m512 ti1 = _mm512_maskz_loadu_ps(mk1, mi + c0 + 16U);
                    tr0 = _mm512_fnmadd_ps(lrv, ur0, tr0); tr0 = _mm512_fmadd_ps (liv, ui0, tr0);
                    ti0 = _mm512_fnmadd_ps(lrv, ui0, ti0); ti0 = _mm512_fnmadd_ps(liv, ur0, ti0);
                    tr1 = _mm512_fnmadd_ps(lrv, ur1, tr1); tr1 = _mm512_fmadd_ps (liv, ui1, tr1);
                    ti1 = _mm512_fnmadd_ps(lrv, ui1, ti1); ti1 = _mm512_fnmadd_ps(liv, ur1, ti1);
                    _mm512_storeu_ps(mr + c0, tr0); _mm512_storeu_ps(mi + c0, ti0);
                    _mm512_mask_storeu_ps(mr + c0 + 16U, mk1, tr1);
                    _mm512_mask_storeu_ps(mi + c0 + 16U, mk1, ti1);
                }
            }
        }
    }
    return NICS_OK;
}
#endif

static int cmf32_factor_panel_cols(
    NicsLUContext *ctx, NicsCMFPlan *p, const NicsCMFSN *sn,
    float *Fr, float *Fi, _uint_t k0, _uint_t k1,
    _uint_t *piv_loc, int check_stab, _uint_t *sing_row)
{
#ifdef NICS_CMF_CAN_AVX512
    if (cmf_use_avx512f() && (k1 - k0) <= 32U)
        return cmf32_factor_panel_cols_avx512(ctx, p, sn, Fr, Fi, k0, k1, piv_loc, check_stab, sing_row);
#endif
    _uint_t bs = sn->bs, F = bs + sn->m, ld = sn->f32_f_ld;
    float *diag_inv = p->f32_diag_inv;

    for (_uint_t k = k0; k < k1; ++k)
    {
        _uint_t piv_r = k;
        float pabs2f = Fr[(size_t)k * ld + k] * Fr[(size_t)k * ld + k]
                     + Fi[(size_t)k * ld + k] * Fi[(size_t)k * ld + k];
        if (piv_loc && k + 1U < bs)
        {
            for (_uint_t r = k + 1U; r < bs; ++r)
            {
                float vr = Fr[(size_t)r * ld + k], vi = Fi[(size_t)r * ld + k];
                float a2 = vr * vr + vi * vi;
                if (a2 > pabs2f) { pabs2f = a2; piv_r = r; }
            }
            piv_loc[k] = piv_r;
            if (piv_r != k)
            {
                float *rkr = Fr + (size_t)k * ld, *rki = Fi + (size_t)k * ld;
                float *rpr = Fr + (size_t)piv_r * ld, *rpi = Fi + (size_t)piv_r * ld;
                for (_uint_t c = k0; c < k1; ++c)
                {
                    float tr = rkr[c]; rkr[c] = rpr[c]; rpr[c] = tr;
                    float ti = rki[c]; rki[c] = rpi[c]; rpi[c] = ti;
                }
            }
        }
        else if (piv_loc) piv_loc[k] = k;

        const float *frk = Fr + (size_t)k * ld, *fik = Fi + (size_t)k * ld;
        double pr = (double)frk[k], pi = (double)fik[k];
        double pabs2 = pr * pr + pi * pi;
        if (!isfinite(pr) || !isfinite(pi) || !isfinite(pabs2) || pabs2 == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }

        double inv_r = pr / pabs2, inv_i = -pi / pabs2;
        float inv_rf = (float)inv_r, inv_if = (float)inv_i;
        if (!isfinite(inv_rf) || !isfinite(inv_if))
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        diag_inv[2U * (sn->s0 + k)]      = inv_rf;
        diag_inv[2U * (sn->s0 + k) + 1U] = inv_if;

        for (_uint_t r = k + 1U; r < F; ++r)
        {
            float *mr = Fr + (size_t)r * ld, *mi = Fi + (size_t)r * ld;
            double vr = (double)mr[k], vi = (double)mi[k];
            float lr = (float)(vr * inv_r - vi * inv_i);
            float li = (float)(vr * inv_i + vi * inv_r);
            if (!isfinite(lr) || !isfinite(li) ||
                (check_stab && r >= bs && (lr * lr + li * li) > 1e8f))
            { *sing_row = ctx->row_perm[sn->s0 + r]; return NICS_ERR_NUM_SINGULAR; }
            mr[k] = lr; mi[k] = li;
            if (lr != 0.0f || li != 0.0f)
            {
                for (_uint_t c = k + 1U; c < k1; ++c)
                {
                    float ur = frk[c], ui = fik[c];
                    mr[c] -= (lr * ur - li * ui);
                    mi[c] -= (lr * ui + li * ur);
                }
            }
        }
    }
    return NICS_OK;
}

static int cmf32_check_u_row_stab(
    NicsLUContext *ctx, const NicsCMFSN *sn,
    const float *Fr, const float *Fi, _uint_t k0, _uint_t k1, _uint_t *sing_row)
{
    _uint_t F = sn->bs + sn->m, ld = sn->f32_f_ld;
    for (_uint_t k = k0; k < k1; ++k)
    {
        const float *frk = Fr + (size_t)k * ld, *fik = Fi + (size_t)k * ld;
        double pr = (double)frk[k], pi = (double)fik[k];
        double pabs2 = pr * pr + pi * pi;
        if (!isfinite(pabs2) || pabs2 == 0.0)
        { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        double thr2 = pabs2 * 1e12;
        for (_uint_t c = k + 1U; c < F; ++c)
        {
            double vr = (double)frk[c], vi = (double)fik[c];
            double av2 = vr * vr + vi * vi;
            if (!isfinite(av2) || av2 > thr2)
            { *sing_row = ctx->row_perm[sn->s0 + k]; return NICS_ERR_NUM_SINGULAR; }
        }
    }
    return NICS_OK;
}

static void cmf32_extract_factors_and_cb(
    const NicsCMFSN *sn, const float *Fr, const float *Fi, float *cb_out)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f32_f_ld;
    size_t u_plane = (size_t)bs * (size_t)sn->f32_u_ld;
    size_t l_plane = (size_t)F  * (size_t)sn->f32_l_ld;
    float *Ur = sn->f32_u_data, *Ui = sn->f32_u_data + u_plane;
    float *Lr = sn->f32_l_data, *Li = sn->f32_l_data + l_plane;

    for (_uint_t r = 0; r < bs; ++r)
    {
        memcpy(Ur + (size_t)r * sn->f32_u_ld, Fr + (size_t)r * ld, (size_t)F * sizeof(float));
        memcpy(Ui + (size_t)r * sn->f32_u_ld, Fi + (size_t)r * ld, (size_t)F * sizeof(float));
    }
    for (_uint_t r = 0; r < F; ++r)
    {
        memcpy(Lr + (size_t)r * sn->f32_l_ld, Fr + (size_t)r * ld, (size_t)bs * sizeof(float));
        memcpy(Li + (size_t)r * sn->f32_l_ld, Fi + (size_t)r * ld, (size_t)bs * sizeof(float));
    }
    if (m > 0U && cb_out)
    {
        size_t c_plane = (size_t)m * (size_t)sn->f32_cb_ld;
        float *Cr = cb_out, *Ci = cb_out + c_plane;
        for (_uint_t r = 0; r < m; ++r)
        {
            memcpy(Cr + (size_t)r * sn->f32_cb_ld, Fr + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(float));
            memcpy(Ci + (size_t)r * sn->f32_cb_ld, Fi + (size_t)(bs + r) * ld + bs, (size_t)m * sizeof(float));
        }
    }
}

static int cmf32_factor_front_serial(
    NicsLUContext *ctx, NicsCMFPlan *p, const NicsCMFSN *sn,
    float *M, const double *ax, float *const *child_cbs, float *cb_out,
    int check_stab, _uint_t *sing_row)
{
    _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f32_f_ld, k0;
    size_t plane = (size_t)F * (size_t)ld;
    float *Fr = M, *Fi = M + plane;
    const _uint_t PB = 32U;

    cmf32_scatter_and_assemble(p, sn, Fr, Fi, ax, child_cbs);

    _uint_t *piv_loc = p->piv_all ? (p->piv_all + sn->s0) : NULL;
    for (k0 = 0; k0 < bs; k0 += PB)
    {
        _uint_t k1 = k0 + PB;
        int ret;
        if (k1 > bs) k1 = bs;
        ret = cmf32_factor_panel_cols(ctx, p, sn, Fr, Fi, k0, k1, piv_loc, check_stab, sing_row);
        if (ret != NICS_OK) return ret;
        if (piv_loc)
        {
            cmf32_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, 0, k0);
            cmf32_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, k1, F);
        }
        cmf32_ctrsm_u(Fr, Fi, ld, k0, k1 - k0, k1, F);
        if (check_stab)
        {
            ret = cmf32_check_u_row_stab(ctx, sn, Fr, Fi, k0, k1, sing_row);
            if (ret != NICS_OK) return ret;
        }
        cmf32_cgemm_sub(Fr + (size_t)k1 * ld + k1, Fi + (size_t)k1 * ld + k1, ld,
                        Fr + (size_t)k1 * ld + k0, Fi + (size_t)k1 * ld + k0, ld,
                        Fr + (size_t)k0 * ld + k1, Fi + (size_t)k0 * ld + k1, ld,
                        0, F - k1, 0, F - k1, k1 - k0);
    }

    cmf32_extract_factors_and_cb(sn, Fr, Fi, cb_out);
    return NICS_OK;
}

static int cmf32_run_subtree(
    NicsLUContext *ctx, NicsCMFPlan *p, _uint_t s, int tid,
    const double *ax, size_t cb_top,
    int check_stab, _uint_t *sing_row)
{
    const NicsCMFSN *sn = &p->sns[s];
    float *child_cbs_local[128];
    float **child_cbs = child_cbs_local;
    size_t child_offs_local[128];
    size_t *child_offs = child_offs_local;
    _uint_t nc = sn->n_child, ci;
    size_t cur_top = cb_top;

    if (nc > 128U)
    {
        child_cbs  = (float **)malloc((size_t)nc * sizeof(float *));
        child_offs = (size_t *)malloc((size_t)nc * sizeof(size_t));
        if (!child_cbs || !child_offs) { free(child_cbs); free(child_offs); return NICS_ERR_OOM; }
    }

    for (ci = 0; ci < nc; ++ci)
    {
        _uint_t c = p->children[sn->ch_off + ci];
        int ret = cmf32_run_subtree(ctx, p, c, tid, ax, cur_top, check_stab, sing_row);
        if (ret != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return ret;
        }
        child_offs[ci] = cur_top;
        if (p->sns[c].m > 0U && !p->sns[c].f32_spine_cb)
            cur_top += 2U * (size_t)p->sns[c].m * (size_t)p->sns[c].f32_cb_ld;
    }

    {
        size_t f_need = 2U * (size_t)(sn->bs + sn->m) * (size_t)sn->f32_f_ld;
        size_t cb_sz  = (sn->m > 0U && sn->parent != NICS_EMPTY && !sn->f32_spine_cb)
                      ? (2U * (size_t)sn->m * (size_t)sn->f32_cb_ld) : 0U;
        float *cb_dst = NULL;
        int ret;
        if (cmf32_ensure_worker(p, tid, cb_top + cb_sz + 16U, f_need) != NICS_OK)
        {
            if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
            return NICS_ERR_OOM;
        }
        for (ci = 0; ci < nc; ++ci)
        {
            _uint_t c = p->children[sn->ch_off + ci];
            const NicsCMFSN *ch = &p->sns[c];
            if (ch->m == 0U) child_cbs[ci] = NULL;
            else if (ch->f32_spine_cb) child_cbs[ci] = ch->f32_spine_cb;
            else child_cbs[ci] = p->f32_cb_stacks[tid] + child_offs[ci];
        }
        if (sn->m > 0U && sn->parent != NICS_EMPTY)
            cb_dst = sn->f32_spine_cb ? sn->f32_spine_cb : (p->f32_cb_stacks[tid] + cb_top);

        ret = cmf32_factor_front_serial(ctx, p, sn, p->f32_front_bufs[tid], ax, child_cbs, cb_dst, check_stab, sing_row);
        if (child_cbs != child_cbs_local) { free(child_cbs); free(child_offs); }
        return ret;
    }
}

static void cmf32_run_spine_range(
    NicsLUContext *ctx, NicsCMFPlan *p,
    _uint_t sp_begin, _uint_t sp_end,
    float *buf_M, int tid, int nth,
    volatile int *bar_cnt, volatile int *bar_gen, volatile int *bar_waiters,
    volatile int *err_slot,
    const double *ax, int check_stab)
{
    int ep = 0;
    for (_uint_t sp = sp_begin; sp < sp_end; ++sp)
    {
        _uint_t s = p->spine_list[sp];
        const NicsCMFSN *sn = &p->sns[s];
        _uint_t bs = sn->bs, m = sn->m, F = bs + m, ld = sn->f32_f_ld, k0;
        size_t plane = (size_t)F * (size_t)ld;
        float *Fr = buf_M, *Fi = buf_M + plane;
        const _uint_t PB = 32U;

        if (!cmf_is_par_front(sn, nth))
        {
            _uint_t sp_burst_end = sp + 1U;
            while (sp_burst_end < sp_end &&
                   !cmf_is_par_front(&p->sns[p->spine_list[sp_burst_end]], nth))
                sp_burst_end++;
            if (tid == 0)
            {
                for (_uint_t bsp = sp; bsp < sp_burst_end; ++bsp)
                {
                    if (__atomic_load_n(&err_slot[ep], __ATOMIC_RELAXED) != NICS_OK) break;
                    _uint_t bsid = p->spine_list[bsp];
                    const NicsCMFSN *bsn = &p->sns[bsid];
                    float *cc_local[128];
                    float **cc = (bsn->n_child <= 128U) ? cc_local : (float **)malloc((size_t)bsn->n_child * sizeof(float *));
                    if (!cc) { __atomic_store_n(&err_slot[ep], NICS_ERR_OOM, __ATOMIC_RELEASE); break; }
                    for (_uint_t ci = 0; ci < bsn->n_child; ++ci)
                        cc[ci] = p->sns[p->children[bsn->ch_off + ci]].f32_spine_cb;
                    _uint_t sr = 0;
                    int ret = cmf32_factor_front_serial(ctx, p, bsn, buf_M, ax, cc, bsn->f32_spine_cb, check_stab, &sr);
                    if (cc != cc_local) free(cc);
                    if (ret != NICS_OK)
                    {
                        int exp = NICS_OK;
                        if (__atomic_compare_exchange_n(&err_slot[ep], &exp, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                            p->par_sing_row = sr;
                        break;
                    }
                }
            }
            if (nth > 1) nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;
            sp = sp_burst_end - 1U;
            continue;
        }

        if (tid == 0)
        {
            float *cc_local[128];
            float **cc = (sn->n_child <= 128U) ? cc_local : (float **)malloc((size_t)sn->n_child * sizeof(float *));
            if (!cc) __atomic_store_n(&err_slot[ep], NICS_ERR_OOM, __ATOMIC_RELEASE);
            else
            {
                for (_uint_t ci = 0; ci < sn->n_child; ++ci)
                    cc[ci] = p->sns[p->children[sn->ch_off + ci]].f32_spine_cb;
                cmf32_scatter_and_assemble(p, sn, Fr, Fi, ax, cc);
                if (cc != cc_local) free(cc);
            }
        }
        if (nth > 1) nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
        ep ^= 1;

        _uint_t *piv_loc = p->piv_all ? (p->piv_all + sn->s0) : NULL;
        for (k0 = 0; k0 < bs; k0 += PB)
        {
            _uint_t k1 = (k0 + PB > bs) ? bs : (k0 + PB);
            _uint_t kb = k1 - k0;

            if (tid == 0)
            {
                _uint_t sr = 0;
                int ret = cmf32_factor_panel_cols(ctx, p, sn, Fr, Fi, k0, k1, piv_loc, check_stab, &sr);
                if (ret != NICS_OK)
                {
                    int exp = NICS_OK;
                    if (__atomic_compare_exchange_n(&err_slot[ep], &exp, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                        p->par_sing_row = sr;
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            if (k1 < F)
            {
                _uint_t ncol = F - k1;
                _uint_t c0 = k1 + (((_uint_t)tid * ncol) / (_uint_t)nth);
                _uint_t c1 = k1 + (((_uint_t)(tid + 1) * ncol) / (_uint_t)nth);
                if (c0 < c1)
                {
                    if (piv_loc) cmf32_zlaswp_cols(Fr, Fi, ld, piv_loc, k0, k1, c0, c1);
                    cmf32_ctrsm_u(Fr, Fi, ld, k0, kb, c0, c1);
                    if (check_stab)
                    {
                        for (_uint_t kk = k0; kk < k1; ++kk)
                        {
                            const float *frk = Fr + (size_t)kk * ld, *fik = Fi + (size_t)kk * ld;
                            double pr = (double)frk[kk], pi = (double)fik[kk];
                            double pabs2 = pr * pr + pi * pi;
                            if (!isfinite(pabs2) || pabs2 == 0.0)
                            {
                                int exp = NICS_OK;
                                if (__atomic_compare_exchange_n(&err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                    p->par_sing_row = ctx->row_perm[sn->s0 + kk];
                                break;
                            }
                            double thr2 = pabs2 * 1e12;
                            for (_uint_t cc = c0; cc < c1; ++cc)
                            {
                                double vr = (double)frk[cc], vi = (double)fik[cc];
                                double av2 = vr * vr + vi * vi;
                                if (!isfinite(av2) || av2 > thr2)
                                {
                                    int exp = NICS_OK;
                                    if (__atomic_compare_exchange_n(&err_slot[ep], &exp, NICS_ERR_NUM_SINGULAR, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                                        p->par_sing_row = ctx->row_perm[sn->s0 + kk];
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
            if (__atomic_load_n(&err_slot[ep], __ATOMIC_ACQUIRE) != NICS_OK) return;
            ep ^= 1;

            if (k1 < F)
            {
                _uint_t nrow = F - k1;
                _uint_t nblk = (nrow + 5U) / 6U;
                _uint_t r0 = (((_uint_t)tid * nblk) / (_uint_t)nth) * 6U;
                _uint_t r1 = (((_uint_t)(tid + 1) * nblk) / (_uint_t)nth) * 6U;
                if (r0 > nrow) r0 = nrow;
                if (r1 > nrow) r1 = nrow;
                if ((tid + 1) == nth) r1 = nrow;
                if (r0 < r1)
                {
                    cmf32_cgemm_sub(Fr + (size_t)k1 * ld + k1, Fi + (size_t)k1 * ld + k1, ld,
                                    Fr + (size_t)k1 * ld + k0, Fi + (size_t)k1 * ld + k0, ld,
                                    Fr + (size_t)k0 * ld + k1, Fi + (size_t)k0 * ld + k1, ld,
                                    r0, r1, 0, F - k1, kb);
                }
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        }

        if (piv_loc && bs > PB)
        {
            _uint_t npan = (bs + PB - 1U) / PB;
            for (_uint_t pi = (_uint_t)tid; pi + 1U < npan; pi += (_uint_t)nth)
            {
                _uint_t c0 = pi * PB, c1 = c0 + PB;
                cmf32_zlaswp_cols(Fr, Fi, ld, piv_loc, c1, bs, c0, c1);
            }
            nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
        }

        if (tid == 0)
            cmf32_extract_factors_and_cb(sn, Fr, Fi, sn->f32_spine_cb);
        nics_fast_barrier_wait(bar_cnt, bar_gen, bar_waiters, nth);
    }
}

void nics_cmf32_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    const double *ax = ctx->par_ax;
    int nth = ctx->active_threads;
    int check_stab = p->par_check_stab;
    unsigned int old_csr = cmf32_enter_ftz_daz();

    if (cmf32_ensure_worker(p, tid, p->f32_max_sub_cb, p->f32_max_front_d) != NICS_OK)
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
        ret = cmf32_run_subtree(ctx, p, p->subtrees[idx], tid, ax, 0, check_stab, &sr);
        if (ret != NICS_OK)
        {
            int expected = NICS_OK;
            if (__atomic_compare_exchange_n(&p->par_err, &expected, ret, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
                p->par_sing_row = sr;
            break;
        }
    }

    cmf_barrier(p, nth);
    if (__atomic_load_n(&p->par_err, __ATOMIC_ACQUIRE) != NICS_OK || p->n_spine == 0U)
    {
        cmf32_leave_ftz_daz(old_csr);
        return;
    }

    if (p->n_spine_teams == 2 && p->f32_spine_M2 != NULL && nth >= 2)
    {
        int half = nth / 2;
        if (tid < half)
            cmf32_run_spine_range(ctx, p, 0, p->spine_split, p->f32_spine_M, tid, half,
                                  &p->team_bar_cnt[0], &p->team_bar_gen[0], &p->team_bar_waiters[0],
                                  p->team_par_err[0],
                                  ax, check_stab);
        else
            cmf32_run_spine_range(ctx, p, p->spine_split, p->n_spine, p->f32_spine_M2, tid - half, nth - half,
                                  &p->team_bar_cnt[1], &p->team_bar_gen[1], &p->team_bar_waiters[1],
                                  p->team_par_err[1],
                                  ax, check_stab);
    }
    else
    {
        cmf32_run_spine_range(ctx, p, 0, p->n_spine, p->f32_spine_M, tid, nth,
                              &p->par_bar_cnt, &p->par_bar_gen, &p->par_bar_waiters,
                              p->team_par_err[0],
                              ax, check_stab);
    }
    cmf32_leave_ftz_daz(old_csr);
}

int nics_cmf32_factor_serial(NicsLUContext *ctx, const _double_t *ax)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    _uint_t s, sing_row = 0;
    int check_stab = ctx->par_check_piv_stab;
    int ret;
    unsigned int old_csr;

    if (!p || !ctx->is_complex) return NICS_ERR_NOT_ANALYZED;
    if (p->dp_mode) return NICS_ERR_NUM_SINGULAR;

    ret = cmf32_ensure_plan(ctx, p);
    if (ret != NICS_OK) return ret;
    ret = cmf32_compute_equil_scale(p, ax);
    if (ret != NICS_OK) return ret;

    old_csr = cmf32_enter_ftz_daz();
    if (cmf32_ensure_worker(p, 0, p->f32_max_sub_cb, p->f32_max_front_d) != NICS_OK)
    {
        cmf32_leave_ftz_daz(old_csr);
        return NICS_ERR_OOM;
    }

    for (s = 0; s < p->n_subtrees; ++s)
    {
        ret = cmf32_run_subtree(ctx, p, p->subtrees[s], 0, ax, 0, check_stab, &sing_row);
        if (ret != NICS_OK) { cmf32_leave_ftz_daz(old_csr); return ret; }
    }
    for (s = 0; s < p->n_spine; ++s)
    {
        _uint_t sid = p->spine_list[s];
        const NicsCMFSN *sn = &p->sns[sid];
        float *cc_local[128];
        float **cc = (sn->n_child <= 128U) ? cc_local : (float **)malloc((size_t)sn->n_child * sizeof(float *));
        if (!cc) { cmf32_leave_ftz_daz(old_csr); return NICS_ERR_OOM; }
        for (_uint_t ci = 0; ci < sn->n_child; ++ci)
            cc[ci] = p->sns[p->children[sn->ch_off + ci]].f32_spine_cb;
        ret = cmf32_factor_front_serial(ctx, p, sn, p->f32_spine_M, ax, cc, sn->f32_spine_cb, check_stab, &sing_row);
        if (cc != cc_local) free(cc);
        if (ret != NICS_OK) { cmf32_leave_ftz_daz(old_csr); return ret; }
    }
    cmf32_leave_ftz_daz(old_csr);

    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0;
    return NICS_OK;
}

int nics_cmf32_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    int ret;

    if (!p || !ctx->is_complex) return NICS_ERR_NOT_ANALYZED;
    if (p->dp_mode) return NICS_ERR_NUM_SINGULAR;
    if (threads <= 1 || !ctx->threads_created || ctx->pool_size <= 1)
    {
        ctx->active_threads = 1;
        return nics_cmf32_factor_serial(ctx, ax);
    }

    ret = cmf32_ensure_plan(ctx, p);
    if (ret != NICS_OK) return ret;
    ret = cmf32_compute_equil_scale(p, ax);
    if (ret != NICS_OK) return ret;

    ctx->active_threads = (threads < ctx->pool_size) ? threads : ctx->pool_size;
    ctx->par_ax = ax;
    p->par_check_stab = ctx->par_check_piv_stab;
    p->par_sub_next = 0;
    p->par_bar_cnt = 0; p->par_bar_gen = 0; p->par_bar_waiters = 0;
    p->team_bar_cnt[0] = 0; p->team_bar_cnt[1] = 0;
    p->team_bar_gen[0] = 0; p->team_bar_gen[1] = 0;
    p->team_bar_waiters[0] = 0; p->team_bar_waiters[1] = 0;
    p->par_err = NICS_OK;
    p->team_par_err[0][0] = NICS_OK; p->team_par_err[0][1] = NICS_OK;
    p->team_par_err[1][0] = NICS_OK; p->team_par_err[1][1] = NICS_OK;
    p->par_sing_row = 0;

    ret = nics_parallel_dispatch(ctx, NICS_JOB_CMF32);
    if (ret != NICS_OK) return ret;
    if (p->par_err == NICS_OK)
    {
        for (int t = 0; t < 2 && p->par_err == NICS_OK; ++t)
            for (int e = 0; e < 2 && p->par_err == NICS_OK; ++e)
                if (p->team_par_err[t][e] != NICS_OK) p->par_err = p->team_par_err[t][e];
    }
    if (p->par_err != NICS_OK) return p->par_err;

    ctx->total_factor_flops = p->total_flops;
    ctx->stat[11] = 0.0;
    ctx->stat[13] = 0.0;
    ctx->stat[14] += 1.0;
    ctx->stat[17] = 3.0;
    return NICS_OK;
}

static void cmf32_solve_l21_range(
    const NicsCMFSN *sn, float * __restrict yr, float * __restrict yi,
    _uint_t i0, _uint_t i1,
    const _int_t * __restrict sp_map,
    float * __restrict sp_ar, float * __restrict sp_ai)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, l_ld = sn->f32_l_ld, i = i0;
    size_t l_plane = (size_t)(bs + m) * (size_t)l_ld;
    const float *Lr = sn->f32_l_data, *Li = sn->f32_l_data + l_plane;
    const float * __restrict xrp = yr + s0;
    const float * __restrict xip = yi + s0;
    const _uint_t * __restrict cols = sn->cols;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#else
    int use512 = 0;
#endif

    if (bs >= 4U)
    {
        for (; i + 3U < i1; i += 4U)
        {
            const float *lr0 = Lr + (size_t)(bs + i) * l_ld, *li0 = Li + (size_t)(bs + i) * l_ld;
            const float *lr1 = lr0 + l_ld, *li1 = li0 + l_ld;
            const float *lr2 = lr1 + l_ld, *li2 = li1 + l_ld;
            const float *lr3 = lr2 + l_ld, *li3 = li2 + l_ld;
            float s[8];
            cmf32_cdot4_f32(lr0, li0, lr1, li1, lr2, li2, lr3, li3, xrp, xip, bs, s, use512);
            _uint_t r0 = cols[i], r1 = cols[i + 1U], r2 = cols[i + 2U], r3 = cols[i + 3U];
            if (!sp_ar)
            {
                yr[r0] -= s[0]; yi[r0] -= s[1];
                yr[r1] -= s[2]; yi[r1] -= s[3];
                yr[r2] -= s[4]; yi[r2] -= s[5];
                yr[r3] -= s[6]; yi[r3] -= s[7];
            }
            else
            {
                _int_t m0 = sp_map[r0], m1 = sp_map[r1], m2 = sp_map[r2], m3 = sp_map[r3];
                if (m0 >= 0) { sp_ar[m0] += s[0]; sp_ai[m0] += s[1]; } else { yr[r0] -= s[0]; yi[r0] -= s[1]; }
                if (m1 >= 0) { sp_ar[m1] += s[2]; sp_ai[m1] += s[3]; } else { yr[r1] -= s[2]; yi[r1] -= s[3]; }
                if (m2 >= 0) { sp_ar[m2] += s[4]; sp_ai[m2] += s[5]; } else { yr[r2] -= s[4]; yi[r2] -= s[5]; }
                if (m3 >= 0) { sp_ar[m3] += s[6]; sp_ai[m3] += s[7]; } else { yr[r3] -= s[6]; yi[r3] -= s[7]; }
            }
        }
    }
    for (; i < i1; ++i)
    {
        float sr = 0.0f, si = 0.0f;
        cmf32_cdot_f32(Lr + (size_t)(bs + i) * l_ld, Li + (size_t)(bs + i) * l_ld,
                       xrp, xip, bs, &sr, &si, use512);
        _uint_t row = cols[i];
        if (sp_ar && sp_map[row] >= 0)
        {
            _int_t idx = sp_map[row];
            sp_ar[idx] += sr; sp_ai[idx] += si;
        }
        else { yr[row] -= sr; yi[row] -= si; }
    }
}

static void cmf32_solve_front_fwd(
    const NicsCMFSN *sn, const _uint_t *piv_loc,
    float * __restrict yr, float * __restrict yi,
    const _int_t * __restrict sp_map,
    float * __restrict sp_ar, float * __restrict sp_ai)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, r, c, i;
    size_t l_plane = (size_t)(bs + m) * (size_t)sn->f32_l_ld;
    const float *Lr = sn->f32_l_data, *Li = sn->f32_l_data + l_plane;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#else
    int use512 = 0;
#endif

    if (bs == 1U)
    {
        if (m > 0U)
        {
            float xr = yr[s0], xi = yi[s0];
            const float *lrr = Lr + 1U;
            const float *lri = Li + 1U;
            const _uint_t *cols = sn->cols;
            if (!sp_ar)
            {
                for (i = 0; i < m; ++i)
                {
                    _uint_t row = cols[i];
                    float lr = lrr[i];
                    float li = lri[i];
                    yr[row] -= (lr * xr - li * xi);
                    yi[row] -= (lr * xi + li * xr);
                }
            }
            else
            {
                for (i = 0; i < m; ++i)
                {
                    _uint_t row = cols[i];
                    float lr = lrr[i];
                    float li = lri[i];
                    float sr = lr * xr - li * xi, si = lr * xi + li * xr;
                    _int_t idx = sp_map[row];
                    if (idx >= 0) { sp_ar[idx] += sr; sp_ai[idx] += si; }
                    else { yr[row] -= sr; yi[row] -= si; }
                }
            }
        }
        return;
    }

    if (piv_loc)
    {
        for (r = 0; r < bs; ++r)
        {
            _uint_t pr = piv_loc[r];
            if (pr != r)
            {
                float tr = yr[s0 + r]; yr[s0 + r] = yr[s0 + pr]; yr[s0 + pr] = tr;
                float ti = yi[s0 + r]; yi[s0 + r] = yi[s0 + pr]; yi[s0 + pr] = ti;
            }
        }
    }

    for (r = 1U; r < bs; ++r)
    {
        const float *lrr = Lr + (size_t)r * sn->f32_l_ld;
        const float *lri = Li + (size_t)r * sn->f32_l_ld;
        float sr = 0.0f, si = 0.0f;
        if (r >= 8U)
            cmf32_cdot_f32(lrr, lri, yr + s0, yi + s0, r, &sr, &si, use512);
        else
        {
            for (c = 0; c < r; ++c)
            {
                float lr = lrr[c], li = lri[c], xr = yr[s0 + c], xi = yi[s0 + c];
                sr += lr * xr - li * xi;
                si += lr * xi + li * xr;
            }
        }
        yr[s0 + r] -= sr;
        yi[s0 + r] -= si;
    }

    if (m > 0U)
        cmf32_solve_l21_range(sn, yr, yi, 0U, m, sp_map, sp_ar, sp_ai);
}

static void cmf32_solve_u12_range(
    const NicsCMFSN *sn,
    const float * __restrict tmpr, const float * __restrict tmpi,
    float * __restrict yr, float * __restrict yi,
    _uint_t r0, _uint_t r1)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, u_ld = sn->f32_u_ld, ru = r0;
    size_t u_plane = (size_t)bs * (size_t)u_ld;
    const float *Ur = sn->f32_u_data, *Ui = sn->f32_u_data + u_plane;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#else
    int use512 = 0;
#endif

    if (m >= 4U)
    {
        for (; ru + 3U < r1; ru += 4U)
        {
            const float *u0r = Ur + (size_t)ru * u_ld + bs, *u0i = Ui + (size_t)ru * u_ld + bs;
            const float *u1r = u0r + u_ld, *u1i = u0i + u_ld;
            const float *u2r = u1r + u_ld, *u2i = u1i + u_ld;
            const float *u3r = u2r + u_ld, *u3i = u2i + u_ld;
            float s[8];
            cmf32_cdot4_f32(u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, tmpr, tmpi, m, s, use512);
            yr[s0 + ru]      -= s[0]; yi[s0 + ru]      -= s[1];
            yr[s0 + ru + 1U] -= s[2]; yi[s0 + ru + 1U] -= s[3];
            yr[s0 + ru + 2U] -= s[4]; yi[s0 + ru + 2U] -= s[5];
            yr[s0 + ru + 3U] -= s[6]; yi[s0 + ru + 3U] -= s[7];
        }
    }
    for (; ru < r1; ++ru)
    {
        float sr = 0.0f, si = 0.0f;
        cmf32_cdot_f32(Ur + (size_t)ru * u_ld + bs, Ui + (size_t)ru * u_ld + bs,
                       tmpr, tmpi, m, &sr, &si, use512);
        yr[s0 + ru] -= sr;
        yi[s0 + ru] -= si;
    }
}

static void cmf32_solve_front_bwd(
    const NicsCMFSN *sn, const float * __restrict diag_inv,
    float * __restrict yr, float * __restrict yi,
    float * __restrict tmpr, float * __restrict tmpi)
{
    _uint_t bs = sn->bs, m = sn->m, s0 = sn->s0, i, c;
    size_t u_plane = (size_t)bs * (size_t)sn->f32_u_ld;
    const float *Ur = sn->f32_u_data, *Ui = sn->f32_u_data + u_plane;
#ifdef NICS_CMF_CAN_AVX512
    int use512 = cmf_use_avx512f();
#else
    int use512 = 0;
#endif

    if (bs == 1U)
    {
        float sr = 0.0f, si = 0.0f;
        if (m > 0U)
        {
            const _uint_t *cols = sn->cols;
            const float *u12r = Ur + 1U, *u12i = Ui + 1U;
            for (i = 0; i < m; ++i)
            {
                _uint_t col = cols[i];
                float ur = u12r[i], ui = u12i[i], xr = yr[col], xi = yi[col];
                sr += ur * xr - ui * xi;
                si += ur * xi + ui * xr;
            }
        }
        float vr = yr[s0] - sr, vi = yi[s0] - si;
        float dr = diag_inv[2U * s0], di = diag_inv[2U * s0 + 1U];
        yr[s0] = vr * dr - vi * di;
        yi[s0] = vr * di + vi * dr;
        return;
    }

    if (m > 0U)
    {
        const _uint_t * __restrict cols = sn->cols;
        for (i = 0; i < m; ++i) { tmpr[i] = yr[cols[i]]; tmpi[i] = yi[cols[i]]; }
        cmf32_solve_u12_range(sn, tmpr, tmpi, yr, yi, 0U, bs);
    }

    for (_uint_t ru = bs; ru > 0U; )
    {
        --ru;
        const float *urr = Ur + (size_t)ru * sn->f32_u_ld;
        const float *uri = Ui + (size_t)ru * sn->f32_u_ld;
        _uint_t rem = bs - 1U - ru;
        float sr = 0.0f, si = 0.0f;
        if (rem >= 8U)
            cmf32_cdot_f32(urr + ru + 1U, uri + ru + 1U, yr + s0 + ru + 1U, yi + s0 + ru + 1U, rem, &sr, &si, use512);
        else
        {
            for (c = ru + 1U; c < bs; ++c)
            {
                float ur = urr[c], ui = uri[c], xr = yr[s0 + c], xi = yi[s0 + c];
                sr += ur * xr - ui * xi;
                si += ur * xi + ui * xr;
            }
        }
        float vr = yr[s0 + ru] - sr, vi = yi[s0 + ru] - si;
        float dr = diag_inv[2U * (s0 + ru)], di = diag_inv[2U * (s0 + ru) + 1U];
        yr[s0 + ru] = vr * dr - vi * di;
        yi[s0 + ru] = vr * di + vi * dr;
    }
}

void nics_cmf32_solve_worker_entry(NicsLUContext *ctx, int tid)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    float *yr = p->f32_solve_yr, *yi = p->f32_solve_yi;
    int nth = ctx->active_threads;
    _uint_t nsp = p->n_spine_rows;
    float *sp_ar = p->f32_sp_updr[tid], *sp_ai = p->f32_sp_updi[tid];
    float tmpr_loc[512], tmpi_loc[512];
    float *tmpr = (p->max_m <= 512U) ? tmpr_loc : (float *)malloc((size_t)p->max_m * sizeof(float));
    float *tmpi = (p->max_m <= 512U) ? tmpi_loc : (float *)malloc((size_t)p->max_m * sizeof(float));
    unsigned int old_csr = cmf32_enter_ftz_daz();

    if (nsp > 0U)
    {
        if (!sp_ar) { sp_ar = (float *)calloc((size_t)nsp, sizeof(float)); p->f32_sp_updr[tid] = sp_ar; }
        else memset(sp_ar, 0, (size_t)nsp * sizeof(float));
        if (!sp_ai) { sp_ai = (float *)calloc((size_t)nsp, sizeof(float)); p->f32_sp_updi[tid] = sp_ai; }
        else memset(sp_ai, 0, (size_t)nsp * sizeof(float));
    }

    /* Phase 1: parallel forward subtrees */
    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1U];
        for (_uint_t q = ss; q < se; ++q)
        {
            const NicsCMFSN *sn = &p->sns[p->sub_sns[q]];
            cmf32_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, p->spine_map, sp_ar, sp_ai);
        }
    }

    cmf_barrier(p, nth);

    if (tid == 0)
    {
        for (int t = 0; t < nth; ++t)
        {
            const float *sar = p->f32_sp_updr[t], *sai = p->f32_sp_updi[t];
            if (!sar || !sai) continue;
            for (_uint_t j = 0; j < nsp; ++j)
            {
                _uint_t row = p->spine_rows[j];
                yr[row] -= sar[j];
                yi[row] -= sai[j];
            }
        }
        for (_uint_t s = 0; s < p->n_spine; ++s)
        {
            const NicsCMFSN *sn = &p->sns[p->spine_list[s]];
            cmf32_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, NULL, NULL, NULL);
        }
        for (_uint_t s = p->n_spine; s > 0U; --s)
            cmf32_solve_front_bwd(&p->sns[p->spine_list[s - 1U]], p->f32_diag_inv, yr, yi, tmpr, tmpi);
        __atomic_store_n(&p->par_sub_next, 0, __ATOMIC_RELEASE);
    }

    cmf_barrier(p, nth);

    /* Phase 4: parallel backward subtrees */
    for (;;)
    {
        _uint_t idx = __atomic_fetch_add(&p->par_sub_next, 1, __ATOMIC_ACQ_REL);
        if (idx >= p->n_subtrees) break;
        _uint_t ss = p->sub_sn_off[idx], se = p->sub_sn_off[idx + 1U];
        for (_uint_t q = se; q > ss; --q)
            cmf32_solve_front_bwd(&p->sns[p->sub_sns[q - 1U]], p->f32_diag_inv, yr, yi, tmpr, tmpi);
    }

    if (tmpr != tmpr_loc) free(tmpr);
    if (tmpi != tmpi_loc) free(tmpi);
    cmf32_leave_ftz_daz(old_csr);
}

int nics_cmf32_solve_raw(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans)
{
    NicsCMFPlan *p = (NicsCMFPlan *)ctx->mf_plan;
    _uint_t n = ctx->n, k, s;
    float *yr, *yi;
    double bmax = 0.0, inv_s;
    unsigned int old_csr;
    (void)trans;

    if (!p || !p->f32_ready || !ctx->factorized) return NICS_ERR_NOT_FACTORIZED;
    if (n == 0U) return NICS_OK;

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_r = ctx->row_perm[k];
        double rs = (ctx->row_scale ? ctx->row_scale[orig_r] : 1.0) * p->f32_dscale_r[k];
        double vr = fabs(rs * b[2U * orig_r]);
        double vi = fabs(rs * b[2U * orig_r + 1U]);
        if (!isfinite(vr) || !isfinite(vi)) return NICS_ERR_ABNORMAL_VAL;
        if (vr > bmax) bmax = vr;
        if (vi > bmax) bmax = vi;
    }
    if (bmax == 0.0)
    {
        memset(x, 0, 2U * (size_t)n * sizeof(double));
        return NICS_OK;
    }
    inv_s = 1.0 / bmax;

    yr = p->f32_solve_yr; yi = p->f32_solve_yi;
    old_csr = cmf32_enter_ftz_daz();

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_r = ctx->row_perm[k];
        double rs = (ctx->row_scale ? ctx->row_scale[orig_r] : 1.0) * p->f32_dscale_r[k] * inv_s;
        yr[k] = (float)(rs * b[2U * orig_r]);
        yi[k] = (float)(rs * b[2U * orig_r + 1U]);
    }

    if (ctx->threads_created && ctx->pool_size > 1 &&
        p->n_subtrees >= 2U && (ctx->nnz_l + ctx->nnz_u) >= 800000ULL &&
        (ctx->active_threads > 1 || ctx->cfg[13] == 0.0))
    {
        int use_t = (ctx->active_threads > 1) ? ctx->active_threads : ctx->pool_size;
        if (use_t > ctx->pool_size) use_t = ctx->pool_size;
        ctx->active_threads = use_t;
        p->par_sub_next = 0;
        p->par_bar_cnt = 0; p->par_bar_gen = 0; p->par_bar_waiters = 0;
        nics_parallel_dispatch(ctx, NICS_JOB_CMF32_SOLVE);
    }
    else
    {
        for (s = 0; s < p->nsn; ++s)
        {
            const NicsCMFSN *sn = &p->sns[s];
            cmf32_solve_front_fwd(sn, p->piv_all ? (p->piv_all + sn->s0) : NULL, yr, yi, NULL, NULL, NULL);
        }
        for (s = p->nsn; s > 0U; --s)
            cmf32_solve_front_bwd(&p->sns[s - 1U], p->f32_diag_inv, yr, yi, p->f32_solve_tmpr, p->f32_solve_tmpi);
    }

    for (k = 0; k < n; ++k)
    {
        _uint_t orig_c = ctx->col_perm[k];
        double cs = bmax * (ctx->col_scale ? ctx->col_scale[orig_c] : 1.0) * p->f32_dscale_c[k];
        x[2U * orig_c]      = (double)yr[k] * cs;
        x[2U * orig_c + 1U] = (double)yi[k] * cs;
    }
    cmf32_leave_ftz_daz(old_csr);
    return NICS_OK;
}

static void cmf32_matvec_sub(
    const NicsLUContext *ctx, const double *ax64,
    const double *b, const double *x, double *r, int wb_on,
    double *out_r2, double *out_b2, double *out_rinf, double *out_binf)
{
    _uint_t n = ctx->n;
    double r2 = 0.0, b2 = 0.0, rinf = 0.0, binf = 0.0;
    if (!wb_on)
    {
        for (_uint_t i = 0; i < n; ++i)
        {
            double sr = 0.0, si = 0.0;
            size_t p0 = ctx->a_ap[i], p1 = ctx->a_ap[i + 1U];
            for (size_t q = p0; q < p1; ++q)
            {
                _uint_t j = ctx->a_ai[q];
                double ar = ax64[2U * q], ai = ax64[2U * q + 1U];
                double xr = x[2U * j], xi = x[2U * j + 1U];
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }
            double br = b[2U * i], bi = b[2U * i + 1U];
            double rr = br - sr, ri = bi - si;
            r[2U * i] = rr; r[2U * i + 1U] = ri;
            double rn2 = rr * rr + ri * ri, bn2 = br * br + bi * bi;
            r2 += rn2; b2 += bn2;
            if (rn2 > rinf) rinf = rn2;
            if (bn2 > binf) binf = bn2;
        }
    }
    else
    {
        for (_uint_t i = 0; i < n; ++i)
        {
            double sr = 0.0, si = 0.0;
            size_t p0 = ctx->a_ap[i], p1 = ctx->a_ap[i + 1U];
            for (size_t q = p0; q < p1; ++q)
            {
                _uint_t j = ctx->a_ai[q];
                double ar = ax64[2U * q], ai = ax64[2U * q + 1U];
                double xr = x[2U * j], xi = x[2U * j + 1U];
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }
            r[2U * i]      = b[2U * i]      - sr;
            r[2U * i + 1U] = b[2U * i + 1U] - si;
        }
        nics_inc_wb_add_ax(ctx, x, r, 1);
        for (_uint_t i = 0; i < n; ++i)
        {
            double rr = r[2U * i], ri = r[2U * i + 1U];
            double br = b[2U * i], bi = b[2U * i + 1U];
            double rn2 = rr * rr + ri * ri, bn2 = br * br + bi * bi;
            r2 += rn2; b2 += bn2;
            if (rn2 > rinf) rinf = rn2;
            if (bn2 > binf) binf = bn2;
        }
    }
    *out_r2 = r2; *out_b2 = b2;
    *out_rinf = sqrt(rinf); *out_binf = sqrt(binf);
}

static void cmf32_matvec_add(
    const NicsLUContext *ctx, const double *ax64, const double *z, double *w, int wb_on)
{
    _uint_t n = ctx->n;
    for (_uint_t i = 0; i < n; ++i)
    {
        double sr = 0.0, si = 0.0;
        size_t p0 = ctx->a_ap[i], p1 = ctx->a_ap[i + 1U];
        for (size_t q = p0; q < p1; ++q)
        {
            _uint_t j = ctx->a_ai[q];
            double ar = ax64[2U * q], ai = ax64[2U * q + 1U];
            double zr = z[2U * j], zi = z[2U * j + 1U];
            sr += ar * zr - ai * zi;
            si += ar * zi + ai * zr;
        }
        w[2U * i] = sr; w[2U * i + 1U] = si;
    }
    if (wb_on)
        nics_inc_wb_add_ax(ctx, z, w, 0);
}

int nics_cmf32_solve_and_refine(
    NicsLUContext *ctx, const _double_t *ax64, const _double_t *b_in,
    _double_t *x, int allow_fb, int max_st)
{
    NicsCMFPlan *p;
    _uint_t n, i;
    size_t n2;
    double *b_buf = NULL, *r = NULL, *dx = NULL;
    int own_r = 0, own_dx = 0, wb_on;
    const double *b;
    double r2 = 0.0, b2 = 0.0, rinf = 0.0, binf = 0.0;
    int st = 0, rc;

    if (!ctx || !ax64 || !b_in || !x) return NICS_ERR_ARGUMENT;
    n = ctx->n;
    if (n == 0U) return NICS_OK;
    n2 = 2U * (size_t)n;
    p = (NicsCMFPlan *)ctx->mf_plan;
    wb_on = nics_inc_wb_active(ctx);

    if (b_in == x)
    {
        b_buf = (double *)malloc(n2 * sizeof(double));
        if (!b_buf) return NICS_ERR_OOM;
        memcpy(b_buf, b_in, n2 * sizeof(double));
        b = b_buf;
    }
    else b = b_in;

    rc = nics_cmf32_solve_raw(ctx, b, x, 0);
    if (rc == NICS_OK && wb_on) rc = nics_inc_wb_apply(ctx, x);
    if (rc != NICS_OK) { free(b_buf); return rc; }

    if (p && p->f32_ir_r) r = p->f32_ir_r;
    else { r = (double *)malloc(n2 * sizeof(double)); own_r = 1; }
    if (p && p->f32_ir_dx) dx = p->f32_ir_dx;
    else { dx = (double *)malloc(n2 * sizeof(double)); own_dx = 1; }
    if (!r || !dx)
    {
        free(b_buf);
        if (own_r) free(r);
        if (own_dx) free(dx);
        return NICS_ERR_OOM;
    }

    cmf32_matvec_sub(ctx, ax64, b, x, r, wb_on, &r2, &b2, &rinf, &binf);
    if (binf == 0.0 || (isfinite(r2) && isfinite(rinf) && r2 <= 1e-10 * b2 && rinf <= 1e-9 * binf))
    {
        free(b_buf);
        if (own_r) free(r);
        if (own_dx) free(dx);
        return NICS_OK;
    }

    /* Phase 1: up to 2 plain FP64 complex IR steps */
    while (st < 2 && st < max_st)
    {
        rc = nics_cmf32_solve_raw(ctx, r, dx, 0);
        if (rc == NICS_OK && wb_on) rc = nics_inc_wb_apply(ctx, dx);
        if (rc != NICS_OK) break;
        for (i = 0; i < n2; ++i) x[i] += dx[i];
        st++;
        cmf32_matvec_sub(ctx, ax64, b, x, r, wb_on, &r2, &b2, &rinf, &binf);
        if (isfinite(r2) && isfinite(rinf) && r2 <= 1e-10 * b2 && rinf <= 1e-9 * binf)
        {
            free(b_buf);
            if (own_r) free(r);
            if (own_dx) free(dx);
            return NICS_OK;
        }
    }

    /* Phase 2: Right-preconditioned complex GMRES(6)-IR (up to 2 restarts, capped by max_st) */
    if (st < max_st)
    {
        enum { GM = 6 };
        double *V = (double *)malloc((size_t)(GM + 1) * n2 * sizeof(double));
        double *Z = (double *)malloc((size_t)GM * n2 * sizeof(double));
        if (V && Z)
        {
            for (int restart = 0; restart < 2 && st < max_st; ++restart)
            {
                int mk = max_st - st;
                if (mk > GM) mk = GM;
                double beta = sqrt(r2);
                if (beta == 0.0 || !isfinite(beta)) break;
                double inv_beta = 1.0 / beta;
                for (i = 0; i < n2; ++i) V[i] = r[i] * inv_beta;

                double Hr[GM + 1][GM], Hi[GM + 1][GM];
                double cs[GM], snr[GM], sni[GM];
                double gr[GM + 1], gi[GM + 1];
                memset(Hr, 0, sizeof(Hr)); memset(Hi, 0, sizeof(Hi));
                memset(gr, 0, sizeof(gr)); memset(gi, 0, sizeof(gi));
                gr[0] = beta;

                int k_done = 0;
                for (int j = 0; j < mk && st < max_st; ++j)
                {
                    double *vj = V + (size_t)j * n2;
                    double *zj = Z + (size_t)j * n2;
                    double *w  = V + (size_t)(j + 1) * n2;
                    rc = nics_cmf32_solve_raw(ctx, vj, zj, 0);
                    if (rc == NICS_OK && wb_on) rc = nics_inc_wb_apply(ctx, zj);
                    if (rc != NICS_OK) break;
                    st++;
                    cmf32_matvec_add(ctx, ax64, zj, w, wb_on);

                    for (int l = 0; l <= j; ++l)
                    {
                        const double *vl = V + (size_t)l * n2;
                        double hr = 0.0, hi = 0.0;
                        for (i = 0; i < n; ++i)
                        {
                            double wr = w[2U * i], wi = w[2U * i + 1U];
                            double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                            hr += wr * vlr + wi * vli;
                            hi += wi * vlr - wr * vli;
                        }
                        Hr[l][j] = hr; Hi[l][j] = hi;
                        for (i = 0; i < n; ++i)
                        {
                            double vlr = vl[2U * i], vli = vl[2U * i + 1U];
                            w[2U * i]      -= (hr * vlr - hi * vli);
                            w[2U * i + 1U] -= (hr * vli + hi * vlr);
                        }
                    }

                    double w2 = 0.0;
                    for (i = 0; i < n2; ++i) w2 += w[i] * w[i];
                    double hn = sqrt(w2);
                    Hr[j + 1][j] = hn; Hi[j + 1][j] = 0.0;
                    if (hn > 0.0)
                    {
                        double inv_h = 1.0 / hn;
                        for (i = 0; i < n2; ++i) w[i] *= inv_h;
                    }

                    for (int l = 0; l < j; ++l)
                    {
                        double xr = Hr[l][j], xi = Hi[l][j];
                        double yr = Hr[l + 1][j], yi = Hi[l + 1][j];
                        double csl = cs[l], srl = snr[l], sil = sni[l];
                        Hr[l][j]     = csl * xr + (srl * yr - sil * yi);
                        Hi[l][j]     = csl * xi + (srl * yi + sil * yr);
                        Hr[l + 1][j] = -(srl * xr + sil * xi) + csl * yr;
                        Hi[l + 1][j] = -(srl * xi - sil * xr) + csl * yi;
                    }

                    /* Complex Givens rotation annihilating H[j+1][j] */
                    {
                        double ar = Hr[j][j], ai = Hi[j][j];
                        double br = Hr[j + 1][j], bi = Hi[j + 1][j];
                        double aa = hypot(ar, ai), bb = hypot(br, bi);
                        if (bb == 0.0)
                        {
                            cs[j] = 1.0; snr[j] = 0.0; sni[j] = 0.0;
                        }
                        else if (aa == 0.0)
                        {
                            cs[j] = 0.0; snr[j] = br / bb; sni[j] = -bi / bb;
                        }
                        else
                        {
                            double t = hypot(aa, bb);
                            double ur = ar / aa, ui = ai / aa;
                            double cbr = br / t, cbi = -bi / t;
                            cs[j] = aa / t;
                            snr[j] = ur * cbr - ui * cbi;
                            sni[j] = ur * cbi + ui * cbr;
                        }
                        double csl = cs[j], srl = snr[j], sil = sni[j];
                        double nHr = csl * ar + (srl * br - sil * bi);
                        double nHi = csl * ai + (srl * bi + sil * br);
                        Hr[j][j] = nHr; Hi[j][j] = nHi;
                        Hr[j + 1][j] = 0.0; Hi[j + 1][j] = 0.0;
                        double g0r = gr[j], g0i = gi[j];
                        double g1r = gr[j + 1], g1i = gi[j + 1];
                        gr[j]     = csl * g0r + (srl * g1r - sil * g1i);
                        gi[j]     = csl * g0i + (srl * g1i + sil * g1r);
                        gr[j + 1] = -(srl * g0r + sil * g0i) + csl * g1r;
                        gi[j + 1] = -(srl * g0i - sil * g0r) + csl * g1i;
                    }
                    k_done = j + 1;
                    if (hypot(gr[j + 1], gi[j + 1]) <= 1e-11 * sqrt(b2)) break;
                }

                if (k_done > 0)
                {
                    double yr[GM], yi[GM];
                    for (int row = k_done - 1; row >= 0; --row)
                    {
                        double sr = gr[row], si = gi[row];
                        for (int col = row + 1; col < k_done; ++col)
                        {
                            sr -= (Hr[row][col] * yr[col] - Hi[row][col] * yi[col]);
                            si -= (Hr[row][col] * yi[col] + Hi[row][col] * yr[col]);
                        }
                        double dr = Hr[row][row], di = Hi[row][row];
                        double d2 = dr * dr + di * di;
                        if (d2 == 0.0 || !isfinite(d2)) { yr[row] = 0.0; yi[row] = 0.0; }
                        else { yr[row] = (sr * dr + si * di) / d2; yi[row] = (si * dr - sr * di) / d2; }
                    }
                    for (int col = 0; col < k_done; ++col)
                    {
                        const double *zc = Z + (size_t)col * n2;
                        double cr = yr[col], ci = yi[col];
                        for (i = 0; i < n; ++i)
                        {
                            double zr = zc[2U * i], zi = zc[2U * i + 1U];
                            x[2U * i]      += (cr * zr - ci * zi);
                            x[2U * i + 1U] += (cr * zi + ci * zr);
                        }
                    }
                }
                cmf32_matvec_sub(ctx, ax64, b, x, r, wb_on, &r2, &b2, &rinf, &binf);
                if (isfinite(r2) && isfinite(rinf) && r2 <= 1e-10 * b2 && rinf <= 1e-9 * binf)
                {
                    free(V); free(Z); free(b_buf);
                    if (own_r) free(r);
                    if (own_dx) free(dx);
                    return NICS_OK;
                }
            }
        }
        free(V); free(Z);
    }

    if (own_r) free(r);
    if (own_dx) free(dx);

    if (isfinite(rinf) && rinf <= 1e-9 * (binf + 1e-300))
    {
        free(b_buf);
        return NICS_OK;
    }

    if (allow_fb && (!isfinite(rinf) || rinf > 1e-8 * (binf + 1e-300)))
    {
        int mrc;
        if (wb_on)
        {
            ctx->mf32_active = 0;
            ctx->mf32_disabled = 1;
            mrc = nics_inc_materialize_if_wb(ctx);
            if (mrc == NICS_OK)
                mrc = nics_mf_solve_complex(ctx, b, x, 0);
        }
        else
        {
            mrc = nics_cmf32_materialize_fp64(ctx);
            if (mrc == NICS_OK)
                mrc = nics_mf_solve_complex(ctx, b, x, 0);
        }
        free(b_buf);
        return mrc;
    }

    free(b_buf);
    return (isfinite(rinf) && rinf <= 1e-8 * (binf + 1e-300)) ? NICS_OK : NICS_ERR_NUM_SINGULAR;
}

int nics_cmf32_verify_probe(NicsLUContext *ctx, const _double_t *csr_ax)
{
    _uint_t n, i;
    double *x_t, *b_t, *x_out;
    int max_st, rc;

    if (!ctx || !csr_ax) return NICS_ERR_ARGUMENT;
    n = ctx->n;
    if (n == 0U) return NICS_OK;

    x_t   = (double *)malloc(2U * (size_t)n * sizeof(double));
    b_t   = (double *)malloc(2U * (size_t)n * sizeof(double));
    x_out = (double *)malloc(2U * (size_t)n * sizeof(double));
    if (!x_t || !b_t || !x_out)
    {
        free(x_t); free(b_t); free(x_out);
        return NICS_ERR_OOM;
    }

    for (i = 0; i < n; ++i)
    {
        x_t[2U * i]      = cos(0.73 * (double)i + 0.1);
        x_t[2U * i + 1U] = sin(1.17 * (double)i + 0.3);
    }
    cmf32_matvec_add(ctx, csr_ax, x_t, b_t, 0);

    max_st = (ctx->stat[4] > 0.0 && (ctx->stat[3] / ctx->stat[4]) >= 280.0) ? 4 : 2;
    rc = nics_cmf32_solve_and_refine(ctx, csr_ax, b_t, x_out, 0, max_st);
    free(x_t); free(b_t); free(x_out);
    return rc;
}

int nics_cmf32_materialize_fp64(NicsLUContext *ctx)
{
    const double *ax64;
    int rc;
    if (!ctx || !ctx->mf32_active) return NICS_OK;
    if (!ctx->is_complex || !ctx->mf_is_complex) return NICS_OK;

    ax64 = nics_inc_get_base_ax(ctx);
    ctx->mf32_active = 0;
    ctx->mf32_disabled = 1;
    if (!ax64) return NICS_OK;

    if (ctx->active_threads > 1 && ctx->threads_created && ctx->pool_size > 1)
    {
        int use_t = ctx->active_threads;
        if (use_t > ctx->pool_size) use_t = ctx->pool_size;
        rc = nics_mf_factor_complex_parallel(ctx, ax64, use_t);
    }
    else
    {
        ctx->active_threads = 1;
        rc = nics_mf_factor_complex_serial(ctx, ax64);
    }
    if (rc == NICS_OK)
    {
        ctx->mf_dirty = 1;
        ctx->sn_dirty = 0;
        ctx->det_valid = 0;
        ctx->cond_buf_valid = 0;
    }
    return rc;
}

