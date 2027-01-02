/*
 * hyperlu_internal.h
 *
 * Clean-room open-source C implementation of a parallel sparse direct LU solver
 * compatible with the public NICSLU 202110 API (nicslu.h).
 *
 * Implemented from standard published sparse direct solver algorithms:
 *   - Gilbert-Peierls left-looking sparse LU with Eisenstat-Liu symmetric pruning
 *   - Duff maximum-transversal matching & MC64-style row/col equilibration
 *   - AMD / AMF / fill-aware hybrid ordering variants with parallel selection
 *   - Dynamic dependency-driven multithreaded factorization (POSIX threads)
 *   - Higham 1-norm condition number estimator & extended-precision refinement
 *
 * No proprietary binaries are linked, decompiled, or required.
 */

#ifndef __NICSLU_INTERNAL_H__
#define __NICSLU_INTERNAL_H__

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <errno.h>
#include <time.h>

#if defined(__linux__) || defined(__unix__)
#include <pthread.h>
#include <unistd.h>
#include <sched.h>
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
static inline void nics_futex_wait_eq(volatile int *addr, int expected)
{
    syscall(SYS_futex, (int *)addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
}
static inline void nics_futex_wake_all(volatile int *addr)
{
    syscall(SYS_futex, (int *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
}
#endif

static inline void nics_fast_barrier_wait(volatile int *cnt, volatile int *gen, volatile int *waiters, int nth)
{
    int g = __atomic_load_n(gen, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(cnt, 1, __ATOMIC_ACQ_REL) == nth)
    {
        __atomic_store_n(cnt, 0, __ATOMIC_RELAXED);
        __atomic_add_fetch(gen, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
        if (__atomic_load_n(waiters, __ATOMIC_SEQ_CST) > 0)
            nics_futex_wake_all(gen);
#endif
    }
    else
    {
        int spins = 0;
        while (__atomic_load_n(gen, __ATOMIC_ACQUIRE) == g)
        {
            if (++spins < 2048)
            {
#if defined(__x86_64__) || defined(_M_X64)
                __asm__ __volatile__("pause");
#endif
            }
            else
            {
#if defined(__linux__)
                __atomic_fetch_add(waiters, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(gen, __ATOMIC_SEQ_CST) == g)
                    nics_futex_wait_eq(gen, g);
                __atomic_fetch_sub(waiters, 1, __ATOMIC_RELAXED);
#else
                sched_yield();
                spins = 0;
#endif
            }
        }
    }
}

#include "nicslu.h"

#define NICSLU_CLEAN_VERSION    202110.0
#define NICSLU_CLEAN_BUILD_TIME 20261222.000000

/* Configuration and statistics array lengths */
#define NICSLU_CFG_LEN  32
#define NICSLU_STAT_LEN 32

/* Internal index sentinel */
#define NICS_EMPTY  ((_uint_t)(~(_uint_t)0))
#define NICS_INT_MAX_SAFE \
    (sizeof(_uint_t) == 4 ? (size_t)INT32_MAX : (size_t)(1ULL << 62))

/* Error codes matching nicslu.h */
#define NICS_OK                    0
#define NICS_ERR_NO_LICENSE     -100
#define NICS_ERR_BAD_LICENSE    -101
#define NICS_ERR_EXPIRED        -102
#define NICS_ERR_RESTRICTED     -103
#define NICS_ERR_OTHER_LICENSE  -104
#define NICS_ERR_INVALID_HANDLE   -1
#define NICS_ERR_ARGUMENT         -2
#define NICS_ERR_OOM              -3
#define NICS_ERR_STRUCT_SINGULAR  -4
#define NICS_ERR_NUM_SINGULAR     -5
#define NICS_ERR_INPUT_DATA       -6
#define NICS_ERR_DUPLICATE        -7
#define NICS_ERR_NO_THREADS       -8
#define NICS_ERR_THREAD_FAIL      -9
#define NICS_ERR_NOT_ANALYZED    -10
#define NICS_ERR_NOT_FACTORIZED  -11
#define NICS_ERR_ABNORMAL_VAL    -12
#define NICS_ERR_INT32_OVERFLOW  -13
#define NICS_ERR_FILE_OPEN       -14
#define NICS_ERR_NOT_SUPPORTED   -15
#define NICS_ERR_UNKNOWN        -255

#define NICS_WARN_THREAD_SCHED     1
#define NICS_WARN_STATIC_SCALE     2
#define NICS_WARN_THREADS_EXIST    3
#define NICS_WARN_BAD_FILENAME     4

/* Memory slab chunk for L/U rows (cache-friendly arena) */
typedef struct NicsMemChunk
{
    struct NicsMemChunk *next;
    size_t cap_bytes;
    size_t used_bytes;
    unsigned char data[];
} NicsMemChunk;

typedef struct NicsArena
{
    NicsMemChunk *head;
    NicsMemChunk *curr;
    size_t default_chunk_bytes;
    size_t total_bytes;
} NicsArena;

/* Per-row LU storage in compressed sparse row format */
typedef struct NicsRowFactor
{
    /* L[k, 0..k-1] entries (strictly lower triangular, column indices are pivot steps < k) */
    _uint_t  l_len;
    _uint_t  l_cap;
    _uint_t *l_idx;
    _double_t *l_val; /* l_len doubles (real) or 2*l_len doubles (complex) */

    /* U[k, k..n-1] entries: slot 0 is ALWAYS diagonal U[k, k] (real: 1 double, complex: 2 doubles) */
    _uint_t  u_len; /* includes diagonal slot 0, so u_len >= 1 when factorized */
    _uint_t  u_cap;
    _uint_t *u_idx; /* slot 0 stores k (pivot step), slots 1..u_len-1 store original col indices (or pivot step after finalize) */
    _double_t *u_val;
} NicsRowFactor;

/* Thread pool task modes */
typedef enum
{
    NICS_JOB_NONE = 0,
    NICS_JOB_STOP,
    NICS_JOB_ORDERING,
    NICS_JOB_FACTOR_REAL,
    NICS_JOB_REFACTOR_REAL,
    NICS_JOB_FACTOR_COMPLEX,
    NICS_JOB_REFACTOR_COMPLEX,
    NICS_JOB_MF_REAL,
    NICS_JOB_MF_SOLVE_REAL,
    NICS_JOB_MF_CPLX,
    NICS_JOB_MF_SOLVE_CPLX,
    NICS_JOB_MF_REAL_EXT,
    NICS_JOB_MF_SOLVE_REAL_EXT,
    NICS_JOB_FACTOR_COMPLEX_DYN,
    NICS_JOB_TAIL_DENSE,
    NICS_JOB_ET_CSR,
    NICS_JOB_ET_SOLVE,
    NICS_JOB_MF_PARTIAL,
    NICS_JOB_MF_MWB,
    NICS_JOB_MF32_REAL,
    NICS_JOB_MF32_SOLVE,
    NICS_JOB_CMF32,
    NICS_JOB_CMF32_SOLVE
} NicsJobType;

/* Dense supernode block: consecutive steps [start, start + size)
 * sharing the exact same trailing column list cols[0 .. col_cnt-1] (all >= start+size). */
typedef struct NicsSupernode
{
    _uint_t start;      /* first step index s0 */
    _uint_t size;       /* bs = s1 - s0 (>= 4) */
    _uint_t col_cnt;    /* m = number of shared trailing columns */
    _uint_t stride;     /* padded m (multiple of 4 doubles for AVX2) */
    _uint_t tri_stride; /* padded bs (multiple of 4 doubles for AVX2) */
    _uint_t *cols;      /* length col_cnt: trailing step indices */
    double  *tri;       /* size * tri_stride row-major dense upper triangle U[s0+r, s0+c] */
    double  *u_panel;   /* size * stride row-major dense trailing U[s0+r, cols[q]] */
} NicsSupernode;

typedef struct NicsThreadWork
{
    int tid;
    pthread_t handle;
    struct NicsLUContext *ctx;
    int bound_cpu_count;
    int bound_cpus[64];
    /* Per-thread scratch buffers (allocated lazily) */
    size_t scratch_n;
    _double_t *w_real;
    _double_t *w_imag;
    _double_t *sn_tmp;     /* 32-byte aligned buffer for supernodal AVX2+FMA updates */
    size_t     sn_tmp_cap;
    _uint_t   *sn_rows_buf;
    _double_t *sn_lval_buf;
    size_t     sn_buf_cap;
    _uint_t   *flag;
    _uint_t   *stack;
    _uint_t   *xi;
    _uint_t   *dfs_pos;
    _uint_t   *seen_tag;
    _uint_t    tag_gen;
    int        w_dirty;
    NicsArena  arena;
    /* Per-thread stats */
    double     flops;
    size_t     nnz_l;
    size_t     nnz_u;
    size_t     offdiag_pivots;
    size_t     perturbed_pivots;
    int        status;
    _uint_t    singular_row;
} NicsThreadWork;

/* Ordering candidate result (for parallel best-ordering selection) */
typedef struct NicsOrderCand
{
    int method;         /* _ordering_t */
    int status;
    _uint_t *perm;      /* length n: new_idx -> old_idx (symmetric order of A+A^T) */
    double pred_flops;
    double pred_nnz;
    _uint_t etree_height;
} NicsOrderCand;

/* Main solver handle */
typedef struct NicsLUContext
{
    /* MUST BE FIRST for Itanium C++ ABI INicsLU vtable compatibility! */
    const void *vptr;

    /* Public arrays returned by NicsLU_Initialize */
    _double_t cfg[NICSLU_CFG_LEN];
    _double_t stat[NICSLU_STAT_LEN];
    char last_err[512];

    /* State flags */
    int analyzed;
    int factorized;
    int is_complex;
    int is_column_major;
    int threads_created;
    int num_threads;
    int active_threads;

    /* Matrix dimensions and pattern (always stored internally as CSR of A) */
    _uint_t n;
    size_t nnz;
    _uint_t *a_ai;        /* length nnz, original col indices */
    _uint_t *a_ap;        /* length n+1, CSR row pointers */
    _double_t *a_ax;      /* copy of numeric values used in last analyze/factor */
    _uint_t *csc_to_csr;  /* length nnz, maps CSR index k -> input CSC index (NULL if CSR input) */
    _uint_t *csr_to_csc;  /* optional */
    _double_t *ax_work;   /* temporary CSR values when input is CSC */
    _double_t a_inf_norm; /* infinity norm estimate for perturbation */

    /* Permutations & scaling vectors (length n)
     * Convention:
     *   row_perm[k] = original row r placed at step k
     *   col_perm[k] = original col c placed at step k (from analysis; dynamic pivot may refine)
     *   row_inv[r]  = step k where original row r lives
     *   col_inv[c]  = step k where original col c lives
     *   Scaled permuted matrix B = D_r * P * A * Q * D_c
     *   where B[k, j] = row_scale[r] * A[r, c] * col_scale[c], r=row_perm[k], c=col_perm[j]
     */
    _uint_t *row_perm;
    _uint_t *col_perm;
    _uint_t *row_inv;
    _uint_t *col_inv;
    _uint_t *row_perm_init; /* backup from Analyze (matching + ordering) */
    _uint_t *col_perm_init;
    _double_t *row_scale;   /* static scaling from Analyze */
    _double_t *col_scale;
    _double_t *dyn_rscale;  /* dynamic row scaling from Factorize (length n) */
    _double_t *dyn_rscale_buf;

    /* Dynamic pivoting mappings for current factorization (length n) */
    _uint_t *piv_col;       /* step k -> original col index c */
    _uint_t *col_to_step;   /* original col c -> step k */
    _uint_t *row_order_piv; /* step k -> original row r (matches row_perm) */
    int     *piv_sign;      /* sign tracking for determinant */
    int      perm_parity;   /* +1 or -1 from initial row_perm/col_perm */

    /* Reordered pattern of B (for fast scatter & symmetric analysis) */
    _uint_t *b_ai;          /* length nnz, stores INITIAL col step or original col */
    _uint_t *b_ap;          /* length n+1, row k corresponds to original row row_perm[k] */
    size_t  *b_map;         /* maps b position -> CSR position in a_ax (if CSC converted, a_ax is CSR) */
    _uint_t *b_step;        /* length nnz, precomputed col_to_step[b_ai[p]] for zero-indirection ReFactorize */

    /* Dependency graph / Etree / Level sets for parallel scheduling */
    _uint_t *etree;         /* length n, parent[k] (NICS_EMPTY if root) */
    _uint_t *row_level;     /* length n, topological level (0 = no deps) */
    _uint_t  num_levels;
    _uint_t *level_ptr;     /* length num_levels+1 */
    _uint_t *level_rows;    /* length n, rows grouped by level */
    _uint_t *dep_head;      /* CSR of reverse dependencies: children depending on row j */
    _uint_t *dep_list;      /* length dep_nnz */
    size_t   dep_nnz;
    _uint_t *in_deg_init;   /* length n, number of predecessor rows for row k */
    int      has_sym_deps;  /* 1 if static dep graph valid for refactorization */

    /* Factor storage: row-wise L and U */
    NicsRowFactor *rows;
    _double_t *diag_inv;    /* 1 / U[k,k] (real: n doubles, complex: 2*n doubles) */
    _uint_t *sym_prune;     /* length n, Eisenstat-Liu pruning marker */

    /* Serial workspace (used when running on 1 thread) */
    NicsThreadWork serial_ws;

    /* Snapshot of previous factor timing/nnz for FactorizeMatrix heuristic */
    size_t first_factor_nnz;
    double first_factor_time;
    size_t last_factor_nnz;
    size_t refactor_count_since_gc;

    /* Statistics helpers */
    double total_factor_flops;
    double solve_flops;
    size_t nnz_l;
    size_t nnz_u;
    size_t num_supernodes;
    size_t mem_tracked;
    size_t factor_mem_bytes;

    /* Multi-threading state (Caller-is-tid0 lock-free spin-futex pool) */
    int pool_size;
    NicsThreadWork *workers;
    NicsJobType     job_type;
    int             workers_active;
    _Alignas(64) volatile int par_job_gen;
    _Alignas(64) volatile int par_job_waiters;
    _Alignas(64) volatile int par_done_cnt;
    _Alignas(64) volatile int par_done_gen_sig;
    _Alignas(64) volatile int par_done_waiters;
    _Alignas(64) volatile int stop_pool;

    /* Shared parallel factorization state */
    const _double_t *par_ax;
    _Alignas(64) _uint_t par_next_row;
    _Alignas(64) _uint_t par_safe_done;
    _Alignas(64) _uint_t par_lvl_next;
    _Alignas(64) int     par_barrier_cnt;
    _Alignas(64) int     par_barrier_gen;
    _Alignas(64) int     par_error;
    _uint_t          par_curr_level;
    _uint_t          par_level_end;
    _uint_t          par_rows_done_in_level;
    _uint_t         *par_row_done;      /* atomic generation flags (length n) */
    _uint_t          par_done_gen;      /* current parallel dispatch generation (>= 1) */
    int              par_mode;          /* 1 while executing parallel factor/refactor */
    int              par_need_wait;     /* 0 during wide cluster levels, 1 during pipeline tail */
    _uint_t          par_cluster_end;   /* rows [0..par_cluster_end) use cluster levels */
    _uint_t          par_lvl_start;
    _uint_t          par_lvl_end;
    pthread_mutex_t  par_barrier_mtx;
    pthread_cond_t   par_barrier_cond;
    _uint_t         *par_in_deg;        /* remaining deps (length n) */
    _uint_t         *par_ready_q;       /* circular/flat ready queue (length n) */
    _uint_t          par_q_head;
    _uint_t          par_q_tail;
    int              par_use_pipeline;
    _uint_t          par_singular_row;
    int              par_spin_wait;
    double           par_pivot_tol;
    double           par_perturb_eps;
    int              par_do_dyn_scale;
    NicsOrderCand   *par_order_cands;
    int              par_order_count;
    int              par_order_next;
    int              par_use_metric_nnz;
    _uint_t          par_dense_thresh;
    _uint_t         *par_sym_ap;
    _uint_t         *par_sym_ai;
    const _uint_t   *par_sym_vwgt;
    _uint_t          par_sym_n;
    _uint_t          par_orig_n;
    const _uint_t   *par_mat_ap;
    const _uint_t   *par_mat_ai;
    int              par_is_complex;
    _Alignas(64) volatile int      par_order_abort_nd;
    _Alignas(64) volatile int      par_order_amd_done;
    _Alignas(64) volatile uint64_t par_order_best_fl_bits;
    int                            par_order_amd_total;
    int                            par_order_allow_lb_prune;

    /* Multifrontal supernodal real LU plan (optional fast path) */
    void            *mf_plan;
    int              mf_valid;
    int              mf_dirty;
    int              mf_is_complex;
    int              mf_is_ext;
    int              static_piv_failed;

    /* Two-phase sparse-prefix + dense trailing Schur complement LU (hyperlu_tail_dense.c) */
    void            *tail_dense;
    int              tail_dense_valid;
    int              tail_dense_dirty;

    /* Zero-barrier ETree-Forest CSR LU + parallel solve (hyperlu_et_csr.c) */
    void            *et_csr;
    int              et_csr_valid;

    /* Solve scratch buffers (length n) */
    _double_t *solve_y;
    _double_t *solve_z;
    _double_t *refine_r;
    _double_t *refine_dx;
    _double_t *refine_w;
    _uint_t   *solve_flag;
    _uint_t   *solve_xi;
    _uint_t   *solve_stk;
    /* Sparse CSC of L^T/U^T built lazily for ConditionNumber */
    int        cond_buf_valid;
    size_t     cond_l_nnz;
    size_t     cond_u_nnz;

    /* Cached determinant info */
    double det_coef[2];
    double det_expn;
    int    det_valid;

    /* For Solve/Refine check on non-null factorized pattern */
    int    has_pivoted_since_analyze;
    _double_t *a_norm_col;
    _double_t  first_diag_min_ratio;
    int        need_full_factor_flag;
    int        has_static_scale;

    /* Factor memory pool for ReFactorize (flat arrays when finalized) */
    int        use_flat_lu;
    _uint_t   *lu_l_ap;
    _uint_t   *lu_l_ai;
    _double_t *lu_l_ax;
    _uint_t   *lu_u_ap;
    _uint_t   *lu_u_ai;
    _double_t *lu_u_ax;
    size_t     flat_l_cap;
    size_t     flat_u_cap;
    size_t     flat_alloc_bytes;

    /* Supernode table for adaptive AVX2+FMA panel factorization & refactorization */
    _uint_t        sn_count;
    NicsSupernode *sns;
    _int_t        *row_to_sn;    /* length n: -1 if scalar row, else supernode id */
    int            sn_dirty;     /* 1 if latest U values live in sns[] and need sync for GetFactors */
    size_t         sn_alloc_bytes;
    int            has_sym_lu;   /* 1 if static symbolic LU + supernodes prebuilt in Analyze */
    int            par_check_piv_stab; /* 1 during Factorize fast path to trigger pivot fallback */

    /* True Block Triangular Form (BTF) decomposition for coupled/decoupled SCC blocks */
    int        btf_active;       /* 1 if BTF block-lower-triangular decomposition is active */
    int        btf_has_f;        /* 1 if off-diagonal cross-block matrix F is non-empty */
    _uint_t    btf_nblocks;
    _uint_t   *btf_ptr;          /* length btf_nblocks + 1: step range [btf_ptr[b], btf_ptr[b+1]) */
    _uint_t   *btf_blk_of;       /* length n: original col index c -> block id */
    _uint_t   *btf_f_ap;         /* length n + 1: CSR of off-diagonal cross-block entries F */
    _uint_t   *btf_f_ai;         /* length btf_f_nnz: original col index c */
    _uint_t   *btf_f_step;       /* length btf_f_nnz: step index col_to_step[c] */
    size_t    *btf_f_map;        /* length btf_f_nnz: index into CSR ax */
    _double_t *btf_f_ax;         /* length btf_f_nnz * (is_complex ? 2 : 1): scaled values */
    size_t     btf_f_nnz;

    /* Memory accounting helper */
    size_t misc_mem_bytes;

    /* Compiled direct-address local-row refactor tape (hyperlu_et_csr.c) */
    void            *cdt_csr;
    int              cdt_csr_state; /* 0 = unbuilt, 1 = valid, -1 = ineligible/failed */
    _Alignas(64) int par_barrier_waiters;
    int              sym_lu_exact_sym;

    /* Incremental partial-update reuse engine (hyperlu_inc.c) */
    void            *inc_state;

    /* Mixed-precision FP32 MF + FP64 IR state (Wave 8A) */
    int              mf32_active;
    int              mf32_disabled;
    int              mf32_verified;

    /* Opt-in Track B solve-only reuse state (hyperlu_reuse_solve.c) */
    void            *reuse_state;
} NicsLUContext;

/* Inline helpers */
static inline double nics_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void nics_set_err(NicsLUContext *ctx, const char *msg)
{
    if (ctx && msg)
    {
        snprintf(ctx->last_err, sizeof(ctx->last_err), "%s", msg);
    }
}

static inline int nics_is_bad_double(double v)
{
    return isnan(v) || isinf(v);
}

static inline double nics_cabs2(double re, double im)
{
    return re * re + im * im;
}

static inline double nics_cabs(double re, double im)
{
    return hypot(re, im);
}

static inline void nics_cmul(double ar, double ai, double br, double bi, double *rr, double *ri)
{
    *rr = ar * br - ai * bi;
    *ri = ar * bi + ai * br;
}

static inline void nics_cdiv(double ar, double ai, double br, double bi, double *rr, double *ri)
{
    /* Smith's formula to avoid overflow/underflow */
    if (fabs(br) >= fabs(bi))
    {
        double r = bi / br;
        double den = br + bi * r;
        *rr = (ar + ai * r) / den;
        *ri = (ai - ar * r) / den;
    }
    else
    {
        double r = br / bi;
        double den = bi + br * r;
        *rr = (ar * r + ai) / den;
        *ri = (ai * r - ar) / den;
    }
}

/* Tracked allocation helpers */
void *nics_malloc(NicsLUContext *ctx, size_t bytes);
void *nics_calloc(NicsLUContext *ctx, size_t count, size_t elem_size);
void *nics_realloc(NicsLUContext *ctx, void *ptr, size_t old_bytes, size_t new_bytes);
void  nics_free(NicsLUContext *ctx, void *ptr, size_t bytes);

/* Arena helpers */
void  nics_arena_init(NicsArena *a, size_t default_chunk_bytes);
void *nics_arena_alloc(NicsArena *a, size_t bytes, size_t align);
void  nics_arena_reset(NicsArena *a);
void  nics_arena_destroy(NicsArena *a);

/* Thread workspace helpers */
int  nics_ws_ensure(NicsThreadWork *ws, _uint_t n, int is_complex);
void nics_ws_destroy(NicsThreadWork *ws);

/* Ordering, matching, scaling (nicslu_order.c) */
int  nics_check_matrix(_uint_t n, const _double_t *ax, const _uint_t *ai, const _uint_t *ap,
                       int is_complex, size_t *out_nnz, char *errbuf, size_t errlen);
int  nics_max_matching(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                       _uint_t *row_match, _uint_t *col_match, _uint_t *sing_row);
/* Iterative Tarjan SCC on matched matrix (row = col_match[c]):
 * returns block_cnt, perm[0..n-1] in reverse topological (block upper-triangular) order,
 * and block_ptr[0..block_cnt] delimiting each diagonal SCC block. */
int  nics_btf_scc(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                  const _uint_t *col_match, _uint_t *perm, _uint_t *block_ptr,
                  _uint_t *out_nblocks);
int  nics_static_scaling(_uint_t n, const _uint_t *ap, const _uint_t *ai, const _double_t *ax,
                         int is_complex, _uint_t *row_perm, _uint_t *col_perm,
                         _double_t *row_scale, _double_t *col_scale, int use_matching);
int  nics_build_sym_pattern(_uint_t n, const _uint_t *ap, const _uint_t *ai,
                            const _uint_t *row_perm, const _uint_t *col_perm,
                            _uint_t **out_ap, _uint_t **out_ai);
#define NICS_ERR_CANCELLED (-99)

typedef struct NicsCompGraph
{
    int      active;
    _uint_t  orig_n;
    _uint_t  n_comp;
    _uint_t *ap;
    _uint_t *ai;
    _uint_t *vwgt;
    _uint_t *g_head;
    _uint_t *g_next;
} NicsCompGraph;

int  nics_compress_sym_graph(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                             NicsCompGraph *cg);
void nics_expand_comp_perm(const NicsCompGraph *cg, const _uint_t *c_perm, _uint_t *perm_out);
void nics_free_comp_graph(NicsCompGraph *cg);

int  nics_compute_ordering(int method, _uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                           _uint_t dense_thresh, _uint_t *perm);
int  nics_compute_ordering_and_cost(int method, _uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                    _uint_t dense_thresh, _uint_t *perm,
                                    _uint_t *out_etree_h, double *out_flops, double *out_nnz);
int  nics_compute_ordering_and_cost_w(int method, _uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                      const _uint_t *init_nv, _uint_t orig_n, _uint_t dense_thresh,
                                      _uint_t *perm, _uint_t *out_etree_h, double *out_flops, double *out_nnz,
                                      const volatile uint64_t *best_fl_bits, const volatile int *abort_nd);
int  nics_estimate_ordering_cost(_uint_t n, const _uint_t *sym_ap, const _uint_t *sym_ai,
                                 const _uint_t *perm,
                                 _uint_t *out_etree_h, double *out_flops, double *out_nnz);
int  nics_run_ordering_candidate(NicsLUContext *ctx, NicsOrderCand *cand);

/* Symbolic / dependency graph (nicslu_symbolic.c) */
int  nics_build_csc_to_csr_map(_uint_t n, const _uint_t *csc_ap, const _uint_t *csc_ai,
                               _uint_t **out_csr_ap, _uint_t **out_csr_ai, _uint_t **out_csc_to_csr);
int  nics_build_reordered_b(NicsLUContext *ctx);
int  nics_build_etree_and_levels(NicsLUContext *ctx, _uint_t *sym_ap, _uint_t *sym_ai);
int  nics_build_refactor_deps(NicsLUContext *ctx);
void nics_compute_parity(NicsLUContext *ctx);
void nics_reset_factors(NicsLUContext *ctx);
int  nics_flatten_factors(NicsLUContext *ctx);
int  nics_build_supernodes(NicsLUContext *ctx);
void nics_try_build_mf(NicsLUContext *ctx);
void nics_free_supernodes(NicsLUContext *ctx);
void nics_sync_sn_to_flat_u(NicsLUContext *ctx);
int  nics_symbolic_lu_static(NicsLUContext *ctx);
void nics_btf_update_f_steps(NicsLUContext *ctx);
void nics_btf_update_f_values(NicsLUContext *ctx, const _double_t *ax);

/* Factor & refactor kernels (nicslu_factor_real.c, nicslu_factor_complex.c) */
int  nics_factorize_real_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_refactorize_real_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_factorize_real_row(NicsLUContext *ctx, NicsThreadWork *ws,
                             const _double_t *ax, _uint_t k);
int  nics_refactorize_real_row(NicsLUContext *ctx, NicsThreadWork *ws,
                               const _double_t *ax, _uint_t k);

int  nics_factorize_complex_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_factorize_complex_parallel_dyn(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_factorize_complex_dyn_worker(NicsLUContext *ctx, NicsThreadWork *ws);
int  nics_refactorize_complex_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_factorize_complex_row(NicsLUContext *ctx, NicsThreadWork *ws,
                                const _double_t *ax, _uint_t k);
int  nics_refactorize_complex_row(NicsLUContext *ctx, NicsThreadWork *ws,
                                  const _double_t *ax, _uint_t k);

/* Compressed symmetric supernodal symbolic skeleton (built in O(nnz(A) + sum m_s)) */
typedef struct NicsSymSkel
{
    _uint_t  n;
    _uint_t  nsn;
    _uint_t *s0;        /* nsn */
    _uint_t *bs;        /* nsn */
    _uint_t *m;         /* nsn */
    _uint_t *r2s;       /* n */
    _uint_t *cols_off;  /* nsn + 1 */
    _uint_t *cols_pool; /* cols_off[nsn], sorted ascending per supernode */
    size_t   nnz_l;     /* exact nnz(L) incl. diag == nnz(U) */
    double   tot_flops; /* exact structural flops */
} NicsSymSkel;

/* On-demand exact symmetric-envelope CSR pattern materializer for cold APIs */
int  nics_materialize_sym_flat_pattern(NicsLUContext *ctx);

/* Multifrontal supernodal real LU engine (nicslu_mf_real.c) */
int  nics_mf_build(NicsLUContext *ctx);
int  nics_mf_build_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel);
void nics_mf_free(NicsLUContext *ctx);
int  nics_mf_factor_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_mf_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_mf_worker_entry(NicsLUContext *ctx, int tid);
void nics_mf_solve_worker_entry(NicsLUContext *ctx, int tid);
int  nics_mf_solve_real(NicsLUContext *ctx, const double *b, double *x, int trans);
void nics_mf_sync_to_flat_lu(NicsLUContext *ctx);

/* Multifrontal supernodal complex LU engine (nicslu_mf_complex.c) */
int  nics_mf_build_complex(NicsLUContext *ctx);
int  nics_mf_build_complex_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel);
void nics_mf_free_complex(NicsLUContext *ctx);
int  nics_mf_factor_complex_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_mf_factor_complex_parallel(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_mf_worker_complex_entry(NicsLUContext *ctx, int tid);
void nics_mf_solve_complex_worker_entry(NicsLUContext *ctx, int tid);
int  nics_mf_solve_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans);
void nics_mf_sync_complex_to_flat(NicsLUContext *ctx);

/* Extended Real Multifrontal AVX-512F engine for BTF, scaled, and asymmetric real matrices (nicslu_mf_real_ext.c) */
int  nics_mf_build_real_ext(NicsLUContext *ctx);
int  nics_mf_build_real_ext_from_skel(NicsLUContext *ctx, const NicsSymSkel *skel);
void nics_mf_free_real_ext(NicsLUContext *ctx);
int  nics_mf_factor_real_ext_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_mf_factor_real_ext_parallel(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_mf_worker_real_ext_entry(NicsLUContext *ctx, int tid);
void nics_mf_solve_real_ext_worker_entry(NicsLUContext *ctx, int tid);
int  nics_mf_solve_real_ext(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans);
void nics_mf_sync_real_ext_to_flat(NicsLUContext *ctx);
int  nics_mf_real_ext_is_flat(const NicsLUContext *ctx);

/* Two-phase sparse-prefix + dense trailing Schur complement LU (hyperlu_tail_dense.c) */
int  nics_td_build(NicsLUContext *ctx);
void nics_td_free(NicsLUContext *ctx);
int  nics_td_factor(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_td_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws);
int  nics_td_solve(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_td_is_fp32(const NicsLUContext *ctx);
int  nics_td_solve_raw(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_td_solve_and_refine(NicsLUContext *ctx, const _double_t *base_ax, const _double_t *b, _double_t *x, int max_ir);
void nics_td_sync_to_flat(NicsLUContext *ctx);

/* Zero-barrier ETree-Forest CSR LU + parallel solve (hyperlu_et_csr.c) */
int  nics_et_build(NicsLUContext *ctx);
void nics_et_free(NicsLUContext *ctx);
int  nics_et_factor(NicsLUContext *ctx, const _double_t *ax, int threads, int check_stab);
int  nics_et_factor_partial(NicsLUContext *ctx, const _double_t *ax, int threads,
                            const _uint_t *chg_rows, _uint_t n_chg_rows, int *did_partial);
void nics_et_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws);
int  nics_et_solve(NicsLUContext *ctx, const _double_t *b, _double_t *x);
void nics_et_solve_worker_entry(NicsLUContext *ctx, NicsThreadWork *ws);
int  nics_cdt_build(NicsLUContext *ctx);
void nics_cdt_free(NicsLUContext *ctx);
int  nics_cdt_factor_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_cdt_factor_row_list(NicsLUContext *ctx, const _double_t *ax, const _uint_t *rows, _uint_t nrows);

/* MF real partial subtree / lazy spine-CB recompute & Middle-Woodbury (hyperlu_mf_real.c) */
int  nics_mf_factor_partial_real(NicsLUContext *ctx, const _double_t *ax, int threads,
                                 const _uint_t *chg_rows, _uint_t n_chg_rows,
                                 const _uint_t *chg_cols, _uint_t n_chg_cols,
                                 int *did_partial);
void nics_mf_partial_worker_entry(NicsLUContext *ctx, int tid);
void nics_mf_invalidate_lazy_cb(NicsLUContext *ctx);
double nics_mf_mwb_path_flops(NicsLUContext *ctx, _uint_t step_k, double *out_total_fl);
double nics_mf_mwb_vec_dot(const NicsLUContext *ctx,
                           const _uint_t *sns_a, const double *vals_a, _uint_t n_a,
                           const _uint_t *sns_b, const double *vals_b, _uint_t n_b);
double nics_mf_mwb_vec_dot_y(const NicsLUContext *ctx,
                             const _uint_t *sns, const double *vals, _uint_t n_sn,
                             const double *y);
void nics_mf_mwb_vec_axpy_y(const NicsLUContext *ctx,
                            const _uint_t *sns, const double *vals, _uint_t n_sn,
                            double alpha, double *y);
int  nics_mf_mwb_run_batch(NicsLUContext *ctx, int threads,
                           const _uint_t *steps, const uint8_t *is_ut, int n_tasks,
                           _uint_t **out_sns, double **out_vals,
                           _uint_t *out_nsn, _uint_t *out_len);
void nics_mf_mwb_worker_entry(NicsLUContext *ctx, int tid);

/* Mixed-precision FP32 MF + FP64 IR / GMRES(6)-IR (hyperlu_mf_real.c) */
int  nics_mf32_factor_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_mf32_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_mf32_worker_entry(NicsLUContext *ctx, int tid);
void nics_mf32_solve_worker_entry(NicsLUContext *ctx, int tid);
int  nics_mf32_solve_raw(NicsLUContext *ctx, const double *b, double *x, int trans);
int  nics_mf32_solve_and_refine(NicsLUContext *ctx, const double *ax64, const double *b, double *x,
                                int allow_fallback, int max_steps_override);
int  nics_mf32_verify_probe(NicsLUContext *ctx, const double *csr_ax);
int  nics_mf32_materialize_fp64(NicsLUContext *ctx);
double nics_mf32_mwb_entry_scale(const NicsLUContext *ctx, _uint_t step_r, _uint_t step_c);

/* Mixed-precision FP32 split-complex MF + FP64 complex IR / GMRES(6)-IR (hyperlu_mf_complex.c) */
int  nics_cmf32_factor_serial(NicsLUContext *ctx, const _double_t *ax);
int  nics_cmf32_factor_parallel(NicsLUContext *ctx, const _double_t *ax, int threads);
void nics_cmf32_worker_entry(NicsLUContext *ctx, int tid);
void nics_cmf32_solve_worker_entry(NicsLUContext *ctx, int tid);
int  nics_cmf32_solve_raw(NicsLUContext *ctx, const _double_t *b, _double_t *x, int trans);
int  nics_cmf32_solve_and_refine(NicsLUContext *ctx, const _double_t *ax64, const _double_t *b,
                                 _double_t *x, int allow_fb, int max_st);
int  nics_cmf32_verify_probe(NicsLUContext *ctx, const _double_t *csr_ax);
int  nics_cmf32_materialize_fp64(NicsLUContext *ctx);

/* Incremental partial-update reuse engine (hyperlu_inc.c) */
void nics_inc_free(NicsLUContext *ctx);
void nics_inc_invalidate_pattern(NicsLUContext *ctx);
void nics_inc_commit_base(NicsLUContext *ctx, const _double_t *csr_ax, double rf_sec, int mf_sub_cbs_valid);
void nics_inc_record_solve_time(NicsLUContext *ctx, double sol_sec);
const _double_t *nics_inc_get_base_ax(const NicsLUContext *ctx);
void nics_inc_mwb_sub_ax(const NicsLUContext *ctx, const double *x, double *r);
void nics_inc_mwb_add_ax(const NicsLUContext *ctx, const double *x, double *y);
int  nics_inc_wb_active(const NicsLUContext *ctx);
int  nics_inc_wb_apply(NicsLUContext *ctx, _double_t *x);
void nics_inc_wb_add_ax(const NicsLUContext *ctx, const _double_t *x, _double_t *y, int subtract);
int  nics_inc_mwb_active(const NicsLUContext *ctx);
void nics_inc_mwb_apply_y(const NicsLUContext *ctx, double *y);
int  nics_inc_materialize_if_wb(NicsLUContext *ctx);
int  nics_inc_try_refactor(NicsLUContext *ctx, const _double_t *csr_ax, int use_t, int *handled);
int  nics_inc_try_fast_lowrank(NicsLUContext *ctx, const _double_t *csr_ax, int use_t, int *handled);

/* Opt-in Track B solve-only reuse engine (hyperlu_reuse_solve.c) */
void nics_reuse_solve_free(NicsLUContext *ctx);
void nics_reuse_solve_on_factor(NicsLUContext *ctx, double fac_sec);
void nics_reuse_solve_record_x(NicsLUContext *ctx, const _double_t *x, double sol_sec);

/* Parallel dispatcher (nicslu_parallel.c) */
int  nics_parallel_dispatch(NicsLUContext *ctx, NicsJobType job);
void nics_worker_main_entry(NicsThreadWork *ws);

/* Solve / diagnostics (nicslu_solve.c) */
int  nics_ensure_solve_bufs(NicsLUContext *ctx);
int  nics_solve_real(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_solve_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_solve_base(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_solve_base_unit(NicsLUContext *ctx, _uint_t orig_r, _double_t *x, _double_t *unit_rhs);
int  nics_solve_trans_real(NicsLUContext *ctx, const _double_t *b, _double_t *x);
int  nics_solve_trans_complex(NicsLUContext *ctx, const _double_t *b, _double_t *x);

/* C++ ABI vtable (nicslu_vtable.c) */
const void *nics_get_cpp_vtable(void);

int nics_mc64_matching(
    _uint_t n,
    const _uint_t *ap,
    const _uint_t *ai,
    const _double_t *ax,
    int is_complex,
    _uint_t *row_match,
    _uint_t *col_match,
    _double_t *row_scale,
    _double_t *col_scale,
    _uint_t *out_sing_row,
    int *out_used_mc64);

int nics_colamd_order(
    _uint_t n,
    const _uint_t *bp,
    const _uint_t *bi,
    int transpose,
    double dense_thresh,
    _uint_t *perm_out);

int nics_camd_order(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *cset,
    _uint_t num_csets,
    double dense_thresh,
    _uint_t *perm_out);

int nics_camd_order_w(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *cset,
    _uint_t num_csets,
    const _uint_t *init_vwgt,
    _uint_t orig_n,
    double dense_thresh,
    _uint_t *perm_out,
    const volatile int *abort_flag);

#define NICS_ORD_ND 10

int nics_nd_camd_order(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    double dense_thresh,
    _uint_t *perm_out);

int nics_nd_camd_order_w(
    _uint_t n,
    const _uint_t *sym_ap,
    const _uint_t *sym_ai,
    const _uint_t *init_vwgt,
    _uint_t orig_n,
    double dense_thresh,
    _uint_t *perm_out,
    const volatile int *abort_flag);

#endif /* __NICSLU_INTERNAL_H__ */
