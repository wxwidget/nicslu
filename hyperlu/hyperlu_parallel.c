/*
 * nicslu_parallel.c
 *
 * Persistent pthread worker pool with:
 *   - Parallel best-ordering selection
 *   - Adaptive dynamic DAG scheduling (cluster + pipeline modes)
 *     inspired by Chen et al. TCAD 2013
 *   - Zero-contention per-row execution with acquire/release row-done flags
 */

#include "hyperlu_internal.h"

static void run_worker_job(NicsThreadWork *ws, NicsJobType job)
{
    NicsLUContext *ctx = ws->ctx;
    _uint_t n = ctx->n;

    if (job == NICS_JOB_ORDERING)
    {
        for (;;)
        {
            int idx = __atomic_fetch_add(&ctx->par_order_next, 1, __ATOMIC_RELAXED);
            if (idx >= ctx->par_order_count) break;
            nics_run_ordering_candidate(ctx, &ctx->par_order_cands[idx]);
        }
        return;
    }

    if (job == NICS_JOB_MF_REAL)
    {
        nics_mf_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_PARTIAL)
    {
        nics_mf_partial_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_MWB)
    {
        nics_mf_mwb_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF32_REAL)
    {
        nics_mf32_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF32_SOLVE)
    {
        nics_mf32_solve_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_CMF32)
    {
        nics_cmf32_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_CMF32_SOLVE)
    {
        nics_cmf32_solve_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_SOLVE_REAL)
    {
        nics_mf_solve_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_CPLX)
    {
        nics_mf_worker_complex_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_SOLVE_CPLX)
    {
        nics_mf_solve_complex_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_REAL_EXT)
    {
        nics_mf_worker_real_ext_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_MF_SOLVE_REAL_EXT)
    {
        nics_mf_solve_real_ext_worker_entry(ctx, ws->tid);
        return;
    }

    if (job == NICS_JOB_FACTOR_COMPLEX_DYN)
    {
        nics_factorize_complex_dyn_worker(ctx, ws);
        return;
    }

    if (job == NICS_JOB_TAIL_DENSE)
    {
        nics_td_worker_entry(ctx, ws);
        return;
    }

    if (job == NICS_JOB_ET_CSR)
    {
        nics_et_worker_entry(ctx, ws);
        return;
    }

    if (job == NICS_JOB_ET_SOLVE)
    {
        nics_et_solve_worker_entry(ctx, ws);
        return;
    }

    /* Factorization / Refactorization */
    {
        int is_cplx = (job == NICS_JOB_FACTOR_COMPLEX || job == NICS_JOB_REFACTOR_COMPLEX);
        int is_refac = (job == NICS_JOB_REFACTOR_REAL || job == NICS_JOB_REFACTOR_COMPLEX);
        int rc = nics_ws_ensure(ws, n, is_cplx);
        if (rc != NICS_OK)
        {
            int expected = NICS_OK;
            __atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
            return;
        }
        if (is_refac && !is_cplx && n > 0 && ws->w_dirty)
            memset(ws->w_real, 0, (size_t)n * sizeof(_double_t));
        ws->w_dirty = 1;

        ws->flops = 0.0;
        ws->nnz_l = 0;
        ws->nnz_u = 0;
        ws->offdiag_pivots = 0;
        ws->perturbed_pivots = 0;
        ws->status = NICS_OK;

        /*
         * Two-Mode Adaptive Dynamic Scheduling (Chen et al., TCAD 2013):
         *   Phase A (Cluster Mode): Wide levels (size >= 12 * threads) have ZERO
         *     inter-row dependencies within a level. Workers grab cache-friendly
         *     chunks of rows with zero atomic dependency waits, then sync via a
         *     fast atomic sense-reversing spin barrier.
         *   Phase B (Pipeline Mode): Once the frontier narrows near the top of the
         *     elimination tree, switch permanently to lock-free dynamic pipelining
         *     with per-row acquire/release `par_row_done[j]` flags.
         */
        {
            _uint_t lv;
            _uint_t n_lv = ctx->num_levels;
            int n_act = ctx->workers_active;
            _uint_t cluster_thresh = (_uint_t)(n_act * 24);
            _uint_t pipe_start = n;
            _uint_t done_gen = ctx->par_done_gen;
            int my_gen = 0;

            /* Phase A: Cluster mode over wide levels */
            for (lv = 0; lv < n_lv; ++lv)
            {
                _uint_t ls = ctx->level_ptr[lv];
                _uint_t le = ctx->level_ptr[lv + 1];
                _uint_t lsz = le - ls;
                _uint_t chunk;
                if (lsz < cluster_thresh)
                {
                    pipe_start = ls;
                    break;
                }
                chunk = lsz / (_uint_t)(n_act * 3);
                if (chunk < 1) chunk = 1;
                if (chunk > 64) chunk = 64;

                /* Deadlock-free hybrid spin-futex barrier: last arriving thread sets level state before release */
                {
                    int target_gen = my_gen + 1;
                    if (__atomic_add_fetch(&ctx->par_barrier_cnt, 1, __ATOMIC_ACQ_REL) == n_act)
                    {
                        ctx->par_need_wait = 0;
                        __atomic_store_n(&ctx->par_lvl_next, ls, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_cnt, 0, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_gen, target_gen, __ATOMIC_SEQ_CST);
#if defined(__linux__)
                        if (__atomic_load_n(&ctx->par_barrier_waiters, __ATOMIC_SEQ_CST) > 0)
                            nics_futex_wake_all(&ctx->par_barrier_gen);
#endif
                    }
                    else
                    {
                        int spins = 0;
                        while (__atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_ACQUIRE) < target_gen)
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
                                __atomic_fetch_add(&ctx->par_barrier_waiters, 1, __ATOMIC_SEQ_CST);
                                int cur_g = __atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_SEQ_CST);
                                if (cur_g < target_gen)
                                    nics_futex_wait_eq(&ctx->par_barrier_gen, cur_g);
                                __atomic_fetch_sub(&ctx->par_barrier_waiters, 1, __ATOMIC_RELAXED);
#else
                                sched_yield();
                                spins = 0;
#endif
                            }
                        }
                    }
                    my_gen = target_gen;
                }

                for (;;)
                {
                    _uint_t p0, p1, p;
                    if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != NICS_OK)
                        break;
                    p0 = __atomic_fetch_add(&ctx->par_lvl_next, chunk, __ATOMIC_RELAXED);
                    if (p0 >= le) break;
                    p1 = p0 + chunk;
                    if (p1 > le) p1 = le;
                    for (p = p0; p < p1; ++p)
                    {
                        _uint_t k = ctx->level_rows[p];
                        if (is_refac)
                            rc = is_cplx ? nics_refactorize_complex_row(ctx, ws, ctx->par_ax, k)
                                         : nics_refactorize_real_row(ctx, ws, ctx->par_ax, k);
                        else
                            rc = is_cplx ? nics_factorize_complex_row(ctx, ws, ctx->par_ax, k)
                                         : nics_factorize_real_row(ctx, ws, ctx->par_ax, k);
                        if (rc != NICS_OK)
                        {
                            int expected = NICS_OK;
                            if (__atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                                            __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                                ctx->par_singular_row = ws->singular_row;
                            break;
                        }
                        /* Mark done with generation stamp (read by pipeline tail) */
                        __atomic_store_n(&ctx->par_row_done[k], done_gen, __ATOMIC_RELAXED);
                    }
                }
            }

            /* Phase B: Barrier, then lock-free dynamic pipeline over remaining rows [pipe_start..n) */
            if (pipe_start < n)
            {
                {
                    int target_gen = my_gen + 1;
                    if (__atomic_add_fetch(&ctx->par_barrier_cnt, 1, __ATOMIC_ACQ_REL) == n_act)
                    {
                        ctx->par_need_wait = 1;
                        __atomic_store_n(&ctx->par_next_row, pipe_start, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_cnt, 0, __ATOMIC_RELAXED);
                        __atomic_store_n(&ctx->par_barrier_gen, target_gen, __ATOMIC_SEQ_CST);
#if defined(__linux__)
                        if (__atomic_load_n(&ctx->par_barrier_waiters, __ATOMIC_SEQ_CST) > 0)
                            nics_futex_wake_all(&ctx->par_barrier_gen);
#endif
                    }
                    else
                    {
                        int spins = 0;
                        while (__atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_ACQUIRE) < target_gen)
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
                                __atomic_fetch_add(&ctx->par_barrier_waiters, 1, __ATOMIC_SEQ_CST);
                                int cur_g = __atomic_load_n(&ctx->par_barrier_gen, __ATOMIC_SEQ_CST);
                                if (cur_g < target_gen)
                                    nics_futex_wait_eq(&ctx->par_barrier_gen, cur_g);
                                __atomic_fetch_sub(&ctx->par_barrier_waiters, 1, __ATOMIC_RELAXED);
#else
                                sched_yield();
                                spins = 0;
#endif
                            }
                        }
                    }
                    my_gen = target_gen;
                }

                for (;;)
                {
                    _uint_t pos, k;
                    if (__atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) != NICS_OK)
                        break;
                    pos = __atomic_fetch_add(&ctx->par_next_row, 1, __ATOMIC_RELAXED);
                    if (pos >= n) break;
                    k = ctx->level_rows[pos];
                    if (is_refac)
                        rc = is_cplx ? nics_refactorize_complex_row(ctx, ws, ctx->par_ax, k)
                                     : nics_refactorize_real_row(ctx, ws, ctx->par_ax, k);
                    else
                        rc = is_cplx ? nics_factorize_complex_row(ctx, ws, ctx->par_ax, k)
                                     : nics_factorize_real_row(ctx, ws, ctx->par_ax, k);
                    if (rc != NICS_OK)
                    {
                        int expected = NICS_OK;
                        if (__atomic_compare_exchange_n(&ctx->par_error, &expected, rc, 0,
                                                        __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
                            ctx->par_singular_row = ws->singular_row;
                        break;
                    }
                    __atomic_store_n(&ctx->par_row_done[k], done_gen, __ATOMIC_RELEASE);
                }
            }
            if (is_refac && !is_cplx && __atomic_load_n(&ctx->par_error, __ATOMIC_RELAXED) == NICS_OK)
                ws->w_dirty = 0;
        }
    }
}

void nics_worker_main_entry(NicsThreadWork *ws)
{
    NicsLUContext *ctx = ws->ctx;
    int last_gen = 0;

    for (;;)
    {
        int cur_gen;
        int spins = 0;
        for (;;)
        {
            cur_gen = __atomic_load_n(&ctx->par_job_gen, __ATOMIC_ACQUIRE);
            if (cur_gen != last_gen) break;
            if (++spins < 8192)
            {
#if defined(__x86_64__) || defined(_M_X64)
                __asm__ __volatile__("pause");
#endif
            }
            else
            {
#if defined(__linux__)
                __atomic_fetch_add(&ctx->par_job_waiters, 1, __ATOMIC_SEQ_CST);
                cur_gen = __atomic_load_n(&ctx->par_job_gen, __ATOMIC_SEQ_CST);
                if (cur_gen == last_gen)
                    nics_futex_wait_eq(&ctx->par_job_gen, last_gen);
                __atomic_fetch_sub(&ctx->par_job_waiters, 1, __ATOMIC_RELAXED);
                spins = 0;
#else
                sched_yield();
                spins = 0;
#endif
            }
        }
        last_gen = cur_gen;

        if (__atomic_load_n(&ctx->stop_pool, __ATOMIC_ACQUIRE) || ctx->job_type == NICS_JOB_STOP)
            break;

        NicsJobType job = ctx->job_type;
        int n_act = ctx->workers_active;

        if (ws->tid < n_act)
        {
            run_worker_job(ws, job);
        }

        /* Every background worker (1..pool_size-1) always checks in so caller sync is race-free */
        if (__atomic_add_fetch(&ctx->par_done_cnt, 1, __ATOMIC_ACQ_REL) == ctx->pool_size - 1)
        {
            __atomic_add_fetch(&ctx->par_done_gen_sig, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
            if (__atomic_load_n(&ctx->par_done_waiters, __ATOMIC_SEQ_CST) > 0)
                nics_futex_wake_all(&ctx->par_done_gen_sig);
#endif
        }
    }
}

static void *worker_thread_trampoline(void *arg)
{
    NicsThreadWork *ws = (NicsThreadWork *)arg;
    nics_worker_main_entry(ws);
    return NULL;
}

int NicsLU_CreateThreads(INicsLU inst, int threads)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    long ncpu;
    int i;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (ctx->threads_created) return NICS_WARN_THREADS_EXIST;

    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (threads < 0 || threads > (int)ncpu * 2)
    {
        nics_set_err(ctx, "invalid thread count");
        return NICS_ERR_ARGUMENT;
    }
    if (threads == 0) threads = (int)ncpu;
    if (threads > 256) threads = 256;

    ctx->pool_size = threads;
    ctx->workers = (NicsThreadWork *)nics_calloc(ctx, (size_t)threads, sizeof(NicsThreadWork));
    if (!ctx->workers) return NICS_ERR_OOM;

    ctx->job_type = NICS_JOB_NONE;
    ctx->par_job_gen = 0;
    ctx->par_job_waiters = 0;
    ctx->par_done_cnt = 0;
    ctx->par_done_gen_sig = 0;
    ctx->par_done_waiters = 0;
    ctx->stop_pool = 0;

    /* Caller thread executes tid == 0 directly; spawn background workers tid = 1..threads-1 */
    ctx->workers[0].tid = 0;
    ctx->workers[0].ctx = ctx;
    ctx->workers[0].handle = pthread_self();
    nics_arena_init(&ctx->workers[0].arena, 256 * 1024);

    for (i = 1; i < threads; ++i)
    {
        ctx->workers[i].tid = i;
        ctx->workers[i].ctx = ctx;
        nics_arena_init(&ctx->workers[i].arena, 256 * 1024);
        if (pthread_create(&ctx->workers[i].handle, NULL, worker_thread_trampoline, &ctx->workers[i]) != 0)
        {
            int j;
            __atomic_store_n(&ctx->stop_pool, 1, __ATOMIC_RELEASE);
            ctx->job_type = NICS_JOB_STOP;
            __atomic_add_fetch(&ctx->par_job_gen, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
            if (i > 1) nics_futex_wake_all(&ctx->par_job_gen);
#endif
            for (j = 1; j < i; ++j)
                pthread_join(ctx->workers[j].handle, NULL);
            for (j = 0; j < i; ++j)
                nics_ws_destroy(&ctx->workers[j]);
            nics_arena_destroy(&ctx->workers[i].arena);
            nics_free(ctx, ctx->workers, (size_t)threads * sizeof(NicsThreadWork));
            ctx->workers = NULL;
            ctx->pool_size = 0;
            nics_set_err(ctx, "pthread_create failed");
            return NICS_ERR_THREAD_FAIL;
        }
    }

    ctx->threads_created = 1;
    ctx->num_threads = threads;
    return NICS_OK;
}

int NicsLU_SetThreadSchedule(INicsLU inst, _thread_sched_t op, const int param[])
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    long ncpu;
    int i, j;

    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ctx->threads_created) return NICS_ERR_NO_THREADS;

    ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;

    if (op == THREAD_BINDING_ALL)
    {
        int start, span;
        if (!param) return NICS_WARN_THREAD_SCHED;
        start = param[0];
        span = param[1];
        if (start < 0 || span < 1) return NICS_WARN_THREAD_SCHED;
        for (i = 0; i < ctx->pool_size; ++i)
        {
            cpu_set_t set;
            pthread_t th = (i == 0) ? pthread_self() : ctx->workers[i].handle;
            CPU_ZERO(&set);
            for (j = 0; j < span; ++j)
            {
                int cpu = (start + i * span + j) % (int)ncpu;
                CPU_SET(cpu, &set);
            }
            if (pthread_setaffinity_np(th, sizeof(set), &set) != 0)
                return NICS_WARN_THREAD_SCHED;
        }
        return NICS_OK;
    }
    else if (op == THREAD_BINDING_ONE)
    {
        int tid, cnt;
        cpu_set_t set;
        pthread_t th;
        if (!param) return NICS_WARN_THREAD_SCHED;
        tid = param[0];
        cnt = param[1];
        if (tid < 0 || tid >= ctx->pool_size || cnt < 1) return NICS_WARN_THREAD_SCHED;
        CPU_ZERO(&set);
        for (j = 0; j < cnt; ++j)
        {
            int cpu = param[2 + j];
            if (cpu >= 0 && cpu < (int)ncpu) CPU_SET(cpu, &set);
        }
        th = (tid == 0) ? pthread_self() : ctx->workers[tid].handle;
        if (pthread_setaffinity_np(th, sizeof(set), &set) != 0)
            return NICS_WARN_THREAD_SCHED;
        return NICS_OK;
    }
    else if (op == THREAD_UNBINDING_ALL || op == THREAD_UNBINDING_ONE)
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (j = 0; j < (int)ncpu && j < CPU_SETSIZE; ++j) CPU_SET(j, &set);
        if (op == THREAD_UNBINDING_ALL)
        {
            for (i = 0; i < ctx->pool_size; ++i)
            {
                pthread_t th = (i == 0) ? pthread_self() : ctx->workers[i].handle;
                pthread_setaffinity_np(th, sizeof(set), &set);
            }
        }
        else
        {
            pthread_t th;
            if (!param || param[0] < 0 || param[0] >= ctx->pool_size)
                return NICS_WARN_THREAD_SCHED;
            th = (param[0] == 0) ? pthread_self() : ctx->workers[param[0]].handle;
            pthread_setaffinity_np(th, sizeof(set), &set);
        }
        return NICS_OK;
    }

    return NICS_ERR_ARGUMENT;
}

int NicsLU_DestroyThreads(INicsLU inst)
{
    NicsLUContext *ctx = (NicsLUContext *)inst;
    int i;
    if (!ctx) return NICS_ERR_INVALID_HANDLE;
    if (!ctx->threads_created) return NICS_OK;

    __atomic_store_n(&ctx->stop_pool, 1, __ATOMIC_RELEASE);
    ctx->job_type = NICS_JOB_STOP;
    __atomic_add_fetch(&ctx->par_job_gen, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
    if (ctx->pool_size > 1 && __atomic_load_n(&ctx->par_job_waiters, __ATOMIC_SEQ_CST) > 0)
        nics_futex_wake_all(&ctx->par_job_gen);
#endif

    for (i = 1; i < ctx->pool_size; ++i)
        pthread_join(ctx->workers[i].handle, NULL);
    for (i = 0; i < ctx->pool_size; ++i)
        nics_ws_destroy(&ctx->workers[i]);

    nics_free(ctx, ctx->workers, (size_t)ctx->pool_size * sizeof(NicsThreadWork));
    ctx->workers = NULL;
    ctx->pool_size = 0;
    ctx->num_threads = 0;
    ctx->threads_created = 0;
    return NICS_OK;
}

int nics_parallel_dispatch(NicsLUContext *ctx, NicsJobType job)
{
    int n_act, target_done = 0;
    if (!ctx->threads_created || ctx->active_threads <= 1)
    {
        return NICS_ERR_NO_THREADS;
    }

    n_act = ctx->active_threads;
    if (n_act > ctx->pool_size) n_act = ctx->pool_size;

    ctx->par_error = NICS_OK;
    ctx->par_next_row = 0;
    ctx->par_lvl_next = 0;
    ctx->par_need_wait = 0;
    ctx->par_barrier_cnt = 0;
    ctx->par_barrier_gen = 0;
    ctx->par_barrier_waiters = 0;
    ctx->workers_active = n_act;
    ctx->job_type = job;

    if (ctx->pool_size > 1)
    {
        __atomic_store_n(&ctx->par_done_cnt, 0, __ATOMIC_RELAXED);
        target_done = __atomic_load_n(&ctx->par_done_gen_sig, __ATOMIC_RELAXED) + 1;
        __atomic_add_fetch(&ctx->par_job_gen, 1, __ATOMIC_SEQ_CST);
#if defined(__linux__)
        if (__atomic_load_n(&ctx->par_job_waiters, __ATOMIC_SEQ_CST) > 0)
            nics_futex_wake_all(&ctx->par_job_gen);
#endif
    }

    /* Execute tid == 0 directly on the caller thread (no extra wakeup, no oversubscription) */
    run_worker_job(&ctx->workers[0], job);

    if (ctx->pool_size > 1)
    {
        int spins = 0;
        while (__atomic_load_n(&ctx->par_done_gen_sig, __ATOMIC_ACQUIRE) != target_done)
        {
            if (++spins < 4096)
            {
#if defined(__x86_64__) || defined(_M_X64)
                __asm__ __volatile__("pause");
#endif
            }
            else
            {
#if defined(__linux__)
                __atomic_fetch_add(&ctx->par_done_waiters, 1, __ATOMIC_SEQ_CST);
                if (__atomic_load_n(&ctx->par_done_gen_sig, __ATOMIC_SEQ_CST) != target_done)
                    nics_futex_wait_eq(&ctx->par_done_gen_sig, target_done - 1);
                __atomic_fetch_sub(&ctx->par_done_waiters, 1, __ATOMIC_RELAXED);
                spins = 0;
#else
                sched_yield();
                spins = 0;
#endif
            }
        }
    }

    return ctx->par_error;
}
