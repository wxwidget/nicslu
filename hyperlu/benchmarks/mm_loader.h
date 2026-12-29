#ifndef SS_MM_LOADER_H
#define SS_MM_LOADER_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

typedef struct SSMat {
    char name[64];
    char cat[32];
    char diff[16];
    int n;
    size_t nnz;
    int is_cplx;
    int *ap;
    int *ai;
    double *ax;
} SSMat;

typedef struct MMTrip {
    int r, c;
    double vr, vi;
} MMTrip;

static int mmtrip_cmp(const void *a, const void *b) {
    const MMTrip *x = (const MMTrip *)a, *y = (const MMTrip *)b;
    if (x->r != y->r) return (x->r < y->r) ? -1 : 1;
    if (x->c != y->c) return (x->c < y->c) ? -1 : 1;
    return 0;
}

static void ss_free_mat(SSMat *m) {
    free(m->ap); free(m->ai); free(m->ax);
    memset(m, 0, sizeof(*m));
}

static int ss_load_mtx(const char *path, const char *name, const char *cat, const char *diff, SSMat *m) {
    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    char line[1024];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return -1; }
    /* Parse banner: %%MatrixMarket matrix coordinate/array real/complex/integer/pattern general/symmetric/skew-symmetric/hermitian */
    int is_cplx = 0, is_pat = 0, is_arr = 0;
    int sym_mode = 0; /* 0=general, 1=sym, 2=skew, 3=herm */
    for (char *p = line; *p; ++p) if (*p >= 'A' && *p <= 'Z') *p += 32;
    if (strstr(line, "complex")) is_cplx = 1;
    if (strstr(line, "pattern")) is_pat = 1;
    if (strstr(line, "array")) is_arr = 1;
    if (strstr(line, "skew-symmetric")) sym_mode = 2;
    else if (strstr(line, "hermitian")) sym_mode = 3;
    else if (strstr(line, "symmetric")) sym_mode = 1;
    if (is_arr) { fprintf(stderr, "Array format unsupported: %s\n", path); fclose(fp); return -2; }

    while (fgets(line, sizeof(line), fp)) {
        if (line[0] != '%') break;
    }
    int rows = 0, cols = 0;
    size_t nz = 0;
    if (sscanf(line, "%d %d %zu", &rows, &cols, &nz) != 3 || rows != cols || rows <= 0) {
        fprintf(stderr, "Bad MM header in %s: %s\n", path, line);
        fclose(fp);
        return -3;
    }
    size_t cap = nz * (sym_mode ? 2 : 1) + 1;
    MMTrip *tr = (MMTrip *)malloc(cap * sizeof(MMTrip));
    if (!tr) { fclose(fp); return -4; }
    size_t k = 0;
    for (size_t i = 0; i < nz; ++i) {
        int r = 0, c = 0;
        double vr = 1.0, vi = 0.0;
        if (is_cplx) {
            if (fscanf(fp, "%d %d %lf %lf", &r, &c, &vr, &vi) != 4) break;
        } else if (is_pat) {
            if (fscanf(fp, "%d %d", &r, &c) != 2) break;
            vr = 1.0;
        } else {
            if (fscanf(fp, "%d %d %lf", &r, &c, &vr) != 3) break;
        }
        r--; c--;
        if (r < 0 || r >= rows || c < 0 || c >= cols) continue;
        tr[k].r = r; tr[k].c = c; tr[k].vr = vr; tr[k].vi = vi; k++;
        if (sym_mode && r != c) {
            tr[k].r = c; tr[k].c = r;
            if (sym_mode == 1) { tr[k].vr = vr; tr[k].vi = vi; }
            else if (sym_mode == 2) { tr[k].vr = -vr; tr[k].vi = -vi; }
            else { tr[k].vr = vr; tr[k].vi = -vi; }
            k++;
        }
    }
    fclose(fp);
    /* Sort by (r, c) and merge duplicates */
    qsort(tr, k, sizeof(MMTrip), mmtrip_cmp);
    size_t u = 0;
    for (size_t i = 0; i < k; ++i) {
        if (u > 0 && tr[u - 1].r == tr[i].r && tr[u - 1].c == tr[i].c) {
            tr[u - 1].vr += tr[i].vr;
            tr[u - 1].vi += tr[i].vi;
        } else {
            tr[u++] = tr[i];
        }
    }
    /* Drop explicit zeros? Keep structure unless duplicate canceled to exact 0 only if matrix expects it; keep nonzero */
    size_t nnz = 0;
    for (size_t i = 0; i < u; ++i) {
        if (tr[i].vr != 0.0 || tr[i].vi != 0.0) tr[nnz++] = tr[i];
    }

    memset(m, 0, sizeof(*m));
    snprintf(m->name, sizeof(m->name), "%s", name);
    snprintf(m->cat, sizeof(m->cat), "%s", cat);
    snprintf(m->diff, sizeof(m->diff), "%s", diff);
    m->n = rows; m->nnz = nnz; m->is_cplx = is_cplx;
    m->ap = (int *)calloc((size_t)rows + 1, sizeof(int));
    m->ai = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    m->ax = (double *)malloc((nnz ? nnz : 1) * (is_cplx ? 2 : 1) * sizeof(double));
    for (size_t i = 0; i < nnz; ++i) m->ap[tr[i].r + 1]++;
    for (int r = 0; r < rows; ++r) m->ap[r + 1] += m->ap[r];
    for (size_t i = 0; i < nnz; ++i) {
        m->ai[i] = tr[i].c;
        if (is_cplx) { m->ax[2 * i] = tr[i].vr; m->ax[2 * i + 1] = tr[i].vi; }
        else m->ax[i] = tr[i].vr;
    }
    free(tr);
    return 0;
}

static inline double ss_calc_rel_res(const SSMat *m, const double *b, const double *x) {
    double r2 = 0.0, b2 = 0.0;
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = -b[r];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += m->ax[p] * x[m->ai[p]];
            r2 += s * s;
            b2 += b[r] * b[r];
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = -b[2 * r], si = -b[2 * r + 1];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = m->ax[2 * p], ai = m->ax[2 * p + 1];
                double xr = x[2 * c], xi = x[2 * c + 1];
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }
            r2 += sr * sr + si * si;
            b2 += b[2 * r] * b[2 * r] + b[2 * r + 1] * b[2 * r + 1];
        }
    }
    return (b2 > 0.0) ? sqrt(r2 / b2) : sqrt(r2);
}

static inline double ss_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void ss_make_rhs(const SSMat *m, double *b) {
    /* Deterministic RHS b = A * x_true where x_true[j] = 1 + 0.1*(j%11) - 0.05*(j%7) */
    size_t esz = m->is_cplx ? 2 : 1;
    double *xt = (double *)malloc((size_t)m->n * esz * sizeof(double));
    for (int j = 0; j < m->n; ++j) {
        if (m->is_cplx) {
            xt[2 * j] = 1.0 + 0.1 * (j % 11);
            xt[2 * j + 1] = -0.5 + 0.1 * (j % 7);
        } else {
            xt[j] = 1.0 + 0.1 * (j % 11) - 0.05 * (j % 7);
        }
    }
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += m->ax[p] * xt[m->ai[p]];
            b[r] = s;
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = 0.0, si = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = m->ax[2 * p], ai = m->ax[2 * p + 1];
                sr += ar * xt[2 * c] - ai * xt[2 * c + 1];
                si += ar * xt[2 * c + 1] + ai * xt[2 * c];
            }
            b[2 * r] = sr; b[2 * r + 1] = si;
        }
    }
    free(xt);
}

/* =========================================================================
 * Repeated-reuse & coefficient-perturbation helpers (C11 & C++17 safe)
 * ========================================================================= */

typedef enum SSPerturbMode {
    SS_PERTURB_FULL = 0,
    SS_PERTURB_LOC  = 1,
    SS_PERTURB_RAND = 2,
    SS_PERTURB_NNZ  = 3,
    SS_PERTURB_NONE = 4
} SSPerturbMode;

static inline const char *ss_perturb_mode_name(SSPerturbMode m) {
    switch (m) {
        case SS_PERTURB_FULL: return "full";
        case SS_PERTURB_LOC:  return "loc";
        case SS_PERTURB_RAND: return "rand";
        case SS_PERTURB_NNZ:  return "nnz";
        case SS_PERTURB_NONE: return "none";
        default:              return "unk";
    }
}

typedef struct SSReuseScenario {
    char label[48];
    SSPerturbMode mode;
    double frac;
    size_t count;
    double delta;
} SSReuseScenario;

typedef struct SSReuseScratch {
    uint8_t *row_mark;
    int *chosen;
    int n;
} SSReuseScratch;

static inline int ss_reuse_scratch_init(SSReuseScratch *scr, int n) {
    size_t cap = (n > 0) ? (size_t)n : 1;
    scr->row_mark = (uint8_t *)calloc(cap, sizeof(uint8_t));
    scr->chosen = (int *)malloc(cap * sizeof(int));
    scr->n = n;
    if (!scr->row_mark || !scr->chosen) {
        free(scr->row_mark);
        free(scr->chosen);
        scr->row_mark = NULL;
        scr->chosen = NULL;
        scr->n = 0;
        return -1;
    }
    return 0;
}

static inline void ss_reuse_scratch_free(SSReuseScratch *scr) {
    free(scr->row_mark);
    free(scr->chosen);
    scr->row_mark = NULL;
    scr->chosen = NULL;
    scr->n = 0;
}

static inline uint64_t ss_splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static inline uint64_t ss_hash_mat(const SSMat *m) {
    uint64_t h = UINT64_C(14695981039346656037);
    const unsigned char *p = (const unsigned char *)m->name;
    while (*p) {
        h ^= (uint64_t)(*p++);
        h *= UINT64_C(1099511628211);
    }
    h ^= (uint64_t)(uint32_t)m->n * UINT64_C(0x9e3779b97f4a7c15);
    h = ss_splitmix64(&h);
    h ^= (uint64_t)m->nnz * UINT64_C(0xbf58476d1ce4e5b9);
    h = ss_splitmix64(&h);
    h ^= (uint64_t)(uint32_t)m->is_cplx;
    return ss_splitmix64(&h);
}

static inline double ss_rand_unit_nonzero(uint64_t *state) {
    uint64_t r = ss_splitmix64(state);
    double sign = (r & 1u) ? 1.0 : -1.0;
    double mag = (double)((r >> 11) & ((UINT64_C(1) << 53) - 1)) * (1.0 / 9007199254740992.0);
    return sign * (0.25 + 0.75 * mag);
}

static inline int ss_parse_scenarios(const char *spec, double default_delta, SSReuseScenario *out, int max_out) {
    int cnt = 0;
    const char *p = spec;
    if (!spec || !*spec || !out || max_out <= 0) return 0;

    while (*p && cnt < max_out) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;

        const char *end = p;
        while (*end && *end != ',') end++;
        size_t len = (size_t)(end - p);
        while (len > 0 && (p[len - 1] == ' ' || p[len - 1] == '\t')) len--;
        if (len == 0 || len >= 64) {
            p = end;
            continue;
        }

        char tok[64];
        memcpy(tok, p, len);
        tok[len] = '\0';
        p = end;

        double delta = default_delta;
        int has_custom_delta = 0;
        char *at = strchr(tok, '@');
        if (at) {
            *at = '\0';
            char *dend = NULL;
            double dv = strtod(at + 1, &dend);
            if (dend == at + 1 || dv < 0.0 || !isfinite(dv)) return -1;
            delta = dv;
            has_custom_delta = 1;
        }

        SSReuseScenario sc;
        memset(&sc, 0, sizeof(sc));
        sc.delta = delta;

        char base_label[24];
        if (strcmp(tok, "full") == 0 || strncmp(tok, "full:", 5) == 0) {
            sc.mode = SS_PERTURB_FULL;
            sc.frac = 1.0;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "full100");
        } else if (strcmp(tok, "none") == 0 || strncmp(tok, "none:", 5) == 0) {
            sc.mode = SS_PERTURB_NONE;
            sc.frac = 0.0;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "none0");
        } else if (strncmp(tok, "pt", 2) == 0 && tok[2] != '\0') {
            const char *ns = (tok[2] == ':') ? tok + 3 : tok + 2;
            char *nend = NULL;
            unsigned long long v = strtoull(ns, &nend, 10);
            if (nend == ns || *nend != '\0' || v == 0) return -1;
            sc.mode = SS_PERTURB_NNZ;
            sc.frac = 0.0;
            sc.count = (size_t)v;
            if (sc.count == 1) snprintf(base_label, sizeof(base_label), "pt1");
            else snprintf(base_label, sizeof(base_label), "nnz%zu", sc.count);
        } else if (strncmp(tok, "nnz", 3) == 0 && tok[3] != '\0') {
            const char *ns = (tok[3] == ':') ? tok + 4 : tok + 3;
            char *nend = NULL;
            unsigned long long v = strtoull(ns, &nend, 10);
            if (nend == ns || *nend != '\0' || v == 0) return -1;
            sc.mode = SS_PERTURB_NNZ;
            sc.frac = 0.0;
            sc.count = (size_t)v;
            if (sc.count == 1) snprintf(base_label, sizeof(base_label), "pt1");
            else snprintf(base_label, sizeof(base_label), "nnz%zu", sc.count);
        } else if (strncmp(tok, "loc:", 4) == 0) {
            char *fend = NULL;
            double fv = strtod(tok + 4, &fend);
            if (fend == tok + 4 || *fend != '\0' || fv <= 0.0 || fv > 1.0) return -1;
            sc.mode = SS_PERTURB_LOC;
            sc.frac = fv;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "loc%g", fv * 100.0);
        } else if (strncmp(tok, "loc", 3) == 0 && tok[3] != '\0') {
            char *fend = NULL;
            double pct = strtod(tok + 3, &fend);
            if (fend == tok + 3 || *fend != '\0' || pct <= 0.0 || pct > 100.0) return -1;
            sc.mode = SS_PERTURB_LOC;
            sc.frac = pct * 0.01;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "loc%g", pct);
        } else if (strncmp(tok, "rand:", 5) == 0) {
            char *fend = NULL;
            double fv = strtod(tok + 5, &fend);
            if (fend == tok + 5 || *fend != '\0' || fv <= 0.0 || fv > 1.0) return -1;
            sc.mode = SS_PERTURB_RAND;
            sc.frac = fv;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "rand%g", fv * 100.0);
        } else if (strncmp(tok, "rand", 4) == 0 && tok[4] != '\0') {
            char *fend = NULL;
            double pct = strtod(tok + 4, &fend);
            if (fend == tok + 4 || *fend != '\0' || pct <= 0.0 || pct > 100.0) return -1;
            sc.mode = SS_PERTURB_RAND;
            sc.frac = pct * 0.01;
            sc.count = 0;
            snprintf(base_label, sizeof(base_label), "rand%g", pct);
        } else {
            return -1;
        }

        if (has_custom_delta && fabs(delta - default_delta) > 1e-12) {
            snprintf(sc.label, sizeof(sc.label), "%s@%g", base_label, delta);
        } else {
            snprintf(sc.label, sizeof(sc.label), "%s", base_label);
        }
        out[cnt++] = sc;
    }
    return cnt;
}

static inline void ss_perturb_entry(const double *ax_base, double *ax_cur, size_t p, int is_cplx,
                                    double delta, uint64_t *rng) {
    if (delta <= 0.0) return;
    if (!is_cplx) {
        double base = ax_base[p];
        double u = ss_rand_unit_nonzero(rng);
        double nv = base * (1.0 + delta * u);
        if (nv == ax_cur[p]) nv = base * (1.0 - delta * u);
        ax_cur[p] = nv;
    } else {
        double br = ax_base[2 * p];
        double bi = ax_base[2 * p + 1];
        double u1 = ss_rand_unit_nonzero(rng);
        double u2 = ss_rand_unit_nonzero(rng);
        double nr = br * (1.0 + delta * u1);
        double ni = bi * (1.0 + delta * u2);
        if (nr == ax_cur[2 * p] && ni == ax_cur[2 * p + 1]) {
            nr = br * (1.0 - delta * u1);
            ni = bi * (1.0 - delta * u2);
        }
        ax_cur[2 * p] = nr;
        ax_cur[2 * p + 1] = ni;
    }
}

static inline int ss_find_row_for_nnz(const SSMat *m, size_t p) {
    int lo = 0, hi = m->n - 1;
    int pi = (int)p;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (m->ap[mid + 1] <= pi) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static inline void ss_reuse_step_ax(const SSMat *m, const double *ax_base, const SSReuseScenario *sc,
                                    int scen_id, int step, SSReuseScratch *scr, double *ax_cur,
                                    size_t *out_chg_rows, size_t *out_chg_nnz) {
    int n = m->n;
    size_t chg_rows = 0, chg_nnz = 0;
    uint64_t mat_seed = ss_hash_mat(m);

    if (sc->mode == SS_PERTURB_NONE || n <= 0 || m->nnz == 0) {
        if (out_chg_rows) *out_chg_rows = 0;
        if (out_chg_nnz) *out_chg_nnz = 0;
        return;
    }

    if (sc->mode == SS_PERTURB_FULL) {
        for (int r = 0; r < n; ++r) {
            uint64_t rng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x9e3779b97f4a7c15))
                         ^ ((uint64_t)(uint32_t)step * UINT64_C(0xbf58476d1ce4e5b9))
                         ^ ((uint64_t)(uint32_t)r * UINT64_C(0x94d049bb133111eb));
            ss_splitmix64(&rng);
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                ss_perturb_entry(ax_base, ax_cur, (size_t)p, m->is_cplx, sc->delta, &rng);
                chg_nnz++;
            }
            chg_rows++;
        }
    } else if (sc->mode == SS_PERTURB_LOC) {
        int cnt = (int)llround((double)n * sc->frac);
        if (cnt < 1) cnt = 1;
        if (cnt > n) cnt = n;
        int win_id = (step - 1) / 5;
        uint64_t wrng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0xd1b54a32d192ed03))
                      ^ ((uint64_t)(uint32_t)win_id * UINT64_C(0x94d049bb133111eb));
        int span = n - cnt + 1;
        int start = (span > 1) ? (int)(ss_splitmix64(&wrng) % (uint64_t)span) : 0;
        for (int r = start; r < start + cnt; ++r) {
            uint64_t rng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x9e3779b97f4a7c15))
                         ^ ((uint64_t)(uint32_t)step * UINT64_C(0xbf58476d1ce4e5b9))
                         ^ ((uint64_t)(uint32_t)r * UINT64_C(0x94d049bb133111eb));
            ss_splitmix64(&rng);
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                ss_perturb_entry(ax_base, ax_cur, (size_t)p, m->is_cplx, sc->delta, &rng);
                chg_nnz++;
            }
            chg_rows++;
        }
    } else if (sc->mode == SS_PERTURB_RAND) {
        int cnt = (int)llround((double)n * sc->frac);
        if (cnt < 1) cnt = 1;
        if (cnt > n) cnt = n;
        uint64_t srng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x369dea0f31a53f85))
                      ^ ((uint64_t)(uint32_t)step * UINT64_C(0xdb4f0b9175ae2165));
        int k = 0;
        for (int j = n - cnt; j < n; ++j) {
            int r = (int)(ss_splitmix64(&srng) % (uint64_t)(j + 1));
            int pick = scr->row_mark[r] ? j : r;
            scr->row_mark[pick] = 1;
            scr->chosen[k++] = pick;
        }
        for (int i = 0; i < k; ++i) {
            int r = scr->chosen[i];
            uint64_t rng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x9e3779b97f4a7c15))
                         ^ ((uint64_t)(uint32_t)step * UINT64_C(0xbf58476d1ce4e5b9))
                         ^ ((uint64_t)(uint32_t)r * UINT64_C(0x94d049bb133111eb));
            ss_splitmix64(&rng);
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                ss_perturb_entry(ax_base, ax_cur, (size_t)p, m->is_cplx, sc->delta, &rng);
                chg_nnz++;
            }
            chg_rows++;
        }
        for (int i = 0; i < k; ++i) scr->row_mark[scr->chosen[i]] = 0;
    } else if (sc->mode == SS_PERTURB_NNZ) {
        size_t cnt = (sc->count < m->nnz) ? sc->count : m->nnz;
        uint64_t srng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x517cc1b727220a95))
                      ^ ((uint64_t)(uint32_t)step * UINT64_C(0x9e3779b97f4a7c15));
        int touched_cnt = 0;
        if (cnt <= 2048) {
            size_t picks_stack[64];
            size_t *picks = (cnt <= 64) ? picks_stack : (size_t *)malloc(cnt * sizeof(size_t));
            if (picks) {
                size_t got = 0;
                while (got < cnt) {
                    size_t cand = (size_t)(ss_splitmix64(&srng) % (uint64_t)m->nnz);
                    int dup = 0;
                    for (size_t i = 0; i < got; ++i) {
                        if (picks[i] == cand) { dup = 1; break; }
                    }
                    if (!dup) picks[got++] = cand;
                }
                for (size_t i = 0; i < cnt; ++i) {
                    size_t p = picks[i];
                    uint64_t rng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x9e3779b97f4a7c15))
                                 ^ ((uint64_t)(uint32_t)step * UINT64_C(0xbf58476d1ce4e5b9))
                                 ^ ((uint64_t)p * UINT64_C(0x94d049bb133111eb));
                    ss_splitmix64(&rng);
                    ss_perturb_entry(ax_base, ax_cur, p, m->is_cplx, sc->delta, &rng);
                    int row = ss_find_row_for_nnz(m, p);
                    if (!scr->row_mark[row]) {
                        scr->row_mark[row] = 1;
                        scr->chosen[touched_cnt++] = row;
                    }
                    chg_nnz++;
                }
                if (picks != picks_stack) free(picks);
            }
        } else {
            uint8_t *zmark = (uint8_t *)calloc(m->nnz, sizeof(uint8_t));
            size_t *picks = (size_t *)malloc(cnt * sizeof(size_t));
            if (zmark && picks) {
                size_t k = 0;
                for (size_t j = m->nnz - cnt; j < m->nnz; ++j) {
                    size_t r = (size_t)(ss_splitmix64(&srng) % (uint64_t)(j + 1));
                    size_t pick = zmark[r] ? j : r;
                    zmark[pick] = 1;
                    picks[k++] = pick;
                }
                for (size_t i = 0; i < k; ++i) {
                    size_t p = picks[i];
                    uint64_t rng = mat_seed ^ ((uint64_t)(uint32_t)scen_id * UINT64_C(0x9e3779b97f4a7c15))
                                 ^ ((uint64_t)(uint32_t)step * UINT64_C(0xbf58476d1ce4e5b9))
                                 ^ ((uint64_t)p * UINT64_C(0x94d049bb133111eb));
                    ss_splitmix64(&rng);
                    ss_perturb_entry(ax_base, ax_cur, p, m->is_cplx, sc->delta, &rng);
                    int row = ss_find_row_for_nnz(m, p);
                    if (!scr->row_mark[row]) {
                        scr->row_mark[row] = 1;
                        scr->chosen[touched_cnt++] = row;
                    }
                    chg_nnz++;
                }
            }
            free(zmark);
            free(picks);
        }
        chg_rows = (size_t)touched_cnt;
        for (int i = 0; i < touched_cnt; ++i) scr->row_mark[scr->chosen[i]] = 0;
    }

    if (out_chg_rows) *out_chg_rows = chg_rows;
    if (out_chg_nnz) *out_chg_nnz = chg_nnz;
}

static inline void ss_make_rhs_ax(const SSMat *m, const double *ax_cur, int step, double *b) {
    size_t esz = m->is_cplx ? 2 : 1;
    double *xt = (double *)malloc((size_t)m->n * esz * sizeof(double));
    if (!xt) return;
    for (int j = 0; j < m->n; ++j) {
        if (m->is_cplx) {
            xt[2 * j] = 1.0 + 0.1 * ((j + step) % 11);
            xt[2 * j + 1] = -0.5 + 0.1 * ((j + 3 * step) % 7);
        } else {
            xt[j] = 1.0 + 0.1 * ((j + step) % 11) - 0.05 * ((j + 3 * step) % 7);
        }
    }
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += ax_cur[p] * xt[m->ai[p]];
            b[r] = s;
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = 0.0, si = 0.0;
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = ax_cur[2 * p], ai = ax_cur[2 * p + 1];
                sr += ar * xt[2 * c] - ai * xt[2 * c + 1];
                si += ar * xt[2 * c + 1] + ai * xt[2 * c];
            }
            b[2 * r] = sr;
            b[2 * r + 1] = si;
        }
    }
    free(xt);
}

static inline double ss_calc_rel_res_ax(const SSMat *m, const double *ax_cur, const double *b, const double *x) {
    double r2 = 0.0, b2 = 0.0;
    if (!m->is_cplx) {
        for (int r = 0; r < m->n; ++r) {
            double s = -b[r];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) s += ax_cur[p] * x[m->ai[p]];
            r2 += s * s;
            b2 += b[r] * b[r];
        }
    } else {
        for (int r = 0; r < m->n; ++r) {
            double sr = -b[2 * r], si = -b[2 * r + 1];
            for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
                int c = m->ai[p];
                double ar = ax_cur[2 * p], ai = ax_cur[2 * p + 1];
                double xr = x[2 * c], xi = x[2 * c + 1];
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }
            r2 += sr * sr + si * si;
            b2 += b[2 * r] * b[2 * r] + b[2 * r + 1] * b[2 * r + 1];
        }
    }
    return (b2 > 0.0) ? sqrt(r2 / b2) : sqrt(r2);
}

static inline int ss_build_csr_to_csc(const SSMat *m, int **out_cp, int **out_ci, int **out_csr2csc) {
    int n = m->n;
    size_t nnz = m->nnz;
    int *cp = (int *)calloc((size_t)n + 1, sizeof(int));
    int *ci = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    int *csr2csc = (int *)malloc((nnz ? nnz : 1) * sizeof(int));
    int *cur = (int *)malloc(((size_t)n ? (size_t)n : 1) * sizeof(int));
    if (!cp || !ci || !csr2csc || !cur) {
        free(cp); free(ci); free(csr2csc); free(cur);
        return -1;
    }
    for (int r = 0; r < n; ++r)
        for (int p = m->ap[r]; p < m->ap[r + 1]; ++p)
            cp[m->ai[p] + 1]++;
    for (int c = 0; c < n; ++c) {
        cp[c + 1] += cp[c];
        cur[c] = cp[c];
    }
    for (int r = 0; r < n; ++r) {
        for (int p = m->ap[r]; p < m->ap[r + 1]; ++p) {
            int c = m->ai[p];
            int dst = cur[c]++;
            ci[dst] = r;
            csr2csc[p] = dst;
        }
    }
    free(cur);
    *out_cp = cp;
    *out_ci = ci;
    *out_csr2csc = csr2csc;
    return 0;
}

static inline void ss_apply_csr_to_csc(const SSMat *m, const double *ax_cur, const int *csr2csc, double *cx_cur) {
    size_t nnz = m->nnz;
    if (!m->is_cplx) {
        for (size_t p = 0; p < nnz; ++p) cx_cur[csr2csc[p]] = ax_cur[p];
    } else {
        for (size_t p = 0; p < nnz; ++p) {
            int dst = csr2csc[p];
            cx_cur[2 * dst]     = ax_cur[2 * p];
            cx_cur[2 * dst + 1] = ax_cur[2 * p + 1];
        }
    }
}

static inline int ss_parse_threads(const char *spec, int *out, int max_out) {
    int cnt = 0;
    const char *p = spec;
    if (!spec || !*spec || !out || max_out <= 0) return 0;
    while (*p && cnt < max_out) {
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v >= 1 && v <= 256) out[cnt++] = (int)v;
        p = end;
        if (*p == ',') p++;
    }
    return cnt;
}

static inline int ss_dbl_cmp(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static inline double ss_median_double(const double *vals, int n) {
    if (!vals || n <= 0) return -1.0;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) return -1.0;
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), ss_dbl_cmp);
    double med = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

#endif

