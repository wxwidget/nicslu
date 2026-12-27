# HyperLU: Hybrid Multifrontal-Supernodal Sparse LU Solver

**HyperLU** (`HMS-LU`) is a clean-room, open-source pure-C (`gnu11`) sparse direct solver designed for **SPICE circuit simulation, power-grid analysis, PDE/FEM, CFD, and complex electromagnetics**.

It implements a **Hybrid Multifrontal-Supernodal Sparse LU** algorithm with runtime-dispatched **AVX-512F (ZMM)** and **AVX2+FMA** vector kernels, while remaining **100% ABI-compatible with NICSLU 202110** (`libhyperlu.{a,so}` + `libnicslu.{a,so}` drop-in aliases, zero license key required).

---

## 1. For Beginners: How Does HyperLU Work?

Solving a sparse linear system $A x = b$ directly (rather than iteratively) means factoring $A$ into lower/upper triangular matrices $P A Q = L U$, then solving $L y = P b$ and $U Q^T x = y$.

Different matrices have completely different sparsity structures:
- **FEM / Power Grid / Symmetric Meshes** have dense frontal blocks $\rightarrow$ **Multifrontal Dense GEMM** (`AVX-512F` ZMM) is fastest.
- **Asymmetric SPICE Circuits** (e.g., `twotone`, `scircuit`) have irregular non-symmetric fill $\rightarrow$ **Supernodal Left-Looking CSR** or **Chordal Extended Multifrontal** avoids massive fill blowup.
- **Hard Numerical Matrices** (e.g., `qc2534`, `rim`) require **Dynamic Partial Pivoting** when static pivoting fails stability checks.

HyperLU automatically selects the optimal engine at runtime:

```mermaid
flowchart TD
    A["Input Sparse Matrix A (Real or Complex)"] --> B["1. MC64 Bipartite Matching + Dual/Ruiz Scaling"]
    B --> C["2. Tarjan BTF SCC Block Decomposition"]
    C --> D["3. Parallel Ordering Selection: Multilevel ND+FM / ETree-Postordered AMD/AMF/AMO"]
    D --> E["4. O(1) Amortized Eisenstat-Liu Symbolic LU"]
    E --> F{"5. Adaptive Engine Dispatch"}
    F -->|"Symmetric Real / <=1.5x Chordal"| G["Real / Ext-Real Multifrontal AVX-512F ZMM"]
    F -->|"Symmetric Complex"| H["Split-Complex Multifrontal AVX-512F ZMM"]
    F -->|"Asymmetric Circuit CSR"| I["Fused AVX-512F Gather-FMA-Scatter Supernodal CSR"]
    G & H & I -->|"Stability Guard Failed"| J["2-Phase Pipelined Parallel Dynamic Pivoting"]
    G & H --> K["2-Barrier Subtree + Spine Parallel Hybrid Solve"]
    I & J --> L["Supernodal / CSR Forward-Backward Solve + Refine"]
```

### Key Algorithmic Innovations
1. **ETree Postordering (`nicslu_order.c`)**: Applies Liu's path-halving elimination tree postordering after AMD/AMF/AMO, merging supernodes with zero extra fill.
2. **O(1) Amortized Eisenstat-Liu Pruning (`nicslu_symbolic.c`)**: Uses a monotonic pointer `u_cur` instead of binary search during symbolic reachability.
3. **Extended Real Multifrontal Engine (`nicslu_mf_real_ext.c`)**: Uses Gilbert-Ng-Peyton chordal completion (capped at `1.5x` asymmetric expansion) to unlock `AVX-512F` ZMM fronts on BTF, MC64-scaled, and moderately asymmetric matrices like `scircuit` and `crystm02`.
4. **Split-Complex Multifrontal Engine (`nicslu_mf_complex.c`)**: Stores real and imaginary planes separately (`Ur`/`Ui`, `Lr`/`Li`) for shuffle-free 4x16 ZMM `ZGEMM` + 2-barrier parallel subtree/spine solve.
5. **Fused AVX-512F Gather-FMA-Scatter (`nicslu_factor_real.c`)**: Eliminates temporary buffer roundtrips in asymmetric supernodal CSR factorization (`_mm512_i32gather_pd` / `_mm512_i32scatter_pd`).
6. **2-Phase Pipelined Dynamic Complex Factorization (`nicslu_factor_complex.c`)**: Speculatively factors against the finalized prefix `[0..safe_lim)` in parallel, then resolves the remaining active window in strict pivot order.

---

## 2. Building & Testing HyperLU

### Prerequisites
- `gcc` (or `clang`) and `g++`
- `make`, `pthread`, `libm`
- Optional (for open-source benchmarks): `sudo apt-get install libsuitesparse-dev python3 curl`

### Compile All Variants
```bash
cd hyperlu

# Standard build: libhyperlu.{a,so}, libnicslu.{a,so} (ABI alias), and 5 demos
make all

# Portable build without AVX2/FMA flags
make nofma

# 64-bit integer index build (-D__NICS_INT64)
make int64

# Run all 5 C/C++ verification demos
make test

# Clean all build artifacts
make clean
```

### Run Unit Tests & Memory/Thread Sanitizers
```bash
# 153-check unit + KLU/UMFPACK synthetic benchmark (requires libsuitesparse-dev)
cc -O3 -I../nicslu202110/include bench_eval.c build/libhyperlu.a -o build/bench_eval \
   -lklu -lumfpack -lamd -lcolamd -lbtf -lsuitesparseconfig -pthread -lm
./build/bench_eval
```

---

## 3. Reproducible Benchmark & Heldout/Blind Evaluation

The **`hyperlu/benchmarks/`** module lets anyone download external **SuiteSparse Matrix Collection** matrices and run head-to-head comparisons against:
- **Open-Source Solvers**: **SuiteSparse KLU** (`klu_factor`/`klu_solve`) & **SuiteSparse UMFPACK** (`umfpack_di_numeric`)
- **Closed-Source SOTA Baselines**: **NICSLU 202110** & **CKTSO** (pre-recorded CSVs included in `benchmarks/baselines/`, or runnable live if you supply their `.so`s)

### Anti-Overfitting 3-Split Design (`dev` / `heldout` / `blind`)
To prevent tuning/overfitting to a few matrices, the benchmark is strictly partitioned into **3 disjoint splits (51 real-world matrices total)** across 5 domains (`Circuit`, `Power_Grid`, `PDE_FEM`, `CFD_Unsym`, `Complex_EM`) and 3 difficulty levels (`Easy`, `Medium`, `Hard`):

| Split | Count | Purpose |
| :--- | :---: | :--- |
| **`dev`** | 21 | Development, profiling, and threshold tuning (`add20`, `scircuit`, `twotone`, `G2_circuit`, `nasasrb`, `waveguide3D`, ...) |
| **`heldout`** | 15 | Anti-overfitting validation (`rajat12`, `onetone2`, `apache1`, `cant`, `rim`, `mplate`, `conf5_0-4x4-10`, ...) |
| **`blind`** | 15 | Strictly unseen final generalization check (`circuit_3`, `hcircuit`, `bcsstk17`, `bcsstk36`, `crystm03`, `wang3`, `mhd1280a`, ...) |

### One-Command Download & Evaluation
```bash
cd hyperlu/benchmarks

# 1. Download all 51 SuiteSparse matrices (~500 MB) into benchmarks/data/
make download

# 2. Run live HyperLU + KLU + UMFPACK and compare with NICSLU 202110 & CKTSO baselines:
make eval-dev
make eval-heldout
make eval-blind
```

### Verified 5-Way Summary (4-vCPU Xeon @ 2.00 GHz, AVX-512F)

> Speedup = `T(Baseline) / T(HyperLU)` (geometric mean; **> 1.0x means HyperLU is faster**).  
> Formal definitions of `F1`, `F4`, `R4`, `Sol`, `relres`, and the CSV schema are documented in [`benchmarks/METRICS.md`](benchmarks/METRICS.md).  
> Strong-scaling speedup curves (`1T`–`4T`) across 19 SuiteSparse matrices are documented in [`benchmarks/SCALING.md`](benchmarks/SCALING.md).  
> Engineering lessons learned and experiment archive (including reverted negative experiments) are documented in [`EXPERIENCE.md`](EXPERIENCE.md).

| Split | Pass (`relres < 1e-8`) | vs **KLU** (`F1 / F4 / Sol`) | vs **UMFPACK** (`F1 / F4 / Sol`) | vs **NICSLU 202110** (`F1 / F4 / Sol`) | vs **CKTSO** (`F1 / F4 / Sol`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dev` (21)** | **21/21** (KLU 17/21) | **4.66x / 6.58x / 1.59x** | **8.01x / 13.33x / 8.87x** | **1.75x / 2.32x / 1.38x** | **1.49x / 1.20x / 1.06x** |
| **`heldout` (15)** | **15/15** (O 12/15, K 11/15) | **5.10x / 7.06x / 1.68x** | **6.88x / 9.83x / 9.30x** | **1.72x / 1.83x / 1.22x** | **1.48x / 0.93x / 1.03x** |
| **`blind` (15)** | **15/15** (O 13/15, K 11/15) | **3.83x / 4.81x / 1.42x** | **10.15x / 14.28x / 8.57x** | **1.93x / 2.29x / 1.29x** | **1.70x / 1.14x / 1.04x** |

---

## 4. Drop-In Usage in C / C++

Link against `-lhyperlu` (or `-lnicslu` via the provided ABI alias) with `-I../nicslu202110/include`:

```c
#include "nicslu.h"

INicsLU solver = NULL;
double *cfg = NULL;
const double *stat = NULL;

NicsLU_Initialize(&solver, &cfg, &stat, NULL);
cfg[3]  = 2.0; /* ORDERING_BEST_PARALLEL */
cfg[13] = 1.0; /* Auto serial/parallel dispatch */

NicsLU_Analyze(solver, n, ax, ai, ap, MATRIX_ROW_REAL, NULL, NULL, NULL, NULL);
NicsLU_CreateThreads(solver, 4);
NicsLU_Factorize(solver, ax, 4);
NicsLU_Solve(solver, b, x);
NicsLU_Free(solver);
```

## Third-Party Solver Comparisons (HYLU & SubtreeLU)

HyperLU's benchmark suite includes optional harnesses for **HYLU** and **SubtreeLU** (third-party binaries are **not** redistributed in this repository; fetch them via `download_baselines.sh` and review each project's license):

```bash
cd hyperlu/benchmarks
./download_baselines.sh third_party
make bench_hylu bench_subtreelu SUBTREELU_DIR=third_party/SubtreeLU
export HYLU_LIB=$PWD/third_party/hylu/centos7_x64_mkl/libhylu.so
export HYLU_C_LIB=$PWD/third_party/hylu/centos7_x64_mkl/libhylu_c.so
./bench_hylu HYLU data/dev.list
./bench_subtreelu SUBTREELU data/dev.list
```

Pre-recorded 51-matrix comparison CSVs live under `hyperlu/benchmarks/baselines/{hylu,subtreelu}_{dev,heldout,blind}.csv`.

### References
- **HYLU**: X. Chen, *Hybrid Parallel Sparse LU Factorization*, arXiv:2509.07690 (https://github.com/chenxm1986/hylu).
- **SubtreeLU**: J. Cheng, Y. Zhang, W. Yu, *SubtreeLU: A Parallel Sparse LU Factorization Solver*, ICCAD 2025 (https://github.com/THU-numbda/SubtreeLU).
- **CKTSO**: IEEE TCAD 2025.
- **NICSLU**: X. Chen, Y. Wang, H. Yang, IEEE TCAD 2013.
- **EScheduler**: X. Chen et al., IEEE TCAS-II 2011.
- **SuperLU_DIST**: X. S. Li & J. W. Demmel, ACM TOMS 2003.
- **MC64**: I. S. Duff & J. Koster, SIAM J. Matrix Anal. Appl. 2001.
