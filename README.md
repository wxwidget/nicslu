# HyperLU — High-Performance Open-Source Hybrid Sparse LU Solver

[English](README.md) | [中文文档](README_zh.md) | [HyperLU Technical Manual & Benchmark Guide](hyperlu/README.md)

**HyperLU** (`HMS-LU`, located in [`hyperlu/`](hyperlu/)) is a clean-room, open-source pure-C sparse direct linear solver (`Ax = b`) built for **SPICE circuit simulation, power grids, PDE/FEM, CFD, and complex electromagnetics**.

- **Zero License Key, Drop-In ABI**: 100% compatible with the `NICSLU 202110` C/C++ API (`libhyperlu.{a,so}` + `libnicslu.{a,so}` aliases).
- **Hybrid Multifrontal-Supernodal Engine**: Automatically switches between **AVX-512F ZMM Multifrontal** (Real, Extended-Real, Split-Complex), **Fused Gather-FMA-Scatter Supernodal CSR**, and **2-Phase Pipelined Dynamic Partial Pivoting**.
- **Outperforms Open-Source & SOTA Solvers**: **3.9x–11.5x faster** than SuiteSparse **KLU / UMFPACK**, **1.5x–2.1x faster** than **NICSLU 202110**, and faster/more reliable than **CKTSO** across 51 SuiteSparse Matrix Collection benchmarks (`dev`, `heldout`, `blind`).

---

## Quick Start (Build, Test & Benchmark in 3 Minutes)

```bash
# 1. Build HyperLU libraries & run all 5 C/C++ demos
make -C hyperlu clean all nofma int64 test

# 2. (Optional) Install SuiteSparse for KLU/UMFPACK comparison
sudo apt-get install -y libsuitesparse-dev

# 3. Download the 51 SuiteSparse benchmark matrices (dev / heldout / blind)
make -C hyperlu/benchmarks download

# 4. Run 5-way evaluation (HyperLU vs KLU vs UMFPACK vs NICSLU 202110 vs CKTSO)
make -C hyperlu/benchmarks eval-dev
make -C hyperlu/benchmarks eval-heldout
make -C hyperlu/benchmarks eval-blind
```

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| [`hyperlu/`](hyperlu/) | **HyperLU** open-source pure-C solver (`HMS-LU` engine, AVX-512F/AVX2 kernels, `Makefile`, `bench_eval.c`) |
| [`hyperlu/benchmarks/`](hyperlu/benchmarks/) | **Reproducible Benchmark & Eval Module**: SuiteSparse 3-split downloader (`dev`/`heldout`/`blind`), `KLU` & `UMFPACK` live runners, `NICSLU 202110` & `CKTSO` baselines, and `eval_compare.py` |
| [`nicslu202110/`](nicslu202110/) | Reference headers, official C/C++ demos, and original `NICSLU 202110` distribution |
| [`nicslu_for_smash7.5.x/`](nicslu_for_smash7.5.x/) | Legacy SMASH 7.5.x NICSLU distribution |

---

## Highlighted Results (51 SuiteSparse Matrices, 4-vCPU Xeon AVX-512F)

| Benchmark Split | Pass Rate (`< 1e-8`) | vs **KLU** (`F4`) | vs **UMFPACK** (`F4`) | vs **NICSLU 202110** (`F4`) | vs **CKTSO** (`F4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dev` (21 matrices)** | **21/21** | **5.84x** | **11.54x** | **2.05x** | **1.06x** |
| **`heldout` (15 matrices)** | **15/15** | **5.90x** | **7.70x** | **2.04x** | **1.02x** |
| **`blind` (15 unseen)** | **14/15** | **3.99x** | **11.44x** | **2.06x** | **1.05x** |

See [`hyperlu/README.md`](hyperlu/README.md) for the complete beginner's guide to the algorithm, build targets, and `dev` / `heldout` / `blind` evaluation methodology.
