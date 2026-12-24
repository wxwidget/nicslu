# HyperLU — 高性能开源混合多波前-超节点稀疏 LU 求解器

[English](README.md) | [中文文档](README_zh.md) | [HyperLU 完整技术与评测手册](hyperlu/README.md)

**HyperLU**（位于 [`hyperlu/`](hyperlu/)，算法代号 `HMS-LU`）是一款纯 C (`gnu11`) 从零实现的开源高性能稀疏线性方程组直接求解器（求解 $A x = b$），专为 **SPICE 电路仿真、电网分析、PDE/FEM、CFD 及复数电磁场仿真**设计。

- **零许可密钥、无缝替换**：100% 兼容 `NICSLU 202110` 的 C/C++ ABI 接口（同时编译生成 `libhyperlu.{a,so}` 与 `libnicslu.{a,so}`）。
- **混合多波前-超节点引擎（HMS-LU）**：根据矩阵结构自动调度 **AVX-512F ZMM 实数/扩展实数/分离复数多波前引擎**、**融合 Gather-FMA-Scatter 超节点 CSR 引擎**，以及 **两阶段流水并行动态列主元回退引擎**。
- **全面超越主流开源与闭源 SOTA 求解器**：在 SuiteSparse 51 个真实矩阵（`dev` / `heldout` / `blind` 三集隔离评测）上，相对开源 **SuiteSparse KLU / UMFPACK** 加速 **3.9x–11.5x**，相对 **NICSLU 202110** 加速 **1.5x–2.1x**，并在求解成功率与整体性能上领先 **CKTSO**。

---

## 1. 新手快速上手（编译、测试与对比评测）

```bash
# 1. 一键编译 HyperLU（含标准版、无 FMA 版、64 位索引版）并运行 5 个 C/C++ 示例
make -C hyperlu clean all nofma int64 test

# 2. （可选）安装 SuiteSparse 用于 KLU / UMFPACK 现场对比
sudo apt-get install -y libsuitesparse-dev

# 3. 一键下载外部 SuiteSparse 51 矩阵评测集（自动按 dev / heldout / blind 分类）
make -C hyperlu/benchmarks download

# 4. 运行五方对比评测（HyperLU vs KLU vs UMFPACK vs NICSLU 202110 vs CKTSO）
make -C hyperlu/benchmarks eval-dev
make -C hyperlu/benchmarks eval-heldout
make -C hyperlu/benchmarks eval-blind
```

---

## 2. 仓库目录结构

| 目录 | 说明 |
| :--- | :--- |
| [`hyperlu/`](hyperlu/) | **HyperLU** 开源纯 C 求解器源码（`HMS-LU` 混合引擎、AVX-512F/AVX2 内核、`Makefile`、`bench_eval.c`） |
| [`hyperlu/benchmarks/`](hyperlu/benchmarks/) | **独立性能评测与验证模块**：SuiteSparse 自动下载器（`download_suitesparse.py`）、`KLU`/`UMFPACK` 现场评测器、`NICSLU 202110`/`CKTSO` 基线 CSV 与 `eval_compare.py` |
| [`nicslu202110/`](nicslu202110/) | 原始头文件、官方 C/C++ 示例与参考库 |
| [`nicslu_for_smash7.5.x/`](nicslu_for_smash7.5.x/) | 旧版 SMASH 7.5.x 参考库 |

---

## 3. 核心算法与 `dev` / `heldout` / `blind` 防过拟合评测逻辑

### 为什么需要三集隔离（`dev` / `heldout` / `blind`）？
为了避免针对少数电路矩阵“过拟合调参”，[`hyperlu/benchmarks/`](hyperlu/benchmarks/) 将 51 个真实 SuiteSparse 矩阵（覆盖 **Circuit、Power_Grid、PDE_FEM、CFD_Unsym、Complex_EM** 5 类 × **Easy/Medium/Hard** 3 档难度）严格划分为互不重叠的 3 组：
1. **`dev`（21 个矩阵）**：用于日常算法开发与热点剖析。
2. **`heldout`（15 个矩阵）**：用于验证通用性，防止阈值过拟合。
3. **`blind`（15 个全新未见矩阵）**：用于最终盲测验收。

### 实测五方性能汇总（4 核 Xeon @ 2.00 GHz, AVX-512F, 几何平均加速比 > 1.0x 表示 HyperLU 更快）

| 评测集 | 通过率 (`relres < 1e-8`) | vs **KLU** (`F1 / F4 / Sol`) | vs **UMFPACK** (`F1 / F4 / Sol`) | vs **NICSLU 202110** (`F1 / F4 / Sol`) | vs **CKTSO** (`F1 / F4 / Sol`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`dev` (21 矩阵)** | **21/21** (KLU 17/21) | **4.66x / 6.58x / 1.59x** | **8.01x / 13.33x / 8.87x** | **1.75x / 2.32x / 1.38x** | **1.49x / 1.20x / 1.06x** |
| **`heldout` (15 矩阵)** | **15/15** (O 12/15, K 11/15) | **5.10x / 7.06x / 1.68x** | **6.88x / 9.83x / 9.30x** | **1.72x / 1.83x / 1.22x** | **1.48x / 0.93x / 1.03x** |
| **`blind` (15 全新盲测)** | **15/15** (O 13/15, K 11/15) | **3.83x / 4.81x / 1.42x** | **10.15x / 14.28x / 8.57x** | **1.93x / 2.29x / 1.29x** | **1.70x / 1.14x / 1.04x** |

更详细的算法原理图解、编译选项（`nofma` / `int64` / Sanitizers）以及评测脚本使用方法，请阅读 [`hyperlu/README.md`](hyperlu/README.md)；全部评测指标（`F1`、`F4`、`R4`、`Sol`、`relres`、几何平均加速比与 CSV Schema）的形式化定义见 [`hyperlu/benchmarks/METRICS.md`](hyperlu/benchmarks/METRICS.md)；并行强扩展性加速比曲线（`1T`–`4T`）见 [`hyperlu/benchmarks/SCALING.md`](hyperlu/benchmarks/SCALING.md)；研发经验与实验归档见 [`hyperlu/EXPERIENCE.md`](hyperlu/EXPERIENCE.md)。
