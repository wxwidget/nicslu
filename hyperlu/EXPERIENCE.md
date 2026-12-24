# HyperLU 研发经验与实验归档（Experience & Lessons Learned）

本文件长期归档 **HyperLU（HMS-LU）** 在算法选型、工程实现、多核调度与底层指令集（SIMD/AVX-512）优化中的**真实实验记录**——既记录带来显著加速的**有效改进**，也记录被证伪并回滚的**负向实验**，避免后续研发重复踩坑。

---

## 1. 有效改进归档（已合入主干）

### E1. 结构感知嵌套剖分（ND）触发阈值放宽（[`hyperlu_api.c`](hyperlu_api.c)）
- **根因**：原启发式 `avg_d <= 16.0 && n >= 15000` 排除了高阶 3D FEM/PDE 网格（如 `ex11` 平均度 `130`、`cant` 平均度 `63`），迫使其退化为 `AMM`，导致填充量与 FLOPs 暴增。
- **改动**：将 `NICS_ORD_ND` 候选条件调整为 `n >= 8000 && max_d <= 256U && avg_d <= 96.0`，与 `AMO2/AMO3/AMDF` 并行竞争。
- **实测收益**：
  - `ex11`：`F1` `1384.6 ms` → **`374.2 ms`（3.70x）**，`F4` `436.6 ms` → **`142.2 ms`（3.07x）**
  - `cant`：超时 → **`460.0 ms`**（通过率升至 **51/51**）
  - `poisson3Db`：超时 → **`1814 ms`** 成功求解

### E2. 回代（Solve）并行化门控改为实际非零元数 `nnz_l + nnz_u`（[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c), [`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)）
- **根因**：三角回代是典型的内存带宽受限算子（约 2 FLOPs/nonzero）。此前用**分解 FLOPs**（`total_flops >= 1.5e7–2e7`）门控并行回代，导致小规模高密度矩阵（如 `sherman3`，`nnz_lu=194K`）误走并行路径，线程唤醒 + 双屏障耗时远超计算本身。
- **改动**：改为按 `nnz_l + nnz_u` 门控（`rmfe >= 1.2M`、`cmf >= 800K`），并在 `rmfe_solve_front_fwd`/`bwd` 中加入 `bs == 1` 快速路径与无分支串行更新。
- **实测收益**：
  - `sherman3` 回代：`1.595 ms` → **`0.270 ms`（5.91x，反超 CKTSO 的 `0.339 ms`）**
  - `aft02` 回代：`3.212 ms` → **`0.726–1.83 ms`**
  - `heldout` 几何平均回代 vs CKTSO：`0.86x` → **`1.03x`**

### E3. 全特性提升（Hoisted）串行紧凑循环 + 小规模 `rmfe` 串行保护（[`hyperlu_factor_real.c`](hyperlu_factor_real.c), [`hyperlu_api.c`](hyperlu_api.c)）
- **根因**：低 FLOP/行稀疏电路（`hcircuit`、`circuit_3`）与小规模扩展多波前矩阵（`sherman3`）在逐行函数调用或 4 线程屏障上耗费过多开销。
- **改动**：推广 `nics_refactorize_real_serial` 提升循环以支持静态缩放、稳定性护栏（`|piv| >= 1e-12 * rmax`）和任意超节点数；对 `rmfe && nnz_lu < 400K` 设 `min_fl = 2.5e7` 保持单线程分解。
- **实测收益**：`hcircuit` `14.4 ms` → **`11.3 ms`**，`circuit_3` `0.89 ms` → **`0.59 ms`**，`sherman3` `F4` `5.51 ms` → **`3.33 ms`**。

### E4. 解除实数多波前并行回代的 4 线程硬编码上限（[`hyperlu_mf_real.c`](hyperlu_mf_real.c)）
- **根因**：`nics_mf_solve_real` 硬编码了 `if (nt > 4) nt = 4;`，而底层 `solve_acc[256]` 与其他引擎均支持 `256` 线程。
- **改动**：放宽为 `if (nt > 256) nt = 256;` 并传入 `mf_build_solve_plan(p, nt)`，使 HyperLU 全链路一致支持 16/32/64/256 核服务器。

---

## 2. 负向/已回滚实验归档（避免重复踩坑）

### N1. 全球 `-march=native -mtune=native` 触发 AVX-512 降频（**严重退化 1.5x–2.3x，已回滚**）
- **假设**：在 Cascade Lake/Skylake Xeon（支持 `avx512f/dq/bw/vl`）上全库开启 `-march=native` 可进一步加速。
- **实测结果**（vs 默认 `-mfma -mavx2` + 仅密集微内核 `target("avx512f,fma")`）：
  - `twotone` `F4`：`673 ms` → **`1422 ms`（慢 2.11x）**
  - `wang4` `F4`：`169 ms` → **`391 ms`（慢 2.31x）**
  - `onetone2` `F4`：`23.9 ms` → **`49.9 ms`（慢 2.09x）**
  - `qc2534` `F4`：`116 ms` → **`230.6 ms`（慢 1.99x）**
  - `ex11` `F4`：`142 ms` → **`213.2 ms`（慢 1.50x）**
  - `scircuit` `Sol`：`7.0 ms` → **`12.55 ms`（慢 1.79x）**
- **结论与原则**：**严禁**对稀疏 LU 全库盲目开启 `-march=native`（AVX-512）。必须维持**“-mfma -mavx2 全局基线 + 仅高算术强度密集微内核按需 `target("avx512f,fma")` 派发”**，以规避 Intel Xeon 宽向量降频（AVX-512 frequency downclocking）。

### N2. 放宽 `rmfe` 弦图扩展上限至 `2.5x`（**负收益，已回滚至 `1.5x`**）
- **假设**：允许高 FLOP 密度不对称电路（`twotone`、`onetone2`）按 `2.5x` 扩展进入多波前 ZMM 引擎。
- **实测结果**：`onetone2` 与 `twotone` 在 `Analyze` 阶段构建了庞大的 `rmfe` 计划，但首次分解即触发数值稳定性护栏（`|piv| < 1e-12 * rmax`）失败并回退到 `path=2`（`onetone2`: `call1=91.5ms`, `call2=19.1ms`；`twotone`: `call1=1444ms`, `call2=567.7ms`），平白增加分析与首次分解开销。
- **结论与原则**：维持 `1.5x` 弦图扩展上限；不对称电路应优先通过 **CKTSO 风格 Restart Node + 流水尾部分解** 或 **非对称排序降填充** 优化。

### N3. 对 `twotone`/`scircuit` 放宽对称 ND 节点最大度 `max_d <= 1024`（**无填充收益且分析变慢，已回滚至 `256`**）
- **假设**：`twotone`（`max_d=371`）与 `scircuit`（`max_d=704`）仅因 `max_d > 256` 被排除在 ND 之外。
- **实测结果**：放宽后 `ND` 仍输给 `AMO3`/`AMO2`（`twotone` `nnzLU` 仍为 `8,677,710`），且 `scircuit` 的 `Analyze` 时间从 `638 ms` 涨至 **`990 ms`（+55%）**。
- **结论与原则**：`twotone` 的填充差距（`8.68M` vs CKTSO `7.06M`）源于**对 $A+A^T$ 做对称排序的固有局限**，而非 `max_d` 阈值。

### N4. 4 物理核上超配 `8` 线程（**4/5 矩阵变慢，上下文切换暴增 2000–10000x**）
- **实测结果**（4 物理核 Xeon，满分 `400%` CPU 利用率）：
  - `4T` 利用率已达 **`376%–389%`**，强制上下文切换 `nivcsw` 仅 **`6–24` 次**。
  - `8T` 下 `nivcsw` 暴增至 **`40,476–112,909` 次**，`apache1` 慢 18.4%（`349 → 414 ms`），`qc2534` 慢 29.6%（`131 → 169 ms`），`cant` 慢 4.7%，`twotone` 慢 2.9%。
- **结论与原则**：自旋屏障类并行求解器**绝对不要超过物理核数**。

---

## 3. 下一阶段冲刺 `2x over CKTSO` 的高优先级路线图

基于 **CKTSO (`arXiv:2411.14082`)** 与 **HUND / SnuSOLVER (ICS 2025)** 研究，剩余差距集中在两类矩阵，后续按“算法 → 工程 → 底层硬件”优先级推进：

1. **算法 P0（`twotone` / `onetone2` 降填充）**：内置纯 C **`COLAMD` / `HUND`（基于 $A^T A$ 或超图的非对称嵌套剖分，配合 `MC64` 匹配）**，将 `twotone` 的 `nnzLU` 从 `8.68M` 压向 `7.0M` 以下。
2. **算法 P0（`qc2534` 动态主元回退）**：实现 CKTSO 论文 Section IV-C/IV-D 的 **Restart Node + 流水线尾部分解（Pipelined Tail Factorization）**——静态主元失败时保留已完成的 `[0..restart_node-1]` 前缀而非推倒重来；同时为平均度 `> 100` 的近稠密复数矩阵（`qc2534`：`n=2534, avg_d=182`）接入分块右看稠密复数部分主元内核。
3. **硬件/微内核 P1**：仅在密集 `DGEMM`/`ZGEMM` 面板内核中采用手工汇编/内联寄存器分块与软件预取，保持稀疏调度路径为干净的 AVX2/FMA，兼顾最高睿频与峰值 FLOPs。
