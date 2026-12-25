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

### E5. 两阶段稀疏前缀 + 稠密尾块 Schur 补 LU 引擎（[`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)）
- **根因**：`twotone` 等大型不对称电路矩阵 `>90%` 的行稀疏，但尾部约 `K=2648` 的稠密子块集中了 `96%+` 的实际 FLOPs（`5.845e9`），传统左看 CSR 反复 gather/scatter 仅跑出 `3.01 GFLOP/s`（`F1=3231 ms`, `F4=893 ms`）。
- **改动**：新增 [`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)：Phase 1 并行稀疏前缀 → Phase 2 L1d 驻留逐行 Schur 装配 → Phase 3 分块部分主元 `DGETRF`（AVX-512F ZMM 面板分解 + 融合 `DLASWP+DTRSM` + 延迟左侧 `DLASWP` + 运行时分发 ZMM `6×24 DGEMM`）；并补充 `td_dot_avx512` 稠密前/回代。
- **实测收益**（`twotone`）：`F1` `3231 ms` → **`977.5 ms`（3.31x，反超 CKTSO `1044.1 ms`）**，`F4` `893 ms` → **`446.2 ms`（2.00x）**，`R4` `856 ms` → **`487.2 ms`**，`relres=7.23e-12`。

### E6. 全引擎混合自旋-Futex 屏障（[`hyperlu_internal.h`](hyperlu_internal.h), [`hyperlu_mf_real.c`](hyperlu_mf_real.c), [`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c), [`hyperlu_mf_complex.c`](hyperlu_mf_complex.c), [`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)）
- **根因**：在 4 vCPU 虚拟化环境下，纯忙等自旋屏障触发严重抢占雪崩（`crystm02`: `T3=23.3ms` → `T4=167.2ms` 慢 **7.18x**；`aft02`: `T2=12.5ms` → `T4=41.4ms` 慢 **3.31x**；`waveguide3D`: `T3=134.1ms` → `T4=259.5ms`）。
- **改动**：引入 `nics_fast_barrier_wait`（Linux `FUTEX_WAIT_PRIVATE`/`FUTEX_WAKE_PRIVATE`，扫描 `spin_limit ∈ {128, 512, 1024, 2048, 4096, 8192}` 后选定 **`spin_limit=512`**）。
- **实测收益**：
  - `aft02`：`F4` `43.5 ms` → **`10.53–11.21 ms`（~4x 提速，反超/持平 CKTSO `11.19 ms`）**，`R4=7.56–7.71 ms`（**1.27x 快于 CKTSO `9.79 ms`**）
  - `waveguide3D`：`F4` `388.2 ms` → **`160.2 ms`（2.42x，反超 CKTSO `200.0 ms`）**，`R4=141.2 ms`（**1.36x 快于 CKTSO `191.4 ms`**）
  - `DEV` 几何平均 `F4` vs CKTSO 从 `0.84x` 跃升至 **`1.05x`**

### E7. 实数多波前并行回代预收集 `ztmp` + AVX-512F 点积（[`hyperlu_mf_real.c`](hyperlu_mf_real.c)）
- **根因**：`nics_mf_solve_worker_entry` 回代 U 侧存在标量间址 `y[cols[q]]`，`wang4` / `wang3` 仅跑出 `5.5–7.7 GB/s`。
- **改动**：新增运行时分发 `mf_dot_pd_avx512`（16 doubles/iter），对 spine 与 subtree U 回代预收集 `ztmp[]` 转为连续 SIMD 点积，并将 spine 并行门控抬升至 `m >= 128 && bs >= 32` 减少屏障。
- **实测收益**：`wang4` `Sol` `21.25 ms` → **`17.67 ms`（+20%）**，`wang3` `Sol` `13.12 ms` → **`11.79 ms`（+11%）**。

### E8. 移除低效 AVX-512F gather/scatter 分支（[`hyperlu_factor_real.c`](hyperlu_factor_real.c)）
- **根因**：`sn_apply_w_avx512` 调用 `_mm512_i32gather_pd`/`scatter` 在不规则列索引上显著慢于连续 `tmp[] + sn_apply_panel`。
- **改动**：移除该分发分支并清理未使用静态函数，消除编译警告。

### E9. 多级嵌套剖分（ND）算法升级：METIS `UBFACTOR=1.20` + 单侧零代价压缩 + 叶子阈值下调 + `hist_v` 越界修复（[`hyperlu_nd.c`](hyperlu_nd.c)）
- **根因**：原 ND 实现在 `n <= 1536` 过早停止递归剖分，失衡上限 `0.54` 过紧，缺少 METIS `FM_2WayNodeRefine1Sided` 式的单侧分隔面压缩，且存在平衡 tie-break 偏差与 `hist_v` 邻居压栈越界 Bug。
- **改动**：
  1. 平衡 tie-break 修正为 `|vw[0] - vw[1]|`，失衡上限放宽至 **`max_side=0.60`**（对应 METIS `UBFACTOR=1.20`）；
  2. 在 2-sided FM 后追加**单侧零代价分隔面压缩**（吸收仅邻接 `A` 或仅邻接 `B` 的冗余 `S` 节点）；
  3. 递归叶子阈值从 `1536` 下调至 **`192`**（`min_side=48`, `depth=16`）；
  4. `hist_v`/`hist_old` 改为动态按需扩容（ASan 验证修复 `twotone` 等高枢纽子图堆越界崩溃）。
- **实测收益**（纯算法降填充，`51/51` 严格 `relres < 1e-8`）：
  - `wang4`：`nnzLU` `9.81M` → **`9.01M`（-8.2%）**，`fl` `6.32e9` → **`5.66e9`（-10.5%）**，`F1` **`439.8 ms`（2.46x 快于 CKTSO `1081.7 ms`）**，`F4` **`237.1 ms`（反超 CKTSO `248.0 ms`）**，`R4` **`230.6 ms`（反超 CKTSO `261.5 ms`）**，`Sol` `17.7` → **`12.95 ms`**
  - `ex11`：`nnzLU` `10.21M` → **`9.56M`（-6.4%，低于 CKTSO `11.05M` 达 13.4%）**，`F1` **`319.3 ms`（4.62x 快于 CKTSO）**，`F4` **`176.5 ms`（2.18x 快于 CKTSO）**，`R4` **`172.9 ms`（1.93x 快于 CKTSO）**，`Sol` **`12.38 ms`（1.27x 快于 CKTSO）**
  - `G2_circuit`：`nnzLU` `14.76M` → **`14.43M`**，`F4` **`210.8 ms`（1.22x 快于 CKTSO）**
  - `poisson3Db`：`F1` `4645` → **`4351 ms`**，`F4` `2538` → **`2295 ms`**，`Sol` `80.3` → **`74.2 ms`**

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
- **结论与原则**：维持 `1.5x` 弦图扩展上限；不对称电路应优先通过 **两阶段稠密尾块 Schur 补（已落地 `E5`）** 或 **非对称排序降填充** 优化。

### N3. 对 `twotone`/`scircuit` 放宽对称 ND 节点最大度 `max_d <= 1024`（**无填充收益且分析变慢，已回滚至 `256`**）
- **假设**：`twotone`（`max_d=371`）与 `scircuit`（`max_d=704`）仅因 `max_d > 256` 被排除在 ND 之外。
- **实测结果**：放宽后 `ND` 仍输给 `AMO3`/`AMO2`（`twotone` `nnzLU` 仍为 `8,677,710`），且 `scircuit` 的 `Analyze` 时间从 `638 ms` 涨至 **`990 ms`（+55%）**。
- **结论与原则**：`twotone` 的填充差距（`8.68M` vs CKTSO `7.06M`）源于**对 $A+A^T$ 做对称排序的固有局限**，而非 `max_d` 阈值。

### N4. 4 物理核上超配 `8` 线程（**4/5 矩阵变慢，上下文切换暴增 2000–10000x**）
- **实测结果**（4 物理核 Xeon，满分 `400%` CPU 利用率）：
  - `4T` 利用率已达 **`376%–389%`**，强制上下文切换 `nivcsw` 仅 **`6–24` 次**。
  - `8T` 下 `nivcsw` 暴增至 **`40,476–112,909` 次**，`apache1` 慢 18.4%（`349 → 414 ms`），`qc2534` 慢 29.6%（`131 → 169 ms`），`cant` 慢 4.7%，`twotone` 慢 2.9%。
- **结论与原则**：自旋屏障类并行求解器**绝对不要超过物理核数**。

### N5. `CMF` 在 `qc2534` 上降低 spine 并行阈值至 `F < 128U`（**负收益，已回滚至 `F < 256U`**）
- **实测结果**：`qc2534` 的 38 个 spine front 尺寸均为 `F=229/230`，每个 front 仅 `~334µs`（2 个 panel × 3 个屏障）。降至 `F < 128U` 后 futex 唤醒延迟抵消并行收益，`qc2534` `F4` 从 `52.9ms` 退化至 `56.2ms`，`waveguide3D` `F4` 从 `170.1ms` 退化至 `216.4ms`。
- **结论与原则**：小 front 链路必须保持单线程或使用纯用户态轻量流水，避免高频跨核屏障。

### N6. `CMF` 放宽 `L_21` 稳定度护栏至 `1e14`（**精度退化，已恢复至 `1e8`**）
- **实测结果**：`qc2534` 在 `1e14` 护栏下走 `CMF` 达到 `F1=49.4ms`（**2.92x 快于 CKTSO `144.5ms`**）与 `Sol=1.41ms`，但 `NicsLU_Solve` 原生残差升至 `7.65e-7`（未达 `1e-8` 门控）。恢复 `1e8` 护栏后回到 **`relres=5e-12`**（全量 **51/51** 严格通过）。

---

## 3. 当前已验证全量基线（51/51 严格 `relres < 1e-8`）

| Split | vs **KLU** | vs **UMFPACK** | vs **NICSLU_202110** | vs **CKTSO** |
|---|---|---|---|---|
| **DEV (21)** | `F1=4.63x F4=5.91x R4=3.24x Sol=1.48x` | `F1=8.16x F4=11.33x Sol=7.46x` | `F1=1.83x F4=2.02x R4=1.07x Sol=1.28x` | `F1=1.55x F4=1.05x R4=0.94x Sol=0.98x` |
| **HELDOUT (15)** | `F1=4.68x F4=6.28x R4=3.39x Sol=1.58x` | `F1=6.30x F4=8.27x Sol=8.84x` | `F1=1.65x F4=1.66x R4=0.79x Sol=1.18x` | `F1=1.41x F4=0.86x R4=0.71x Sol=1.02x` |
| **BLIND (15)** | `F1=4.05x F4=4.72x R4=2.48x Sol=1.57x` | `F1=10.55x F4=13.23x Sol=8.90x` | `F1=2.00x F4=2.05x R4=1.35x Sol=1.31x` | `F1=1.77x F4=1.02x R4=0.89x Sol=1.04x` |
| **通过率** | HyperLU **51/51** vs 39/51 | **51/51** vs 46/51 | **51/51** vs 46/51 | **51/51** vs 46/51 |

## 4. 下一阶段全面超越 CKTSO 路线图

1. **算法 P0（`twotone` / `onetone2` 降填充）**：内置纯 C **`COLAMD` / `HUND`**（基于 $A^T A$ 或超图非对称嵌套剖分），将 `twotone` `nnzLU` 从 `8.68M` 压向 `7.0M` 以下。
2. **算法 P0（`qc2534` / `mhd1280a` 动态主元）**：实现 **Restart Node + 流水线尾部分解**，使 `qc2534` 在保持 `relres < 1e-12` 前提下达到 `F4 < 30ms`；为 `mhd1280a`（`R4=4.12ms` 已超 CKTSO `7.07ms`）消除首次静态失败回退损耗。
3. **工程 P1（`hcircuit` / `circuit_1` / `circuit_3` / `young*` 与 `wang4` `Sol`）**：优化 `decide_threads` 低成本多核派发阈值与 `RMF` 尾块 `DTRSV` 4 线程并行化，力争 **3 个 split 全部 `F1/F4/R4/Sol > 1.0x`**。
