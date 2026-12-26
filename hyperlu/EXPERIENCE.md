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

### E10. 弦图补全非对称复数多波前（`CA-CMF`，[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)）
- **根因**：`conf5_0-4x4-10/14` 等晶格 QCD 复数矩阵虽 `nnz_l == nnz_u == 558,492`，但 `L` 与 `U` 存在轻微结构不对称，导致仅从 `U` 构建的 `sn->cols` 在 scatter 阶段失败并退回慢速标量 CSR。
- **算法**：新增 `cmf_build_sym_u()`，对 `B + B^T` 计算精确对称弦图补全 `U_sym`（带 `1.5x` 填充上限）及 `cmf_is_b_pattern_in_u()` 快速检测，使非对称复数矩阵无缝进入分离实虚部 AVX-512F ZMM 多波前引擎。
- **实测收益**：`conf5_0-4x4-10` `F1` `237.9` → **`99.1 ms`（3.36x 快于 CKTSO `332.8 ms`）**，`relres=2.0e-14`；`conf5_0-4x4-14` `F1` `243.4` → **`97.5 ms`（3.49x 快于 CKTSO `340.7 ms`）**。

### E11. 双队独立主干/BTF 块并发分解（`2-Team CMF`，[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)）
- **根因**：`conf5_0-4x4-10/14` 包含两个完全独立的 `1536×1536` BTF 块，各占 50% FLOPs；原 `max_sub = 0.24 * tot_fl` 将两个根全部归入 `spine_list` 串行逐块处理。
- **算法**：自动识别 2 个负载均衡的独立主干根，按根稳定划分 `spine_list` 并分配独立 `spine_M2` 与独立屏障，将 `nth` 线程拆分为两个并发团队（`nth/2` 线程/队），实现双块 panel + `ZTRSM` + `ZGEMM` 真并发且屏障参与者减半。
- **实测收益**：`conf5_0-4x4-10` `F4` `78.4` → **`50.4 ms`（1.70x 快于 CKTSO `85.8 ms`）**，`R4` `76.4` → **`42.2 ms`（1.90x 快于 CKTSO `80.0 ms`）**；`conf5_0-4x4-14` `F4` `87.4` → **`57.5 ms`（1.57x 快于 CKTSO `90.3 ms`）**，`R4` `84.0` → **`54.9 ms`（1.65x 快于 CKTSO `90.6 ms`）**。

### E12. 延迟主元复数多波前（`DP-CMF`，[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)）
- **根因**：`qc2534`（不定量子化学复数带状矩阵，`n=2534`）仅 3 个主元在非根 front 触发 `|L_21| > 1e4` 护栏，导致整阵放弃 `CMF` 退回慢速标量动态 CSR（`F1=225.8ms, F4=215.4ms`）。
- **算法**：按需触发的 Duff-Reid/MUMPS 风格延迟主元多波前：当非根 front 在阈值主元检查中遇到 `|L_21| > 1e3` 时，通过精确 `c_upd` 面板同步截断并将不稳定 `(row, col)` 对称延迟并入贡献块 `CB` 传递至父 front，由 `dp_row_gid`/`dp_col_gid` 精确追踪置换，结合 `dp_cb` 缓冲复用避免 `532KB` `mmap`/`munmap` 页错误及 2 屏障/front 并行 `ZGEMM`。
- **实测收益**：`qc2534` `F1` `225.8` → **`46.4 ms`（4.87x 提速，3.11x 快于 CKTSO `144.5 ms`）**，`F4` `215.4` → **`51.0 ms`（4.22x 提速）**，`Sol` `2.60` → **`1.30 ms`（1.90x 快于 CKTSO `2.47 ms`）**，原生精度从 `4.69e-12` 提升至 **`2.05e-14`（230x 更高精度）**。

### E13. 零屏障消元树森林并行 CSR 分解与零累加器并行回代（`ET-CSR` + `ET-Solve`，[`hyperlu_et_csr.c`](hyperlu_et_csr.c)）
- **根因**：`hcircuit`（105k 行, 1591 独立子树, 仅 0.2% spine）、`bcircuit`（68.9k 行, 35 独立子树, 0.6% spine）等宽电路矩阵在传统按层调度下付出 172–464 次屏障、`O(n)` 每线程清零和逐行原子轮询，且 `decide_threads` 因 `fl < 5e6` 强制单线程。
- **算法**：精确依赖闭包森林割（保证 `cross == 0`）→ LPT 桶合并（`<= 64` 桶）→ 1 屏障无锁提升 CSR 分解（零 `memset`、零 `par_row_done` 原子）；利用行优先 CSR `L[k,*]` 仅写 `y[k]` 的天然无冲突特性实现零累加器并行回代 `ET-Solve`。
- **实测收益**：
  - `hcircuit`（`BLIND`）：`F4` `9.6` → **`3.00 ms`（1.85x 快于 CKTSO `5.54 ms`）**，`R4` **`2.96 ms`（1.34x 快于 CKTSO `3.98 ms`）**，`Sol` **`1.14 ms`**，`relres=2.4e-15`
  - `bcircuit`（`HELDOUT`）：`F4` `14.5` → **`5.25 ms`（2.07x 快于 CKTSO `10.87 ms`）**，`R4` **`4.94 ms`（1.62x 快于 CKTSO `8.00 ms`）**，`Sol` **`1.10 ms`（1.75x 快于 CKTSO `1.92 ms`）**，`relres=7.0e-17`
  - `scircuit`（`DEV`）：`F4` **`28.8 ms`（反超 CKTSO `29.3 ms`）**，`R4` **`22.9 ms`（反超 CKTSO `24.2 ms`）**

### E14. 排序代价计算融合与单块内存池化（[`hyperlu_order.c`](hyperlu_order.c)、[`hyperlu_api.c`](hyperlu_api.c)）
- **根因**：每个排序候选在 `nics_compute_ordering()` 内已构建消元树并完成后序遍历，随后 `nics_estimate_ordering_cost()` 又发起 13 次独立 `malloc/calloc` 并重复构建同一棵消元树与后序序列。
- **算法**：新增 `nics_compute_ordering_and_cost()`，直接复用后序化阶段产生的消元树与后序数组（`0..n-1` 已为合法后序），零额外分配原地完成 Gilbert-Ng-Peyton 列计数与树高统计；`nics_estimate_ordering_cost()` 本身也将 13 次独立分配合并为单块连续 slab。
- **实测收益**：`scircuit` `Analyze` `1313.6` → **`740.7 ms`（1.77x）**、`nasasrb` `2656.4` → **`1766.6 ms`（1.50x）**、`aft02` `108.6` → **`86.0 ms`（1.26x）**、`mhd1280a` `16.7` → **`13.7 ms`（1.21x）**、`twotone` `3302.4` → **`2836.1 ms`（1.16x）**。

### E15. 排序桶队列惰性更新与 2 的幂次哈希掩码（[`hyperlu_order.c`](hyperlu_order.c)）
- **根因**：AMD/AMF/AMO 主循环中，Pass B 对每个候选节点无条件执行 `bq_remove` 再在 Pass C 执行 `bq_insert`（即使得分未变），且超变量哈希分桶使用昂贵的 `% n` 整数除法。
- **算法**：超变量哈希表容量取 2 的幂次并用 `& hmask` 替代 `% n`；Pass B 仅在节点被直接消去/吸收时移出队列，Pass C 中若存活节点已在队列且新旧得分相等则直接跳过 `bq_remove` + `bq_insert`。
- **附带收益**：顺带微幅降低 11/12 差异矩阵的 `nnzLU`（`scircuit` `2.265M → 2.252M`、`twotone` `8.678M → 8.671M`、`bcircuit` `948.8k → 944.4k`、`bcsstk17` `2.166M → 2.160M`），`scircuit` `F4` 进一步降至 **`22.4 ms`（1.30x 快于 CKTSO `29.3 ms`）**。

### E16. Schur 补稠密三角回代派发提升（[`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)）
- **根因**：`nics_td_solve()` 对 `K×K`（`twotone` 中 `K=2048`）稠密 `L_22`/`U_22` 三角回代逐行调用 `td_dot_pd()`，产生 4,095 次运行时 AVX-512 特征派发分支开销。
- **算法**：新增文件作用域 `td_solve_lu_dense_avx512()`，将 `td_use_avx512f()` 特征检测提升到循环外一次完成。
- **实测收益**：`twotone` `Sol` `22.56` → **`15.33 ms`（1.47x 提速）**，`DEV` 对 CKTSO 的 `Sol` 几何平均提升至 **`1.04x`**。

### E17. `ET-Solve` 置换/缩放/反缩放融合（屏障 4 → 2，[`hyperlu_et_csr.c`](hyperlu_et_csr.c)）
- **根因**：原 `nics_et_solve_worker_entry()` 先并行置换/缩放写入 `y[]`、过屏障、求解 `L`、过屏障、解 spine、过屏障、求解 `U`、过屏障、再反置换/反缩放写 `x[]`，共 4 个屏障和 2 轮全量 `y[]` 内存扫描。
- **算法**：新增 `et_solve_l_rows_fused()` 与 `et_solve_u_rows_rev_fused()`——因各子树行集合互不相交且 `cross == 0`，前代直接读取 `rs[rp[k]] * b[rp[k]]`，回代算完 `y[k]` 立即写 `x[cp[k]] = cs[cp[k]] * y[k]`，消除 2 个全屏障（**4 → 2，同步减半**）和 2 次 `O(n)` 扫描。
- **实测**：`hcircuit` `Sol` `1.14` → **`1.022 ms`**，`scircuit` `R4` `21.68` → **`21.27 ms`（1.14x 快于 CKTSO `24.2 ms`）**，`51/51` 全部 `relres <= 1e-12`。

### E18. 自适应排序候选提前淘汰（[`hyperlu_order.c`](hyperlu_order.c)、[`hyperlu_api.c`](hyperlu_api.c)、[`hyperlu_internal.h`](hyperlu_internal.h)）
- **根因**：并行评估 4–6 个排序候选时，早期已明显劣势的候选仍会跑完整轮消元与代价估计。
- **算法**：在 `NicsLUContext` 增加缓存行对齐的原子共享最优界 `par_order_best_bits`（IEEE-754 位序比较），候选完成时以无锁 CAS 更新最小值；`nics_compute_ordering_and_cost()` 每 256 步检查累计代价，在 `nel >= n/4` 且累计代价超过 `2.0 * best` 时提前终止并返回 `NICS_ERR_PRUNED`。
- **实测验证**：全量 51 矩阵 **`nnzLU` 差异为 `0/51`**（保守 `2.0x` 边界零误剪），`51/51` 严格通过。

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
- **实测结果**：`qc2534` 在 `1e14` 护栏下走 `CMF` 达到 `F1=49.4ms` 与 `Sol=1.41ms`，但 `NicsLU_Solve` 原生残差升至 `7.65e-7`（未达 `1e-8` 门控）。恢复 `1e8` 护栏并引入 `DP-CMF`（`E12`）后同时达成 `F1=46.4ms` 与 `relres=2.05e-14`。

### N7. `RMFE` 失败后懒构建 `Tail-Dense` 回退（**`onetone2` 慢 17%，已回滚**）
- **假设**：`onetone2` 在 `RMFE` 触发 `fabs(lv) > 1e5` 后懒构建 `tail_dense` 可绕过 1781 层屏障。
- **实测结果**：`onetone2` 命中 `tail_dense` 后 `F4` 从 `37.1 ms` 升至 **`43.5 ms`**（`F1` 从 `56.6 ms` 升至 `63.8 ms`），因尾块相对较小而前缀密集 scatter 成本偏高。正确解法是为 `RMFE` 引入 front 内局部选主元（类似 `CMF`/`DP-CMF`）。

---

## 3. 当前已验证全量基线（51/51 严格 `relres < 1e-8`，实际全部 `<= 1e-12`）

| Split | vs **KLU** | vs **UMFPACK** | vs **NICSLU_202110** | vs **CKTSO** |
|---|---|---|---|---|
| **DEV (21)** | `F1=5.05x F4=6.47x R4=3.40x Sol=1.55x` | `F1=8.83x F4=12.41x Sol=7.90x` | `F1=1.98x F4=2.21x R4=1.13x Sol=1.35x` | **`F1=1.68x F4=1.14x R4=1.00x Sol=1.04x`** |
| **HELDOUT (15)** | `F1=5.45x F4=7.87x R4=4.33x Sol=1.81x` | `F1=7.28x F4=10.23x Sol=10.26x` | `F1=1.89x F4=2.05x R4=0.99x Sol=1.34x` | **`F1=1.64x F4=1.08x`** `R4=0.90x` **`Sol=1.18x`** |
| **BLIND (15)** | `F1=4.30x F4=5.61x R4=2.97x Sol=1.67x` | `F1=11.67x F4=16.10x Sol=10.15x` | `F1=2.21x F4=2.51x R4=1.65x Sol=1.48x` | **`F1=1.94x F4=1.24x R4=1.10x Sol=1.20x`** |
| **通过率** | HyperLU **51/51** vs 39/51 | **51/51** vs 46/51 | **51/51** vs 46/51 | **51/51** vs 46/51 |

## 4. 下一阶段冲刺 2x 全面超越 CKTSO 路线图

1. **算法 P0（`onetone2`）**：为 `RMFE`（[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)）补齐 front 内部分选主元 / 延迟主元，将 `onetone2` `F4`/`R4` 从 `37.1 ms` 压至 `< 15 ms`，使 `HELDOUT R4` 同样跨过 `1.0x`。
2. **算法 P0（`twotone` 降填充）**：实现有向非对称 Markowitz 商图排序（`DA-AMF`），在不对称化 $A + A^T$ 前提下将 `twotone` `nnzLU` 从 `8.68M` 压向 `< 7.0M`。
3. **工程 P1（极小矩阵 `young1c/2c/4c`、`circuit_1`）**：为 $n < 3000$ 极小稀疏矩阵消除固定缓冲分配与冗余分支，压缩 `0.5ms → 0.2ms`。

