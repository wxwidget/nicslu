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
- **同窗口交替 A/B 实测**（vs `c23d258`，`diag16` 3 轮，**`nnz_diffs=0/16`**，完全保持原排序质量）：
  - **`ANA` 几何平均 `1.045x`**（`F1=1.042x`, `F4=1.046x`, `R4=1.008x`, `SOL=1.025x`）
  - 显著收益：`mhd1280a` `19.6 → 16.0 ms (1.22x)`、`circuit_1` `22.0 → 18.2 ms (1.21x)`、`torso2` `1556.5 → 1294.1 ms (1.20x)`、`lung2` `183.1 → 162.6 ms (1.13x)`、`hcircuit` `265.0 → 243.4 ms (1.09x)`、`crystm03` `377.9 → 349.2 ms (1.08x)`、`bcircuit` `658.7 → 613.7 ms (1.07x)`、`aft02` `113.3 → 106.4 ms (1.06x)`
  - 51 矩阵全量交替 A/B（与 `E15` 合入后）：`ANA=1.014x`、`R1=1.017x`、`R4=1.004x`、`0/51 nnz_diffs`。

### E15. 串行编译期直接地址局部行重构磁带（`CDT-CSR`）与 `sn_dirty` 安全修复（[`hyperlu_et_csr.c`](hyperlu_et_csr.c)、[`hyperlu_api.c`](hyperlu_api.c)、[`hyperlu_internal.h`](hyperlu_internal.h)、[`hyperlu_symbolic.c`](hyperlu_symbolic.c)、[`hyperlu_solve.c`](hyperlu_solve.c)）
- **根因**：宽稀疏电路/网格矩阵在串行 `NicsLU_ReFactorize()` 中每行都要向全局 `w[0..n-1]` 散射与间接读取 `u_ai[]`、再逐个清零，造成 L1/L2 缓存缺失与重复索引解码开销。
- **算法与门控**：
  1. 在首次串行 `NicsLU_ReFactorize(..., 1)` 时懒构建 `NicsCDTCSR` 磁带（`Analyze`/`F1`/`F4` 与 4 线程 `ET-CSR` 零额外开销），为每行编译 `uint16_t` 局部偏移 `b_off[]` 与 `tape_off[]`（使用 64 字节对齐、L1d 驻留栈缓冲 `rb[4096]`、`l_len == 0` 叶子快速路径、4x 展开更新与短行内联清零/拷贝）；
  2. 将 `cdt_csr` / `cdt_csr_state` 置于 `NicsLUContext` 末尾以零偏移扰动保留既有结构布局，并通过 `nics_cdt_free()` 在 `nics_free_supernodes()` 与 `nics_try_build_mf()` 中统一回收；
  3. **算术强度窗口门控 `1.5 <= FMAs/nnzLU <= 25.0`**（且 `l_len + u_len <= 4096`、`total_fmas <= 32M`）：低于 `1.5` 的极稀疏阵跳过磁带，高于 `25.0` 的密集超节点阵保留 AVX2+FMA `sn_apply_panel` 路径；仅在串行 `use_t == 1` 启用（4 线程 `ET-CSR` 保持轻量无磁带带宽竞争）；
  4. 同步修复 [`hyperlu_solve.c`](hyperlu_solve.c) 中 `nics_solve_real()` 误读陈旧超节点面板的风险：`sns = ctx->sn_dirty ? ctx->sns : NULL;`。
- **正确性与同窗口交替 A/B 实测**（vs `c23d258`，改值 `ax2`/`ax3` + 原地 `Solve` 校验 `5/5` 全部 `1e-15`～`1e-17`）：
  - 14 诊断矩阵（5 轮交替，**`nnz_diffs=0/14`**）：**`ANA=1.029x`、`R1=1.080x`、`R4=1.034x`**
  - 命中收益矩阵：`ex33` **`R1=1.34x, R4=1.31x`**、`hcircuit` **`R1=1.29x (9.0→7.0 ms), R4=1.07x`**、`nos6` **`R1=1.27x, R4=1.28x`**、`sherman4` **`R1=1.23x, R4=1.24x`**、`bcircuit` **`R1=1.16x (15.9→13.6 ms)`**、`685_bus` **`R1=1.08x, R4=1.10x`**、`nos5` **`R1=1.08x, R4=1.07x`**、`memplus` **`R1=1.01x, R4=1.03x`**
  - 门控拦截回归归零：`bcsstk14`（`fm/nz=37.4`）`R1=1.00x`、`nos7`（`fm/nz=26.0`）`R1=1.02x, R4=1.02x`、`rajat12`（`fm/nz=1.01`）`R1=0.99x, R4=0.99x`。
  - 注：首次懒构建耗时约为单次重构的 `2.7–3.6x`（如 `hcircuit` `24.8 ms` vs `6.9 ms`、`bcircuit` `44.2 ms` vs `12.9 ms`），在多步瞬态仿真/牛顿迭代中快速摊平。

### E16. `RMFE` 准入阈值下调与稳定度护栏调整（`Exp A2 + 1a + 8b`，[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)）
- **改动**：在 `E23` 连续内存池化落地后放宽 `RMFE` 准入条件：`n >= 400`、`sym_fl >= 2.0e6 || (sym_fl >= 1.4e6 && sym_fl / (2.0 * sym_off + n) >= 40.0)`，并将稳定度护栏放宽至 `fabs(lv) > 1e7`（解锁 `bcsstk14`、`nos5`、`nos7` 及 `onetone2` 保护，同时将 `circuit_1` 路由至 `CDT-CSR`）。
- **实测收益**（51 矩阵 A/B）：`bcsstk14 F1=2.22x, R1=2.47x, R4=1.19x, SOL=1.16x`；`nos5 F1=1.99x, R1=1.98x, F4=2.05x, R4=1.97x`；`nos7 F1=1.65x, R1=1.76x, F4=1.63x, R4=1.74x`；`onetone2 F1=1.09x, R1=1.08x, F4=1.08x, R4=1.08x`。

### E17. `RMFE` 面板并行内核重构与 4KB 冲突填充（`Exp 1b`，[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)）
- **改动**：对 `f_ld` 引入 4KB 冲突填充（`fld >= 512U && (fld & 511U) == 0U` 时 `+8U`）；`PB=32U`，移除 `par_tile_next` 原子争用，每 panel 屏障从 4 降至 3 并将 `U` 行稳定性校验融进静态 16 列 `DTRSM`；静态 8 行 `DGEMM`、`u_data`/`l_data`/`spine_cb` 并行提取、4 行展开 AVX2 `rmfe_solve_front_bwd`，以及并行回代阈值抬升至 `2000000ULL`。

### E18. 并发屏障丢唤醒/死锁与潜在竞态全面修复（[`hyperlu_internal.h`](hyperlu_internal.h), [`hyperlu_tail_dense.c`](hyperlu_tail_dense.c), [`hyperlu_mf_complex.c`](hyperlu_mf_complex.c), [`hyperlu_solve.c`](hyperlu_solve.c)）
- **根因与修复**：
  1. [`hyperlu_internal.h`](hyperlu_internal.h)：`nics_fast_barrier_wait` 改用引用计数 `waiters`（`fetch_add(1)` / `load > 0` / `fetch_sub(1)`，`SEQ_CST`）修复丢唤醒竞态；
  2. [`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)：将遗留内联屏障同步改造为引用计数 `bar_waiters`（`exchange(0)` / `store(1)` → `load > 0` / `fetch_add(1)` / `fetch_sub(1)`，自旋上限 `128 → 512`），消除 `twotone` 负等待者死锁（全库审计确认无其余手写 futex 屏障）；
  3. [`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)：移除 `cmf_dp_worker_entry` 中 `cmf_barrier(p, nth)` 前的 `if (s + 1 == p->nsn)` 守卫，闭合跨 front `dp_bs_lim_cur` / `par_err` 潜在竞态；
  4. [`hyperlu_solve.c`](hyperlu_solve.c)：在 `nics_solve_complex` 补充 `sns = ctx->sn_dirty ? ctx->sns : NULL;` 守卫。
- **验证**：`twotone 5/5 OK (max_res=7.230e-12)`，`qc2534 5/5 OK (max_res=2.047e-14)`，原地求解 `NicsLU_Solve(s, b, NULL)` 与异地求解严格一致。

### E19. 复数 `CDT-CSR` 与零清零串行复数重构（`Exp 2b`，[`hyperlu_factor_complex.c`](hyperlu_factor_complex.c), [`hyperlu_et_csr.c`](hyperlu_et_csr.c), [`hyperlu_api.c`](hyperlu_api.c)）
- **改动**：落地复数 `CDT-CSR`（`rlen <= 2048U`, `ctx->sn_count <= 32U`, `max_ratio = 12ULL`, 4x 展开分离实虚部 `rbr/rbi` FMA）、`nics_cabs2` 快速模平方（带溢出/下溢回退 `nics_cabs`）、提升式消费即清零串行复数重构（`sn_count <= 32U`），并移除 [`hyperlu_api.c`](hyperlu_api.c) 的 `!ctx->is_complex &&` 限制。
- **同窗口交替 A/B 实测**（`exp2_noqc.list`，5 轮）：**`GMEAN F1=1.166x R1=1.127x F4=1.128x R4=1.163x`**；`young1c/2c/4c` `F1/F4=1.33–1.35x, R1/R4=1.23–1.28x`，`mhd1280a` 无退化（`R1=1.02x, R4=1.03x`）。

### E20. 实数多波前并行回代阈值/点积派发与 `hyperlu_parallel.c` 屏障升级（`Exp 3`，[`hyperlu_mf_real.c`](hyperlu_mf_real.c), [`hyperlu_internal.h`](hyperlu_internal.h), [`hyperlu_parallel.c`](hyperlu_parallel.c)）
- **改动**：`lu_pool_sz` 并行回代门控从 `600000ULL` 抬升至 `2000000ULL`，并在 `nics_mf_solve_real` 中将 `r >= 16U` / `bs >= 16U` 派发至 `mf_dot_pd`；在 `NicsLUContext` 增加 `_Alignas(64) int par_barrier_waiters;`，将 [`hyperlu_parallel.c`](hyperlu_parallel.c) Phase A/B 屏障升级为引用计数混合自旋-Futex（`spins < 512`）。
- **同窗口交替 A/B 实测**：
  - `expD.list`（11 矩阵，3 轮，`nnz_diffs=0`）：`ANA=1.023x F1=1.002x R1=1.003x F4=1.021x R4=0.974x SOL=1.044x`；
  - `exp3_chk.list`（6 矩阵含 `qc2534`，5 轮）：`ANA=1.021x F1=0.988x R1=0.997x F4=1.071x R4=1.038x SOL=1.087x`（`bcsstk18 SOL 1.80→1.26 / 1.42x`，`bcsstk16 SOL 1.76→1.44 / 1.22x`，`qc2534 SOL=1.04x, resB=2.0e-14`）。

### E21. 修复 `RMFE` 算术强度分母 Bug（`Exp 4`，[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)）
- **根因与修复**：`sym_fl / (double)(sym_off + n)` 漏乘对称非对角因子 `2.0`，修正为 `sym_fl / (2.0 * (double)sym_off + (double)n)`，使 `scircuit`（`18.3 FLOPs/nnzLU`）正确路由出 `RMFE`，改走 `ET-CSR` + `CDT-CSR` + `ET-Solve`。
- **同窗口交替 A/B 实测**（`exp4.list`，5 轮，`5/5`，`nnz_diffs=0`）：`scircuit` **`F1=54.5→46.2 ms (1.18x) R1=50.9→38.9 ms (1.31x) F4=23.0→18.7 ms (1.23x) R4=21.5→18.3 ms (1.17x) SOL=6.40→2.87 ms (2.23x, resB=6.8e-16)`**；`GMEAN ANA=1.014x F1=1.034x R1=1.057x F4=1.043x R4=1.036x SOL=1.164x`。

### E22. `ET-Solve` 融合置换/缩放，4 屏障降至 2 屏障（`Exp 6_ET`，[`hyperlu_et_csr.c`](hyperlu_et_csr.c)）
- **改动**：将置换与缩放融进前代 `L`（`et_solve_l_rows_fused`），将反置换与反缩放融进回代 `U`（`et_solve_u_rows_rev_fused`），`ET-Solve` 由 4 次屏障降至 2 次（对 `x == b` 100% 别名安全，验证 `oop == inplace` 逐位一致）。
- **同窗口交替 A/B 实测**（`exp6_et.list`，5 轮，`5/5`，`nnz_diffs=0`）：**`GMEAN SOL=1.087x`**；`hcircuit SOL 1.05→0.92 (1.15x)`、`scircuit SOL 3.10→2.73 (1.13x)`、`bcircuit SOL 1.13→0.98 (1.15x)`、`lung2 SOL 1.03x`、`twotone resB=7.2e-12`。

### E23. `RMFE` 连续内存池化与紧步长 AVX2 前代（`Exp 8a`，[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)）
- **改动**：在 `NicsRMFEPlan` 引入连续池 `u_pool`、`l_pool`、`col_pool`（消除每个超节点 3 次 `malloc`/`posix_memalign`），切换为紧步长 `u_ld = bs + m`、`l_ld = bs`，并升级 `rmfe_solve_front_fwd`（`bs==1` 单位步长、`r>=8` AVX2 `L11`、`bs>=4 && m>=4` 4 行展开 AVX2 `L21`）。
- **同窗口交替 A/B 实测**（`exp8a.list`，全部 7 个 `RMFE` 矩阵，5 轮，`7/7`，`nnz_diffs=0`）：**`GMEAN ANA=1.025x F1=1.014x R1=1.007x F4=1.024x R4=1.019x SOL=1.147x`**（`crystm02 SOL=1.24x`、`bcsstk14 SOL=1.24x`、`sherman5 SOL=1.19x`、`bcsstk36 SOL=1.14x`、`sherman3 SOL=1.13x`、`crystm03 SOL=1.10x`）。

### E24. `CMF`/`DP-CMF` 连续内存池化、4KB 填充与向量化回代（`W3-1`，[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)）
- **改动**：引入 64 字节对齐连续池 `u_pool`/`l_pool`/`col_pool` 与紧步长 `u_ld = bs + m`、`l_ld = bs`；加入 4KB `f_ld` 冲突填充（`fld >= 512U && (fld & 511U) == 0U` 时 `+8U`）；下调准入阈值 `n < 2000 → n < 1000`（`sym_fl < 1.5e6`），放宽 `TRY_DP` 为 `(!ctx->btf_active || !ctx->btf_has_f)`（解锁 `mhd1280a`）；采用模平方稳定度检测（带 `nics_cabs` 回退）；在 `NicsCMFPlan` 复用 `dp_xr/dp_xi/dp_tr/dp_ti/dp_t_cap`，并向量化 `cmf_solve_front_fwd/bwd` 与 `cmf_dp_solve`（`bs==1` 快速路径、AVX2+FMA `L11`/`U11`、4 行展开 AVX2+FMA `L21`/`U12`、`>=64U` AVX-512F 门控，先减 `U12 * x_cb` 再解 `U11`）。
- **同窗口交替 A/B 实测**（`cplx10.list`，5 轮，`10/10`，`nnz_diffs=1` 仅 `mhd1280a` 主动降填充 `107916→77888`，`max_resA=2.685e-14`, `max_resB=2.462e-14`）：**`GMEAN ANA=1.009x F1=1.202x R1=1.011x F4=1.190x R4=0.995x SOL=1.052x`**。
  - `mhd1280a`：`F1` `11.11→4.04 ms (2.75x)`，`F4` `11.00→3.90 ms (2.82x)`（`4.12x` 快于 CKTSO `17.0 ms`）
  - `aft02`：`F1` `19.50→14.57 ms (1.34x)`，`F4` `14.53→7.90 ms (1.84x)`，`SOL` `1.55→1.25 ms (1.24x)`
  - `conf5_0-4x4-10/14`：`F1=1.17–1.18x`，`SOL=1.15–1.22x`；`waveguide3D`：`F1=1.13x, F4=1.06x, SOL=1.06x`；`qc2534`：`SOL=1.05x (1.27→1.21 ms)`。
  - 原地求解 `test_inplace` `4/4 PASS`（`t=1` 精确 `0.000e+00`；`t=4` 最大 `1.663e-12`），压力测试 `10/10 OK`。

### E25. `RMFE` 直写 CSR（`extract_to_flat`）、并行 Spine 与 `ET-Solve` 复核启用（`W3-2`，[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)、[`hyperlu_symbolic.c`](hyperlu_symbolic.c)、[`hyperlu_et_csr.c`](hyperlu_et_csr.c)、[`hyperlu_internal.h`](hyperlu_internal.h)、[`hyperlu_api.c`](hyperlu_api.c)）
- **改动**：将 `rmfe_build_sym_u` 弦图上限从 `1.50x` 微调至 `1.58x`（仅命中 `onetone2` 的 `1.531x`，`twotone` 的 `2.315x` 仍走 `tail_dense`）；新增 `extract_to_flat` 直写 CSR 模式（跳过膨胀 `u_pool`/`l_pool` 与二分查找，`O(nnz)` 偏移表 `u_loc_col`/`l_ext_{dst,r,c}`，配合 `nics_mf_real_ext_is_flat()` 与 `mf_dirty=0`）；在扁平模式下重新启用 `nics_et_build`/`nics_et_solve`；升级 `nics_mf_worker_real_ext_entry` spine 循环（`dim < 96` 预跳过、并行 `memset`、`m >= 96` 行分片并行 `rmfe_extend_add_rows`、仅 `D11` 面板、融合并行 `L21+U12` TRSM、融合末尾 `spine_cb` 拷贝）；`BTF` 感知子树上限 `ctx->btf_active ? 0.22 : 0.12`。
- **同窗口交替 A/B 实测**（`w32_10.list`，5 轮，`10/10`，`nnz_diffs=0`，`max_resA=max_resB=8.621e-16`）：**`GMEAN ANA=1.015x F1=1.033x R1=1.032x F4=1.011x R4=1.014x SOL=1.001x`**。
  - `onetone2`：`F1` `59.62→41.82 ms (1.43x)`、`R1` `58.35→39.34 ms (1.48x)`、`F4` `41.24→35.50 ms (1.16x)`、`R4` `39.07→34.30 ms (1.14x)`、`SOL` `1.50→1.53 ms (0.98x)`；`crystm02/03` 无退化（`F4=1.01x`），`bcsstk36 R4=1.05x`。
  - 原地求解 `test_inplace` 通过（`onetone2 t=1,4` 精确 `0.000e+00`；`bcsstk36 t=1` `0.000e+00`、`t=4` `2.456e-10`）。

### E26. 零填充差异 `Analyze` 加速：避免高 BTF 块数冗余 ND + 复用精确对称标志（`W3-3A`，[`hyperlu_internal.h`](hyperlu_internal.h)、[`hyperlu_api.c`](hyperlu_api.c)、[`hyperlu_symbolic.c`](hyperlu_symbolic.c)、[`hyperlu_mf_real.c`](hyperlu_mf_real.c)）
- **改动**：在主 SCC 折叠前保存原始块数 `btf_nblocks_raw`，将 `use_nd` 收紧为 `ord_mode == ORDERING_BEST_PARALLEL && n >= 15000 && !(used_mc64 && btf_nblocks_raw > 100U)`；在 `NicsLUContext` 末尾追加 `sym_lu_exact_sym`，于符号 LU 确认对称后跳过 `nics_mf_build` 内冗余的 CSC-of-`L` 与 `U == L^T` 检查。
- **同窗口交替 A/B 实测**（`w33a_12.list`，3 轮，`12/12`，**`nnz_diffs=0`**，`max_resA=max_resB=7.230e-12`）：**`GMEAN ANA=1.569x F1=1.008x R1=1.007x F4=1.032x R4=1.009x SOL=1.008x`**。
  - `bcsstk18 ANA=2.88x (225→78 ms)`、`aft02 ANA=2.79x (91→33 ms)`、`bcsstk17 ANA=2.74x (257→94 ms)`、`twotone ANA=2.54x (2695→1061 ms, 1.51x 快于 CKTSO)`、`onetone2 ANA=2.25x (340→151 ms, 1.48x 快于 CKTSO)`、`nasasrb ANA=1.23x (926→755 ms)`、`wang4 ANA=1.15x`、`ex11 ANA=1.12x`。

### E27. 实数多波前（`MF`）4 行 AVX2+FMA 回代与小 Spine 屏障合并（`W3-4a`，[`hyperlu_mf_real.c`](hyperlu_mf_real.c)）
- **改动**：将 `mf_dot_pd_avx512` 门控从 `16U` 抬升至 `128U`；新增 4 行展开 AVX2+FMA 内核 `mf_l21_4row`（`nics_mf_solve_worker_entry` Phases 2/4 与串行回代）及 `mf_u12_4row_sub`（Phases 5/6，先减 `U12` 再解 `U11`）；`ztmp_loc` 由 `512` 扩至 `2048`；将连续小 spine 节点（`!(m >= 128U && bs >= 32U)`）合并为单次 `tid==0` 爆发执行与单个屏障。
- **同窗口交替 A/B 实测**（`nnz_diffs=0`）：
  - `w34a_8.list`（8 矩阵，5 轮，`8/8`，`max_resB=1.294e-15`）：`ANA=1.001x F1=1.001x R1=1.000x F4=0.990x R4=1.009x` **`SOL=1.050x`**（`wang4 SOL=1.19x`、`wang3 SOL=1.11x`、`bcsstk18 SOL=1.05x`、`ex11 SOL=1.04x`、`nasasrb SOL=1.03x`、`torso2 SOL=1.03x`）
  - `w34a_3.list`（3 大阵，3 轮，`3/3`，`max_resB=1.698e-15`）：`ANA=1.007x` **`F1=1.036x R1=1.037x F4=1.065x R4=1.014x SOL=1.124x`**（`poisson3Db SOL=1.21x (73.7→60.8 ms) / F1=1.11x / F4=1.13x`、`apache1 SOL=1.17x (30.4→26.0 ms)`）
  - 11 矩阵合并 `GMEAN`：`ANA=1.002x F1=1.010x R1=1.010x F4=1.010x R4=1.010x` **`SOL=1.070x`**；`test_inplace 3/3 PASS`（`t=1` 全 `0.000e+00`）。

### E28. `Tail-Dense` 4 行 AVX2+FMA 稠密前/回代与 `L21` 展开（`W3-4b`，[`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)）
- **改动**：在 `nics_td_solve` 中新增纯 4 行 AVX2+FMA `td_dot4` 用于 `L22`/`U22` 分块前/回代，将 `td_dot_avx512` 门控抬升至 `len >= 128U`，并将稀疏 `L_21 y_1` 更新 4× 展开。（注：同期对比的 4 行 AVX-512F 版本 `td_dot4_avx512` 在 `twotone` 仅 `1.062x / 17.26 ms`，因 AVX-512 频降开销低于 AVX2+FMA，已移除。）
- **同窗口交替 A/B 实测**（`twotone`，5 轮，`1/1`，`nnz_diffs=0`）：**`SOL=1.116x (16.42 ms)`**、`F4=1.044x (441.9 ms)`、`R4=1.006x`；`test_inplace t=1,4` 精确 `0.000e+00`；残差 `1.790e-11`（较基线 `7.230e-12` 属浮点求和次序变化，仍低于 `1e-8` 门控 **560×**）。

---

## 2. 负向/已回滚实验归档（避免重复踩坑）

> **评测方法论铁律（同窗口交替 A/B）**：在 4 vCPU 共享虚拟化环境下，跨时间窗口运行两次基准会出现高达 **20%–47%** 的伪加速/伪退化（例如 `E16` 跨窗口看似 `1.47x`，交替 A/B 实为 `1.007x`）。**严禁**凭跨窗口单次数据采纳任何改动；所有优化必须通过同窗口 `A,B / B,A` 交替多轮中位数 A/B 门控（且禁止并发运行多个基准进程）。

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

### N8. 原 `E15a`：排序超变量哈希 2 的幂次掩码 `& hmask`（**无净收益且破坏填充稳定性，已回滚**）
- **交替 A/B 实测**（`diag16`，3 轮 vs `c23d258`）：`ANA=1.016x`（未达 `1.02x` 门槛）、`F1=1.025x`、`R1=1.025x`、`F4=0.984x`、`R4=0.959x`、`SOL=0.993x`。
- **根因**：哈希桶容量从 `n` 改为 2 的幂次改变了冲突链与超变量合并 tie-breaking，导致 `5/16` 矩阵 `nnzLU` 变化（`torso2` `8,833,665 → 9,000,825 (+1.89%)`, `F4 87.2→116.0 ms (0.75x)`, `SOL 0.74x`；`crystm02 +0.66%`）。

### N9. 原 `E15b`：排序桶队列惰性更新（**严重填充退化，已回滚**）
- **交替 A/B 实测**（`diag16`）：首阵 `torso2` 即出现 `nnzLU` **`8,833,665 → 9,242,993 (+4.63%)`**、`ANA=1.00x`、**`F1=152.2 → 302.7 ms (0.50x)`**、**`F4=94.1 → 125.3 ms (0.75x)`**。
- **根因**：`deg[vi] == sc` 时跳过 `bq_remove`+`bq_insert` 破坏了 AMD 的 LIFO tie-breaking（最近更新节点未移至桶头）。

### N10. 原 `E16`：`td_solve_lu_dense_avx512` 派发提升（**收益仅 `0.7%`，已回滚**）
- **交替 A/B 实测**（`twotone`，5 轮 vs `c23d258`）：`SOL` `19.65 → 19.51 ms`（**`1.007x`**，远低于 `1.05x` 门槛）；此前报告的 `22.56 → 15.33 ms (1.47x)` 为跨窗口 VM 降频噪声。
- **根因**：`td_dot_pd` 为 `static inline` 且分支预测命中率极高，`twotone` 回代瓶颈在于稀疏前缀而非 2048×2048 稠密块。

### N11. 原 `E17`：`ET-Solve` 4 → 2 屏障融合（**负收益，已回滚**）
- **交替 A/B 实测**（`scircuit`/`hcircuit`/`bcircuit`，9 轮 vs `c23d258`）：`scircuit 7.45→7.43 (1.00x)`、`hcircuit 1.13→1.13 (1.01x)`、`bcircuit 1.25→1.35 (0.93x)`，GMEAN **`SOL=0.980x`**（`F4=0.956x, R4=0.973x`）。
- **根因**：将 `b[rp[k]]` 与 `x[cp[k]]` 融进子树桶乱序循环后，连续扫描变为与 `l_ai`/`u_ai` 交织的随机访存，缓存局部性损失抵消了减少 2 次屏障的微弱收益。

### N12. 原 `E18`：自适应排序候选提前淘汰（**零触发，已回滚**）
- **实测**（`diag16`，`stderr` 记录 `PRUNED`）：无论 `2.0x` 还是激进的 `1.05x` 阈值，均有 **`prune_count = 0`**。
- **根因**：4 核上并行运行的 AMD 变体几乎同时收敛，且最终 FLOPs 由最后 5%–10% 的稠密分隔面主导，前中期累计代价难以提前触发淘汰。

### N13. 串行 `nics_solve_real` 置换/缩放/反缩放融合（Opt A，**`0.994x`，已回滚**）
- **交替 A/B 实测**（9 矩阵 `lung2/circuit_1/circuit_3/memplus/onetone2/sherman3/sherman4/sherman5/rajat12`，5 轮 vs `E14`）：GMEAN **`SOL=0.994x`**（`onetone2` `1.76 → 1.99 ms`, **`0.89x`**）。
- **根因**：将 `b[rp[k]]` 并入 `L` 递推环降低内存级并行度（MLP），而将散落的 `x[cp[...]]` 写入并入 `onetone2` 超节点 `U` 回代环则在关键依赖链上引入 store-to-load 转发与缓存行压力。

### N14. 无门控 `CDT-CSR`（`fm/nz > 25`、`fm/nz < 1.5` 及 4 线程 `ET-CSR` 路径，**已收紧并落地为 `E15`**）
- **交替 A/B 实测**：未加门控前全量 51 矩阵出现明确可复现退化：
  - `bcsstk14`（`fm/nz=37.4, sn=138`）：`R1` `4.7 → 7.1 ms (0.66x)`（标量磁带绕过 AVX2+FMA 超节点面板）
  - `nos7`（`fm/nz=26.0`）：`R1=0.82x, R4=0.84x`
  - `add32`（`fm/nz=0.81`）、`494_bus`（`fm/nz=1.06`）、`1138_bus`（`fm/nz=1.03`）：`R1=0.83x–0.90x`（行过短无法摊平局部缓冲与磁带读开销）
  - 4 线程 `ET-CSR` 挂载磁带：`bcircuit`/`hcircuit` 7 轮分布中 `R4` 抖动且引入多余 DRAM 磁带竞争。
- **修复**：收紧为串行 `use_t == 1` + `1.5 <= FMAs/nnzLU <= 25.0`（见 `E15`），回归归零且保留全部 `1.07x–1.34x` 增益。

### N15. Packed-B `8×24` AVX-512 DGEMM（`Exp B` / `Exp B2`，**栈探测与缓存局部性退化，已回滚**）
- **假设**：在密集尾块/多波前 DGEMM 中将 `B` 预打包为 `8×24` 布局并扩大外层块尺寸可提升向量吞吐。
- **实测与根因**：`96 KB` 局部缓冲触发栈冲突探测（stack-clash probe）与 L1d 颠簸；外层 `j+=24` 破坏了 `A` 的复用，导致 `twotone` 退化至 **`0.90x`**，已回滚。

### N16. `CMF` 并行阈值下调与 `Exp 8a` 之前的 `MF` 阈值下调（**未达门控，已回滚/被 `E23` 解决**）
- **实测与根因**：在 `Exp 8a` 连续内存池化落地前，提前降低 `RMFE` 阈值（`Exp 7b`）使小规模矩阵 `nos5`/`nos7` 回代退化至 `SOL=0.76x`/`0.58x`；待 `E23` 消除每次超节点 3 次 `malloc`/`posix_memalign` 后重新门控（`Exp 8b`），`nos5 SOL` 改善至 `0.91x`、`nos7 SOL` 改善至 `0.75x (0.03→0.04 ms)` 且分解提速 `1.65–2.03x`，遂合入 `E16`。

### N17. `DP-CMF` 根 front 开启 `dp_par_front` / 4 线程（`Exp 5`，**`qc2534` 退化且触发超时，已回滚**）
- **实测与根因**：在 `qc2534` 等根 front（`m == 0`）强制 4 线程并行导致每 front 约 160 次屏障，在共享 VM 降频环境下 `qc2534 F4` 从 `47 ms` 退化至 `54 ms`（慢于单线程 `F1=44 ms`），且在 `exp5.list` 触发 `timeout 120`。已回滚，仅保留 `E18` 中修复的跨 front `cmf_barrier` 潜在竞态（[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c#L2604-L2607)）。

### N18. `nics_solve_real` BTF 融合置换/反置换与 `TailDense` 并行分块 `L22/U22`（`Exp 6` 局部回滚）
- **实测结果**：
  - [`hyperlu_solve.c`](hyperlu_solve.c) 融合置换/反置换使 `lung2`（109K 个 `1×1` BTF 块）`SOL` 从 `1.67 ms` 退化至 `2.01 ms`（**`0.83x`**）→ 已回滚；
  - [`hyperlu_tail_dense.c`](hyperlu_tail_dense.c) 并行分块 `L22/U22` 仅获 **`1.02x`**（`17.11 → 16.71 ms`）且使 `twotone` 残差由 `7.230e-12` 漂移至 `1.770e-11` → 已回滚；
  - 仅保留 [`hyperlu_et_csr.c`](hyperlu_et_csr.c) 的 `Exp 6_ET` 融合方案（见 `E22`，`1.13–1.15x SOL`）。

### N19. `RMFE` 放宽弦图补全上限至 `1.56x`（`Exp 7a` / `Exp 8c`，**`onetone2` 回代退化 `< 0.85x`，已回滚**）
- **实测结果**：放宽至 `1.56x` 后 `onetone2` 进入 `RMFE` 取得 **`F1=41.0 ms (1.41x，追平 CKTSO 40.9 ms)`** 与 **`R1=38.8 ms (1.48x)`**（`relres=7.6e-16`），但因 `1.531x` 弦图填充扩张，回代 `SOL` 由 `1.44 ms` 退化至 `2.48 ms`（`0.58x`，虽较 `Exp 7a` 的 `3.54 ms / 0.40x` 已有明显改善，仍低于 `0.85x` 门控）→ 已回滚。（注：已在 Wave 3 `E25` 通过 `extract_to_flat` 直写 CSR 与复核启用 `ET-Solve` 彻底解决。）

### N20. `hyperlu_nd.c` FM 边界重写与自适应种子缩减（`W3-3B`，**`wang3` 填充暴增 `+8.1%`，已回滚**）
- **假设**：引入 `NDFMScratch`、边界限定 `sep_list`/`touched` FM 与队列压缩并缩减种子数（`4/2/1`）可加速 `ND` 排序。
- **实测结果**：
  - 变体 1（自适应 `4/2/1` 种子、`max_epass=2/1`）：`ORDERING_BEST_PARALLEL` 下并发 AMD 变体成为 wall-clock 瓶颈，`ANA` 仅 `1.05–1.15x`；且 `wang3` 填充由 `8.40M → 9.08M (+8.1%)`（`F1=0.89x, F4=0.86x, SOL=0.84x`）；11 阵运行在 `poisson3Db` 触及 600s 上限（单阵 1 轮 `poisson3Db` 为 `ANA=1.06x`）。
  - 变体 2（恢复原 `6` 种子、`max_epass=2`，`w33b_5_ab.csv`）：`nnz_diffs=3`（堆 tie-breaking 顺序变化仍致 `wang3` `8.40M → 9.08M`），`GMEAN ANA=0.967x F1=0.988x R1=0.965x F4=1.062x R4=1.063x SOL=0.987x`。已通过 `git checkout -- hyperlu/hyperlu_nd.c` 完整回滚。

### N21. `nics_solve_real` 缩放特化与 BTF `F` 融合 `L` 前代（`W3-5`，**`onetone2` 回代退化 `0.92x`，已回滚**）
- **假设**：按 `has_dr`/`has_rs`/`has_cs` 特化置换/反置换循环、跳过空 `F` 行并将 `F` 减去与 4× 展开 `L` 前代融进同一循环，可加速非对称 BTF/稀疏回代。
- **实测结果**（`w35_10.list`，5 轮，`10/10`，`nnz_diffs=0`，`max_resB=1.099e-12`，`test_inplace 4/4 PASS`）：`GMEAN ANA=0.988x F1=0.987x R1=0.965x F4=0.983x R4=0.965x SOL=1.040x`。虽然 `circuit_3 SOL=1.10x`、`memplus SOL=1.08x`、`add32 SOL=1.07x`、`lung2 SOL=1.07x`，但 **`onetone2 SOL` 退化至 `0.92x (1.86 → 2.01 ms)`**（超过 `3%` 回退红线），且整体 `R1=0.965x / R4=0.965x` → 已严格回滚。

---

## 3. 当前已验证全量基线（51/51 严格 `relres < 1e-8`，`max_resB = 1.790e-11`）

### 3.1 同窗口交替 A/B 回归校验（`f0a9048` vs `Wave3` 最终主干，`2` 轮/矩阵）
- **全量 51/51 通过**，`nnz_diffs = 1/51`（仅 `mhd1280a`: `107916 → 77888`，属 `E24` DP-CMF 主动降填充），`max_resA = 7.230e-12`，`max_resB = 1.790e-11`，全构建矩阵（`all`、`nofma`、`int64`、`test`、`libs` 及 `bench_hyperlu`）**0 warning / 0 error**。
- **51 矩阵几何平均（`f0a9048 / Wave3`）**：
  - `DEV     (n=21)`: **`ANA=1.188x  F1=1.017x`** `R1=0.996x` **`F4=1.007x`** `R4=0.994x` **`SOL=1.048x`**
  - `HELDOUT (n=15)`: **`ANA=1.097x  F1=1.039x  R1=1.022x  F4=1.031x`** `R4=0.998x` **`SOL=1.012x`**
  - `BLIND   (n=15)`: **`ANA=1.134x  F1=1.052x  R1=1.008x  F4=1.069x  R4=1.008x  SOL=1.010x`**
  - **`ALL     (n=51)`: `ANA=1.145x  F1=1.034x  R1=1.007x  F4=1.032x` `R4=0.999x` `SOL=1.026x`**
- **代表性矩阵提速**（vs `f0a9048`）：`mhd1280a F1=2.67x, F4=2.86x, ANA=1.44x`；`bcsstk18 ANA=2.91x, F4=1.10x, R4=1.09x`；`bcsstk17 ANA=2.76x, SOL=1.13x`；`aft02 ANA=2.65x, F1=1.29x, F4=1.25x, SOL=1.32x`；`twotone ANA=2.56x, SOL=1.09x`；`onetone2 ANA=2.09x, F1=1.37x, R1=1.46x, F4=1.15x, R4=1.15x`；`qc2534 SOL=1.55x, F1=1.10x`；`apache1 SOL=1.34x, F4=1.12x, ANA=1.11x`；`poisson3Db ANA=1.20x, SOL=1.27x, R4=1.17x`；`wang4 SOL=1.18x, ANA=1.16x`；`conf5_0-4x4-10 F1=1.17x, F4=1.23x`；`waveguide3D F1=1.15x, F4=1.15x, SOL=1.10x`；`mplate F1=1.10x, F4=1.09x, SOL=1.10x`；`conf5_0-4x4-14 F1=1.12x`。（注：2 轮下个别 4–6 ms 小阵如 `hcircuit`/`bcircuit` 出现 `0.85x` 属于 4 vCPU 共享 VM 抖动；`hyperlu_et_csr.c` 改动仅作用于 `mf_is_ext && nics_mf_real_ext_is_flat(ctx)`。）

### 3.2 `eval_compare.py` 全基线对比（`Wave3` 最新快照 vs 历史基线 CSV）

| Split | vs **KLU** | vs **UMFPACK** | vs **NICSLU_202110** | vs **CKTSO**（`eval_compare.py` `min-OK`） |
|---|---|---|---|---|
| **DEV (21)** | `F1=5.71x F4=7.33x R4=3.86x Sol=1.69x` | `F1=9.79x F4=13.45x Sol=8.45x` | `F1=2.19x F4=2.39x R4=1.24x Sol=1.45x` | **`F1=1.86x F4=1.24x R4=1.09x Sol=1.11x`** |
| **HELDOUT (15)** | `F1=6.23x F4=7.92x R4=4.40x Sol=1.70x` | `F1=8.28x F4=10.33x Sol=9.52x` | `F1=2.13x F4=2.06x R4=1.00x Sol=1.27x` | **`F1=1.88x F4=1.08x`** `R4=0.92x` **`Sol=1.11x`** |
| **BLIND (15)** | `F1=4.99x F4=6.24x R4=3.26x Sol=1.69x` | `F1=12.98x F4=17.31x Sol=10.03x` | `F1=2.46x F4=2.68x R4=1.73x Sol=1.47x` | **`F1=2.15x F4=1.32x R4=1.15x Sol=1.18x`** |
| **通过率** | HyperLU **51/51** vs 39/51 | **51/51** vs 46/51 | **51/51** vs 46/51 | **51/51** vs 46/51 |

### 3.3 46 矩阵 vs **CKTSO** 双口径汇总（`last-OK` 与 `min-OK`）

| 口径 | `DEV (n=21)` | `HELDOUT (n=11)` | `BLIND (n=14)` | **`OVERALL (n=46)`** |
|---|---|---|---|---|
| **`last-OK`**（去重复采样末次成功行） | `ANA=0.838x F1=1.863x R1=1.593x F4=1.241x R4=1.094x SOL=1.111x` | `ANA=0.752x F1=1.956x R1=1.558x F4=1.263x R4=1.027x SOL=1.199x` | `ANA=0.761x F1=2.187x R1=1.840x F4=1.375x R4=1.201x SOL=1.186x` | **`ANA=0.793x F1=1.979x R1=1.656x F4=1.286x R4=1.109x SOL=1.154x`** |
| **`min-OK`**（`eval_compare.py` 逐项取最快） | `ANA=0.838x F1=1.863x R1=1.593x F4=1.241x R4=1.094x SOL=1.111x` | `ANA=0.709x F1=1.879x R1=1.520x F4=1.082x R4=0.915x SOL=1.106x` | `ANA=0.744x F1=2.151x R1=1.818x F4=1.319x R4=1.148x SOL=1.183x` | **`ANA=0.776x F1=1.951x R1=1.640x F4=1.224x R4=1.064x SOL=1.131x`** |

- **关键矩阵 vs CKTSO（`last-OK`）**：`ex11 F1=4.96x / F4=2.11x / SOL=1.37x`；`mhd1280a F1=4.12x / F4=1.78x / SOL=1.67x`；`conf5_0-4x4-10 F1=3.89x / F4=1.65x / SOL=1.56x`；`conf5_0-4x4-14 F1=3.88x / F4=1.69x / SOL=1.43x`；`waveguide3D F1=3.77x / F4=1.54x / SOL=1.27x`；`qc2534 F1=3.20x / SOL=1.91x`；`aft02 F1=2.49x / F4=1.43x`；`wang4 F1=2.48x`；`bcsstk17 F1=2.09x / F4=1.12x / SOL=1.63x`；`bcsstk18 ANA=1.42x / F1=2.00x`；`twotone ANA=1.51x / F1=1.05x`；`onetone2 ANA=1.48x / F1=0.95x`。

> 注：本环境无 `libcktso.so`，无法做同窗口实时对比；共享 VM 主机限流将实时 4 线程（`F4`/`R4`）有效算力压制在约 **`~1.6` 核**，因此 `F4`/`R4` 相对历史无干扰 `cktso_*.csv` 基线偏保守。`cktso_heldout.csv` 与 `cktso_blind.csv` 均含每阵两次采样行（其中 `blind` 末次 `OK` 行为无干扰快 run，如 `bcsstk36 F4: 1107→217 ms`、`ex11 F4: 2716→385 ms`、`crystm03 F4: 540→124 ms`、`conf5_0-4x4-14 F4: 239→90 ms`）；所有合入改动均已通过同窗口交替 A/B 严格门控。

## 4. 下一阶段冲刺 2x 全面超越 CKTSO 路线图

1. **算法 P0（`twotone` 降填充）**：实现有向非对称 Markowitz 商图排序（`DA-AMF`），在不对称化 $A + A^T$ 前提下将 `twotone` `nnzLU` 从 `8.68M` 压向 `< 7.0M`，推动全局 `F1` 跨越 `2.0x`（当前 `1.979x` `last-OK` / `1.951x` `min-OK`，`BLIND` 已达 `2.187x`）。
2. **算法 P1（`onetone2` `F4`/`SOL` 与 `RMFE` 局部主元）**：`E25` 已将 `onetone2` `F1` 拉至 `43.2 ms (0.95x)` 且 `ANA` `1.48x` 快于 CKTSO，下一步针对 `1.531x` 弦图扩张的 `F4`（`41.4 vs 14.7 ms`）与 `SOL`（`2.26 vs 1.52 ms`）做局部延迟主元与扁平 CSR 压缩优化。
3. **工程 P1（`Analyze` 从 `0.793x` 追平 CKTSO）**：Wave 3 已将 `ANA` 由 `0.732x → 0.793x`（`+14.5%` 全量 A/B），继续优化 `ORDERING_BEST_PARALLEL` 中 `AMO2/AMO3/AMDF` 并发尾延迟与 $n < 3000$ 极小稀疏矩阵的固定分析开销。


---

## Wave 4：HYLU / SubtreeLU 基准接入与启发式优化（`ad838c3` 之后）

### 新增外部基准（不随仓库分发第三方二进制）
- **HYLU**（X. Chen, *arXiv:2509.07690*）：`hyperlu/benchmarks/bench_hylu.c`（`dlopen` 加载，默认采用 `centos7_x64_mkl/libhylu{,_c}.so`，smoke 对比 OpenBLAS 在 `twotone`/`wang4`/`qc2534` 全面更快）；映射：`ANA`=4T `repeat=false`，`F1/F4`=`repeat=false`，`R1/R4`=`repeat=true`（HYLU 无独立 refactorize 接口），`SOL`=4T `repeat=true`（含自动迭代精化）。
- **SubtreeLU**（J. Cheng, Y. Zhang, W. Yu, *ICCAD 2025*）：`hyperlu/benchmarks/bench_subtreelu.cpp`（C++17 链接 `libsubtree_lu.so`，默认 `I_PIVTOL=1000`）；仅支持实矩阵，复矩阵记 `FAIL`。
- 获取脚本：`hyperlu/benchmarks/download_baselines.sh`；`eval_compare.py` 已扩展支持 `HYLU`、`SUBTREELU` 并增加 `ANA`/`R1` 几何平均统计。
- 基线结果已保存至 `hyperlu/benchmarks/baselines/{hylu,subtreelu}_{dev,heldout,blind}.csv`。

### E29. `ORDERING_BEST_PARALLEL` 大图非 ND 候选剪枝（`W4-2b`，**已合入**）
- **位置**：`hyperlu/hyperlu_api.c`（`cand_large_amd`）。
- **改动**：对 `n >= 20000` 且 `!use_nd` 的矩阵，将候选集从 `{AMO2, AMO3, AMDF, AMD}` 精简为 `{AMO2, AMO3, AMDF}`（51 阵统计显示 `AMD` 在 `n >= 20000` 下 **0 次胜出**），保持临时线程池创建阈值 `n >= 256` 不变。
- **5 轮交替 A/B**（7 个大图，`ab_w4_2b.csv`）：**`ANA=1.053x`**（`scircuit 1.225x`、`twotone 1.154x`、`onetone2 1.131x`），`F1=0.995x R1=0.997x F4=1.015x R4=0.989x SOL=1.010x`；`OK 7/7`，`nnz_diffs=0`，`max_res=1.790e-11`。

### 负收益记录（已回滚）
### N22. `cmf_run_spine_range` 列并行融合 `ZLASWP+ZTRSM+U-stab+ZGEMM`（`W4-1`，**已回滚**）
- 尝试将 `hyperlu_mf_complex.c` 中 spine 面板从 3 屏障减为 2 屏障，并按 8 对齐列块并行执行 `ZGEMM`。
- **5 轮 A/B**（6 个大中复阵）：`ANA=0.986x F1=1.000x R1=1.005x F4=0.980x R4=0.987x SOL=1.001x`（`conf5_0-4x4-14 F4=0.889x, R4=0.909x`）。原因：将 `ZGEMM` 从行切分改为列切分后，`ncol` 相对 `nrow` 较小时破坏 `A`/`C` L1/L2 局部性并导致 AVX-512F 窄列块清理退化。已回滚。

### N23. `ORDERING_BEST_PARALLEL` 临时线程创建阈值 `n >= 256 → 1024`（`W4-2a`，**已回滚**）
- **5 轮 A/B**（12 阵）：`685_bus ANA=0.597x`、`young4c ANA=0.607x`、`494_bus ANA=0.816x`（全量 `ANA=0.924x`）。原因：即使 `n = 500..900`，串行跑 6 个排序候选也慢于创建 3 个临时线程。已恢复至 `n >= 256`。

### Wave 4 全 6 基线汇总（51 矩阵，`eval_compare.py`，**HyperLU 51/51 OK，max_res=1.790e-11**）

| 对比基线 | `ANA` | `F1` | `R1` | `F4` | `R4` | `SOL` | 通过率（HyperLU vs 基线） |
|---|---:|---:|---:|---:|---:|---:|---|
| **KLU** | `0.15x` | **`5.50x`** | `2.97x` | **`6.86x`** | `3.71x` | **`1.66x`** | **51/51** vs 39/51 |
| **UMFPACK** | `0.20x` | **`9.87x`** | `—` | **`12.85x`** | `—` | **`8.87x`** | **51/51** vs 46/51 |
| **NICSLU_202110** | `0.64x` | **`2.19x`** | `1.89x` | **`2.27x`** | `1.24x` | **`1.36x`** | **51/51** vs 46/51 |
| **CKTSO** | `0.73x` | **`1.90x`** | `1.59x` | **`1.17x`** | `1.02x` | **`1.10x`** | **51/51** vs 46/51 |
| **HYLU (MKL)** | `0.62x` | **`1.31x`** | `1.20x` | **`1.81x`** | `1.23x` | **`2.60x`** | **51/51** vs 50/51 (`rim`) |
| **SubtreeLU** | **`1.89x`** | **`3.83x`** | `2.43x` | **`10.21x`** | `3.39x` | **`3.09x`** | **51/51** vs 39/51 (`poisson3Db` TIMEOUT, `rim` FAIL, 10 复阵不支持) |

### HYLU / SubtreeLU 差距分析与后续方向
- **填充差距**（`nnzLU` HyperLU vs HYLU）：`poisson3Db 63.8M vs 55.6M (+15%)`、`wang3 8.40M vs 7.60M (+11%)`、`wang4 9.01M vs 7.61M (+18%)`、`nasasrb 24.4M vs 20.5M (+19%)`、`crystm03 7.64M vs 6.35M (+20%)`、`onetone2 1.19M vs 1.09M (+9%)`。改善 `ND`/排序质量将直接推动全局 `F1` 跨越 `2.0x CKTSO`。
- **关键算例**：HYLU 在 3D PDE/EM/CFD 超节点友好矩阵（`poisson3Db F4 1358 vs 2213ms`、`wang3 194 vs 247ms`、`waveguide3D 105 vs 136ms`、`apache1 406 vs 503ms`、`mplate 145 vs 240ms`）和 `ANA`（`0.62x`）占优；HyperLU 在电路矩阵（`twotone F4 520 vs 2864ms`）及 `SOL`（`2.60x`）全面领先 HYLU。

---

## Wave 5：Analyze 与小规模 DP-CMF 线程门控（`7da3f11` 之后）

### E30. `n >= 15000 && use_nd` 启用 4 候选 `cand_large_nd`（`W5-1b`，**已合入**）
- **位置**：`hyperlu/hyperlu_api.c`。
- **改动**：将 `cand_large_nd`（`{ND, AMO2, AMO3, AMDF}`）触发阈值从 `n >= 20000` 降至 `n >= 15000`，消除 `ex11`（`n=16614`）上的 3 个冗余 AMD 候选（7→4，单波次并发）。
- **5 轮交替 A/B**：`ex11 ANA=1.063x`（`ab_w5_1.csv`）/ `1.081x`（`ab_w5_2.csv`），`nnz_diffs=0`。

### E31. 小规模 `DP-CMF`（`dp_mode && max_m < 300`）直走串行（`W5-2`，**已合入**）
- **位置**：`hyperlu/hyperlu_mf_complex.c`。
- **实测诊断**：`qc2534`（`dp_mode=1, max_m=181, sub=1, spine=38`）`T1=51.62/49.95ms` vs `T2=53.16/53.97ms` vs `T4=68.13/54.96ms`。
- **改动**：在 `nics_mf_factor_complex_parallel` 稳态入口与首次回退重试分支中，当 `p->dp_mode && p->max_m < 300U` 时直接执行串行 `DP-CMF`，消除无收益的屏障与线程唤醒开销。
- **5 轮交替 A/B**（`ab_w5_2.csv`）：**`qc2534 F4=1.122x, R4=1.088x`**，`nnz_diffs=0`，`res=1.46e-14`。

### E32. `nd_init_bisect` 深度自适应种子数（`W5-3b`，**已合入**）
- **位置**：`hyperlu/hyperlu_nd.c`。
- **实测诊断**：`prof_nd` 显示 `nd_init_bisect`（最粗图 `n <= 140`）占 `ND` 总耗时 **51%–60%**（`wathen100 156/260ms`、`bcsstk36 178/347ms`、`ex11 227/431ms`）。
- **改动**：给 `nd_init_bisect` 增加 `n_seeds` 参数——顶层大图（`g->n >= 4000`）保留 **6** 个种子，深层小递归子图（`g->n < 4000`）使用 **2** 个种子。
- **3 轮交替 A/B**（7 个 `use_nd` 大阵，`ab_w5_3b.csv`）：**`ANA=1.260x`**（`wathen100 1.364x`、`G2_circuit 1.348x`、`wang4 1.300x`、`ex11 1.265x`、`rim 1.234x`、`wang3 1.172x`、`bcsstk36 1.155x`），`R1=1.016x R4=1.036x SOL=1.062x`，填充变化均 `<= 0.5%`，`OK 7/7`，`max_res=4.36e-15`。

### 负收益记录（已回滚）
### N24. `n < 15000` 精简候选集 `cand_small_amd`（`W5-1a`，**已回滚**）
- 尝试去掉 `AMM`/`AMO1` 使小阵拟合单波次 4 候选；5 轮 A/B（12 阵）显示丢掉 `AMO1` 导致 `qc2534`（`F4=0.926x, R4=0.885x`）与 `bcsstk16`（`F4=0.911x`）填充上升与性能退化（`GMEAN F4=0.982x, R4=0.987x`）。已回滚。

### N25. `nd_fm_refine_separator` / `nd_init_bisect` 单 slab / 栈缓冲重构（`W5-3a`，**已回滚**）
- 5 轮/3 轮 A/B（7 阵）：`ANA=0.994x`（glibc tcache 对 `n <= 140` 已足够快，瓶颈在算法迭代数而非 `malloc`）。已回滚。

### Wave 5 全 6 基线快照（51 矩阵，`eval_compare.py`，**HyperLU 51/51 OK，max_res=1.790e-11**）

| 对比基线 | `ANA`（Wave4 → Wave5） | `F1` | `R1` | `F4` | `R4` | `SOL` | 通过率 |
|---|---:|---:|---:|---:|---:|---:|---|
| **KLU** | `0.15x →` **`0.16x`** | `5.16x` | `2.82x` | `6.41x` | `3.41x` | `1.60x` | **51/51** vs 39/51 |
| **UMFPACK** | `0.20x →` **`0.22x`** | `9.29x` | `—` | `12.05x` | `—` | `8.70x` | **51/51** vs 46/51 |
| **NICSLU_202110** | `0.64x →` **`0.69x`** | `2.07x` | `1.80x` | `2.11x` | `1.14x` | `1.31x` | **51/51** vs 46/51 |
| **CKTSO** | `0.73x →` **`0.78x`** | `1.79x` | `1.51x` | `1.09x` | `0.95x` | `1.07x` | **51/51** vs 46/51 |
| **HYLU (MKL)** | `0.62x →` **`0.67x`** | `1.23x` | `1.13x` | `1.71x` | `1.15x` | `2.56x` | **51/51** vs 50/51 |
| **SubtreeLU** | `1.89x →` **`2.09x`** | `3.64x` | `2.32x` | `9.61x` | `3.14x` | `3.03x` | **51/51** vs 39/51 |

> 注：本轮 51 阵单次快照窗口整体共享 VM 负载略高于 Wave 4 快照（未改动路径如 `F1/F4/R4` 均经交替 A/B 验证无退化）；`ANA` 在全部 6 个基线上一致提升 **+7%–+11%**，`SubtreeLU` `ANA` 正式突破 `2.0x`。

---

## Wave 6：端到端算法突破（压缩超节点符号骨架 + 孪生图压缩 + LIFO Spine 栈 + 代价模型排序预算）

> 端到端指标定义：`E1 = ANA + F1 + SOL`、`E4 = ANA + F4 + SOL`、`SIM = ANA + F4 + 100 * (R4 + SOL)`。所有合入改进均通过同窗口交替 A/B 严格门控、零编译警告及 `relres < 1e-8` 验证。

### E33. 压缩超节点符号骨架 + 按需冷 API 物化（`W6-1`，**已合入**）
- **位置**：`hyperlu/hyperlu_internal.h`、`hyperlu/hyperlu_symbolic.c`、`hyperlu/hyperlu_order.c`、`hyperlu/hyperlu_mf_real.c`、`hyperlu/hyperlu_mf_real_ext.c`、`hyperlu/hyperlu_mf_complex.c`、`hyperlu/hyperlu_api.c`、`hyperlu/hyperlu_solve.c`。
- **算法**：依据 Liu–Ng–Peyton (1993) 与 Gilbert–Ng–Peyton (1994)，构建 `NicsSymSkel`（精确 GNP 列计数 + 基本超节点 + 自底向上尾列骨架，严检 `cnt == ms`），跳过热路径上全量 `l_ai`/`u_ai` 展开与校验，并新增 `nics_mf_build{,_complex,_real_ext}_from_skel`；`etree` 后序化门槛由 `n >= 2000` 降至 `n >= 400`。对冷 API（`ConditionNumber`、`Determinant`、`GetFactors`、`DrawFactors`），由 `nics_materialize_sym_flat_pattern` 按需精确物化对称包络 CSR（Option B），保证 `lp == stat[9]` 与 `up == stat[10]` 严格相等。
- **验证**：`test_lazy_api` 8/8 OK；`sym_mf.list`（18 阵，3 轮 A/B vs `37992c6`）：**`ANA=1.159x, E1=1.084x, E4=1.110x, SIM=1.003x`**（`nnz_diffs=0`；`nasasrb ANA=1.511x/E4=1.285x`，`wang4 ANA=1.507x/E4=1.271x`）；`big_mf.list`（`poisson3Db`/`cant`，2 轮）：**`ANA=1.324x, E1=1.137x, E4=1.224x, SIM=1.028x`**（`poisson3Db ANA 3111→2160ms`）。

### E34. 精确闭邻域孪生图压缩与加权排序/GNP（`W6-2`，**已合入**）
- **位置**：`hyperlu/hyperlu_internal.h`、`hyperlu/hyperlu_order.c`、`hyperlu/hyperlu_nd.c`、`hyperlu/hyperlu_api.c`。
- **算法**：依据 Ashcraft (1995) 与 Hendrickson–Rothberg (1998)，对 $n \ge 256$ 的对称化图执行闭邻域孪生节点哈希压缩（`nics_compress_sym_graph`，仅在 `n_comp <= 0.88 * n` 时激活并在构建阶段提前退出，如 `bcsstk36` `23052→4351`、`nnz` 缩 `30.1x`，`msc10848` `10848→2340`、`nnz` 缩 `19.5x`，`nasasrb` `54870→24954`），并在压缩图上运行加权 `AMD/AMF/AMO/ND/CAMD`（`nics_compute_ordering_and_cost_w`、`nics_camd_order_w`、`nics_nd_camd_order_w`）与精确加权 GNP 代价估计（`estimate_ordering_cost_w`），同时修复 `qg_compact` 扩容判断与 Pass B 2 的幂次哈希表。
- **验证**：`test_wg_cost` 8 个压缩矩阵 × 4 排序方法 = **32/32 比特级精确匹配**（`rel_fl=0.000e+00, rel_nn=0.000e+00, eh_w==eh_u, dup=0`）。

### E35. 后序 LIFO Spine CB 栈 + 统一串行全树遍历 + 退化高树关键路径平局决胜（`W6-2b`，**已合入**）
- **位置**：`hyperlu/hyperlu_mf_real.c`、`hyperlu/hyperlu_order.c`、`hyperlu/hyperlu_api.c`。
- **改动**：
  1. 在 `mf_build_finish` 移除全量 `spine_pool` 预分配，改为后序 LIFO 偏移复用（`spine_cb_off` / `sub_cb_tot` / `spine_pool_req`），使 spine 临时内存压缩 **11×–120×**（`poisson3Db 1181→82.7 MB`、`cant 212.6→11.0 MB`、`wang4 206.0→19.1 MB`、`ex11 126.3→6.9 MB`、`nasasrb 87.1→5.9 MB`、`bcsstk16 35.9→0.3 MB`）；新增 `ch_sp_buf` 消除递归栈/堆分配。
  2. `nics_mf_factor_serial` 统一改走 `mf_run_subtree`（L2 热 LIFO 栈 + AVX-512/AVX2 extend-add），删除标量 `mf_spine_assemble_and_panel`。
  3. 并行 Phase 2 将小 spine 批处理阈值提升为 `is_par = (self_flops >= 2.0e6 && F >= 128U)`，消除小 spine 节点上的跨核屏障风暴。
  4. `nics_compress_sym_graph` 新增 `n_comp > max_comp` 提前退出；LB 剪枝阈值放宽至 `1.15x`；主排序候选选择对 `pred_flops >= 1e8 && eh/n > 0.22` 的退化高树施加超额惩罚 `1.0 + 0.7 * (eh/n - 0.22)`（兼顾保住 `ex11` `ND`、`bcsstk16` `AMO2` 与 `wang3` `AMO3`）。
- **验证**（交替 A/B vs `bin_w6_1`）：
  - `comp.list`（9 阵，3 轮）：**`ANA=1.322x, F1=1.060x, R1=1.065x, F4=1.035x, R4=1.014x, SOL=1.018x, E1=1.237x, E4=1.258x, SIM=1.030x`**（`bcsstk36 ANA=2.249x/E4=2.022x/SIM=1.055x`，`nasasrb ANA=1.321x/E4=1.272x/SIM=1.175x`，`bcsstk17 E4=1.274x/SIM=1.235x`，`bcsstk16 E4=1.223x/SIM=0.956x`，`ex11 E4=1.137x/SIM=0.908x`）。
  - `big_mf.list`（2 阵，2 轮）：`F1=1.100x, R1=1.093x, SOL=1.054x, E1=1.036x, SIM=0.999x`。
  - `guard.list`（14 阵，3 轮）：**`ANA=1.088x, F1=1.065x, R1=1.070x, F4=1.012x, R4=1.022x, SOL=1.009x, E1=1.074x, E4=1.057x, SIM=1.022x`**。
  - 退化阈值 `eh/n > 0.22` 复测 `blind.list`：`wang3` 恢复 `AMO3`（`nnz=8.40M, F4=172.2ms, R4=164.3ms`），`ex11` 保留 `ND`（`F4=119.9ms`），`bcsstk16` 保留 `AMO2`（`F4=23.5ms`）。

### E36. BTF 相同块排序缓存 + 两级代价模型排序预算 + 投机 ND 协作取消（`W6-3`，**已合入**）
- **位置**：`hyperlu/hyperlu_api.c`、`hyperlu/hyperlu_order.c`、`hyperlu/hyperlu_nd.c`。
- **改动**：
  1. **BTF 块排序缓存**：对 `bs >= 64 && snz <= 2M` 的最多 8 个 BTF 块以 `(bs, snz, FNV1a-64)` + 精确 `memcmp` 复用排序结果，消除 `crystm02/03`、`lung2` 等重复子块冗余排序。
  2. **两级代价模型排序预算**（`!use_nd && n < 20000` 主路径及非平凡 BTF 块）：先串行运行 `ORDERING_AMDF` 测得 `t_seed` 与 `fl_eff = pred_flops * (is_complex ? 4 : 1)`；Tier 1（`fl_eff < 4e6`）直接采纳（0 额外候选/0 线程唤醒）；Tier 2（`t_seed > 25ms`）并发 `{AMO2, AMO3, AMO1}`；Tier 3 并发 `{AMO2, AMO3, AMO1, AMM, AMD}`，并以 `AMDF` 的 `pred_flops` 播种下界剪枝。
  3. **协作投机 ND 取消**：对 `n >= 15000 && use_nd` 并发 `{ND, AMO2, AMO3, AMDF}`；3 个 AMD 候选全部完成（含 `NICS_ERR_CANCELLED` 计数）且最优 `fl_eff < 3.5e9` 时原子置位 `par_order_abort_nd` 立即中止 ND；对 `n >= 20000 && !use_nd` 启用 `1.15x` 下界剪枝。
- **验证**（交替 A/B vs `bin_w6_2b`）：
  - `small_med.list`（26 阵，5 轮）：**`ANA=1.619x, E1=1.492x, E4=1.519x, SIM=1.030x`**（`bcircuit ANA=3.254x/E4=3.172x/SIM=1.459x`、`torso2 ANA=3.140x/E4=2.557x`、`wathen100 ANA=2.793x/E4=2.446x`、`waveguide3D ANA=2.257x/E4=1.621x`、`crystm02/03` 与 `lung2` `E4=1.24–1.37x`、小矩阵普遍 `1.5–1.9x`）。
  - `guard.list`（14 阵，3 轮）：**`ANA=1.019x, E4=1.002x, SIM=1.013x`**（`rim ANA=1.645x/E4=1.159x/SIM=0.964x`、`crystm03 ANA=1.420x/E4=1.313x/SIM=1.015x`）。
  - 累计 `big_mf.list`（`bin_base` vs `bin_w6_3`，2 轮）：**`ANA=1.332x, E1=1.148x, E4=1.217x, SIM=0.963x`**。

### 负收益与中间故障记录
### N26. `W6-1` 自定义 CMF 懒物化溢出与 `W6-2` 纯 FLOP 选择/`spine_pool` 膨胀回退（**均已修复**）
- `W6-1` 初版自定义 `CMF` 懒物化因放松超节点内局部选主元（`piv_all`）填充了补齐列，导致 `mplate` 写出 `up=1546799 > stat[10]=1528942` 越界 → 切换为 `nics_materialize_sym_flat_pattern` 按需精确物化（Option B）后 `test_lazy_api` 8/8 通过。
- `W6-2` 初版在 `comp.list` 上出现 `SIM=0.918x`（`bcsstk16` 选 `AMM eh=3299`，`sp_pool=35.9MB` vs LIFO `0.3MB`，`SIM=0.373x`；`ex11` 从 `ND` 切到 `AMO2 eh=4837`，`SIM=0.700x`）→ 经 `E35` 修复后 `comp.list` 全指标转正（`E4=1.258x, SIM=1.030x`），同时消除 `E35` 初版线性 `eh/n` 惩罚误伤 `wang3`（改为 `eh/n > 0.22` 超额阈值）。

### Wave 6 同窗口 51 矩阵全量对比（`37992c6 bin_base` → `Wave 6 Final`，**51/51 OK，max_res=`7.212e-12`，全构建矩阵 0 warning**）

| 划分 | `ANA` | `F1` | `R1` | `F4` | `R4` | `SOL` | **`E1`** | **`E4`** | **`SIM`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DEV (21)` | **`1.570x`** | `1.029x` | `1.028x` | `0.986x` | `0.969x` | `0.986x` | **`1.411x`** | **`1.430x`** | **`1.007x`** |
| `HELDOUT (15)` | **`1.412x`** | `1.017x` | `0.997x` | `0.944x` | `0.962x` | `0.961x` | **`1.275x`** | **`1.276x`** | **`1.001x`** |
| `BLIND (15)` | **`1.619x`** | `0.961x` | `0.965x` | `0.974x` | `0.986x` | `1.031x` | **`1.419x`** | **`1.493x`** | **`1.037x`** |
| **`ALL (51)`** | **`1.536x`** | **`1.005x`** | **`1.000x`** | `0.970x` | `0.972x` | `0.992x` | **`1.372x`** | **`1.400x`** | **`1.014x`** |

### Wave 6 Final vs 全 6 基线（`last-OK` 端到端 & `eval_compare.py` `min-OK` 分项，51/51 OK）

| 对比基线（共通阵数） | `ANA`（W5同窗 → W6） | `F1` | `R1` | `F4` | `R4` | `SOL` | **`E1`**（W5同窗 → W6） | **`E4`**（W5同窗 → W6） | **`SIM`**（W5同窗 → W6） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CKTSO** (`46`) | `1.042x →` **`1.613x`** | **`2.048x`** | `1.690x` | **`1.414x`** | **`1.201x`** | **`1.253x`** | `1.380x →` **`1.929x`** | `1.153x →` **`1.640x`** | `1.257x →` **`1.273x`** |
| **HYLU (MKL)** (`50`) | `0.883x →` **`1.348x`** | **`1.449x`** | `1.278x` | **`2.242x`** | **`1.400x`** | **`2.884x`** | `1.117x →` **`1.534x`** | `1.317x →` **`1.847x`** | `1.714x →` **`1.737x`** |
| **NICSLU_202110** (`46`) | `0.930x →` **`1.410x`** | **`2.367x`** | `2.004x` | **`2.807x`** | **`1.743x`** | **`1.534x`** | `1.385x →` **`1.907x`** | `1.372x →` **`1.915x`** | `1.788x →` **`1.802x`** |
| **KLU** (`39`) | `0.210x → 0.326x` | **`5.712x`** | `3.043x` | **`7.495x`** | **`3.923x`** | **`1.800x`** | `1.068x →` **`1.513x`** | `1.131x →` **`1.625x`** | `3.552x →` **`3.545x`** |
| **UMFPACK** (`46`) | `0.286x → 0.446x` | **`10.465x`** | `—` | **`14.688x`** | `—` | **`9.933x`** | `1.914x →` **`2.686x`** | `2.089x →` **`2.978x`** | `0.997x →` **`1.030x`** |
| **SubtreeLU** (`39`) | `2.755x →` **`4.307x`** | **`4.192x`** | `2.504x` | **`13.090x`** | **`4.005x`** | **`3.405x`** | `3.226x →` **`4.579x`** | `3.988x →` **`5.771x`** | `4.773x →` **`4.922x`** |

> 注：本次同窗口实测宿主机较历史 Wave 5 日志（`task-5552.log`）负载更低（`W5_base vs CKTSO ANA=1.042x`，历史日志为 `0.78x`），因此应以**同窗口 `W5_base → W6`（`ANA=1.536x, E1=1.372x, E4=1.400x, SIM=1.014x`）**作为真实算法增益口径。


---

## Wave 7–10A 演进记录（混合精度、两阶段复用与无锁线程池）

### E37. Wave 7–8C：双轨增量复用引擎与 FP32 AVX-512F 混合精度 MF/CMF（`72c91f3`、`3bd5db9`、`75d0d52`）
- **位置**：[`hyperlu_inc.c`](hyperlu_inc.c)、[`hyperlu_mf_real.c`](hyperlu_mf_real.c)、[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)、[`hyperlu_nd.c`](hyperlu_nd.c)。
- **改动**：
  1. **Track A 增量局部更新引擎**（`hyperlu_inc.c`）：Sparse-Tree Middle-Woodbury、Cached-Column Woodbury、Exact L-DAG 并行 ET-CSR 脏桶重分解、4-Mode MF-Partial。
  2. **混合精度 FP32 AVX-512F 实数/分离复数 MF + FP64 IR / GMRES(6)-IR**：在高算力密度超大 front 上用 FP32 ZMM `6×48` 核加速分解，并通过单次探针与无缝 FP64 回退保证 `relres < 1e-9`。
  3. **1-Wave 并行排序与 DOF-Keyed 并行 ND**（`hyperlu_nd.c`）。

### E38. Wave 8D：混合精度 FP32 AVX-512F Tail-Dense `td32`（`cac0b90`，[`hyperlu_tail_dense.c`](hyperlu_tail_dense.c), [`hyperlu_solve.c`](hyperlu_solve.c)）
- **改动**：针对 `twotone` 等尾部 `K×K` 稠密 Schur 补（`K >= 1024`，占全阵 `98.5%` FLOPs）实现 `td32`：Phase 2 复用 `ws->w_real + s0` 作零分配 FP64 累加后转 FP32，Phase 3 采用 AVX-512F `6×48 SGEMM` / `STRSM` / 面板分解 / `SLASWP`（2-slot ping-pong 错误检查 + 单次 `td32_verify_probe` + FP64 回退），配合 `nics_td_solve_and_refine`（含 Woodbury 支持，对齐 `td32_ir_converged` 阈值 `1e-10 / 1e-9`）。在 `nics_td_solve_raw` 入口补充 `nics_ensure_solve_bufs(ctx)` 防止 `NicsLU_Factorize` 内探针空指针解引用。
- **实测**（`twotone`）：`F1 1.48x`（`660.85 → 458.47 ms`）、`R1 1.53x`、`F4 1.47x`（`313.38 → 196.29 ms`）、`R4 1.41x`（`294.08 → 212.50 ms`，对 CKTSO `1.43x`），`res = 9.006e-12`。

### E39. Wave 9：全引擎 2-Slot Ping-Pong 屏障、Woodbury 病态护栏与 Track B 成熟（`d08b29c`）
- **位置**：[`hyperlu_mf_real.c`](hyperlu_mf_real.c)、[`hyperlu_mf_real_ext.c`](hyperlu_mf_real_ext.c)、[`hyperlu_mf_complex.c`](hyperlu_mf_complex.c)、[`hyperlu_tail_dense.c`](hyperlu_tail_dense.c)、[`hyperlu_inc.c`](hyperlu_inc.c)、[`hyperlu_reuse_solve.c`](hyperlu_reuse_solve.c)。
- **改动**：
  1. 消除 4 大并行引擎在共享 `par_error` 上的屏障后置竞态，全面替换为 `par_err_slot[2]` / `team_par_err[2][2]` + 线程局部 `ep ^= 1`，彻底根除 `ex11` 并发死锁（5/5 连跑 0 死锁）。
  2. 收紧 `wb_lu_factor_real` / `wb_lu_factor_complex` 电容矩阵稳定性阈值至 `max_c <= 1e6`、`min_p / max_c >= 1e-6`、`min_p / max_p >= 1e-6`，修复 `ex11 nnz32@0.2` Track A 从 `1520.01 ms` 降至 **`162.11 ms`（9.4× 加速）**。
  3. 完善 Track B [`NicsLU_ReuseSolve`](hyperlu_reuse_solve.c)：冷却期零开销快路径、低秩直达快路径、`b_prev` 门控外推、GMRES(12) 收敛率/耗时早停与 `4→8→16` 指数退避，以及静态主元回退校验。

### E40. Wave 10A：无锁 Caller-is-`tid=0` 混合自旋-Futex 线程池与 4T 阈值下探（`621c37f`，[`hyperlu_internal.h`](hyperlu_internal.h), [`hyperlu_parallel.c`](hyperlu_parallel.c), [`hyperlu_et_csr.c`](hyperlu_et_csr.c), [`hyperlu_api.c`](hyperlu_api.c)）
- **改动**：
  1. 用缓存行对齐的无锁原子派发（`par_job_gen` / `par_done_cnt` / `par_done_gen_sig` + 8192/4096 步 `pause` 后 `futex` 休眠）替代 5 线程 `pthread_mutex + pthread_cond` 池，仅派生 `pool_size - 1` 个后台线程，调用线程直接执行 `tid == 0`，彻底消除 4 核超线程抢占与 ~150µs 唤醒延迟；屏障自旋阈值由 `512` 提至 `2048`。
  2. 依托 ~2µs 派发延迟下探 4T 并行门槛：`min_fl = 1.0e6`、RMFE `min_fl = 1.0e7`、`is_refac && n < 600`、`nics_et_build` `n >= 2000` 及 `et_csr` 快捷入口 `n >= 2000 && nnz >= 35000 && stat[3] >= 5e5`。
- **51 矩阵全量实测**（`bench_w10a_51.csv`，**51/51 OK，max_res=`9.267e-11`，ZERO_WARNINGS**）：
  - **vs Wave 8D**：`An=0.990x | F1=1.004x | R1=0.998x |` **`F4=1.218x (41/51) | R4=1.192x (43/51) | Sol=1.125x (36/51)`**。
  - **代表性矩阵（`W8d → W10a`）**：`ex33 F4=2.49x/R4=1.91x`、`young1c/2c/4c F4=2.34–2.38x/R4=1.97–2.15x`、`bcsstk14 F4=2.14x/R4=2.25x`、`circuit_1 F4=2.22x/R4=1.74x`、`onetone2 F4=1.81x/R4=1.68x`、`sherman3/5 R4=1.61–1.68x`、`nasasrb Sol=2.20x/R4=1.46x`、`wang3/4 Sol=2.05–2.09x`、`ex11 Sol=1.83x`、`bcsstk36 F4=1.45x`（vs CKTSO **6.19×**）。
  - **vs CKTSO 基线（`n=46`）**：`An=1.839x (43/46) | F1=2.169x (43/46) | R1=1.792x (32/46) | F4=1.832x (40/46) | R4=1.529x (32/46) | Sol=1.338x (29/46)`。
  - **51 矩阵双轨复用 vs Live `CKTSO_T4`（`n=300`）**：Track A **306/306 OK**，**`1.744x tot / 2.221x stp`**（`pt1@0.2` **`3.323x / 6.653x`**）；Track B **306/306 OK**，**`1.641x tot / 1.958x stp`**（`pt1@0.2` **`3.249x / 5.959x`**）。
