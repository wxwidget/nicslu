# HyperLU 评测指标形式化定义（Metrics Specification）

本文件对 [`hyperlu/benchmarks/`](.) 中所有基准测试程序（`bench_hyperlu.c`、`bench_suitesparse.c`、`bench_nicslu.c`、`bench_cktso.c`）与汇总脚本（`eval_compare.py`）输出的指标、采样规则、精度判定与加速比公式作形式化定义。

---

## 1. 计时与采样协议

- **时钟源**：统一使用 POSIX `CLOCK_MONOTONIC` 单调墙钟（[`mm_loader.h`](mm_loader.h) 中的 `ss_now_sec()`），时间单位均为 **毫秒（`ms`）**。
- **统计量**：对每个阶段重复执行多次，取**最小耗时**（抑制操作系统调度抖动与缓存冷启动噪声）。
- **重复次数**（[`bench_hyperlu.c`](bench_hyperlu.c)）：
  - 分解/重分解重复次数 `reps`：若 `nnz > 1,000,000` 或 `flops > 1e10`，取 `2`；若 `flops > 1e8`，取 `3`；否则取 `5`。
  - 回代单轮批量次数 `sreps`：若 `nnz > 500,000`，取 `5`；否则取 `20`。外层重复 `rpt`：`flops > 1e10` 取 `1`，否则取 `3`，单次 `Sol` 取 `min_r (Δt_r / sreps)`。

---

## 2. 核心耗时与结构指标

| 指标 | CSV 列索引 | 符号 | 形式化定义 | 单位 |
| :--- | :---: | :---: | :--- | :---: |
| **`Ana`** | `9` | $T_{\text{ana}}$ | 预处理与符号分析耗时（`Analyze`：含 MC64 匹配/缩放、BTF、排序优选及符号 LU），**不含**矩阵文件 I/O | `ms` |
| **`F1`** | `10` | $T_{F1}$ | **1 线程**完整数值分解耗时（`Factorize(ax, 1)`，计算 $PAQ = LU$） | `ms` |
| **`R1`** | `11` | $T_{R1}$ | **1 线程**数值重分解耗时（`ReFactorize(ax, 1)`，复用已有符号/主元结构更新数值） | `ms` |
| **`F4`** | `12` | $T_{F4}$ | **4 线程**完整数值分解耗时（`Factorize(ax, 4)`） | `ms` |
| **`R4`** | `13` | $T_{R4}$ | **4 线程**数值重分解耗时（`ReFactorize(ax, 4)`） | `ms` |
| **`Sol`** | `14` | $T_{\text{sol}}$ | 单右端项前后代三角回代耗时（`Solve(b, x)`，求解 $Ly = Pb, UQ^T x = y$） | `ms` |
| **`nnz_lu`** | `15` | $\text{nnz}(L+U-I)$ | 分解因子 $L$ 与 $U$ 的非零元总数（不含重复对角元） | 个 |
| **`sn`** | `16` | $N_{\text{sn}}$ | 识别出的超节点（supernode）数量 | 个 |
| **`flops`** | `18` | $F_{\text{lu}}$ | 结构估算的数值分解浮点运算次数（`stat[3]`） | FLOP |

> 注：在 `eval_compare.py` 中，对于单线程开源基线（**KLU**、**UMFPACK**），计算 `F4` / `R4` 加速比时，分别用基线的 `F1` / `R1` 与 HyperLU 的 `F4` / `R4` 对比；对于并行基线（**NICSLU 202110**、**CKTSO**），严格执行同线程数对比（`F4` vs `F4`、`R4` vs `R4`）。

---

## 3. 数值精度与通过判定

### 3.1 确定性右端项构造
给定矩阵 $A \in \mathbb{R}^{n \times n}$ 或 $\mathbb{C}^{n \times n}$，构造确定性真解 $x_{\text{true}}$（[`mm_loader.h`](mm_loader.h)）：
- 实数：$(x_{\text{true}})_j = 1 + 0.1(j \bmod 11) - 0.05(j \bmod 7)$
- 复数：$(x_{\text{true}})_j = \big(1 + 0.1(j \bmod 11)\big) + i\big(-0.5 + 0.1(j \bmod 7)\big)$

右端项为 $b = A x_{\text{true}}$。

### 3.2 相对残差 `relres`（`Res(H)`）
$$\text{relres} = \begin{cases} \dfrac{\|A x - b\|_2}{\|b\|_2}, & \|b\|_2 > 0 \\[8pt] \|A x - b\|_2, & \|b\|_2 = 0 \end{cases}$$

### 3.3 单矩阵通过判定（`Pass`）
$$\text{Pass}(s, m) \iff \big(\text{status}(s, m) = \text{"OK"}\big) \land \big(\text{relres}(s, m) < 10^{-8}\big)$$

---

## 4. 聚合加速比公式

对于某一评测集 $M$（`dev` / `heldout` / `blind`）、对比基线 $B$ 及指标 $k \in \{F1, F4, R4, \text{Sol}\}$，令双方均成功且耗时为正的矩阵交集为：
$$S_{B,k} = \{ m \in M \mid T_B^{(k')}(m) > 0 \land T_{\text{HyperLU}}^{(k)}(m) > 0 \}$$

几何平均加速比定义为（[`eval_compare.py`](eval_compare.py)）：
$$\text{Speedup}(B, k) = \left( \prod_{m \in S_{B,k}} \frac{T_B^{(k')}(m)}{T_{\text{HyperLU}}^{(k)}(m)} \right)^{1 / |S_{B,k}|}$$

- $\text{Speedup}(B, k) > 1.0\times$ 表示 **HyperLU 更快**；
- $\text{Speedup}(B, k) < 1.0\times$ 表示 **基线 $B$ 更快**。
- 当 $S_{B,k} = \varnothing$ 时（如 `UMFPACK` 基线未记录重分解 `R4`），输出 `nanx`。

---

## 5. 标准 CSV Schema（20 列）

所有基准测试器输出以 `CSV,` 开头的 20 列逗号分隔记录：

```text
CSV,solver,name,cat,diff,is_c,n,nnz,ord,ana_ms,f1_ms,r1_ms,f4_ms,r4_ms,sol_ms,nnz_lu,sn,relres,flops,status
```

| 列 | 字段 | 类型 | 含义 |
| :---: | :--- | :---: | :--- |
| 0 | `CSV` | const | 记录前缀标识 |
| 1 | `solver` | string | 求解器标签（`HyperLU` / `KLU` / `UMFPACK` / `NICSLU_202110` / `CKTSO`） |
| 2 | `name` | string | SuiteSparse 矩阵名 |
| 3 | `cat` | string | 领域类别（`Circuit` / `Power_Grid` / `PDE_FEM` / `CFD_Unsym` / `Complex_EM`） |
| 4 | `diff` | string | 难度分级（`Easy` / `Medium` / `Hard`） |
| 5 | `is_c` | int | `0`=实数，`1`=复数 |
| 6 | `n` | int | 矩阵阶数 |
| 7 | `nnz` | int | 原始矩阵非零元数 |
| 8 | `ord` | string | 最终选用的排序算法 |
| 9–14 | `ana_ms`..`sol_ms` | float | 见第 2 节（失败或超时记为 `-1`） |
| 15 | `nnz_lu` | float | $\text{nnz}(L+U-I)$ |
| 16 | `sn` | int | 超节点数量 |
| 17 | `relres` | float | 相对残差（失败记为 `1e9`） |
| 18 | `flops` | float | 估算分解 FLOPs |
| 19 | `status` | string | `OK` / `FAIL` / `TIMEOUT` / `LOADERR` / 错误码 |

---

## 6. 端到端与多次复用评估口径（Repeated Reuse & Perturbation）

在 SPICE 瞬态分析、DC 扫描与 Newton-Raphson 迭代中，稀疏矩阵的**结构图（`ap`, `ai`）保持不变**，而数值系数 `ax` 发生**全局或局部变化**。为此，[`hyperlu/benchmarks/`](.) 新增两条互补评估口径：

### 6.1 基于历史 20 列 CSV 的多步复用投影（[`eval_compare.py`](eval_compare.py)）
- **`E1`**（单线程冷启动端到端）：$E_1 = T_{\text{ana}} + T_{F1} + T_{\text{sol}}$
- **`E4`**（4 线程冷启动端到端）：$E_4 = T_{\text{ana}} + T_{F4} + T_{\text{sol}}$（与单线程开源基线对比时取其 $F_1$）
- **`SIM(K)`**（$K \in \{10, 100, 1000\}$ 步固定结构复用总耗时）：
  $$\text{SIM}(K) = T_{\text{ana}} + T_{F4} + K \cdot \big(T_{\text{RF}} + T_{\text{sol}}\big)$$
  - 对于并行基线（NICSLU 202110 / CKTSO / HYLU / SubtreeLU），$T_{\text{RF}} = T_{R4}$；
  - 对于 KLU，$T_{\text{RF}} = T_{R1}$；
  - 对于无重分解接口的 **UMFPACK**，每步必须重做数值分解，取 $T_{\text{RF}} = T_{F1}$。

### 6.2 真实系数扰动复用基准（[`bench_reuse.c`](bench_reuse.c) / [`bench_reuse_suitesparse.c`](bench_reuse_suitesparse.c) / [`bench_reuse_dlopen.c`](bench_reuse_dlopen.c)）

所有求解器共用 [`mm_loader.h`](mm_loader.h) 中的确定性 `SplitMix64` 扰动器与残差校验器，保证各求解器面对**完全一致的矩阵序列 $A^{(t)}$ 与右端项 $b^{(t)} = A^{(t)} x_{\text{true}}^{(t)}$**。

- **无漂移精确增量扰动（Drift-Free Exact-Delta）**：
  - 被选中的系数相对原始基矩阵 $A^{(0)}$ 进行乘性扰动：$a_{ij}^{(t)} = a_{ij}^{(0)} (1 + \delta \cdot u_{ij}^{(t)})$，其中 $u_{ij}^{(t)} \in [-1, -0.25] \cup [0.25, 1]$（复数矩阵实部与虚部独立扰动）；若恰与上一步相等则翻转符号，确保每次选中元素严格变化且 1000+ 步无数值漂移；
  - **未被选中的元素保持上一步值不变**，使步间差分 $\Delta A^{(t)} = A^{(t)} - A^{(t-1)}$ 的非零支撑集严格等于选中集合（直接可用于门禁测试未来 `Rank-1` / `Delta-LU` / 局部消元树重算算法）。
- **六类默认电路仿真场景**（可通过 `--scenarios` 自定义）：
  1. `pt1@0.20`（`nnz`）：每步随机修改 **1 个非零元**（±20%），模拟单个非线性器件电导变化；
  2. `nnz32@0.20`（`nnz`）：每步随机修改 **32 个非零元**（±20%），模拟少量关键支路更新；
  3. `loc1` / `loc5`（`loc`）：修改连续 **1% / 5% 行**，采用 **5 步活跃窗口**（每 5 步切换一次局部子电路窗口），模拟 MOSFET/二极管子电路局部 Newton 突发；
  4. `rand5`（`rand`）：通过 $O(\text{cnt})$ Floyd 采样均匀修改 **5% 随机分散行**，构成局部脏追踪的最坏情况压力测试；
  5. `full100`（`full`）：每步修改 **100% 系数**（默认 $\delta = 0.02$），模拟全局时间步或工作点变化；
  6. 另支持 `none0`（仅换右端项）与任意 `loc:<frac>` / `rand:<frac>` / `nnz:<N>` / `@<delta>` 组合。
- **残差护栏与回退机制（Residual-Guarded Fallback）**：
  - 每步先计时调用重分解（`ReFactorize` / `klu_refactor`；UMFPACK 无此接口直接调用 `umfpack_*_numeric`）并计时 `Solve(b_t, x_t)`；
  - 计时外严格检验**真实扰动矩阵**残差 $\text{relres}_t = \|A^{(t)} x^{(t)} - b^{(t)}\|_2 / \|b^{(t)}\|_2$；
  - 若重分解报错、返回奇异（含 KLU `Common.status != KLU_OK` 陷阱）或 $\text{relres}_t \ge 10^{-8}$，立即**计入回退次数 `fallbacks`** 并计时执行一次完整 `Factorize`（与重新 `Solve`），最终只有所有步均成功且 `max_relres < 1e-8` 才判定为 `OK`。
- **关键衍生指标**（由 [`eval_reuse.py`](eval_reuse.py) 汇总）：
  - **复用加速比**：$F_0 / \overline{\text{RF}}$（相对首次完整分解的收益）
  - **局部更新敏感度**：$\overline{\text{RF}}(\text{scenario}) / \overline{\text{RF}}(\text{full100})$（`1.00x` 表示仍执行全量重算；$< 1.00\times$ 量化增量/局部跳过实际省下的开销）
  - **回退率**：`fallbacks / total_steps`
  - **多周期端到端耗时**：$T(K) = T_{\text{ana}} + T_{F0} + K \cdot (\overline{\text{RF}} + \overline{\text{Sol}})$，同时给出 `Cold`、`F0+20` 与 `Step` 耗时。
- **软时间预算**：默认 `--budget 2500` ms/（矩阵, 场景），每个场景至少完成 `min(steps, 5)` 步后若累计 `RF+Sol` 达标则提前结束并如实记录实际完成步数 `steps`。

### 6.3 评估轨道区分（Track A vs Track B）
- **Track A（显式因子复用，本基准当前度量对象）**：每步在系数变更后显式将 LU 因子更新至最新 $A^{(t)}$ 并满足 $\text{relres}_t < 10^{-8}$（对应 `ReFactorize`、`Rank-1` 增量 LU、消元树局部重算、贡献块缓存）。
- **Track B（仅求解复用 / 历史解预测 + 迭代修正）**：当用户仅需解向量 $x^{(t)}$ 时，可先复用旧 LU 配合预测解执行预处理残差修正，仅在残差不收敛时触发因子更新；此类优化应作为独立对比轨道单列评估，避免与 Track A 的纯因子更新耗时混淆。

### 6.4 标准 `REUSE,` CSV Schema（27 列）

```text
REUSE,solver,name,cat,diff,is_c,n,nnz,ord,path_id,threads,scenario,mode,frac,delta,steps,chg_row_pct,chg_nnz_pct,ana_ms,f0_ms,rf_avg_ms,rf_p50_ms,sol_avg_ms,total_ms,fallbacks,max_relres,status
```

| 列 | 字段 | 含义 |
| :---: | :--- | :--- |
| 0–8 | `REUSE,solver,name,cat,diff,is_c,n,nnz,ord` | 同 20 列 `CSV,` 前缀与矩阵元数据 |
| 9 | `path_id` | 求解器内部路径标识（HyperLU `stat[17]`，其余为 `0`） |
| 10 | `threads` | 该行执行线程数 |
| 11–14 | `scenario,mode,frac,delta` | 场景标签、模式（`full`/`loc`/`rand`/`nnz`/`none`）、变更比例、相对扰动幅度 |
| 15–17 | `steps,chg_row_pct,chg_nnz_pct` | 实际执行步数、每步平均变更行占比(%)与变更非零元占比(%) |
| 18–23 | `ana_ms,f0_ms,rf_avg_ms,rf_p50_ms,sol_avg_ms,total_ms` | 分析、首分解、重分解均值/中位数、回代均值与实测总耗时(`ms`) |
| 24–26 | `fallbacks,max_relres,status` | 回退次数、全程最大真实相对残差、状态（`OK`/`ACC_FAIL`/`FAIL`/`TIMEOUT`） |

