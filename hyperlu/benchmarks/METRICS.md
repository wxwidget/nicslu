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
