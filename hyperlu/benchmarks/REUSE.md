# HyperLU 多次复用与局部系数扰动评估（Repeated-Reuse Evaluation）

本文件记录 **HyperLU** 在电路仿真典型的“**矩阵稀疏结构固定、系数全局或局部变化**”场景下的多次复用（Repeated Reuse）评估结果、跨求解器多周期端到端加速比与局部更新敏感度基线。

- **测试工具**：[`bench_reuse.c`](bench_reuse.c)（HyperLU）、[`bench_reuse_suitesparse.c`](bench_reuse_suitesparse.c)（KLU / UMFPACK）、[`bench_reuse_dlopen.c`](bench_reuse_dlopen.c)（可选 `NICSLU` / `CKTSO` / `HYLU`）、[`eval_reuse.py`](eval_reuse.py) 与升级后的 [`eval_compare.py`](eval_compare.py)
- **指标规范**：详见 [`METRICS.md`](METRICS.md) 第 6 节（无漂移精确增量扰动、动态右端项与真实残差护栏 `max_relres < 1e-8`、27 列 `REUSE,` CSV schema、Track A vs Track B）
- **原始数据**：[`baselines/reuse_dev.csv`](baselines/reuse_dev.csv)（`dev` 21 矩阵，`HyperLU@1T` / `HyperLU@4T` / `KLU@1T` / `UMFPACK@1T` × 6 场景）
- **默认六类扰动场景**（`steps=20`, `budget=1200 ms`, `timeout=45 s/matrix`）：
  - `pt1@0.2`：每步随机扰动 **1 个非零元**（±20%）
  - `nnz32@0.2`：每步随机扰动 **32 个非零元**（±20%）
  - `loc1` / `loc5`：每步扰动连续 **1% / 5% 行**（5 步活跃子电路窗口，±2%）
  - `rand5`：每步通过 $O(\text{cnt})$ Floyd 采样扰动 **5% 随机分散行**（±2%）
  - `full100`：每步扰动 **100% 系数**（±2%）

> **真实问题捕获记录**：首次运行 `dev` 复用基准时，`ex33` 在 `nnz32@0.2`（±20%）下暴露出 [`hyperlu_api.c`](../hyperlu_api.c) `NicsLU_Factorize` 未尊重 `cfg[23] == 0.0`（静态主元未触发 `1e-12 * rmax` 门槛但残差升至 `1.45e-6` 时无法强制退回动态列主元）。修复后，`HyperLU` 在 `dev`（252/252 行）和 `Circuit & Power_Grid`（126/126 行）全部满足 `max_relres < 1e-8`。

---

## 1. 51 矩阵多周期复用投影（[`eval_compare.py`](eval_compare.py)，对比全部 6 个基线）

公式：$E_1 = T_{\text{ana}} + T_{F1} + T_{\text{sol}}$，$E_4 = T_{\text{ana}} + T_{F4} + T_{\text{sol}}$，$\text{SIM}(K) = T_{\text{ana}} + T_{F4} + K \cdot (T_{\text{RF}} + T_{\text{sol}})$（UMFPACK 无重分解接口，取 $T_{\text{RF}} = T_{F1}$）。几何平均加速比 `> 1.0x` 表示 HyperLU 更快：

| 对比基线 | 公共矩阵数 `n` | 通过率（HyperLU vs 基线） | `E1` | `E4` | `SIM10` | `SIM100` | `SIM1000` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **KLU** (1T) | 39 | **51/51** vs 39/51 | 1.38x | 1.48x | **2.77x** | **3.68x** | **3.88x** |
| **UMFPACK** (1T) | 46 | **51/51** vs 46/51 | 2.48x | 2.72x | **9.83x** | **15.17x** | **16.33x** |
| **NICSLU 202110** (4T) | 46 | **51/51** vs 46/51 | 1.70x | 1.61x | **1.58x** | **1.51x** | **1.49x** |
| **CKTSO** (4T) | 46 | **51/51** vs 46/51 | 1.75x | 1.47x | **1.43x** | **1.27x** | **1.22x** |
| **HYLU** (4T) | 51 | **51/51** vs 50/51 | 1.40x | 1.65x | **1.93x** | **1.84x** | **1.74x** |
| **SubtreeLU** (4T) | 40 | **51/51** vs 39/51 | 4.32x | 5.29x | **5.81x** | **5.13x** | **4.61x** |

对应分阶段几何平均加速比：`vs CKTSO`: `ANA=1.39x | F1=2.07x | R1=1.71x | F4=1.40x | R4=1.20x | Sol=1.29x`；`vs NICSLU_202110`: `ANA=1.20x | F1=2.39x | R1=2.03x | F4=2.70x | R4=1.46x | Sol=1.60x`；`vs HYLU`: `ANA=1.18x | F1=1.43x | R1=1.29x | F4=2.20x | R4=1.50x | Sol=3.11x`。

---

## 2. `dev` 21 矩阵真实系数扰动复用实测（Track A）

### 2.1 分场景汇总与局部更新敏感度（`GM RF/RF_full`）

| Series | Scenario | Mode | Avg Chg Rows % | Avg Chg NNZ % | Pass | Fallbacks (Rate) | GM `F0/RF` | GM `RF/RF_full` |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `HyperLU@1T` | `pt1@0.2` | nnz | 0.038% | 0.0060% | **21/21** | 0/331 (0.0%) | 1.70x | 1.04x |
| `HyperLU@1T` | `nnz32@0.2` | nnz | 1.202% | 0.1916% | **21/21** | 2/333 (0.6%) | 1.05x | 1.05x |
| `HyperLU@1T` | `loc1` | loc | 0.999% | 0.9586% | **21/21** | 0/333 (0.0%) | 1.10x | 1.00x |
| `HyperLU@1T` | `loc5` | loc | 4.997% | 5.0805% | **21/21** | 0/333 (0.0%) | 1.08x | 1.00x |
| `HyperLU@1T` | `rand5` | rand | 4.997% | 5.0125% | **21/21** | 0/332 (0.0%) | 1.11x | 1.00x |
| `HyperLU@1T` | `full100` | full | 100.000% | 100.0000% | **21/21** | 0/333 (0.0%) | 1.09x | 1.00x |
| `HyperLU@4T` | `pt1@0.2` | nnz | 0.038% | 0.0060% | **21/21** | 0/345 (0.0%) | 1.12x | 1.02x |
| `HyperLU@4T` | `nnz32@0.2` | nnz | 1.202% | 0.1916% | **21/21** | 2/345 (0.6%) | 1.03x | 1.06x |
| `HyperLU@4T` | `loc1` | loc | 0.999% | 0.9573% | **21/21** | 0/346 (0.0%) | 1.10x | 1.00x |
| `HyperLU@4T` | `loc5` | loc | 4.997% | 5.0788% | **21/21** | 0/346 (0.0%) | 1.10x | 1.01x |
| `HyperLU@4T` | `rand5` | rand | 4.997% | 5.0104% | **21/21** | 0/347 (0.0%) | 1.07x | 1.00x |
| `HyperLU@4T` | `full100` | full | 100.000% | 100.0000% | **21/21** | 0/347 (0.0%) | 1.10x | 1.00x |
| `KLU@1T` | `pt1@0.2` | nnz | 0.040% | 0.0063% | 20/20 | 0/252 (0.0%) | 2.01x | 0.99x |
| `KLU@1T` | `nnz32@0.2` | nnz | 1.260% | 0.2011% | 20/20 | 1/252 (0.4%) | 1.90x | 1.01x |
| `KLU@1T` | `full100` | full | 100.000% | 100.0000% | 17/17 | 0/247 (0.0%) | 2.03x | 1.00x |
| `UMFPACK@1T` | `pt1@0.2` | nnz | 0.038% | 0.0060% | 21/21 | 0/230 (0.0%) | 1.04x | 1.01x |
| `UMFPACK@1T` | `full100` | full | 100.000% | 100.0000% | 18/18 | 0/224 (0.0%) | 1.00x | 1.00x |

> 关键发现：目前 **HyperLU、KLU、UMFPACK** 三者在 `pt1@0.2`（仅改 0.006% 非零元）、`loc1`、`loc5`、`rand5` 与 `full100` 上的 `GM RF/RF_full` 均为 **`0.99x–1.06x`**，说明现有实现尚未利用局部系数更新跳过未受影响子树/因子。这为后续验证 **秩一增量 LU（Rank-1 Update）**、**消元树局部重算** 与 **贡献块缓存** 提供了清晰的量化基线（目标是将 `pt1@0.2` / `nnz32@0.2` / `loc1` 的 `RF/RF_full` 显著压低至 `<< 1.00x`）。

### 2.2 端到端多周期加速比（`HyperLU@4T` vs 基线，`full100` 与 `pt1@0.2`）

| Baseline | Scenario | N | `RF_avg` | `RF_p50` | `Step` | `Cold` | `F0+20` | `T(1)` | `T(10)` | `T(20)` | `T(100)` | `T(1000)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `HyperLU@1T` | `full100` | 21 | 1.41x | 1.42x | 1.38x | 1.11x | 1.38x | 1.16x | 1.29x | 1.32x | 1.36x | 1.38x |
| `KLU@1T` | `pt1@0.2` | 20 | **4.99x** | 5.04x | 4.63x | 1.91x | 4.86x | 2.32x | 3.51x | 3.89x | 4.43x | **4.61x** |
| `KLU@1T` | `full100` | 17 | **3.73x** | 3.73x | 3.45x | 1.39x | 3.62x | 1.67x | 2.56x | 2.86x | 3.29x | **3.44x** |
| `UMFPACK@1T` | `pt1@0.2` | 21 | **14.57x** | 14.86x | 13.66x | 2.73x | 13.65x | 4.02x | 8.83x | 10.48x | 12.79x | **13.57x** |
| `UMFPACK@1T` | `full100` | 18 | **13.46x** | 13.67x | 12.59x | 2.27x | 12.56x | 3.39x | 7.85x | 9.45x | 11.72x | **12.50x** |

```mermaid
xychart-beta
    title "HyperLU@4T End-to-End Reuse Speedup T(K) (dev full100)"
    x-axis ["K=1", "K=10", "K=20", "K=100", "K=1000"]
    y-axis "Speedup (GM)" 0 --> 14.5
    line [1.16, 1.29, 1.32, 1.36, 1.38]
    line [1.67, 2.56, 2.86, 3.29, 3.44]
    line [3.39, 7.85, 9.45, 11.72, 12.50]
```

> Lines (in order): `HyperLU@1T` (`1.38x` @ K=1000), `KLU@1T` (`3.44x` @ K=1000), `UMFPACK@1T` (`12.50x` @ K=1000).

---

## 3. `Circuit & Power_Grid` 21 矩阵专项复用实测

跨 `dev` / `heldout` / `blind` 提取全部 21 个电路与电网矩阵（11 `Circuit` + 10 `Power_Grid`）：
- **`HyperLU@4T` 通过率**：**21/21（126/126 场景行）100% 通过，总回退 0/2268（0.0%）**；
- **`KLU@1T`**：`full100` 完成 18/21（`twotone` 超时，`G2_circuit` / `apache1` 仅在超时前完成部分场景），且 `full100` 出现 **4/284（1.4%）** 回退；
- **`full100` 汇总加速比（`HyperLU@4T`）**：
  - vs `KLU@1T`（n=18）：`RF_avg=3.17x | Step=2.92x | T(1)=1.25x | T(100)=2.70x | T(1000)=2.89x`（其中 `Circuit`: `2.30x / 1.95x`，`Power_Grid`: `4.73x / 4.08x`）；
  - vs `UMFPACK@1T`（n=19）：`RF_avg=16.46x | Step=14.93x | T(1)=2.93x | T(100)=13.39x | T(1000)=14.75x`（其中 `Circuit`: `17.37x / 13.66x`，`Power_Grid`: `15.29x / 13.04x`）。
- **局部更新敏感度（`HyperLU@4T`）**：`pt1@0.2` 为 `1.00x`，`nnz32@0.2` 为 `0.96x`，`loc1` 为 `0.96x`，`loc5` 为 `0.98x`，`rand5` 为 `0.96x`。

---

## 3.5 Wave 7 Track A 增量局部更新复用实测（[`hyperlu_inc.c`](../hyperlu_inc.c) + Sparse-Tree Middle-Woodbury）

Wave 7 在保持 `changed_nnz == 0` 强制全量重分解（零作弊防线）与严格 `max_relres < 1e-8` 残差护栏前提下，合入四项 Track A 增量局部重分解引擎：
1. **Sparse-Tree Middle-Woodbury（`L (I + U_hat M V_hat^T) U`）**：实数 MF 沿消元树祖先路径并行求解与缓存稀疏基向量 `u_hat`/`v_hat` 及内积矩阵 `G`。
2. **Cached-Column Woodbury Rank-k（`A0 + U V^T`）**：覆盖复数 MF、RMFE、TD、BTF 与 CSR/CDT，缓存 `A0^{-1} e_r` 列向量。
3. **Exact L-DAG & 并行 ET-CSR 脏子树重分解**：懒构建 `L_col` BFS 闭环并按 `1/use_t` 缩放阈值，在 `T=4` 下并行跳过未变化 ET-CSR 桶。
4. **4-Mode MF-Partial**：首步即跳过未变化子树，`pmode=3` 零额外 `lazy_cb` 拷贝，配合 128 点采样探测与连续 AVX2 零差异预扫描。

### 3.5.1 `dev` 21 矩阵汇总（`252/252 OK`，`max_relres < 1e-8`，对比 Wave 6 基线）

| 线程 | 指标 | `pt1@0.2` | `nnz32@0.2` | `loc1` | `loc5` | `rand5` | `full100` |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T=1` | GM RF (`W6 / W7c`) | **12.08x** | **1.38x** | **1.56x** | **1.17x** | 0.90x | 0.94x |
| `T=1` | GM `RF_full / RF` | **12.40x** | **1.40x** | **1.66x** | **1.25x** | 0.96x | 1.00x |
| `T=4` | GM RF (`W6 / W7c`) | **9.28x** | **1.40x** | **1.39x** | **1.13x** | 0.86x | 0.92x |
| `T=4` | GM `RF_full / RF` | **9.84x** | **1.43x** | **1.50x** | **1.21x** | 0.93x | 1.00x |

- **`circuit.list` 21 矩阵专项（`126/126 OK`，`T=4`，`RF_full / RF`）**：`pt1@0.2 = 6.37x`、`nnz32@0.2 = 1.42x`、`loc1 = 1.66x`、`loc5 = 1.27x`、`rand5 = 0.92x`、`full100 = 1.00x`。
- **`bench_hyperlu` `dev.list`（`21/21 OK`，vs `hyperlu_dev.csv`）**：`ANA=0.98x | F1=0.95x | R1=0.95x | F4=0.98x | R4=0.96x | Sol=0.95x`（无算法退化；`F0` 对比显示 Wave 7c `full100` 下滑主因为共享 VM 抖动）。

### 3.5.2 代表性矩阵 `T=4` 加速（Wave 6 → Wave 7c，ms）

| Matrix | `pt1@0.2` | `nnz32@0.2` | `loc1` | `loc5` |
| :--- | ---: | ---: | ---: | ---: |
| `G2_circuit` | 159.90 → **2.49** (**64.10x**) | 172.14 → **29.89** (**5.76x**) | 163.72 → **77.62** (**2.11x**) | 172.47 → **61.99** (**2.78x**) |
| `wang4` | 182.68 → **3.16** (**57.81x**) | 181.63 → **39.15** (**4.64x**) | 181.15 → **153.10** (1.18x) | 185.55 → 196.22 (0.95x) |
| `torso2` | 88.94 → **2.58** (**34.53x**) | 89.90 → **23.04** (**3.90x**) | 86.88 → 87.25 (1.00x) | 87.88 → 90.56 (0.97x) |
| `nasasrb` | 237.57 → **7.98** (**29.75x**) | 221.59 → **65.18** (**3.40x**) | 216.24 → **99.21** (**2.18x**) | 217.39 → **75.28** (**2.89x**) |
| `bcsstk18` | 16.36 → **0.60** (**27.28x**) | 12.81 → **6.15** (**2.08x**) | 12.95 → 16.76 (0.77x) | 12.80 → 17.95 (0.71x) |
| `wathen100` | 18.34 → **0.98** (**18.69x**) | 18.41 → **7.42** (**2.48x**) | 18.07 → 18.79 (0.96x) | 19.01 → 19.51 (0.97x) |
| `twotone` | 309.41 → **15.92** (**19.44x**) | 303.07 → 307.45 (0.99x) | 289.68 → 320.97 (0.90x) | 303.60 → 323.89 (0.94x) |

> 注：`baselines/reuse_dev.csv` 保留为 Wave 6 基线文件，便于后续波次持续做前后可复现对比。

---

## 4. 一键复现

```bash
cd hyperlu/benchmarks

# 1. 编译所有基准测试器（零警告）
make bench

# 2. 运行 dev 集（21 矩阵）多次复用与系数扰动评测
make eval-reuse-dev REUSE_THREADS=1,4

# 3. 运行 Circuit + Power_Grid 专项（21 矩阵）复用评测
make eval-reuse-circuit REUSE_THREADS=4

# 4. 自定义扰动场景（示例：单点 ±20%、32 点 ±20%、局部 10%、无变化仅换 RHS）
./bench_reuse HyperLU data/dev.list --threads 4 --steps 30 \
    --scenarios pt1@0.20,nnz32@0.20,loc:0.10,none:0 --delta 0.02 --budget 1200

# 5. 可选：使用 dlopen 对比 CKTSO / NICSLU 202110 / HYLU 的真实扰动复用性能
./bench_reuse_dlopen CKTSO CKTSO data/dev.list /path/to/libcktso.so --threads 4 --steps 20

# 6. 汇总任意历史 20 列 CSV 的 E1 / E4 / SIM10 / SIM100 / SIM1000 端到端复用指标
python3 eval_compare.py --title "ALL 51" \
    --hyperlu data/hyperlu_dev.csv,data/hyperlu_heldout.csv,data/hyperlu_blind.csv \
    --baselines baselines/klu_dev.csv,baselines/klu_heldout.csv,baselines/klu_blind.csv,baselines/cktso_dev.csv,baselines/cktso_heldout.csv,baselines/cktso_blind.csv
```

---

## 5. Wave 8–10A 全量 51 矩阵双轨复用实测（Track A vs Track B vs Live `CKTSO_T4`）

在 `Wave 7` 增量引擎基础上，先后合入 **Wave 8A–8C**（FP32 AVX-512F 混合精度 MF/CMF + IR/GMRES(6)-IR、1-Wave 并行排序与 DOF 嵌套剖分）、**Wave 8D**（FP32 AVX-512F Tail-Dense `td32`）、**Wave 9**（全引擎 2-slot ping-pong 屏障、紧缩 Woodbury 病态电容护栏、Track B [`hyperlu_reuse_solve.c`](../hyperlu_reuse_solve.c) 零开销冷却/低秩快路径与 GMRES(12) 早停）以及 **Wave 10A**（无锁 Caller-is-`tid=0` 混合自旋-Futex 线程池 + 小/中矩阵 4T 解锁）。

在相同 `T=4`、`steps=20`、`budget=1200 ms`、`tol=1e-9` 下对比同机实时运行的 `CKTSO_T4`（[`bench_reuse_dlopen.c`](bench_reuse_dlopen.c)，300/306 通过；`poisson3Db` / `mplate` 部分场景 45s 超时）：

- **Track A（`reuse_hyperlu_w10a_trackA_51.csv`）**：**306/306（100%）OK**，`>=1e-8: 0`，`max_relres = 1.028e-09`；
- **Track B（`reuse_hyperlu_w10a_trackB_51.csv`）**：**306/306（100%）OK**，`>=1e-8: 0`，`max_relres = 1.028e-09`。

| 评测集 | 场景 (`n`) | Track A `vs CKTSO_T4` (`tot / stp`) | Track B `vs CKTSO_T4` (`tot / stp`) |
| :--- | :--- | :---: | :---: |
| **`all51`** | `pt1@0.2` (`51`) | **3.323x / 6.653x** | **3.249x / 5.959x** |
| **`all51`** | `nnz32@0.2` (`51`) | **1.648x / 2.086x** | **1.540x / 1.825x** |
| **`all51`** | `loc1` (`50`) | **1.660x / 2.065x** | **1.669x / 1.991x** |
| **`all51`** | `loc5` (`50`) | **1.549x / 1.865x** | **1.425x / 1.554x** |
| **`all51`** | `rand5` (`49`) | **1.385x / 1.443x** | **1.272x / 1.269x** |
| **`all51`** | `full100` (`49`) | **1.414x / 1.500x** | **1.262x / 1.270x** |
| **`all51`** | **`ALL` (`300`)** | **1.744x / 2.221x** | **1.641x / 1.958x** |
| **`dev`** | **`ALL` (`126`)** | **1.626x / 1.955x** | **1.567x / 1.772x** |
| **`circuit`** | **`ALL` (`126`)** | **1.638x / 1.688x** | **1.440x / 1.331x** |

