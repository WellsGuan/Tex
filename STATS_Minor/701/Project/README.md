# STAT 701 Project

## 运行

在 VS Code 中打开 `Project.code-workspace`。从项目目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/main.py
```

主程序读取 `data/DEXUSUK.csv` 的价格列，跳过缺失报价，生成收益，使用前 80% 的收益初始化参数，再计算预测矩阵和测试段 CRPS。路径按项目位置解析，不依赖运行命令时所在目录。

真实数据实验后，使用其训练段拟合的 SV 参数生成同长度的模拟收益，再对模拟收益执行相同的训练、预测和评分流程。模拟实验也仅使用自己的前 80% 数据重新拟合 SV 与 AR(1) 参数，不把生成参数直接当成预测参数。`SIMULATION_SEED` 控制数据生成，`SEED` 控制预测，两者分开设置。

可在 `main.py` 顶部调整 `ENSEMBLE_SIZES`、`K`、`TRAIN_RATIO`、`SEED`、`UPDATE_FN` 和 `AFFINE_OBSERVATION`。默认 `UPDATE_FN = OptimalAffineUpdate`，主程序自动传入训练段估计的 `mu_r`。设为 `identity_update` 可恢复恒等更新，设为 `ResamplingUpdate` 或 `RegularizedKernelUpdate` 可切换主更新。程序同时比较 `k(v)` 重采样、逻辑核平滑和恒等更新。`SHOW_PLOT=False` 可关闭图片窗口，图片和 HTML 仍然生成。

## 两个函数文件

| 文件 | 内容 |
| --- | --- |
| `code/utilities.py` | 数据处理、SV/AR(1) 参数初始化、AR(1) 与随机正数预测、CRPS、HTML 导出 |
| `code/algorithms.py` | 更新基类、恒等、仿射、重采样与逻辑核更新、广义逆更新模板、EnKF 主循环 |
| `code/main.py` | 读取数据、调用函数、汇总分数、绘图 |

`data_initialization(P)` 返回 `R, S, mu_r`。`parameter_initialization(R_train)` 返回 `[mu_r, mu_h, phi, q]`。主程序使用训练段估计的 `mu_r` 重新计算完整序列的 `S`。

`ar_1_parameter_initialization(R_train)` 返回 `[c, phi, sigma2]`；AR(1) 测试期固定这些参数，每个时点使用上一期实际收益做一步预测。

`sv_simulation(mu_r, mu_h, phi, q, size, *, seed=None)` 生成长度为 `size` 的一维 SV 收益数组。状态从平稳分布 `N(mu_h, q**2 / (1-phi**2))` 初始化，按原 SV 状态方程递推，再使用独立标准正态观测噪声生成收益。要求 `abs(phi) < 1`、`q > 0`。

```python
from utilities import sv_simulation

R_simulated = sv_simulation(*parameter, size=R.size, seed=701)
```

这使模拟收益的长度与真实收益序列相同；返回值已经是收益，不需要再调用针对价格的 `data_initialization`。

## EnKF 接口

```python
from algorithms import enkf, identity_update
from utilities import parameter_initialization, crps_score

parameter = parameter_initialization(R[:n_train])
predictions = enkf(parameter, R, k=100, M=256, update_fn=identity_update, seed=701)
score = crps_score(predictions, R, start=n_train)
```

`predictions` 的形状为 `(k, len(R))`。`M` 是状态粒子数，`k` 是每个时点的收益预测数。每步先生成收益预测，再把当前观测交给更新方法。初始状态采用参数对应的平稳高斯分布。

`crps_score(predictions, R, start=0, end=None)` 返回所选区间的平均 CRPS，区间包含两端，默认终点为最后一列。AR(1) 第一列为 `NaN`，评分时应从有效列开始。

## 更新方法

| 类与对象 | 用途 |
| --- | --- |
| `IdentityUpdate` / `identity_update` | 保留预测状态粒子，已实现 |
| `OptimalAffineUpdate` / `optimal_affine_update` | 共用最优仿射修正，已实现 |
| `ResamplingUpdate` / `resampling_update` | 按手稿的条件噪声 `k(v)` 构造重采样，已实现 |
| `RegularizedKernelUpdate` | 逻辑核平滑先验及连续后验的数值广义逆更新，已实现 |
| `GeneralizedInverseUpdate` / `generalized_inverse_update` | 条件噪声广义逆更新模板 |

仿射更新默认使用对数平方收益，保留原 SV 模型的观测噪声。实际观测为 `log(max((r-mu_r)**2, epsilon))`，模拟观测为 `H_forecast + log(Z**2)`，其中 `Z` 为新抽取的独立标准正态变量。用样本协方差与样本观测方差之比作增益，逐点计算 `H_analysis = H_forecast + gain * (y - Y_forecast)`。`M=1`、状态粒子完全相同或模拟观测方差为零时保留原粒子。

```python
from algorithms import OptimalAffineUpdate, enkf

update = OptimalAffineUpdate(mu_r=parameter[0], observation="log_squared")
predictions = enkf(parameter, R, k=100, M=256, update_fn=update, seed=701)
```

`observation="squared"` 使用平方收益；`observation="log_squared_gaussian"` 将原来的 `log(Z**2)` 噪声换成均值 `-EulerGamma-log(2)`、方差 `pi**2/2` 的高斯噪声，这会改变观测模型。只有同时满足联合高斯与总体增益等条件时，仿射更新才给出精确后验；默认的非高斯更新是近似方法。`GeneralizedInverseUpdate` 仍保留为后续方法的独立模板，调用时抛出 `NotImplementedError`。

重采样更新把预测粒子 `h` 升序排列，计算 `w_i ∝ g(y-h_i)`，其中 `y = log(max((r-mu_r)**2, epsilon))`。归一化对数权重采用 `-h_i/2-exp(y-h_i)/2`，省略了所有粒子共有的项。然后按 `w[::-1]` 累加，以新抽取的独立标准正态 `Z` 计算 `v = F_eta(log(Z**2)) = erf(abs(Z)/sqrt(2))`，通过 `searchsorted(..., side="left")` 定位逆序累计区间，返回相应的原粒子。实现保留手稿中的噪声映射与逆序下标；观测的数值截断与现有数据处理一致。

```python
from algorithms import ResamplingUpdate, enkf

update = ResamplingUpdate(mu_r=parameter[0], seed=701)
resampling_predictions = enkf(parameter, R, k=100, M=30, update_fn=update, seed=701)
```

结果仍为等权、长度为 `M` 的数组，允许重复粒子。`M=1` 时与恒等更新相同。辅助噪声采用独立随机流；端点舍入和极小似然在数值计算中单独处理。

逻辑核更新保留原 SV 的状态方程和观测噪声，先把预测粒子的点质量替换为以粒子为中心的逻辑核混合。默认带宽为手稿中的 `3*q*sqrt(2*pi)/(2*pi**2*M)`；`KERNEL_BANDWIDTH=None` 表示使用这个尺度，也可以给定正数覆盖。带宽与取对数时的 `EPSILON` 分开设置。

数值求逆采用等价的后验状态 CDF `A(h)=1-G(y-h)`，以 `A^{-1}(1-V)` 实现 `y-G^{-1}(V)`。`V` 仍由新的标准正态噪声通过 `erf(abs(Z)/sqrt(2))` 生成。每个核与观测似然乘积的峰值由导数二分定位，左右积分区间扩展到对数密度低于该分量峰值 `KERNEL_TAIL_LOG_DROP`，然后建立在峰值附近较密的积分网格。各分量的梯形积分按区间常数密度合并，得到单调的连续近似 CDF；使用累计概率查找与分段线性插值一次更新所有粒子。它允许输出原点集之外的值，`M=1` 时也不会退化为恒等更新。

```python
from algorithms import RegularizedKernelUpdate, enkf

update = RegularizedKernelUpdate(mu_r=parameter[0], q=parameter[3], grid_size=129)
kernel_predictions = enkf(parameter, R, k=100, M=30, update_fn=update, seed=701)
```

主程序默认 `KERNEL_GRID_SIZE=129`，即每个不同中心最多使用 129 个积分节点；重复中心按其出现次数合并。提高到 257 可以检查积分和插值精度。`KERNEL_TAIL_LOG_DROP=32` 控制分量积分尾部的截断约定。上述都是数值近似参数，不代表全局后验误差的统一保证。测试使用独立的 SciPy 自适应积分核对 CDF、验证逆映射方向，并检查加密网格后的误差下降。逻辑核更新比离散重采样需要更多运行时间。

每次调用 `enkf` 会重置更新对象的随机数发生器，使重复使用同一对象和种子也能复现。更新噪声与状态、收益预测使用独立的随机数发生器。更新对象可另设 `seed`，否则沿用 `enkf` 的种子。

所有更新方法继承 `EnsembleUpdate`。调用输入是长度为 `M+1` 的数组：前 `M` 个元素为预测状态粒子，最后一个为当前收益观测。基类统一检查输入与输出，返回长度为 `M` 的有限数组。

```python
from algorithms import EnsembleUpdate

class MyUpdate(EnsembleUpdate):
    def _update(self, data):
        forecast_particles = data[:-1]
        observed_return = data[-1]
        raise NotImplementedError
```

模型参数可在具体类的初始化方法中保存，之后将创建的对象作为 `update_fn` 传入。

## 对照和查看器

主程序始终包括 `M=1` 对照，以及随机正数收益基准。随机正数采用 `Uniform(0, a)`，默认 `a = sqrt(3 * mean(R_train**2))`，使其二阶矩与训练收益一致。`RANDOM_POSITIVE_UPPER` 可手动指定上界，默认 `None` 表示使用训练段计算。

默认集合规模为 `(1, 5, 10, 30, 64, 128, 512)`，收益预测样本数 `K` 保持相同。`M=1` 时仿射更新退化为恒等更新；其余规模分别比较同一 `M` 下更新与不更新的评分。终端输出相对恒等更新的改善百分比，正值表示 CRPS 降低。

所有方法使用同一测试区间和相同的 `k`。每个集合规模都计算当前更新、重采样、逻辑核与恒等更新的 CRPS，参数只从训练段估计。测试期先预测、再利用当前实际观测更新，评分为滚动一步预测评分。`scores[M]` 为当前更新的分数，`scores["Identity"][M]` 为对应规模的恒等更新分数，`scores["Resampling"][M]` 为重采样分数，`scores["Kernel"][M]` 为逻辑核分数。`run_experiment` 的返回字典还提供 `resampling_predictions` 和 `kernel_predictions`。

每次运行会生成：

- `png/enkf_ar1_prediction_comparison.png`：实际收益、选定预测序列及各基准的分数。
- `results/enkf_ar1_prediction_viewer.html`：可离线打开，切换集合规模和各模型的路径编号，支持框选缩放。
- `results/prediction_scores.csv`：记录各集合规模的当前更新、重采样、逻辑核、恒等更新及两个基准的完整测试段 CRPS。
- `png/ensemble_size_crps_comparison.png`：真实数据和模拟数据的 CRPS 随集合规模变化曲线，并列展示当前更新、重采样、逻辑核、恒等更新和 AR(1)。

模拟实验的图、HTML 和评分表采用相同文件名，并加上 `simulated_sv_` 前缀。另外保存 `results/simulated_sv_returns.csv`（索引、模拟收益及按模拟训练段均值中心化的对数平方收益）和 `results/simulated_sv_parameters.csv`（生成参数、模拟训练段拟合参数及随机种子）。两个数据集都比较当前更新、重采样、逻辑核、恒等更新、AR(1) 和随机正数基准。

`main()` 返回值最后新增 `simulation_results` 字典，真实数据的前九项保持原顺序。字典中包含模拟序列 `R`、`S`、拟合参数 `parameter`、生成参数 `generation_parameter`、预测矩阵 `predictions`、各基准预测和 `scores`。`run_experiment(R, dataset_name=..., output_prefix=...)` 用于复用同一实验流程。

CRPS 使用完整测试段的全部预测样本计算，切换显示路径不会改变集合评分。HTML 也提供重采样与逻辑核的路径选择和随 `M` 切换的分数。HTML 模板在 `code/forecast_viewer_template.html`。

## 检查

```bash
PYTHONPATH=code python -m unittest discover -s tests
```

检查时间对齐、当前观测不参与当前预测、仿射修正公式、逆序噪声分位点、重采样后验频率、重复粒子、端点舍入、极小似然、核 CDF 与独立积分的一致性、网格加密、连续逆映射、远端观测、种子复现、单粒子更新、更新接口及 AR(1) 拟合。
