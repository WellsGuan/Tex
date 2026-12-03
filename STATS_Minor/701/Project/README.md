# STAT 701 Project

## 运行

在 VS Code 中打开 `Project.code-workspace`，从项目目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/main.py
```

主程序读取 `data/DEXUSUK.csv`，跳过缺失报价，生成对数收益。前 80% 用于固定参数的初始估计。随后在每个预测起点吸收当前实际观测，并预测未来多步。程序还使用真实训练段拟合的 SV 参数生成同长度模拟数据，在模拟训练段重新估计参数，并重复相同实验。

默认配置：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `K` / 函数参数 `k` | 每个起点向前预测的步数 | 5 |
| `N_SAMPLES` / `n_samples` | 每个起点模拟的完整未来路径数 | 100 |
| `ENSEMBLE_SIZES` / `M` | 状态滤波集合规模 | 1、5、10、30、64、128、512 |
| `PLOT_HORIZON` | 静态图展示的预测步长，从 1 开始 | 1 |
| `HTML_PATH_LIMIT` | HTML 中保留的路径数量 | 20 |
| `SEED` | 滤波与预测随机种子 | 701 |
| `SIMULATION_SEED` | 模拟 SV 数据的随机种子 | 1701 |
| `SHOW_PLOT` | 完成全部实验后显示图片窗口 | True |
| `USE_FILTER_CACHE` | 复用已保存的滤波集合 | True |

所有路径按项目位置解析。`SHOW_PLOT=False` 时仍保存图片和 HTML。核积分比离散重采样更耗时，主程序在开始各集合规模的核预测时输出进度。

## 文件

只有两个函数库：

| 文件 | 内容 |
| --- | --- |
| `code/utilities.py` | 数据处理、模拟数据、参数初始化、AR(1)、随机正数基准、CRPS、HTML 导出 |
| `code/algorithms.py` | 更新基类、仿射、重采样、逻辑核和 EnKF 滚动预测 |
| `code/main.py` | 两组数据的实验、评分表和图片 |

`data_initialization(P)` 返回 `R, S, mu_r`。`parameter_initialization(R_train)` 返回 `[mu_r, mu_h, phi, q]`，主程序以训练均值重新计算整列 `S`。`ar_1_parameter_initialization(R_train)` 返回 `[c, phi, sigma2]`。两个模型的参数都在初始训练段估计，此后保持固定。

`sv_simulation(mu_r, mu_h, phi, q, size, seed=...)` 返回一维模拟收益数组，从平稳状态分布开始，保留原 SV 的状态和观测方程。模拟收益已经是 `R`，无需再当作价格调用 `data_initialization`。

## 滚动起点多步预测

```python
from algorithms import OptimalAffineUpdate, enkf
from utilities import parameter_initialization

n_train = int(0.8 * R.size)
parameter = parameter_initialization(R[:n_train])
update = OptimalAffineUpdate(mu_r=parameter[0])
forecast = enkf(
    parameter, R, n_samples=100, k=5, M=30,
    update_fn=update, seed=701, forecast_start=n_train-1
)
```

`enkf` 每次先传播状态，再使用 `R[t]` 更新得到时点 `t` 的滤波集合。随后从该集合抽取 `n_samples` 个状态，沿状态方程独立生成未来 `k` 步路径及对应收益。预测分支不反馈到滤波集合；该窗口内部不使用 `R[t+1:]`。下一个起点才吸收下一次真实观测。

返回字典统一包含三个 NumPy 数组：

| 键 | 形状 | 含义 |
| --- | --- | --- |
| `samples` | `(n_samples, n_origins, k)` | 每个起点的多步模拟收益 |
| `origins` | `(n_origins,)` | 实际预测起点的零基下标 |
| `targets` | `(n_origins, k)` | `origins[:, None] + [1, ..., k]` |

例如 `forecast["samples"][i, j, h-1]` 是在观测到 `R[forecast["origins"][j]]` 后，对 `R[forecast["targets"][j, h-1]]` 的第 `i` 个预测样本。`forecast["samples"][:, j, :]` 是该起点全部模拟路径。`h` 从 1 开始。

`forecast_start` 默认 0；滤波始终从输入序列首项开始，参数只控制从哪个起点保留预测。主程序设为 `n_train-1`，首个预测窗口使用完整训练段并覆盖首个测试目标。最后一个已观测时点也产生未来 `k` 步预测，其目标可能超出数据末尾。

滤波随机流和预测随机流分开；每个起点也使用固定的独立预测随机流。在相同种子、样本数下增大 `k`，原有较短预测窗口的样本保持一致，滤波过程不变。

滤波和未来递推也可以分开调用：

```python
from algorithms import filter_ensemble, forecast_from_ensemble

filtered = filter_ensemble(parameter, R, M=30, update_fn=update, seed=701, forecast_start=n_train-1)
forecast = forecast_from_ensemble(parameter, filtered, n_samples=100, k=5, seed=701)
longer = forecast_from_ensemble(parameter, filtered, n_samples=100, k=10, seed=701)
```

`filtered["states"]` 保存各起点更新后的集合。`forecast_from_ensemble` 只做状态和收益方程的随机递推，不调用更新算法或核积分。

主程序把滤波集合缓存在项目 `.cache/filtering/`，该目录不进入 Git。第一次建立缓存仍需完整滤波；后续仅调整 `K`、`N_SAMPLES` 或显示参数可直接复用。数据、SV 参数、集合规模、更新参数、随机种子或算法源文件改变时，会重新计算对应集合。自动磁盘缓存适用于固定种子的内置更新对象；自定义更新可以手动复用 `filtered`。设置 `USE_FILTER_CACHE=False` 可关闭缓存。

## AR(1) 和随机正数基准

```python
from utilities import ar_1_parameter_initialization, ar_1_prediction, random_positive_prediction

ar_parameter = ar_1_parameter_initialization(R[:n_train])
ar_forecast = ar_1_prediction(R, 100, *ar_parameter, k=5, seed=701, forecast_start=n_train-1)
positive_forecast = random_positive_prediction(R, 100, upper=0.01, k=5, seed=701, forecast_start=n_train-1)
```

AR(1) 在起点 `t` 从实际 `R[t]` 开始，递推 `X_next = c + phi*X + sigma*Z`，未来第二步开始使用自己的前一步模拟值。随机正数基准在各个未来步生成独立 `Uniform(0, upper)` 样本，默认上界由训练收益二阶矩确定。两个基准与 EnKF 返回相同结构，并使用相同的预测起点。

## 更新接口

所有更新对象继承 `EnsembleUpdate`。输入仍为长度 `M+1` 的数组，前 `M` 项为当前预测状态，最后一项为当前收益观测；输出为长度 `M` 的有限数组。新增的多步预测在 EnKF 外层处理，各更新公式不变。

| 类 | 更新 |
| --- | --- |
| `OptimalAffineUpdate` | 用样本协方差形成仿射修正 |
| `ResamplingUpdate` | 按手稿的条件噪声 `k(v)` 逆序累计权重构造重采样 |
| `RegularizedKernelUpdate` | 逻辑核平滑与连续后验的数值求逆 |
| `GeneralizedInverseUpdate` | 仍保留为独立模板，调用抛出 `NotImplementedError` |

`enkf` 与 `filter_ensemble` 未指定更新时使用 `OptimalAffineUpdate(mu_r=parameter[0])`。默认主更新 `UPDATE_FN=OptimalAffineUpdate`，另外始终比较重采样、逻辑核、AR(1) 和随机正数。`AFFINE_OBSERVATION="log_squared"` 使用原来的 `log(Z**2)` 噪声；`"squared"` 使用平方收益；`"log_squared_gaussian"` 将该噪声替换为均值 `-EulerGamma-log(2)`、方差 `pi**2/2` 的高斯变量，属于观测模型改变。

离散重采样将粒子排序，计算 `w_i ∝ g(y-h_i)`，逆序累加权重，以 `v=erf(abs(Z)/sqrt(2))` 定位 `k(v)` 并返回对应粒子。仿射与离散重采样在 `M=1` 时按恒等更新处理。

逻辑核更新的默认带宽为手稿中的 `3*q*sqrt(2*pi)/(2*pi**2*M)`，由 `KERNEL_BANDWIDTH=None` 选择；可以指定正数覆盖。默认 `KERNEL_GRID_SIZE=129`、`KERNEL_TAIL_LOG_DROP=32`。先定位各核与似然乘积的峰值并扩展积分尾部，在每个网格区间增加中点密度计算，用 Simpson 公式计算区间质量，并据此缩放非负线性密度。合并各分量后得到分段二次 CDF，在选定区间内用稳定的二次方程公式批量求逆。它等价于用后验状态 CDF `A` 计算 `A^{-1}(1-V)`，对应手稿 `y-G^{-1}(V)`。逻辑核在 `M=1` 时也可移动粒子。

带宽、网格和尾部截断控制数值近似，不代表统一的后验误差保证。`EPSILON` 仅用于取对数前的数值截断，与带宽不同。

## 按预测步长评分

```python
from utilities import crps_score

scores_by_lead = crps_score(forecast, R, start=n_train)
lead_3_score = crps_score(forecast, R, start=n_train, horizon=3)
```

默认返回长度为 `k` 的数组；给定从 1 开始的 `horizon` 返回该步长的浮点分数。`start`、`end` 是真实目标的下标，包含两端。每个步长只使用目标落在该区间且已经存在真实观测的预测起点，数据末尾以外的预测不计分。如果某步长没有任何可评分目标，返回 `NaN`。

测试样本数为 `N_test` 时，主程序对步长 `h` 的有效起点数是 `N_test-h+1`（正值时）。评分表记录实际有效数量及起点、目标范围。CRPS 使用完整 `N_SAMPLES`，不依赖显示哪一条路径。

`result["scores"][M]` 为主更新的分步长 CRPS；`["Resampling"][M]`、`["Kernel"][M]` 分别为其余集合方法；`["AR1"]` 和 `["RandomPositive"]` 为基准，各自都是长度 `k` 的数组。

## 结果与查看器

`main()` 返回 `{"P": P, "real": real_result, "simulation": simulation_result}`。两个实验结果都包含收益 `R`、变换收益 `S`、训练规模 `n_train`、拟合参数、各方法预测字典与分步长评分。模拟结果还包含生成参数和数据种子。

例如：

```python
results = main()
forecast = results["real"]["kernel_predictions"][30]
window = forecast["samples"][:, 0, :]
origin = forecast["origins"][0]
```

输出文件：

- `results/prediction_scores.csv`：按方法、集合规模、步长记录 CRPS、有效起点数量、起点和目标范围。
- `png/enkf_ar1_prediction_comparison.png`：显示 `PLOT_HORIZON` 对应的固定步长预测，横轴是目标时点。
- `results/enkf_ar1_prediction_viewer.html`：可切换预测步长、集合规模和各方法显示的路径。未来尚无观测的目标仍显示预测，评分时排除。
- `png/ensemble_size_crps_comparison.png`：所选步长的评分随集合规模变化。
- `png/horizon_crps_comparison.png`：所选集合规模的评分随预测步长变化。

模拟实验的 CSV、路径图片和 HTML 加 `simulated_sv_` 前缀。另存 `simulated_sv_returns.csv` 与 `simulated_sv_parameters.csv`。

完整预测数组保留全部 `N_SAMPLES`；为控制离线 HTML 文件体积，默认只嵌入前 20 条路径的全部步长，界面会说明显示数量与评分样本数。`HTML_PATH_LIMIT` 可调整，`None` 表示嵌入全部路径。每个起点内部的一条路径通过递推连接未来各步，跨预测起点时重新生成路径；固定步长的时间曲线连接各起点的同编号样本。

## 检查

```bash
PYTHONPATH=code python -m unittest discover -s tests
```

检查更新公式、数值核积分与求逆、重复粒子、重采样频率、随机种子、多步递推、预测窗口内无未来观测泄漏、滤波与预测分离、不同步长的样本前缀、目标时间对齐和尾部评分排除。
