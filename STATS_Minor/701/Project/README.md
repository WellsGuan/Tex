# STAT 701 Project

工程分成两个函数库：`code/utilities/` 放参数、数据、模拟、画图和评分；`code/algorithms/` 放 EnKF、更新函数及其他算法。`code/main.py` 负责选择算法、传参数和保存结果。本次代码整理没有修改 TeX 正文。

## 开始运行

在 VS Code 中打开 `Project.code-workspace`，选择 `.venv/bin/python`。从项目目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/main.py --task setup
python code/main.py --task data
python code/main.py --task enkf --ensemble-size 128
```

工作区已配置这三个运行/调试入口及原有 XeLaTeX/BibTeX 编译流程。也可以从其他目录调用 `main.py` 的绝对路径；默认输入和输出始终按项目路径确定，或用 `--output-root PATH` 指定输出位置。

`setup` 生成模拟数据；`data` 处理真实价格；`enkf` 在模拟数据上检查接口。模拟参数是示例值，不是市场数据的估计结果。默认 `identity_update` 不利用观测修正粒子，因此默认运行只是预测流程演示。

## 两个函数库

| 文件 | 内容 |
| --- | --- |
| `utilities/parameters.py` | `SVParameters`、实验参数、平稳初始粒子生成、矩参数初始化模板 |
| `utilities/data.py` | FRED 数据读取、价格转收益 |
| `utilities/models.py` | SV 模拟、状态预测、模拟收益、对数平方变换 |
| `utilities/plotting.py` | 数据图和粒子均值/方差图 |
| `utilities/evaluation.py` | RMSE、经验分布 CRPS、loss VaR |
| `algorithms/enkf.py` | 可运行的预测/更新循环、更新函数名称登记表 |
| `algorithms/update_identity.py` | 默认恒等更新 |
| `algorithms/update_squared.py` | 平方收益更新模板 |
| `algorithms/update_log_squared.py` | 对数平方收益更新模板 |
| `algorithms/update_resampling.py` | 权重及重采样更新模板 |
| `algorithms/gaussian.py` | 高斯替换滤波模板 |
| `algorithms/bootstrap.py` | 调用重采样更新的公共循环入口 |
| `algorithms/kernel_transport.py` | 保留核分布的广义逆滤波模板 |
| `algorithms/kernels.py` | 已有 logistic 核密度、CDF、分位数及混合密度 |
| `algorithms/forecasting.py` | 从后验样本产生未来状态和收益路径 |
| `algorithms/baselines.py` | 已有 AR(1) 拟合、预测及 persistence 预测 |

更新公式、高斯替换递推、保留核分布的滤波及矩参数初始化留给你写。未完成的函数明确抛出 `NotImplementedError`，不会自动退回恒等更新。

## EnKF 接口

以下导入可以放在 `code/main.py` 中；若使用交互式 Python，请先进入 `code/` 目录。

```python
import numpy as np

from algorithms import enkf
from utilities import SVParameters

params = SVParameters(mu_r=0.0, mu_h=-9.0, phi=0.97, q=0.2)
returns = np.array([0.01, -0.02, 0.005])
result = enkf(returns, params, ensemble_size=128, rng=70101)
```

不传更新函数时默认使用 `identity_update`。Python 自带的 `id()` 返回对象标识，不是这里需要的恒等函数。

主循环每步先对当前粒子做一次状态预测，再将预测粒子和当前原始收益观测交给更新函数。更新函数返回新的粒子数组；下一步在这个新数组上继续预测。平方、对数等变换在对应的更新函数内部计算。

统一函数接口：

```python
def my_update(forecast_particles, observed_return, *, params, rng, strength=1.0):
    raise NotImplementedError("Write the particle update here")
```

`forecast_particles` 是形状为 `(N,)` 的预测粒子，`observed_return` 是当前一个原始收益观测值。`params` 和 `rng` 由主循环传入。`strength` 是额外参数的示例，可以自行增减。返回值必须是形状为 `(N,)` 的有限实数数组。

填好公式后，传函数名本身，不加括号：

```python
from algorithms import squared_return_update

result = enkf(
    returns,
    params,
    ensemble_size=128,
    update_fn=squared_return_update,
    update_kwargs={"damping": 0.8},
    rng=70101,
)
```

也可以使用登记表中的字符串名称：

```python
result = enkf(
    returns,
    params,
    update_fn="squared_return_update",
    update_kwargs={"damping": 0.8},
    rng=70101,
)
```

登记表是 `algorithms/enkf.py` 中的 `UPDATE_FUNCTIONS`。新增函数可以直接传入，不必登记；只有希望用字符串或命令行选择它时才需要登记。`update_kwargs` 只放额外参数，不重复放 `params`、`rng` 或观测。

对应的命令行，同样需要先写好公式：

```bash
python code/main.py --task enkf --update squared_return_update --update-kwargs '{"damping": 0.8}'
```

## 返回值与初始化

`enkf` 返回字典：

| 键 | 内容 |
| --- | --- |
| `mean` | 每步更新后的粒子均值，形状 `(T,)` |
| `variance` | 每步粒子的样本方差，分母为 `N-1`，形状 `(T,)` |
| `particles` | 最后一步粒子，形状 `(N,)` |
| `particle_history` | 默认 `None`；开启后是 `(T, N)` 数组 |

默认根据参数生成平稳初始粒子，也可以传入已有初始点集并选择保存历史：

```python
result = enkf(
    returns,
    params,
    ensemble_size=128,
    initial_particles=np.full(128, params.mu_h),
    store_particles=True,
    rng=70101,
)
```

真实数据的参数应根据选定的初始训练窗口计算，再作为 `params` 传入。第四章对应的入口是 `utilities.parameters.initialize_parameters`，目前是模板，不会拿模拟默认值冒充估计值。

核方法单独放在 `kernel_transport.py`，因为还要保留核及尺度信息，不能把完整分布表示直接换成 EnKF 返回的点集。`forecast_paths` 接收已从后验表示抽出的样本；从核后验抽样的步骤由核算法提供。

## 画图与检查

```python
import matplotlib.pyplot as plt

from utilities.plotting import draw_filter

fig, axes = draw_filter(returns, result["mean"], result["variance"])
plt.show()
```

阴影表示粒子均值加减两倍样本标准差，不声明为精确后验区间。

在项目目录执行：

```bash
PYTHONPATH=code python -m unittest discover -s tests
```

这些检查覆盖默认恒等行为、逐步预测、函数名称选择、额外参数及数组形状，不替你检验尚未实现的更新公式。

## Data and evaluation

`data/DEXUSUK.csv` is the unchanged FRED export: U.S. dollars per U.K. pound, daily noon buying rates. The source and checksum are in `data/DEXUSUK_metadata.json`. The loader omits missing prices without interpolation or forward-filling. Returns are log price differences between consecutive available quotes; `calendar_gap_days` records gaps. Choose and report the experimental window before initialization.

Use the same rolling origins, horizons, targets and train/test split across methods. Compute initial SV parameters and fit the static AR(1) using training data only. Keep static parameters fixed through the test period. CRPS evaluates predictive return distributions; return mean RMSE alone does not distinguish SV models with the same fixed return mean. Do not report latent-state RMSE on real data without a named volatility proxy.

The scaffold does not claim completed filtering formulas or empirical performance results. No Python script commits or pushes Git changes.
