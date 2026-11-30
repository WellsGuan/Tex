# STAT 701 Project

The existing `main.tex` and `tex/` chapters are unchanged. The Python scaffold follows HW3/HW4: source in `code/`, inputs in `data/`, figures in `png/`, and numerical output in `results/`.

## Start

Open `Project.code-workspace` in VS Code. From this project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/main.py --task setup
python code/main.py --task data
```

Select `.venv/bin/python` as the interpreter. The workspace includes simulation and real-data preparation run/debug entries and a XeLaTeX/BibTeX recipe for `main.tex`. Run the two data/setup tasks from any working directory; default paths are relative to the project, not the shell directory. Use `--output-root PATH` to redirect all generated files.

`setup` generates a reproducible synthetic SV series and an overview plot. Its parameters are example simulation parameters, not estimates fitted to market data. `data` reads the downloaded real prices and exports log returns with their dates and calendar gaps. Neither task currently performs filtering, parameter estimation, rolling evaluation, or algorithm comparisons.

## Files to extend

| File | Role |
| --- | --- |
| `code/main.py` | Entry point and output directories |
| `code/config.py` | SV parameters and experiment settings |
| `code/data_io.py` | FRED CSV loader and price-to-return conversion |
| `code/models.py` | SV simulation and state propagation |
| `code/filters.py` | Sequential interfaces for Gaussian replacement, EnKF, bootstrap PF and kernel transport |
| `code/kernels.py` | Logistic kernel density, CDF, quantile and mixture density |
| `code/forecasting.py` | Future state/return paths from supplied posterior samples |
| `code/baselines.py` | Training-only AR(1) fitting, AR forecasts and persistence point forecasts |
| `code/evaluation.py` | RMSE, empirical-ensemble CRPS and loss VaR |
| `code/plotting.py` | Initial observation and simulated-state plots |

The four filter `update` methods deliberately raise `NotImplementedError`; implement their prediction/update steps there. `FilterState` holds only current summaries and optional particles, weights and kernel information. Do not save full histories unless the experiment needs them. The workspace does not silently substitute a Gaussian filter for the original-model methods.

The forecast helper accepts samples from a supplied posterior and generates arrays of shape `(sample_count, horizon)` without future assimilation. A retained kernel density must be sampled through its posterior sampler before calling that helper. This interface does not replace a retained kernel posterior with point masses inside the filtering method.

## Market data

`data/DEXUSUK.csv` is the unchanged FRED export: U.S. dollars per one U.K. pound sterling, daily noon buying rates. Source and checksum are in `data/DEXUSUK_metadata.json`. This is the same asset-pair type used by the textbook, not a claim of an identical historical sample.

The loader omits rows with missing prices and does not interpolate, forward-fill or insert zero returns. A derived return is the log price difference between consecutive available quotes; `calendar_gap_days` records weekends/holidays and other gaps. Treating each available quote as one discrete model step is a modeling convention to state in the report. The file contains the full available history, not a recommended single stationary fitting window.

## Planned evaluation

Use the same rolling origins, horizons, observed targets and train/test split for EnKF, the kernel method and baselines. Fit the static AR(1) on training data only, then hold its coefficients fixed; update only its last observed value at each rolling origin. Persistence is a point-forecast baseline, not a calibrated distributional benchmark. AR innovations are modeled as Gaussian in the baseline's forecast sampler, not in the original SV filter.

Report RMSE and CRPS versus ensemble size, filter stability, and 1-step to k-step volatility/VaR forecasts. Do not use latent-state RMSE on real data without a named volatility proxy. Return mean RMSE alone is not informative when all SV models fix the same return mean. Additional VaR exceedance checks can supplement the required scores.

Parameters and bandwidths must be fitted or tuned using training/validation data, not the held-out test outcomes. No project performance results are claimed by this scaffold. No script commits or pushes Git changes.
