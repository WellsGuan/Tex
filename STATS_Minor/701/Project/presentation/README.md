# Project presentation

Open `Presentation.code-workspace` to edit the Beamer presentation.
The presentation uses the supplied UW Madison theme and its original 4:3 layout.
`main.pdf` is the presentation PDF; `main.tex` is its entry point.

## Build

Run these commands from this directory:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

A TeX distribution with Beamer and PGFPlots is required. `latexmkrc` sets the
local theme search path. The checked-in tables and plot data are sufficient to
build the presentation without running the Python experiments.

To refresh those tables and plot data from the saved project results:

```sh
python3 prepare_results.py
```

This optional step needs NumPy. It reads the existing results and does not run
or change any filtering algorithm. It records source-file hashes, normalization
conventions, seeds, and selected paths in `data/metadata.json`.

## Files

- `main.tex`: title, theme, notation, plot styles, and slide inputs.
- `slides/01_methods.tex`: abstract filtering, affine and exact updates,
  resampling, Wasserstein bounds, logistic smoothing, and project expectations.
- `slides/02_experiments.tex`: experiment setup, forecast examples, score tables,
  repeated seeds, ensemble sizes, forecast leads, discussion, and Q&A.
- `data/`: editable CSV plot data and native TeX tables.
- `theme/`: original Madison theme files, logos, and its README/license.
- `prepare_results.py`: extraction of slide data from the saved project results.
- `Presentation.code-workspace`: editor settings and build tasks.

The equations, tables, and plots are native TeX/PGFPlots. There are no screenshots
of formulas or tables. Presenter notes and detailed sources use `\talknote` in
the slide sources and are hidden in the presentation PDF.

## Slide order

1. Title
2. Algorithm representation
3. SV model and Gaussian replacement
4. Exact Gaussian posterior
5. Optimal affine prediction
6. Generalized-inverse posterior update
7. Empirical update and resampling
8. Wasserstein distance
9. Smoothing improvement
10. Logistic kernel update
11. Filtering-error recursion and the uniform-control question
12. Project expectations
13. Experiment setup and scoring
14. Full-test-period rolling forecast paths
15. Single-seed real-data scores
16. Single-seed simulated-data scores
17. Repeated-seed real-data means and variances
18. Repeated-seed simulated-data means and variances
19. Ensemble size and forecast accuracy
20. Paired kernel-minus-resampling score differences
21. Forecast horizon and accuracy
22. Discussion and conclusions
23. Q&A

Dense topics from the agreed outline are split across slides. The result tables
use seed 701 or the five forecast seeds 701--705 as labeled. Repeated-run tables
show sample variance multiplied by one million; plot error bars show sample
standard deviation. The simulated data seed is fixed at 1701. Scores are pooled
by the number of valid origin--lead pairs before normalization by the same
seed's positive-random reference.

The full-period forecast example joins one-step predictions at successive test
origins, using a fixed sample index across the whole test period. Separate rows
and identical vertical scales distinguish the methods. Run
`python3 prepare_full_paths.py` after refreshing the saved viewers to rebuild
these figures and their CSV data; this step also requires Matplotlib.
The plotted values have the viewers' float32 precision. Score calculations use
the saved full-precision CSV values and all 100 paths per origin.

## Sources

- The accompanying project report and saved experiment outputs in `../results/`.
- Durbin, J. and Koopman, S. J. (2012). *Time Series Analysis by State Space
  Methods*, second edition. Oxford University Press.
  https://doi.org/10.1093/acprof:oso/9780199641178.001.0001
- FRED, U.S. Dollars to U.K. Pound Sterling Spot Exchange Rate (DEXUSUK).
  https://fred.stlouisfed.org/series/DEXUSUK
- The UW Madison Math Department Beamer template supplied by the author.
  Its original license and author information remain in `theme/README.md`.
